import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from torch.utils.data import DataLoader, Dataset
from vcc.proc.load_annc import load_annc
from vcc.models.perceiverVAE import PerceiverVAE
from vcc.proc.CheckpointManager import CheckpointManager
from sklearn.metrics import r2_score, roc_auc_score
import scanpy as sc
import pandas as pd
from vcc.utils.predict import predict
from vcc.utils.eval import eval
from vcc.datasets.VAEDataset import VAEDataset

# raises CUDA_LAUNCH_BLOCKING error if not set
import os 
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


def eval_val(model, annc, val_counts, val_adata, args): 

    torch.cuda.empty_cache()

    val_adata = sc.read_h5ad(f'{args.vcc_data}/adata_Validation.h5ad') # reload for log1p and normalize total transformations.

    mean_seq_depth = annc.adatas['vcc_train']['mean_seq_depth']
    std_seq_depth = annc.adatas['vcc_train']['std_seq_depth']

    val_preds = predict(targ_counts=val_counts, 
                        model=model, 
                        token_to_ix=annc.token_to_ix, 
                        gene_names=annc.adatas['vcc_train']['adata'].var['index'].values.tolist(),
                        n_ctrls=10000, 
                        batch_token='vcc_train', 
                        device='cuda', 
                        how='sample', 
                        temperature=1.,
                        truncate_val=5,
                        batch_size=max(args.batch_size//10, 10),
                        verbose=False,
                        seq_depth_mean=mean_seq_depth,
                        seq_depth_std=std_seq_depth)

    res = eval(val_preds, val_adata, log1p=True, normalize_counts=False, verbose=False)
    
    return res

def kl_divergence_loss(mu, logvar):
    """
    Compute KL divergence: KL(q(z|x) || p(z))
    where p(z) = N(0, I) is the prior
    
    Args:
        mu: Mean of the latent distribution, shape (B, latent_dim)
        logvar: Log variance of the latent distribution, shape (B, latent_dim)
    
    Returns:
        KL divergence loss (scalar)
    """
    # KL(N(mu, sigma^2) || N(0, 1)) = 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    # Equivalent: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    # Normalize by batch size and latent dimension
    return kl / (mu.shape[0] * mu.shape[1])

def compute_posterior_collapse_metrics(mu, logvar, kl_threshold=0.1):
    """
    Compute metrics to track posterior collapse.
    
    Args:
        mu: Mean of the latent distribution, shape (B, latent_dim)
        logvar: Log variance of the latent distribution, shape (B, latent_dim)
        kl_threshold: Threshold for considering a dimension "active" (default: 0.1)
    
    Returns:
        Dictionary with collapse metrics
    """
    with torch.no_grad():
        # Per-dimension KL: -0.5 * (1 + logvar - mu^2 - exp(logvar))
        # Average over batch dimension
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=0)  # shape: (latent_dim,)
        
        # Active units: dimensions with KL > threshold
        active_units = (kl_per_dim > kl_threshold).sum().item()
        au_ratio = active_units / mu.shape[1]  # Fraction of active dimensions
        
        # Statistics on logvar (averaged over batch)
        logvar_mean = logvar.mean().item()
        logvar_max = logvar.max().item()
        logvar_min = logvar.min().item()
        
        # Statistics on mu (averaged over batch)
        mu_mean = mu.mean().item()
        mu_std = mu.std().item()
        
        # Mean KL across all dimensions
        mean_kl_per_dim = kl_per_dim.mean().item()
        max_kl_per_dim = kl_per_dim.max().item()
        
        return {
            'active_units': active_units,
            'au_ratio': au_ratio,
            'logvar_mean': logvar_mean,
            'logvar_max': logvar_max,
            'logvar_min': logvar_min,
            'mu_mean': mu_mean,
            'mu_std': mu_std,
            'mean_kl_per_dim': mean_kl_per_dim,
            'max_kl_per_dim': max_kl_per_dim,
        }

def get_kl_weight(step, start_kl, target_kl, kl_anneal_steps):
    """
    Compute KL weight with linear annealing.
    
    Args:
        step: Current training step
        start_kl: Initial KL weight
        target_kl: Final KL weight
        kl_anneal_steps: Number of steps to anneal from start_kl to target_kl
    
    Returns:
        Current KL weight (float)
    """
    if kl_anneal_steps <= 0:
        return target_kl
    
    progress = min(step / kl_anneal_steps, 1.0)
    return start_kl + (target_kl - start_kl) * progress

def _fwd(model, args, gene_seq_input, expr_seq_input, query_seq, expr_seq_target, 
            pert_ix, batch_ix, seq_depth, kl_weight, nontargeting_labels, nontargeting_idx):
    """
    Forward pass through the model and compute losses.
    
    Args:
        gene_seq_input: Input gene sequence (can be partial)
        expr_seq_input: Input expression sequence (can be partial)
        query_seq: Query sequence for reconstruction (typically full sequence)
        expr_seq_target: Target expression for loss (matches query_seq length)
        pert_ix: Perturbation index (conditioning variable)
        batch_ix: Batch index (conditioning variable)
        seq_depth: z-scored sequencing depth (conditioning variable); sum of counts z-scored by dataset specific statistics.
        nontargeting_labels: Binary labels indicating if each sample is non-targeting (B,)
        nontargeting_idx: Index of non-targeting perturbation in tokenspace
        
    Returns: loss, expr_loss, kl_loss, u_mu, P, u_mu, u_logvar, grl_loss, grl_logits
    """
    
    # Conditional VAE: pass pert_ix and batch_ix as conditioning variables
    out = model(gene_seq_input, expr_seq_input, query_seq, pert_ix, batch_ix, seq_depth)
                
    # Extract outputs
    P = out['P']  # distribution object (either ZINB or Categorical)
    u_mu = out['u_mu']  # (B, latent_dim)
    u_logvar = out['u_logvar']  # (B, latent_dim)
    
    # Expression reconstruction loss (negative log likelihood)
    expr_loss = -P.log_prob(expr_seq_target).mean()  # (B, Q)
    
    # KL divergence loss
    kl_loss = kl_divergence_loss(u_mu, u_logvar)
    
    # GRL non-targeting prediction loss
    if args.grl_weight > 0:
        grl_logits = model.predict_nontargeting(u_mu)  # (B, 1)
        grl_loss = F.binary_cross_entropy_with_logits(
            grl_logits.squeeze(-1), 
            nontargeting_labels.float()
        )
    else:
        grl_logits = model.predict_nontargeting(u_mu.detach())  # (B, 1)
        grl_loss = F.binary_cross_entropy_with_logits(
            grl_logits.squeeze(-1), 
            nontargeting_labels.float()
        )
    
    # Total loss (weighted combination with annealed KL weight)
    # Note: grl_loss is added directly (not weighted), as grl_weight controls gradient reversal, not loss scaling
    loss = args.expr_weight * expr_loss + kl_weight * kl_loss + grl_loss

    return loss, expr_loss, kl_loss, u_mu, P, u_mu, u_logvar, grl_loss, grl_logits

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vcc_data', type=str, required=True)
    parser.add_argument('--nvars', type=int, default=8000)
    parser.add_argument('--batch_size', type=int, default=50)
    parser.add_argument('--num_workers', type=int, default=20)
    parser.add_argument('--max_count', type=int, default=1000)
    parser.add_argument('--latent_dim', type=int, default=64)
    parser.add_argument('--n_latents', type=int, default=128)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--n_layers', type=int, default=8)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--d_ff', type=int, default=1024)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--tie_embeddings', action='store_true', help='Share embeddings between tokens, perturbations, and query decoder')
    parser.add_argument('--n_epochs', type=int, default=10)
    parser.add_argument('--start_lr', type=float, default=1e-5)
    parser.add_argument('--target_lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--pert_embed_wd', type=float, default=None, help='Weight decay for perturbation embedding (None = use weight_decay)')
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--warmup_batches', type=int, default=1000)
    parser.add_argument('--start_kl', type=float, default=0.0, help='Starting weight for KL divergence loss (annealing)')
    parser.add_argument('--target_kl', type=float, default=0.1, help='Target weight for KL divergence loss (beta-VAE)')
    parser.add_argument('--kl_anneal_steps', type=int, default=5000, help='Number of steps to anneal KL weight from start_kl to target_kl')
    parser.add_argument('--expr_weight', type=float, default=1.0, help='Weight for expression reconstruction loss')
    parser.add_argument('--consistency_weight', type=float, default=1.0, help='Weight for consistency loss between different input subsets')
    parser.add_argument('--grl_weight', type=float, default=0.0, help='Lambda parameter for gradient reversal layer (controls gradient scaling during backprop, not loss weight). Set to 0 to disable GRL.')
    parser.add_argument('--logvar_clamp', type=float, default=10.0, help='Clamp value for log variance to prevent numerical instability')
    parser.add_argument('--grad_clip_norm', type=float, default=1.0, help='Gradient clipping max norm')
    parser.add_argument('--au_threshold', type=float, default=0.1, help='KL threshold for active units (typical: 0.01-0.5, recommended: 0.1)')
    parser.add_argument('--distr', type=str, default='zinb', choices=['zinb', 'zinp', 'zig', 'categorical'], help='Distribution for expression output: zinb (zero-inflated negative binomial), zinp (zero-inflated Poisson), zig (zero-inflated gamma on log1p-counts), or categorical')
    parser.add_argument('--bert_parameter_decays', action='store_true', help='Use BERT-style parameter decay grouping (no decay for LayerNorm and biases)')
    parser.add_argument('--load_from_checkpoint', action='store_true')
    parser.add_argument('--ckpt_dir', type=str, default='./checkpoints')
    parser.add_argument('--exp_name', type=str, default='vae')
    parser.add_argument('--save_every', type=int, default=1000)
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    print('-'*100)
    print(args)
    print('-'*100)

    # for validation ##
    val_counts = pd.read_csv(f'{args.vcc_data}/pert_counts_myValidation.csv')
    val_true = sc.read_h5ad(f'{args.vcc_data}/adata_Validation.h5ad')
    ##

    annc = load_annc(args.vcc_data, nvars=args.nvars, log1p=False)
    n_buckets = args.max_count + 1
    
    dataset = VAEDataset(annc, args.max_count)
    loader = DataLoader(dataset, 
                        batch_size=args.batch_size, 
                        shuffle=True, 
                        num_workers=args.num_workers, 
                        pin_memory=False, 
                        persistent_workers=False,
                        drop_last=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model_config = {
        'tokenspace': annc.get_tokenspace(),
        'max_counts': args.max_count,
        'latent_dim': args.latent_dim,
        'n_latents': args.n_latents,
        'd_model': args.d_model,
        'n_layers': args.n_layers,
        'n_heads': args.n_heads,
        'd_ff': args.d_ff,
        'dropout': args.dropout,
        'logvar_clamp': args.logvar_clamp,
        'distr': args.distr,
        'tie_embeddings': args.tie_embeddings,
        'grl_weight': args.grl_weight
    }

    model = PerceiverVAE(**model_config).to(device)
    print('# params:', sum(p.numel() for p in model.parameters()))

    # Identify non-targeting index
    nontargeting_idx = annc.token_to_ix.get('non-targeting', None)
    if nontargeting_idx is None:
        print('WARNING: non-targeting perturbation not found in tokenspace. GRL loss will be disabled.')
        args.grl_weight = 0.0
    else:
        print(f'Non-targeting index: {nontargeting_idx}')

    # Loss functions
    if args.distr == 'categorical':
        expr_crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    # Setup optimizer with parameter-specific weight decay
    # Handle pert_embed_wd (perturbation embedding weight decay) and bert_parameter_decays
    if args.pert_embed_wd is not None or args.bert_parameter_decays:
        # Collect parameters into groups
        pert_embed_params = []
        decay_params = []
        no_decay_params = []
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            
            # Separate out pert_embedding parameters if pert_embed_wd is specified
            if args.pert_embed_wd is not None and 'pert_embedding.weight' in name:
                pert_embed_params.append(param)
            # No decay for biases and LayerNorm parameters (if bert_parameter_decays is True)
            elif args.bert_parameter_decays and ('bias' in name or 'LayerNorm' in name or 'layer_norm' in name or 'norm' in name):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        # Build optimizer parameter groups
        optimizer_grouped_parameters = [
            {'params': decay_params, 'weight_decay': args.weight_decay}
        ]
        
        if args.bert_parameter_decays:
            optimizer_grouped_parameters.append(
                {'params': no_decay_params, 'weight_decay': 0.0}
            )
        
        if args.pert_embed_wd is not None and len(pert_embed_params) > 0:
            optimizer_grouped_parameters.append(
                {'params': pert_embed_params, 'weight_decay': args.pert_embed_wd}
            )
        
        print(f'Parameters with decay (weight_decay={args.weight_decay}): {sum(p.numel() for p in decay_params)}')
        if args.bert_parameter_decays:
            print(f'Parameters without decay: {sum(p.numel() for p in no_decay_params)}')
        if args.pert_embed_wd is not None and len(pert_embed_params) > 0:
            print(f'Pert embedding params (pert_embed_wd={args.pert_embed_wd}): {sum(p.numel() for p in pert_embed_params)}')
        
        optim = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.start_lr)
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=args.start_lr, weight_decay=args.weight_decay)
    
    scaler = torch.amp.GradScaler(device)

    target_factor = args.target_lr / args.start_lr
    lr_lambda = lambda step: 1.0 + (target_factor - 1.0) * min(step, args.warmup_batches) / args.warmup_batches if args.warmup_batches > 0 else 1.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_lambda)

    checkpointer = CheckpointManager(model, optim, scaler, scheduler, annc, model_config, ema_manager=None)
    start_epoch = 0

    completion_flag_path = f'{args.ckpt_dir}/{args.exp_name}.train_vae_complete'
    checkpoint_path = f'{args.ckpt_dir}/{args.exp_name}_checkpoint.pth'

    if os.path.exists(completion_flag_path):
        print('Training already complete')
        exit()

    if args.load_from_checkpoint and os.path.exists(checkpoint_path):
        print('Loading checkpoint')
        checkpoint_info = checkpointer.load_checkpoint(checkpoint_path, load_training_state=True, strict=False)
        start_epoch = checkpoint_info.get('epoch', 0)
        if start_epoch >= args.n_epochs:
            print('Epoch limit reached')
            with open(completion_flag_path, 'w') as f:
                f.write('Epoch limit reached\n')
            exit()
        print(f'Resuming from epoch {start_epoch}')
        
        # Update weight decay values from config (checkpoint may have old values)
        # This allows changing weight decay when resuming training with same parameter group structure
        # Note: If parameter groups change (e.g., adding/removing pert_embed_wd), optimizer state won't load
        # and we'll use the fresh optimizer with correct weight decays already set
        weight_decays_updated = False
        if args.pert_embed_wd is not None or args.bert_parameter_decays:
            for group_idx, group in enumerate(optim.param_groups):
                # Identify which group this is based on param matching
                if len(group['params']) > 0:
                    # Get a sample parameter from this group to check its name
                    sample_param = group['params'][0]
                    param_name = None
                    for name, param in model.named_parameters():
                        if param is sample_param:
                            param_name = name
                            break
                    
                    # Update weight decay based on parameter type
                    old_wd = group['weight_decay']
                    if param_name and args.pert_embed_wd is not None and 'pert_embedding.weight' in param_name:
                        group['weight_decay'] = args.pert_embed_wd
                    elif param_name and args.bert_parameter_decays and ('bias' in param_name or 'norm' in param_name.lower()):
                        group['weight_decay'] = 0.0
                    else:
                        group['weight_decay'] = args.weight_decay
                    
                    if old_wd != group['weight_decay']:
                        if not weight_decays_updated:
                            print('Updating weight decay values from config...')
                            weight_decays_updated = True
                        print(f'  Group {group_idx}: {old_wd} → {group["weight_decay"]}')
        else:
            # Simple case: update all groups to use weight_decay
            for group_idx, group in enumerate(optim.param_groups):
                old_wd = group['weight_decay']
                if old_wd != args.weight_decay:
                    if not weight_decays_updated:
                        print('Updating weight decay values from config...')
                        weight_decays_updated = True
                    group['weight_decay'] = args.weight_decay
                    print(f'  Group {group_idx}: {old_wd} → {args.weight_decay}')

    print('-'*100)
    print('Training loop')
    print('-'*100)

    # Global step counter for KL annealing
    global_step = 0
    for epoch in range(start_epoch, args.n_epochs):
        model.train()
        batch_metrics = {
                    'loss': 0, 'expr_loss': 0, 'kl_loss': 0, 'cons_loss': 0, 'grl_loss': 0,
                    'expr_acc': 0, 'expr_r': 0, 'expr_r2': 0, 'cons_r2': 0,
                    'active_units': 0, 'au_ratio': 0,
                    'logvar_mean': 0, 'logvar_max': 0, 'logvar_min': 0,
                    'mu_mean': 0, 'mu_std': 0,
                    'mean_kl_per_dim': 0, 'max_kl_per_dim': 0,
                    'grl_auroc': 0,
                    'n': 0
                }

        for ii, (gene_seq, expr_seq, batch_ix, pert_ix, seq_depth) in enumerate(loader):
            model.train() 

            # Compute KL weight with annealing
            kl_weight = get_kl_weight(global_step, args.start_kl, args.target_kl, args.kl_anneal_steps)
            
            optim.zero_grad()
            gene_seq, expr_seq = gene_seq.to(device), expr_seq.to(device)
            pert_ix, batch_ix = pert_ix.to(device), batch_ix.to(device)
            seq_depth = seq_depth.to(device).view(-1, 1)

            # Create non-targeting labels: 1 if non-targeting, 0 otherwise
            nontargeting_labels = (pert_ix.squeeze(-1) == nontargeting_idx).long() if nontargeting_idx is not None else torch.zeros(pert_ix.shape[0], dtype=torch.long, device=device)

            n_ = gene_seq.shape[1] // 2
            gene_seq1 = gene_seq[:, :n_].clone()
            expr_seq1 = expr_seq[:, :n_].clone()

            gene_seq2 = gene_seq[:, n_:].clone()
            expr_seq2 = expr_seq[:, n_:].clone()

            with torch.amp.autocast(device):
                
                loss, expr_loss, kl_loss, u_mu, P, u_mu, u_logvar, grl_loss, grl_logits = \
                    _fwd(model, args, gene_seq1, expr_seq1, gene_seq, 
                         expr_seq, pert_ix, batch_ix, seq_depth, kl_weight, nontargeting_labels, nontargeting_idx)

                if args.consistency_weight > 0:
                    loss2, expr_loss2, kl_loss2, u_mu2, P2, u_mu2, u_logvar2, grl_loss2, grl_logits2 = \
                        _fwd(model, args, gene_seq2, expr_seq2, gene_seq, 
                            expr_seq, pert_ix, batch_ix, seq_depth, kl_weight, nontargeting_labels, nontargeting_idx)

                    loss = loss + loss2
                    expr_loss = expr_loss + expr_loss2
                    kl_loss = kl_loss + kl_loss2
                    grl_loss = grl_loss + grl_loss2
                    
                    cons_loss = torch.nn.functional.mse_loss(u_mu, u_mu2)
                    #cons_loss = -torch.nn.functional.cosine_similarity(u_mu, u_mu2, dim=1).mean()
                    loss = loss + args.consistency_weight * cons_loss

                    with torch.no_grad():
                        cons_r2 = r2_score(u_mu.detach().cpu().numpy().ravel(), u_mu2.detach().cpu().numpy().ravel())
                
                else: 
                    cons_r2 = 0.0
                    cons_loss = 0.0
                
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)
            scaler.step(optim)
            scaler.update()
            scheduler.step()
            
            # Increment global step counter
            global_step += 1

            with torch.no_grad():
                
                expr_pred = torch.round(P.mean).long()
                
                expr_acc = (expr_pred == expr_seq).float().mean().item()
                
                target_flat = expr_seq.cpu().numpy().ravel().astype(np.float64)
                pred_flat = expr_pred.cpu().numpy().ravel().astype(np.float64)
                
                if pred_flat.std() == 0:
                    expr_r = 0.0
                    expr_r2 = 0.0 
                else:
                    expr_r = np.corrcoef(target_flat, pred_flat)[0, 1]
                    expr_r2 = r2_score(target_flat, pred_flat)

                # Posterior collapse metrics
                collapse_metrics = compute_posterior_collapse_metrics(u_mu, u_logvar, kl_threshold=args.au_threshold)
                
                # AUROC for GRL non-targeting prediction
                if len(torch.unique(nontargeting_labels.detach().cpu())) > 1:
                    grl_probs = torch.sigmoid(grl_logits.squeeze(-1)).detach().cpu().numpy()
                    grl_auroc = roc_auc_score(nontargeting_labels.detach().cpu().numpy().ravel(), grl_probs.ravel())
                else:
                    grl_auroc = 0.0
                

            batch_metrics['loss'] += loss.item()
            batch_metrics['expr_loss'] += expr_loss.item()
            batch_metrics['kl_loss'] += kl_loss.item()
            batch_metrics['cons_loss'] += cons_loss.item() if isinstance(cons_loss, torch.Tensor) else cons_loss
            batch_metrics['grl_loss'] += grl_loss.item() if isinstance(grl_loss, torch.Tensor) else grl_loss
            batch_metrics['expr_acc'] += expr_acc
            batch_metrics['expr_r'] += expr_r
            batch_metrics['expr_r2'] += expr_r2
            batch_metrics['cons_r2'] += cons_r2
            batch_metrics['grl_auroc'] += grl_auroc

            # Accumulate posterior collapse metrics
            for key in collapse_metrics:
                batch_metrics[key] += collapse_metrics[key]
            
            batch_metrics['n'] += 1

            cons_loss_val = cons_loss.item() if isinstance(cons_loss, torch.Tensor) else cons_loss
            grl_loss_val = grl_loss.item() if isinstance(grl_loss, torch.Tensor) else grl_loss
            print(f'[E{epoch}/{args.n_epochs}|B{ii}/{len(loader)}] loss:{loss.item():.2f} expr:{expr_loss.item():.2f} kl:{kl_loss.item():.4f} cons:{cons_loss_val:.4f} grl:{grl_loss_val:.4f} cons_r2:{cons_r2:.3f} kl_w:{kl_weight:.4f} AU:{collapse_metrics["active_units"]}/{args.latent_dim}({collapse_metrics["au_ratio"]:.2f}) logvar:[{collapse_metrics["logvar_min"]:.1f},{collapse_metrics["logvar_mean"]:.1f},{collapse_metrics["logvar_max"]:.1f}] expr_acc:{expr_acc:.2f} r:{expr_r:.2f} r2:{expr_r2:.2f} GRL_AUROC:{grl_auroc:.3f}', end='\r')

            if (ii + 1) % args.save_every == 0:
                n = batch_metrics['n']
                avg_loss = batch_metrics['loss'] / n

                print()
                print('-'*100)

                print(f'------> Epoch {epoch} | Batch {ii}] Averaged metrics over last {n} batches:')
                print(f'        Loss: total={avg_loss:.4f} expr={batch_metrics["expr_loss"]/n:.4f} kl={batch_metrics["kl_loss"]/n:.6f} cons={batch_metrics["cons_loss"]/n:.4f} grl={batch_metrics["grl_loss"]/n:.4f}')
                print(f'        Expr: acc={batch_metrics["expr_acc"]/n:.4f} r={batch_metrics["expr_r"]/n:.4f} r2={batch_metrics["expr_r2"]/n:.4f}')
                print(f'        Consistency: cons_r2={batch_metrics["cons_r2"]/n:.4f}')
                print(f'        GRL: AUROC={batch_metrics["grl_auroc"]/n:.4f}')
                print(f'        Posterior: AU={batch_metrics["active_units"]/n:.1f}/{args.latent_dim} ({batch_metrics["au_ratio"]/n:.2%}) mean_KL={batch_metrics["mean_kl_per_dim"]/n:.4f} max_KL={batch_metrics["max_kl_per_dim"]/n:.4f}')
                print(f'        Latent stats: mu_mean={batch_metrics["mu_mean"]/n:.3f} mu_std={batch_metrics["mu_std"]/n:.3f} logvar=[{batch_metrics["logvar_min"]/n:.2f}, {batch_metrics["logvar_mean"]/n:.2f}, {batch_metrics["logvar_max"]/n:.2f}]')

                torch.cuda.empty_cache()
                val_res = eval_val(model, annc, val_counts, val_true, args)

                print(f'val metrics:')
                for k,v in val_res.items():
                    print(f'\t -> {k}: {v:.4f}')
                print('-'*100)
                print() 
                
                checkpointer.save(checkpoint_path, epoch=epoch, best_auroc=-1, loss=avg_loss)
                batch_metrics = {
                    'loss': 0, 'expr_loss': 0, 'kl_loss': 0, 'cons_loss': 0, 'grl_loss': 0,
                    'expr_acc': 0, 'expr_r': 0, 'expr_r2': 0, 'cons_r2': 0,
                    'active_units': 0, 'au_ratio': 0,
                    'logvar_mean': 0, 'logvar_max': 0, 'logvar_min': 0,
                    'mu_mean': 0, 'mu_std': 0,
                    'mean_kl_per_dim': 0, 'max_kl_per_dim': 0,
                    'grl_auroc': 0,
                    'n': 0
                }

        checkpointer.save(checkpoint_path, epoch=epoch, best_auroc=-1, loss=avg_loss)

        torch.cuda.empty_cache()
        val_res = eval_val(model, annc, val_counts, val_true, args)

        print()
        print('-'*100)
        print(f'EPOCH {epoch} validation metrics:')
        for k,v in val_res.items():
            print(f'\t -> {k}: {v:.4f}')
        print('-'*100)
        print() 

    checkpointer.save(f'{args.ckpt_dir}/{args.exp_name}_checkpoint_epoch_{args.n_epochs}.pt', epoch=args.n_epochs, best_auroc=-1, loss=batch_metrics['loss']/max(batch_metrics['n'],1))
    
    with open(completion_flag_path, 'w') as f:
        f.write(f'Training completed at epoch {args.n_epochs}\n')
    print(f'Created completion flag: {completion_flag_path}')


