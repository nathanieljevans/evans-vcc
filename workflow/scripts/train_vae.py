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
from vcc.utils.EMAManager import EMAManager
from sklearn.metrics import r2_score

# raises CUDA_LAUNCH_BLOCKING error if not set
import os 
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

class VAEDataset(Dataset):
    def __init__(self, annc, max_count):
        self.annc = annc
        self.max_count = max_count

    def __len__(self):
        return len(self.annc)

    def __getitem__(self, idx):
        """
        Returns gene_seq, expr_seq, batch_ix, pert_ix
        Model will learn to reconstruct expr_seq and predict pert_ix
        """
        x, gene_seq, batch_ix, pert_ix = self.annc[idx]
        expr_seq = torch.clamp(x, 0, self.max_count).long()
        
        return gene_seq, expr_seq, batch_ix, pert_ix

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
    parser.add_argument('--n_epochs', type=int, default=10)
    parser.add_argument('--start_lr', type=float, default=1e-5)
    parser.add_argument('--target_lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--warmup_batches', type=int, default=1000)
    parser.add_argument('--start_kl', type=float, default=0.0, help='Starting weight for KL divergence loss (annealing)')
    parser.add_argument('--target_kl', type=float, default=0.1, help='Target weight for KL divergence loss (beta-VAE)')
    parser.add_argument('--kl_anneal_steps', type=int, default=5000, help='Number of steps to anneal KL weight from start_kl to target_kl')
    parser.add_argument('--expr_weight', type=float, default=1.0, help='Weight for expression reconstruction loss')
    parser.add_argument('--logvar_clamp', type=float, default=10.0, help='Clamp value for log variance to prevent numerical instability')
    parser.add_argument('--grad_clip_norm', type=float, default=1.0, help='Gradient clipping max norm')
    parser.add_argument('--au_threshold', type=float, default=0.1, help='KL threshold for active units (typical: 0.01-0.5, recommended: 0.1)')
    parser.add_argument('--consistency_weight', type=float, default=0.1, help='Weight for consistency loss between split sequences (0.0=disabled, 1.0=equal to main loss)')
    parser.add_argument('--bert_parameter_decays', action='store_true', help='Use BERT-style parameter decay grouping (no decay for LayerNorm and biases)')
    parser.add_argument('--ema', action='store_true', help='Enable EMA (Exponential Moving Average) for model weights')
    parser.add_argument('--ema_decay', type=float, default=0.9999, help='EMA decay factor (closer to 1.0 = slower, smoother updates)')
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

    annc = load_annc(args.vcc_data, nvars=args.nvars, log1p=False, get_style='pert_mlm')
    n_buckets = args.max_count + 1
    
    dataset = VAEDataset(annc, args.max_count)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True if args.num_workers > 0 else False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model_config = {
        'n_genes': annc.get_n_genes(),
        'n_expr': n_buckets,
        'n_perts': annc.get_n_perts(),
        'n_batches': annc.get_n_batches(),
        'latent_dim': args.latent_dim,
        'n_latents': args.n_latents,
        'd_model': args.d_model,
        'n_layers': args.n_layers,
        'n_heads': args.n_heads,
        'd_ff': args.d_ff,
        'dropout': args.dropout,
        'logvar_clamp': args.logvar_clamp
    }

    model = PerceiverVAE(**model_config).to(device)
    print('# params:', sum(p.numel() for p in model.parameters()))

    # Loss functions
    expr_crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    # Setup optimizer with BERT-style parameter decay grouping if requested
    if args.bert_parameter_decays:
        # Separate parameters into decay and no_decay groups
        # No decay for LayerNorm parameters and biases (BERT-style)
        decay_params = []
        no_decay_params = []
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # No decay for biases and LayerNorm parameters
            if 'bias' in name or 'LayerNorm' in name or 'layer_norm' in name or 'norm' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        optimizer_grouped_parameters = [
            {'params': decay_params, 'weight_decay': args.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ]
        
        print(f'Parameters with decay: {sum(p.numel() for p in decay_params)}')
        print(f'Parameters without decay: {sum(p.numel() for p in no_decay_params)}')
        
        optim = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.start_lr)
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=args.start_lr, weight_decay=args.weight_decay)
    
    scaler = torch.amp.GradScaler(device)

    target_factor = args.target_lr / args.start_lr
    lr_lambda = lambda step: 1.0 + (target_factor - 1.0) * min(step, args.warmup_batches) / args.warmup_batches if args.warmup_batches > 0 else 1.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_lambda)

    ema_manager = None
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

    # Initialize EMA after loading checkpoint (if applicable) so it copies the loaded weights
    if args.ema:
        print(f'Initializing EMA with decay={args.ema_decay}')
        ema_manager = EMAManager(model, decay=args.ema_decay, update_after_step=0)
        checkpointer.ema_manager = ema_manager

    print('-'*100)
    print('Training loop')
    print('-'*100)
    
    # Global step counter for KL annealing
    global_step = 0

    # Define forward function inside the main block so it has access to variables
    def fwd(gene_seq_input, expr_seq_input, query_seq, expr_seq_target, pert_ix, batch_ix, kl_weight):
        """
        Forward pass through the model and compute losses.
        
        Args:
            gene_seq_input: Input gene sequence (can be partial)
            expr_seq_input: Input expression sequence (can be partial)
            query_seq: Query sequence for reconstruction (typically full sequence)
            expr_seq_target: Target expression for loss (matches query_seq length)
            pert_ix: Perturbation index (conditioning variable)
            batch_ix: Batch index (conditioning variable)
            
        Returns: loss, expr_loss, kl_loss, u_mu, expr_logits
        """
        # Conditional VAE: pass pert_ix and batch_ix as conditioning variables
        out = model(gene_seq_input, expr_seq_input, query_seq, pert_ix, batch_ix)
                    
        # Extract outputs
        expr_logits = out['expr_logits']  # (B, len(query_seq), n_expr)
        u_mu = out['u_mu']  # (B, latent_dim)
        u_logvar = out['u_logvar']  # (B, latent_dim)
        
        # Expression reconstruction loss (target must match query_seq length)
        expr_loss = expr_crit(expr_logits.view(-1, n_buckets), expr_seq_target.view(-1))
        
        # KL divergence loss
        kl_loss = kl_divergence_loss(u_mu, u_logvar)
        
        # Total loss (weighted combination with annealed KL weight)
        loss = args.expr_weight * expr_loss + kl_weight * kl_loss

        return loss, expr_loss, kl_loss, u_mu, expr_logits

    for epoch in range(start_epoch, args.n_epochs):
        model.train()
        batch_metrics = {
            'loss': 0, 'expr_loss': 0, 'kl_loss': 0, 'consistency_loss': 0, 'cons_r2': 0,
            'expr_acc': 0, 'expr_top3': 0, 
            'expr_r': 0, 
            # Posterior collapse metrics
            'active_units': 0, 'au_ratio': 0,
            'logvar_mean': 0, 'logvar_max': 0, 'logvar_min': 0,
            'mu_mean': 0, 'mu_std': 0,
            'mean_kl_per_dim': 0, 'max_kl_per_dim': 0,
            'n': 0
        }

        for ii, (gene_seq, expr_seq, batch_ix, pert_ix) in enumerate(loader):
            # Compute KL weight with annealing
            kl_weight = get_kl_weight(global_step, args.start_kl, args.target_kl, args.kl_anneal_steps)
            
            optim.zero_grad()
            gene_seq, expr_seq = gene_seq.to(device), expr_seq.to(device)
            pert_ix, batch_ix = pert_ix.to(device), batch_ix.to(device)

            n_ = int(gene_seq.shape[1] / 2)
            gene_seq1 = gene_seq[:, :n_].clone()
            expr_seq1 = expr_seq[:, :n_].clone()

            gene_seq2 = gene_seq[:, n_:].clone()
            expr_seq2 = expr_seq[:, n_:].clone()

            with torch.amp.autocast(device):
                # Forward pass: split sequence in half, encode each half separately
                # Each half must reconstruct the full sequence
                # Then enforce consistency between the two latent representations
                loss1, expr_loss1, kl_loss1, u_mu1, expr_logits1 = fwd(gene_seq1, expr_seq1, gene_seq, expr_seq, pert_ix, batch_ix, kl_weight)
                loss2, expr_loss2, kl_loss2, u_mu2, expr_logits2 = fwd(gene_seq2, expr_seq2, gene_seq, expr_seq, pert_ix, batch_ix, kl_weight)
                
                # Consistency loss: enforce similar latent representations from both halves
                consistency_loss = F.mse_loss(u_mu1, u_mu2)
                
                loss = loss1 + loss2 + args.consistency_weight * consistency_loss
                expr_loss = expr_loss1 + expr_loss2
                kl_loss = kl_loss1 + kl_loss2
                
                # Compute R² for consistency (explained variance)
                # Flatten both latents and compute how well u_mu2 predicts u_mu1
                # Convert to float64 to prevent overflow
                u_mu1_flat = u_mu1.detach().cpu().numpy().ravel().astype(np.float64)
                u_mu2_flat = u_mu2.detach().cpu().numpy().ravel().astype(np.float64)
                cons_r2 = r2_score(u_mu1_flat, u_mu2_flat)

            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)
            scaler.step(optim)
            scaler.update()
            scheduler.step()
            
            # Update EMA if enabled
            if ema_manager is not None:
                ema_manager.update(model)
            
            # Increment global step counter
            global_step += 1

            with torch.no_grad():
                # Compute metrics on full sequence reconstruction
                # Expression metrics - use full sequence with conditioning variables
                out_full = model(gene_seq, expr_seq, gene_seq, pert_ix, batch_ix)
                expr_logits_full = out_full['expr_logits']
                u_mu_full = out_full['u_mu']
                u_logvar_full = out_full['u_logvar']
                
                expr_pred = expr_logits_full.argmax(dim=-1)
                expr_acc = (expr_pred == expr_seq).float().mean().item()
                expr_top3 = (expr_logits_full.topk(3, dim=-1).indices == expr_seq.unsqueeze(-1)).any(dim=-1).float().mean().item()
                
                # Pearson correlation for expression
                # Convert to float64 to prevent overflow in correlation calculation
                target_flat = expr_seq.cpu().numpy().ravel().astype(np.float64)
                pred_flat = expr_pred.cpu().numpy().ravel().astype(np.float64)
                
                if pred_flat.std() == 0:
                    expr_r = 0.0
                else:
                    expr_r = np.corrcoef(target_flat, pred_flat)[0, 1]
                
                # Posterior collapse metrics
                collapse_metrics = compute_posterior_collapse_metrics(u_mu_full, u_logvar_full, kl_threshold=args.au_threshold)

            batch_metrics['loss'] += loss.item()
            batch_metrics['expr_loss'] += expr_loss.item()
            batch_metrics['kl_loss'] += kl_loss.item()
            batch_metrics['consistency_loss'] += consistency_loss.item()
            batch_metrics['cons_r2'] += cons_r2
            batch_metrics['expr_acc'] += expr_acc
            batch_metrics['expr_top3'] += expr_top3
            batch_metrics['expr_r'] += expr_r
            
            # Accumulate posterior collapse metrics
            for key in collapse_metrics:
                batch_metrics[key] += collapse_metrics[key]
            
            batch_metrics['n'] += 1

            print(f'[E{epoch}/{args.n_epochs}|B{ii}/{len(loader)}] loss:{loss.item():.2f} expr:{expr_loss.item():.2f} kl:{kl_loss.item():.4f} kl_w:{kl_weight:.4f} cons:{consistency_loss.item():.4f} cons_r2:{cons_r2:.3f} AU:{collapse_metrics["active_units"]}/{args.latent_dim}({collapse_metrics["au_ratio"]:.2f}) logvar:[{collapse_metrics["logvar_min"]:.1f},{collapse_metrics["logvar_mean"]:.1f},{collapse_metrics["logvar_max"]:.1f}] expr_acc:{expr_acc:.2f} r:{expr_r:.2f}', end='\r')

            if (ii + 1) % args.save_every == 0:
                n = batch_metrics['n']
                avg_loss = batch_metrics['loss'] / n
                print(f'\n------> Epoch {epoch} | Batch {ii}] Averaged metrics over last {n} batches:')
                print(f'        Loss: total={avg_loss:.4f} expr={batch_metrics["expr_loss"]/n:.4f} kl={batch_metrics["kl_loss"]/n:.6f} cons={batch_metrics["consistency_loss"]/n:.6f} cons_r2={batch_metrics["cons_r2"]/n:.4f}')
                print(f'        Expr: acc={batch_metrics["expr_acc"]/n:.4f} top3={batch_metrics["expr_top3"]/n:.4f} r={batch_metrics["expr_r"]/n:.4f}')
                print(f'        Posterior: AU={batch_metrics["active_units"]/n:.1f}/{args.latent_dim} ({batch_metrics["au_ratio"]/n:.2%}) mean_KL={batch_metrics["mean_kl_per_dim"]/n:.4f} max_KL={batch_metrics["max_kl_per_dim"]/n:.4f}')
                print(f'        Latent stats: mu_mean={batch_metrics["mu_mean"]/n:.3f} mu_std={batch_metrics["mu_std"]/n:.3f} logvar=[{batch_metrics["logvar_min"]/n:.2f}, {batch_metrics["logvar_mean"]/n:.2f}, {batch_metrics["logvar_max"]/n:.2f}]')
                
                checkpointer.save(checkpoint_path, epoch=epoch, best_auroc=-1, loss=avg_loss)
                batch_metrics = {
                    'loss': 0, 'expr_loss': 0, 'kl_loss': 0, 'consistency_loss': 0, 'cons_r2': 0,
                    'expr_acc': 0, 'expr_top3': 0, 
                    'expr_r': 0,
                    # Posterior collapse metrics
                    'active_units': 0, 'au_ratio': 0,
                    'logvar_mean': 0, 'logvar_max': 0, 'logvar_min': 0,
                    'mu_mean': 0, 'mu_std': 0,
                    'mean_kl_per_dim': 0, 'max_kl_per_dim': 0,
                    'n': 0
                }

        print()

    checkpointer.save(checkpoint_path, epoch=args.n_epochs, best_auroc=-1, loss=batch_metrics['loss']/max(batch_metrics['n'],1))
    with open(completion_flag_path, 'w') as f:
        f.write(f'Training completed at epoch {args.n_epochs}\n')
    print(f'Created completion flag: {completion_flag_path}')


