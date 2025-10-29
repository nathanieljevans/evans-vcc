import argparse
import torch
import torch.nn as nn
import numpy as np
import os
from torch.utils.data import DataLoader, Dataset
from vcc.proc.load_annc import load_annc
from vcc.proc.DiffusionProcess import DiffusionProcess
from vcc.models.GeneceiverIO import GeneceiverIO
from vcc.proc.CheckpointManager import CheckpointManager
from vcc.utils.EMAManager import EMAManager
from sklearn.metrics import r2_score

# raises CUDA_LAUNCH_BLOCKING error if not set
import os 
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

class DiffIODataset(Dataset):
    def __init__(self, annc, diffusion_process, step_range, max_count):
        self.annc = annc
        self.diffusion_process = diffusion_process
        self.step_range = step_range
        self.max_count = max_count

    def __len__(self):
        return len(self.annc)

    def __getitem__(self, idx):
        """
        Returns gene_seq, x_n-1 (clean/less noisy), x_n (noisy), batch_ix, pert_ix
        Model will be trained to predict x_n-1 from x_n (denoising)
        """
        x, gene_seq, batch_ix, pert_ix = self.annc[idx]
        expr_seq_clean = torch.clamp(x, 0, self.max_count).long()
        
        # Sample random number of diffusion steps
        if self.step_range[1] == self.step_range[0]:
            steps = self.step_range[0]
        else:
            steps = np.random.randint(self.step_range[0], self.step_range[1])

        prob_no_change = np.random.uniform(0, 1)
        max_change = np.random.uniform(0, self.max_count)
        
        # Run diffusion process: returns (x_n-1, x_n)
        # x_n-1 is the target (less noisy), x_n is the input (more noisy)
        expr_seq_target, expr_seq_noisy = self.diffusion_process.diffusion(expr_seq_clean, 
                                                                           steps=steps,
                                                                           prob_no_change = prob_no_change, 
                                                                           max_change = max_change)
        
        return gene_seq, expr_seq_target, expr_seq_noisy, batch_ix, pert_ix

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vcc_data', type=str, required=True)
    parser.add_argument('--nvars', type=int, default=8000)
    parser.add_argument('--batch_size', type=int, default=50)
    parser.add_argument('--num_workers', type=int, default=20)
    parser.add_argument('--max_count', type=int, default=1000)
    parser.add_argument('--max_change', type=int, default=100, help='Maximum count change per diffusion step')
    parser.add_argument('--binomial_prob', type=float, default=0.5, help='Probability for binomial noise sampling')
    parser.add_argument('--step_range_min', type=int, default=1)
    parser.add_argument('--step_range_max', type=int, default=500)
    parser.add_argument('--prob_no_change', type=float, default=0.1, help='Probability of no change at each step')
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
    parser.add_argument('--bert_parameter_decays', action='store_true', help='Use BERT-style parameter decay grouping (no decay for LayerNorm and biases)')
    parser.add_argument('--ema', action='store_true', help='Enable EMA (Exponential Moving Average) for model weights')
    parser.add_argument('--ema_decay', type=float, default=0.9999, help='EMA decay factor (closer to 1.0 = slower, smoother updates)')
    parser.add_argument('--load_from_checkpoint', action='store_true')
    parser.add_argument('--ckpt_dir', type=str, default='./checkpoints')
    parser.add_argument('--exp_name', type=str, default='diff_io')
    parser.add_argument('--save_every', type=int, default=1000)
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    print('-'*100)
    print(args)
    print('-'*100)

    annc = load_annc(args.vcc_data, nvars=args.nvars, log1p=False, get_style='pert_mlm')
    n_buckets = args.max_count + 1
    diffusion_process = DiffusionProcess(
        max_change=args.max_change, 
        binomial_prob=args.binomial_prob, 
        prob_no_change=args.prob_no_change, 
        max_count=args.max_count
    )
    dataset = DiffIODataset(annc, diffusion_process, (args.step_range_min, args.step_range_max), args.max_count)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True if args.num_workers > 0 else False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Note: n_genes and n_perts are now separate vocabularies
    # n_genes contains only gene tokens, n_perts contains only perturbation tokens
    model_config = {
        'n_genes': annc.get_n_genes(),  # Gene vocabulary size (genes + 'non-targeting')
        'n_expr': n_buckets,
        'n_perts': annc.get_n_perts(),  # Perturbation vocabulary size (separate from genes)
        'n_batches': annc.get_n_batches(),
        'n_latents': args.n_latents,
        'd_model': args.d_model,
        'n_layers': args.n_layers,
        'n_heads': args.n_heads,
        'd_ff': args.d_ff,
        'dropout': args.dropout
    }

    model = GeneceiverIO(**model_config).to(device)
    print('# params:', sum(p.numel() for p in model.parameters()))

    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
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

    completion_flag_path = f'{args.ckpt_dir}/{args.exp_name}.train_diff_io_complete'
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

    for epoch in range(start_epoch, args.n_epochs):
        model.train()
        batch_metrics = {'loss': 0, 'acc': 0, 'top3': 0, 'r': 0, 'delta_r': 0, 'delta_r2': 0, 'n': 0}

        for ii, (gene_seq, expr_seq_target, expr_seq_noisy, batch_ix, pert_ix) in enumerate(loader):
            optim.zero_grad()
            gene_seq, expr_seq_target, expr_seq_noisy = gene_seq.to(device), expr_seq_target.to(device), expr_seq_noisy.to(device)
            pert_ix, batch_ix = pert_ix.to(device), batch_ix.to(device)

            with torch.amp.autocast(device):
                # Input is noisy data, target is less noisy data (denoising step)
                out = model(gene_seq, expr_seq_noisy, pert_ix, batch_ix, gene_seq)
                loss = crit(out.view(-1, n_buckets), expr_seq_target.view(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optim)
            scaler.update()
            scheduler.step()
            
            # Update EMA if enabled
            if ema_manager is not None:
                ema_manager.update(model)

            with torch.no_grad():
                acc = (out.argmax(dim=-1) == expr_seq_target).float().mean().item()
                top3 = (out.topk(3, dim=-1).indices == expr_seq_target.unsqueeze(-1)).any(dim=-1).float().mean().item()
                
                # Compute Pearson correlation with NaN handling (zero variance -> r=0)
                target_flat = expr_seq_target.cpu().numpy().ravel()
                pred_flat = out.argmax(dim=-1).cpu().numpy().ravel()

                if pred_flat.std() == 0:
                    r = 0.0
                else:
                    r = np.corrcoef(target_flat, pred_flat)[0,1]
                
                delta = expr_seq_target - expr_seq_noisy
                delta_hat = out.argmax(dim=-1) - expr_seq_noisy
                delta_flat = delta.cpu().numpy().ravel()
                delta_hat_flat = delta_hat.cpu().numpy().ravel()

                if delta_hat_flat.std() == 0:
                    r_delta = 0.0
                    r2_delta = 0.0
                else:
                    r_delta = np.corrcoef(delta_flat, delta_hat_flat)[0,1]
                    r2_delta = r2_score(delta_flat, delta_hat_flat)

            batch_metrics['loss'] += loss.item()
            batch_metrics['acc'] += acc
            batch_metrics['top3'] += top3
            batch_metrics['r'] += r
            batch_metrics['delta_r'] += r_delta
            batch_metrics['delta_r2'] += r2_delta
            batch_metrics['n'] += 1

            print(f'[E{epoch}/{args.n_epochs}|B{ii}/{len(loader)}] loss:{loss.item():.2f} acc:{acc:.2f} top3:{top3:.2f} r:{r:.2f} Δr:{r_delta:.2f} Δr2:{r2_delta:.2f} lr:{optim.param_groups[0]["lr"]:.2E}', end='\r')

            if (ii + 1) % args.save_every == 0:
                avg_loss = batch_metrics['loss'] / batch_metrics['n']
                print(f'------> Epoch {epoch} | Batch {ii}] Avg: loss:{avg_loss:.4f} acc:{batch_metrics["acc"]/batch_metrics["n"]:.4f} top3:{batch_metrics["top3"]/batch_metrics["n"]:.4f} r:{batch_metrics["r"]/batch_metrics["n"]:.4f} Δr:{batch_metrics["delta_r"]/batch_metrics["n"]:.4f} Δr2:{batch_metrics["delta_r2"]/batch_metrics["n"]:.4f}')
                checkpointer.save(checkpoint_path, epoch=epoch, best_auroc=-1, loss=avg_loss)
                batch_metrics = {'loss': 0, 'acc': 0, 'top3': 0, 'r': 0, 'delta_r': 0, 'delta_r2': 0, 'n': 0}

        print()

    checkpointer.save(checkpoint_path, epoch=args.n_epochs, best_auroc=-1, loss=batch_metrics['loss']/max(batch_metrics['n'],1))
    with open(completion_flag_path, 'w') as f:
        f.write(f'Training completed at epoch {args.n_epochs}\n')
    print(f'Created completion flag: {completion_flag_path}')

