import argparse
from vcc.proc.load_annc import load_annc
import torch
from vcc.proc.CheckpointManager import CheckpointManager
from vcc.models.cfMLM import cfMLM
import numpy as np
from sklearn.metrics import roc_auc_score, r2_score
import time
import math

def top_at_k(logits, labels, k=100):
    """
    Compute Top@K accuracy for perturbation prediction.

    Args:
        logits: [batch_size, seq_len] - predicted logits for each position
        labels: [batch_size, seq_len] - one-hot labels for perturbed positions
        k: int - number of top positions to consider

    Returns:
        float: fraction of samples with positive examples where the true perturbed position is in the top K predicted positions.
               Returns NaN if no samples have positive examples.
    """
    batch_size = logits.shape[0]
    accuracies = []

    for i in range(batch_size):
        # Get top k indices for this sample
        _, topk_indices = logits[i].topk(k)

        # Get positive indices (perturbed positions)
        positive_indices = torch.nonzero(labels[i] > 0).squeeze()

        if positive_indices.numel() == 0:
            # No positive example in this sample, skip this sample
            continue

        # Ensure positive_indices is 1-dimensional for torch.isin
        if positive_indices.dim() == 0:
            positive_indices = positive_indices.unsqueeze(0)

        # Check if any positive position is in the top K
        matches = torch.isin(positive_indices, topk_indices)
        accuracy = 1.0 if matches.any() else 0.0
        accuracies.append(accuracy)

    return sum(accuracies) / len(accuracies) if accuracies else float('nan')

class RunningMeanMetric: 
    def __init__(self, name, k=50):
        self.name = name
        self.values = []
        self.k = k

    def update(self, value):
        self.values.append(value)
        if len(self.values) > self.k:
            self.values.pop(0)
    
    def get(self):
        if len(self.values) == 0:
            return float('nan')
        else:   
            return np.mean(self.values)


################################################################################################################

def get_args():

    parser = argparse.ArgumentParser()

    # Data arguments
    parser.add_argument('--vcc_data', type=str, required=True,
                       help='Path to VCC data file')
    parser.add_argument('--seq_len', type=int, default=1024,
                       help='Sequence length for gene tokens')

    # Model architecture arguments
    parser.add_argument('--n_layers', type=int, default=6,
                       help='Number of transformer layers')
    parser.add_argument('--n_heads', type=int, default=4,
                       help='Number of attention heads')
    parser.add_argument('--d_gene', type=int, default=112,
                       help='Gene embedding dimension')
    parser.add_argument('--d_batch', type=int, default=8,
                       help='Batch embedding dimension')
    parser.add_argument('--d_expr', type=int, default=8,
                       help='Expression embedding dimension')
    parser.add_argument('--d_ff', type=int, default=1024,
                       help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    parser.add_argument('--grl_lambda', type=float, default=0.0,
                       help='Gradient reversal layer lambda')

    # Training arguments
    parser.add_argument('--est_pos_freq', type=float, default=0.01,
                       help='Estimated positive frequency for class weighting')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--n_epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--running_k', type=int, default=50,
                       help='Number of running mean values to keep')
    parser.add_argument('--mask_prob', type=float, default=0.15,
                       help='Mask probability for MLM')
    parser.add_argument('--batch_size', type=int, default=120,
                       help='Batch size')
    parser.add_argument('--num_workers', type=int, default=5,
                       help='Number of data loader workers')
    parser.add_argument('--warmup_batches', type=int, default=250,
                       help='Number of warmup batches')

    # Checkpointing arguments
    parser.add_argument('--start_lr', type=float, default=1e-5,
                       help='Starting learning rate for warmup')
    parser.add_argument('--load_from_checkpoint', action='store_true',
                       help='Load from checkpoint if available')
    parser.add_argument('--ckpt_dir', type=str, default='./checkpoints',
                       help='Checkpoint directory')
    parser.add_argument('--exp_name', type=str, default='cfMLM',
                       help='Experiment name')
    parser.add_argument('--save_every', type=int, default=100,
                       help='Save checkpoint every N batches')

    args = parser.parse_args()
    return args 





if __name__ == "__main__": 

    args = get_args() 

    print() 
    print('-'*100)
    print(args)
    print('-'*100)
    print()

    annc = load_annc(args.vcc_data, args.seq_len, get_style='cf_mlm')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_config = {
        'n_gene': len(annc.get_tokenspace()), 
        'n_batch': annc.get_n_batches(),
        'n_layers': args.n_layers, 
        'n_heads': args.n_heads, 
        'd_gene': args.d_gene,
        'd_batch': args.d_batch,
        'd_expr': args.d_expr,
        'd_ff': args.d_ff, 
        'dropout': args.dropout, 
        'grl_lambda': args.grl_lambda
    }

    training_config = {
        'pos_weight': 1 / args.est_pos_freq - 1,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'n_epochs': args.n_epochs,
        'mask_prob': args.mask_prob,
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'warmup_batches': args.warmup_batches
    }

    model = cfMLM(**model_config)

    print('# params: ', sum(p.numel() for p in model.parameters()))

    optim = torch.optim.AdamW(model.parameters(), 
                            lr=training_config['lr'], 
                            weight_decay=training_config['weight_decay'])

    # Class weights for extreme imbalance (positive class proportion ~ 0.0001)
    pos_weight = torch.tensor([training_config['pos_weight']], device=device)  # Weight for positive class
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    mse = torch.nn.MSELoss()
    ce = torch.nn.CrossEntropyLoss()  # For batch classification

    # AMP scaler for mixed precision
    scaler = torch.amp.GradScaler(device)

    # linear warmup with PyTorch LambdaLR (per-batch)
    start_factor = args.start_lr / training_config['lr']
    warmup_batches = training_config['warmup_batches']
    lr_lambda = (lambda step: start_factor + (1 - start_factor) * min(step, warmup_batches) / warmup_batches) if warmup_batches > 0 else (lambda step: 1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_lambda)

    loader = torch.utils.data.DataLoader(annc, 
                                        batch_size=training_config['batch_size'], 
                                        shuffle=True, 
                                        num_workers=training_config['num_workers'])

    checkpoint_manager = CheckpointManager(model, optim, scaler, scheduler, annc, model_config)

    # Initialize start_epoch
    start_epoch = 0

    # Check if training is already complete
    import os
    completion_flag_path = f'{args.ckpt_dir}/{args.exp_name}.train_mlm_complete'
    checkpoint_exists = os.path.exists(f'{args.ckpt_dir}/{args.exp_name}_checkpoint.pth')

    if os.path.exists(completion_flag_path):
        print('Training already complete (completion flag exists)')
        print(f'Completion flag: {completion_flag_path}')
        exit()

    if args.load_from_checkpoint and checkpoint_exists:
        print('Loading checkpoint')
        checkpoint_info = checkpoint_manager.load_checkpoint(f'{args.ckpt_dir}/{args.exp_name}_checkpoint.pth', load_training_state=True)
        start_epoch = checkpoint_info.get('epoch', 0)

        if start_epoch >= training_config['n_epochs']:
            print('Epoch limit reached, stopping training')
            # Create completion flag
            with open(completion_flag_path, 'w') as f:
                f.write(f'Early stopping, likely epoch limit was changed.')
            exit()

        print(f'Resuming from epoch {start_epoch}')
    elif not checkpoint_exists:
        print('No existing checkpoint found, starting fresh training')

    checkpoint_manager.to_(device)

    print()
    print('-'*100)
    print('Training loop')
    print('-'*100)
    print()

    # Initialize running mean metrics
    running_loss = RunningMeanMetric('loss', k=args.running_k)
    running_mse = RunningMeanMetric('mse', k=args.running_k)
    running_r2 = RunningMeanMetric('r2', k=args.running_k)
    running_auroc = RunningMeanMetric('auroc', k=args.running_k)
    running_top100 = RunningMeanMetric('top100', k=args.running_k)
    running_batch_ce = RunningMeanMetric('batch_ce', k=args.running_k)
    running_batch_acc = RunningMeanMetric('batch_acc', k=args.running_k)

    ############################################################
    # Training loop
    ############################################################

    # check dropout and weight decay
    print(f'Dropout: {model.dropout}')
    print(f'Weight decay: {training_config["weight_decay"]}')

    for epoch in range(start_epoch, training_config['n_epochs']):

        model.train()

        total_loss = 0
        total_mse = 0
        total_r2 = 0
        total_auroc = 0
        total_batch_ce = 0
        total_batch_acc = 0
        total_top100 = 0
        n_batches = 0
        n_top100_valid = 0

        tic = time.time()
        for batch_idx, (x_expr, seq, batch, y_pert) in enumerate(loader):
            batch_time = time.time() - tic
            tic = time.time()

            x_expr = x_expr.to(device)
            seq = seq.to(device)
            batch = batch.to(device)
            y_pert = y_pert.to(device)

            batch_size, seq_len = seq.shape

            mask = torch.rand(batch_size, seq_len, device=device) < training_config['mask_prob']

            x_masked = x_expr.clone()
            x_masked[mask] = 0

            # Forward pass with AMP
            with torch.amp.autocast('cuda'):
                xhat_expr, yhat_pert, yhat_batch = model(seq, x_masked, batch, mask=mask)

                # Expression loss (only on masked positions)
                if mask.any():
                    expr_loss = mse(xhat_expr[mask], x_expr[mask])

                    # Calculate R² for masked positions
                    with torch.no_grad():
                        if mask.sum() > 1:  # Need at least 2 samples for R²
                            xx = x_expr[mask].cpu().numpy()
                            yy = xhat_expr[mask].detach().cpu().numpy()
                            # fill nan with 0
                            xx[np.isnan(xx)] = 0
                            yy[np.isnan(yy)] = 0
                            r2 = r2_score(xx, yy)
                        else:
                            r2 = 0.0
                else:
                    expr_loss = torch.tensor(0.0, device=device)
                    r2 = 0.0

                # Perturbation classification loss
                pert_loss = bce(yhat_pert.view(-1), y_pert.view(-1).float())

                # Batch classification loss (adversarial - should be hard to predict)
                # Expand batch labels to match sequence length: [batch_size] -> [batch_size, seq_len]
                batch_expanded = batch.expand(-1, seq_len).contiguous() # .unsqueeze(1)
                batch_loss = ce(yhat_batch.view(-1, yhat_batch.size(-1)), batch_expanded.view(-1))

                # Total loss
                loss = expr_loss + pert_loss + batch_loss

            # Calculate metrics
            with torch.no_grad():
                # AUROC for perturbation classification
                try:
                    y_pert_flat = y_pert.view(-1).cpu().numpy()
                    yhat_pert_flat = torch.sigmoid(yhat_pert).view(-1).detach().cpu().numpy()
                    if len(np.unique(y_pert_flat)) > 1:  # Need both classes for AUROC
                        auroc = roc_auc_score(y_pert_flat, yhat_pert_flat)
                    else:
                        auroc = 0.5
                except:
                    auroc = 0.5

                # Batch classification accuracy (should be low due to adversarial training)
                batch_pred = yhat_batch.argmax(dim=-1)  # [batch_size, seq_len]
                batch_acc = (batch_pred == batch_expanded).float().mean().item()

                # Top@100 for perturbation prediction
                top100_acc = top_at_k(yhat_pert, y_pert.float(), k=100)

            # Backward pass with AMP
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optim)
            scaler.update()

            # Scheduler step per batch (after optimizer step)
            scheduler.step()

            # Update metrics
            total_loss += loss.item()
            total_mse += expr_loss.item()
            total_r2 += r2
            total_auroc += auroc
            total_batch_ce += batch_loss.item()
            total_batch_acc += batch_acc
            if not math.isnan(top100_acc):
                total_top100 += top100_acc
                n_top100_valid += 1
            n_batches += 1

            # Update running means
            running_loss.update(loss.item())
            running_mse.update(expr_loss.item())
            running_r2.update(r2)
            running_auroc.update(auroc)
            running_batch_ce.update(batch_loss.item())
            running_batch_acc.update(batch_acc)
            if not math.isnan(top100_acc):
                running_top100.update(top100_acc)

            # Print progress with running means
            print(f'Batch {batch_idx+1}/{len(loader)} | R. Mean >>  Loss: {running_loss.get():.4f} | MSE: {running_mse.get():.4f} | R²: {running_r2.get():.4f} | AUROC: {running_auroc.get():.4f} | top@100: {running_top100.get():.3f} | Batch_CE: {running_batch_ce.get():.4f} | Batch_Acc: {running_batch_acc.get():.4f} | Time: {batch_time:.4f}s | LR: {scheduler.get_last_lr()[0]:.2E} |', end='\r')

            if ((batch_idx + 1) % args.save_every) == 0:
                checkpoint_manager.save(f'{args.ckpt_dir}/{args.exp_name}_checkpoint.pth', epoch + 1, total_auroc / n_batches, total_loss / n_batches)

        full_loss = total_loss / n_batches
        mse_loss = total_mse / n_batches
        r2 = total_r2 / n_batches
        auroc = total_auroc / n_batches
        batch_ce_loss = total_batch_ce / n_batches
        batch_acc = total_batch_acc / n_batches
        top100 = total_top100 / n_top100_valid if n_top100_valid > 0 else float('nan')

        # Print epoch summary
        top100_str = f'{top100:.4f}' if not math.isnan(top100) else 'nan'
        print(f'Epoch {epoch+1} ----------> loss: {full_loss:.4f} | mse: {mse_loss:.4f} | r2: {r2:.4f} | auroc: {auroc:.4f} | batch_ce: {batch_ce_loss:.4f} | batch_acc: {batch_acc:.4f} | top100: {top100_str}')

    # Save final checkpoint after all epochs complete
    final_epoch = training_config['n_epochs']
    checkpoint_manager.save(f'{args.ckpt_dir}/{args.exp_name}_checkpoint.pth', final_epoch, auroc, full_loss)

    # Create completion flag
    import os
    flag_path = f'{args.ckpt_dir}/{args.exp_name}.train_mlm_complete'
    with open(flag_path, 'w') as f:
        f.write(f'Training completed at epoch {final_epoch}\n')
        f.write(f'Final AUROC: {auroc:.4f}\n')
        f.write(f'Final loss: {full_loss:.4f}\n')
    print(f'Created completion flag: {flag_path}')
