import scanpy as sc
import numpy as np
import pandas as pd
import sys
import os
import torch
from scipy.sparse import csr_matrix

from vcc.datasets.AdataCollection import AdataCollection
from vcc.models.perceiverVAE import PerceiverVAE
from vcc.proc.CheckpointManager import CheckpointManager
from vcc.proc.load_annc import load_annc

import argparse

def get_args():
    parser = argparse.ArgumentParser(description='Run perturbation inference using trained VAE model')

    # Input arguments
    parser.add_argument('--vcc_data', type=str, required=True, help='Path to VCC data directory')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to trained checkpoint')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save inference results')

    # Data parameters
    parser.add_argument('--max_count', type=int, default=1000, help='Maximum count value')
    parser.add_argument('--batch_name', type=str, default='vcc_train', help='Batch name for inference')

    # Inference parameters
    parser.add_argument('--n_samples', type=int, default=3000, help='Number of samples to generate per perturbation')
    parser.add_argument('--n_ctrl_samples', type=int, default=3000, help='Number of control (non-targeting) samples to generate')
    parser.add_argument('--how', type=str, default='sample', choices=['mle', 'sample', 'expectation'], help='Inference mode: mle, sample, or expected')
    parser.add_argument('--temperature', type=float, default=0.5, help='Temperature for sampling/expected (0.1-1.0, lower is more deterministic)')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size for inference (larger = faster, use 256-1024)')
    parser.add_argument('--use_amp', action='store_true', default=True, help='Use automatic mixed precision (faster inference)')

    args = parser.parse_args()
    return args


def sample_from_vae(model, n_samples, gene_seq, pert_idx, batch_idx, how='sample', 
                    temperature=1.0, device='cuda', batch_size=512, use_amp=True):
    """
    Sample from VAE decoder by drawing from latent space
    
    Args:
        model: Trained PerceiverVAE model
        n_samples: Number of samples to generate
        gene_seq: Gene sequence (shape: [n_genes])
        pert_idx: Perturbation index (scalar)
        batch_idx: Batch index (scalar)
        how: Inference mode ('mle', 'sample', 'expectation')
        temperature: Temperature for sampling
        device: Device to run inference on
        batch_size: Batch size for inference
        use_amp: Use automatic mixed precision
        
    Returns:
        Generated expression matrix (n_samples x n_genes)
    """
    model.eval()
    
    all_samples = []
    n_batches = (n_samples + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in range(n_batches):
            batch_start = i * batch_size
            batch_end = min((i + 1) * batch_size, n_samples)
            current_batch_size = batch_end - batch_start
            
            # Sample from standard normal latent space
            u = torch.randn(current_batch_size, model.latent_dim, 1, device=device)
            
            # Prepare conditioning
            pert_idx_batch = torch.tensor([pert_idx], dtype=torch.long, device=device).unsqueeze(0).expand(current_batch_size, -1)
            batch_idx_batch = torch.tensor([batch_idx], dtype=torch.long, device=device).unsqueeze(0).expand(current_batch_size, -1)
            
            # Prepare gene sequence for decoding (query)
            query_seq = gene_seq.unsqueeze(0).expand(current_batch_size, -1).to(device)
            
            # Run through decoder
            with torch.cuda.amp.autocast(enabled=use_amp):
                # Embed conditioning
                z_pert = model.pert_norm(model.pert_embedding(pert_idx_batch))
                z_batch = model.batch_norm(model.batch_embedding(batch_idx_batch))
                
                # Decode
                z = model.decoder(u, z_pert, z_batch)
                
                # Get expression logits
                expr_logits, _ = model.query_decoder(z, query_seq)
            
            # Sample based on method
            if how == 'mle':
                expr_pred = expr_logits.argmax(dim=-1)
            elif how == 'sample':
                expr_pred = torch.multinomial(
                    torch.softmax(expr_logits / temperature, dim=-1).view(-1, expr_logits.size(-1)),
                    num_samples=1
                ).view(expr_logits.size(0), expr_logits.size(1))
            elif how == 'expectation':
                probs = torch.softmax(expr_logits / temperature, dim=-1)
                expr_pred = (probs * torch.arange(expr_logits.size(-1), device=device).float()).sum(dim=-1)
            else:
                raise ValueError(f"Unknown inference method: {how}")
            
            all_samples.append(expr_pred.cpu().numpy())
    
    return np.concatenate(all_samples, axis=0)


def main():
    """
    Run perturbation inference using trained VAE model.
    
    Approach:
    1. Load validation target genes and n_cells from pert_counts_Validation.csv
    2. For control cells (non-targeting):
       - Sample from standard normal latent space
       - Condition on batch and 'non-targeting' perturbation
       - Generate n_ctrl_samples control cells
    3. For each target gene:
       - Check if gene is in perturbation vocabulary
       - If not in vocabulary, return control-like samples (using 'non-targeting' perturbation)
       - If in vocabulary:
         - Sample from standard normal latent space
         - Condition on batch and gene perturbation
         - Generate n_samples (from pert_counts) perturbed cells
    4. Organize results: control cells + all predicted perturbations
    5. Concatenate all results and save as h5ad file
    6. Validate that total cells < 100000
    """
    args = get_args()

    print()
    print('-'*100)
    print(f"Inference Arguments: {args}")
    print('-'*100)
    print()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load validation gene counts
    val_counts_path = os.path.join(args.vcc_data, 'pert_counts_Validation.csv')
    val_counts = pd.read_csv(val_counts_path)
    target_genes = val_counts['target_gene'].tolist()
    
    # Create a dictionary mapping target_gene -> n_cells
    gene_to_ncells = dict(zip(val_counts['target_gene'], val_counts['n_cells']))
    
    print(f"Found {len(target_genes)} target genes for inference")
    print(f"Generating {args.n_ctrl_samples} control cells")

    # Load training adata
    adata_train_path = os.path.join(args.vcc_data, 'adata_Training.h5ad')
    adata_train = sc.read_h5ad(adata_train_path, backed='r')
    print(f"Loaded training data with shape: {adata_train.shape}")

    # Load annc (to get gene and batch mappings)
    print("Loading AdataCollection...")
    annc = load_annc(args.vcc_data, nvars=8000, log1p=False, get_style='pert_mlm')
    print(annc)

    # Load checkpoint
    print("Loading checkpoint...")
    checkpoint_manager = CheckpointManager(model=None, optimizer=None, scaler=None, scheduler=None, annc=annc, model_config=None)
    checkpoint_manager.load_checkpoint(args.checkpoint_path, load_training_state=False, strict=True)
    print(f"Loaded checkpoint from: {args.checkpoint_path}")

    model = checkpoint_manager.model
    model = model.to(device)
    model = model.eval()

    # Get gene sequence (all genes in order)
    gene_names = annc.get_tokenspace()
    gene_seq = torch.arange(len(gene_names), dtype=torch.long)
    
    # Get batch index
    if args.batch_name not in annc.batch_token_to_ix:
        raise ValueError(f"Batch name '{args.batch_name}' not found in batch vocabulary")
    batch_idx = annc.batch_token_to_ix[args.batch_name]
    
    print(f"Using batch: {args.batch_name} (index: {batch_idx})")
    print(f"Gene sequence shape: {gene_seq.shape}")
    
    # Initialize result collection
    all_predictions = []

    # Generate control cells (inferred from latent space, not sampled from data)
    print()
    print('-'*100)
    print("Generating control cells (non-targeting)...")
    print('-'*100)
    
    if 'non-targeting' not in annc.pert_token_to_ix:
        raise ValueError("'non-targeting' perturbation not found in perturbation vocabulary")
    
    ctrl_pert_idx = annc.pert_token_to_ix['non-targeting']
    
    print(f"Sampling {args.n_ctrl_samples} control cells from latent space...")
    x_ctrl = sample_from_vae(
        model=model,
        n_samples=args.n_ctrl_samples,
        gene_seq=gene_seq,
        pert_idx=ctrl_pert_idx,
        batch_idx=batch_idx,
        how=args.how,
        temperature=args.temperature,
        device=device,
        batch_size=args.batch_size,
        use_amp=args.use_amp
    )
    
    print(f"Generated control cells shape: {x_ctrl.shape}")
    
    # Create AnnData for control cells
    n_ctrl = x_ctrl.shape[0]
    X_ctrl = csr_matrix(x_ctrl)
    obs_ctrl = pd.DataFrame({
        'target_gene': ['non-targeting'] * n_ctrl
    }, index=np.arange(n_ctrl).astype(str))
    var_df = pd.DataFrame(index=gene_names)
    var_df['gene'] = gene_names
    
    adata_ctrl = sc.AnnData(X=X_ctrl, obs=obs_ctrl, var=var_df)

    # Run inference for each target gene
    for i, gene in enumerate(target_genes):
        print()
        print('-'*100)
        print(f"Inferring {i+1}/{len(target_genes)}: {gene}")
        print('-'*100)

        try:
            # Check if gene is in the gene vocabulary
            if gene not in annc.gene_token_to_ix:
                print(f"Warning: Gene {gene} not in gene vocabulary, skipping...")
                continue
            
            # Get n_cells for this specific gene
            n_cells_for_gene = gene_to_ncells[gene]
            print(f"Generating {n_cells_for_gene} cells for {gene}")
            
            # Check if perturbation is in the training set
            if gene not in annc.pert_token_to_ix:
                print(f"Warning: Perturbation {gene} not in training set, returning control-like cells...")
                # Use non-targeting perturbation to generate control-like cells
                pert_idx = ctrl_pert_idx
            else:
                # Use the gene's perturbation index
                pert_idx = annc.pert_token_to_ix[gene]
            
            print(f"Using perturbation index: {pert_idx}")
            
            # Sample from latent space and decode
            print(f"Sampling from latent space...")
            xhat_pert = sample_from_vae(
                model=model,
                n_samples=n_cells_for_gene,
                gene_seq=gene_seq,
                pert_idx=pert_idx,
                batch_idx=batch_idx,
                how=args.how,
                temperature=args.temperature,
                device=device,
                batch_size=args.batch_size,
                use_amp=args.use_amp
            )

            print(f"Generated perturbed shape: {xhat_pert.shape}")

            # Create AnnData for this gene's predictions
            n_pert = xhat_pert.shape[0]

            # Create X as sparse matrix
            X_pert = csr_matrix(xhat_pert)

            # Create obs DataFrame
            obs_data = {
                'target_gene': [gene] * n_pert,
            }
            obs_df = pd.DataFrame(data=obs_data, index=np.arange(n_pert).astype(str))

            # Create var DataFrame
            var_df = pd.DataFrame(index=gene_names)
            var_df['gene'] = gene_names

            # Create AnnData
            adata_gene = sc.AnnData(
                X=X_pert,
                obs=obs_df,
                var=var_df
            )

            all_predictions.append(adata_gene)
            print(f"Successfully inferred {gene}")

        except Exception as e:
            print(f"Error inferring {gene}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Concatenate all results: control cells + all predictions
    if all_predictions:
        print()
        print('-'*100)
        print(f"Creating final AnnData with controls + {len(all_predictions)} gene predictions...")
        
        # Concatenate: controls first, then all predictions
        adata_combined = sc.concat([adata_ctrl] + all_predictions, axis=0, index_unique='-')

        # Validate total cell count
        total_cells = adata_combined.shape[0]
        if total_cells >= 100000:
            raise ValueError(f"Total cells ({total_cells}) exceeds maximum of 100000. Please reduce n_ctrl_samples or adjust target genes.")
        
        # Save results
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        adata_combined.write(args.output_path)
        print(f"Saved inference results to: {args.output_path}")
        print(f"Final results shape: {adata_combined.shape}")
        print(f"  - Control cells: {n_ctrl}")
        print(f"  - Predicted cells: {adata_combined.shape[0] - n_ctrl} ({len(all_predictions)} genes)")
        print(f"  - Total cells: {total_cells} (< 100000 ✓)")
        print('-'*100)
    else:
        print("No results to save!")

if __name__ == "__main__":
    main()


