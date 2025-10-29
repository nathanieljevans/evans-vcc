import scanpy as sc
import numpy as np
import pandas as pd
import sys
import os
import torch
from scipy.sparse import csr_matrix

from vcc.datasets.AdataCollection import AdataCollection
from vcc.models.GeneceiverIO import GeneceiverIO
from vcc.proc.CheckpointManager import CheckpointManager
from vcc.proc.load_annc import load_annc
from vcc.proc.DiffusionProcess import DiffusionProcess
from vcc.utils.predict import predict

import argparse

def get_args():
    parser = argparse.ArgumentParser(description='Run perturbation inference using trained DiffIO model')

    # Input arguments
    parser.add_argument('--vcc_data', type=str, required=True, help='Path to VCC data directory')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to trained checkpoint')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save inference results')

    # Data parameters
    parser.add_argument('--max_count', type=int, default=1000, help='Maximum count value')
    parser.add_argument('--batch_name', type=str, default='vcc_train', help='Batch name for inference')

    # Inference parameters
    parser.add_argument('--n_ctrls', type=int, default=3000, help='Number of control cells to sample (should be >= max(n_cells) from validation counts)')
    parser.add_argument('--how', type=str, default='sample', choices=['mle', 'sample', 'expectation'], help='Inference mode: mle, sample, or expected')
    parser.add_argument('--temperature', type=float, default=0.5, help='Temperature for sampling/expected (0.1-1.0, lower is more deterministic)')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size for inference (larger = faster, use 256-1024)')
    parser.add_argument('--inference_steps', type=int, default=1, help='Number of refinement steps (1 for OT, 5-20 for diffusion)')
    parser.add_argument('--use_amp', action='store_true', default=True, help='Use automatic mixed precision (faster inference)')
    
    # Diffusion parameters (only used if use_diffusion=True)
    parser.add_argument('--use_diffusion', action='store_true', default=False, help='Use diffusion process (add noise before denoising)')
    parser.add_argument('--max_change', type=int, default=100, help='Maximum count change per diffusion step (must match training)')
    parser.add_argument('--binomial_prob', type=float, default=0.5, help='Probability for binomial noise sampling (must match training)')
    parser.add_argument('--prob_no_change', type=float, default=0.1, help='Probability of no change at each step (must match training)')

    args = parser.parse_args()
    return args


def main():
    """
    Run perturbation inference using trained DiffIO model.
    
    Approach:
    1. Load validation target genes and n_cells from pert_counts_Validation.csv
    2. Sample n_ctrls control cells (>= max(n_cells)) once with ALL genes using sample_ctrls()
    3. For each target gene:
       - Get specific n_cells for this gene from pert_counts_Validation.csv
       - Subsample n_cells from the n_ctrls control cells
       - Create a perturbation sequence using the gene's token index
       - Predict perturbed expression by passing subsampled control expr + perturbation token
    4. Organize results: control cells (n_ctrls once) + all predicted perturbations
    5. Concatenate all results and save as h5ad file
    6. Validate that total cells < 100000
    
    Key differences from infer_cf_mlm:
    - Uses sample_ctrls() instead of sample_pert() (no perturbed cells in validation)
    - Samples n_ctrls once, then subsamples for each target gene based on pert_counts
    - Uses all genes from adata without subsampling
    - Creates pert_seq dynamically for each target gene
    - Control cells included only once (not duplicated per target gene)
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
    max_n_cells = val_counts['n_cells'].max()
    
    print(f"Found {len(target_genes)} target genes for inference")
    print(f"Max n_cells required: {max_n_cells}")
    print(f"Sampling n_ctrls: {args.n_ctrls}")
    
    # Validate n_ctrls is sufficient
    if args.n_ctrls < max_n_cells:
        raise ValueError(f"n_ctrls ({args.n_ctrls}) must be >= max(n_cells) ({max_n_cells})")

    # Load training adata
    adata_train_path = os.path.join(args.vcc_data, 'adata_Training.h5ad')
    adata_train = sc.read_h5ad(adata_train_path, backed='r')
    print(f"Loaded training data with shape: {adata_train.shape}")

    # Load annc (to get gene and batch mappings)
    # Note: nvars value doesn't matter here since we'll use sample_ctrls which returns all genes
    # Setting to 8000 as an arbitrary value for internal AdataCollection initialization
    print("Loading AdataCollection...")
    annc = load_annc(args.vcc_data, nvars=8000, log1p=False, get_style='pert_mlm')
    print(annc)
    
    # Initialize diffusion process (only if use_diffusion is True)
    if args.use_diffusion:
        print("Initializing DiffusionProcess...")
        diffusion_process = DiffusionProcess(
            max_change=args.max_change,
            binomial_prob=args.binomial_prob,
            prob_no_change=args.prob_no_change,
            max_count=args.max_count
        )
        print(f"Diffusion parameters: max_change={args.max_change}, binomial_prob={args.binomial_prob}, prob_no_change={args.prob_no_change}")
    else:
        diffusion_process = None
        print("Diffusion process disabled (direct OT inference)")
    
    print(f"Inference method: {args.how}, temperature: {args.temperature}, steps: {args.inference_steps}")

    # Load checkpoint
    print("Loading checkpoint...")
    checkpoint_manager = CheckpointManager(model=None, optimizer=None, scaler=None, scheduler=None, annc=annc, model_config=None)
    checkpoint_manager.load_checkpoint(args.checkpoint_path, load_training_state=False, strict=True)
    print(f"Loaded checkpoint from: {args.checkpoint_path}")

    model = checkpoint_manager.model
    model = model.to(device)
    model = model.eval()

    # Sample control cells once (will subsample for each target gene)
    print("Sampling control cells...")
    gene_seq, batch_seq, expr_seq = annc.sample_ctrls(
        args.batch_name,
        n_obs=args.n_ctrls,
        max_count=args.max_count
    )
    print(f"Sampled {expr_seq.size(0)} control cells with {expr_seq.size(1)} genes")
    
    # Get gene names for creating AnnData later
    gene_names = [annc.get_tokenspace()[idx] for idx in gene_seq[0].tolist()]
    
    # Store control cells once (to avoid duplication)
    x_ctrl = expr_seq.cpu().numpy()
    
    # Initialize result collection for predictions only
    all_predictions = []

    # Run inference for each gene
    for i, gene in enumerate(target_genes):
        print('-'*100)
        print(f"Inferring {i+1}/{len(target_genes)}: {gene}")
        print('-'*100)

        try:
            # Check if gene is in the vocabulary
            if gene not in annc.gene_token_to_ix:
                print(f"Warning: Gene {gene} not in gene vocabulary, skipping...")
                continue
            
            # Get n_cells for this specific gene
            n_cells_for_gene = gene_to_ncells[gene]
            print(f"Using {n_cells_for_gene} cells for {gene}")
            
            # Subsample n_cells from the n_ctrls
            subsample_indices = torch.randperm(args.n_ctrls)[:n_cells_for_gene]
            gene_seq_sub = gene_seq[subsample_indices]
            batch_seq_sub = batch_seq[subsample_indices]
            expr_seq_sub = expr_seq[subsample_indices]
            
            # Check if perturbation is in the training set
            if gene not in annc.pert_token_to_ix:
                print(f"Warning: Perturbation {gene} not in training set, returning controls...")
                # Return control cells instead of predictions
                xhat_pert = expr_seq_sub.cpu().numpy()
            else:
                # Create perturbation sequence for this target gene using separate pert vocabulary
                pert_token_ix = torch.tensor([annc.pert_token_to_ix[gene]], dtype=torch.long)
                pert_seq = pert_token_ix.view(1, -1).expand(n_cells_for_gene, -1)
                
                print(f"Created perturbation sequence for {gene} (pert_index: {pert_token_ix.item()})")

                # Predict perturbed expression using the subsampled control cells
                print("Predicting perturbed expression...")
                pert_xhat = predict(
                    model, 
                    gene_seq_sub, 
                    expr_seq_sub,  # Use subsampled control cells as input
                    pert_seq, 
                    batch_seq_sub,
                    inference_steps=args.inference_steps,
                    diffusion_process=diffusion_process,  # None for OT, DiffusionProcess for denoising
                    how=args.how,  # 'mle', 'sample', or 'expected'
                    device=device, 
                    batch_size=args.batch_size,
                    temperature=args.temperature,
                    use_amp=args.use_amp,  # Enable mixed precision
                    verbose=True
                )

                # Convert to numpy array
                xhat_pert = pert_xhat.cpu().numpy()

            print(f"Predicted perturbed shape: {xhat_pert.shape}")

            # Create AnnData for this gene's predictions only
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

    # Concatenate all results: control cells (once) + all predictions
    if all_predictions:
        print()
        print('-'*100)
        print(f"Creating final AnnData with controls + {len(all_predictions)} gene predictions...")
        
        # Create AnnData for control cells
        n_ctrl = x_ctrl.shape[0]
        X_ctrl = csr_matrix(x_ctrl)
        obs_ctrl = pd.DataFrame({
            'target_gene': ['non-targeting'] * n_ctrl
        }, index=np.arange(n_ctrl).astype(str))
        var_df = pd.DataFrame(index=gene_names)
        var_df['gene'] = gene_names
        
        adata_ctrl = sc.AnnData(X=X_ctrl, obs=obs_ctrl, var=var_df)
        
        # Concatenate: controls first, then all predictions
        adata_combined = sc.concat([adata_ctrl] + all_predictions, axis=0, index_unique='-')

        # Validate total cell count
        total_cells = adata_combined.shape[0]
        if total_cells >= 100000:
            raise ValueError(f"Total cells ({total_cells}) exceeds maximum of 100000. Please reduce n_ctrls or adjust target genes.")
        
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
