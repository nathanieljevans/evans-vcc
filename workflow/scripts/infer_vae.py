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
from vcc.utils.predict import predict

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
    parser.add_argument('--n_ctrl_samples', type=int, default=3000, help='Number of control (non-targeting) samples to generate')
    parser.add_argument('--how', type=str, default='sample', choices=['mode', 'sample', 'mean'], help='Inference mode: mode (argmax/mode), sample (stochastic), or mean (expectation)')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size for inference (larger = faster, use 256-1024)')
    parser.add_argument('--use_amp', action='store_true', default=True, help='Use automatic mixed precision (faster inference)')
    parser.add_argument('--verbose', action='store_true', default=True, help='Enable verbose output during prediction')
    parser.add_argument('--truncate_val', type=float, default=None, help='Truncate latent variable u to [-truncate_val, truncate_val] to prevent unlikely samples (None = no truncation)')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for sampling (default=1.0). Lower temp = less randomness, higher temp = more randomness. Only applies when how="sample".')

    args = parser.parse_args()
    return args




def main():
    """
    Run perturbation inference using trained VAE model.
    
    New approach using predict.py:
    1. Load validation target genes and n_cells from pert_counts_Validation.csv
    2. Use the predict() function to generate predictions for target genes + control cells
    3. Save results as h5ad file
    4. Validate that total cells < 100000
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
    print(f"Found {len(val_counts)} target genes for inference")
    print(f"Generating {args.n_ctrl_samples} control cells")

    # Load annc (to get gene and batch mappings)
    print("Loading AdataCollection...")
    annc = load_annc(args.vcc_data, nvars=8000, log1p=False)
    print(annc)

    # Load checkpoint
    print("Loading checkpoint...")
    checkpoint_manager = CheckpointManager(model=None, optimizer=None, scaler=None, scheduler=None, annc=annc, model_config=None)
    checkpoint_manager.load_checkpoint(args.checkpoint_path, load_training_state=False, strict=True, model_type='perceiverVAE')
    print(f"Loaded checkpoint from: {args.checkpoint_path}")

    model = checkpoint_manager.model
    model = model.to(device)
    model = model.eval()

    # Get gene names in the proper order
    gene_names = annc.adatas['vcc_train']['adata'].var['index'].values.tolist()
    print(f"Gene sequence length: {len(gene_names)}")
    
    # Get batch index
    if args.batch_name not in annc.token_to_ix:
        raise ValueError(f"Batch name '{args.batch_name}' not found in token vocabulary")
    
    print(f"Using batch: {args.batch_name}")
    
    # Use the predict function to generate all predictions
    print()
    print('-'*100)
    print("Generating all predictions using predict() function...")
    print('-'*100)
    
    try:
        # Call the predict function
        adata_combined = predict(
            targ_counts=val_counts,
            model=model,
            token_to_ix=annc.token_to_ix,
            gene_names=gene_names,
            n_ctrls=args.n_ctrl_samples,
            batch_token=args.batch_name,
            device=device,
            how=args.how,
            batch_size=args.batch_size,
            verbose=args.verbose,
            truncate_val=args.truncate_val,
            temperature=args.temperature
        )
        
        print(f"Generated predictions shape: {adata_combined.shape}")

        #################################################################
        '''# normalize counts
        avg_median_umi = int(val_counts.median_umi_per_cell.mean())
        print(f"Normalizing counts to {avg_median_umi}...", end='')
        sc.pp.normalize_total(adata=adata_combined, 
                              target_sum=avg_median_umi, 
                              inplace=True)
        print("done")

        # log1p the counts 
        '''
        print("Log1p-transforming counts...", end='')
        sc.pp.log1p(adata_combined)
        print("done")
        #################################################################
        
        # Validate total cell count
        total_cells = adata_combined.shape[0]
        if total_cells >= 100000:
            raise ValueError(f"Total cells ({total_cells}) exceeds maximum of 100000. Please reduce n_ctrl_samples or adjust target genes.")
        
        # Save results
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        adata_combined.write(args.output_path)
        print(f"Saved inference results to: {args.output_path}")
        print(f"Final results shape: {adata_combined.shape}")
        print(f"  - Total cells: {total_cells} (< 100000 ✓)")
        
        # Print summary of predictions
        target_gene_counts = adata_combined.obs['target_gene'].value_counts()
        print(f"Prediction summary:")
        for target_gene, count in target_gene_counts.items():
            print(f"  - {target_gene}: {count} cells")
        
        print('-'*100)
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main()


