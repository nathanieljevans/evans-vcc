import scanpy as sc
import numpy as np
import pandas as pd
import sys
import os
import torch
from scipy.sparse import csr_matrix

from vcc.datasets.AdataCollection import AdataCollection
from vcc.models.cfMLM import cfMLM
from vcc.proc.CheckpointManager import CheckpointManager
from vcc.proc.InferenceManager import InferenceManager
from vcc.proc.load_annc import load_annc

import argparse

def get_args():
    parser = argparse.ArgumentParser(description='Run perturbation inference using trained cfMLM model')

    # Input arguments
    parser.add_argument('--vcc_data', type=str, required=True, help='Path to VCC data directory')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to trained checkpoint')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save inference results')

    # Inference parameters
    parser.add_argument('--n_cells', type=int, default=4, help='Number of cells to infer per gene')
    parser.add_argument('--batch_name', type=str, default='vcc_train', help='Batch name for inference')
    parser.add_argument('--iters', type=int, default=10, help='Number of optimization iterations')
    parser.add_argument('--lr', type=float, default=5e-3, help='Learning rate for optimization')
    parser.add_argument('--optim', type=str, default='Adam', help='Optimizer type')
    parser.add_argument('--non_target_penalty', type=float, default=1, help='Non-target penalty weight')
    parser.add_argument('--l1_penalty', type=float, default=1e-2, help='L1 penalty weight')
    parser.add_argument('--l2_penalty', type=float, default=1e-2, help='L2 penalty weight')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout rate')
    parser.add_argument('--seq_len', type=int, default=1024, help='Sequence length')

    args = parser.parse_args()
    return args

def main():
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
    print(f"Found {len(target_genes)} target genes for inference")

    # Load training adata
    adata_train_path = os.path.join(args.vcc_data, 'adata_Training.h5ad')
    adata_train = sc.read_h5ad(adata_train_path, backed='r')
    print(f"Loaded training data with shape: {adata_train.shape}")

    # Load checkpoint
    checkpoint_manager = CheckpointManager(model=None, optimizer=None, scaler=None, scheduler=None, annc=None, model_config=None)
    checkpoint_manager.load_checkpoint(args.checkpoint_path)
    print(f"Loaded checkpoint from: {args.checkpoint_path}")

    # Create InferenceManager
    IM = InferenceManager(
        model=checkpoint_manager.model,
        device=device,
        adata=adata_train,
        gene2ix=checkpoint_manager.annc.gene_token_to_ix,
        batch2ix=checkpoint_manager.annc.batch_token_to_ix,
        seq_len=args.seq_len
    )

    # Initialize result collection
    all_results = []

    # Run inference for each gene
    for i, gene in enumerate(target_genes):
        print('-'*100)
        print(f"Inferring {i+1}/{len(target_genes)}: {gene}")
        print('-'*100)

        try:
            # Run inference
            xhat_pert, x_ctrl = IM.infer(
                gene,
                n_cells=args.n_cells,
                batch_name=args.batch_name,
                verbose=True,
                iters=args.iters,
                lr=args.lr,
                optim=args.optim,
                non_target_penalty=args.non_target_penalty,
                l1_penalty=args.l1_penalty,
                l2_penalty=args.l2_penalty,
                dropout=args.dropout
            )

            # Create AnnData for this gene's results
            n_pert = xhat_pert.shape[0]
            n_ctrl = x_ctrl.shape[0]

            # Combine perturbed and control data
            X_combined = csr_matrix(np.concatenate([x_ctrl, xhat_pert], axis=0))

            # Create obs DataFrame
            obs_data = {
                'target_gene': ['non-targeting'] * n_ctrl + [gene] * n_pert,
            }
            obs_df = pd.DataFrame(data=obs_data, index=np.arange(n_ctrl + n_pert).astype(str))

            # Create AnnData
            adata_gene = sc.AnnData(
                X=X_combined,
                obs=obs_df,
                var=adata_train.var.copy()
            )

            all_results.append(adata_gene)

        except Exception as e:
            print(f"Error inferring {gene}: {e}")
            continue

    # Concatenate all results
    if all_results:
        print(f"Concatenating {len(all_results)} gene results...")
        adata_combined = sc.concat(all_results, axis=0, index_unique='-')

        # Save results
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        adata_combined.write(args.output_path)
        print(f"Saved inference results to: {args.output_path}")
        print(f"Final results shape: {adata_combined.shape}")
    else:
        print("No results to save!")

if __name__ == "__main__":
    main()