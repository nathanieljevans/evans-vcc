import torch
import scanpy as sc
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, vstack

''' 
try a different approach to inference. 

- sample N_gene from controls 
- encode z (z_c) with controls (+batch, ctrl_pert) 
- decode (z_c, batch, gene_pert) to get perturbation expression

This approach uses actual control cells to encode latent representations,
then decodes with target perturbations. This is more biologically grounded
than sampling from the prior.
'''

def predict2(targ_counts, model, token_to_ix, gene_names, adata_ctrls, 
                device='cuda', how='mean', batch_size=32, verbose=False, 
                subsample_genes=0.5, seed=None, return_latents=False):
    """
    Predict perturbation effects by encoding control cells once and sampling during decoding.
    
    Args:
        targ_counts: DataFrame with columns ['target_gene', 'n_cells']
        model: Trained PerceiverVAE model
        token_to_ix: Dictionary mapping tokens to indices
        gene_names: List of gene names to predict
        adata_ctrls: AnnData object containing control cells from different batches
        device: Device to run on ('cuda' or 'cpu')
        how: Sampling method ('sample', 'mean', 'mode')
        batch_size: Batch size for processing
        verbose: Print progress
        subsample_genes: Fraction of genes to sample for encoding (0.5 = 50%)
        seed: Random seed for reproducibility
        
    Returns:
        AnnData object with predictions
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    assert adata_ctrls.var['index'].values.tolist() == gene_names, 'gene names do not match'
    
    gene_seq_ix = torch.tensor([token_to_ix[g] for g in gene_names], dtype=torch.long).reshape(1, -1)
    
    model = model.to(device)
    model = model.eval()
    
    # Get non-targeting token index
    ctrl_pert_idx = token_to_ix['non-targeting']
    
    # Build perturbation token indices for each target
    pert_token_ixs = [] 
    pert_labels = []
    for i, row in targ_counts.iterrows():
        pidx = token_to_ix[row['target_gene']]
        n = row['n_cells']
        pert_token_ixs.append(
            torch.tensor([pidx]*n, dtype=torch.long).reshape(-1, 1)
        )
        pert_labels.extend([row['target_gene']] * n)
    
    pert_token_ixs = torch.cat(pert_token_ixs, dim=0)
    n_total = pert_token_ixs.size(0)
    
    # Get gene token indices (map gene names to token indices)
    gene_name_to_ix = {g: token_to_ix[g] for g in gene_names if g in token_to_ix}
    n_genes_available = len(gene_name_to_ix)
    n_genes_to_sample = max(int(n_genes_available * subsample_genes), 100)  # At least 100 genes
    
    # Sample genes once for all cells (same genes for efficient batching)
    available_genes = [g for g in gene_names if g in gene_name_to_ix]
    sampled_gene_ixs = np.random.choice(len(available_genes), 
                                       size=min(n_genes_to_sample, len(available_genes)), 
                                       replace=False)
    sampled_genes = [available_genes[i] for i in sampled_gene_ixs]
    sampled_gene_token_ixs = [gene_name_to_ix[g] for g in sampled_genes]
    sampled_gene_positions = [gene_names.index(g) for g in sampled_genes]
    
    if verbose:
        print(f"Encoding {adata_ctrls.n_obs} control cells with {n_genes_to_sample}/{n_genes_available} genes...")
        print(f"Using genes: {sampled_genes[:5]}... (and {len(sampled_genes)-5} more)")
    
    # Step 1: Encode ALL control cells ONCE to get their latent distributions
    ctrl_u_mu_list = []
    ctrl_u_logvar_list = []
    ctrl_batch_token_ixs = []
    
    n_ctrls = adata_ctrls.n_obs
    
    with torch.no_grad():
        for i in range(0, n_ctrls, batch_size):
            if verbose:
                print(f'[encoding control cells {i+1}/{n_ctrls}]', end='\r')
            
            end_idx = min(i + batch_size, n_ctrls)
            batch_ctrl_cells = adata_ctrls[i:end_idx]
            curr_batch_size = end_idx - i
            
            # Build batched tensors
            batch_gene_seqs = []
            batch_expr_seqs = []
            batch_batch_ixs_list = []
            
            for j in range(curr_batch_size):
                ctrl_expr = batch_ctrl_cells.X[j].toarray().ravel().astype(np.int64)
                
                # Get batch token
                batch_token = batch_ctrl_cells.obs['batch'].values[j]
                batch_idx = token_to_ix[batch_token]
                batch_batch_ixs_list.append(batch_idx)
                
                # Get expression values for the sampled genes
                expr_vals = ctrl_expr[sampled_gene_positions]
                
                batch_gene_seqs.append(sampled_gene_token_ixs)
                batch_expr_seqs.append(expr_vals.tolist())
            
            # Convert to batched tensors (B, n_genes_sampled)
            gene_seq_batch = torch.tensor(batch_gene_seqs, dtype=torch.long).to(device)
            expr_seq_batch = torch.tensor(batch_expr_seqs, dtype=torch.long).to(device)
            pert_idx_ctrl_batch = torch.full((curr_batch_size, 1), ctrl_pert_idx, dtype=torch.long).to(device)
            batch_idx_batch = torch.tensor(batch_batch_ixs_list, dtype=torch.long).unsqueeze(1).to(device)
            
            # Encode to get latent distribution parameters
            u_mu, u_logvar = model.encode(gene_seq_batch, expr_seq_batch, pert_idx_ctrl_batch, batch_idx_batch)
            
            ctrl_u_mu_list.append(u_mu.cpu())
            ctrl_u_logvar_list.append(u_logvar.cpu())
            ctrl_batch_token_ixs.extend(batch_batch_ixs_list)
    
    # Concatenate all control latent distributions
    ctrl_u_mu = torch.cat(ctrl_u_mu_list, dim=0)  # (n_ctrls, latent_dim)
    ctrl_u_logvar = torch.cat(ctrl_u_logvar_list, dim=0)  # (n_ctrls, latent_dim)
    ctrl_batch_token_ixs = np.array(ctrl_batch_token_ixs)  # (n_ctrls,)
    
    if verbose:
        print(f"\n[Step 1 Complete] Encoded {n_ctrls} control cells")
        print(f"[Step 2] Decoding {n_total} predictions by sampling from control latents...")
    
    # Step 2: For each prediction, randomly sample a control and decode with target perturbation
    # Randomly select which control cells to use for each prediction
    sampled_ctrl_ixs = np.random.choice(n_ctrls, size=n_total, replace=True)
    
    predictions = []
    
    with torch.no_grad():
        for i in range(0, n_total, batch_size):
            if verbose:
                print(f'[decoding batch {i+1}/{n_total}]', end='\r')
            
            end_idx = min(i + batch_size, n_total)
            curr_batch_size = end_idx - i
            
            # Get the sampled control indices for this batch
            batch_sampled_ctrl_ixs = sampled_ctrl_ixs[i:end_idx]
            
            # Get u_mu and u_logvar for the sampled controls
            batch_u_mu = ctrl_u_mu[batch_sampled_ctrl_ixs].to(device)
            batch_u_logvar = ctrl_u_logvar[batch_sampled_ctrl_ixs].to(device)
            
            # Sample from the latent distribution (reparameterization trick)
            #batch_latents = model.reparameterize(batch_u_mu, batch_u_logvar)
            batch_latents = batch_u_mu
            
            # Get perturbation indices for this batch
            batch_pert_ixs = pert_token_ixs[i:end_idx].to(device)
            
            # Get batch indices from the SAMPLED CONTROLS (preserving batch info)
            batch_batch_ixs = torch.tensor(
                ctrl_batch_token_ixs[batch_sampled_ctrl_ixs], 
                dtype=torch.long
            ).unsqueeze(1).to(device)
            
            # Expand gene sequence for batch
            batch_gene_seq = gene_seq_ix.expand(curr_batch_size, -1).to(device)
            
            # Decode with target perturbation but control's batch
            P = model.decode(batch_latents, batch_pert_ixs, batch_batch_ixs, batch_gene_seq)
            
            # Sample from distribution
            if how == 'sample':
                xhat_batch = P.sample()
            elif how == 'mode':
                xhat_batch = P.mode
            elif how == 'mean':
                xhat_batch = P.mean
            else:
                raise ValueError(f"Invalid sampling method '{how}'. Must be 'sample', 'mean', or 'mode'")
            
            predictions.append(torch.round(xhat_batch).long().cpu())
    
    # Concatenate predictions
    xhat = torch.cat(predictions, dim=0).numpy()
    
    if verbose:
        print(f"\nDone! Generated {xhat.shape[0]} predictions for {xhat.shape[1]} genes")

    # convert xhat to sparse matrix 
    xhat = csr_matrix(xhat)

    xs = vstack([xhat, adata_ctrls.X])
    pert_labels = pert_labels + ['non-targeting'] * adata_ctrls.n_obs
    
    # Create AnnData from predictions
    obs_df = pd.DataFrame({'target_gene': pert_labels})
    obs_df.index = obs_df.index.astype(str)
    
    var_df = pd.DataFrame(index=gene_names)
    var_df.index = var_df.index.astype(str)
    
    preds = sc.AnnData(X=xs, obs=obs_df, var=var_df) 

    if return_latents:
        return preds, {
            'u_mu': ctrl_u_mu, 
            'u_logvar': ctrl_u_logvar, 
            'batch_token_ixs': ctrl_batch_token_ixs,
            'sampled_ctrl_ixs': sampled_ctrl_ixs
        }
    else: 
        return preds
