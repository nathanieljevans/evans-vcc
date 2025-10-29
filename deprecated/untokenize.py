import numpy as np
import pandas as pd
import torch

def untokenize(seq, expr, tokenspace, gene_order): 
    """
    Vectorized function to convert tokenized sequences back to gene expression DataFrame.
    
    Args:
        seq (torch.Tensor): Token indices of shape (batch_size, seq_len)
        expr (torch.Tensor): Expression values of shape (batch_size, seq_len)
        tokenspace (list): List of all possible token strings (genes + special tokens)
        gene_order (list): List of gene names defining the desired output column order
        
    Returns:
        pd.DataFrame: Gene expression matrix with shape (batch_size, len(gene_order))
                     - Rows represent different batch instances
                     - Columns represent genes in gene_order
                     - Missing genes are zero-imputed
                     - Only includes genes present in gene_order (filters special tokens)
        
    Note:
        - Assumes first token in each sequence is the perturbation token (skipped)
        - Uses advanced numpy indexing for bulk assignment operations
        - Converts tensors to numpy arrays and processes on CPU
    """ 
    
    ix2token = {i: t for i, t in enumerate(tokenspace)} 

    # Assume the first token is the pert token 
    seq = seq[:, 1:].detach().cpu().numpy()
    expr = expr[:, 1:].detach().cpu().numpy()

    batch_size = seq.shape[0]
    
    # Create gene_order to index mapping for fast lookup
    gene_to_idx = {gene: idx for idx, gene in enumerate(gene_order)}
    
    # Initialize output array with zeros (much faster than DataFrame operations)
    result_array = np.zeros((batch_size, len(gene_order)), dtype=np.float32)
    
    # Vectorized approach: process all tokens at once
    # Get all valid token indices (flatten to handle all batch positions)
    valid_mask = seq < len(tokenspace)
    
    if valid_mask.any():
        # Get flattened indices for valid tokens
        batch_indices, seq_indices = np.where(valid_mask)
        valid_tokens = seq[valid_mask]
        valid_exprs = expr[valid_mask]
        
        # Convert token indices to gene names (vectorized)
        gene_names = [tokenspace[token_idx] for token_idx in valid_tokens]
        
        # Find which genes are in gene_order (vectorized)
        gene_indices = []
        batch_positions = []
        expr_values = []
        
        for i, gene_name in enumerate(gene_names):
            if gene_name in gene_to_idx:
                gene_indices.append(gene_to_idx[gene_name])
                batch_positions.append(batch_indices[i])
                expr_values.append(valid_exprs[i])
        
        # Update result array using advanced indexing (vectorized assignment)
        if gene_indices:
            gene_indices = np.array(gene_indices)
            batch_positions = np.array(batch_positions)
            expr_values = np.array(expr_values)
            result_array[batch_positions, gene_indices] = expr_values
    
    # Convert to DataFrame
    result_df = pd.DataFrame(result_array, columns=gene_order)
    
    return result_df