'''
GPT Dataset for Single-Cell Gene Expression Data

This module provides a PyTorch Dataset class for processing single-cell gene expression data
into tokenized sequences suitable for training GPT-style language models on genomic data.

The GPTDataset class converts gene expression profiles into sequences of gene tokens ordered
by expression level, creating a natural language-like representation of cellular states.

Key Features:
- Converts sparse gene expression matrices to ordered token sequences
- Handles variable sequence lengths with padding and truncation
- Includes special tokens for perturbation targets and sequence boundaries
- Supports both token-only and token+expression value outputs

Token Sequence Structure:
The dataset generates token sequences with the following structure:
<target_gene> <highest_expressed_gene> <second_highest_expressed_gene> ... <lowest_expressed_gene> <end> <pad> ... <pad> <cls>

Example token sequence:
['GATA1', 'HBB', 'HBA1', 'TFRC', 'GYPA', '<end>', '<pad>', '<pad>', '<pad>', '<cls>']

Where:
- 'GATA1' is the target gene (perturbation target)
- 'HBB', 'HBA1', etc. are genes ordered by decreasing expression level
- '<end>' marks the end of expressed genes (all zero values after)
- '<pad>' tokens fill the sequence to the specified length
- '<cls>' is a classification token at the end

Args:
    adata: AnnData object containing single-cell expression data
    tokenspace: List of all possible tokens (genes + special tokens)
    seq_len: Maximum sequence length (default: 1024)
    return_x: If True, returns both tokens and raw expression values (default: False)

Returns:
    torch.Tensor: Token indices as long tensor
    torch.Tensor (optional): Raw expression values as float tensor if return_x=True
'''


import torch
import numpy as np
from torch.utils.data import Dataset


class GPTDataset(Dataset): 
    def __init__(self, adata, tokenspace, seq_len=1024, max_start_ix=10000): 
        self.adata = adata 
        self.tokenspace = tokenspace
        self.seq_len = seq_len
        self.max_start_ix = max_start_ix
        self.gene_names = np.array(adata.var_names.tolist())
        self.token2ix = {token: i for i, token in enumerate(tokenspace)}

    def __len__(self): 
        return len(self.adata)

    def __getitem__(self, idx): 

        x = self.adata[idx].X.toarray().ravel().copy()
        sorted_ixs = np.argsort(-x)
        x_sorted = x[sorted_ixs]   
        ranks = torch.arange(1, len(sorted_ixs) + 1, dtype=torch.long)

        seq_start_ix = np.random.randint(0, self.max_start_ix) 

        sorted_ixs = sorted_ixs[seq_start_ix:(seq_start_ix + self.seq_len - 1)]
        ranks = ranks[seq_start_ix:(seq_start_ix + self.seq_len - 1)]
        x_sorted = x_sorted[seq_start_ix:(seq_start_ix + self.seq_len - 1)]

        tokens = self.gene_names[sorted_ixs].tolist() 
            
        # add pert token at the beginning 
        gene_target = self.adata.obs.target_gene.iloc[idx]  
        x_target = np.array([0])
        # Use rank 0 for the perturbation target to indicate it's special
        rank_target = torch.tensor([0], dtype=torch.long)

        tokens = [gene_target] + tokens 
        x_sorted = np.concatenate([x_target, x_sorted])
        ranks = torch.cat([rank_target, ranks])

        seq = [self.token2ix[token] for token in tokens]
        seq = torch.tensor(seq, dtype=torch.long)
        x_sorted = torch.tensor(x_sorted, dtype=torch.float32)

        return seq, x_sorted, ranks










        


