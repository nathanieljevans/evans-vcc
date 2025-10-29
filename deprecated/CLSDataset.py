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


class CLSDataset(Dataset): 
    def __init__(self, adata, target_names): 
        self.adata = adata 
        self.target_names = target_names

    def __len__(self): 
        return len(self.adata)

    def __getitem__(self, idx): 

        x = self.adata[idx].X.toarray().ravel()
        
        target_gene = self.adata.obs.iloc[idx].target_gene
        y = self.target_names.index(target_gene)

        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.long)

        return x, y











        


