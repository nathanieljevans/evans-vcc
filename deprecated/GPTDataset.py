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
    def __init__(self, adata, tokenspace, seq_len=1024, return_x=False): 
        self.adata = adata 
        self.tokenspace = tokenspace
        self.end_token = tokenspace.index('<end>')
        self.seq_len = seq_len
        self.gene_names = np.array(adata.var_names.tolist())
        self.token2ix = {token: i for i, token in enumerate(tokenspace)}
        self.return_x = return_x

    def __len__(self): 
        return len(self.adata)

    def __getitem__(self, idx): 

        x = self.adata[idx].X.toarray().ravel() 
        sorted_ixs = np.argsort(-x)
        sorted_x = x[sorted_ixs]   
        zero_indices = np.where(sorted_x == 0)[0]

        if len(zero_indices) == 0:
            first_zero_ix = len(sorted_x)
        else:
            first_zero_ix = zero_indices[0]

        # randomly sample a start index
        if first_zero_ix < self.seq_len: 
            start_ix = 0 
            sorted_nnz_ixs = sorted_ixs[:first_zero_ix]
        else: 
            start_ix = np.random.randint(0, first_zero_ix - self.seq_len)
            sorted_nnz_ixs = sorted_ixs[start_ix:start_ix + self.seq_len]

        tokens = self.gene_names[sorted_nnz_ixs].tolist() 
        if len(tokens) > self.seq_len: 
            tokens = tokens[:self.seq_len]
        elif len(tokens) == self.seq_len: 
            pass 
        else: 
            # else add end and pad tokens 
            tokens = tokens + ['<end>']
            n_pad = self.seq_len - len(tokens)
            tokens = tokens + ['<pad>'] * n_pad 
            
        # add pert token at the beginning 
        target_gene = self.adata.obs.target_gene.iloc[idx]   
        tokens = [target_gene] + tokens 
        
        # add cls token at the end 
        tokens = tokens + ['<cls>'] 
        token_ixs = torch.tensor([self.token2ix[token] for token in tokens], dtype=torch.long)
        if self.return_x: 
            x = torch.tensor(x, dtype=torch.float32)
            return token_ixs, x 
        else: 
            return token_ixs 










        


