'''
Inference manager for the cfMLM model.

This class handles perturbation inference by optimizing gene expression profiles
using a pre-trained cfMLM model. The inference process works by:

1. Starting with control (non-targeting) cell expression profiles
2. Randomly ordering genes into chunks that fit the model's sequence length
3. Adding the target perturbation gene as the first position in each chunk
4. Using gradient descent to optimize the expression profile for the perturbation
5. Aggregating predictions across all gene chunks

The optimization maximizes the model's perturbation prediction for the target gene
while maintaining realistic expression patterns across all genes.
'''


import torch 
import numpy as np


def chunk(x, chunk_size):
    '''
    Chunk the input array into chunks of size chunk_size. Last chunk may be smaller.
    '''
    # Create split indices for chunks of size chunk_size
    split_indices = list(range(chunk_size, x.shape[0], chunk_size))
    return np.array_split(x, split_indices)


def get_optim(optim): 

    if optim == 'Adam':
        return torch.optim.Adam
    elif optim == 'AdamW':
        return torch.optim.AdamW
    elif optim == 'Adamax':
        return torch.optim.Adamax
    elif optim == 'SGD':
        return torch.optim.SGD
    else:
        raise ValueError(f'Optimizer {optim} not supported') 


class InferenceManager: 
    
    def __init__(self, model, device, adata, gene2ix, batch2ix, seq_len=1024): 
        self.model = model
        self.device = device 
        self.adata = adata 
        self.ctrl_ixs = np.array(adata.obs.reset_index()[lambda x: x.target_gene == 'non-targeting'].index.tolist())
        self.gene_names = np.array(adata.var.index.tolist())
        self.gene_names_to_ix = {g: i for i, g in enumerate(self.gene_names)}
        self.gene2ix = gene2ix
        self.batch2ix = batch2ix
        self.seq_len = seq_len

    def rev_log1p(self, x): 
        return np.expm1(x)


    def infer(self, target_gene, n_cells=1, batch_name='vcc_train', verbose=True, iters=100, 
    lr=1e-3, dropout=0.0, optim='Adam', non_target_penalty=1e-2, l1_penalty=0, l2_penalty=0):

        ctrl_ixs = np.random.choice(self.ctrl_ixs, size=n_cells)
        gene_order = np.random.permutation(self.gene_names) 

        pert_x = np.zeros((n_cells, len(self.gene_names)))

        ii = 0 
        for gene_chunk in chunk(gene_order, self.seq_len - 1): 
            progress = f'{ii} / {len(gene_order)}'
            ii += len(gene_chunk)

            # for each set of genes, add the pert target as the first gene
            gene_chunk = np.concatenate([[target_gene], gene_chunk])

            # Get gene indices with error handling
            try:
                seq = torch.tensor([self.gene2ix[g] for g in gene_chunk], dtype=torch.long, device=self.device)
                adata_gene_ixs = np.array([self.gene_names_to_ix[g] for g in gene_chunk])
            except KeyError as e:
                missing_gene = str(e).strip("'")
                raise ValueError(f"Gene '{missing_gene}' not found in the data. Available genes: {list(self.gene2ix.keys())[:10]}...")

            # expand seq 
            seq = seq.view(1, -1).expand(n_cells, -1)

            x = self.adata[ctrl_ixs].X[:, adata_gene_ixs].toarray() 
            x = torch.tensor(x, device=self.device, dtype=torch.float32) 
            x = torch.log1p(x)

            # Get batch indices with error handling
            if batch_name not in self.batch2ix:
                raise ValueError(f"Batch '{batch_name}' not found in checkpoint data. Available batches: {list(self.batch2ix.keys())}")
            batch = torch.tensor([self.batch2ix[batch_name] for _ in range(n_cells)], device=self.device, dtype=torch.long)

            xhat = self.fit(x, seq, batch, verbose=verbose, iters=iters, lr=lr, optim=optim, 
                            progress=progress, dropout=dropout, non_target_penalty=non_target_penalty, 
                            l1_penalty=l1_penalty, l2_penalty=l2_penalty) 

            pert_x[:, adata_gene_ixs[1:]] = xhat[:, 1:] # remove the target gene from the prediction

        out_pert = np.round(self.rev_log1p(pert_x), 0).astype(int)  
        out_ctrl = self.adata[ctrl_ixs].X.toarray().astype(int)

        return out_pert, out_ctrl 

    def fit(self, x, seq, batch, optim='Adam', iters=100, lr=1e-3, verbose=True, progress='na', 
            dropout=0.0, non_target_penalty=1e-2, l1_penalty=0, l2_penalty=0): 

        model = self.model.to(self.device)
        model.eval()

        x = x.to(self.device)
        seq = seq.to(self.device)
        batch = batch.to(self.device).view(-1, 1)

        x_delta = torch.zeros_like(x, requires_grad=True, device=self.device, dtype=torch.float32)

        optim = get_optim(optim)([x_delta], lr=lr)
        dropout = torch.nn.Dropout(dropout)

        for i in range(iters): 


            xd = x + dropout(x_delta)
            xd = torch.relu(xd)

            _, yhat, _ = model(seq=seq, x=xd, batch=batch, mask=None)
            target_loss = -yhat[:, 0].mean()
            non_target_loss = yhat[:, 1:].mean()
            l1_loss = torch.norm(x_delta, p=1)
            l2_loss = torch.norm(x_delta, p=2)
            neg_loss = -xd[xd < 0].sum() 

            loss = target_loss \
                + non_target_penalty * non_target_loss \
                + l1_penalty * l1_loss \
                + l2_penalty * l2_loss \
                + neg_loss


            loss.backward() 
            optim.step() 

            l2 = torch.norm(x_delta, p=2).item()
            ranks = (yhat[:, 1:].detach().cpu().numpy() > yhat[:, [0]].detach().cpu().numpy()).sum(axis=1) + 1
            mrr = np.mean(1/ ranks)
            top_at_3 = np.mean(ranks <= 3)

            if verbose: print(f'Progress: {progress} [iter {i}->loss: {loss.item():.2f}, MRR: {mrr:.2f}, Top@3: {top_at_3:.2f}, L2: {l2:.2f}]', end='\r')

        with torch.no_grad():

            xd = x + x_delta
            xd = torch.relu(xd)

            _, yhat, _ = model(seq=seq, x=xd, batch=batch, mask=None)
            target_loss = -yhat[:, 0].mean()
            non_target_loss = yhat[:, 1:].mean()
            l1_loss = torch.norm(x_delta, p=1)
            l2_loss = torch.norm(x_delta, p=2)

            ranks = (yhat[:, 1:].detach().cpu().numpy() > yhat[:, [0]].detach().cpu().numpy()).sum(axis=1) + 1
            mrr = np.mean(1/ ranks)
            top_at_3 = np.mean(ranks <= 3)

        if verbose: print(f'{progress} --> [target: {target_loss.item():.1f}, non_target: {non_target_loss.item():.1f}, l1: {l1_loss.item():.2f}, l2: {l2_loss.item():.2f}, MRR: {mrr:.2f}, Top@3: {top_at_3:.2f}]')
        
        # ensure output is positive (rational log1p expression)
        out = torch.relu(x + x_delta)

        return out.detach().cpu().numpy()