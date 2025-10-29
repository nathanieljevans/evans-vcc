import torch
import scanpy as sc
import pandas as pd
from scipy.sparse import csr_matrix
import numpy as np

def predict(targ_counts, model, token_to_ix, gene_names, n_ctrls=2500, batch_token='vcc_train', 
                device='cuda', how='sample', batch_size=32, verbose=False, truncate_val=None,
                seq_depth_mean=None, seq_depth_std=None, temperature=1.0, seed = 0):

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    ix_to_token = {v:k for k,v in token_to_ix.items()}
    gene_seq_ix = torch.tensor([token_to_ix[g] for g  in gene_names], dtype=torch.long).reshape(1, -1)
    vcc_train_ix = token_to_ix[batch_token] 

    model = model.to(device)
    model = model.eval()

    pert_token_ixs = [] 
    seq_depth_cnts = []
    for i, row in targ_counts.iterrows():
        pidx = token_to_ix[row['target_gene']]
        n = row['n_cells']
        pert_token_ixs.append(
            torch.tensor([pidx]*n, dtype=torch.long).reshape(-1, 1)
        )
        seq_depth_cnts.append(
            torch.tensor([row['median_umi_per_cell']]*n, dtype=torch.float).reshape(-1, 1)
        )

    # zscore counts to get seq_depth 
    if (seq_depth_mean is not None) and (seq_depth_std is not None):
        seq_depth_cnts = torch.cat(seq_depth_cnts, dim=0)
        seq_depth = (seq_depth_cnts - seq_depth_mean) / seq_depth_std
        # add ctrls (0); todo sample from seq_depth ? 
        ctrl_seq_depth = np.random.choice(seq_depth.detach().cpu().numpy().ravel(), size=n_ctrls, replace=True)
        seq_depth = torch.cat([seq_depth, torch.tensor(ctrl_seq_depth, dtype=torch.float).reshape(-1, 1)], dim=0)
    else:
        seq_depth = None


    # add non-targeting
    pert_token_ixs.append(
        torch.tensor([token_to_ix['non-targeting']]*n_ctrls, dtype=torch.long).reshape(-1, 1)
    )

    pert_token_ixs = torch.cat(pert_token_ixs, dim=0)
    batch_token_ixs = torch.ones_like(pert_token_ixs, dtype=torch.long) * vcc_train_ix 

    # return csr matrix (np.int16)
    xhat = model.sample(pert_idx    = pert_token_ixs.to(device), 
                    batch_idx   = batch_token_ixs.to(device), 
                    query_seq   = gene_seq_ix.expand(pert_token_ixs.size(0), -1).to(device), 
                    batch_size  = batch_size, 
                    how         = how, 
                    verbose     = verbose,
                    truncate_val = truncate_val,
                    seq_depth   = seq_depth.to(device) if seq_depth is not None else None,
                    temperature = temperature)

    # make adata from predictions 
    obs_df = pd.DataFrame(list(map(lambda x: ix_to_token[x], pert_token_ixs.cpu().numpy().ravel())), columns=['target_gene'])
    obs_df.index = obs_df.index.astype(str)
    
    var_df = pd.DataFrame(index=gene_names)
    var_df.index = var_df.index.astype(str)
    
    preds = sc.AnnData(X=xhat, obs=obs_df, var=var_df)

    return preds 
