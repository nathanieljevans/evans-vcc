from scipy import sparse
import torch
import scanpy as sc
import numpy as np

class AdataCollection(torch.utils.data.Dataset):
    def __init__(self, return_n_vars=2048, log1p=False): 

        self.n_obs = 0
        self.tokenspace = set(['non-targeting', '<pad>'])  # Unified tokenspace for genes, perts, and batches
        
        self.token_to_ix = {}  # Unified token vocabulary

        self.adata_idx_start = [0]
        self.adata_idx_list = ['none']

        self.adatas = {}

        self.return_n_vars = return_n_vars
        self.log1p = log1p

    def get_tokenspace(self): 
        return sorted(list(self.tokenspace))  # Ensure deterministic ordering

    def get_n_tokens(self): 
        return len(self.tokenspace)

    def __len__(self):
        return self.n_obs

    def register(self, adata_path, req_map, name, mean_seq_depth, std_seq_depth):

        assert name not in self.adatas, f'{name} already registered' 

        adata = sc.read_h5ad(adata_path, backed='r') 
        adata.var.reset_index(inplace=True, drop=False)
        adata.obs.reset_index(inplace=True, drop=False)

        # ensure req maps are strings 
        adata.var[req_map['gene']] = adata.var[req_map['gene']].astype('str')
        adata.obs[req_map['pert']] = adata.obs[req_map['pert']].astype('str')

        if req_map['batch'] is not None:
            adata.obs[req_map['batch']] = adata.obs[req_map['batch']].astype('str')

        self.adatas[name] = {
            'adata': adata,
            'nobs': adata.n_obs,
            'nvar': adata.n_vars,
            'nperts': len(set(adata.obs[req_map['pert']].values.tolist())),
            'req_map': req_map,
            'idx_start': self.n_obs,
            'idx_end': self.n_obs + adata.n_obs,
            'mean_seq_depth': mean_seq_depth,
            'std_seq_depth': std_seq_depth
        } 

        self.n_obs += adata.n_obs

        # Add all tokens to unified tokenspace
        gene_tokens = set(adata.var[req_map['gene']].values.tolist())
        pert_tokens = set(adata.obs[req_map['pert']].values.tolist())
        
        self.tokenspace = self.tokenspace.union(gene_tokens)
        self.tokenspace = self.tokenspace.union(pert_tokens)

        if req_map['batch'] is None: 
            self.tokenspace = self.tokenspace.union(set([name]))
        else: 
            batch_tokens = set(adata.obs[req_map['batch']].values.tolist())
            self.tokenspace = self.tokenspace.union(batch_tokens)

        self.adata_idx_start.append(self.n_obs)
        self.adata_idx_list.append(name)

        # Update unified token vocabulary
        self.token_to_ix = {x: i for i, x in enumerate(sorted(list(self.tokenspace)))}

    def __str__(self): 
        _str = '-'*100 + '\n'
        _str += 'AdataCollection:\n'
        _str += f'\tTotal nobs: {self.n_obs}\n'
        _str += f'\tTotal tokens: {len(self.tokenspace)}\n\n'
        _str += f'\t{len(self.adatas)} adatas registered\n'
        for adata_name in self.adatas: 
            _str += f'\t{adata_name}\n'
            _str += f'\t\t-> nobs: {self.adatas[adata_name]["nobs"]}\n'
            _str += f'\t\t-> nvars: {self.adatas[adata_name]["nvar"]}\n'
            _str += f'\t\t-> nperts: {self.adatas[adata_name]["nperts"]}\n'
        _str += '-'*100 + '\n'
        return _str


    def _get(self, idx, n=None): 

        adata_name = self.adata_idx_list[np.digitize(idx, self.adata_idx_start)] 
        
        adata = self.adatas[adata_name]['adata']
        req_map = self.adatas[adata_name]['req_map']
        idx = idx - self.adatas[adata_name]['idx_start'] 
        mean_seq_depth = self.adatas[adata_name]['mean_seq_depth']
        std_seq_depth = self.adatas[adata_name]['std_seq_depth']

        tmp = adata[idx]

        # get seq depth for this cell (sum of counts)
        seq_depth = tmp.X.sum().item()
        zscore_seq_depth = (seq_depth - mean_seq_depth) / std_seq_depth
        zscore_seq_depth = torch.tensor(zscore_seq_depth, dtype=torch.float32)
        
        if n is None:
            x = tmp.X
            gene_tokens = tmp.var[req_map['gene']].values
            pert_token = tmp.obs[req_map['pert']].values.item()
        else: 
            nx = adata.n_vars
            var_ix = np.random.choice(np.arange(min(nx, n)), size=min(nx, n), replace=False)
            x = tmp.X[:, var_ix]
            gene_tokens = tmp.var[req_map['gene']].values[var_ix]
            if n > nx:
                gene_tokens = np.concatenate([gene_tokens, 
                                              np.array(['<pad>']*(n - nx))]) 
                x = np.concatenate([x, np.zeros((tmp.n_obs, n - nx))], axis=1)
        
        pert_token = tmp.obs[req_map['pert']].values.item()

        if req_map['batch'] is None: 
            batch_token = adata_name
        else: 
            batch_token = tmp.obs[req_map['batch']].values.item()

        x = x.toarray() if sparse.issparse(x) else x
        x = x.ravel()
        x = torch.tensor(x, dtype=torch.float32)

        # TODO: convert this to a vectorized map operation
        gene_token_ixs = torch.tensor([self.token_to_ix[x] for x in gene_tokens], dtype=torch.long)
        batch_token_ix = torch.tensor([self.token_to_ix[batch_token]], dtype=torch.long)

        if self.log1p: 
            x = torch.log1p(x)

        # checl for nan or inf 
        assert not torch.isnan(x).any(), 'x is nan'
        assert not torch.isinf(x).any(), 'x is inf'

        # Use unified token_to_ix vocabulary
        pert_idx = torch.tensor([self.token_to_ix[pert_token]], dtype=torch.long)

        return x, gene_token_ixs, batch_token_ix, pert_idx, zscore_seq_depth

    def sample_pert(self, adata_name, n_obs=10, n_vars=1000, pert_token=None, max_count=1000): 

        adata = self.adatas[adata_name]['adata']
        req_map = self.adatas[adata_name]['req_map']
        pert_tokens = adata.obs[req_map['pert']].values.tolist()
        if pert_token is None: 
            pert_token = np.random.choice(pert_tokens, size=1, replace=False).item()

        ctrl_ixs = np.nonzero(adata.obs[req_map['pert']].values == 'non-targeting')[0]
        pert_ixs = np.nonzero(adata.obs[req_map['pert']].values == pert_token)[0]

        if len(ctrl_ixs) < n_obs: 
            n_obs = len(ctrl_ixs)
        if len(pert_ixs) < n_obs: 
            n_obs = len(pert_ixs)
        
        ctrl_ixs = np.random.choice(ctrl_ixs, size=n_obs, replace=False)
        pert_ixs = np.random.choice(pert_ixs, size=n_obs, replace=False)

        gene_ixs = np.random.choice(np.arange(adata.n_vars), size=n_vars, replace=False)
        
        ctrl_x = adata[ctrl_ixs].X[:, gene_ixs].toarray()
        pert_x = adata[pert_ixs].X[:, gene_ixs].toarray()

        ctrl_x = torch.tensor(ctrl_x, dtype=torch.long)
        pert_x = torch.tensor(pert_x, dtype=torch.long)

        ctrl_x = ctrl_x.clamp(0, max_count)
        pert_x = pert_x.clamp(0, max_count)

        gene_names = adata.var[req_map['gene']].values[gene_ixs].tolist()

        gene_token_ixs = torch.tensor([self.token_to_ix[x] for x in gene_names], dtype=torch.long)
        gene_token_ixs = gene_token_ixs.view(1, -1).expand(n_obs, -1)

        # Use unified token_to_ix vocabulary
        pert_token_ix = torch.tensor([self.token_to_ix[pert_token]], dtype=torch.long)
        pert_token_ix = pert_token_ix.view(1, -1).expand(n_obs, -1) 

        batch_token = torch.tensor([self.token_to_ix[adata_name]], dtype=torch.long)
        batch_token = batch_token.view(1, -1).expand(n_obs, -1) 

        return ctrl_x, pert_x, gene_token_ixs, pert_token_ix, batch_token

    def sample_ctrls(self, adata_name, n_obs=10, max_count=1000):
        """
        Sample control (non-targeting) cells with all genes unshuffled.
        
        Args:
            adata_name: Name of the adata to sample from
            n_obs: Number of control cells to sample
            max_count: Maximum count value for clipping
            
        Returns:
            gene_seq: Gene token indices for all genes (n_obs, n_vars)
            batch_seq: Batch token indices (n_obs, 1)
            expr_seq: Expression values (n_obs, n_vars)
        """
        adata = self.adatas[adata_name]['adata']
        req_map = self.adatas[adata_name]['req_map']
        
        # Get control cell indices
        ctrl_ixs = np.nonzero(adata.obs[req_map['pert']].values == 'non-targeting')[0]
        
        if len(ctrl_ixs) < n_obs:
            n_obs = len(ctrl_ixs)
            print(f"Warning: Only {n_obs} control cells available, using all of them")
        
        # Sample control cells
        ctrl_ixs = np.random.choice(ctrl_ixs, size=n_obs, replace=False)
        
        # Get expression data for all genes (unshuffled)
        ctrl_x = adata[ctrl_ixs].X.toarray()
        ctrl_x = torch.tensor(ctrl_x, dtype=torch.long)
        ctrl_x = ctrl_x.clamp(0, max_count)
        
        # Get all gene names in order
        gene_names = adata.var[req_map['gene']].values.tolist()
        
        # Create gene sequence (same for all cells)
        gene_token_ixs = torch.tensor([self.token_to_ix[x] for x in gene_names], dtype=torch.long)
        gene_seq = gene_token_ixs.view(1, -1).expand(n_obs, -1)
        
        # Create batch sequence
        batch_token = torch.tensor([self.token_to_ix[adata_name]], dtype=torch.long)
        batch_seq = batch_token.view(1, -1).expand(n_obs, -1)
        
        return gene_seq, batch_seq, ctrl_x

    def __getitem__(self, idx):

        return self._get(idx, n=self.return_n_vars)
