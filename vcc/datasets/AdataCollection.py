from scipy import sparse
import torch
import scanpy as sc
import numpy as np

class AdataCollection(torch.utils.data.Dataset):
    def __init__(self, return_n_vars=2048, log1p=True, get_style='cf_mlm'): 

        self.n_obs = 0
        self.gene_tokens = set(['non-targeting'])  # Initialize with non-targeting token
        self.pert_tokens = set(['non-targeting'])  # Separate perturbation vocabulary
        self.batch_tokens = set()
        
        self.gene_token_to_ix = {}  # Gene vocabulary only
        self.pert_token_to_ix = {}  # Perturbation vocabulary (separate from genes)
        self.batch_token_to_ix = {}

        self.adata_idx_start = [0]
        self.adata_idx_list = ['none']

        self.adatas = {}

        self.return_n_vars = return_n_vars
        self.log1p = log1p
        self.get_style = get_style

    def get_tokenspace(self): 
        return sorted(list(self.gene_tokens))  # Ensure deterministic ordering

    def get_pertspace(self): 
        return sorted(list(self.pert_tokens))  # Ensure deterministic ordering

    def get_batchspace(self): 
        return sorted(list(self.batch_tokens))  # Ensure deterministic ordering

    def get_n_genes(self): 
        return len(self.gene_tokens)

    def get_n_perts(self): 
        return len(self.pert_tokens)

    def get_n_batches(self): 
        return len(self.batch_tokens)

    def __len__(self):
        if self.get_style in ['cf_mlm', 'pert_mlm']:
            return self.n_obs
        elif self.get_style in ['ot']:
            return self.get_n_perts()
        else:
            raise ValueError(f'Invalid get_style: {self.get_style}')

    

    def register(self, adata_path, req_map, name):

        assert name not in self.adatas, f'{name} already registered' 

        adata = sc.read_h5ad(adata_path, backed='r') 
        adata.var.reset_index(inplace=True, drop=False)
        adata.obs.reset_index(inplace=True, drop=False)

        # ensure req maps are strings 
        adata.var[req_map['gene']] = adata.var[req_map['gene']].astype('str')
        adata.obs[req_map['pert']] = adata.obs[req_map['pert']].astype('str')

        self.adatas[name] = {
            'adata': adata,
            'nobs': adata.n_obs,
            'nvar': adata.n_vars,
            'nperts': len(set(adata.obs[req_map['pert']].values.tolist())),
            'req_map': req_map,
            'idx_start': self.n_obs,
            'idx_end': self.n_obs + adata.n_obs
        } 

        self.n_obs += adata.n_obs

        # Add gene names to gene tokens (genes only, not perturbations)
        self.gene_tokens = self.gene_tokens.union(set(adata.var[req_map['gene']].values.tolist()))
        
        # Track perturbations separately (not merged with gene tokens)
        pert_set = set(adata.obs[req_map['pert']].values.tolist())
        self.pert_tokens = self.pert_tokens.union(pert_set)

        if req_map['batch'] is None: 
            self.batch_tokens = self.batch_tokens.union(set([name]))
        else: 
            self.batch_tokens = self.batch_tokens.union(set(adata.obs[req_map['batch']].values.tolist()))

        self.adata_idx_start.append(self.n_obs)
        self.adata_idx_list.append(name)

        # Separate vocabularies for genes and perturbations
        self.gene_token_to_ix = {x: i for i, x in enumerate(sorted(list(self.gene_tokens)))}
        self.pert_token_to_ix = {x: i for i, x in enumerate(sorted(list(self.pert_tokens)))}
        self.batch_token_to_ix = {x: i for i, x in enumerate(sorted(list(self.batch_tokens)))}

    def __str__(self): 
        _str = '-'*100 + '\n'
        _str += 'AdataCollection:\n'
        _str += f'\tTotal nobs: {self.n_obs}\n'
        _str += f'\tTotal nvars: {len(self.gene_tokens)}\n'
        _str += f'\tTotal nperts: {len(self.pert_tokens)}\n'
        _str += f'\tTotal nbatches: {len(self.batch_tokens)}\n\n'
        _str += f'\t{len(self.adatas)} adatas registered\n'
        for adata_name in self.adatas: 
            _str += f'\t{adata_name}\n'
            _str += f'\t\t-> nobs: {self.adatas[adata_name]["nobs"]}\n'
            _str += f'\t\t-> nvars: {self.adatas[adata_name]["nvar"]}\n'
            _str += f'\t\t-> nperts: {self.adatas[adata_name]["nperts"]}\n'
        _str += '-'*100 + '\n'
        return _str

    

    def _get_cf_mlm(self, idx, n=None): 

        adata_name = self.adata_idx_list[np.digitize(idx, self.adata_idx_start)] 
        
        adata = self.adatas[adata_name]['adata']
        req_map = self.adatas[adata_name]['req_map']
        idx = idx - self.adatas[adata_name]['idx_start'] 

        tmp = adata[idx]
        print(tmp.obs[req_map['batch']].values.item())

        # Get pert_token first, before any conditional logic
        pert_token = tmp.obs[req_map['pert']].values.item()

        if n is None:
            x = tmp.X
            gene_tokens = tmp.var[req_map['gene']].values
        else: 
            if pert_token in tmp.var[req_map['gene']].values:
                # if pertrubed profile, try to include the perturbed gene more often
                probs = np.zeros(tmp.n_vars)
                probs[tmp.var[req_map['gene']].values == pert_token] = 100
                probs = probs / probs.sum()
                var_ix = np.random.choice(np.arange(tmp.n_vars), size=n, replace=False, p=probs)
            else:
                var_ix = np.random.choice(np.arange(tmp.n_vars), size=n, replace=False)

            x = tmp.X[:, var_ix]
            gene_tokens = tmp.var[req_map['gene']].values[var_ix]
        

        if req_map['batch'] is None: 
            batch_token = adata_name
        else: 
            batch_token = tmp.obs[req_map['batch']].values.item()

        x = x.toarray() if sparse.issparse(x) else x
        x = x.ravel()
        x = torch.tensor(x, dtype=torch.float32)

        # TODO: convert this to a vectorized map operation
        gene_token_ixs = torch.tensor([self.gene_token_to_ix[x] for x in gene_tokens], dtype=torch.long)
        #pert_token_ix = torch.tensor([self.pert_token_to_ix[pert_token]], dtype=torch.long)
        batch_token_ix = torch.tensor([self.batch_token_to_ix[batch_token]], dtype=torch.long)

        # check if pert_token is in the sampled gene_tokens 
        # if pert_token is not in the sampled gene tokens then return zeros tensor of shape gene_token_ixs 
        # if it is, then return a tensor with all zeros except for the pert_token_ix
        y_pert = torch.zeros(len(gene_tokens), dtype=torch.long)
        if pert_token in gene_tokens: 
            pos_idx = np.where(gene_tokens == pert_token)[0][0]
            y_pert[pos_idx] = 1 

        if self.log1p: 
            x = torch.log1p(x)

        # checl for nan or inf 
        assert not torch.isnan(x).any(), 'x is nan'
        assert not torch.isinf(x).any(), 'x is inf'

        return x, gene_token_ixs, batch_token_ix, y_pert

    def _get_pert_mlm(self, idx, n=None): 

        adata_name = self.adata_idx_list[np.digitize(idx, self.adata_idx_start)] 
        
        adata = self.adatas[adata_name]['adata']
        req_map = self.adatas[adata_name]['req_map']
        idx = idx - self.adatas[adata_name]['idx_start'] 

        tmp = adata[idx]
        if n is None:
            x = tmp.X
            gene_tokens = tmp.var[req_map['gene']].values
            pert_token = tmp.obs[req_map['pert']].values.item()
        else: 
            var_ix = np.random.choice(np.arange(adata.n_vars), size=n, replace=False)
            x = tmp.X[:, var_ix]
            gene_tokens = tmp.var[req_map['gene']].values[var_ix]
        
        pert_token = tmp.obs[req_map['pert']].values.item()

        if req_map['batch'] is None: 
            batch_token = adata_name
        else: 
            batch_token = tmp.obs[req_map['batch']].values.item()

        x = x.toarray() if sparse.issparse(x) else x
        x = x.ravel()
        x = torch.tensor(x, dtype=torch.float32)

        # TODO: convert this to a vectorized map operation
        gene_token_ixs = torch.tensor([self.gene_token_to_ix[x] for x in gene_tokens], dtype=torch.long)
        batch_token_ix = torch.tensor([self.batch_token_to_ix[batch_token]], dtype=torch.long)

        if self.log1p: 
            x = torch.log1p(x)

        # checl for nan or inf 
        assert not torch.isnan(x).any(), 'x is nan'
        assert not torch.isinf(x).any(), 'x is inf'

        # Now pert_idx uses the separate pert_token_to_ix vocabulary
        pert_idx = torch.tensor([self.pert_token_to_ix[pert_token]], dtype=torch.long)

        return x, gene_token_ixs, batch_token_ix, pert_idx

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

        gene_token_ixs = torch.tensor([self.gene_token_to_ix[x] for x in gene_names], dtype=torch.long)
        gene_token_ixs = gene_token_ixs.view(1, -1).expand(n_obs, -1)

        # Now pert_token_ix uses the separate pert_token_to_ix vocabulary
        pert_token_ix = torch.tensor([self.pert_token_to_ix[pert_token]], dtype=torch.long)
        pert_token_ix = pert_token_ix.view(1, -1).expand(n_obs, -1) 

        batch_token = torch.tensor([self.batch_token_to_ix[adata_name]], dtype=torch.long)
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
        gene_token_ixs = torch.tensor([self.gene_token_to_ix[x] for x in gene_names], dtype=torch.long)
        gene_seq = gene_token_ixs.view(1, -1).expand(n_obs, -1)
        
        # Create batch sequence
        batch_token = torch.tensor([self.batch_token_to_ix[adata_name]], dtype=torch.long)
        batch_seq = batch_token.view(1, -1).expand(n_obs, -1)
        
        return gene_seq, batch_seq, ctrl_x

    def __getitem__(self, idx):

        if self.get_style == 'cf_mlm':
            return self._get_cf_mlm(idx, n=self.return_n_vars)
        elif self.get_style == 'pert_mlm':
            return self._get_pert_mlm(idx, n=self.return_n_vars)
        else:
            raise ValueError(f'Invalid get_style: {self.get_style}')
