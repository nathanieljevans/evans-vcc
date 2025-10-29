

import torch 
import torch.nn as nn

from vcc.models.CrossAttentionLatents import CrossAttentionLatents
from vcc.models.QueryDecoder import QueryDecoder
from vcc.models.MLP import MLP

from vcc.models.Decoder import Decoder
from vcc.distributions.ZINB import ZINB
from vcc.distributions.ZIG import ZIG
from vcc.distributions.Categorical import Categorical

#from vcc.models.Encoder import Encoder
#from vcc.models.TransformerEncoder import Encoder
from vcc.models.TransformerEncoder2 import Encoder

#from vcc.models.Decoder import Decoder
from vcc.models.TransformerDecoder import Decoder

from scipy.sparse import csr_matrix
from scipy.sparse import vstack
import numpy as np  


'''
TransformerEncoder/Decoder uses significantly fewer parameters than the MLP-based Encoder/Decoder.
'''


class GradientReversalFunction(torch.autograd.Function):
    """
    Gradient Reversal Layer from "Unsupervised Domain Adaptation by Backpropagation" (Ganin & Lempitsky, 2015)
    During forward pass, it acts as identity.
    During backward pass, it multiplies gradients by -lambda.
    """
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


class GradientReversalLayer(nn.Module):
    """
    Gradient Reversal Layer wrapper.
    """
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_
    
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)


class PerceiverVAE(torch.nn.Module):

    def __init__(self, tokenspace, max_counts, d_model, latent_dim, n_latents, 
                    n_layers, n_heads, d_ff, dropout, logvar_clamp=10.0, distr='zinb', 
                    min_log_scale=-10, max_log_scale=10, tie_embeddings=True, grl_weight=0.0): 

        super().__init__() 

        assert distr in ['zinb', 'zig', 'categorical'], "Invalid distribution. Must be 'zinb', 'zinp', 'zig', or 'categorical'."

        self.tokenspace = tokenspace
        self.max_counts = max_counts
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout = dropout
        self.logvar_clamp = logvar_clamp
        self.distr = distr
        self.min_log_scale = min_log_scale
        self.max_log_scale = max_log_scale
        self.tie_embeddings = tie_embeddings # deprecated for now 
        self.grl_weight = grl_weight

        distr_params = { 
            'categorical': max_counts + 1,
            'zinb': 3,
            'zig': 3,  # logit_zero, log_mean, log_shape
        }
        
        # Single unified token embedding for all token types
        # Vocabulary partitioning: [0:n_genes] genes, [n_genes:n_genes+n_expr] expressions,
        # [n_genes+n_expr:n_genes+n_expr+n_perts] perturbations, 
        # [n_genes+n_expr+n_perts:n_genes+n_expr+n_perts+n_batches] batches
        self.vocab_size = len(tokenspace)
        self.token_embedding = nn.Embedding(self.vocab_size, d_model, padding_idx=tokenspace.index('<pad>') if '<pad>' in tokenspace else None)

        #if tie_embeddings:
        #    self.pert_embedding = self.token_embedding
        # else:
        #    self.pert_embedding = nn.Embedding(self.vocab_size, d_model, padding_idx=tokenspace.index('<pad>') if '<pad>' in tokenspace else None)

        self.expr_proj = nn.Linear(1, d_model)

        self.expr_norm = nn.LayerNorm(d_model)
        self.gene_norm = nn.LayerNorm(d_model)
        self.pert_norm = nn.LayerNorm(d_model)
        self.batch_norm = nn.LayerNorm(d_model)

        self.encoder = Encoder(d_model, latent_dim, n_latents, n_layers, n_heads, d_ff, dropout, logvar_clamp)

        self.decoder = Decoder(latent_dim, d_model, n_latents, n_layers, n_heads, d_ff, dropout)

        # QueryDecoder uses unified token embedding for query indices (gene tokens)
        # and outputs expression count logits (max_counts + 1 buckets: 0 to max_counts)
        self.query_decoder = QueryDecoder(n_queries_vocab=self.vocab_size, 
                                          d_model=d_model, 
                                          out_dim=distr_params[self.distr], 
                                          n_heads=n_heads, 
                                          d_ff=d_ff, 
                                          dropout=dropout, 
                                          return_attn=False, 
                                          tie_query_emb=self.token_embedding)  # ASSUME TIED EMBEDDINGS FOR QUERY DECODER

        self.seq_depth_proj = nn.Linear(1, d_model)

        self.gene_dropout = nn.Dropout(dropout)
        
        # Gradient Reversal Layer and non-targeting prediction head
        self.grl = GradientReversalLayer(lambda_=grl_weight)
        self.nontargeting_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim // 2, 1)
        )
        
        self.apply(self._init_weights)
        #self._init_flex_batch_embedding() # applicable if using 'batch' for vcc train

    def _init_flex_batch_embedding(self): 

        device = self.token_embedding.weight.device
        dtype = self.token_embedding.weight.dtype
        ixs = torch.tensor([i for i, token in enumerate(self.tokenspace) if token.startswith('Flex_')], dtype=torch.long )
        self.token_embedding.weight.data[ixs] = self.token_embedding.weight.data[ixs][[0]].repeat(len(ixs), 1)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, gene_seq, expr_seq, pert_idx, batch_idx, seq_depth=None): 
        B = gene_seq.shape[0]; device = gene_seq.device

        # expr_seq is unnormalized counts, shape: (B, seq_length)
        # Transform to log1p-space for continuous representation (consistent with ZIG)

        # Use unified token embedding with offsets for each token type
        z_gene = self.gene_norm(self.token_embedding(gene_seq)) # shape: (B, seq_length, d_model)
        z_pert = self.pert_norm(self.token_embedding(pert_idx))
        z_batch = self.batch_norm(self.token_embedding(batch_idx))
        
        # Project log1p-transformed counts through MLP to d_model space
        log_expr = torch.log1p(expr_seq.float()).unsqueeze(-1)  # (B, seq_length, 1)
        z_expr = self.expr_proj(log_expr)  # (B, seq_length, d_model)

        z = z_gene + z_expr # shape: (B, seq_length, d_model)

        if seq_depth is not None:
            z_seq_depth = self.seq_depth_proj(seq_depth) # shape: (B, 1, d_model)
        else: 
            z_seq_depth = self.seq_depth_proj(torch.zeros(B, 1, device=device))

        # add seq_depth to batch token embedding 
        z_batch = z_batch + z_seq_depth.view(B, 1, self.d_model)

        u_mu, u_logvar = self.encoder(z, z_pert, z_batch) # shape: (B, latent_dim)

        return u_mu, u_logvar

    def decode(self, u, pert_idx, batch_idx, query_seq, seq_depth=None): 
        B = u.shape[0]; device = u.device

        z_pert = self.pert_norm(self.token_embedding(pert_idx)) 
        z_batch = self.batch_norm(self.token_embedding(batch_idx)) 
        
        if seq_depth is not None:
            z_seq_depth = self.seq_depth_proj(seq_depth) # shape: (B, 1, d_model)
        else: 
            z_seq_depth = self.seq_depth_proj(torch.zeros(B, 1, device=device))

        # add seq_depth to batch token embedding 
        z_batch = z_batch + z_seq_depth.view(B, 1, self.d_model)

        # lets try applying sine to latent space (we want to learn cell cycle at the very least)
        #u = torch.sin(u)

        z = self.decoder(u, z_pert, z_batch) # shape: (B, n_latents, d_model)
        
        if self.distr == 'zinb': 
            out, _ = self.query_decoder(z, query_seq) # shape: (B, Q, 3) 
            B_q, Q_q, _ = out.shape
            # Keep batch dimensions separate: (B, Q) for proper broadcasting
            logit_zero = out[:, :, 0]  # (B, Q)
            log_mean = out[:, :, 1]  # (B, Q)
            log_disp = out[:, :, 2]  # (B, Q) - dispersion parameter
            log_mean = torch.clamp(log_mean, min=self.min_log_scale, max=self.max_log_scale)
            mean = torch.pow(2, log_mean)
            disp = torch.pow(2, log_disp)
            P = ZINB(logit_zero, mean, disp)
            return P

        elif self.distr == 'zig':
            out, _ = self.query_decoder(z, query_seq)  # shape: (B, Q, 3)
            B_q, Q_q, _ = out.shape
            # ZIG parameters: logit_zero, mean (on log1p-space), shape (on log1p-space)
            logit_zero = out[:, :, 0]  # (B, Q)
            mean = out[:, :, 1]  # (B, Q)
            shape = out[:, :, 2]  # (B, Q)
            mean = torch.nn.functional.softplus(mean) + 1e-6
            shape = torch.nn.functional.softplus(shape) + 1e-6
            P = ZIG(logit_zero, mean, shape)
            return P

        elif self.distr == 'categorical': 
            expr_logits, _ = self.query_decoder(z, query_seq)
            P = Categorical(logits=expr_logits)
            return P

        else:
            raise ValueError(f"Invalid distribution '{self.distr}'. Must be 'zinb', 'zinp', 'zig', or 'categorical'.")


    #########################################################################################################################
    def forward(self, gene_seq, expr_seq, query_seq, pert_idx, batch_idx, seq_depth=None): 
        # gene_seq, query_seq, pert_idx, batch_idx share the same tokenspace 

        u_mu, u_logvar = self.encode(gene_seq, expr_seq, pert_idx, batch_idx, seq_depth)

        u = self.reparameterize(u_mu, u_logvar) # shape: (B, latent_dim)

        P = self.decode(u, pert_idx, batch_idx, query_seq, seq_depth)

        return {'P': P, 'u_mu': u_mu, 'u_logvar': u_logvar}  

    def predict_nontargeting(self, u_mu):
        """
        Predict non-targeting status from latent representation u through GRL.
        
        Args:
            u_mu: Latent representation (B, latent_dim)
        
        Returns:
            Logits for binary classification (B, 1)
        """
        u_reversed = self.grl(u_mu)
        logits = self.nontargeting_head(u_reversed)  # (B, 1)
        return logits

    #########################################################################################################################

    def _sample(self, pert_idx, batch_idx, query_seq, seq_depth, 
                device, truncate_val=None, how='sample', dtype=np.int32, 
                max_counts=5000, temperature=1.0):
        B = pert_idx.shape[0]

        with torch.no_grad():
            # Apply automatic mixed precision if requested and on CUDA
            with torch.amp.autocast(device.type):

                u = torch.randn(B, self.latent_dim, device=device)
                if truncate_val is not None: u = torch.clamp(u, min=-truncate_val, max=truncate_val)

                P = self.decode(u, pert_idx, batch_idx, query_seq, seq_depth)

            if how == 'sample':
                # Sample from distribution returns shape (B, Q)
                # Pass temperature to control variance (for ZIG/ZINB)
                samples = P.sample(temperature=temperature)  # (B, Q)
                out = samples.cpu()
            elif how == 'mode':
                # Use the mode of the distribution, shape (B, Q)
                out = P.mode.cpu()  # (B, Q)
            elif how == 'mean':
                # Use the mean of the distribution, shape (B, Q)
                out = P.mean.cpu()  # (B, Q)
            else:
                raise ValueError(f"Unsupported sampling method '{how}'")

            # Round and convert to integer counts
            out = torch.round(out).numpy().astype(dtype)

            out = np.clip(out, 0, max_counts)

            out = csr_matrix(out, dtype=dtype)
            
            return out


    #########################################################################################################################
    def sample(self, pert_idx, batch_idx, query_seq, how='sample', 
                        batch_size=64, seed=None, verbose=True, truncate_val=None, 
                        seq_depth=None, dtype=np.int32, max_counts=5000, temperature=1.0):
        """
        Sample from the VAE decoder given perturbation and batch conditioning.
        
        Args:
            pert_idx: Perturbation token indices (B, 1)
            batch_idx: Batch token indices (B, 1)
            query_seq: Gene token indices to predict expressions for (B, Q) or (Q,)
            how: Sampling method:
                - 'sample': Sample from the distribution (stochastic)
                - 'mode': Use mode/argmax (deterministic, maximum likelihood)
                - 'mean': Use mean/expectation (deterministic)
            batch_size: Maximum batch size for processing (processes in chunks if needed)
            seed: Random seed for reproducibility
            verbose: Whether to print progress during sampling
            truncate_val: Truncate the latent values to [-truncate_val, truncate_val]
            seq_depth: Sequence depth (B, 1)
            temperature: Temperature parameter to control sampling stochasticity (default=1.0).
                        Lower temp = less variance/randomness, higher temp = more variance/randomness.
                        Variance scales linearly with temperature while preserving mean.
                        Only applies when how='sample' and using ZIG/ZINB distributions.
        """

        if seed is not None:
            torch.manual_seed(seed)

        # Input validation
        if pert_idx.shape[0] != batch_idx.shape[0]:
            raise ValueError(f"Batch size mismatch: pert_idx has {pert_idx.shape[0]} samples, batch_idx has {batch_idx.shape[0]}")
        
        B = pert_idx.shape[0] 
        device = pert_idx.device
        
        # Ensure all inputs are on the same device
        pert_idx = pert_idx.to(device)
        batch_idx = batch_idx.to(device)
        query_seq = query_seq.to(device)
        if seq_depth is not None:
            seq_depth = seq_depth.to(device)

        # Expand query_seq to match batch dimension if needed (Q,) -> (B, Q)
        if query_seq.dim() == 1:
            query_seq = query_seq.unsqueeze(0).expand(B, -1)
        
        # Validate sampling method
        valid_methods = ['sample', 'mode', 'mean']
        if how not in valid_methods:
            raise ValueError(f"Invalid sampling method '{how}'. Must be one of {valid_methods}")
        
        results = []
        for batch_ixs in torch.split(torch.arange(B, device=device), batch_size):
            if verbose: 
                print(f'[processing {batch_ixs[-1]+1}/{B}]', end='\r')
            batch_pert_idx = pert_idx[batch_ixs]
            batch_batch_idx = batch_idx[batch_ixs]
            batch_query_seq = query_seq[batch_ixs]
            batch_seq_depth = seq_depth[batch_ixs] if seq_depth is not None else None 
 
            batch_result = self._sample(
                                    pert_idx        = batch_pert_idx, 
                                    batch_idx       = batch_batch_idx, 
                                    query_seq       = batch_query_seq,
                                    seq_depth       = batch_seq_depth,
                                    how             = how, 
                                    truncate_val    = truncate_val,
                                    device          = device,
                                    dtype           = dtype,
                                    max_counts      = max_counts,
                                    temperature     = temperature
                                )
            results.append(batch_result)
        
        # Concatenate results along batch dimension
        results = vstack(results)

        return results
