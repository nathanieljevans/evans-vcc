

import torch 
import torch.nn as nn

from vcc.models.CrossAttentionLatents import CrossAttentionLatents
from vcc.models.QueryDecoder import QueryDecoder

class encoder(torch.nn.Module):
    def __init__(self, n_genes, n_perts, n_batches, n_expr, d_model, latent_dim, n_latents, 
                    n_layers, n_heads, d_ff, dropout, logvar_clamp=10.0): 
        super().__init__()
        
        self.n_genes = n_genes
        self.n_perts = n_perts
        self.n_batches = n_batches
        self.n_expr = n_expr
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout = dropout
        self.logvar_clamp = logvar_clamp 

        self.cross_attn = CrossAttentionLatents(d_model=d_model, 
                                                n_latents=n_latents, 
                                                n_heads=n_heads, 
                                                d_ff=d_ff, 
                                                dropout=dropout, 
                                                return_attn=False) 

        enc_layer = nn.TransformerEncoderLayer(
                                d_model=d_model,
                                nhead=n_heads,
                                dim_feedforward=d_ff,
                                dropout=dropout,
                                activation="gelu",
                                batch_first=True,
                                )
        self.latent_transformer = nn.TransformerEncoder(encoder_layer=enc_layer, 
                                                        num_layers=n_layers)

        self.query_decoder = QueryDecoder(n_queries_vocab=latent_dim*2, 
                                          d_model=d_model, 
                                          out_dim=1, 
                                          n_heads=n_heads, 
                                          d_ff=d_ff, 
                                          dropout=dropout, 
                                          return_attn=False, 
                                          tie_query_emb=None) 

        self.register_buffer('latent_mu_ixs', torch.arange(latent_dim, dtype=torch.long))
        self.register_buffer('latent_logvar_ixs', torch.arange(latent_dim, 2*latent_dim, dtype=torch.long))

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


    def forward(self, z, z_pert, z_batch): 
        B = z.shape[0]

        z, _ = self.cross_attn(z) # shape: (B, n_latents, d_model)

        z = self.latent_transformer(z) # shape: (B, n_latents, d_model)
        z = torch.cat([z_pert, z_batch, z], dim=1) # shape: (B, n_latents + 2, d_model)

        # Expand index buffers to batch dimension: (latent_dim,) -> (B, latent_dim)
        latent_mu_ixs = self.latent_mu_ixs.unsqueeze(0).expand(B, -1)
        latent_logvar_ixs = self.latent_logvar_ixs.unsqueeze(0).expand(B, -1)

        u_mu, _ = self.query_decoder(z, latent_mu_ixs) # shape: (B, latent_dim, 1)
        u_logvar, _ = self.query_decoder(z, latent_logvar_ixs) # shape: (B, latent_dim, 1)
        
        # Clamp logvar for numerical stability
        u_logvar = torch.clamp(u_logvar, min=-self.logvar_clamp, max=self.logvar_clamp)
        
        # Remove unnecessary last dimension for cleaner shape
        u_mu = u_mu.squeeze(-1)  # shape: (B, latent_dim)
        u_logvar = u_logvar.squeeze(-1)  # shape: (B, latent_dim)

        return u_mu, u_logvar


class decoder(torch.nn.Module):
    def __init__(self, latent_dim, d_model, n_latents, n_layers, n_heads, d_ff, dropout):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout = dropout

        # Project latent vector from (B, latent_dim, 1) to (B, latent_dim, d_model)
        self.latent_proj = nn.Linear(latent_dim, latent_dim*d_model)

        self.cross_attn = CrossAttentionLatents(d_model=d_model, 
                                                n_latents=n_latents, 
                                                n_heads=n_heads, 
                                                d_ff=d_ff, 
                                                dropout=dropout, 
                                                return_attn=False) 

        enc_layer = nn.TransformerEncoderLayer(
                                d_model=d_model,
                                nhead=n_heads,
                                dim_feedforward=d_ff,
                                dropout=dropout,
                                activation="gelu",
                                batch_first=True,
                                )
        self.latent_transformer = nn.TransformerEncoder(encoder_layer=enc_layer, 
                                                        num_layers=n_layers)

        self.apply(self._init_weights) 

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02) 

    
    def forward(self, u, z_pert, z_batch):
        # u shape: (B, latent_dim)
        # Project to d_model dimensions: (B, latent_dim) -> (B, latent_dim, d_model)
        B = u.shape[0]
        u = self.latent_proj(u).view(B, self.latent_dim, self.d_model)  # shape: (B, latent_dim, d_model)
        
        z, _ = self.cross_attn(u) # shape: (B, n_latents, d_model)

        z = torch.cat([z_pert, z_batch, z], dim=1) # shape: (B, n_latents + 2, d_model)

        z = self.latent_transformer(z) # shape: (B, n_latents + 2, d_model)
        return z



class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, layers, channels, dropout):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.layers = layers
        self.channels = channels
        self.dropout = dropout

        seq = [torch.nn.Linear(in_dim, channels), 
               torch.nn.GELU(), 
               torch.nn.Dropout(dropout), 
               torch.nn.LayerNorm(channels)]

        for i in range(layers - 1):
            seq.append(torch.nn.Linear(channels, channels))
            seq.append(torch.nn.GELU())
            seq.append(torch.nn.Dropout(dropout))
            seq.append(torch.nn.LayerNorm(channels))

        seq.append(torch.nn.Linear(channels, out_dim))

        self.seq = torch.nn.Sequential(*seq) 

    def forward(self, x):
        return self.seq(x)

        



class PerceiverVAE(torch.nn.Module):

    def __init__(self, n_genes, n_perts, n_batches, n_expr, d_model, latent_dim, n_latents, 
                    n_layers, n_heads, d_ff, dropout, logvar_clamp=10.0): 

        super().__init__() 

        self.n_genes = n_genes
        self.n_perts = n_perts  
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout = dropout
        self.logvar_clamp = logvar_clamp

        # Unified embedding for genes and perturbations (includes 'non-targeting')
        self.gene_embedding = nn.Embedding(n_genes, d_model) 
        self.expr_embedding = nn.Embedding(n_expr, d_model)  
        self.pre_norm = nn.LayerNorm(d_model)
        
        self.pert_embedding = nn.Embedding(n_perts, d_model)
        self.batch_embedding = nn.Embedding(n_batches, d_model)

        self.pert_norm = nn.LayerNorm(d_model)
        self.batch_norm = nn.LayerNorm(d_model)

        self.encoder = encoder(n_genes, n_perts, n_batches, n_expr, d_model, 
                            latent_dim, n_latents, n_layers, n_heads, d_ff, dropout, logvar_clamp)

        self.decoder = decoder(latent_dim, d_model, n_latents, n_layers, n_heads, 
                                d_ff, dropout)

        self.query_decoder = QueryDecoder(n_queries_vocab=n_genes, 
                                          d_model=d_model, 
                                          out_dim=n_expr, 
                                          n_heads=n_heads, 
                                          d_ff=d_ff, 
                                          dropout=dropout, 
                                          return_attn=False, 
                                          tie_query_emb=self.gene_embedding) 

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sample(self, pert_idx, batch_idx, query_seq=None, grad=False, amp=True, how='mle', temperature=1.0, batch_size=64):

        B = pert_idx.shape[0] 
        device = pert_idx.device

        if query_seq is None:
            query_seq = torch.arange(self.n_genes, dtype=torch.long, device=device)
        
        # Expand query_seq to match batch dimension if needed (Q,) -> (B, Q)
        if query_seq.dim() == 1:
            query_seq = query_seq.unsqueeze(0).expand(B, -1)
        
        self.eval()
        
        # If batch size is smaller than total samples, process in batches
        if B > batch_size:
            results = []
            for i in range(0, B, batch_size):
                end_idx = min(i + batch_size, B)
                batch_pert_idx = pert_idx[i:end_idx]
                batch_batch_idx = batch_idx[i:end_idx]
                batch_query_seq = query_seq[i:end_idx]
                
                # Recursively call sample with smaller batch
                batch_result = self.sample(
                    batch_pert_idx, 
                    batch_batch_idx, 
                    query_seq=batch_query_seq,
                    grad=grad, 
                    amp=amp, 
                    how=how, 
                    temperature=temperature,
                    batch_size=batch_size
                )
                results.append(batch_result)
            
            # Concatenate results along batch dimension
            return torch.cat(results, dim=0)
        
        # Context manager for gradient computation
        grad_context = torch.enable_grad() if grad else torch.no_grad()
        
        with grad_context:
            # Apply automatic mixed precision if requested and on CUDA
            if amp and device.type == 'cuda':
                with torch.amp.autocast(device.type):
                    u = torch.randn(B, self.latent_dim, device=device)
                    
                    z_pert = self.pert_norm(self.pert_embedding(pert_idx)) # shape: (B, 1, d_model)
                    z_batch = self.batch_norm(self.batch_embedding(batch_idx)) # shape: (B, 1, d_model)

                    z = self.decoder(u, z_pert, z_batch)
                    
                    expr_logits, _ = self.query_decoder(z, query_seq) # shape: (B, n_outputs, n_expr)
            else:
                u = torch.randn(B, self.latent_dim, device=device)
                
                z_pert = self.pert_norm(self.pert_embedding(pert_idx)) # shape: (B, 1, d_model)
                z_batch = self.batch_norm(self.batch_embedding(batch_idx)) # shape: (B, 1, d_model)

                z = self.decoder(u, z_pert, z_batch)
                
                expr_logits, _ = self.query_decoder(z, query_seq) # shape: (B, n_outputs, n_expr)
            
            # Apply temperature scaling
            if temperature != 1.0:
                expr_logits = expr_logits / temperature
            
            # Sample based on method
            if how == 'logits':
                return expr_logits
            elif how == 'mle':
                return torch.argmax(expr_logits, dim=-1)
            elif how == 'sample':
                # Sample from the categorical distribution
                probs = torch.softmax(expr_logits, dim=-1)
                # Reshape for multinomial, then reshape back
                flat_probs = probs.view(-1, probs.shape[-1])
                samples = torch.multinomial(flat_probs, num_samples=1)
                return samples.view(probs.shape[:-1])
            elif how == 'expectation':
                probs = expr_logits.softmax(dim=-1)  # (B, seq_len, n_buckets)
                bucket_indices = torch.arange(
                    probs.size(-1), 
                    device=device, 
                    dtype=torch.float32
                )
                return (probs * bucket_indices).sum(dim=-1)  # (B, seq_len)
            else:
                raise ValueError(f"Unknown sampling method '{how}'. Use 'logits', 'mle', 'sample', or 'expectation'.")
        

    def forward(self, gene_seq, expr_seq, query_seq, pert_idx, batch_idx): 

        z_gene = self.gene_embedding(gene_seq) # shape: (B, seq_length, d_model)
        z_expr = self.expr_embedding(expr_seq) # shape: (B, seq_length, d_model)
        z_pert = self.pert_norm(self.pert_embedding(pert_idx)) # shape: (B, 1, d_model)
        z_batch = self.batch_norm(self.batch_embedding(batch_idx)) # shape: (B, 1, d_model)

        z = self.pre_norm(z_gene + z_expr) # shape: (B, seq_length, d_model)

        u_mu, u_logvar = self.encoder(z, z_pert, z_batch) # shape: (B, latent_dim)

        u = self.reparameterize(u_mu, u_logvar) # shape: (B, latent_dim)

        z = self.decoder(u, z_pert, z_batch) # shape: (B, n_latents + 2, d_model)

        expr_logits, _ = self.query_decoder(z, query_seq) # shape: (B, n_outputs, n_expr)

        return {'expr_logits': expr_logits, 'u_mu': u_mu, 'u_logvar': u_logvar}
        
