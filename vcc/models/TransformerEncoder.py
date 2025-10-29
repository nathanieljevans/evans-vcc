import torch
import torch.nn as nn

from vcc.models.CrossAttentionLatents import CrossAttentionLatents
from vcc.models.MLP import MLP
from vcc.models.QueryDecoder import QueryDecoder


class Encoder(torch.nn.Module):
    def __init__(self, d_model, latent_dim, n_latents, 
                    n_layers, n_heads, d_ff, dropout, logvar_clamp=10.0): 
        super().__init__()
        
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout = dropout
        self.logvar_clamp = logvar_clamp 

        self.cross_attn_in = CrossAttentionLatents(d_model=d_model, 
                                                n_latents=n_latents, 
                                                n_heads=n_heads, 
                                                d_ff=d_ff, 
                                                dropout=dropout, 
                                                return_attn=False) 

        self.transformer_encoder = nn.TransformerEncoder(
                                            encoder_layer=nn.TransformerEncoderLayer(
                                                        d_model=d_model,
                                                        nhead=n_heads,
                                                        dim_feedforward=d_ff,
                                                        dropout=dropout,
                                                        activation="gelu",
                                                        batch_first=True,
                                                        )
                                            , num_layers=n_layers)

        self.latent_query_decoder = QueryDecoder(n_queries_vocab=latent_dim*2, 
                                        d_model=d_model, 
                                        out_dim=1, 
                                        n_heads=n_heads, 
                                        d_ff=d_ff, 
                                        dropout=dropout, 
                                        return_attn=False, 
                                        tie_query_emb=None)

        self.register_buffer('latent_ixs', torch.arange(latent_dim*2, dtype=torch.long).unsqueeze(0))

    def forward(self, z, z_pert, z_batch): 
        B = z.shape[0]

        z, _ = self.cross_attn_in(z) # shape: (B, n_latents, d_model)
        z = torch.cat([z_pert, z_batch, z], dim=1) # shape: (B, latent_dim + d_model*2, d_model)
        z = self.transformer_encoder(z) # shape: (B, n_latents + 2, d_model)
        z, _ = self.latent_query_decoder(z, self.latent_ixs.expand(B, -1)) # shape: (B, latent_dim*2, d_model)
        
        u_mu, u_logvar = z.split(self.latent_dim, dim=1) # shape: (B, latent_dim), (B, latent_dim)

        # Clamp logvar for numerical stability
        u_logvar = torch.clamp(u_logvar, min=-self.logvar_clamp, max=self.logvar_clamp)
        
        # Remove unnecessary last dimension for cleaner shape
        u_mu = u_mu.squeeze(-1)  # shape: (B, latent_dim)
        u_logvar = u_logvar.squeeze(-1)  # shape: (B, latent_dim)

        return u_mu, u_logvar