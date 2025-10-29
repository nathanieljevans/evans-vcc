import torch
import torch.nn as nn
from vcc.models.MLP import MLP
from vcc.models.CrossAttentionLatents import CrossAttentionLatents


class Decoder(torch.nn.Module):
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
        #self.lin_proj = nn.Linear(latent_dim + d_model*2, n_latents*d_model) 
        self.u_proj = torch.nn.Linear(1, d_model)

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

        self.cross_attn_out = CrossAttentionLatents(d_model=d_model, 
                                                n_latents=n_latents + 2, 
                                                n_heads=n_heads, 
                                                d_ff=d_ff, 
                                                dropout=dropout, 
                                                return_attn=False) 

    
    def forward(self, u, z_pert, z_batch):
        # u shape: (B, latent_dim)
        # z_pert shape: (B, 1, d_model)
        # z_batch shape: (B, 1, d_model)
        # Project to d_model dimensions: (B, latent_dim) -> (B, latent_dim, d_model)

        B = u.shape[0]

        #u = torch.cat([z_pert.view(B, self.d_model), z_batch.view(B, self.d_model), u], dim=1) # shape: (B, latent_dim + d_model*2)
        #u = self.lin_proj(u).view(B, self.n_latents, self.d_model) # shape: (B, n_latents, d_model)

        z_u = self.u_proj(u.unsqueeze(-1)) # shape: (B, latent_dim, d_model) 
        z = torch.cat([z_pert, z_batch, z_u], dim=1) # shape: (B, latent_dim + 2, d_model)

        z, _ = self.cross_attn_out(z) # shape: (B, n_latents + 2, d_model)

        z = self.transformer_encoder(z) # shape: (B, n_latents + 2, d_model)
        
        return z