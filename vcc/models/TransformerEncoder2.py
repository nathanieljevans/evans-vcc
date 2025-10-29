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
                                                n_latents=latent_dim, 
                                                n_heads=n_heads, 
                                                d_ff=d_ff, 
                                                dropout=0, 
                                                return_attn=False) 

        self.mlp = MLP(in_dim = d_model, out_dim = 2, layers = 2, channels = d_ff, dropout = 0)

    def forward(self, z, z_pert, z_batch): 

        B = z.shape[0]

        z = torch.cat([z_pert, z_batch, z], dim=1) # shape: (B, latent_dim + d_model*2, d_model)

        z, _ = self.cross_attn_in(z)#.view(B*self.latent_dim, self.d_model) # shape: (B, latent_dim, d_model)

        z = self.mlp(z)#.view(BB, self.latent_dim, 2) # shape: (B, latent_dim, 2)

        u_mu = z[:, :, 0]
        u_logvar = z[:, :, 1]

        # Clamp logvar for numerical stability
        u_logvar = torch.clamp(u_logvar, min=-self.logvar_clamp, max=self.logvar_clamp)
        
        return u_mu, u_logvar