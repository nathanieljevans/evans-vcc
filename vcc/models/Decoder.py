import torch
import torch.nn as nn
from vcc.models.MLP import MLP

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
        self.mlp = MLP(in_dim=latent_dim + d_model*2,
                       out_dim=n_latents*d_model, 
                       layers=n_layers, 
                       channels=d_ff, 
                       dropout=0)

        self.apply(self._init_weights) 

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02) 

    
    def forward(self, u, z_pert, z_batch):
        # u shape: (B, latent_dim)
        # Project to d_model dimensions: (B, latent_dim) -> (B, latent_dim, d_model)

        B = u.shape[0]
        u = torch.cat([z_pert.view(B, self.d_model), z_batch.view(B, self.d_model), u], dim=1) # shape: (B, latent_dim*2 + n_latents*d_model)

        z = self.mlp(u).view(B, self.n_latents, self.d_model)  # shape: (B, latent_dim, d_model)
        
        return z