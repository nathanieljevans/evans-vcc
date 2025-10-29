import torch
import torch.nn as nn

from vcc.models.CrossAttentionLatents import CrossAttentionLatents
from vcc.models.MLP import MLP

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

        self.cross_attn = CrossAttentionLatents(d_model=d_model, 
                                                n_latents=n_latents, 
                                                n_heads=n_heads, 
                                                d_ff=d_ff, 
                                                dropout=dropout, 
                                                return_attn=False) 

        self.mlp = MLP(in_dim=d_model*2 + n_latents*d_model,
                       out_dim=latent_dim*2, 
                       layers=n_layers, 
                       channels=d_ff, 
                       dropout=0)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


    def forward(self, z, z_pert, z_batch): 
        B = z.shape[0]

        z, _ = self.cross_attn(z) # shape: (B, n_latents, d_model)
        z = z.reshape(B, self.n_latents*self.d_model) 
        z = torch.cat([z_pert.view(B, self.d_model), z_batch.view(B, self.d_model), z], dim=1) # shape: (B, latent_dim*2 + n_latents*d_model)
        
        out = self.mlp(z) # shape: (B, latent_dim*2) 

        u_mu, u_logvar = out.split(self.latent_dim, dim=1) # shape: (B, latent_dim), (B, latent_dim)

        # Clamp logvar for numerical stability
        u_logvar = torch.clamp(u_logvar, min=-self.logvar_clamp, max=self.logvar_clamp)
        
        # Remove unnecessary last dimension for cleaner shape
        u_mu = u_mu.squeeze(-1)  # shape: (B, latent_dim)
        u_logvar = u_logvar.squeeze(-1)  # shape: (B, latent_dim)

        return u_mu, u_logvar