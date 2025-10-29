import torch
import torch.nn as nn
import torch.nn.functional as F
from vcc.models.GMMClassifier import GMMClassifier


_norm_dict = {
    'layer': nn.LayerNorm,
    'batch': nn.BatchNorm1d,
    'none': nn.Identity
}

_nonlin_dict = {
    'elu': nn.ELU,
    'relu': nn.ReLU,
    'none': nn.Identity
}

def _build_encoder(n_inp, mlp_hidden, mlp_layers, latent_dim, norm='layer', nonlin='elu', dropout=0.0):

    encoder = []
    encoder.append(nn.Linear(n_inp, mlp_hidden))
    encoder.append(_nonlin_dict[nonlin]())
    encoder.append(_norm_dict[norm](mlp_hidden))
    encoder.append(nn.Dropout(dropout))
    for _ in range(mlp_layers - 1):
        encoder.append(nn.Linear(mlp_hidden, mlp_hidden))
        encoder.append(_nonlin_dict[nonlin]())
        encoder.append(_norm_dict[norm](mlp_hidden))
        encoder.append(nn.Dropout(dropout))
    
    # Remove the final tanh and latent layer - we'll handle this in the VAE class
    encoder = nn.Sequential(*encoder)   
    return encoder

def _build_decoder(latent_dim, n_out, mlp_hidden, mlp_layers, norm='layer', nonlin='elu'):
    decoder = []
    decoder.append(nn.Linear(latent_dim, mlp_hidden))
    decoder.append(_nonlin_dict[nonlin]())  
    decoder.append(_norm_dict[norm](mlp_hidden))
    for _ in range(mlp_layers - 1):
        decoder.append(nn.Linear(mlp_hidden, mlp_hidden))
        decoder.append(_nonlin_dict[nonlin]())
        decoder.append(_norm_dict[norm](mlp_hidden))
    decoder.append(nn.Linear(mlp_hidden, n_out))
    decoder = nn.Sequential(*decoder)
    return decoder

def _build_discriminator(latent_dim, n_out, mlp_hidden, mlp_layers, norm='layer', nonlin='elu', dropout=0.0):
    discriminator = []
    discriminator.append(nn.Linear(latent_dim, mlp_hidden))
    discriminator.append(_nonlin_dict[nonlin]())
    discriminator.append(_norm_dict[norm](mlp_hidden))
    discriminator.append(nn.Dropout(dropout))
    for _ in range(mlp_layers - 1):
        discriminator.append(nn.Linear(mlp_hidden, mlp_hidden))
        discriminator.append(nn.Dropout(dropout))
        discriminator.append(_nonlin_dict[nonlin]())
        discriminator.append(_norm_dict[norm](mlp_hidden))
    discriminator.append(nn.Linear(mlp_hidden, n_out))
    discriminator = nn.Sequential(*discriminator)
    return discriminator


class classOT(nn.Module):
    def __init__(self, n_inp, n_out, mlp_hidden, mlp_layers, latent_dim, gmm_components=3, norm='layer', nonlin='elu', dropout=0.0):
        super().__init__()
        self.n_inp = n_inp
        self.n_out = n_out
        self.mlp_layers = mlp_layers
        self.mlp_hidden = mlp_hidden
        self.latent_dim = latent_dim
        self.dropout = dropout 

        # Build encoder backbone (without final layer)
        self.encoder = _build_encoder(n_inp, mlp_hidden, mlp_layers, latent_dim, norm, nonlin, dropout)
        
        # VAE-specific layers: mean and log variance
        self.mu_layer = nn.Linear(mlp_hidden, latent_dim)
        self.logvar_layer = nn.Linear(mlp_hidden, latent_dim)
        
        self.decoder = _build_decoder(latent_dim, n_inp, mlp_hidden, mlp_layers, norm, nonlin) 
        
        #self.cls = _build_discriminator(latent_dim, n_out, mlp_hidden, mlp_layers, norm, nonlin, dropout) 
        self.cls = GMMClassifier(latent_dim, n_out, n_components=gmm_components, tied_cov=False)

    def encode(self, x):
        """Encode input to mean and log variance"""
        h = self.encoder(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick: sample from N(mu, var) using N(0,1)"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode latent representation to reconstruction"""
        return self.decoder(z)
    
    def classify(self, z):
        """Classify latent representation"""
        return self.cls(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        xhat = self.decode(z)
        yhat = self.classify(z)
        return xhat, yhat, mu, logvar


def kl_divergence_loss(mu, logvar):
    """
    Compute KL divergence loss between N(mu, var) and N(0, 1)
    KL(N(mu, var) || N(0, 1)) = 0.5 * sum(1 + log(var) - mu^2 - var)
    """
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()