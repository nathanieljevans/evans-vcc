

import torch 
import torch.nn as nn

from vcc.models.CrossAttentionLatents import CrossAttentionLatents
from vcc.models.QueryDecoder import QueryDecoder


class GeneceiverIO(torch.nn.Module):

    def __init__(self, n_genes, n_perts, n_batches, n_expr, d_model, n_latents, 
                    n_layers, n_heads, d_ff, dropout): 

        super().__init__() 

        self.n_genes = n_genes
        self.n_perts = n_perts  # Keep for backwards compatibility, but not used
        self.d_model = d_model
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout = dropout

        # Unified embedding for genes and perturbations (includes 'non-targeting')
        self.gene_embedding = nn.Embedding(n_genes, d_model) 
        self.expr_embedding = nn.Embedding(n_expr, d_model) 
        # Note: pert_embedding removed - now using gene_embedding for perturbations
        self.batch_embedding = nn.Embedding(n_batches, d_model)

        self.pert_bias = nn.Parameter(torch.randn(1, 1, d_model))
        torch.nn.init.normal_(self.pert_bias, mean=0.0, std=0.02)

        self.batch_bias = nn.Parameter(torch.randn(1, 1, d_model))
        torch.nn.init.normal_(self.batch_bias, mean=0.0, std=0.02)

        self.alpha = nn.Parameter([0])

        self.gene_norm = nn.LayerNorm(d_model)
        self.expr_norm = nn.LayerNorm(d_model)
        self.pert_norm = nn.LayerNorm(d_model)  # Still used for perturbation embeddings (from gene_embedding)
        self.batch_norm = nn.LayerNorm(d_model)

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
        self.latent_transformer = nn.TransformerEncoder(encoder_layer=enc_layer, num_layers=n_layers)

        self.query_decoder = QueryDecoder(n_queries_vocab=n_genes, 
                                          d_model=d_model, 
                                          out_dim=n_expr, 
                                          n_heads=n_heads, 
                                          d_ff=d_ff, 
                                          dropout=dropout, 
                                          return_attn=False, 
                                          tie_query_emb=self.gene_embedding) 

        self.residual_head = nn.Linear(d_model, n_expr)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

        

    def forward(self, gene_seq, expr_seq, pert_idx, batch_idx, query_seq): 

        z_gene = self.gene_norm(self.gene_embedding(gene_seq)) # shape: (B, seq_length, d_model)
        z_expr = self.expr_norm(self.expr_embedding(expr_seq)) # shape: (B, seq_length, d_model)
        # Now pert_idx uses the same gene_embedding (unified vocabulary)
        z_pert = self.pert_norm(self.gene_embedding(pert_idx) + self.pert_bias) # shape: (B, 1, d_model)
        z_batch = self.batch_norm(self.batch_embedding(batch_idx) + self.batch_bias) # shape: (B, 1, d_model)

        z_pert = z_pert
        z_batch = z_batch

        z0 = z_gene + z_expr 

        z, _ = self.cross_attn(z0) # shape: (B, n_latents, d_model)

        z = torch.cat([z, z_pert, z_batch], dim=1) # shape: (B, n_latents + 2, d_model)

        z = self.latent_transformer(z) # shape: (B, n_latents + 2, d_model)

        z, _ = self.query_decoder(z, query_seq) # shape: (B, n_outputs, n_expr)

        assert (gene_seq == query_seq).all(), 'residual head expects gene_seq == query_seq' 

        # help bipass the bottleneck to predict similar expression values to input. 
        alpha = self.alpha.sigmoid().view(1, 1, 1)
        z = alpha * z + (1 - alpha) * self.residual_head(z0) # shape: (B, n_outputs, n_expr)

        return z