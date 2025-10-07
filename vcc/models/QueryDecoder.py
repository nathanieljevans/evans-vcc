import torch
import torch.nn as nn
from typing import Optional, Tuple

class QueryDecoder(nn.Module):
    """
    Cross-attention decoder: queries (indexed) attend to latents, then a head maps to outputs.

    Inputs
    ------
    latents : Tensor, shape (B, M, D)
        The latent sequence (e.g., after encoder cross-attn + latent transformer).
    query_indices : LongTensor, shape (B, Q)
        Indices for query embeddings (e.g., gene ids to predict).
    latent_key_padding_mask : Optional[BoolTensor], shape (B, M)
        True at latent positions to ignore (rare; most leave None).

    Returns
    -------
    preds : Tensor, shape (B, Q, out_dim)
    attn_weights : Optional[Tensor], shape (B, Q, M) if return_attn=True

    Notes
    -----
    - Q = num queries (e.g., genes you want predictions for)
    - K,V = latents
    - Pre-norm + residual + small FFN after cross-attn for stability
    """

    def __init__(
        self,
        n_queries_vocab: int,   # e.g., n_genes
        d_model: int,
        out_dim: int = 1,
        n_heads: int = 8,
        d_ff: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = True,
        return_attn: bool = False,
        tie_query_emb: Optional[nn.Embedding] = None,  # optionally share an existing embedding
    ):
        super().__init__()
        self.d_model = d_model
        self.out_dim = out_dim
        self.n_heads = n_heads
        self.return_attn = return_attn

        if d_ff is None:
            d_ff = 4 * d_model

        # Query embeddings (optionally tie to an external embedding)
        self.query_emb = tie_query_emb if tie_query_emb is not None else nn.Embedding(n_queries_vocab, d_model)

        # Cross-attention: queries -> latents
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
            bias=bias,
        )
        self.dropout = nn.Dropout(dropout)

        # Post-attn FFN
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=bias),
            nn.Dropout(dropout),
        )

        # Prediction head
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, out_dim, bias=bias),
        )

    def forward(
        self,
        latents: torch.Tensor,                       # (B, M, D)
        query_indices: torch.Tensor,                 # (B, Q)
        latent_key_padding_mask: Optional[torch.Tensor] = None,  # (B, M) True=ignore
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, M, D = latents.shape
        assert D == self.d_model, f"D mismatch: latents have {D}, expected {self.d_model}"

        # Build query embeddings
        q = self.query_emb(query_indices)            # (B, Q, D)

        # Pre-norm
        qn  = self.ln_q(q)
        kvn = self.ln_kv(latents)

        # Cross-attention: Q (queries) attends to K,V (latents)
        dec, attn_w = self.attn(
            qn, kvn, kvn,
            key_padding_mask=latent_key_padding_mask
        )                                            # dec: (B, Q, D), attn_w: (B, Q, M) avg over heads

        # Residual + FFN
        dec = q + self.dropout(dec)
        dec = dec + self.ff(self.ln_ff(dec))         # (B, Q, D)

        # Predictions
        preds = self.head(dec)                       # (B, Q, out_dim)

        if self.return_attn:
            return preds, attn_w
        else:
            return preds, None