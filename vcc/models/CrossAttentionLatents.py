import torch
import torch.nn as nn
from typing import Optional, Tuple

class CrossAttentionLatents(nn.Module):
    """
    Cross-attention block where learnable latents query an input sequence.

    Inputs
    ------
    x : Tensor, shape (B, N, D)
        High-dimensional token/sequence embeddings (e.g., genes, pixels, etc.).
    key_padding_mask : Optional[BoolTensor], shape (B, N)
        True at positions to ignore (masked) in `x`.

    Optional Inputs
    ---------------
    latents_init : Optional[Tensor], shape (M, D)
        If provided, overrides the internal learnable latents for this forward pass
        (useful for experiments with different latent inits).

    Returns
    -------
    latents_out : Tensor, shape (B, M, D)
        Updated latent sequence after cross-attention (+ residual + norm + MLP).
    attn_weights : Optional[Tensor], shape (B, M, N)
        Average attention weights across heads (only if return_attn=True).

    Notes
    -----
    - Queries (Q) = latents, Keys/Values (K,V) = input tokens x.
    - Uses pre-norm, residuals, and a small FFN for stability.
    - Set `return_attn=True` to also get attention maps (averaged over heads).
    """

    def __init__(
        self,
        d_model: int,
        n_latents: int,
        n_heads: int = 8,
        d_ff: int = 1024, 
        dropout: float = 0.0,
        bias: bool = True,
        return_attn: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_latents = n_latents
        self.n_heads = n_heads
        self.return_attn = return_attn

        if d_ff is None:
            d_ff = 4 * d_model

        # Learnable latent parameters (shared across batch)
        self.latents = nn.Parameter(torch.randn(n_latents, d_model) / (d_model ** 0.5))

        # Cross-attention + norms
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

        # Post-attn feedforward (Transformer-style)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,                              # (B, N, D)
        key_padding_mask: Optional[torch.Tensor] = None,  # (B, N) True = ignore
        latents_init: Optional[torch.Tensor] = None,  # (M, D) optional override
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, D = x.shape
        assert D == self.d_model, f"D mismatch: x has {D}, expected {self.d_model}"

        # Prepare/broadcast latents across batch
        latents = self.latents if latents_init is None else latents_init
        assert latents.shape == (self.n_latents, self.d_model), \
            f"latents shape must be (M={self.n_latents}, D={self.d_model})"
        latents = latents.unsqueeze(0).expand(B, -1, -1)  # (B, M, D)

        # Pre-norm
        q = self.ln_q(latents)     # (B, M, D)
        kv = self.ln_kv(x)         # (B, N, D)

        # Cross-attention: Q=latents, K/V=input tokens
        # attn returns (B, M, D), attn_weights (B, M, N) averaged over heads
        latents_attn, attn_w = self.attn(
            q, kv, kv,
            key_padding_mask=key_padding_mask
        )
        latents = latents + self.dropout(latents_attn)  # residual

        # Feedforward with pre-norm
        latents = latents + self.ff(self.ln_ff(latents))

        if self.return_attn:
            return latents, attn_w
        else:
            return latents, None

# ----------------------- tiny smoke test -----------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B, N, D = 2, 1000, 128
    M, H = 256, 8

    x = torch.randn(B, N, D)
    mask = torch.zeros(B, N, dtype=torch.bool)
    mask[:, 100:200] = True  # ignore a span

    ca = CrossAttentionLatents(d_model=D, n_latents=M, n_heads=H, d_ff=512, dropout=0.1, return_attn=True)
    latents_out, attn = ca(x, key_padding_mask=mask)
    print(latents_out.shape, None if attn is None else attn.shape)  # (B, M, D) and (B, M, N)
