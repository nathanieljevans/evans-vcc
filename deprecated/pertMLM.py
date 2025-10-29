import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.autograd import Function


class pertMLM(nn.Module):
    """Transformer encoder for masked expression reconstruction with perturbation conditioning.

    Summary
    - Token representation is the sum of four components per gene: (1) a learned gene ID embedding,
      (2) an expression-value encoding via a small MLP, (3) a batch embedding, and (4) a perturbation
      embedding shared across all tokens in the sample. A TransformerEncoder contextualizes these
      token embeddings. Two heads are used: a regression head to reconstruct expression magnitudes
      and a logistic head to predict non-zero probability (zero-inflation modeling).

    Why this can learn informative perturbation embeddings
    - The perturbation vector is injected into every token and receives gradient signal from many
      masked positions, encouraging it to capture global, causal shifts induced by the perturbation
      that help reconstruct held-out genes. Contextual attention helps separate perturbation effects
      from baseline expression and batch effects.

    Failure modes / caveats
    - If the loss is computed on unmasked (visible) tokens or if targets leak through inputs, the
      model can learn an identity mapping and the perturbation embedding will be weakly supervised.
      Ensure the training loss is computed only on masked positions and consider hiding masked tokens
      as keys in attention (using `src_key_padding_mask`) so they cannot attend to themselves.
    - With low mask rates or heavy shortcuts (e.g., strong expression embedding, weak regularization),
      gradients into `pert_embed` may be dominated by easier cues. Increase mask rate moderately,
      add dropout, or include auxiliary objectives (e.g., supervised/contrastive perturbation tasks)
      to strengthen supervision on the perturbation vectors.
    - Severe class imbalance in zero-inflation requires `BCEWithLogitsLoss(pos_weight=...)` to avoid
      degenerate solutions.

    Practical notes
    - Export downstream perturbation representations via `model.pert_embed.weight` (optionally
      normalized). These are learned jointly with the reconstruction objective.
    - Mixed precision should be device-aware (enable autocast only on CUDA). """
    
    def __init__(self, n_gene, n_batch, n_pert, d_model, n_heads, n_layers, d_ff, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.n_heads = n_heads
        
        # Embeddings
        self.gene_embed = nn.Embedding(n_gene, d_model)
        self.batch_embed = nn.Embedding(n_batch, d_model)
        self.pert_embed = nn.Embedding(n_pert, d_model)

        self.expr_mask = nn.Parameter(torch.randn(1, 1, d_model))
        torch.nn.init.normal_(self.expr_mask, mean=0.0, std=0.02)

        # Expression encoder MLP
        self.expr_mlp = nn.Sequential(
            nn.Linear(1, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.d_model),
        )

        self.gene_norm = nn.LayerNorm(self.d_model)
        self.expr_norm = nn.LayerNorm(self.d_model)
        self.pert_norm = nn.LayerNorm(self.d_model)
        self.batch_norm = nn.LayerNorm(self.d_model)
        
        # Transformer encoder
        encoder_layer = TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            activation='gelu',
            dropout=dropout,
            batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, n_layers)
        
        # Output decoder
        self.log1p_head = nn.Linear(self.d_model, 1)
        self.zeros_head = nn.Linear(self.d_model, 1) 
        
        # Initialize weights
        self._init_weights()
        
    def forward(self, seq, x, batch, pert, mask=None):
        """
        Args:
            seq: gene indices [batch_size, seq_len]
            x: expression values (same scale as targets) [batch_size, seq_len]
            batch: batch indices [batch_size, 1]
            pert: perturbation indices [batch_size, 1]
            mask: boolean mask for MLM; True marks masked tokens [batch_size, seq_len]

        Returns:
            expr_out: predicted expression values [batch_size, seq_len, 1]
            zeros_out: logits for P(non-zero) [batch_size, seq_len, 1]
        """
        
        batch_size, seq_len = seq.shape

        # Gene embeddings
        gene_emb = self.gene_norm(self.gene_embed(seq))  # [batch_size, seq_len, d_model]
        
        # Expression embeddings
        expr_emb = self.expr_norm(self.expr_mlp(x.unsqueeze(-1)))  # [batch_size, seq_len, d_expr]

        # Batch embeddings
        batch_emb = self.batch_norm(self.batch_embed(batch)).view(-1, 1, self.d_model)

        # pert embeddings 
        pert_emb = self.pert_norm(self.pert_embed(pert)).view(-1, 1, self.d_model)

        if mask is not None: 
            mask_exp = mask.unsqueeze(-1)                      # [B, L, 1]
            masked_token = self.expr_norm(self.expr_mask)      # [1, 1, d]
            expr_emb = torch.where(mask_exp, masked_token.expand_as(expr_emb), expr_emb)

        token_emb = gene_emb + expr_emb  
        token_emb = torch.cat([pert_emb, batch_emb, token_emb], dim=1)
        
        # Apply MLM mask if provided - mask out the MLM tokens so they can't be attended to
        if mask is not None:
            key_padding_mask = mask  # mask is [batch_size, seq_len]
        else: 
            # Create key padding mask for MLM-style masking
            # src_key_padding_mask: [batch_size, seq_len+1] where True means "ignore this token"
            key_padding_mask = torch.zeros(batch_size, seq_len, device=seq.device, dtype=torch.bool)

        # add mask elements for batch and pert token embeddings 
        key_padding_mask = torch.cat([torch.zeros(batch_size, 2, device=seq.device, dtype=torch.bool), key_padding_mask], dim=1)
        
        # Transformer encoding - use bidirectional attention with key padding mask
        out = self.transformer(token_emb, src_key_padding_mask=key_padding_mask)

        # remove the pert and batch token embeddings 
        out = out[:, 2:, :]
        
        log1p_out = self.log1p_head(out) # expr value 
        zeros_out = self.zeros_head(out) # logits for zero vs nonzero 
        
        return log1p_out, zeros_out
    
    def _init_weights(self):
        """Initialize weights with Xavier/Glorot initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)