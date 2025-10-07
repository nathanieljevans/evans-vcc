import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.autograd import Function


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_param):
        ctx.lambda_param = lambda_param
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_param, None


class GradientReversalLayer(nn.Module):
    """Gradient Reversal Layer for domain adversarial training."""
    
    def __init__(self, lambda_param=0.1):
        super().__init__()
        self.lambda_param = lambda_param
    
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_param)


class pertMLM(nn.Module):
    """Transformer-based model for gene expression prediction and perturbation classification."""
    
    def __init__(self, n_gene, n_batch, d_gene, d_batch, d_expr, n_heads, n_layers, d_ff, dropout=0.1, grl_lambda=0.1):
        super().__init__()
        
        self.d_model = d_gene + d_batch + d_expr
        self.d_expr = d_expr 
        self.d_batch = d_batch
        self.d_gene = d_gene
        self.n_heads = n_heads
        
        # Embeddings
        self.gene_embed = nn.Embedding(n_gene, d_gene)
        self.batch_embed = nn.Embedding(n_batch, d_batch)
        
        # Expression encoder MLP
        self.expr_mlp = nn.Sequential(
            nn.Linear(1, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.d_expr),
        )

        self.expr_norm = nn.LayerNorm(self.d_expr)
        self.batch_norm = nn.LayerNorm(self.d_batch)
        self.gene_norm = nn.LayerNorm(self.d_gene)
        
        # Layer normalization for embeddings
        self.emb_norm = nn.LayerNorm(self.d_model)
        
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
        
        # Output heads
        self.expr_head = nn.Linear(self.d_model, 1)
        self.pert_head = nn.Linear(self.d_model, 1)
        self.batch_head = nn.Linear(self.d_model, n_batch)
        
        # Gradient Reversal Layer for batch adversarial training
        self.GRL = GradientReversalLayer(lambda_param=grl_lambda)
        
        # Initialize weights
        self._init_weights()
        
    def forward(self, seq, x, batch, mask=None):
        """
        Args:
            seq: gene indices [batch_size, seq_len]
            x: expression values [batch_size, seq_len]
            batch: batch indices [batch_size, 1]
            mask: mask for MLM [batch_size, seq_len]
        
        Returns:
            xhat_expr: predicted expression [batch_size, seq_len]
            yhat_pert: perturbation logits [batch_size, seq_len]
        """
        batch_size, seq_len = seq.shape

        # Gene embeddings
        gene_emb = self.gene_norm(self.gene_embed(seq))  # [batch_size, seq_len, d_gene]
        
        # Expression embeddings
        expr_emb = self.expr_norm(self.expr_mlp(x.unsqueeze(-1)))  # [batch_size, seq_len, d_expr]

        # Batch embeddings
        batch_emb = self.batch_norm(self.batch_embed(batch)).expand(-1, seq_len, -1)  # [batch_size, 1, d_batch]

        # Combine embeddings
        token_emb = torch.cat([gene_emb, expr_emb, batch_emb], dim=-1)  # [batch_size, seq_len, d_model]
        token_emb = self.emb_norm(token_emb)  # Normalize combined embeddings
        
        
        # Create key padding mask for MLM-style masking
        # src_key_padding_mask: [batch_size, seq_len+1] where True means "ignore this token"
        key_padding_mask = torch.zeros(batch_size, seq_len, device=seq.device, dtype=torch.bool)
        
        # Apply MLM mask if provided - mask out the MLM tokens so they can't be attended to
        if mask is not None:
            key_padding_mask = mask  # mask is [batch_size, seq_len]
        
        # Transformer encoding - use bidirectional attention with key padding mask
        out = self.transformer(token_emb, src_key_padding_mask=key_padding_mask)
        
        # Predictions
        xhat_expr = self.expr_head(out).squeeze(-1)  # [batch_size, seq_len]
        yhat_pert = self.pert_head(out).squeeze(-1)  # [batch_size, seq_len]

        # Apply gradient reversal or detach if lambda=0 to prevent backward pass through encoder
        if self.GRL.lambda_param == 0:
            out_detached = out.detach()
        else:
            out_detached = self.GRL(out)
        yhat_batch = self.batch_head(out_detached)  # [batch_size, seq_len, n_batch]
        
        return xhat_expr, yhat_pert, yhat_batch
    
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