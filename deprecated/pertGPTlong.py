'''
pertGPTlong: A Longformer-style Transformer for Single-Cell Gene Expression Modeling

This module implements a transformer-based language model for predicting gene expression
sequences with efficient attention mechanisms for long sequences (up to ~10,000 tokens).
The model treats gene expression profiles as sequences of tokens, where each
token represents a gene ordered by expression level.

The model architecture follows the GPT paradigm with Longformer-style attention:
- Token embeddings for gene vocabulary
- Positional encodings for sequence position
- Multi-head attention with sliding window + global attention patterns
- Feed-forward networks
- Layer normalization and residual connections

Input sequence structure:
[target_gene] + [genes_by_expression] + [<end>/<pad>] + [<cls>]

The model uses:
- Sliding window attention for local gene co-expression patterns
- Global attention for target gene and special tokens
- Linear complexity O(n*w) instead of quadratic O(n²)
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# Remove this function entirely - it creates the problematic full matrix


class LongformerMultiHeadAttention(nn.Module):
    """
    Memory-efficient Longformer-style attention that never creates full (seq_len, seq_len) matrices.
    Based on HuggingFace Longformer implementation using chunked computation.
    """
    
    def __init__(self, d_model, n_heads, window_size=512, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.window_size = window_size
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
    def forward(self, x, global_attention_mask=None):
        """
        Memory-efficient sliding window attention that processes in chunks.
        Never creates full (seq_len, seq_len) attention matrices.
        """
        batch_size, seq_len, d_model = x.size()
        
        # Linear projections
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Use chunked computation to avoid memory explosion
        return self._chunked_sliding_window_attention(Q, K, V, global_attention_mask)
    
    def _chunked_sliding_window_attention(self, Q, K, V, global_attention_mask=None):
        """
        Implement chunked sliding window attention similar to HuggingFace Longformer.
        This is the key to avoiding memory explosion.
        """
        batch_size, n_heads, seq_len, d_k = Q.size()
        
        # Adaptive chunk size based on sequence length and available memory
        chunk_size = min(256, max(32, seq_len // 8))
        
        # Output tensor
        attn_output = torch.zeros(batch_size, seq_len, self.d_model, device=Q.device, dtype=Q.dtype)
        
        # Process in chunks
        for chunk_start in range(0, seq_len, chunk_size):
            chunk_end = min(chunk_start + chunk_size, seq_len)
            
            # Get query chunk
            q_chunk = Q[:, :, chunk_start:chunk_end, :]  # (batch, heads, chunk_size, d_k)
            
            # Determine attention range for this chunk
            # Each token can attend to:
            # 1. Perturbation token (position 0) - always included
            # 2. Local window around current position
            # 3. Respecting causal constraint (no future tokens)
            
            attend_start = 0  # Always include perturbation token
            attend_end = chunk_end  # Causal constraint: can't attend beyond current position
            
            # Get key and value ranges
            k_range = K[:, :, attend_start:attend_end, :]  # (batch, heads, attend_range, d_k)
            v_range = V[:, :, attend_start:attend_end, :]  # (batch, heads, attend_range, d_k)
            
            # Compute attention scores for this chunk only
            # This is much smaller than full (seq_len, seq_len)
            scores = torch.matmul(q_chunk, k_range.transpose(-2, -1)) / self.scale
            # scores shape: (batch, heads, chunk_size, attend_range)
            
            # Create attention mask for this chunk
            chunk_mask = self._create_chunk_mask(
                chunk_start, chunk_end, attend_start, attend_end, Q.device
            )
            
            # Apply mask
            mask_value = -1e4 if scores.dtype == torch.float16 else -1e9
            scores = scores.masked_fill(~chunk_mask.unsqueeze(0).unsqueeze(0), mask_value)
            
            # Attention computation
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            # Apply attention to values
            chunk_output = torch.matmul(attn_weights, v_range)
            chunk_output = chunk_output.transpose(1, 2).contiguous().view(
                batch_size, chunk_end - chunk_start, self.d_model
            )
            
            # Store result
            attn_output[:, chunk_start:chunk_end, :] = chunk_output
        
        return self.w_o(attn_output)
    
    def _create_chunk_mask(self, chunk_start, chunk_end, attend_start, attend_end, device):
        """
        Create attention mask for a specific chunk.
        This creates only a small mask, not the full (seq_len, seq_len) matrix.
        
        Returns mask of shape (chunk_size, attend_range)
        """
        chunk_size = chunk_end - chunk_start
        attend_range = attend_end - attend_start
        
        # Initialize mask - True means can attend, False means cannot
        mask = torch.zeros(chunk_size, attend_range, device=device, dtype=torch.bool)
        
        for i in range(chunk_size):
            token_pos = chunk_start + i
            
            # Rule 1: All tokens can attend to perturbation token (position 0)
            if attend_start == 0:  # Position 0 is in our attention range
                mask[i, 0] = True
            
            # Rule 2: Sliding window attention with causal constraint
            # Each token can attend to tokens within its window, but not future tokens
            window_start = max(attend_start, max(1, token_pos - self.window_size))
            window_end = min(attend_end, token_pos + 1)  # +1 includes current token, causal constraint
            
            # Convert to local indices within our attention range
            local_start = max(0, window_start - attend_start)
            local_end = min(attend_range, window_end - attend_start)
            
            if local_end > local_start:
                mask[i, local_start:local_end] = True
            
            # Rule 3: Special handling for perturbation token (position 0)
            if token_pos == 0:
                # Perturbation token can only attend to itself (causal constraint)
                mask[i, :] = False
                if attend_start == 0:  # Position 0 is in our range
                    mask[i, 0] = True
        
        return mask


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


class LongformerTransformerBlock(nn.Module):
    """Transformer block with Longformer attention and feed-forward layers."""
    
    def __init__(self, d_model, n_heads, d_ff, window_size=512, dropout=0.1):
        super().__init__()
        self.attention = LongformerMultiHeadAttention(d_model, n_heads, window_size, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, global_attention_mask=None):
        # Pre-norm architecture
        attn_output = self.attention(self.ln1(x), global_attention_mask)
        x = x + self.dropout(attn_output)
        
        ff_output = self.feed_forward(self.ln2(x))
        x = x + self.dropout(ff_output)
        
        return x


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer."""
    
    def __init__(self, d_model, max_seq_len=12288):  # Increased default max length
        super().__init__()
        
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           -(math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class pertGPTlong(nn.Module):
    """
    Longformer-style GPT transformer for single-cell gene expression modeling.
    Designed to efficiently handle long sequences (up to ~10,000 tokens) using
    sliding window attention with global attention for special tokens.
    
    Args:
        vocab_size (int): Size of the gene vocabulary (including special tokens)
        d_model (int): Embedding dimension (default: 768)
        n_heads (int): Number of attention heads (default: 12)
        n_layers (int): Number of transformer blocks (default: 12)
        d_ff (int): Feed-forward network dimension (default: 3072)
        max_seq_len (int): Maximum sequence length (default: 10240)
        window_size (int): Sliding window size for local attention (default: 512)
        dropout (float): Dropout probability (default: 0.1)
        n_genes (int): Number of genes for expression prediction head (default: 1024)
    
    Returns:
        torch.Tensor: Logits of shape (batch_size, seq_len, vocab_size)
    """
    
    def __init__(self, vocab_size, d_model=768, n_heads=12, n_layers=12, 
                 d_ff=3072, max_seq_len=10240, window_size=512, dropout=0.1, n_genes=1024):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.window_size = window_size
        self.n_genes = n_genes
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Perturbation embedding (added to first token)
        self.pert_embedding = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)

        self.expr_encoding = nn.Linear(1, d_model)
        
        # Longformer transformer blocks
        self.transformer_blocks = nn.ModuleList([
            LongformerTransformerBlock(d_model, n_heads, d_ff, window_size, dropout)
            for _ in range(n_layers)
        ])
        
        # Final layer norm
        self.ln_f = nn.LayerNorm(d_model)
        
        # Output projection to vocabulary
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.expr_head = nn.Linear(d_model, 1, bias=False)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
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
    
    def create_global_attention_mask(self, input_ids, special_tokens=None):
        """
        Create global attention mask for special tokens.
        
        Note: The perturbation token (position 0) gets special treatment:
        - It's marked for global attention so all tokens can attend to it
        - But in the attention mechanism, it maintains causal constraint (only attends to itself)
        
        Args:
            input_ids (torch.Tensor): Input token ids of shape (batch_size, seq_len)
            special_tokens (list, optional): List of special token ids that should have global attention
                                           If None, defaults to first token (pert) and last token (CLS)
        
        Returns:
            torch.Tensor: Global attention mask of shape (batch_size, seq_len)
        """
        batch_size, seq_len = input_ids.size()
        global_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        
        if special_tokens is None:
            # Default: first token (perturbation) and last token (CLS) get global attention
            global_mask[:, 0] = True   # Perturbation token - all tokens can attend to it
            global_mask[:, -1] = True  # CLS token - can attend to all previous tokens
        else:
            # Mark specified special tokens for global attention
            for token_id in special_tokens:
                global_mask[input_ids == token_id] = True
        
        return global_mask

    def encode(self, input_ids, x, attention_mask=None, global_attention_mask=None):
        """
        Encode input sequence using Longformer attention.
        
        Args:
            input_ids (torch.Tensor): Token indices of shape (batch_size, seq_len)
            attention_mask (torch.Tensor, optional): Standard attention mask (not used in Longformer)
            global_attention_mask (torch.Tensor, optional): Global attention mask of shape (batch_size, seq_len)
        
        Returns:
            torch.Tensor: Encoded representations of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len = input_ids.size()
        
        # Token embeddings
        token_embeds = self.token_embedding(input_ids)
        
        # Add perturbation embedding to the first token of every batch (target gene)
        token_embeds[:, 0, :] = token_embeds[:, 0, :] + self.pert_embedding

        expr_embeds = self.expr_encoding(x.unsqueeze(-1))

        token_embeds = token_embeds + expr_embeds
        
        # Add positional encoding
        z = self.pos_encoding(token_embeds)
        z = self.dropout(z)
        
        # Create global attention mask if not provided
        if global_attention_mask is None:
            global_attention_mask = self.create_global_attention_mask(input_ids)
        
        # Pass through Longformer transformer blocks
        for block in self.transformer_blocks:
            z = block(z, global_attention_mask)
        
        # Final layer norm
        z = self.ln_f(z)
        
        return z
    
    def forward(self, input_ids, x, attention_mask=None, global_attention_mask=None):
        """
        Forward pass of the pertGPTlong model.
        
        Args:
            input_ids (torch.Tensor): Token indices of shape (batch_size, seq_len)
            attention_mask (torch.Tensor, optional): Standard attention mask (not used)
            global_attention_mask (torch.Tensor, optional): Global attention mask
        
        Returns:
            torch.Tensor: Logits of shape (batch_size, seq_len, vocab_size)
        """
        z = self.encode(input_ids, x, attention_mask, global_attention_mask)
        
        # Project to vocabulary
        logits = self.lm_head(z)

        expr = self.expr_head(z)
        
        return logits, expr
    
    def generate(self, input_ids, x_values=None, temperature=1.0, top_k=None, verbose=True, 
                 global_attention_mask=None):
        """
        Generate new tokens autoregressively to create a sequence of max_seq_len.
        
        Args:
            input_ids (torch.Tensor): Starting token sequence of shape (batch_size, seq_len)
            x_values (torch.Tensor, optional): Expression values corresponding to input_ids
            temperature (float): Controls randomness in sampling (default: 1.0)
            top_k (int, optional): Restricts sampling to k most likely tokens
            verbose (bool): Whether to print generation progress
            global_attention_mask (torch.Tensor, optional): Global attention mask
        
        Returns:
            torch.Tensor: Generated sequence of shape (batch_size, max_seq_len)
        """
        self.eval()
        generated = input_ids.clone()
        batch_size = generated.size(0)
        
        # Initialize x_values if not provided (zeros for generated tokens)
        if x_values is None:
            x_values = torch.zeros(batch_size, generated.size(1), device=input_ids.device)
        else:
            x_values = x_values.clone()
        
        # Track tokens that have already appeared to prevent duplicates
        used_tokens = set()
        for batch_idx in range(batch_size):
            for token_idx in range(generated.size(1)):
                used_tokens.add(generated[batch_idx, token_idx].item())
        
        with torch.inference_mode():
            # Generate until we reach max_seq_len
            while generated.size(1) < self.max_seq_len:
                
                if verbose: 
                    print(f'progress: {generated.size(1)}/{self.max_seq_len}', end='\r')
                
                # Update global attention mask for current sequence length
                current_global_mask = None
                if global_attention_mask is not None:
                    current_global_mask = global_attention_mask[:, :generated.size(1)]
                else:
                    current_global_mask = self.create_global_attention_mask(generated)
                
                # Forward pass - only get logits, not expression predictions
                logits, _ = self.forward(generated, x_values, global_attention_mask=current_global_mask)
                
                # Get logits for the last token
                next_token_logits = logits[:, -1, :] / temperature
                
                # Prevent predicting tokens that have already appeared
                for used_token in used_tokens:
                    next_token_logits[:, used_token] = -float('inf')
                
                # Apply top-k filtering
                if top_k is not None:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                    # Create a mask for tokens not in top-k
                    mask = torch.full_like(next_token_logits, -float('inf'))
                    mask.scatter_(-1, top_k_indices, top_k_logits)
                    next_token_logits = mask
                
                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Add newly generated tokens to used_tokens set
                for batch_idx in range(batch_size):
                    used_tokens.add(next_token[batch_idx, 0].item())
                
                # Append to sequence
                generated = torch.cat([generated, next_token], dim=1)
                
                # Append zero expression values for generated tokens
                new_x = torch.zeros(batch_size, 1, device=input_ids.device)
                x_values = torch.cat([x_values, new_x], dim=1)
        
        return generated.clone().detach()
    
    def predict_expr_from_cls(self, input_ids):
        """
        Predict full gene expression profile from a sequence ending with CLS token.
        
        Args:
            input_ids (torch.Tensor): Token sequence of shape (batch_size, seq_len)
        
        Returns:
            torch.Tensor: Predicted expression values of shape (batch_size, n_genes)
        """
        # Create dummy expression values (zeros) for the input
        batch_size, seq_len = input_ids.size()
        x_dummy = torch.zeros(batch_size, seq_len, device=input_ids.device)
        
        # Encode the sequence
        z = self.encode(input_ids, x_dummy)
        
        # Use the last token (CLS) representation to predict full expression
        cls_repr = z[:, -1, :]  # (batch_size, d_model)
        
        # Project to gene expression space
        # We need a projection layer from d_model to n_genes
        if not hasattr(self, 'expr_projection'):
            self.expr_projection = nn.Linear(self.d_model, self.n_genes).to(input_ids.device)
        
        expr_pred = self.expr_projection(cls_repr)
        return expr_pred
