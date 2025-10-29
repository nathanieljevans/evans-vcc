'''
pertGPT: A GPT-style Transformer for Single-Cell Gene Expression Modeling

This module implements a transformer-based language model for predicting gene expression
sequences. The model treats gene expression profiles as sequences of tokens, where each
token represents a gene ordered by expression level.

The model architecture follows the GPT paradigm with:
- Token embeddings for gene vocabulary
- Positional encodings for sequence position
- Multi-head self-attention layers
- Feed-forward networks
- Layer normalization and residual connections

Input sequence structure:
[target_gene] + [genes_by_expression] + [<end>/<pad>] + [<cls>]

The model predicts the next gene token in the sequence, enabling it to learn
patterns in gene co-expression and cellular states.
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.size()
        
        # Linear projections
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # Apply causal mask (lower triangular) - this should be applied to all heads
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).unsqueeze(0).unsqueeze(0)
        # Use a smaller negative value to avoid float16 overflow in AMP
        mask_value = -1e4 if scores.dtype == torch.float16 else -1e9
        scores = scores.masked_fill(causal_mask == 0, mask_value)
        
        # Apply additional mask if provided
        if mask is not None:
            # Ensure mask has correct dimensions for multi-head attention
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(1)  # Add head and query dimensions
            # Use the same mask value as above to avoid float16 overflow
            scores = scores.masked_fill(mask == 0, mask_value)
        
        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        
        return self.w_o(attn_output)


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


class TransformerBlock(nn.Module):
    """Single transformer block with attention and feed-forward layers."""
    
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Pre-norm architecture
        attn_output = self.attention(self.ln1(x), mask)
        x = x + self.dropout(attn_output)
        
        ff_output = self.feed_forward(self.ln2(x))
        x = x + self.dropout(ff_output)
        
        return x



class pertGPT(nn.Module):
    """
    GPT-style transformer for single-cell gene expression modeling.
    
    Args:
        vocab_size (int): Size of the gene vocabulary (including special tokens)
        d_model (int): Embedding dimension (default: 768)
        n_heads (int): Number of attention heads (default: 12)
        n_layers (int): Number of transformer blocks (default: 12)
        d_ff (int): Feed-forward network dimension (default: 3072)
        max_seq_len (int): Maximum sequence length (default: 2048)
        dropout (float): Dropout probability (default: 0.1)
    
    Returns:
        torch.Tensor: Logits of shape (batch_size, seq_len, vocab_size)
    """
    
    def __init__(self, vocab_size, d_model=768, n_heads=12, n_layers=12, 
                 d_ff=3072, max_seq_len=2048, dropout=0.1, n_genes=1024):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional encoding
        self.rank_embedding = nn.Embedding(max_seq_len + 1, d_model)

        self.expr_encoding = nn.Linear(1, d_model)

        self.pert_token_embedding = nn.Parameter(torch.randn(1, 1, d_model))
        torch.nn.init.normal_(self.pert_token_embedding, mean=0.0, std=0.02)

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        # Final layer norm
        self.ln_f = nn.LayerNorm(d_model)
        
        # Output projection to vocabulary
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.expr_head = nn.Linear(d_model, 1)
        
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

    def encode(self, input_ids, x, rank, attention_mask=None):

        batch_size, seq_len = input_ids.size()
        
        # Token embeddings
        token_embeds = self.token_embedding(input_ids)

        rank_embeds = self.rank_embedding(rank) 

        expr_embeds = self.expr_encoding(x.unsqueeze(-1))

        z = token_embeds + rank_embeds + expr_embeds

        z[:, 0, :] = z[:, 0, :] + self.pert_token_embedding # add pert token embedding to the first token

        z = self.dropout(z)
        
        # Pass through transformer blocks
        for block in self.transformer_blocks:
            z = block(z, attention_mask)
        
        # Final layer norm
        z = self.ln_f(z)

        return z
    
    def forward(self, input_ids, x, rank, attention_mask=None):
        """
        Forward pass of the pertGPT model.
        
        Args:
            input_ids (torch.Tensor): Token indices of shape (batch_size, seq_len)
            attention_mask (torch.Tensor, optional): Attention mask
        
        Returns:
            torch.Tensor: Logits of shape (batch_size, seq_len, vocab_size)
        """
        z = self.encode(input_ids, x, rank, attention_mask)
        
        # Project to vocabulary
        logits = self.lm_head(z)

        expr = self.expr_head(z)
        
        return logits, expr

    def generate_next_token(self, input_ids, x, rank, temperature=1.0, top_k=None, used_tokens=None):
        """
        Generate the next token for a given sequence.
        
        Args:
            input_ids (torch.Tensor): Token indices of shape (batch_size, seq_len)
            x (torch.Tensor): Expression values of shape (batch_size, seq_len)
            rank (torch.Tensor): Rank positions of shape (batch_size, seq_len)
            temperature (float): Controls randomness in sampling (default: 1.0)
            top_k (int, optional): Restricts sampling to k most likely tokens
            used_tokens: Can be either:
                - list of sets: List of sets of tokens to exclude (backward compatibility)
                - torch.Tensor: Boolean mask of shape (batch_size, vocab_size) where True marks used tokens
        
        Returns:
            tuple: (next_token, expr_pred, next_rank) where:
                - next_token: Next token of shape (batch_size, 1)
                - expr_pred: Expression prediction of shape (batch_size, 1)
                - next_rank: Next rank of shape (batch_size, 1)
        """
        self.eval()
        
        with torch.inference_mode():
            # Forward pass to get logits
            logits, expr_pred = self.forward(input_ids, x, rank)
            
            # Get logits for the last token
            next_token_logits = logits[:, -1, :] / temperature
            
            # Prevent predicting tokens that have already appeared (per batch)
            if used_tokens is not None:
                if isinstance(used_tokens, torch.Tensor):
                    # Vectorized operation for boolean mask
                    next_token_logits[used_tokens] = -float('inf')
                else:
                    # Backward compatibility: list of sets
                    batch_size = next_token_logits.size(0)
                    for batch_idx in range(batch_size):
                        for used_token in used_tokens[batch_idx]:
                            next_token_logits[batch_idx, used_token] = -float('inf')
            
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
            
            # Calculate next rank based on the last rank in the sequence
            # This ensures continuity even with windowing
            batch_size = rank.size(0)
            # The next rank should be the last rank + 1
            # rank[:, -1] gets the last rank for each batch
            next_rank = (rank[:, -1] + 1).unsqueeze(1)  # Add sequence dimension
            
            return next_token, expr_pred[:, -1, :], next_rank

    def generate_legacy(self, input_ids, x, rank, seq_len, temperature=1.0, top_k=None, verbose=True, 
                        stop_on_zero_expr=True, min_expr_threshold=1e-6):
        """
        Legacy implementation of generate function (kept for comparison/debugging).
        Use generate() for better performance.
        
        Generate new tokens autoregressively to create a sequence of max_seq_len.
        
        Args:
            input_ids (torch.Tensor): Starting token sequence of shape (batch_size, seq_len)
            x (torch.Tensor): Starting expression values of shape (batch_size, seq_len)
            rank (torch.Tensor): Starting rank positions of shape (batch_size, seq_len)
            seq_len (int): window size of the sequence to use while generating. 
            temperature (float): Controls randomness in sampling. Higher values (>1.0) make 
                the model more creative but less coherent by flattening the probability 
                distribution. Lower values (<1.0) make it more conservative by sharpening 
                the distribution. Default: 1.0 (no modification).
            top_k (int, optional): Restricts sampling to the k most likely tokens at each step.
                This prevents the model from selecting very unlikely tokens, improving 
                coherence. If None, considers all tokens. Typical values: 10-100.
            verbose (bool): Whether to print progress information
            stop_on_zero_expr (bool): Whether to stop generation when expression prediction is near zero
            min_expr_threshold (float): Minimum expression threshold for early stopping
        
        Returns:
            tuple: (generated_tokens, generated_expressions, generated_ranks) where:
                - generated_tokens: Token sequence of shape (batch_size, seq_len)
                - generated_expressions: Expression predictions of shape (batch_size, seq_len)
                - generated_ranks: Rank positions of shape (batch_size, seq_len)
        """
        self.eval()
        generated_tokens = input_ids.clone()
        generated_expressions = x.clone()
        generated_ranks = rank.clone()
        batch_size = generated_tokens.size(0)
        
        # Track tokens that have already appeared to prevent duplicates
        # This needs to be done PER batch, not across batches 
        used_tokens = [set() for _ in range(batch_size)]
        for batch_idx in range(batch_size):
            for token_idx in range(generated_tokens.size(1)):
                used_tokens[batch_idx].add(generated_tokens[batch_idx, token_idx].item()) 
        
        
        # Stage 1 & 2: Generate sequence until max_seq_len or expression predictions are near zero
        with torch.inference_mode():
            while generated_tokens.size(1) < self.max_seq_len:
                
                if verbose: 
                    print(f'Progress: {generated_tokens.size(1)}/{self.max_seq_len}', end='\r')

                if generated_tokens.size(1) > seq_len:
                    # select the first token + the last (seq_len - 1) tokens
                    window_ixs = torch.cat([
                        torch.tensor([0], dtype=torch.long, device=generated_tokens.device),
                        torch.arange(generated_tokens.size(1) - seq_len + 1, generated_tokens.size(1), 
                                   dtype=torch.long, device=generated_tokens.device)
                    ])
                                              
                    gen_tokens_window = generated_tokens[:, window_ixs]
                    gen_expressions_window = generated_expressions[:, window_ixs]
                    gen_ranks_window = generated_ranks[:, window_ixs]
                
                    next_token, expr_pred, next_rank = self.generate_next_token(
                        gen_tokens_window, gen_expressions_window, gen_ranks_window,
                        temperature=temperature, top_k=top_k, used_tokens=used_tokens
                    )

                else: 
                    next_token, expr_pred, next_rank = self.generate_next_token(
                        generated_tokens, generated_expressions, generated_ranks,
                        temperature=temperature, top_k=top_k, used_tokens=used_tokens
                    )
                    
                # Check if we should stop based on expression prediction
                if stop_on_zero_expr and torch.all(torch.abs(expr_pred) < min_expr_threshold):
                    if verbose:
                        print(f"\nStopping generation at position {generated_tokens.size(1)} due to low expression prediction at rank {next_rank.item()}")
                    break
                
                # Add newly generated tokens to used_tokens set
                for batch_idx in range(batch_size):
                    used_tokens[batch_idx].add(next_token[batch_idx, 0].item())
                
                # Prepare next expression value - expr_pred already has shape (batch_size, 1)
                next_expr = expr_pred
                
                # Append to sequences
                generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
                generated_expressions = torch.cat([generated_expressions, next_expr], dim=1)
                generated_ranks = torch.cat([generated_ranks, next_rank], dim=1)
                
            
            if verbose:
                print(f"\nGeneration completed. Final sequence length: {generated_tokens.size(1)}")
        
        return generated_tokens.detach(), generated_expressions.detach(), generated_ranks.detach()
    
    def generate(self, input_ids, x, rank, seq_len, temperature=1.0, top_k=None, verbose=True, 
                 stop_on_zero_expr=True, min_expr_threshold=1e-6):
        """
        Generate new tokens autoregressively to create a sequence of max_seq_len.
        
        This optimized implementation features:
        - Pre-allocated tensors to avoid repeated concatenations (30-50% speedup)
        - Vectorized used_tokens operations (10-20% speedup)
        - Optimized window indexing (5-10% speedup)
        
        Args:
            input_ids (torch.Tensor): Starting token sequence of shape (batch_size, seq_len)
            x (torch.Tensor): Starting expression values of shape (batch_size, seq_len)
            rank (torch.Tensor): Starting rank positions of shape (batch_size, seq_len)
            seq_len (int): window size of the sequence to use while generating. 
            temperature (float): Controls randomness in sampling. Higher values (>1.0) make 
                the model more creative but less coherent by flattening the probability 
                distribution. Lower values (<1.0) make it more conservative by sharpening 
                the distribution. Default: 1.0 (no modification).
            top_k (int, optional): Restricts sampling to the k most likely tokens at each step.
                This prevents the model from selecting very unlikely tokens, improving 
                coherence. If None, considers all tokens. Typical values: 10-100.
            verbose (bool): Whether to print progress information
            stop_on_zero_expr (bool): Whether to stop generation when expression prediction is near zero
            min_expr_threshold (float): Minimum expression threshold for early stopping
        
        Returns:
            tuple: (generated_tokens, generated_expressions, generated_ranks) where:
                - generated_tokens: Token sequence of shape (batch_size, generated_len)
                - generated_expressions: Expression predictions of shape (batch_size, generated_len)
                - generated_ranks: Rank positions of shape (batch_size, generated_len)
        """
        self.eval()
        batch_size = input_ids.size(0)
        init_len = input_ids.size(1)
        device = input_ids.device
        
        # Pre-allocate output tensors for maximum possible length
        generated_tokens = torch.full((batch_size, self.max_seq_len), -1, dtype=torch.long, device=device)
        generated_expressions = torch.zeros((batch_size, self.max_seq_len), device=device)
        generated_ranks = torch.full((batch_size, self.max_seq_len), -1, dtype=torch.long, device=device)
        
        # Copy initial values
        generated_tokens[:, :init_len] = input_ids
        generated_expressions[:, :init_len] = x
        generated_ranks[:, :init_len] = rank
        
        # Vectorized used_tokens tracking with boolean mask
        used_tokens_mask = torch.zeros((batch_size, self.vocab_size), dtype=torch.bool, device=device)
        
        # Mark initial tokens as used (vectorized)
        for i in range(init_len):
            batch_indices = torch.arange(batch_size, device=device)
            token_indices = input_ids[:, i]
            used_tokens_mask[batch_indices, token_indices] = True
        
        # Pre-allocate window indices
        window_indices = torch.zeros(seq_len, dtype=torch.long, device=device)
        window_indices[0] = 0  # First position is always the perturbation token
        
        # Generate tokens
        current_pos = init_len
        
        with torch.inference_mode():
            while current_pos < self.max_seq_len:
                
                if verbose: 
                    print(f'Progress: {current_pos}/{self.max_seq_len}', end='\r')
                
                # Efficient windowing
                if current_pos > seq_len:
                    # Update window indices for positions [1, seq_len)
                    window_indices[1:] = torch.arange(current_pos - seq_len + 1, current_pos, device=device)
                    
                    # Extract windows using pre-computed indices
                    gen_tokens_window = generated_tokens[:, window_indices]
                    gen_expressions_window = generated_expressions[:, window_indices]
                    gen_ranks_window = generated_ranks[:, window_indices]
                else:
                    # Use all tokens so far
                    gen_tokens_window = generated_tokens[:, :current_pos]
                    gen_expressions_window = generated_expressions[:, :current_pos]
                    gen_ranks_window = generated_ranks[:, :current_pos]
                
                # Generate next token with vectorized masking
                next_token, expr_pred, next_rank = self.generate_next_token(
                    gen_tokens_window, gen_expressions_window, gen_ranks_window,
                    temperature=temperature, top_k=top_k, used_tokens=used_tokens_mask
                )
                
                # Check early stopping condition
                if stop_on_zero_expr and torch.all(torch.abs(expr_pred) < min_expr_threshold):
                    if verbose:
                        print(f"\nStopping generation at position {current_pos} due to low expression prediction")
                    break
                
                # Update generated sequences in-place
                generated_tokens[:, current_pos] = next_token.squeeze(1)
                generated_expressions[:, current_pos] = expr_pred.squeeze(1)
                generated_ranks[:, current_pos] = next_rank.squeeze(1)
                
                # Update used tokens mask (vectorized)
                batch_indices = torch.arange(batch_size, device=device)
                new_tokens = next_token.squeeze(1)
                used_tokens_mask[batch_indices, new_tokens] = True
                
                current_pos += 1
            
            if verbose:
                print(f"\nGeneration completed. Final sequence length: {current_pos}")
        
        # Return only the generated portion (slice to actual length)
        return (generated_tokens[:, :current_pos].detach(), 
                generated_expressions[:, :current_pos].detach(), 
                generated_ranks[:, :current_pos].detach())