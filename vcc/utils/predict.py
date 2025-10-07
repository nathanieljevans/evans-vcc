import torch


def predict(model, gene_seq, expr_seq, pert_ix, batch_ix, inference_steps, diffusion_process=None,
            how='mle', device='cuda', temperature=1.0, batch_size=256, verbose=True, use_amp=False): 
    """
    Predict expression values using the trained model with multistep denoising.
    
    This implements the reverse diffusion process:
    1. Start with noisy data (or apply initial noise to input)
    2. Iteratively denoise for inference_steps steps
    3. Each step: model predicts less noisy version from current noisy input
    
    Args:
        model: Trained GeneceiverIO model
        gene_seq: Gene token indices (B, seq_len)
        expr_seq: Expression values as starting input (B, seq_len)
        pert_ix: Perturbation token index (B, 1)
        batch_ix: Batch token index (B, 1)
        diffusion_process: DiffusionProcess instance for adding noise
        inference_steps: Number of denoising steps to perform
        how: 'mle' for argmax, 'sample' for sampling from distribution
        device: Device to run on
        temperature: Temperature for sampling
        batch_size: Batch size for inference (default: 256, much larger than before)
        verbose: Print progress
        use_amp: Use automatic mixed precision for faster inference
    
    Returns:
        out: Predicted expression values (B, seq_len)
    """
    model = model.to(device)
    model = model.eval()

    # Move all data to GPU once at the start
    gene_seq = gene_seq.to(device)
    pert_ix = pert_ix.to(device)
    batch_ix = batch_ix.to(device)
    current_expr = expr_seq.to(device)
    
    # Apply initial noise to create starting point for denoising
    # This simulates having noisy observations that we want to denoise
    if (inference_steps > 0) and (diffusion_process is not None):
        with torch.no_grad():
            _, current_expr = diffusion_process.diffusion(current_expr, steps=inference_steps)
    
    # Iterative denoising loop
    for step in range(inference_steps):
        
        step_out = torch.zeros_like(current_expr, dtype=torch.long, device=device)
        
        # Process in batches to avoid memory issues
        num_samples = expr_seq.size(0)
        n_batches = (num_samples + batch_size - 1) // batch_size
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, num_samples)
            
            if verbose:
                print(f'step {step+1}/{inference_steps} [batch {batch_idx+1}/{n_batches}]', end='\r')

            with torch.no_grad():
                # Use autocast for mixed precision if enabled
                if use_amp:
                    with torch.amp.autocast(device_type='cuda'):
                        batch_out = model(
                            gene_seq[start_idx:end_idx],
                            current_expr[start_idx:end_idx],
                            pert_ix[start_idx:end_idx],
                            batch_ix[start_idx:end_idx],
                            gene_seq[start_idx:end_idx]  # query_seq = gene_seq for residual connection
                        )
                else:
                    batch_out = model(
                        gene_seq[start_idx:end_idx],
                        current_expr[start_idx:end_idx],
                        pert_ix[start_idx:end_idx],
                        batch_ix[start_idx:end_idx],
                        gene_seq[start_idx:end_idx]  # query_seq = gene_seq for residual connection
                    )

            if how == 'mle': 
                step_out[start_idx:end_idx] = batch_out.argmax(dim=-1)  
            elif how == 'sample': 
                # sample with temperature
                batch_out = batch_out / temperature 
                probs = batch_out.softmax(dim=-1) 
                step_out[start_idx:end_idx] = torch.distributions.Categorical(probs=probs).sample() 
            elif how == 'expectation':
                probs = (batch_out / temperature).softmax(dim=-1)  # (B, seq_len, n_buckets)
                bucket_indices = torch.arange(
                    probs.size(-1), 
                    device=device, 
                    dtype=torch.float32
                )
                expected_value = (probs * bucket_indices).sum(dim=-1)  # (B, seq_len)
                
                step_out[start_idx:end_idx] = expected_value.round().long()
            else: 
                raise ValueError(f'how must be one of "mle", "sample", or "expectation", got {how}')

        
        # Update current expression for next denoising step (stays on GPU)
        current_expr = step_out

    if verbose:
        print()  # New line after progress
    
    # Only move back to CPU at the very end
    return current_expr.cpu()
