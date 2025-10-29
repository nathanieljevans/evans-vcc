# Rejection Sampling for VAE Sample Quality Improvement

**Author:** System Analysis  
**Date:** October 19, 2025  
**Context:** evans-vcc PerceiverVAE workflow  
**Related:** VAE_WORKFLOW_SUMMARY.md

---

## 1. Motivation

### The Problem

The current VAE workflow samples cells from a latent prior `u ~ N(0, I)` and decodes them conditioned on perturbation and batch. However, this approach has limitations:

1. **Biological Implausibility**: Not all samples from the prior correspond to realistic cells
2. **Prior-Posterior Mismatch**: N(0, I) prior may not match the aggregate posterior distribution
3. **Out-of-Distribution Samples**: Model may generate unrealistic expression patterns in low-density regions
4. **Quality Variance**: Some samples are high-quality, others are poor, with no filtering mechanism

### The Solution

**Rejection sampling** provides a post-hoc filtering mechanism to improve sample quality by accepting only biologically plausible samples. Two main approaches:

1. **Direct Rejection Sampling**: Use a discriminator to accept/reject samples at inference time
2. **GAN-Style Fine-Tuning**: Train the generator (VAE decoder) adversarially to produce only acceptable samples

---

## 2. Approach 1: Direct Rejection Sampling

### 2.1 Overview

Generate multiple candidate samples and keep only those that pass a quality threshold according to a learned or rule-based discriminator.

### 2.2 Algorithm

```python
def rejection_sampling(vae, discriminator, pert_idx, batch_idx, gene_seq, 
                       n_samples_desired=1000, threshold=0.5, max_attempts=10000):
    """
    Generate samples from VAE and reject implausible ones.
    
    Args:
        vae: Trained PerceiverVAE model
        discriminator: Binary classifier (real vs fake cells)
        pert_idx: Perturbation condition (B, 1)
        batch_idx: Batch condition (B, 1)
        gene_seq: Genes to predict (Q,)
        n_samples_desired: Number of accepted samples to generate
        threshold: Acceptance probability threshold (0-1)
        max_attempts: Maximum samples to try before giving up
        
    Returns:
        accepted_samples: (n_samples_desired, Q) expression counts
        acceptance_rate: Fraction of samples accepted
    """
    accepted_samples = []
    n_attempts = 0
    
    vae.eval()
    discriminator.eval()
    
    with torch.no_grad():
        while len(accepted_samples) < n_samples_desired and n_attempts < max_attempts:
            # Generate batch of candidates
            batch_size = min(1000, n_samples_desired - len(accepted_samples))
            
            # Sample from VAE
            candidates = vae.sample(
                pert_idx=pert_idx[:batch_size],
                batch_idx=batch_idx[:batch_size],
                query_seq=gene_seq,
                how='sample'  # or 'mean'
            )  # (batch_size, Q)
            
            # Score candidates with discriminator
            scores = discriminator(candidates)  # (batch_size,)
            
            # Accept samples above threshold
            accepted_mask = scores > threshold
            accepted_batch = candidates[accepted_mask]
            
            accepted_samples.append(accepted_batch)
            n_attempts += batch_size
    
    accepted_samples = torch.cat(accepted_samples, dim=0)[:n_samples_desired]
    acceptance_rate = len(accepted_samples) / n_attempts
    
    return accepted_samples, acceptance_rate
```

### 2.3 Discriminator Architectures

#### Option A: Simple MLP Discriminator

```python
class CellDiscriminator(nn.Module):
    """Binary classifier: real cell vs VAE-generated cell."""
    
    def __init__(self, n_genes, hidden_dims=[2048, 1024, 512]):
        super().__init__()
        
        layers = []
        in_dim = n_genes
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3)
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (B, n_genes) expression counts
        Returns:
            prob: (B,) probability of being a real cell
        """
        return self.net(x).squeeze(-1)
```

#### Option B: Feature-Based Discriminator

```python
class FeatureDiscriminator(nn.Module):
    """Discriminator that checks biological features."""
    
    def __init__(self, n_genes, feature_extractors):
        super().__init__()
        self.feature_extractors = feature_extractors
        
        # Combine multiple biological checks
        n_features = len(feature_extractors)
        self.scorer = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """Check multiple biological constraints."""
        features = []
        
        for extractor in self.feature_extractors:
            features.append(extractor(x))
        
        features = torch.stack(features, dim=-1)  # (B, n_features)
        return self.scorer(features).squeeze(-1)


# Example feature extractors:
def total_count_check(x, expected_mean=5000, expected_std=2000):
    """Check if total UMI count is reasonable."""
    total = x.sum(dim=-1)
    z_score = torch.abs((total - expected_mean) / expected_std)
    return torch.exp(-z_score)  # High score if close to expected

def zero_fraction_check(x, expected_fraction=0.6, tolerance=0.15):
    """Check if zero-inflation is reasonable."""
    zero_frac = (x == 0).float().mean(dim=-1)
    distance = torch.abs(zero_frac - expected_fraction)
    return torch.exp(-distance / tolerance)

def gene_correlation_check(x, reference_corr_matrix):
    """Check if gene-gene correlations match reference."""
    batch_corr = compute_correlation_matrix(x)
    distance = F.mse_loss(batch_corr, reference_corr_matrix, reduction='none').mean(dim=(-2, -1))
    return torch.exp(-distance)
```

### 2.4 Training the Discriminator

```python
def train_discriminator(discriminator, vae, train_loader, n_epochs=10):
    """
    Train discriminator to distinguish real cells from VAE samples.
    
    Strategy:
        - Positive examples: Real cells from training data
        - Negative examples: VAE-generated cells
    """
    optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
    criterion = nn.BCELoss()
    
    vae.eval()  # Keep VAE frozen
    
    for epoch in range(n_epochs):
        for batch in train_loader:
            gene_seq, expr_seq, batch_idx, pert_idx = batch
            batch_size = gene_seq.size(0)
            
            # Real cells (label = 1)
            real_cells = expr_seq.float()  # (B, Q)
            real_labels = torch.ones(batch_size, device=real_cells.device)
            
            # Fake cells from VAE (label = 0)
            with torch.no_grad():
                fake_cells = vae.sample(
                    pert_idx=pert_idx,
                    batch_idx=batch_idx,
                    query_seq=gene_seq[0],  # Use same gene sequence
                    how='sample'
                ).float()
            fake_labels = torch.zeros(batch_size, device=fake_cells.device)
            
            # Combine real and fake
            all_cells = torch.cat([real_cells, fake_cells], dim=0)
            all_labels = torch.cat([real_labels, fake_labels], dim=0)
            
            # Shuffle
            perm = torch.randperm(all_cells.size(0))
            all_cells = all_cells[perm]
            all_labels = all_labels[perm]
            
            # Train discriminator
            optimizer.zero_grad()
            predictions = discriminator(all_cells)
            loss = criterion(predictions, all_labels)
            loss.backward()
            optimizer.step()
            
            # Logging
            accuracy = ((predictions > 0.5) == (all_labels > 0.5)).float().mean()
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}, Acc: {accuracy.item():.4f}")
    
    return discriminator
```

### 2.5 Advantages of Direct Rejection Sampling

1. **No Retraining**: Works with existing VAE without modification
2. **Flexible Criteria**: Can use multiple discriminators or rule-based filters
3. **Interpretable**: Clear separation between generation and filtering
4. **Safe**: Doesn't risk degrading VAE performance
5. **Composable**: Can combine multiple rejection criteria
6. **Targeted**: Can use different discriminators for different perturbations

### 2.6 Challenges of Direct Rejection Sampling

1. **Computational Cost**: May need to generate many samples to get enough accepted ones
   - If acceptance rate is 10%, need to generate 10× desired samples
   - Slows down inference significantly

2. **Discriminator Quality**: Effectiveness depends entirely on discriminator
   - Poor discriminator may reject good samples or accept bad ones
   - Requires careful training and validation

3. **Overfitting Risk**: Discriminator may memorize training set
   - May reject novel but valid cell states
   - Reduces diversity of generated samples

4. **Threshold Sensitivity**: Results depend heavily on acceptance threshold
   - Too high: Very low acceptance rate
   - Too low: Accepts low-quality samples

5. **No Generator Improvement**: VAE itself doesn't get better
   - Just filters out bad samples
   - Underlying distribution quality unchanged

6. **Acceptance Rate Unpredictability**: Hard to estimate how many attempts needed
   - May run out of attempts without reaching desired sample count
   - Requires adaptive strategies

---

## 3. Approach 2: GAN-Style Adversarial Fine-Tuning

### 3.1 Overview

Instead of rejecting samples post-hoc, train the VAE generator adversarially so it learns to produce only acceptable samples directly.

### 3.2 Architecture

```
                    ┌──────────────┐
                    │ Discriminator│
                    │   (Frozen    │
                    │    or not)   │
                    └──────┬───────┘
                           │
                    [Real or Fake?]
                           │
                           ▲
                           │
    ┌──────────────────────┴───────────────────────┐
    │                                               │
    │                                               │
┌───┴────┐                                  ┌───────┴─────┐
│  Real  │                                  │  Generated  │
│  Cells │                                  │    Cells    │
│  (Data)│                                  │   from VAE  │
└────────┘                                  └───────▲─────┘
                                                    │
                                            ┌───────┴──────┐
                                            │  VAE Decoder │
                                            │ (Fine-tuning)│
                                            └───────▲──────┘
                                                    │
                                            ┌───────┴──────┐
                                            │   u ~ N(0,I) │
                                            │   + pert     │
                                            │   + batch    │
                                            └──────────────┘
```

### 3.3 Training Algorithm

```python
def adversarial_finetune_vae(vae, discriminator, train_loader, 
                             n_epochs=5, lambda_adv=0.1, lambda_recon=1.0):
    """
    Fine-tune VAE decoder adversarially to fool discriminator.
    
    Loss = lambda_recon * L_reconstruction + lambda_adv * L_adversarial
    
    Where:
        L_reconstruction: Original VAE loss (ELBO)
        L_adversarial: Adversarial loss (fool discriminator)
    """
    
    # Optimizers
    vae_optimizer = torch.optim.Adam(vae.parameters(), lr=1e-5)  # Lower LR for fine-tuning
    disc_optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
    
    # Loss functions
    recon_criterion = lambda P, target: -P.log_prob(target).mean()
    adv_criterion = nn.BCELoss()
    
    for epoch in range(n_epochs):
        for batch_idx, (gene_seq, expr_seq, batch_idx_tensor, pert_idx) in enumerate(train_loader):
            
            # ==========================================
            # Step 1: Train Discriminator
            # ==========================================
            discriminator.train()
            vae.eval()
            
            disc_optimizer.zero_grad()
            
            # Real cells
            real_cells = expr_seq.float()
            real_labels = torch.ones(real_cells.size(0), device=real_cells.device)
            real_preds = discriminator(real_cells)
            loss_real = adv_criterion(real_preds, real_labels)
            
            # Fake cells from current VAE
            with torch.no_grad():
                fake_cells = vae.sample(
                    pert_idx=pert_idx,
                    batch_idx=batch_idx_tensor,
                    query_seq=gene_seq[0],
                    how='sample'
                ).float()
            
            fake_labels = torch.zeros(fake_cells.size(0), device=fake_cells.device)
            fake_preds = discriminator(fake_cells)
            loss_fake = adv_criterion(fake_preds, fake_labels)
            
            # Combined discriminator loss
            loss_disc = (loss_real + loss_fake) / 2
            loss_disc.backward()
            disc_optimizer.step()
            
            # ==========================================
            # Step 2: Train VAE Generator (Decoder)
            # ==========================================
            vae.train()
            discriminator.eval()  # Or keep training (can do both)
            
            vae_optimizer.zero_grad()
            
            # Standard VAE loss (reconstruction + KL)
            n_half = gene_seq.size(1) // 2
            gene_seq_input = gene_seq[:, :n_half]
            expr_seq_input = expr_seq[:, :n_half]
            
            out = vae(gene_seq_input, expr_seq_input, gene_seq, pert_idx, batch_idx_tensor)
            P = out['P']
            u_mu = out['u_mu']
            u_logvar = out['u_logvar']
            
            # Reconstruction loss
            loss_recon = recon_criterion(P, expr_seq)
            
            # KL loss
            loss_kl = -0.5 * torch.sum(1 + u_logvar - u_mu.pow(2) - u_logvar.exp())
            loss_kl = loss_kl / (u_mu.size(0) * u_mu.size(1))
            
            # Generate samples for adversarial loss
            generated_cells = vae.sample(
                pert_idx=pert_idx,
                batch_idx=batch_idx_tensor,
                query_seq=gene_seq[0],
                how='sample'
            ).float()
            
            # Adversarial loss: want discriminator to think these are real
            gen_preds = discriminator(generated_cells)
            real_labels_for_gen = torch.ones(generated_cells.size(0), device=generated_cells.device)
            loss_adv = adv_criterion(gen_preds, real_labels_for_gen)
            
            # Combined VAE loss
            loss_vae = lambda_recon * (loss_recon + 0.1 * loss_kl) + lambda_adv * loss_adv
            loss_vae.backward()
            vae_optimizer.step()
            
            # Logging
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx}")
                print(f"  Disc Loss: {loss_disc.item():.4f} (Real: {loss_real.item():.4f}, Fake: {loss_fake.item():.4f})")
                print(f"  VAE Loss: {loss_vae.item():.4f} (Recon: {loss_recon.item():.4f}, Adv: {loss_adv.item():.4f})")
                print(f"  Disc Acc on Real: {(real_preds > 0.5).float().mean().item():.2%}")
                print(f"  Disc Acc on Fake: {(fake_preds < 0.5).float().mean().item():.2%}")
                print(f"  Gen Fooling Rate: {(gen_preds > 0.5).float().mean().item():.2%}")
    
    return vae, discriminator
```

### 3.4 Variants and Strategies

#### Variant A: Freeze Encoder, Fine-Tune Decoder Only

```python
# Freeze encoder parameters
for param in vae.encoder.parameters():
    param.requires_grad = False

# Only optimize decoder
optimizer = torch.optim.Adam([
    {'params': vae.decoder.parameters()},
    {'params': vae.query_decoder.parameters()}
], lr=1e-5)
```

**Rationale**: Preserve latent space structure, only improve decoding quality.

#### Variant B: Two-Stage Discriminator

```python
class TwoStageDiscriminator(nn.Module):
    """
    Stage 1: Check global statistics (total counts, sparsity)
    Stage 2: Check detailed gene expression patterns
    """
    def __init__(self, n_genes):
        super().__init__()
        
        # Stage 1: Global features
        self.global_discriminator = nn.Sequential(
            nn.Linear(10, 128),  # 10 summary statistics
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Stage 2: Detailed patterns
        self.pattern_discriminator = nn.Sequential(
            nn.Linear(n_genes, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1),
            nn.Sigmoid()
        )
    
    def extract_global_features(self, x):
        """Extract summary statistics."""
        return torch.stack([
            x.sum(dim=-1),                      # Total count
            (x > 0).float().mean(dim=-1),       # Non-zero fraction
            x.mean(dim=-1),                     # Mean expression
            x.std(dim=-1),                      # Expression variance
            x.max(dim=-1)[0],                   # Max expression
            (x > 100).float().sum(dim=-1),      # Highly expressed genes
            # Add more biological features...
        ], dim=-1)
    
    def forward(self, x):
        # Stage 1: Quick filter
        global_features = self.extract_global_features(x)
        global_score = self.global_discriminator(global_features)
        
        # Stage 2: Detailed check (only if passed stage 1)
        pattern_score = self.pattern_discriminator(x)
        
        # Combined score
        return (global_score + pattern_score) / 2
```

#### Variant C: Conditional Discriminator

```python
class ConditionalDiscriminator(nn.Module):
    """Discriminator that knows the perturbation context."""
    
    def __init__(self, n_genes, n_perts, d_model=128):
        super().__init__()
        
        self.pert_embedding = nn.Embedding(n_perts, d_model)
        
        self.discriminator = nn.Sequential(
            nn.Linear(n_genes + d_model, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x, pert_idx):
        """
        Args:
            x: (B, n_genes) expression
            pert_idx: (B, 1) perturbation indices
        """
        pert_emb = self.pert_embedding(pert_idx.squeeze(-1))  # (B, d_model)
        combined = torch.cat([x, pert_emb], dim=-1)
        return self.discriminator(combined).squeeze(-1)
```

**Rationale**: Discriminator can learn perturbation-specific quality criteria.

### 3.5 Advantages of GAN-Style Fine-Tuning

1. **Improved Generator**: VAE learns to produce better samples inherently
2. **No Inference Overhead**: Once trained, sampling is as fast as before
3. **Higher Sample Quality**: Directly optimizes for discriminator approval
4. **End-to-End**: Generator adapts to discriminator's criteria
5. **Better Prior Match**: Implicitly learns to sample from acceptable regions
6. **Diversity Maintained**: With proper training, doesn't collapse to few modes

### 3.6 Challenges of GAN-Style Fine-Tuning

1. **Training Instability**: GANs are notoriously hard to train
   - Mode collapse: Generator produces limited diversity
   - Oscillation: Neither generator nor discriminator converges
   - Gradient vanishing: When discriminator is too strong

2. **Degraded Reconstruction**: Adversarial loss may hurt VAE reconstruction quality
   - Trade-off between fooling discriminator and reconstructing data
   - May need careful loss weighting

3. **Latent Space Distortion**: Fine-tuning may change learned latent structure
   - Could break interpolation properties
   - May affect perturbation effects

4. **Overfitting Risk**: Generator may overfit to discriminator's quirks
   - May not improve true biological plausibility
   - Could memorize training data

5. **Hyperparameter Sensitivity**: Requires careful tuning
   - Learning rates (generator vs discriminator)
   - Loss weights (λ_adv, λ_recon, λ_kl)
   - Training schedule (how often to update each)

6. **Validation Difficulty**: Hard to know when to stop training
   - Standard validation metrics may not capture quality
   - Need biological validation

7. **Irreversibility**: Can't easily undo fine-tuning
   - May need to retrain from scratch if it goes wrong
   - Should keep original checkpoint

---

## 4. Comparison: Rejection Sampling vs GAN Fine-Tuning

| Aspect | Rejection Sampling | GAN Fine-Tuning |
|--------|-------------------|-----------------|
| **Ease of Implementation** | ✅ Simple | ⚠️ Complex |
| **Training Stability** | ✅ No training needed | ❌ Can be unstable |
| **Inference Speed** | ❌ Slow (many attempts) | ✅ Fast (no overhead) |
| **Sample Quality** | ⚠️ Depends on discriminator | ✅ Potentially higher |
| **Diversity** | ✅ Preserved | ⚠️ Risk of mode collapse |
| **Safety** | ✅ Can't break VAE | ❌ May degrade VAE |
| **Reversibility** | ✅ Fully reversible | ❌ Requires retraining |
| **Computational Cost** | ❌ High at inference | ⚠️ High during training |
| **Flexibility** | ✅ Easy to modify criteria | ❌ Requires retraining |
| **Interpretability** | ✅ Clear filtering | ⚠️ Opaque improvements |

### 4.1 Decision Matrix

**Use Rejection Sampling When:**
- You have a well-trained VAE you don't want to risk modifying
- Inference speed is not critical
- You want maximum flexibility to change acceptance criteria
- You need interpretable quality control
- You have computational resources at inference time

**Use GAN Fine-Tuning When:**
- Inference speed is critical (production deployment)
- You're willing to invest time in training
- Sample quality is paramount
- You have expertise in GAN training
- You can afford the risk of retraining if it fails

**Hybrid Approach:**
- Start with rejection sampling to validate discriminator quality
- Use acceptance rates to estimate potential improvement
- If promising and inference cost is prohibitive, try GAN fine-tuning
- Keep rejection sampling as fallback

---

## 5. Practical Implementation Roadmap

### Phase 1: Baseline Discriminator (Week 1)

1. **Train Simple MLP Discriminator**
   - Use existing VAE (frozen)
   - Binary classification: real vs fake
   - Evaluate on validation set

2. **Measure Baseline Quality**
   - Sample 10k cells without rejection
   - Compute discriminator scores
   - Analyze distribution of scores

3. **Test Rejection Sampling**
   - Try different thresholds (0.5, 0.7, 0.9)
   - Measure acceptance rates
   - Evaluate sample quality vs acceptance rate trade-off

**Success Criteria**: Discriminator achieves >80% accuracy on real vs fake

### Phase 2: Enhanced Discriminators (Week 2)

1. **Feature-Based Discriminator**
   - Implement biological feature extractors
   - Train on combination of features
   - Compare to MLP discriminator

2. **Conditional Discriminator**
   - Add perturbation conditioning
   - Test if perturbation-specific quality improves

3. **Ensemble Discriminator**
   - Combine multiple discriminators
   - Use voting or weighted average
   - Test robustness

**Success Criteria**: Acceptance rate >20% at high quality threshold

### Phase 3: Rejection Sampling in Production (Week 3)

1. **Optimize Inference Pipeline**
   - Batch generation and scoring
   - Early stopping strategies
   - Parallel processing

2. **Quality Metrics**
   - Correlation with ground truth
   - Biological pathway enrichment
   - Expert evaluation

3. **Documentation**
   - Usage guidelines
   - Threshold recommendations
   - Performance benchmarks

**Success Criteria**: 2-3× slowdown acceptable for 2× quality improvement

### Phase 4: GAN Fine-Tuning (Week 4-5) - Optional

1. **Pilot Study**
   - Fine-tune on small subset
   - Test for mode collapse
   - Validate reconstruction quality

2. **Full Training**
   - If pilot successful, train on full dataset
   - Monitor training curves carefully
   - Stop if instability detected

3. **Validation**
   - Compare samples to rejection sampling
   - Measure inference speedup
   - Test on held-out perturbations

**Success Criteria**: Maintained or improved quality with 10× speedup

---

## 6. Discriminator Training Data Strategy

### 6.1 Positive Examples (Real Cells)

**Source**: Training dataset cells

**Considerations**:
- Should be from same distribution as desired outputs
- Include diverse perturbations
- Balanced across batches
- Quality-filtered (remove doublets, low-quality cells)

### 6.2 Negative Examples (Fake Cells)

**Strategy A: Pure VAE Samples**
```python
# Sample from prior, decode
u = torch.randn(B, latent_dim)
fake_cells = vae.decode(u, pert_idx, batch_idx, query_seq)
```

**Strategy B: Corrupted Real Cells**
```python
# Add noise to real cells to create "almost real" negatives
fake_cells = real_cells + torch.randn_like(real_cells) * noise_scale
fake_cells = torch.clamp(fake_cells, min=0)
```

**Strategy C: Mixture**
```python
# Mix real and VAE samples to create harder negatives
alpha = torch.rand(B, 1)
fake_cells = alpha * real_cells[perm] + (1-alpha) * vae_samples
```

**Recommendation**: Start with Strategy A, add B and C for harder training

### 6.3 Hard Negative Mining

```python
def hard_negative_mining(vae, discriminator, n_candidates=10000, n_hard=1000):
    """Generate many samples, keep hardest ones (high discriminator score but fake)."""
    
    # Generate many candidates
    candidates = vae.sample(..., n_samples=n_candidates)
    
    # Score them
    with torch.no_grad():
        scores = discriminator(candidates)
    
    # Keep samples with highest scores (hardest to classify as fake)
    _, indices = torch.topk(scores, k=n_hard)
    hard_negatives = candidates[indices]
    
    return hard_negatives
```

**Use Case**: Periodically during discriminator training to make it more robust

---

## 7. Evaluation Metrics for Sample Quality

### 7.1 Distribution-Level Metrics

```python
def evaluate_distribution_match(real_cells, generated_cells):
    """Compare distributions of real vs generated cells."""
    
    metrics = {}
    
    # 1. Total count distribution
    real_totals = real_cells.sum(dim=-1)
    gen_totals = generated_cells.sum(dim=-1)
    metrics['total_count_ks'] = scipy.stats.ks_2samp(real_totals, gen_totals).statistic
    
    # 2. Zero inflation
    real_zero_frac = (real_cells == 0).float().mean()
    gen_zero_frac = (generated_cells == 0).float().mean()
    metrics['zero_fraction_diff'] = torch.abs(real_zero_frac - gen_zero_frac).item()
    
    # 3. Gene-wise mean expression
    real_means = real_cells.mean(dim=0)
    gen_means = generated_cells.mean(dim=0)
    metrics['mean_expression_corr'] = np.corrcoef(real_means, gen_means)[0, 1]
    
    # 4. Gene-wise variance
    real_vars = real_cells.var(dim=0)
    gen_vars = generated_cells.var(dim=0)
    metrics['variance_corr'] = np.corrcoef(real_vars, gen_vars)[0, 1]
    
    # 5. Principal Component Analysis
    from sklearn.decomposition import PCA
    pca = PCA(n_components=50)
    real_pca = pca.fit_transform(real_cells.numpy())
    gen_pca = pca.transform(generated_cells.numpy())
    
    # Compare PC distributions
    for i in range(5):  # First 5 PCs
        ks_stat = scipy.stats.ks_2samp(real_pca[:, i], gen_pca[:, i]).statistic
        metrics[f'pc{i+1}_ks'] = ks_stat
    
    return metrics
```

### 7.2 Cell-Level Metrics

```python
def evaluate_cell_quality(cell, gene_names, biological_constraints):
    """Check individual cell for biological plausibility."""
    
    checks = {}
    
    # 1. Total UMI count in reasonable range
    total_counts = cell.sum()
    checks['total_count_ok'] = 1000 < total_counts < 50000
    
    # 2. Not too sparse, not too dense
    nonzero_frac = (cell > 0).float().mean()
    checks['sparsity_ok'] = 0.1 < nonzero_frac < 0.8
    
    # 3. Mitochondrial fraction reasonable
    mito_genes = [g for g in gene_names if g.startswith('MT-')]
    mito_fraction = cell[mito_genes].sum() / total_counts
    checks['mito_fraction_ok'] = mito_fraction < 0.2
    
    # 4. No impossibly high expression
    max_expr = cell.max()
    checks['max_expr_ok'] = max_expr < 10000
    
    # 5. Marker gene consistency
    # e.g., if expressing T-cell markers, shouldn't express B-cell markers
    # (requires domain knowledge)
    
    return checks
```

### 7.3 Biological Validation Metrics

```python
def biological_validation(cells, perturbation_labels):
    """Validate biological plausibility using known biology."""
    
    metrics = {}
    
    # 1. Differential expression analysis
    # Check if perturbed gene is down-regulated in knockdown samples
    for pert_gene in perturbation_labels.unique():
        pert_cells = cells[perturbation_labels == pert_gene]
        ctrl_cells = cells[perturbation_labels == 'non-targeting']
        
        fold_change = (pert_cells.mean(dim=0) + 1) / (ctrl_cells.mean(dim=0) + 1)
        
        # Target gene should be down
        target_gene_idx = gene_names.index(pert_gene)
        metrics[f'{pert_gene}_downregulated'] = fold_change[target_gene_idx] < 0.5
    
    # 2. Pathway enrichment
    # Use tools like GSEA to check if perturbed pathways make sense
    
    # 3. Gene regulatory network consistency
    # Check if known downstream targets are affected appropriately
    
    return metrics
```

---

## 8. Potential Pitfalls and Mitigation

### 8.1 Discriminator Memorization

**Problem**: Discriminator memorizes training cells, rejects all others

**Detection**:
```python
# Check if discriminator gives very different scores to 
# unseen perturbations vs training perturbations
train_pert_scores = discriminator(samples_from_train_perts)
test_pert_scores = discriminator(samples_from_test_perts)

if train_pert_scores.mean() - test_pert_scores.mean() > 0.3:
    print("Warning: Discriminator may be memorizing")
```

**Mitigation**:
- Add dropout to discriminator
- Use data augmentation on real cells
- Train on diverse perturbations
- Regularize discriminator (weight decay, early stopping)

### 8.2 Mode Collapse in GAN Training

**Problem**: Generator produces limited diversity

**Detection**:
```python
# Measure diversity of generated samples
from sklearn.metrics import pairwise_distances

diversity = pairwise_distances(generated_cells).mean()

if diversity < threshold:
    print("Warning: Low diversity, possible mode collapse")
```

**Mitigation**:
- Use minibatch discrimination
- Feature matching loss
- Unrolled GAN optimization
- Spectral normalization on discriminator
- Gradually increase adversarial loss weight

### 8.3 Adversarial Overfitting

**Problem**: Generator learns discriminator's weaknesses, not true quality

**Detection**:
- Discriminator accuracy drops significantly
- Generated samples look good to discriminator but not humans
- Poor performance on held-out discriminator

**Mitigation**:
- Train ensemble of discriminators
- Periodically retrain discriminator from scratch
- Use orthogonal loss functions (reconstruction + adversarial)

---

## 9. Alternative: Guided Sampling

Instead of post-hoc rejection or adversarial training, guide the sampling process:

```python
def guided_sampling(vae, guide_fn, pert_idx, batch_idx, gene_seq, 
                   n_steps=100, step_size=0.01):
    """
    Sample from VAE with gradient-based guidance.
    
    Similar to classifier guidance in diffusion models.
    """
    vae.eval()
    
    # Start from random latent
    u = torch.randn(1, vae.latent_dim, requires_grad=True)
    
    optimizer = torch.optim.Adam([u], lr=step_size)
    
    for step in range(n_steps):
        optimizer.zero_grad()
        
        # Decode
        with torch.enable_grad():
            P = vae.decode(u, pert_idx, batch_idx, gene_seq)
            sample = P.mean  # or sample
            
            # Guide toward high-quality samples
            quality_score = guide_fn(sample)
            loss = -quality_score  # Maximize quality
            
            loss.backward()
            optimizer.step()
    
    # Final sample
    with torch.no_grad():
        P = vae.decode(u, pert_idx, batch_idx, gene_seq)
        final_sample = P.sample()
    
    return final_sample
```

**Advantages**: 
- Direct optimization for quality
- No discriminator training needed
- Can use any differentiable guide function

**Disadvantages**:
- Much slower than direct sampling
- May produce out-of-distribution latents
- Requires careful step size tuning

---

## 10. Recommended Approach for Your Workflow

Based on your VAE architecture and constraints:

### Short-Term (Immediate): Rejection Sampling

1. **Start Simple**: 
   - Train MLP discriminator (real vs VAE samples)
   - Use threshold = 0.7
   - Accept 2-5× inference slowdown

2. **Validate Improvement**:
   - Compare to ground truth on validation set
   - Measure correlation improvement
   - Get biological validation if possible

3. **Iterate on Discriminator**:
   - Add biological features if pure MLP insufficient
   - Try conditional discriminator (per-perturbation)
   - Optimize inference speed (batching, parallelization)

### Medium-Term (If Rejection Works Well): GAN Fine-Tuning

1. **Conservative Approach**:
   - Freeze encoder, only train decoder
   - Low adversarial weight (λ_adv = 0.01)
   - Short fine-tuning (2-3 epochs max)

2. **Careful Monitoring**:
   - Track reconstruction loss (shouldn't increase >10%)
   - Monitor KL divergence (shouldn't collapse)
   - Validate on held-out perturbations

3. **Rollback Plan**:
   - Keep original checkpoint
   - Define clear stopping criteria
   - Revert if quality degrades

### Long-Term (If GAN Works): Production System

1. **Ensemble Approach**:
   - Keep both original and fine-tuned VAE
   - Use fine-tuned for fast inference
   - Use original + rejection for highest quality

2. **Continuous Improvement**:
   - Periodically retrain discriminator on new data
   - Fine-tune on domain-specific datasets
   - A/B test sample quality in downstream tasks

---

## 11. Conclusion

Both rejection sampling and GAN-style fine-tuning offer promising paths to improve sample quality for your VAE workflow:

- **Rejection sampling** is the safer, more flexible starting point
- **GAN fine-tuning** offers better efficiency if quality gains justify the risk
- **Hybrid approaches** can combine benefits of both

The key is to start conservatively, validate improvements carefully, and iterate based on empirical results. Given your current high-quality VAE baseline, even modest improvements could be valuable for downstream applications.

**Next Steps**:
1. Implement basic MLP discriminator
2. Measure baseline acceptance rates
3. Evaluate sample quality improvement
4. Decide whether to proceed with GAN fine-tuning

---

**Document Version**: 1.0  
**Last Updated**: October 19, 2025  
**Status**: Proposal - Not Yet Implemented

