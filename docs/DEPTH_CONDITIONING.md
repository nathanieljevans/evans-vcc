# Depth Conditioning for VAE Expression Prediction

**Author:** System Design  
**Date:** October 20, 2025  
**Status:** Proposed Enhancement  
**Related:** `VAE_WORKFLOW_SUMMARY.md`

---

## 1. Overview

This document describes a proposed enhancement to the VAE workflow that explicitly conditions the decoder on **sequencing depth** (total UMI counts per cell) to improve generation quality and enable precise control over output scale.

### Motivation

Currently, the VAE does not explicitly model sequencing depth, which creates several issues:

1. **Scale Ambiguity**: The decoder must implicitly learn to generate appropriate total counts from context alone
2. **Cross-Dataset Variation**: Different datasets have different sequencing depths, but this information is only implicitly captured by batch embeddings
3. **Uncontrolled Generation**: At inference, generated cells may have unrealistic total count distributions
4. **Task Requirement**: The VCC competition provides `median_umi_per_cell` for each perturbation, but this information is currently unused

### Core Idea

**Explicitly condition the decoder on log-transformed total counts** and add an auxiliary loss to ensure the generated expression profiles sum to approximately the target depth.

---

## 2. Method Description

### 2.1 Architecture Modifications

**New Component: Depth Projection Layer**
- Input: `log1p(total_counts)` - scalar value per cell
- Output: `d_model` dimensional embedding
- Architecture: Linear projection + activation

**Modified Decoder Conditioning**
- Current: `Decoder(u, z_pert, z_batch)`
- Proposed: `Decoder(u, z_pert, z_batch, z_depth)`
- The depth embedding is concatenated with other conditioning variables

**Encoder Unchanged**
- The encoder does not need depth information
- Latent space `u` captures cell state independent of sequencing depth
- This maintains the interpretation: latent = biological state, conditioning = technical/experimental factors

### 2.2 Training Procedure

**Input Preparation**
1. For each cell, compute total counts: `n_counts = sum(expr_seq_target)`
2. Log-transform for numerical stability: `log_depth = log1p(n_counts)`
3. Project to embedding space: `z_depth = DepthProj(log_depth)`

**Forward Pass**
```
z_gene, z_expr ← Encode(gene_seq, expr_seq)
u_mu, u_logvar ← Encoder(z_gene + z_expr, z_pert, z_batch)
u ← Reparameterize(u_mu, u_logvar)
P_ZINB ← Decoder(u, z_pert, z_batch, z_depth, query_seq)
```

**Loss Function**
```
L_total = w_expr * L_expr + w_size * L_size + w_kl * L_kl

where:
  L_expr = -E[log P_ZINB(x | u, pert, batch, depth)]  [reconstruction]
  L_size = MSE(log1p(sum(P_ZINB.mean)), log1p(n_counts))  [size consistency]
  L_kl = KL(q(u|x) || N(0,I))  [latent regularization]
```

**Loss Components Explained**

1. **Expression Loss (L_expr)**: Standard VAE reconstruction loss using ZINB negative log-likelihood
2. **Size Loss (L_size)**: Ensures predicted expression sums to target depth
   - Computed in log-space for scale invariance
   - Penalizes deviation between predicted total and true total
   - Acts as auxiliary supervision signal
3. **KL Loss (L_kl)**: Standard VAE regularization with β-annealing

### 2.3 Inference Procedure

**Given**: Target perturbation, batch, and **median_umi_per_cell** (provided by competition)

**Sampling Process**
```
For each cell to generate:
  1. Sample latent: u ~ N(0, I)
  2. Create depth tensor: log_depth = log1p(median_umi_per_cell)
  3. Embed: z_depth = DepthProj(log_depth)
  4. Decode: P_ZINB = Decoder(u, z_pert, z_batch, z_depth, query_seq)
  5. Sample expression: x ~ P_ZINB  (or use mean/mode)
```

**Key Property**: All cells for a given perturbation are conditioned on the same median depth, but variation arises from:
- Stochastic latent sampling: `u ~ N(0, I)`
- Stochastic expression sampling: `x ~ ZINB(...)`
- Natural ZINB variance and zero-inflation

---

## 3. Strengths and Advantages

### 3.1 Addresses Fundamental Issue

✅ **Explicit Scale Control**: Directly tells the model what sequencing depth to generate, removing ambiguity

✅ **Uses Task-Specific Information**: Leverages provided `median_umi_per_cell` that would otherwise be ignored

✅ **Biologically Motivated**: Sequencing depth is a technical variable that should be controlled, not latent

### 3.2 No Train-Inference Mismatch

✅ **Consistent Conditioning**: 
- Training: Condition on per-cell total counts (from ground truth)
- Inference: Condition on per-perturbation median counts (from competition spec)
- Both use the same mechanism

✅ **Natural Variation Preserved**: Even with fixed median conditioning, generated cells will have natural count variation due to stochastic sampling

### 3.3 Architectural Benefits

✅ **Minimal Changes**: Only requires adding one projection layer and modifying decoder input concatenation

✅ **Encoder Unchanged**: Latent space remains interpretable as biological cell state

✅ **Backward Compatible**: Can be toggled on/off by setting `size_weight=0`

### 3.4 Practical Advantages

✅ **Cross-Dataset Robustness**: Explicitly handles different sequencing depths across datasets rather than relying on batch embeddings alone

✅ **Flexible at Inference**: Can manually override depth to explore "what if" scenarios

✅ **Interpretable**: Can visualize relationship between target depth and generated expression patterns

---

## 4. Limitations and Challenges

### 4.1 Train-Inference Distribution Gap

⚠️ **Per-Cell vs Per-Perturbation**: 
- Training uses **per-cell** total counts (wide range within perturbation)
- Inference uses **per-perturbation** median (single value for all cells)

**Impact**: Model sees diverse depth values during training but fixed value at inference

**Mitigation**: Occasionally use per-perturbation median during training (e.g., 20% of batches) to better match inference distribution

### 4.2 Loss Function Conflicts

⚠️ **Competing Objectives**: 
- ZINB likelihood wants accurate per-gene distributions
- Size loss wants accurate total counts
- These may conflict if model trades off gene-wise accuracy for better totals

**Manifestation**: If `size_weight` too high, model might:
- Uniformly spread counts across genes
- Reduce per-gene variance
- Sacrifice reconstruction quality for size matching

**Mitigation**: 
- Start with low `size_weight` (0.01-0.1)
- Monitor both losses separately during training
- Use relative or log-space size loss for scale invariance

### 4.3 Depth Representation Challenges

⚠️ **Gene Subsampling**: During training with 50% gene masking, input genes sum ≠ target genes sum

**Impact**: The "true" total counts used for conditioning may not match what the encoder sees

**Consideration**: This might actually be beneficial - model learns to predict full depth even from partial observations

⚠️ **Log Transformation Sensitivity**: 
- `log1p(1000) ≈ 6.9`
- `log1p(10000) ≈ 9.2`
- `log1p(100000) ≈ 11.5`

Model must learn this scale without explicit normalization (z-scoring would require running statistics)

### 4.4 ZINB Mean Property

⚠️ **Zero-Inflation Accounting**: Size loss uses `P_ZINB.mean = (1-π)*μ`

**Subtlety**: The decoder predicts NB mean `μ` and zero-inflation `π` separately. The size loss enforces consistency on the ZINB mean, but the decoder doesn't directly predict the sum - it emerges from per-gene parameters.

**Consideration**: May need additional supervision if model learns to hit target sums by manipulating zero-inflation rates rather than gene-wise means

### 4.5 Median vs Mean Depth

⚠️ **Statistical Measure**: Competition provides **median** UMI per cell, but training uses **per-cell totals** (which have a mean ≠ median in skewed distributions)

**Impact**: If training distribution is highly skewed, model may learn to target mean rather than median

**Mitigation**: Could use per-perturbation median during training instead of per-cell totals

---

## 5. Implementation Nuances

### 5.1 When to Compute Depth

**Training**: Compute from `expr_seq_target` (full query sequence), NOT from `expr_seq_input` (masked sequence)

**Rationale**: 
- We want model to learn: "generate THIS total across all genes"
- Input masking is for denoising/robustness, not depth modeling
- Target depth is what matters for evaluation

### 5.2 Depth Embedding Architecture

**Recommendation**: Simple linear projection + activation
```
depth_proj = Linear(1, d_model) + GELU
```

**Why not LayerNorm?** With `log1p` transformation, values are already reasonably scaled (6-12 range). Adding normalization may be redundant.

**Why not MLP?** Depth is a single scalar - complex projection may lead to overfitting

### 5.3 Size Loss Formulation Options

**Option A: Direct MSE** (original proposal)
```
L_size = MSE(P.mean.sum(dim=1), n_counts)
```
- Simple and interpretable
- Penalizes large counts more (squared error)
- Scale-dependent

**Option B: Log-Space MSE** (recommended)
```
L_size = MSE(log1p(P.mean.sum(dim=1)), log1p(n_counts))
```
- Scale-invariant (10% error at 1K counts ≈ 10% error at 100K counts)
- Matches depth encoding (log-space)
- More stable gradients

**Option C: Relative MSE**
```
L_size = MSE((P.mean.sum(dim=1) - n_counts) / n_counts, 0)
```
- Explicitly relative
- Can be unstable if n_counts is small
- Requires careful handling of edge cases

**Option D: MAE (L1 Loss)**
```
L_size = MAE(log1p(P.mean.sum(dim=1)), log1p(n_counts))
```
- More robust to outliers than MSE
- Gentler gradients for large errors
- May converge slower

### 5.4 Loss Weight Scheduling

**Static Weighting**: `size_weight = 0.01-0.1` throughout training

**Curriculum Weighting**: Start high, decay over time
```
size_weight(step) = 0.5 * exp(-step / 5000) + 0.01
```
- Early training: Focus on hitting totals
- Late training: Refine per-gene distributions

**Adaptive Weighting**: Adjust based on size error
```
if size_error > 0.2:  # More than 20% off
    size_weight *= 1.1
elif size_error < 0.05:  # Within 5%
    size_weight *= 0.9
```

### 5.5 Gradient Flow Considerations

**Should depth gradients flow to encoder?**

During training: `depth = log1p(expr_target.sum())` - this is a function of ground truth, **not** model predictions

Therefore: **No gradients flow through depth during training** (it's a constant given the target)

**Implication**: Size loss gradients only affect decoder parameters, not encoder

**Consideration**: This is actually desirable - encoder should learn cell state independent of depth

---

## 6. Potential Improvements

### 6.1 Depth Prediction Head

**Motivation**: What if we don't have median_umi at inference (different task/competition)?

**Approach**: Add auxiliary network to predict depth from latent + conditioning
```
predicted_depth = DepthPredictor(u, z_pert, z_batch)
L_depth_pred = MSE(predicted_depth, true_log_depth)
```

**Benefits**:
- Model learns to predict realistic depths
- Can be used when median is unavailable
- Provides additional supervision signal for latent

**Trade-off**: More complex, adds another loss term

### 6.2 Per-Perturbation Depth Statistics

**Motivation**: Better match train-inference distribution

**Approach**: Pre-compute median/std for each perturbation, sample during training
```
# Preprocess: compute per-perturbation statistics
pert_depth_stats = {pert_id: (median, std) for each perturbation}

# During training (20% of time):
if random.random() < 0.2:
    depth = sample_from_normal(pert_depth_stats[pert_id])
else:
    depth = actual_cell_depth
```

**Benefits**:
- Model sees perturbation-level depths during training
- Better matches inference conditioning
- Encourages within-perturbation consistency

### 6.3 Depth-Dependent Prior

**Motivation**: Latent distribution might depend on sequencing depth

**Current**: `p(u) = N(0, I)` regardless of depth

**Proposed**: `p(u | depth) = N(μ(depth), Σ(depth))`

**Approach**: Learn depth-dependent prior parameters
```
prior_mu = PriorNet_mu(depth)
prior_sigma = softplus(PriorNet_sigma(depth))
L_kl = KL(q(u|x) || N(prior_mu, prior_sigma))
```

**Benefits**:
- More flexible prior
- May improve sample quality
- Captures depth-state interactions

**Trade-off**: More complex, risk of posterior collapse

### 6.4 Multi-Scale Depth Conditioning

**Motivation**: Different gene programs may scale differently with depth

**Approach**: Condition different decoder layers on depth differently
```
z_depth_local = DepthProj_local(log_depth)  # Per-gene scaling
z_depth_global = DepthProj_global(log_depth)  # Global scaling
```

**Benefits**:
- Capture both global (all genes scale) and local (some genes scale) effects
- More flexible depth modeling

**Trade-off**: More parameters, may overfit

### 6.5 Depth-Aware Evaluation Metrics

**Motivation**: Standard metrics (Pearson R, R²) don't explicitly evaluate depth matching

**Proposed Metrics**:
1. **Depth Error**: `|sum(pred) - sum(true)| / sum(true)` per cell
2. **Depth Distribution KL**: KL divergence between predicted and true depth distributions
3. **Depth-Stratified Performance**: Report metrics separately for low/medium/high depth cells

**Benefits**:
- Explicitly track depth conditioning quality
- Identify if model works better at certain depth ranges
- Better alignment with task requirements

### 6.6 Conditional Depth Ranges

**Motivation**: Generate cells with specified depth ranges, not just median

**Approach**: Condition on `(depth_min, depth_max)` interval instead of point estimate
```
z_depth = DepthProj(log_depth_min, log_depth_max)
```

**Benefits**:
- More flexible generation
- Can specify uncertainty in target depth
- Better for tasks with variable sequencing depth

### 6.7 Hierarchical Depth Model

**Motivation**: Depth varies at multiple levels (experiment, perturbation, cell)

**Approach**: Model depth as hierarchical variable
```
depth_batch ~ N(μ_batch, σ_batch)  # Per-dataset
depth_pert ~ N(depth_batch, σ_pert)  # Per-perturbation  
depth_cell ~ N(depth_pert, σ_cell)  # Per-cell
```

**Benefits**:
- Captures natural depth hierarchy
- More interpretable depth variation
- Better handles cross-dataset transfer

**Trade-off**: Significantly more complex

---

## 7. Evaluation Strategy

### 7.1 Training Monitoring

**Key Metrics to Track**:
1. **Expression Loss**: ZINB negative log-likelihood (primary objective)
2. **Size Loss**: Depth matching error (auxiliary objective)
3. **KL Loss**: Latent regularization
4. **Size Error Ratio**: `|pred_total - true_total| / true_total` (interpretable)
5. **Size Error Histogram**: Distribution of per-cell size errors

**Warning Signs**:
- Size loss decreasing but expression loss increasing → over-constraining
- Size error > 20% → under-weighted or insufficient capacity
- Size loss plateaus early → may need different formulation

### 7.2 Validation Checks

**Sanity Checks**:
1. **Depth Preservation**: Generated cells should have totals ≈ conditioned median
2. **Depth Sensitivity**: Varying input depth should proportionally affect output
3. **Gene-Wise Consistency**: Individual gene means should scale reasonably with depth

**Ablation Tests**:
1. **No Depth Conditioning**: `size_weight=0`, measure baseline depth matching
2. **Only Size Loss**: `expr_weight=0`, check if model can hit depth targets
3. **Fixed Depth**: Use same depth for all cells, verify model can still generate diversity

### 7.3 Inference Quality Assessment

**Depth-Specific Metrics**:
1. **Median Depth Accuracy**: `|median(pred_totals) - target_median| / target_median`
2. **Depth Distribution Shape**: Compare histogram of generated totals vs. true distribution
3. **Depth-Expression Correlation**: Check if genes scale appropriately with depth

**Biological Validity**:
1. **Gene Ranking Preservation**: Top expressed genes should remain top regardless of depth
2. **Zero-Inflation Consistency**: Zero rates shouldn't dramatically change with depth
3. **Variance Scaling**: Gene variance should scale with mean (ZINB property)

---

## 8. Hyperparameter Recommendations

### 8.1 Initial Configuration

```yaml
# Loss weights
expr_weight: 1.0
size_weight: 0.05        # Start conservative
kl_weight: 0.1           # After annealing

# Architecture
depth_proj:
  input_dim: 1
  output_dim: 128        # Match d_model
  activation: "gelu"
  
# Size loss
size_loss_type: "log_mse"  # Log-space MSE
size_loss_reduction: "mean"

# Training strategy
use_pert_median: 0.2     # 20% of batches use perturbation median
depth_augmentation: 0.0  # No depth jittering initially
```

### 8.2 Tuning Strategy

**Phase 1: Conservative Start** (epochs 1-5)
- `size_weight = 0.01-0.05`
- Monitor if size loss converges
- Check if expression loss not negatively affected

**Phase 2: Increase Supervision** (epochs 6-15)
- Gradually increase `size_weight` to 0.1-0.2
- Monitor train/val size error
- Check for loss conflicts

**Phase 3: Fine-Tuning** (epochs 16+)
- Fix `size_weight` at optimal value
- Potentially add curriculum (increase use_pert_median)
- Focus on convergence

### 8.3 Dataset-Specific Considerations

**High-Depth Datasets** (>20K UMI/cell):
- May need higher `size_weight` for noticeable effect
- Consider log-space losses more carefully

**Low-Depth Datasets** (<5K UMI/cell):
- Lower `size_weight` to avoid over-constraining
- Size errors may be proportionally larger

**Multi-Dataset Training**:
- Monitor size loss per dataset separately
- May need per-dataset `size_weight` if depth ranges differ greatly

---

## 9. Connection to Existing Methods

### 9.1 Relationship to scVI

**scVI** (Lopez et al., 2018) uses library size as input to decoder:
- Encodes library size as log-transformed continuous variable
- Decoder conditions on library size
- No explicit size loss (implicit through likelihood)

**Our Approach**:
- Similar conditional decoding
- **Adds explicit size loss** for stronger supervision
- Uses task-provided median rather than per-cell library size at inference

### 9.2 Relationship to TotalVI

**TotalVI** (Gayoso et al., 2021) models total counts as separate variable:
- Separate module for protein/RNA totals
- Joint modeling of counts and totals

**Our Approach**:
- Simpler - only conditions on depth, doesn't model it jointly
- Leverages competition-provided median
- Less complex than joint modeling

### 9.3 Relationship to Size Factor Normalization

**Traditional Approach**: Normalize by library size, then model
```
x_norm = x / sum(x) * scale_factor
```

**Our Approach**: 
- **Does NOT normalize** - models raw counts with ZINB
- **Conditions on** size as auxiliary information
- Allows model to learn size-dependent patterns

**Advantage**: ZINB naturally handles count data; normalization destroys count structure

---

## 10. Open Questions and Future Research

### 10.1 Theoretical Questions

**Q1**: Does conditioning on depth reduce latent space expressiveness?
- Hypothesis: No, because depth is technical variable orthogonal to biological state
- Test: Compare latent space metrics (MIG, SAP, DCI) with/without depth conditioning

**Q2**: What is the optimal balance between size loss and expression loss?
- Hypothesis: Depends on task requirements (exact depth matching vs. distribution matching)
- Test: Grid search over `size_weight` values, evaluate on multiple metrics

**Q3**: Does depth conditioning improve zero-inflation modeling?
- Hypothesis: Yes, because technical zeros may correlate with sequencing depth
- Test: Compare zero-inflation parameter distributions with/without depth conditioning

### 10.2 Empirical Questions

**Q4**: Does using perturbation median during training improve inference quality?
- Test: Ablation study with different `use_pert_median` ratios (0%, 20%, 50%, 100%)

**Q5**: How sensitive is the model to depth specification errors at inference?
- Test: Provide incorrect depth values (±20%, ±50%) and measure output quality

**Q6**: Can the model interpolate to unseen depth ranges?
- Test: Train on depth ∈ [1K, 20K], test on depth ∈ [20K, 50K]

### 10.3 Alternative Formulations

**Q7**: Would a multiplicative depth factor work better than additive conditioning?
- Current: Concatenate depth embedding
- Alternative: `z = z_base ⊙ (1 + α * depth_embedding)`

**Q8**: Should depth be treated as a latent variable instead of conditioning?
- Current: Observed variable (given)
- Alternative: Infer from data, use variational inference

**Q9**: Can we use depth as a control knob for post-hoc correction?
- Idea: Generate at default depth, then "rescale" by re-running decoder with different depth

---

## 11. Implementation Checklist

### 11.1 Code Changes Required

**Model Architecture** (`vcc/models/perceiverVAE.py`):
- [ ] Add `depth_proj` module to `__init__`
- [ ] Modify `decode()` signature to accept `target_depth`
- [ ] Update decoder concatenation to include `z_depth`
- [ ] Modify `forward()` to pass depth through
- [ ] Update `sample()` to accept `target_depth` parameter

**Encoder** (`vcc/models/Encoder.py`):
- [ ] No changes needed (encoder doesn't use depth)

**Decoder** (`vcc/models/Decoder.py`):
- [ ] Update `__init__` MLP input dimension: `latent_dim + d_model*3`
- [ ] Modify `forward()` signature to accept `z_depth`
- [ ] Update concatenation to include `z_depth`

**Training Script** (`workflow/scripts/train_vae.py`):
- [ ] Add `size_weight` argument to argparser
- [ ] Compute `target_depth` from `expr_seq_target` in `_fwd()`
- [ ] Pass `target_depth` to model forward pass
- [ ] Compute `size_loss` from predicted and true totals
- [ ] Add `size_loss` to total loss
- [ ] Log `size_loss` and `size_error_ratio` to wandb/tensorboard
- [ ] Update checkpoint to save `size_weight`

**Inference Script** (`workflow/scripts/infer_vae.py`):
- [ ] Load `median_umi_per_cell` from competition data (or CSV)
- [ ] Pass `target_depth=median_umi` to `model.sample()`
- [ ] Log actual median of generated cells for verification

**Configuration** (`workflow/vae/config.yaml`):
- [ ] Add `size_weight: 0.05`
- [ ] Add `size_loss_type: "log_mse"`
- [ ] Add `use_pert_median: 0.0` (optional training strategy)

### 11.2 Testing Strategy

**Unit Tests**:
- [ ] Test depth projection layer output shape
- [ ] Test decoder with/without depth conditioning
- [ ] Test size loss computation for edge cases (zero counts, very large counts)

**Integration Tests**:
- [ ] Train for 1 epoch with `size_weight=0` (baseline)
- [ ] Train for 1 epoch with `size_weight=0.1` (with depth conditioning)
- [ ] Compare losses and outputs

**Validation Tests**:
- [ ] Generate cells with varying target depths, check outputs scale accordingly
- [ ] Generate cells with same depth, check diversity is maintained
- [ ] Compare depth distribution of generated vs. true cells

### 11.3 Documentation Updates

- [ ] Update `VAE_WORKFLOW_SUMMARY.md` to mention depth conditioning
- [ ] Add docstrings for new parameters
- [ ] Create visualization notebook for depth effects
- [ ] Document optimal hyperparameters after tuning

---

## 12. Success Criteria

### 12.1 Minimum Viable Product

**Must Have**:
✅ Depth conditioning integrated into decoder without breaking existing functionality
✅ Size loss implemented and tracking properly
✅ Generated cells have median depth within 20% of target
✅ Expression loss does not increase compared to baseline

### 12.2 Target Performance

**Should Have**:
🎯 Generated cells have median depth within 10% of target
🎯 Size error distribution is narrow (std < 15%)
🎯 Per-gene expression quality maintained or improved (Pearson R)
🎯 Cross-dataset performance improves (better batch generalization)

### 12.3 Stretch Goals

**Nice to Have**:
⭐ Generated cells have median depth within 5% of target
⭐ Depth conditioning improves overall VCC competition score
⭐ Model can generate realistic cells across 10x depth range
⭐ Zero-inflation patterns more realistic with depth conditioning

---

## 13. Risk Assessment

### 13.1 High Risk

🔴 **Size loss conflicts with expression loss**
- Likelihood: Medium
- Impact: High (could degrade predictions)
- Mitigation: Careful weight tuning, monitor both losses separately

🔴 **Train-inference mismatch with per-cell vs. per-perturbation depths**
- Likelihood: Medium
- Impact: Medium (generated depths may not match target)
- Mitigation: Use perturbation median during training occasionally

### 13.2 Medium Risk

🟡 **Depth representation not expressive enough (single scalar)**
- Likelihood: Low
- Impact: Medium (may limit model capacity)
- Mitigation: Can expand to depth distribution (mean + std) if needed

🟡 **Model learns shortcuts (manipulates zero-inflation to hit totals)**
- Likelihood: Medium
- Impact: Medium (unrealistic zero patterns)
- Mitigation: Monitor zero-inflation rates, add regularization if needed

### 13.3 Low Risk

🟢 **Added complexity increases training time**
- Likelihood: Low (minimal compute added)
- Impact: Low (single projection layer is cheap)
- Mitigation: None needed

🟢 **Hyperparameter tuning required**
- Likelihood: High (expected)
- Impact: Low (standard part of development)
- Mitigation: Systematic grid search

---

## 14. Timeline and Milestones

### Phase 1: Implementation (1-2 days)
- Modify model architecture
- Update training script
- Basic testing

### Phase 2: Initial Training (2-3 days)
- Train with conservative `size_weight`
- Monitor losses and metrics
- Debug any issues

### Phase 3: Hyperparameter Tuning (3-5 days)
- Grid search over `size_weight`
- Test different size loss formulations
- Evaluate on validation set

### Phase 4: Evaluation and Analysis (2-3 days)
- Comprehensive metrics
- Visualization of depth effects
- Comparison with baseline

### Phase 5: Refinement (2-3 days)
- Implement best-performing variant
- Final validation
- Documentation

**Total Estimated Time**: 10-16 days

---

## 15. References and Related Work

### Key Papers

1. **scVI** (Lopez et al., 2018): "Deep generative modeling for single-cell transcriptomics"
   - First to condition VAE on library size for scRNA-seq
   
2. **TotalVI** (Gayoso et al., 2021): "Joint probabilistic modeling of single-cell multi-omics data with totalVI"
   - Models total counts as separate variable

3. **scGen** (Lotfollahi et al., 2019): "scGen predicts single-cell perturbation responses"
   - Conditional VAE for perturbation prediction (no explicit depth modeling)

4. **Beta-VAE** (Higgins et al., 2017): Learning basic visual concepts with a constrained variational framework
   - Theoretical foundation for β-weighted KL loss

### Relevant Concepts

- **Library Size Normalization**: Traditional preprocessing for scRNA-seq
- **Depth-of-Coverage**: Sequencing field terminology for our "sequencing depth"
- **Zero-Inflated Models**: Statistical framework for excess zeros in count data
- **Conditional VAE**: VAE variant that conditions on observed variables

---

## 16. Conclusion

Depth conditioning represents a natural and principled enhancement to the VAE workflow that:

1. **Addresses a real limitation**: Current model doesn't explicitly control output scale
2. **Uses available information**: Leverages competition-provided median UMI counts
3. **Maintains architectural simplicity**: Requires minimal changes to existing code
4. **Improves interpretability**: Makes depth an explicit, controllable variable
5. **Has clear success metrics**: Can directly measure depth matching quality

The approach is theoretically sound, practically implementable, and has manageable risks. With careful hyperparameter tuning and monitoring, it should improve generation quality and better align model outputs with task requirements.

**Recommendation**: Implement and evaluate as next major enhancement to VAE workflow.

---

**Document Version**: 1.0  
**Last Updated**: October 20, 2025  
**Status**: Awaiting Implementation

