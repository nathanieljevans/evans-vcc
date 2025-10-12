# VAE Inference Workflow

## Overview

This document explains the VAE inference workflow and how it differs from the DiffIO workflow.

## Key Differences from DiffIO Workflow

### 1. **No Control Cell Sampling**
- **DiffIO**: Samples control cells from the training data using `sample_ctrls()`
- **VAE**: Generates control cells by sampling from the latent space (standard normal distribution N(0,1))

### 2. **Latent Space Sampling**
- **DiffIO**: Uses observed control cells as input, then applies perturbation prediction
- **VAE**: Samples random vectors `u ~ N(0,1)` from the latent space and decodes them conditioned on:
  - Batch embedding
  - Perturbation embedding

### 3. **Perturbation Handling**
- **DiffIO**: Returns actual control cells if perturbation not in vocabulary
- **VAE**: Returns *inferred* control-like cells (using 'non-targeting' perturbation) if perturbation not in vocabulary

### 4. **Control Cells are Inferred**
- All cells (control and perturbed) are generated from the latent space
- Control cells use the 'non-targeting' perturbation embedding
- No actual control cells from the training data are used

## Implementation Details

### Inference Script: `infer_vae.py`

The script implements the following process:

1. **Load Model**: Load trained VAE checkpoint
2. **Generate Control Cells**: 
   - Sample `n_ctrl_samples` vectors from N(0,1)
   - Condition on batch and 'non-targeting' perturbation
   - Decode to expression space
3. **Generate Perturbed Cells**: For each target gene:
   - Check if gene is in perturbation vocabulary
   - If not present: use 'non-targeting' (same as controls)
   - If present: use gene-specific perturbation embedding
   - Sample `n_samples` vectors from N(0,1)
   - Condition on batch and perturbation
   - Decode to expression space
4. **Save Results**: Concatenate all cells and save as h5ad

### Snakefile Rules

Three rules are defined:

1. **`rule train`**: Train the VAE model (unchanged)
2. **`rule infer`**: Run inference to generate predictions
3. **`rule prep`**: Convert predictions to submission format using `cell-eval prep` (same as DiffIO)

### Configuration Parameters

New inference parameters in `config.yaml`:

```yaml
infer:
  n_ctrl_samples: 25000  # Number of control cells to generate
  batch_name: "vcc_train"  # Batch to condition on
  how: "mle"  # Inference mode: 'mle', 'sample', 'expectation'
  temperature: 0.5  # Temperature for sampling (0.1-1.0)
  batch_size: 25  # Batch size for inference
  use_amp: true  # Use automatic mixed precision
```

## Running the Workflow

### Full Pipeline
```bash
cd workflow/vae
snakemake --cores 20
```

### Individual Rules
```bash
# Train only
snakemake --cores 20 train

# Inference only (requires trained model)
snakemake --cores 20 infer

# Prep only (requires inference output)
snakemake --cores 20 prep
```

## Model Architecture Requirements

The inference script expects the VAE model to have:
- `latent_dim`: Dimension of latent space
- `decoder`: Decoder module
- `pert_embedding`: Perturbation embeddings
- `batch_embedding`: Batch embeddings
- `pert_norm`, `batch_norm`: Layer normalizations
- `query_decoder`: Decoder for gene-specific queries

## Output Format

The inference generates:
1. **Inference output** (`*.h5ad`):
   - Control cells with `target_gene='non-targeting'`
   - Perturbed cells with `target_gene=<gene_name>`
   - Total cells < 100,000

2. **Submission output** (`*.vcc`):
   - Formatted for evaluation using `cell-eval`

## Notes

- **Latent space**: Uses standard normal prior N(0,1)
- **Conditioning**: Both batch and perturbation are embedded and concatenated with latent representations
- **Missing perturbations**: Gracefully handled by using 'non-targeting' embedding
- **Control cells**: Always inferred, never sampled from data
- **Inference modes**:
  - `mle`: Argmax over expression bins (deterministic)
  - `sample`: Sample from softmax distribution (stochastic)
  - `expectation`: Expected value under softmax distribution (semi-stochastic)


