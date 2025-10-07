# VCC Training Workflow

This directory contains the Snakemake workflow for training the cfMLM model with automatic checkpointing and resumption capabilities.

## Files

- `snakefile`: Main Snakemake workflow definition
- `config.yaml`: Configuration file with all training parameters
- `scripts/train_pert_mlm.py`: Training script with checkpointing support
- `README.md`: This file

## Setup

1. Install dependencies:
   ```bash
   pip install snakemake
   ```

2. Update the `vcc_data` path in `config.yaml` to point to your VCC data file.

3. Ensure you have the VCC package installed and accessible.

## Running the Workflow

### Basic usage:
```bash
snakemake -c 1  # Run with 1 core
```

### Resume from checkpoint:
If training is interrupted, simply run the same command again. The workflow will automatically:
- Load the latest checkpoint
- Resume training from the last completed epoch
- Skip already completed epochs

### Custom configuration:
```bash
# Run with custom config
snakemake --config vcc_data="/path/to/data.h5ad" n_epochs=20

# Or edit config.yaml directly
vim config.yaml
```

## Workflow Features

### Automatic Resumption
- **Checkpoint Loading**: Automatically loads from the latest checkpoint if available
- **Epoch Tracking**: Tracks which epochs have been completed
- **Fault Tolerance**: Can resume training after interruption without losing progress

### Configuration
All training parameters are centralized in `config.yaml`:
- Model architecture (layers, heads, dimensions)
- Training hyperparameters (learning rate, batch size, etc.)
- Checkpoint settings (directory, experiment name)

### Output
- Checkpoints are saved to `{ckpt_dir}/{exp_name}_checkpoint.pth`
- Training metrics are printed to stdout
- Final checkpoint is saved as `{ckpt_dir}/{exp_name}_final_checkpoint.pth`

## Troubleshooting

### Common Issues

1. **Missing VCC data**: Update the `vcc_data` path in `config.yaml`

2. **Import errors**: Ensure the VCC package is properly installed and in your Python path

3. **Snakemake errors**: Make sure you have the required dependencies installed

4. **GPU issues**: The script automatically uses CUDA if available, otherwise falls back to CPU

### Manual Checkpoint Loading

If you need to manually load a checkpoint:

```python
from vcc.proc.CheckpointManager import CheckpointManager
# Load checkpoint and get epoch info
checkpoint_info = checkpoint_manager.load_checkpoint('path/to/checkpoint.pth')
start_epoch = checkpoint_info.get('epoch', 0)
```

## Architecture

The workflow uses the existing `CheckpointManager` class which provides:
- Comprehensive checkpoint saving/loading
- Strict token space validation
- Training state preservation (optimizer, scheduler, etc.)
- Epoch tracking for resumption
