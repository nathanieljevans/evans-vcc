import torch
import warnings
from pathlib import Path


class TokenspaceMismatchError(Exception):
    """Raised when checkpoint tokenspace doesn't match current tokenspace."""
    pass


class _MockAnnc:
    """Minimal mock object to provide annc interface when loading from checkpoint."""

    def __init__(self, token_to_ix=None, gene_token_to_ix=None, pert_token_to_ix=None, batch_token_to_ix=None, unified_vocab=True):
        self.unified_vocab = unified_vocab
        
        if unified_vocab:
            # Unified tokenspace
            self.token_to_ix = token_to_ix
            self.tokenspace = set(token_to_ix.keys())
        else:
            # Separate vocabularies (legacy)
            self.gene_token_to_ix = gene_token_to_ix
            self.pert_token_to_ix = pert_token_to_ix
            self.batch_token_to_ix = batch_token_to_ix
            self.gene_tokens = set(gene_token_to_ix.keys())
            self.pert_tokens = set(pert_token_to_ix.keys())
            self.batch_tokens = set(batch_token_to_ix.keys())

    def get_tokenspace(self):
        if self.unified_vocab:
            return sorted(list(self.tokenspace))
        else:
            return self.gene_tokens

    def get_n_batches(self):
        if self.unified_vocab:
            # For unified vocab, can't easily determine number of batches
            # This is a limitation but shouldn't be needed for inference
            return 0
        else:
            return len(self.batch_tokens)


class CheckpointManager:
    """Handles checkpoint saving/loading with strict tokenspace validation for cfMLM models."""
    
    def __init__(self, model, optimizer, scaler, scheduler, annc, model_config, ema_manager=None):
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.scheduler = scheduler
        self.annc = annc
        self.model_config = model_config
        self.ema_manager = ema_manager
        
    def save(self, filepath, epoch, best_auroc, loss):
        """Save comprehensive checkpoint."""
        # If EMA is enabled, save EMA weights instead of live weights
        if self.ema_manager is not None:
            with self.ema_manager.apply_to(self.model):
                model_state_dict = self.model.state_dict()
        else:
            model_state_dict = self.model.state_dict()
        
        # Check if annc uses unified tokenspace (AdataCollection) or separate vocabularies
        has_unified_vocab = hasattr(self.annc, 'token_to_ix') and not hasattr(self.annc, 'gene_token_to_ix')
        
        if has_unified_vocab:
            # Unified tokenspace (AdataCollection)
            checkpoint = {
                'model_state_dict': model_state_dict,
                'epoch': epoch,
                'best_auroc': best_auroc,
                'loss': loss,
                'model_config': self.model_config,
                'tokenspace': self.annc.get_tokenspace(),
                'token_to_ix': self.annc.token_to_ix.copy(),
                'unified_vocab': True  # Flag to indicate this uses unified vocabulary
            }
        else:
            # Separate vocabularies (legacy format)
            pert_token_to_ix = self.annc.pert_token_to_ix.copy()
            checkpoint = {
                'model_state_dict': model_state_dict,
                'epoch': epoch,
                'best_auroc': best_auroc,
                'loss': loss,
                'model_config': self.model_config,
                'tokenspace': sorted(list(self.annc.gene_tokens)),
                'gene_token_to_ix': self.annc.gene_token_to_ix.copy(),
                'pert_token_to_ix': pert_token_to_ix,
                'batch_token_to_ix': self.annc.batch_token_to_ix.copy(),
                'annc_metadata': {
                    'token_space': self.annc.get_tokenspace(),
                    'pert_space': self.annc.get_pertspace(),
                    'batch_space': self.annc.get_batchspace(),
                },
                'unified_vocab': False
            }
        
        # Add training state if components exist
        if self.optimizer is not None:
            checkpoint['optimizer_state_dict'] = self.optimizer.state_dict()
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
            
        torch.save(checkpoint, filepath)
        
    def load_checkpoint(self, filepath, load_training_state=True, strict=True, model_type=None):
        """Load checkpoint with strict tokenspace validation."""
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")

        if strict and load_training_state:
            warnings.warn("Strict mode is False and load_training_state is True. The optimizer, scaler and scheduler will not be loaded.")

        checkpoint = torch.load(filepath, weights_only=False)

        # Handle legacy format (just state_dict)
        if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
            raise ValueError("Checkpoint is not a valid dictionary or does not contain model_state_dict")

        # Use saved model_config if current is None
        saved_model_config = checkpoint.get('model_config', {})
        if self.model_config is None:
            self.model_config = saved_model_config
        else:
            # Validate config compatibility
            self._validate_config(saved_model_config)

        # Create model if not provided
        if self.model is None:
            if self.model_config is None:
                raise ValueError("Cannot create model: no model_config available")
            # Dynamically import and create the appropriate model based on config
            # Try to infer model type from config or use default 
            if model_type is None: 
                if 'n_latents' in self.model_config:
                    # GeneceiverIO model
                    print('Loading GeneceiverIO model')
                    from vcc.models.GeneceiverIO import GeneceiverIO
                    self.model = GeneceiverIO(**self.model_config)
                else:
                    # cfMLM or other model
                    print('Loading cfMLM model')
                    from vcc.models.cfMLM import cfMLM
                    self.model = cfMLM(**self.model_config)
            else: 
                if model_type == 'GeneceiverIO':
                    print('Loading GeneceiverIO model')
                    from vcc.models.GeneceiverIO import GeneceiverIO
                    self.model = GeneceiverIO(**self.model_config)
                elif model_type == 'cfMLM':
                    print('Loading cfMLM model')
                    from vcc.models.cfMLM import cfMLM
                    self.model = cfMLM(**self.model_config)
                elif model_type == 'perceiverVAE':
                    print('Loading perceiverVAE model')
                    from vcc.models.perceiverVAE import PerceiverVAE
                    self.model = PerceiverVAE(**self.model_config)
                else:
                    raise ValueError(f"Invalid model type: {model_type}")

        # Create mock annc if not provided (for inference)
        if self.annc is None:
            unified_vocab = checkpoint.get('unified_vocab', False)
            if unified_vocab:
                if 'token_to_ix' not in checkpoint:
                    raise ValueError("Cannot create annc: no token_to_ix in checkpoint")
                self.annc = _MockAnnc(
                    token_to_ix=checkpoint['token_to_ix'],
                    unified_vocab=True
                )
            else:
                if 'gene_token_to_ix' not in checkpoint:
                    raise ValueError("Cannot create annc: no token mappings in checkpoint")
                self.annc = _MockAnnc(
                    gene_token_to_ix=checkpoint['gene_token_to_ix'],
                    pert_token_to_ix=checkpoint.get('pert_token_to_ix', {}),
                    batch_token_to_ix=checkpoint.get('batch_token_to_ix', {}),
                    unified_vocab=False
                )

        # Strict tokenspace validation - will throw exception if mismatch
        # Skip validation if we just created a mock annc from checkpoint (tokenspace should match by construction)
        if not isinstance(self.annc, _MockAnnc):
            self._validate_tokenspace_strict(checkpoint)

        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=strict)

        # Load training state if requested
        if load_training_state and strict:
            if 'optimizer_state_dict' in checkpoint and self.optimizer is not None:
                try:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                except ValueError as e:
                    # Handle parameter group mismatch (e.g., when pert_embed_wd changes)
                    if "different number of parameter groups" in str(e):
                        print(f"WARNING: Cannot load optimizer state due to parameter group mismatch.")
                        print(f"         This is expected when changing weight decay configuration.")
                        print(f"         Continuing with fresh optimizer state (momentum/variance reset).")
                    else:
                        raise
            if 'scaler_state_dict' in checkpoint and self.scaler is not None:
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return {
            'epoch': checkpoint.get('epoch', 0),
            'best_auroc': checkpoint.get('best_auroc', 0.0),
            'loss': checkpoint.get('loss', float('inf'))
        }

    def to_(self, device):
        self.model.to(device)
        # Ensure optimizer state tensors are moved to the same device
        if self.optimizer is not None:
            for state in self.optimizer.state.values():
                if isinstance(state, dict):
                    for key, value in state.items():
                        if torch.is_tensor(value):
                            state[key] = value.to(device)

    def _validate_tokenspace_strict(self, checkpoint):
        """Strictly validate tokenspace - throw exception if mismatch."""
        # Check if checkpoint and annc use unified vocabulary
        checkpoint_unified = checkpoint.get('unified_vocab', False)
        annc_unified = hasattr(self.annc, 'token_to_ix') and not hasattr(self.annc, 'gene_token_to_ix')
        
        if checkpoint_unified != annc_unified:
            raise TokenspaceMismatchError(
                f"Vocabulary format mismatch! Checkpoint uses {'unified' if checkpoint_unified else 'separate'} "
                f"vocabulary, but current annc uses {'unified' if annc_unified else 'separate'} vocabulary."
            )
        
        if annc_unified:
            # Validate unified tokenspace
            if 'token_to_ix' not in checkpoint:
                raise ValueError("No tokenspace information in checkpoint - cannot validate!")
            
            current_token_mapping = self.annc.token_to_ix
            saved_token_mapping = checkpoint['token_to_ix']
            current_tokens = set(current_token_mapping.keys())
            saved_tokens = set(saved_token_mapping.keys())
            
            # Check token set
            if current_tokens != saved_tokens:
                missing_tokens = current_tokens - saved_tokens
                extra_tokens = saved_tokens - current_tokens
                error_msg = f"Tokenspace mismatch! "
                if missing_tokens:
                    error_msg += f"Current has {len(missing_tokens)} tokens not in checkpoint. "
                if extra_tokens:
                    error_msg += f"Checkpoint has {len(extra_tokens)} tokens not in current. "
                error_msg += f"Current: {len(current_tokens)} tokens, Checkpoint: {len(saved_tokens)} tokens."
                raise TokenspaceMismatchError(error_msg)
            
            # Check token mappings (order matters!)
            if current_token_mapping != saved_token_mapping:
                mismatches = []
                for token, current_idx in current_token_mapping.items():
                    saved_idx = saved_token_mapping.get(token)
                    if saved_idx != current_idx:
                        mismatches.append(f"{token}: current_idx={current_idx}, saved_idx={saved_idx}")
                
                if mismatches:
                    error_msg = f"Token index mapping mismatch! {len(mismatches)} tokens have different indices. "
                    error_msg += f"Examples: {'; '.join(mismatches[:3])}"
                    if len(mismatches) > 3:
                        error_msg += f" (and {len(mismatches)-3} more)"
                    raise TokenspaceMismatchError(error_msg)
            return
        
        # Validate separate vocabularies (legacy)
        if 'gene_token_to_ix' not in checkpoint:
            raise ValueError("No tokenspace information in checkpoint - cannot validate!")
            
        # Get current tokenspace state
        current_gene_tokens = set(self.annc.gene_tokens)
        current_gene_mapping = self.annc.gene_token_to_ix
        current_pert_tokens = set(self.annc.pert_tokens)
        current_batch_tokens = set(self.annc.batch_tokens)
        
        # Get checkpoint tokenspace state
        saved_gene_mapping = checkpoint['gene_token_to_ix']
        saved_gene_tokens = set(saved_gene_mapping.keys())
        saved_pert_tokens = set(checkpoint.get('pert_token_to_ix', {}).keys())
        saved_batch_tokens = set(checkpoint.get('batch_token_to_ix', {}).keys())
        
        # Check gene tokens
        if current_gene_tokens != saved_gene_tokens:
            missing_genes = current_gene_tokens - saved_gene_tokens
            extra_genes = saved_gene_tokens - current_gene_tokens
            error_msg = f"Gene tokenspace mismatch! "
            if missing_genes:
                error_msg += f"Current has {len(missing_genes)} genes not in checkpoint. "
            if extra_genes:
                error_msg += f"Checkpoint has {len(extra_genes)} genes not in current. "
            error_msg += f"Current: {len(current_gene_tokens)} genes, Checkpoint: {len(saved_gene_tokens)} genes."
            raise TokenspaceMismatchError(error_msg)
            
        # Check gene token mappings (order matters!)
        if current_gene_mapping != saved_gene_mapping:
            # Find mismatched mappings
            mismatches = []
            for gene, current_idx in current_gene_mapping.items():
                saved_idx = saved_gene_mapping.get(gene)
                if saved_idx != current_idx:
                    mismatches.append(f"{gene}: current_idx={current_idx}, saved_idx={saved_idx}")
            
            if mismatches:
                error_msg = f"Gene token index mapping mismatch! {len(mismatches)} genes have different indices. "
                error_msg += f"Examples: {'; '.join(mismatches[:3])}"
                if len(mismatches) > 3:
                    error_msg += f" (and {len(mismatches)-3} more)"
                raise TokenspaceMismatchError(error_msg)
        
        # Check perturbation tokens
        if current_pert_tokens != saved_pert_tokens:
            missing_perts = current_pert_tokens - saved_pert_tokens
            extra_perts = saved_pert_tokens - current_pert_tokens
            error_msg = f"Perturbation tokenspace mismatch! "
            if missing_perts:
                error_msg += f"Current has {len(missing_perts)} perts not in checkpoint. "
            if extra_perts:
                error_msg += f"Checkpoint has {len(extra_perts)} perts not in current."
            raise TokenspaceMismatchError(error_msg)
        
        # Check perturbation token order/mapping
        # Now using separate perturbation vocabulary
        saved_pert_mapping = checkpoint.get('pert_token_to_ix', {})
        current_pert_mapping = self.annc.pert_token_to_ix
        
        if current_pert_mapping != saved_pert_mapping:
            mismatches = []
            for pert, current_idx in current_pert_mapping.items():
                saved_idx = saved_pert_mapping.get(pert)
                if saved_idx != current_idx:
                    mismatches.append(f"{pert}: current_idx={current_idx}, saved_idx={saved_idx}")
            if mismatches:
                error_msg = f"Perturbation token index mapping mismatch! {len(mismatches)} perts have different indices. "
                error_msg += f"Examples: {'; '.join(mismatches[:3])}"
                if len(mismatches) > 3:
                    error_msg += f" (and {len(mismatches)-3} more)"
                raise TokenspaceMismatchError(error_msg)
            
        # Check batch tokens
        if current_batch_tokens != saved_batch_tokens:
            missing_batches = current_batch_tokens - saved_batch_tokens
            extra_batches = saved_batch_tokens - current_batch_tokens
            error_msg = f"Batch tokenspace mismatch! "
            if missing_batches:
                error_msg += f"Current has {len(missing_batches)} batches not in checkpoint. "
            if extra_batches:
                error_msg += f"Checkpoint has {len(extra_batches)} batches not in current."
            raise TokenspaceMismatchError(error_msg)
        
        # Check batch token order/mapping
        saved_batch_mapping = checkpoint.get('batch_token_to_ix', {})
        current_batch_mapping = self.annc.batch_token_to_ix
        if current_batch_mapping != saved_batch_mapping:
            mismatches = []
            for batch, current_idx in current_batch_mapping.items():
                saved_idx = saved_batch_mapping.get(batch)
                if saved_idx != current_idx:
                    mismatches.append(f"{batch}: current_idx={current_idx}, saved_idx={saved_idx}")
            if mismatches:
                error_msg = f"Batch token index mapping mismatch! {len(mismatches)} batches have different indices. "
                error_msg += f"Examples: {'; '.join(mismatches[:3])}"
                if len(mismatches) > 3:
                    error_msg += f" (and {len(mismatches)-3} more)"
                raise TokenspaceMismatchError(error_msg)
            
    def _validate_config(self, saved_config):
        """Validate model configuration matches."""
        if not saved_config:
            return
        
        # Only validate if annc has the necessary methods
        # For unified tokenspace (AdataCollection), skip legacy validation
        has_unified_vocab = hasattr(self.annc, 'token_to_ix') and not hasattr(self.annc, 'gene_token_to_ix')
        
        if has_unified_vocab:
            # For unified vocab, validate tokenspace size if model uses it
            if 'tokenspace' in saved_config:
                current_n_tokens = len(self.annc.get_tokenspace())
                saved_tokenspace = saved_config.get('tokenspace', [])
                if isinstance(saved_tokenspace, list):
                    saved_n_tokens = len(saved_tokenspace)
                    if saved_n_tokens != current_n_tokens:
                        warnings.warn(f"Tokenspace size mismatch: saved {saved_n_tokens}, current {current_n_tokens}")
        else:
            # Legacy validation for separate vocabularies
            if hasattr(self.annc, 'get_tokenspace'):
                current_n_gene = len(self.annc.get_tokenspace())
                if saved_config.get('n_gene') != current_n_gene:
                    warnings.warn(f"Gene count mismatch: saved {saved_config.get('n_gene')}, current {current_n_gene}")
            
            if hasattr(self.annc, 'get_n_batches'):
                current_n_batch = self.annc.get_n_batches()
                if saved_config.get('n_batch') != current_n_batch:
                    warnings.warn(f"Batch count mismatch: saved {saved_config.get('n_batch')}, current {current_n_batch}")