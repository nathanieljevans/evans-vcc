'''
Categorical Distribution

A torch.distributions-style implementation of Categorical distribution that returns indices
instead of one-hot vectors, with efficient log_prob computation using cross-entropy.
'''
import torch
import torch.nn.functional as F
from torch.distributions import Distribution, Categorical as TorchCategorical
from torch.distributions.utils import broadcast_all, probs_to_logits, logits_to_probs


class Categorical(Distribution):
    """
    Categorical distribution that returns sampled indices and computes log probabilities efficiently.
    
    Unlike torch.distributions.OneHotCategorical which returns one-hot vectors, this implementation
    returns integer indices of sampled categories. The log_prob method efficiently computes
    log probabilities for sequences of indices using cross-entropy formulation.
    
    Supports arbitrary batch dimensions including multi-dimensional batching (e.g., B, Q, N).
    
    Args:
        logits: Tensor of shape (..., N) containing logits for N categories.
                The last dimension represents the categorical distribution over N categories.
                All preceding dimensions are treated as batch dimensions.
        probs: Alternative to logits - tensor of shape (..., N) containing probabilities.
               Only one of logits or probs should be provided.
        validate_args: Whether to validate arguments (default: None)
    
    Shape:
        - logits: (..., N) where ... represents arbitrary batch dimensions and N is number of categories
        - sample output: (...) - returns integer indices in [0, N-1]
        - log_prob input: (...) - takes integer indices to evaluate
        - log_prob output: (...) - returns log probabilities for each index
    
    Example:
        >>> # Simple batch
        >>> logits = torch.randn(32, 10)  # 32 batch, 10 categories
        >>> cat = Categorical(logits=logits)
        >>> samples = cat.sample()  # (32,) with values in [0, 9]
        >>> log_probs = cat.log_prob(samples)  # (32,)
        
        >>> # Multi-dimensional batch (e.g., B=32, Q=64, N=10)
        >>> logits = torch.randn(32, 64, 10)
        >>> cat = Categorical(logits=logits)
        >>> samples = cat.sample()  # (32, 64) with values in [0, 9]
        >>> log_probs = cat.log_prob(samples)  # (32, 64)
    """
    
    arg_constraints = {}
    has_rsample = False
    
    def __init__(self, logits=None, probs=None, validate_args=None):
        # Exactly one of logits or probs must be provided
        if (logits is None) == (probs is None):
            raise ValueError("Either `logits` or `probs` must be specified, but not both.")
        
        if probs is not None:
            # Convert probs to logits for numerical stability
            self.probs = probs
            self.logits = probs_to_logits(probs, is_binary=False)
        else:
            self.logits = logits
            self.probs = logits_to_probs(logits, is_binary=False)
        
        # Store the number of categories (last dimension)
        self.num_categories = self.logits.shape[-1]
        
        # Batch shape is all dimensions except the last one
        batch_shape = self.logits.shape[:-1]
        
        # Event shape is scalar (we return indices, not one-hot vectors)
        event_shape = torch.Size()
        
        super(Categorical, self).__init__(batch_shape, event_shape, validate_args=validate_args)
    
    @property
    def mean(self):
        """
        Mean of the categorical distribution.
        
        The mean is the expected value of the category index:
        E[X] = Σ(i * p_i) for i = 0 to N-1
        """
        # Create index tensor [0, 1, ..., N-1]
        indices = torch.arange(self.num_categories, dtype=self.probs.dtype, device=self.probs.device)
        # Compute weighted sum: Σ(i * p_i)
        return (self.probs * indices).sum(dim=-1)
    
    @property
    def variance(self):
        """
        Variance of the categorical distribution.
        
        Var[X] = E[X²] - E[X]²
               = Σ(i² * p_i) - (Σ(i * p_i))²
        """
        # Create index tensor [0, 1, ..., N-1]
        indices = torch.arange(self.num_categories, dtype=self.probs.dtype, device=self.probs.device)
        # Compute E[X²] = Σ(i² * p_i)
        mean_of_squares = (self.probs * indices ** 2).sum(dim=-1)
        # Compute E[X]
        mean = self.mean
        # Var[X] = E[X²] - E[X]²
        return mean_of_squares - mean ** 2
    
    @property
    def mode(self):
        """Mode of the categorical distribution (category with highest probability)."""
        return self.logits.argmax(dim=-1)
    
    def sample(self, sample_shape=torch.Size(), temperature=1.0):
        """
        Generate samples from the categorical distribution.
        
        Returns integer indices in the range [0, N-1] where N is the number of categories.
        
        Algorithm:
            1. Apply temperature scaling to logits
            2. Apply softmax to get probabilities
            3. Sample from multinomial distribution
            4. Return sampled indices
        
        Args:
            sample_shape: Shape of samples to generate
            temperature: Temperature parameter to control distribution sharpness (default=1.0).
                        Logits are divided by temperature before softmax.
                        - temperature=1.0: original distribution
                        - temperature>1.0: softer, more uniform distribution
                        - temperature<1.0: sharper, more peaked distribution
            
        Returns:
            Samples of shape sample_shape + batch_shape containing integer indices
        """
        with torch.no_grad():
            # Extend shape for sampling
            shape = self._extended_shape(sample_shape)
            
            # Apply temperature scaling to logits
            # Lower temperature makes distribution more peaked, higher makes it more uniform
            logits_scaled = self.logits / temperature
            
            # Create a standard torch Categorical distribution for sampling
            # We need to reshape logits to (N, num_categories) for multinomial sampling
            logits_2d = logits_scaled.reshape(-1, self.num_categories)
            probs_2d = F.softmax(logits_2d, dim=-1)
            
            # Sample from multinomial (returns indices)
            # multinomial expects (batch_size, num_categories) and returns (batch_size, num_samples)
            samples_2d = torch.multinomial(probs_2d, num_samples=1, replacement=True).squeeze(-1)
            
            # Reshape back to batch shape
            samples = samples_2d.reshape(self.batch_shape)
            
            # If sample_shape is specified, we need to repeat sampling
            if sample_shape != torch.Size():
                # Expand samples to include sample_shape dimensions
                samples = samples.expand(shape)
            
            return samples
    
    def log_prob(self, value):
        """
        Compute log probability of observed category indices.
        
        For a categorical distribution with probabilities [p_0, p_1, ..., p_{N-1}],
        the log probability of observing category index i is log(p_i).
        
        This is equivalent to the negative cross-entropy loss between the distribution
        and a one-hot encoding of the observed indices.
        
        Uses numerically stable computation via log-softmax.
        
        Args:
            value: Tensor of integer indices in [0, N-1], shape must be broadcastable with batch_shape
            
        Returns:
            Log probabilities of shape matching broadcasted (value, batch_shape)
        """
        if self._validate_args:
            # Check that values are valid category indices
            if not ((value >= 0) & (value < self.num_categories)).all():
                raise ValueError(f"Value must be in [0, {self.num_categories - 1}]")
        
        # Convert value to long for indexing
        value = value.long()
        
        # Broadcast value to batch_shape if needed
        if value.shape != self.batch_shape:
            value = value.expand(self.batch_shape)
        
        # Compute log probabilities using log-softmax for numerical stability
        # log_softmax(x) = x - log(sum(exp(x)))
        log_probs = F.log_softmax(self.logits, dim=-1)
        
        # Gather the log probabilities corresponding to the observed indices
        # We need to index into the last dimension using the values
        # gather expects (batch_dims..., num_categories) and indices (batch_dims..., 1)
        value_expanded = value.unsqueeze(-1)  # Add dimension for gather
        log_prob = log_probs.gather(dim=-1, index=value_expanded).squeeze(-1)
        
        return log_prob
    
    def entropy(self):
        """
        Compute the entropy of the categorical distribution.
        
        H(X) = -Σ(p_i * log(p_i))
        
        Returns:
            Entropy of shape batch_shape
        """
        # Use log_softmax for numerical stability
        log_probs = F.log_softmax(self.logits, dim=-1)
        probs = self.probs
        
        # H(X) = -Σ(p * log(p))
        # Use the fact that p * log(p) = 0 when p = 0 (by convention)
        entropy = -(probs * log_probs).sum(dim=-1)
        
        return entropy
    
    def expand(self, batch_shape, _instance=None):
        """Expand distribution to new batch shape."""
        new = self._get_checked_instance(Categorical, _instance)
        batch_shape = torch.Size(batch_shape)
        
        # New logits shape should be batch_shape + (num_categories,)
        new_logits_shape = batch_shape + (self.num_categories,)
        new.logits = self.logits.expand(new_logits_shape)
        new.probs = self.probs.expand(new_logits_shape)
        new.num_categories = self.num_categories
        
        super(Categorical, new).__init__(batch_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new