'''
Zero-Inflated Negative Binomial Distribution

A torch.distributions-style implementation of ZINB with proper sampling and log_prob methods.
'''
import torch
import torch.nn.functional as F
from torch.distributions import Distribution, NegativeBinomial, Bernoulli
from torch.distributions.utils import broadcast_all, probs_to_logits, logits_to_probs


class ZINB(Distribution):
    """
    Zero-Inflated Negative Binomial distribution.
    
    The distribution is a mixture:
        - With probability π: structural zero (point mass at 0)
        - With probability (1-π): NegativeBinomial(μ, θ)
    
    Parameterization (NB2):
        - μ = mean > 0
        - φ = disp > 0 (dispersion parameter)
        - θ = 1/φ (inverse dispersion, used internally)
        - Variance = μ + μ²/θ = μ + φ*μ²
    
    Args:
        logit_zero: Tensor of shape (..., 1) containing logits for zero-inflation probability π
        mean: Tensor of shape (..., 1) containing mean parameter μ (will be passed through softplus)
        disp: Tensor of shape (..., 1) containing dispersion parameter φ (will be passed through softplus)
        validate_args: Whether to validate arguments (default: None)
    
    Example:
        >>> logit_zero = torch.randn(32, 1)
        >>> mean = torch.randn(32, 1)
        >>> disp = torch.randn(32, 1)
        >>> zinb = ZINB(logit_zero, mean, disp)
        >>> samples = zinb.sample()  # (32, 1)
        >>> log_probs = zinb.log_prob(samples)  # (32, 1)
    """
    
    arg_constraints = {}
    support = torch.distributions.constraints.nonnegative_integer
    has_rsample = False
    
    def __init__(self, logit_zero, mean, disp, validate_args=None):
        # Store raw parameters
        self.logit_zero = logit_zero
        self.mean_raw = mean
        self.disp_raw = disp
        
        # Get numeric epsilon for stability
        eps = torch.finfo(mean.dtype).eps
        
        # Apply constraints to ensure valid parameters
        self.pi = torch.sigmoid(logit_zero)  # zero-inflation probability
        self.mu = mean
        self.phi = disp  # dispersion parameter
        self.theta = 1.0 / disp  # inverse dispersion (used internally)
        
        assert (self.mu > 0).all(), "mean must be > 0"
        assert (self.phi > 0).all(), "dispersion must be > 0"
        assert (self.theta > 0).all(), "inverse dispersion must be > 0"

        # Broadcast parameters to same shape
        self.pi, self.mu, self.phi, self.theta = broadcast_all(self.pi, self.mu, self.phi, self.theta)
        
        # For NegativeBinomial, we need total_count and probs or logits
        # NB parameterization: total_count = θ, probs = θ/(θ+μ)
        # This gives: mean = θ*(1-p)/p = θ*μ/(θ) = μ ✓
        self.total_count = self.theta
        self.nb_probs = self.theta / (self.theta + self.mu)
        
        # Store batch shape
        batch_shape = self.pi.shape
        
        super(ZINB, self).__init__(batch_shape, validate_args=validate_args)
        
    @property
    def mean(self):
        """Mean of the ZINB distribution: (1-π)*μ"""
        # Use float32 for numerical stability
        return (1.0 - self.pi.float()) * self.mu.float()
    
    @property
    def variance(self):
        """
        Variance of the ZINB distribution.
        
        Var[X] = (1-π) * [μ + μ²/θ + π*μ²]
               = (1-π) * μ * [1 + μ/θ + π*μ]
        """
        # Use float32 for numerical stability
        pi = self.pi.float()
        mu = self.mu.float()
        theta = self.theta.float()
        nb_var = mu + (mu ** 2) / theta
        zi_inflation = pi * (mu ** 2)
        return (1.0 - pi) * (nb_var + zi_inflation)
    
    @property
    def mode(self):
        """
        Mode of the ZINB distribution (value with maximum likelihood).
        
        The mode is computed by comparing:
        1. P(X=0) which includes both structural zeros and NB zeros
        2. The mode of the NB component (if it exists and is positive)
        
        For the NB component with parameters (μ, θ):
        - mode = floor((μ*(θ-1))/(θ+1)) if θ > 1 and μ > 0
        - Otherwise, NB mode is 0
        
        Returns:
            Mode values as integer tensor of shape batch_shape
        """
        with torch.no_grad():
            # Use float32 for numerical stability
            pi = self.pi.float()
            mu = self.mu.float()
            theta = self.theta.float()
            eps = 1e-8
            
            # Compute P(X=0) for ZINB using log_prob
            zero_counts = torch.zeros_like(mu)
            log_prob_zero = self.log_prob(zero_counts)
            
            # Compute NB mode (candidate non-zero mode)
            # For NB(μ, θ): mode = floor((μ*(θ-1))/(θ+1)) if θ > 1, else 0
            nb_mode_candidate = torch.floor((mu * (theta - 1.0)) / (theta + 1.0))
            nb_mode_candidate = torch.clamp(nb_mode_candidate, min=0.0)
            
            # For cases where θ <= 1, NB mode is 0, so we'll just compare P(0) vs P(1)
            # Compute P(X=nb_mode_candidate) if nb_mode_candidate > 0
            # Otherwise compare P(0) with P(1)
            
            # Simple heuristic: if nb_mode_candidate is 0 or very small, check P(1) as well
            one_counts = torch.ones_like(mu)
            log_prob_one = self.log_prob(one_counts)
            
            # If nb_mode_candidate > 1, also check it
            has_higher_mode = nb_mode_candidate > 1.0
            
            if has_higher_mode.any():
                log_prob_nb_mode = self.log_prob(nb_mode_candidate)
                # Compare all three: 0, 1, and nb_mode_candidate
                mode = torch.zeros_like(mu)
                mode = torch.where(log_prob_one > log_prob_zero, one_counts, mode)
                mode = torch.where(
                    (has_higher_mode) & (log_prob_nb_mode > torch.max(log_prob_zero, log_prob_one)),
                    nb_mode_candidate,
                    mode
                )
            else:
                # Just compare 0 vs 1
                mode = torch.where(log_prob_one > log_prob_zero, one_counts, zero_counts)
            
            return mode.long()
    
    def sample(self, sample_shape=torch.Size(), temperature=1.0):
        """
        Generate samples from the ZINB distribution.
        
        Algorithm:
            1. Sample from Bernoulli(π) to determine if structural zero
            2. If not structural zero, sample from NegativeBinomial(μ, θ)
            3. Return 0 for structural zeros, NB sample otherwise
        
        Args:
            sample_shape: Shape of samples to generate
            temperature: Temperature parameter to control variance (default=1.0).
                        Lower temperature reduces variance (less stochastic),
                        higher temperature increases variance (more stochastic).
                        For NB: overdispersion term μ²/θ scales linearly with temperature.
                        - temperature=1.0: original distribution
                        - temperature=0.5: half the overdispersion (less random)
                        - temperature=2.0: double the overdispersion (more random)
                        Mean μ is preserved.
            
        Returns:
            Samples of shape sample_shape + batch_shape + (1,)
        """
        with torch.no_grad():
            # Extend shape for sampling
            shape = self._extended_shape(sample_shape)
            
            # Sample structural zeros from Bernoulli(π)
            # is_zero = 1 if structural zero, 0 otherwise
            bernoulli = Bernoulli(probs=self.pi.expand(shape))
            is_zero = bernoulli.sample()
            
            # Apply temperature scaling to dispersion parameter
            # For NB: variance = μ + μ²/θ
            # Dividing θ by temperature scales overdispersion by temperature
            # Lower temp → less variance, higher temp → more variance
            theta_scaled = self.theta / temperature
            nb_probs_scaled = theta_scaled / (theta_scaled + self.mu)
            
            # Sample from Negative Binomial
            # PyTorch's NegativeBinomial uses (total_count, probs) parameterization
            nb = NegativeBinomial(
                total_count=theta_scaled.expand(shape),
                probs=nb_probs_scaled.expand(shape)
            )
            nb_samples = nb.sample()
            
            # Combine: return 0 if structural zero, else NB sample
            samples = torch.where(is_zero.bool(), torch.zeros_like(nb_samples), nb_samples)
            
            return samples
    
    def log_prob(self, value):
        """
        Compute log probability of observed values.
        
        For k = 0: log P(X=0) = log[π + (1-π)*NB(0|μ,θ)]
        For k > 0: log P(X=k) = log[(1-π)*NB(k|μ,θ)]
        
        Uses numerically stable log-space computations throughout.
        
        Args:
            value: Tensor of observed counts, shape must be broadcastable with batch_shape
            
        Returns:
            Log probabilities of shape matching broadcasted (value, batch_shape)
        """
        if self._validate_args:
            self._validate_sample(value)
        
        # Force float32 precision for numerical stability with log/lgamma operations
        # This is critical when called from mixed precision (autocast) context
        pi = self.pi.float()
        mu = self.mu.float()
        theta = self.theta.float()
        value = value.float()
        
        # Get numeric epsilon for float32
        eps = 1e-8
        
        # Compute log probabilities in stable log-space
        log_pi = torch.log(pi + eps)
        log_one_minus_pi = torch.log(1.0 - pi + eps)
        
        # Compute NB log probability using lgamma for stability
        # NB PMF: P(k|μ,θ) = Γ(k+θ)/(Γ(θ)Γ(k+1)) * (θ/(θ+μ))^θ * (μ/(θ+μ))^k
        
        # Precompute log(θ+μ) for reuse
        log_theta_plus_mu = torch.log(theta + mu)
        
        log_nb = (
            torch.lgamma(value + theta) 
            - torch.lgamma(theta) 
            - torch.lgamma(value + 1.0)
            + theta * (torch.log(theta) - log_theta_plus_mu)
            + value * (torch.log(mu) - log_theta_plus_mu)
        )
        
        # Handle zero vs non-zero cases
        # For zeros: log[π + (1-π)*NB(0)] = logaddexp(log_π, log_(1-π) + log_NB(0))
        # For non-zeros: log[(1-π)*NB(k)] = log_(1-π) + log_NB(k)
        
        is_zero = (value == 0)
        
        # Compute log prob for zeros using logaddexp for numerical stability
        log_prob_zero = torch.logaddexp(log_pi, log_one_minus_pi + log_nb)
        
        # Compute log prob for non-zeros
        log_prob_nonzero = log_one_minus_pi + log_nb
        
        # Select appropriate log prob based on whether value is zero
        log_prob = torch.where(is_zero, log_prob_zero, log_prob_nonzero)
        
        return log_prob
    
    def expand(self, batch_shape, _instance=None):
        """Expand distribution to new batch shape."""
        new = self._get_checked_instance(ZINB, _instance)
        new.logit_zero = self.logit_zero.expand(batch_shape)
        new.mean_raw = self.mean_raw.expand(batch_shape)
        new.disp_raw = self.disp_raw.expand(batch_shape)
        new.pi = self.pi.expand(batch_shape)
        new.mu = self.mu.expand(batch_shape)
        new.phi = self.phi.expand(batch_shape)
        new.theta = self.theta.expand(batch_shape)
        new.total_count = self.total_count.expand(batch_shape)
        new.nb_probs = self.nb_probs.expand(batch_shape)
        super(ZINB, new).__init__(batch_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new