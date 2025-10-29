"""
Zero-Inflated (Hurdle) Gamma on log1p(counts)

A torch.distributions-style implementation of a hurdle Gamma where:
    - With probability π: a structural zero at y=0 (i.e., count=0 → y=log1p(0)=0)
    - With probability (1-π): y ~ Gamma(shape = alpha, rate = beta) on y > 0

ASSUMPTION:
    Inputs/observations are on the transformed, continuous scale:
        y = log1p(count) ∈ [0, ∞).
    So log_prob() expects y directly (NOT raw counts).

PARAMETERIZATION:
    - logit_zero: logits for zero probability π
    - mean:      mean of the Gamma component on y-space (m > 0)
    - shape:     shape of the Gamma component on y-space (alpha > 0)
                 (rate is computed as beta = alpha / m)
    Mean/variance on y-space:
        E[Y] = (1-π) * m
        Var[Y] = (1-π) * (m^2 / alpha + π * m^2)

NOTES:
    • This is a HURDLE model: positive component supports y>0 only.
      Zeros are generated exclusively by the Bernoulli gate.
    • log_prob is differentiable (piecewise); at y=0 it returns log π.
    • Sampling returns y on log1p-count scale (0 for zeros, >0 otherwise).
"""

import torch
import torch.nn.functional as F
from torch.distributions import Distribution, Bernoulli
from torch.distributions.utils import broadcast_all


class ZIG(Distribution):
    """
    Zero-Inflated (Hurdle) Gamma on log1p(counts).

    Args:
        logit_zero: Tensor (..., 1) — logits for zero probability π
        mean:       Tensor (..., 1) — positive-part Gamma mean on y-space (m > 0)
        shape:      Tensor (..., 1) — positive-part Gamma shape (alpha > 0)
        validate_args: bool

    Example:
        >>> logit_zero = torch.randn(32, 1)
        >>> mean_y     = F.softplus(torch.randn(32, 1)) + 1e-6
        >>> shape_y    = F.softplus(torch.randn(32, 1)) + 1e-6
        >>> zig = ZIG(logit_zero, mean_y, shape_y)
        >>> y_samples = zig.sample()                # (32, 1), y = log1p(count)
        >>> logps     = zig.log_prob(y_samples)     # (32, 1)
    """

    arg_constraints = {}
    support = torch.distributions.constraints.nonnegative
    has_rsample = False

    def __init__(self, logit_zero, mean, shape, validate_args=None):
        # store raw
        self.logit_zero = logit_zero
        self.mean_raw   = mean
        self.shape_raw  = shape

        # parameters with constraints
        self.pi    = torch.sigmoid(logit_zero)  # zero probability
        self.m     = mean                       # Gamma mean on y-space
        self.alpha = shape                      # Gamma shape

        # checks (soft constraints with clamping for numerical stability during training)
        eps = torch.finfo(mean.dtype).eps
        if not (self.m > 0).all():
            print(f"Warning: Gamma mean has non-positive values. Clamping to eps={eps}")
            self.m = torch.clamp(self.m, min=eps)
        if not (self.alpha > 0).all():
            print(f"Warning: Gamma shape has non-positive values. Clamping to eps={eps}")
            self.alpha = torch.clamp(self.alpha, min=eps)

        # broadcast
        self.pi, self.m, self.alpha = broadcast_all(self.pi, self.m, self.alpha)

        # compute rate: beta = alpha / m
        self.beta = self.alpha / self.m

        batch_shape = self.pi.shape
        super().__init__(batch_shape, validate_args=validate_args)

    @property
    def mean(self):
        """
        Mean of the ZIG distribution on y-space (log1p-counts):
            E[Y] = (1 - π) * m
        """
        Ey = (1.0 - self.pi.float()) * self.m.float()
        Ecounts = torch.exp(Ey) - 1.0
        return Ecounts

    @property
    def variance(self):
        """
        Variance on y-space:
            Var[Y] = (1-π) * ( Var[Gamma] + π * m^2 )
                    = (1-π) * ( m^2/alpha + π * m^2 )
        """
        pi   = self.pi.float()
        m    = self.m.float()
        a    = self.alpha.float()
        var_gamma = (m * m) / a
        VARy = (1.0 - pi) * (var_gamma + pi * m * m)
        VARcounts = torch.exp(VARy) - 1.0
        return VARcounts

    @property
    def mode(self):
        """
        Mode on y-space.

        For a discrete+continuous mixture, the point mass at 0 dominates any
        infinitesimal neighborhood; hence if π > 0, the global mode is y=0.
        If π = 0, mode is the Gamma mode:
            y_mode = (alpha - 1)/beta  if alpha > 1
                     0                 otherwise (mode at 0+)
        """
        with torch.no_grad():
            pi = self.pi.float()
            a  = self.alpha.float()
            b  = self.beta.float()
            # gamma mode when alpha > 1
            gamma_mode = torch.clamp((a - 1.0) / (b + 1e-30), min=0.0)
            # if pi > 0: mode is exactly 0
            My = torch.where(pi > 0.0, torch.zeros_like(gamma_mode), gamma_mode)
            
        return torch.exp(My) - 1.0

    def sample(self, sample_shape=torch.Size(), temperature=1.0):
        """
        Sample from ZIG and return as integer counts.

        Algorithm:
            1) Z ~ Bernoulli(π). If Z=1 → y=0 (structural zero)
            2) Else draw y ~ Gamma(alpha, beta) in log1p-space, y>0
            3) Convert back: count = round(exp(y) - 1)
        
        Args:
            sample_shape: Shape of samples to draw
            temperature: Temperature parameter to control variance (default=1.0).
                        Lower temperature reduces variance (less stochastic),
                        higher temperature increases variance (more stochastic).
                        Variance scales linearly with temperature while preserving mean.
                        - temperature=1.0: original distribution
                        - temperature=0.5: half the variance (less random)
                        - temperature=2.0: double the variance (more random)
        
        Returns:
            Integer tensor with shape: sample_shape + batch_shape
        """
        with torch.no_grad():
            shape = self._extended_shape(sample_shape)

            # Sample structural zero gate
            bern = Bernoulli(probs=self.pi.expand(shape))
            is_zero = bern.sample().to(dtype=torch.bool)

            # Apply temperature scaling to control variance while preserving mean
            # For Gamma(α, β): mean = α/β, variance = α/β²
            # Dividing both by temperature: mean = (α/T)/(β/T) = α/β (unchanged)
            #                               variance = (α/T)/(β/T)² = α*T/β² (scaled by T)
            # Lower temp → less variance (less stochastic), higher temp → more variance
            alpha_scaled = self.alpha / temperature
            beta_scaled = self.beta / temperature

            # Sample Gamma in log1p-space for positive component
            from torch.distributions import Gamma as TorchGamma
            gamma_dist = TorchGamma(concentration=alpha_scaled.expand(shape),
                                    rate=beta_scaled.expand(shape))
            y_log1p = gamma_dist.sample()  # y in log1p-count space

            # Combine: zero for structural zeros, gamma samples otherwise
            y_log1p = torch.where(is_zero, torch.zeros_like(y_log1p), y_log1p)
            
            # Convert back to count space: count = exp(y) - 1 = exp(log1p(count)) - 1
            counts = torch.exp(y_log1p) - 1.0
            counts = torch.round(counts).long()
            
        return counts

    def log_prob(self, counts):
        """
        Log probability of log1p(counts) (provided as unnormalized counts for compatibility with other dists)

        For y = 0: log p = log(π)
        For y > 0: log p = log(1-π) + log f_Gamma(y; alpha, beta)

        This is a proper hurdle: the positive component supports y>0 only.
        """
        value = torch.log1p(counts.float())
        
        if self._validate_args:
            self._validate_sample(value)

        # cast to float32 for stability in special functions
        y  = value.float()
        pi = self.pi.float()
        a  = self.alpha.float()
        b  = self.beta.float()

        eps = torch.finfo(y.dtype).eps
        log_pi          = torch.log(pi + eps)
        log_one_minus_pi = torch.log(1.0 - pi + eps)

        # mask zero vs positive (treat tiny negatives as zero)
        is_zero = (y <= 0.0)

        # gamma log-pdf: log f(y; a, b) = a*log(b) - lgamma(a) + (a-1)*log(y) - b*y
        # only valid for y > 0
        # guard log(y) with eps to keep differentiability for small positives
        y_pos   = torch.clamp(y, min=eps)
        log_pdf = a * torch.log(b + eps) - torch.lgamma(a) + (a - 1.0) * torch.log(y_pos) - b * y_pos

        logp_zero     = log_pi
        logp_positive = log_one_minus_pi + log_pdf

        return torch.where(is_zero, logp_zero, logp_positive)

    def expand(self, batch_shape, _instance=None):
        """Expand distribution to new batch shape."""
        new = self._get_checked_instance(ZIG, _instance)
        new.logit_zero = self.logit_zero.expand(batch_shape)
        new.mean_raw   = self.mean_raw.expand(batch_shape)
        new.shape_raw  = self.shape_raw.expand(batch_shape)

        new.pi    = self.pi.expand(batch_shape)
        new.m     = self.m.expand(batch_shape)
        new.alpha = self.alpha.expand(batch_shape)
        new.beta  = self.beta.expand(batch_shape)
        super(ZIG, new).__init__(batch_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new
