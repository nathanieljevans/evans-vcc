
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F

class GMMClassifier(nn.Module):
    def __init__(self, input_dim, n_classes, n_components=3, tied_cov=False,
                 x_mean=None, x_std=None):
        """
        input_dim: D
        n_classes: C
        n_components: K mixture components per class
        tied_cov: if True, one shared diagonal covariance across all (class, component)
        x_mean/x_std: optional tensors to standardize inputs (still 'native space', just scaled)
        """
        super().__init__()
        self.D = input_dim
        self.C = n_classes
        self.K = n_components
        self.tied_cov = tied_cov

        # Mixture params per class/component
        self.logits_pi = nn.Parameter(torch.zeros(self.C, self.K))                  # mixture weights (logits)
        self.mu = nn.Parameter(0.1 * torch.randn(self.C, self.K, self.D))          # means

        if tied_cov:
            self.log_sigma = nn.Parameter(torch.zeros(self.D))                      # shared diag
        else:
            self.log_sigma = nn.Parameter(torch.zeros(self.C, self.K, self.D))      # diag per (c,k)

        # Learnable class prior (logits). Start uniform.
        self.class_prior_logits = nn.Parameter(torch.zeros(self.C))

        # Optional standardization (registered as buffers so they move with .to(device))
        if x_mean is not None and x_std is not None:
            self.register_buffer("x_mean", x_mean.clone().view(1, self.D))
            self.register_buffer("x_std",  x_std.clone().view(1, self.D))
        else:
            self.x_mean = None
            self.x_std  = None

    @staticmethod
    def _log_diag_gaussian(x, mu, log_sigma):
        """
        x: [B, 1, 1, D]
        mu: [1, C, K, D]
        log_sigma: [1, C, K, D] or [1,1,1,D] if tied
        returns: [B, C, K] elementwise log N(x; mu, diag(sigma^2))
        """
        inv_var = torch.exp(-2.0 * log_sigma)
        quad = -0.5 * torch.sum((x - mu) ** 2 * inv_var, dim=-1)                   # [B,C,K]
        const = -0.5 * x.shape[-1] * torch.log(torch.tensor(2.0 * torch.pi, device=x.device))
        log_det = - torch.sum(log_sigma, dim=-1)                                   # [C,K] or [1,1]
        return quad + const + log_det

    def class_scores(self, x):
        """
        Returns unnormalized class scores s_y(x) (aka 'logits' for CE):
        s_y(x) = logsumexp_k [ log pi_{y,k} + log N(x; mu_{y,k}, Sigma_{y,k}) ] + log p(y)
        Shape: [B, C]
        """
        if (self.x_mean is not None) and (self.x_std is not None):
            x = (x - self.x_mean) / (self.x_std + 1e-8)

        B, D = x.shape
        x = x[:, None, None, :]                             # [B,1,1,D]
        mu = self.mu[None, :, :, :]                         # [1,C,K,D]
        if self.tied_cov:
            log_sigma = self.log_sigma[None, None, None, :] # [1,1,1,D]
        else:
            log_sigma = self.log_sigma[None, :, :, :]       # [1,C,K,D]

        log_comp = self._log_diag_gaussian(x, mu, log_sigma)         # [B,C,K]
        log_pi = F.log_softmax(self.logits_pi, dim=-1)[None, :, :]   # [1,C,K]
        log_mix = torch.logsumexp(log_pi + log_comp, dim=-1)         # [B,C]
        log_p_y = F.log_softmax(self.class_prior_logits, dim=-1)     # [C]
        scores = log_mix + log_p_y[None, :]                           # [B,C]
        return scores

    def forward(self, x, return_log_probs=False):
        """
        If return_log_probs=False (default): returns class logits (unnormalized scores) -> use CrossEntropyLoss
        If True: returns log posterior p(y|x) -> use NLLLoss
        """
        scores = self.class_scores(x)  # [B,C]
        if not return_log_probs:
            return scores
        # Convert scores to log posteriors via log-softmax
        return scores - torch.logsumexp(scores, dim=-1, keepdim=True)