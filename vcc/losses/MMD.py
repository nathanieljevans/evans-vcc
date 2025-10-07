import torch
import torch.nn as nn
import torch.nn.functional as F

class MMDLoss(nn.Module):
    """
    MMD^2 (RBF kernel) loss between predicted (logits) and empirical
    per-gene count distributions.

    Args:
        sigma (float): RBF bandwidth in bin units.
        dirichlet_alpha (float): Add-alpha smoothing for empirical histograms.
        label_smoothing (float): Amount of uniform label smoothing [0,1).
        eps (float): Numerical stability constant.
    """

    def __init__(
        self,
        sigma: float = 2.0,
        dirichlet_alpha: float = 0.5,
        label_smoothing: float = 0.0,
        eps: float = 1e-8
    ):
        super().__init__()
        self.sigma = sigma
        self.dirichlet_alpha = dirichlet_alpha
        self.label_smoothing = label_smoothing
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, N, K) float tensor of model outputs (pre-softmax).
            targets: (B, N, 1) int tensor of count indices in [0, K-1].

        Returns:
            Scalar tensor: mean MMD^2 over genes.
        """
        assert logits.ndim == 3, "logits must have shape (B, N, K)"
        assert targets.ndim in [2,3], "targets must have shape (B, N) or (B, N, 1)" 
        
        if targets.ndim == 2: 
            targets = targets.unsqueeze(-1) 

        B, N, K = logits.shape
        device, dtype = logits.device, logits.dtype

        # 1. Predicted population histogram per gene (mixture of cell-level distributions)
        probs = F.softmax(logits, dim=-1)   # (B, N, K)
        P_hat = probs.mean(dim=0)           # (N, K)

        # 2. Empirical histogram per gene
        y = targets.squeeze(-1).clamp(min=0, max=K - 1).to(torch.long)  # (B, N)
        oh = F.one_hot(y, num_classes=K).to(dtype)                      # (B, N, K)
        Q_counts = oh.sum(dim=0)                                        # (N, K)
        Q_hat = (Q_counts + self.dirichlet_alpha) / \
                (Q_counts.sum(dim=-1, keepdim=True) + self.dirichlet_alpha * K)

        # 3. Optional label smoothing
        if self.label_smoothing > 0.0:
            Q_hat = (1.0 - self.label_smoothing) * Q_hat + (self.label_smoothing / K)

        # 4. Build RBF kernel on discrete bins {0..K-1}
        idx = torch.arange(K, device=device, dtype=dtype)
        d2 = (idx[:, None] - idx[None, :]).pow(2)
        Kmat = torch.exp(-d2 / (2.0 * (self.sigma ** 2) + self.eps))    # (K, K)

        # 5. MMD^2 computation per gene
        PK = P_hat @ Kmat
        QK = Q_hat @ Kmat
        mmd2 = (PK * P_hat).sum(-1) - 2.0 * (PK * Q_hat).sum(-1) + (QK * Q_hat).sum(-1)  # (N,)

        return mmd2.mean()
