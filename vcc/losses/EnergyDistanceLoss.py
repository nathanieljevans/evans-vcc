import torch
import torch.nn as nn
import torch.nn.functional as F

class EnergyDistanceLoss(nn.Module):
    """
    Energy Distance (ED^2) between two sets in R^{N*K}:
      X = softmax(logits) flattened to (B, N*K)
      Y = one-hot(targets) flattened to (B, N*K), with optional label smoothing.

    Shapes:
      logits:  (B, N, K) float
      targets: (B, N, 1) int in [0, K-1]

    Returns:
      scalar ED^2 (mean reduction), unbiased U-statistic.
    """
    def __init__(self, label_smoothing: float = 0.0, p: float = 2.0):
        super().__init__()
        assert 0.0 <= label_smoothing < 1.0
        self.label_smoothing = label_smoothing
        self.p = p  # Lp metric for cdist (ED is typically p=2)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        assert logits.ndim == 3, "logits must have shape (B, N, K)"
        assert targets.ndim in [2,3], "targets must have shape (B, N) or (B, N, 1)" 
        
        if targets.ndim == 2: 
            targets = targets.unsqueeze(-1) 

        B, N, K = logits.shape
        device, dtype = logits.device, logits.dtype

        # X: predicted probabilities as features -> (B, N*K)
        P = logits.softmax(dim=-1).reshape(B, N * K)

        # Y: one-hot (optionally smoothed) targets as features -> (B, N*K)
        y = targets.squeeze(-1).clamp(0, K - 1).long()   # (B, N)
        Q = F.one_hot(y, num_classes=K).to(dtype).reshape(B, N * K)
        if self.label_smoothing > 0.0:
            Q = (1.0 - self.label_smoothing) * Q + (self.label_smoothing / K)

        # All-pairs distances
        d_xy = torch.cdist(P, Q, p=self.p)    # (B, B)
        d_xx = torch.cdist(P, P, p=self.p)    # (B, B)
        d_yy = torch.cdist(Q, Q, p=self.p)    # (B, B)

        # Unbiased U-statistic (exclude diagonals for XX, YY)
        offdiag = ~torch.eye(B, dtype=torch.bool, device=device)
        mean_xy = d_xy.mean()                                    # (1)
        mean_xx = d_xx[offdiag].mean() if B > 1 else d_xx.mean() # guard B=1
        mean_yy = d_yy[offdiag].mean() if B > 1 else d_yy.mean()

        ed2 = 2.0 * mean_xy - mean_xx - mean_yy
        return ed2
