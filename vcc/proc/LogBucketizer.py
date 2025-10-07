import torch

class LogBucketizer:
    """
    Bucketize nonnegative counts with:
      - Bucket 0: values < 1 (typically zeros).
      - Buckets 1..(n_buckets-1): partition [1, max_count] in equal log-space.

    After encode(), decode() maps bucket ids back to the arithmetic mean of the
    corresponding bucket interval (bucket 0 decodes to 0.0).
    """
    def __init__(self, n_buckets: int, max_count: float):
        if n_buckets < 2:
            raise ValueError("n_buckets must be >= 2 (one zero-bucket plus >=1 positive bucket).")
        self.n_buckets = n_buckets
        self.edges = None  # log-space edges for positive buckets, length = (n_buckets-1)+1
        self._build_edges(max_count, torch.float32)


    def _build_edges(self, max_count: float, dtype):
        """
        Build P+1 edges e[0..P] spanning [1, max_count] in log-space, where
        P = n_buckets - 1. Buckets are:
          0: x < e[1]
          k: e[k] <= x <= e[k+1] for k in 1..P-1 (right-inclusive)
          P: e[P] is the top edge for the last bucket
        """
        P = self.n_buckets - 1
        if max_count < 1.0:
            # No positive support; create degenerate edges at 1.0 (encode will still work: all -> 0).
            self.edges = torch.ones(P + 1, dtype=dtype)
            return

        max_t = torch.tensor(max_count, dtype=dtype)
        # P+1 edges from 1 to max_count inclusive in log-space
        self.edges = torch.exp(torch.linspace(0.0, torch.log(max_t), steps=P + 1, dtype=dtype))
        self.edges[0] = 1

    def encode(self, counts: torch.Tensor) -> torch.Tensor:
        """
        Args:
            counts: torch.Tensor (any shape), nonnegative counts (int/float)
        Returns:
            torch.LongTensor of bucket indices with same shape as counts.
        """
        if counts.numel() == 0:
            return counts.new_empty(counts.shape, dtype=torch.long)

        x = counts.to(dtype=torch.float32).clamp_min_(0)

        # Use boundaries = edges[1:] with right=True so last bucket has nonzero width
        boundaries = self.edges[1:]  # length = P
        buckets = torch.bucketize(x, boundaries, right=True).to(torch.long)
        return buckets

    def decode(self, bucket_indices: torch.Tensor) -> torch.Tensor:
        """
        Map bucket indices back to a representative value:
          - bucket 0 -> 0.0
          - bucket k>=1 -> arithmetic mean of [edges[k-1], edges[k]]

        Args:
            bucket_indices: torch.LongTensor of bucket ids (same coding as encode()).
        Returns:
            torch.Tensor of decoded values (float32) with same shape as bucket_indices.
        """
        if self.edges is None:
            raise RuntimeError("LogBucketizer must be run with encode() before decode(), "
                               "so edges are known for this data.")

        P = self.n_buckets - 1
        if bucket_indices.dtype != torch.long:
            b = bucket_indices.to(torch.long)
        else:
            b = bucket_indices

        # Precompute representatives for all buckets
        reps = torch.zeros(self.n_buckets, device=b.device, dtype=torch.float32)
        if P >= 1:
            lows = self.edges[:-1].to(torch.float32)   # e[0..P-1]
            highs = self.edges[1:].to(torch.float32)   # e[1..P]
            reps[1:] = (lows + highs) / 2.0

        return reps[b]
