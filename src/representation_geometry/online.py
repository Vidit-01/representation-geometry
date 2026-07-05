from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RunningCovariance:
    """Streaming mean and covariance accumulator.

    The update rule is the parallel form of Welford's algorithm. It stores only
    the count, mean, covariance numerator, and an optional small activation
    sample used for smoke checks and secondary sample-SVD diagnostics.
    """

    dim: int
    dtype: torch.dtype = torch.float32
    sample_limit: int = 512

    def __post_init__(self) -> None:
        self.n = 0
        self.mean = torch.zeros(self.dim, dtype=self.dtype, device="cpu")
        self.m2 = torch.zeros((self.dim, self.dim), dtype=self.dtype, device="cpu")
        self._sample_chunks: list[torch.Tensor] = []
        self._sample_n = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1, self.dim).to(device="cpu", dtype=self.dtype)
        if x.numel() == 0:
            return

        if self._sample_n < self.sample_limit:
            take = min(self.sample_limit - self._sample_n, x.shape[0])
            self._sample_chunks.append(x[:take].clone())
            self._sample_n += take

        batch_n = int(x.shape[0])
        batch_mean = x.mean(dim=0)
        centered = x - batch_mean
        batch_m2 = centered.T @ centered

        if self.n == 0:
            self.n = batch_n
            self.mean = batch_mean
            self.m2 = batch_m2
            return

        total_n = self.n + batch_n
        delta = batch_mean - self.mean
        correction = torch.outer(delta, delta) * (self.n * batch_n / total_n)
        self.m2 = self.m2 + batch_m2 + correction
        self.mean = self.mean + delta * (batch_n / total_n)
        self.n = total_n

    def covariance(self) -> torch.Tensor:
        if self.n < 2:
            raise ValueError("Need at least two observations for covariance.")
        return self.m2 / (self.n - 1)

    def sample(self) -> torch.Tensor:
        if not self._sample_chunks:
            return torch.empty((0, self.dim), dtype=self.dtype)
        return torch.cat(self._sample_chunks, dim=0)
