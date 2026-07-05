from __future__ import annotations

import torch

from representation_geometry import RunningCovariance


def test_running_covariance_matches_direct_covariance() -> None:
    x = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [2.0, 1.0, 0.0],
            [3.0, 5.0, 1.0],
            [4.0, 0.0, 2.0],
        ]
    )
    stat = RunningCovariance(dim=3)
    stat.update(x[:2])
    stat.update(x[2:])

    centered = x - x.mean(dim=0, keepdim=True)
    expected = centered.T @ centered / (x.shape[0] - 1)

    assert stat.n == 4
    assert torch.allclose(stat.mean, x.mean(dim=0), atol=1e-6)
    assert torch.allclose(stat.covariance(), expected, atol=1e-6)


def test_sample_limit_is_respected() -> None:
    stat = RunningCovariance(dim=2, sample_limit=3)
    stat.update(torch.randn(10, 2))
    assert stat.sample().shape == (3, 2)
