from __future__ import annotations

import numpy as np

from representation_geometry import metric_from_eigenvalues, subspace_novelty


def test_metric_from_eigenvalues() -> None:
    metrics = metric_from_eigenvalues(np.array([2.0, 1.0, 1.0]))
    assert metrics["top1_share"] == 0.5
    assert metrics["top10_share"] == 1.0
    assert metrics["k90"] == 3
    assert abs(metrics["d_pr"] - (16.0 / 6.0)) < 1e-8


def test_subspace_novelty_identity_and_orthogonal() -> None:
    eye = np.eye(3, dtype=np.float32)
    assert subspace_novelty(eye[:, :2], eye[:, :2]) < 1e-6
    assert subspace_novelty(eye[:, :1], eye[:, 1:2]) > 0.999
