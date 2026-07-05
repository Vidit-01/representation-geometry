from __future__ import annotations

import torch

from representation_geometry.diagnostics import (
    available_diagnostics,
    spectrum_metrics_from_activations,
    transform_activation,
)


def test_token_rms_transform_has_unit_rms() -> None:
    x = torch.tensor([[3.0, 4.0], [1.0, 2.0]])
    transformed = transform_activation(x, "token_rms")
    rms = transformed.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-6)


def test_spectrum_metrics_from_activations_returns_core_fields() -> None:
    x = torch.randn(16, 4)
    metrics = spectrum_metrics_from_activations(x)
    assert {"d_pr", "d_pr_norm", "top1_share", "k90"}.issubset(metrics)


def test_available_diagnostics_includes_normalization_ablation() -> None:
    assert "normalization_ablation" in available_diagnostics()
