from __future__ import annotations

from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F

from representation_geometry.metrics import metric_from_eigenvalues
from representation_geometry.online import RunningCovariance

DiagnosticFn = Any


def transform_activation(x: torch.Tensor, variant: str) -> torch.Tensor:
    x = x.float()
    if variant == "raw":
        return x
    if variant == "token_l2":
        return F.normalize(x, dim=-1)
    if variant == "token_rms":
        rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
        return x / rms
    if variant == "feature_standardized":
        return (x - x.mean(dim=0, keepdim=True)) / x.std(dim=0, keepdim=True).clamp(min=1e-12)
    raise ValueError(f"Unknown activation transform: {variant}")


def spectrum_metrics_from_activations(x: torch.Tensor) -> dict[str, Any]:
    if x.shape[0] < 2:
        return {}
    x = x.float()
    x = x - x.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(x)
    eigen_like = (singular_values**2).clamp_min(0).cpu().numpy()
    return metric_from_eigenvalues(eigen_like)


def normalization_ablation_metrics(
    stats: dict[int, RunningCovariance],
    *,
    model_key: str,
    model_label: str,
    variants: tuple[str, ...] = ("raw", "token_l2", "token_rms", "feature_standardized"),
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for layer_idx, stat in sorted(stats.items()):
        sample = stat.sample()
        if sample.numel() == 0:
            continue
        for variant in variants:
            transformed = transform_activation(sample, variant)
            row = spectrum_metrics_from_activations(transformed)
            if not row:
                continue
            row.update(
                {
                    "model_key": model_key,
                    "model_label": model_label,
                    "layer": layer_idx,
                    "variant": variant,
                    "tokens": int(sample.shape[0]),
                    "hidden_dim": int(sample.shape[1]),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


DIAGNOSTIC_REGISTRY: dict[str, DiagnosticFn] = {
    "normalization_ablation": normalization_ablation_metrics,
}


def available_diagnostics() -> tuple[str, ...]:
    return tuple(sorted(DIAGNOSTIC_REGISTRY))
