from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from representation_geometry.online import RunningCovariance


def metric_from_eigenvalues(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = np.maximum(values, 0.0)
    values = np.sort(values)[::-1]
    total = float(values.sum())
    dim = int(len(values))
    if total <= 0.0 or dim == 0:
        return {
            "d_pr": math.nan,
            "d_pr_norm": math.nan,
            "d_entropy": math.nan,
            "d_entropy_norm": math.nan,
            "stable_rank": math.nan,
            "top1_share": math.nan,
            "top10_share": math.nan,
            "top32_share": math.nan,
            "k90": -1,
            "k95": -1,
            "log_spectrum_slope_10_200": math.nan,
        }

    probabilities = values / total
    d_pr = (total**2) / float(np.square(values).sum())
    nonzero = probabilities[probabilities > 0]
    d_entropy = float(np.exp(-(nonzero * np.log(nonzero)).sum()))
    cumulative = np.cumsum(probabilities)

    out: dict[str, float | int] = {
        "d_pr": float(d_pr),
        "d_pr_norm": float(d_pr / dim),
        "d_entropy": d_entropy,
        "d_entropy_norm": float(d_entropy / dim),
        "stable_rank": float(total / values[0]) if values[0] > 0 else math.nan,
        "top1_share": float(probabilities[:1].sum()),
        "top10_share": float(probabilities[:10].sum()),
        "top32_share": float(probabilities[:32].sum()),
        "k90": int(np.searchsorted(cumulative, 0.90) + 1),
        "k95": int(np.searchsorted(cumulative, 0.95) + 1),
    }

    lo, hi = 10, min(200, dim)
    if hi > lo + 5:
        ranks = np.arange(lo, hi)
        y = np.log(values[lo:hi] + 1e-30)
        out["log_spectrum_slope_10_200"] = float(np.polyfit(ranks, y, deg=1)[0])
    else:
        out["log_spectrum_slope_10_200"] = math.nan
    return out


def compute_metrics_from_stats(
    stats: dict[int, RunningCovariance],
    *,
    model_key: str,
    model_label: str,
    novelty_k: int = 32,
    include_spectrum_metrics: bool = True,
    include_sample_metrics: bool = True,
    include_novelty_metrics: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    metric_rows: list[dict[str, Any]] = []
    top_vectors: dict[int, np.ndarray] = {}
    samples: dict[int, torch.Tensor] = {}
    eigenvalues: dict[str, np.ndarray] = {}

    layer_ids = sorted(stats)
    num_layers = len(layer_ids)

    for layer_idx in layer_ids:
        stat = stats[layer_idx]
        covariance = stat.covariance()
        values, vectors = torch.linalg.eigh(covariance)
        values = torch.flip(values, dims=[0]).clamp_min(0).cpu().numpy()
        vectors = torch.flip(vectors, dims=[1])
        top_k = min(novelty_k, vectors.shape[1])
        top_vectors[layer_idx] = vectors[:, :top_k].cpu().numpy().astype(np.float32)
        eigenvalues[f"layer_{layer_idx:02d}"] = values.astype(np.float32)

        row: dict[str, Any] = {
            "model_key": model_key,
            "model_label": model_label,
            "layer": layer_idx,
            "num_layers": num_layers,
            "layer_norm_depth": layer_idx / max(max(layer_ids), 1),
            "tokens_observed": int(stat.n),
            "hidden_dim": int(stat.dim),
        }
        if include_spectrum_metrics:
            row.update(metric_from_eigenvalues(values))

        sample = stat.sample()
        samples[layer_idx] = sample
        if include_sample_metrics:
            row.update(sample_svd_metrics(sample))
        metric_rows.append(row)

    novelty_rows: list[dict[str, Any]] = []
    if include_novelty_metrics:
        for left, right in zip(layer_ids, layer_ids[1:], strict=False):
            novelty_k_used = min(
                novelty_k,
                top_vectors[left].shape[1],
                top_vectors[right].shape[1],
            )
            novelty_rows.append(
                {
                    "model_key": model_key,
                    "model_label": model_label,
                    "layer": left,
                    "transition": f"{left}->{right}",
                    "novelty_k": novelty_k_used,
                    "feature_subspace_novelty": subspace_novelty(
                        top_vectors[left],
                        top_vectors[right],
                    ),
                    "linear_cka": linear_cka(samples[left], samples[right]),
                    "layer_cosine_sim": layer_cosine_sim(samples[left], samples[right]),
                }
            )

    return pd.DataFrame(metric_rows), pd.DataFrame(novelty_rows), eigenvalues


def sample_svd_metrics(
    x: torch.Tensor,
    topk_components: tuple[int, ...] = (4, 8, 16, 32),
) -> dict[str, float]:
    if x.shape[0] < 2:
        return _empty_sample_metrics(topk_components)

    x = x.float()
    x_centered = x - x.mean(dim=0, keepdim=True)
    _, singular_values, _ = torch.linalg.svd(x_centered, full_matrices=False)
    singular_values = singular_values[singular_values > 1e-10]
    if len(singular_values) == 0:
        return _empty_sample_metrics(topk_components)

    weights = singular_values / singular_values.sum()
    squared = singular_values**2
    total_squared = float(squared.sum().item())
    spectral_squared = float(squared[0].item())
    denominator = float((squared**2).sum().item())

    x_norm = F.normalize(x, dim=-1)
    sim = x_norm @ x_norm.T
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
    sim_values = sim[mask]

    out = {
        "sv_effective_rank": float(torch.exp(-(weights * torch.log(weights)).sum()).item()),
        "sv_stable_rank": total_squared / spectral_squared if spectral_squared > 0 else math.nan,
        "sv_participation_ratio": (total_squared**2) / denominator if denominator > 0 else math.nan,
        "cos_sim_mean": float(sim_values.mean().item()),
        "cos_sim_std": float(sim_values.std().item()),
    }

    for k in topk_components:
        out[f"ve_{k}"] = float(squared[: min(k, len(squared))].sum().item() / total_squared)
    return out


def _empty_sample_metrics(topk_components: tuple[int, ...]) -> dict[str, float]:
    out = {
        "sv_effective_rank": math.nan,
        "sv_stable_rank": math.nan,
        "sv_participation_ratio": math.nan,
        "cos_sim_mean": math.nan,
        "cos_sim_std": math.nan,
    }
    for k in topk_components:
        out[f"ve_{k}"] = math.nan
    return out


def subspace_novelty(left: np.ndarray, right: np.ndarray) -> float:
    k = min(left.shape[1], right.shape[1])
    if k == 0:
        return math.nan
    singular_values = np.linalg.svd(left[:, :k].T @ right[:, :k], compute_uv=False)
    singular_values = np.clip(singular_values, -1.0, 1.0)
    return float(np.mean(np.sqrt(np.maximum(0.0, 1.0 - singular_values**2))))


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    n = min(x.shape[0], y.shape[0])
    if n < 2:
        return math.nan
    x = x[:n].float()
    y = y[:n].float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    numerator = (x.T @ y).pow(2).sum()
    denominator = torch.sqrt((x.T @ x).pow(2).sum() * (y.T @ y).pow(2).sum())
    return float((numerator / denominator).item()) if denominator > 0 else math.nan


def layer_cosine_sim(x: torch.Tensor, y: torch.Tensor) -> float:
    n = min(x.shape[0], y.shape[0])
    if n < 1:
        return math.nan
    x = F.normalize(x[:n].float(), dim=-1)
    y = F.normalize(y[:n].float(), dim=-1)
    return float((x * y).sum(dim=-1).mean().item())
