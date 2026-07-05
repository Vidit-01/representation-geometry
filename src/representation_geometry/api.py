from __future__ import annotations

import importlib.metadata
import platform
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd
import torch

from representation_geometry.diagnostics import DIAGNOSTIC_REGISTRY, available_diagnostics
from representation_geometry.hooks import (
    ResidualStatsStore,
    get_input_device,
    move_to_device,
    register_activation_hooks,
    resolve_hook_targets,
)
from representation_geometry.metrics import compute_metrics_from_stats
from representation_geometry.moe import MoERouterStats
from representation_geometry.results import AnalysisResults

ARTIFACT_SCHEMA_VERSION = "0.1"


def analyze_model(
    model_name: str | torch.nn.Module | None = None,
    dataloader: Iterable[Any] | None = None,
    *,
    model: torch.nn.Module | None = None,
    max_tokens: int | None = 100_000,
    metrics: str | Sequence[str] | None = "default",
    diagnostics: Sequence[str] | None = None,
    layers: str | Sequence[int] = "all",
    hook_point: str = "residual_input",
    save_mode: str | None = None,
    save_dir: str | None = None,
    sample_limit: int = 512,
    novelty_k: int = 32,
    device: str | torch.device | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    trust_remote_code: bool = False,
    output_router_logits: bool | str = "auto",
    run_name: str | None = None,
    tokenizer_name: str | None = None,
    dataset_name: str | None = None,
    run_metadata: Mapping[str, Any] | None = None,
) -> AnalysisResults:
    """Analyze residual-stream covariance geometry for a transformer model.

    Parameters
    ----------
    model_name:
        Either a HuggingFace model id or an already loaded ``torch.nn.Module``.
        Passing the model object here is supported to match the rough API used
        in the paper workflow.
    dataloader:
        Iterable of batches. Dict batches with ``input_ids`` are preferred.
    model:
        Explicit loaded model. If supplied, it takes precedence over
        ``model_name``.
    max_tokens:
        Maximum token budget. Full batches are processed until this budget is
        reached; the recorded metadata reports the actual observed tokens.
    metrics:
        ``"default"``, ``None``, or ``[]`` computes the default spectral metrics.
        The list form is reserved for future metric subsets.
    diagnostics:
        Optional diagnostics. Currently supports ``"normalization_ablation"``.
    layers:
        ``"all"`` or a sequence of integer block indices for residual hooks.
    hook_point:
        ``"residual_input"``, ``"residual_output"``, ``"module_input:<path>"``,
        or ``"module_output:<path>"``.
    save_mode:
        ``None``, ``"json"``, ``"csv"``, or ``"bundle"``.
    save_dir:
        Output directory for saved artifacts.
    """

    if dataloader is None:
        raise ValueError("dataloader is required; pass tokenized batches for the model.")

    metric_names = _normalize_metrics(metrics)
    diagnostic_names = set(diagnostics or [])
    unknown_diagnostics = diagnostic_names - set(available_diagnostics())
    if unknown_diagnostics:
        raise ValueError(f"Unknown diagnostics: {sorted(unknown_diagnostics)}")

    model_obj, model_id = _resolve_model(model_name, model, model_kwargs, trust_remote_code)
    model_obj.eval()

    input_device = torch.device(device) if device is not None else get_input_device(model_obj)
    if device is not None and not _has_device_map(model_obj):
        model_obj.to(input_device)

    hook_targets, hook_metadata = resolve_hook_targets(
        model_obj,
        hook_point=hook_point,
        layers=layers,
    )
    store = ResidualStatsStore(sample_limit=sample_limit)
    handles = register_activation_hooks(hook_targets, store, hook_point=hook_point)

    router_stats = _make_router_stats(model_obj, len(hook_targets), output_router_logits)
    ask_router_logits = router_stats is not None and output_router_logits is not False

    started = time.time()
    batches_seen = 0
    tokens_seen = 0

    try:
        with torch.no_grad():
            for batch in dataloader:
                if max_tokens is not None and tokens_seen >= max_tokens:
                    break
                batch_tokens = _count_tokens(batch)
                moved_batch = move_to_device(batch, input_device)
                outputs = _call_model(
                    model_obj,
                    moved_batch,
                    output_router_logits=ask_router_logits,
                )
                if router_stats is not None:
                    router_stats.update_from_outputs(outputs)
                batches_seen += 1
                tokens_seen += batch_tokens
    finally:
        for handle in handles:
            handle.remove()

    metrics_df, novelty_df, eigenvalues = compute_metrics_from_stats(
        store.stats,
        model_key=_safe_model_key(model_id),
        model_label=model_id,
        novelty_k=novelty_k,
        include_spectrum_metrics="spectrum" in metric_names or "default" in metric_names,
        include_sample_metrics="sample" in metric_names or "default" in metric_names,
        include_novelty_metrics="novelty" in metric_names or "default" in metric_names,
    )

    router_df = router_stats.to_frame() if router_stats is not None else pd.DataFrame()
    diagnostic_tables: dict[str, pd.DataFrame] = {}
    for diagnostic_name in sorted(diagnostic_names):
        diagnostic_tables[diagnostic_name] = DIAGNOSTIC_REGISTRY[diagnostic_name](
            store.stats,
            model_key=_safe_model_key(model_id),
            model_label=model_id,
        )

    runtime_sec = time.time() - started
    metadata = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_id": model_id,
        "model_class": type(model_obj).__name__,
        "max_tokens": max_tokens,
        "tokens_observed": int(tokens_seen),
        "batches_observed": int(batches_seen),
        "num_blocks": hook_metadata.get("num_blocks"),
        "layers": hook_metadata.get("layers"),
        "hook_point": hook_point,
        "hook_targets": hook_metadata.get("hook_targets", []),
        "sample_limit": sample_limit,
        "novelty_k": novelty_k,
        "metrics": sorted(metric_names),
        "diagnostics": sorted(diagnostic_names),
        "input_device": str(input_device),
        "runtime_sec": runtime_sec,
        "save_mode": save_mode,
        "run_name": run_name,
        "tokenizer": tokenizer_name,
        "dataset": dataset_name,
        "model_config": _model_config_summary(model_obj),
        "software": _software_versions(),
    }
    if run_metadata:
        metadata["run_metadata"] = dict(run_metadata)

    results = AnalysisResults(
        metrics=metrics_df,
        novelty=novelty_df,
        router=router_df,
        diagnostics=diagnostic_tables,
        eigenvalues=eigenvalues,
        metadata=metadata,
    )

    if save_mode is not None:
        results.save(save_dir=save_dir, save_mode=save_mode)

    return results


def _normalize_metrics(metrics: str | Sequence[str] | None) -> set[str]:
    if metrics is None or metrics == "default" or metrics == []:
        return {"default", "spectrum", "novelty", "sample"}
    if isinstance(metrics, str):
        return {metrics}
    metric_names = set(metrics)
    unknown = metric_names - {"default", "spectrum", "novelty", "sample", "router"}
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}")
    return metric_names or {"default", "spectrum", "novelty", "sample"}


def _resolve_model(
    model_name: str | torch.nn.Module | None,
    model: torch.nn.Module | None,
    model_kwargs: Mapping[str, Any] | None,
    trust_remote_code: bool,
) -> tuple[torch.nn.Module, str]:
    if model is not None:
        return model, str(model_name or _infer_model_id(model))
    if isinstance(model_name, torch.nn.Module):
        return model_name, _infer_model_id(model_name)
    if isinstance(model_name, str):
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise ImportError(
                "Install HuggingFace support with: python -m pip install -e '.[hf]'"
            ) from exc
        kwargs = {"trust_remote_code": trust_remote_code}
        kwargs.update(dict(model_kwargs or {}))
        loaded = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        return loaded, model_name
    raise ValueError(
        "Pass either model_name=<hf id>, model_name=<model object>, or model=<model object>."
    )


def _has_device_map(model: torch.nn.Module) -> bool:
    return hasattr(model, "hf_device_map") and bool(model.hf_device_map)


def _make_router_stats(
    model: torch.nn.Module,
    num_layers: int,
    output_router_logits: bool | str,
) -> MoERouterStats | None:
    if output_router_logits is False:
        return None
    config = getattr(model, "config", None)
    if config is None:
        return None
    num_experts = getattr(config, "num_local_experts", getattr(config, "num_experts", None))
    if num_experts is None:
        return None
    top_k = int(getattr(config, "num_experts_per_tok", 2))
    return MoERouterStats(num_layers=num_layers, num_experts=int(num_experts), top_k=top_k)


def _call_model(model: torch.nn.Module, batch: Any, *, output_router_logits: bool) -> Any:
    extra = {"use_cache": False}
    if output_router_logits:
        extra["output_router_logits"] = True

    if isinstance(batch, Mapping):
        try:
            return model(**batch, **extra)
        except TypeError:
            try:
                return model(**batch, use_cache=False)
            except TypeError:
                return model(**batch)

    if isinstance(batch, tuple):
        try:
            return model(*batch, **extra)
        except TypeError:
            return model(*batch)

    if isinstance(batch, list):
        try:
            return model(*batch, **extra)
        except TypeError:
            return model(*batch)

    try:
        return model(batch, **extra)
    except TypeError:
        return model(batch)


def _count_tokens(batch: Any) -> int:
    if isinstance(batch, Mapping):
        input_ids = batch.get("input_ids")
        if isinstance(input_ids, torch.Tensor):
            return int(input_ids.numel())
        for value in batch.values():
            if isinstance(value, torch.Tensor):
                return int(value.shape[0])
        return 0
    if isinstance(batch, torch.Tensor):
        return int(batch.numel()) if batch.ndim <= 2 else int(batch.shape[0] * batch.shape[1])
    if isinstance(batch, (tuple, list)):
        for value in batch:
            if isinstance(value, torch.Tensor):
                if value.ndim <= 2:
                    return int(value.numel())
                return int(value.shape[0] * value.shape[1])
    return 0


def _safe_model_key(model_id: str) -> str:
    return (
        model_id.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .lower()
    )


def _infer_model_id(model: torch.nn.Module) -> str:
    name_or_path = getattr(model, "name_or_path", None)
    if name_or_path:
        return str(name_or_path)
    config = getattr(model, "config", None)
    config_name = getattr(config, "_name_or_path", None)
    if config_name:
        return str(config_name)
    return type(model).__name__


def _model_config_summary(model: torch.nn.Module) -> dict[str, Any]:
    config = getattr(model, "config", None)
    if config is None:
        return {}

    fields = [
        "model_type",
        "architectures",
        "hidden_size",
        "n_embd",
        "num_hidden_layers",
        "n_layer",
        "num_attention_heads",
        "n_head",
        "intermediate_size",
        "vocab_size",
    ]
    summary: dict[str, Any] = {}
    for field in fields:
        value = getattr(config, field, None)
        if value is not None:
            summary[field] = value
    return summary


def _software_versions() -> dict[str, str | None]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "pandas": pd.__version__,
        "representation_geometry": _distribution_version("representation-geometry"),
        "transformers": _distribution_version("transformers"),
    }


def _distribution_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None
