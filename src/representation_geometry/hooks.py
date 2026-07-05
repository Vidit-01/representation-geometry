from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from representation_geometry.online import RunningCovariance


class ResidualStatsStore:
    """Lazy per-layer streaming covariance store."""

    def __init__(self, *, sample_limit: int = 512, dtype: torch.dtype = torch.float32):
        self.sample_limit = sample_limit
        self.dtype = dtype
        self.stats: dict[int, RunningCovariance] = {}

    @torch.no_grad()
    def update(self, layer_idx: int, value: Any) -> None:
        tensor = first_tensor(value)
        if tensor is None or tensor.ndim < 2:
            return
        dim = int(tensor.shape[-1])
        stat = self.stats.get(layer_idx)
        if stat is None:
            stat = RunningCovariance(dim=dim, dtype=self.dtype, sample_limit=self.sample_limit)
            self.stats[layer_idx] = stat
        stat.update(tensor)


@dataclass(frozen=True)
class HookTarget:
    layer: int
    module: torch.nn.Module
    name: str


def resolve_hook_targets(
    model: torch.nn.Module,
    *,
    hook_point: str,
    layers: str | Sequence[int],
) -> tuple[list[HookTarget], dict[str, Any]]:
    """Resolve a public hook-point string into concrete PyTorch modules."""

    if hook_point in {"residual_input", "residual_output"}:
        blocks = get_transformer_blocks(model)
        layer_ids = parse_layers(layers, len(blocks))
        targets = [
            HookTarget(layer=layer_idx, module=blocks[layer_idx], name=f"block_{layer_idx}")
            for layer_idx in layer_ids
        ]
        return targets, {
            "num_blocks": len(blocks),
            "layers": layer_ids,
            "hook_targets": [target.name for target in targets],
        }

    module_prefixes = {
        "module_input:": "input",
        "module_output:": "output",
    }
    for prefix, capture in module_prefixes.items():
        if hook_point.startswith(prefix):
            if layers != "all":
                raise ValueError(
                    "layers is only supported with residual_input and residual_output hooks."
                )
            module_name = hook_point.removeprefix(prefix)
            if not module_name:
                raise ValueError(f"Expected a module path after {prefix!r}.")
            modules = dict(model.named_modules())
            if module_name not in modules:
                available = ", ".join(name for name in modules if name) or "<root only>"
                raise ValueError(
                    f"Unknown module path {module_name!r}. "
                    f"Available modules include: {available}"
                )
            target = HookTarget(layer=0, module=modules[module_name], name=module_name)
            return [target], {
                "num_blocks": None,
                "layers": [0],
                "hook_targets": [module_name],
                "module_capture": capture,
            }

    raise ValueError(
        "hook_point must be one of 'residual_input', 'residual_output', "
        "'module_input:<module_path>', or 'module_output:<module_path>'."
    )


def register_activation_hooks(
    targets: Sequence[HookTarget],
    store: ResidualStatsStore,
    *,
    hook_point: str,
) -> list[torch.utils.hooks.RemovableHandle]:
    capture_input = hook_point == "residual_input" or hook_point.startswith("module_input:")
    handles: list[torch.utils.hooks.RemovableHandle] = []

    for target in targets:
        if capture_input:
            handles.append(
                target.module.register_forward_pre_hook(_make_input_hook(target.layer, store))
            )
        else:
            handles.append(
                target.module.register_forward_hook(_make_output_hook(target.layer, store))
            )
    return handles


def register_residual_input_hooks(
    blocks: Sequence[torch.nn.Module],
    layers: Sequence[int],
    store: ResidualStatsStore,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Backward-compatible wrapper for the original residual-input collector."""

    targets = [
        HookTarget(layer=idx, module=block, name=f"block_{idx}")
        for idx, block in enumerate(blocks)
        if idx in set(layers)
    ]
    return register_activation_hooks(targets, store, hook_point="residual_input")


def _make_input_hook(layer_idx: int, store: ResidualStatsStore):
    def hook(module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
        if inputs:
            store.update(layer_idx, inputs[0])

    return hook


def _make_output_hook(layer_idx: int, store: ResidualStatsStore):
    def hook(module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        store.update(layer_idx, output)

    return hook


def get_transformer_blocks(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Locate common transformer block containers."""

    candidates = [
        ("transformer", "h"),
        ("model", "layers"),
        ("gpt_neox", "layers"),
        ("decoder", "layers"),
    ]
    for parent_name, child_name in candidates:
        parent = getattr(model, parent_name, None)
        if parent is not None and hasattr(parent, child_name):
            return list(getattr(parent, child_name))

    for attr in ["layers", "blocks", "h"]:
        value = getattr(model, attr, None)
        if value is not None:
            return list(value)

    raise ValueError(
        f"Could not locate transformer blocks for {type(model).__name__}. "
        "Pass a model with .transformer.h, .model.layers, .gpt_neox.layers, .layers, or .blocks."
    )


def get_input_device(model: torch.nn.Module) -> torch.device:
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_layers(layers: str | Sequence[int], num_blocks: int) -> list[int]:
    if layers == "all":
        return list(range(num_blocks))
    if isinstance(layers, str):
        return [int(part.strip()) for part in layers.split(",") if part.strip()]
    out = [int(layer) for layer in layers]
    invalid = [layer for layer in out if layer < 0 or layer >= num_blocks]
    if invalid:
        raise ValueError(f"Layer indices out of range for {num_blocks} blocks: {invalid}")
    return out


def first_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, Mapping):
        for item in value.values():
            tensor = first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(value, (tuple, list)):
        for item in value:
            tensor = first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    return value
