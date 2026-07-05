from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch


class MoERouterStats:
    def __init__(self, *, num_layers: int, num_experts: int, top_k: int = 2):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.top_k = top_k
        self.counts = np.zeros((num_layers, num_experts), dtype=np.int64)
        self.total = np.zeros(num_layers, dtype=np.int64)

    def update_from_outputs(self, outputs: Any) -> None:
        router_logits = getattr(outputs, "router_logits", None)
        self.update_from_router_logits(router_logits)

    def update_from_router_logits(self, router_logits: Any) -> None:
        if router_logits is None:
            return
        if isinstance(router_logits, torch.Tensor):
            router_logits = [router_logits]
        for layer_idx, logits in enumerate(router_logits):
            if layer_idx >= self.num_layers:
                break
            logits = logits.detach().float().reshape(-1, logits.shape[-1]).cpu()
            k = min(self.top_k, logits.shape[-1])
            experts = torch.topk(logits, k=k, dim=-1).indices.numpy().reshape(-1)
            counts = np.bincount(experts, minlength=self.num_experts)[: self.num_experts]
            self.counts[layer_idx] += counts
            self.total[layer_idx] += len(experts)

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for layer in range(self.num_layers):
            total = max(int(self.total[layer]), 1)
            load = self.counts[layer] / total
            nonzero = load[load > 0]
            entropy = float(-(nonzero * np.log(nonzero)).sum()) if len(nonzero) else 0.0
            mean_load = 1.0 / self.num_experts
            rows.append(
                {
                    "layer": layer,
                    "router_entropy": entropy,
                    "router_entropy_norm": entropy / math.log(self.num_experts),
                    "load_imbalance": float(load.max() / mean_load),
                    "most_used_expert": int(load.argmax()),
                    "top_expert_load": float(load.max()),
                    "routed_assignments": int(self.total[layer]),
                }
            )
        return pd.DataFrame(rows)
