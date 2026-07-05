from __future__ import annotations

import argparse
from pathlib import Path

import torch

from representation_geometry.api import analyze_model


class TinyBlock(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + torch.tanh(self.proj(self.norm(hidden)))


class TinyTransformer(torch.nn.Module):
    def __init__(self, vocab_size: int = 32, dim: int = 8, num_layers: int = 3):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, dim)
        self.blocks = torch.nn.ModuleList([TinyBlock(dim) for _ in range(num_layers)])
        self.lm_head = torch.nn.Linear(dim, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ):
        hidden = self.embed(input_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return {"logits": self.lm_head(hidden)}


def make_batches(
    num_batches: int = 4,
    batch_size: int = 2,
    seq_len: int = 5,
) -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(0)
    batches = []
    for _ in range(num_batches):
        input_ids = torch.randint(0, 32, (batch_size, seq_len), generator=generator)
        batches.append({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)})
    return batches


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a tiny representation-geometry smoke test.")
    parser.add_argument("--out-dir", type=Path, default=Path(".tmp") / "smoke")
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    model = TinyTransformer()
    results = analyze_model(
        model_name=model,
        dataloader=make_batches(),
        max_tokens=40,
        diagnostics=["normalization_ablation"],
        save_mode="bundle",
        save_dir=args.out_dir,
    )

    if results.metrics.empty:
        raise RuntimeError("Smoke test produced empty metrics.")
    if not (args.out_dir / "metrics.csv").exists():
        raise RuntimeError("Smoke test did not write metrics.csv.")
    print(f"Smoke test passed: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
