from __future__ import annotations

from pathlib import Path

from representation_geometry import analyze_model
from representation_geometry.smoke import TinyTransformer, make_batches

model = TinyTransformer()
dataloader = make_batches(num_batches=3, batch_size=2, seq_len=6)

results = analyze_model(
    model_name=model,
    dataloader=dataloader,
    max_tokens=36,
    metrics="default",
    diagnostics=["normalization_ablation"],
    save_mode="bundle",
    save_dir=Path(".tmp") / "tiny_example",
)

print(results.metrics[["layer", "d_pr_norm", "top1_share", "k90"]])
print(f"Saved artifacts to: {results.artifact_dir}")
