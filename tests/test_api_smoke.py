from __future__ import annotations

from pathlib import Path

import pandas as pd

from representation_geometry import analyze_model
from representation_geometry.smoke import TinyTransformer, make_batches


def test_analyze_model_tiny_transformer_json_save(tmp_path: Path) -> None:
    model = TinyTransformer(num_layers=2)
    results = analyze_model(
        model_name=model,
        dataloader=make_batches(num_batches=3, batch_size=2, seq_len=4),
        max_tokens=24,
        metrics=[],
        diagnostics=["normalization_ablation"],
        save_mode="json",
        save_dir=tmp_path,
    )

    assert not results.metrics.empty
    assert set(results.metrics["layer"]) == {0, 1}
    assert "normalization_ablation" in results.diagnostics
    assert results.metadata["artifact_schema_version"] == "0.1"
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "novelty.json").exists()
    assert (tmp_path / "diagnostics" / "normalization_ablation.json").exists()
    assert (tmp_path / "metadata.json").exists()
    assert (tmp_path / "eigenvalues.npz").exists()


def test_analyze_model_tiny_transformer_bundle_save(tmp_path: Path) -> None:
    model = TinyTransformer(num_layers=3)
    results = analyze_model(
        model_name=model,
        dataloader=make_batches(num_batches=2, batch_size=2, seq_len=5),
        max_tokens=20,
        save_mode="bundle",
        save_dir=tmp_path,
    )

    metrics = pd.read_csv(tmp_path / "metrics.csv")
    novelty = pd.read_csv(tmp_path / "novelty.csv")
    assert results.artifact_dir == tmp_path.resolve()
    assert len(metrics) == 3
    assert len(novelty) == 2
    assert {"d_pr_norm", "top1_share", "k90"}.issubset(metrics.columns)


def test_analyze_model_named_module_output_hook_and_metric_subset(tmp_path: Path) -> None:
    model = TinyTransformer(num_layers=2)
    results = analyze_model(
        model_name=model,
        dataloader=make_batches(num_batches=2, batch_size=2, seq_len=4),
        max_tokens=16,
        metrics=["spectrum"],
        hook_point="module_output:blocks.0.proj",
        save_mode="json",
        save_dir=tmp_path,
        tokenizer_name="synthetic-tokenizer",
        dataset_name="synthetic-batches",
        run_metadata={"purpose": "unit-test"},
    )

    assert len(results.metrics) == 1
    assert results.novelty.empty
    assert "d_pr_norm" in results.metrics.columns
    assert "sv_effective_rank" not in results.metrics.columns
    assert results.metadata["hook_targets"] == ["blocks.0.proj"]
    assert results.metadata["tokenizer"] == "synthetic-tokenizer"
    assert results.metadata["dataset"] == "synthetic-batches"
    assert results.metadata["run_metadata"] == {"purpose": "unit-test"}
    assert "torch" in results.metadata["software"]


def test_analyze_model_residual_output_hook_point() -> None:
    model = TinyTransformer(num_layers=2)
    results = analyze_model(
        model_name=model,
        dataloader=make_batches(num_batches=2, batch_size=2, seq_len=4),
        max_tokens=16,
        layers=[0],
        hook_point="residual_output",
    )

    assert set(results.metrics["layer"]) == {0}
    assert results.metadata["hook_point"] == "residual_output"
    assert results.metadata["hook_targets"] == ["block_0"]
