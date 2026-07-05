from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class AnalysisResults:
    metrics: pd.DataFrame
    novelty: pd.DataFrame
    router: pd.DataFrame = field(default_factory=pd.DataFrame)
    diagnostics: dict[str, pd.DataFrame] = field(default_factory=dict)
    eigenvalues: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifact_dir: Path | None = None

    def save(self, *, save_dir: str | Path | None = None, save_mode: str = "bundle") -> Path:
        mode = save_mode.lower()
        if mode not in {"bundle", "csv", "json"}:
            raise ValueError("save_mode must be one of: 'bundle', 'csv', 'json'.")

        output_dir = Path(save_dir or self.metadata.get("run_name") or "representation_geometry_run")
        output_dir.mkdir(parents=True, exist_ok=True)

        if mode in {"bundle", "csv"}:
            self.metrics.to_csv(output_dir / "metrics.csv", index=False)
            self.novelty.to_csv(output_dir / "novelty.csv", index=False)
            if not self.router.empty:
                self.router.to_csv(output_dir / "router.csv", index=False)

        if mode == "json":
            _write_records_json(output_dir / "metrics.json", self.metrics)
            _write_records_json(output_dir / "novelty.json", self.novelty)
            if not self.router.empty:
                _write_records_json(output_dir / "router.json", self.router)

        diagnostics_dir = output_dir / "diagnostics"
        for name, table in self.diagnostics.items():
            diagnostics_dir.mkdir(exist_ok=True)
            if mode == "json":
                _write_records_json(diagnostics_dir / f"{name}.json", table)
            else:
                table.to_csv(diagnostics_dir / f"{name}.csv", index=False)

        if self.eigenvalues:
            np.savez_compressed(output_dir / "eigenvalues.npz", **self.eigenvalues)

        metadata = dict(self.metadata)
        metadata["artifact_dir"] = str(output_dir.resolve())
        with open(output_dir / "metadata.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, default=_json_default)

        self.artifact_dir = output_dir.resolve()
        return self.artifact_dir

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics.to_dict(orient="records"),
            "novelty": self.novelty.to_dict(orient="records"),
            "router": self.router.to_dict(orient="records"),
            "diagnostics": {
                name: table.to_dict(orient="records") for name, table in self.diagnostics.items()
            },
            "metadata": self.metadata,
        }


def _write_records_json(path: Path, table: pd.DataFrame) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(table.to_dict(orient="records"), handle, indent=2, default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)
