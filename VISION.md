# Vision

## Mission

`representation-geometry` aims to become the standard open-source toolkit for measuring, analyzing, and comparing representation geometry inside transformer language models.

The package provides a reproducible measurement framework for residual-stream analysis, exposing reusable APIs for activation extraction, streaming statistics, spectral analysis, subspace comparison, and architecture-specific diagnostics.

Rather than implementing metrics for a single paper, the goal is to provide a common infrastructure that allows researchers to develop, benchmark, and share new geometric measurements.

---

## Philosophy

The package separates **measurement** from **interpretation**.

It computes quantitative properties of internal representations without making claims about their semantic meaning or computational role.

Research papers consume these measurements to support scientific hypotheses.

The package itself remains model-agnostic, hypothesis-agnostic, and paper-agnostic.

---

## Scope

The package is intended to support analysis of:

- residual streams
- attention inputs and outputs
- MLP activations
- normalization layers
- hidden states
- router outputs
- arbitrary intermediate tensors exposed through PyTorch hooks

across

- dense transformers
- mixture-of-experts models
- encoder models
- decoder models
- multimodal transformers
- future transformer variants

---

## Core Principles

### Reproducible

Every experiment should be reproducible from a saved artifact bundle.

Runs record

- package version
- model information
- tokenizer
- dataset
- hook locations
- runtime configuration
- metric configuration
- software versions

without requiring paper-specific scripts.

---

### Extensible

Adding a new metric should require implementing a small, self-contained component rather than modifying the analysis pipeline.

Researchers should be able to contribute new measurements without changing the framework.

Examples include

- intrinsic dimension
- covariance geometry
- spectral diagnostics
- information-theoretic metrics
- similarity metrics
- manifold geometry
- causal intervention metrics

or entirely new categories.

---

### Streaming First

The framework should scale to modern language models.

Metrics should operate on streaming statistics whenever mathematically possible rather than requiring all activations in memory.

---

### Model Agnostic

The package should work with

- HuggingFace models
- custom PyTorch models
- research prototypes
- future architectures

through a common activation interface.

---

### Composable

Users should be able to combine

- datasets
- hook locations
- metrics
- output formats
- visualization tools

without modifying package internals.

---

## Architecture

The package consists of four independent layers.

1. Activation collection

    Hooks, batching, streaming accumulation, distributed support.

2. Statistical backends

    Covariance estimation, streaming moments, eigensolvers, sketching, randomized algorithms.

3. Metrics

    Independent implementations that consume statistical objects and produce measurements.

4. Outputs

    DataFrames, JSON, CSV, NumPy artifacts, plots, dashboards, and reproducibility bundles.

Each layer should evolve independently.

---

## Long-Term Metric Library

The package should eventually include measurements spanning multiple areas.

### Spectral Geometry

- participation ratio
- entropy effective rank
- stable rank
- spectral decay
- variance concentration
- power-law fitting

### Subspace Geometry

- principal angles
- Grassmann distances
- subspace overlap
- novelty
- alignment
- CKA
- PWCCA
- SVCCA

### Representation Statistics

- covariance
- correlation
- whitening
- anisotropy
- isotropy
- feature norms
- mean directions

### Information Measures

- entropy
- mutual information estimators
- redundancy
- compression metrics

### Architecture Diagnostics

- RMSNorm effects
- LayerNorm effects
- attention diagnostics
- router statistics
- MoE diagnostics

### Future Modules

- activation patching support
- causal interventions
- training trajectory analysis
- cross-checkpoint comparisons
- representation evolution
- multimodal geometry

---

## Non-Goals

The package does not own

- paper figures
- publication tables
- LaTeX generation
- manuscript text
- benchmark leaderboards
- research conclusions

These belong to downstream research projects.

---

## Success Criteria

A successful `representation-geometry` package should allow a researcher to answer questions like

- How does representation geometry evolve during training?
- How do architectures differ geometrically?
- Which layers become anisotropic?
- How similar are representations across checkpoints?
- How does normalization affect geometry?
- Which metrics correlate across model families?

without writing new analysis infrastructure.

---

## Long-Term Goal

The package should become for representation geometry what

- Captum is for attribution,
- TorchMetrics is for evaluation metrics, and
- HuggingFace Datasets is for datasets:

a reusable community standard that enables reproducible scientific measurement rather than a collection of scripts accompanying a single paper.