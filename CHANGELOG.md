# Changelog

## 2.0.0.dev0

- **SAGE v2.0 architecture (`architecture="v2"`, default)**:
  - Add `DualBranchEncoder` combining a linear GCN path with a gated `ELU + LayerNorm` nonlinear residual branch and optional APPNP propagation, preserving Euclidean latent geometry for downstream GMM clustering.
  - Replace positive-only dense/edge BCE with **Consensus-Debiased InfoNCE** (via SimCLR-style MLP `ProjectionHead` + symmetric cross-view alignment) guarded by the `pre_domain` collision rate (Herfindahl–Hirschman index) so false negatives in large or under-segmented domains are avoided.
  - Add variance-normalized MSE reconstruction (`MSE / Var(X)`) with optional Scaled Cosine Error (`sce_loss`) and hidden-space `FastDecoder` propagation to keep reconstruction scale-invariant from 33-gene imaging panels to 3,000-gene whole-transcriptome ST.
  - Add pure geometric spatial regime detection (`detect_spatial_regime` via `median(d7/d6)` and feature dimensionality) with Gaussian-consensus niche graphs (`build_v2_graphs`) for irregular targeted single-cell imaging ST.
  - Keep full published-paper backward compatibility via `SAGE(..., architecture="v1")`.
- Switch `consensus_clustering(..., consensus_mode="auto")` to use exact dense consensus for `<= 10,000` spots and automatically transition to sparse `"candidate"` mode on larger high-resolution tissues.
- Add unsupervised multi-start maximum-likelihood Mclust initialization (`clustering(..., mclust_seeds=(42, 7, 13))`; pass `mclust_seeds=None` for legacy single-seed behavior).
- Add v2 regression tests in `tests/test_v2.py` (31 passing tests total).

## 1.2.1

- Consolidate the public API of `SAGE`, `consensus_clustering`, `optimize_graph_topology`, and `clustering` back to the clean published workflow by removing experimental ablation flags.
- Restore fast dense `float32` NMF for typical spatial transcriptomics datasets (avoiding a ~3x slowdown on sparse CSR matrices) while keeping sparse execution for very large datasets.
- Fix missing result-saving step in `Tutorials/SAGE_Mouse_Brain_Domain_Prediction.py`, replace deprecated `delim_whitespace=True` across all tutorials, normalize domain palette keys, and rename `Tutorials/SAGE_Human_Breast_Cancer_Domain_Prediction.py` without spaces.
- Fix cross-platform path joining and `out_dir=None` handling in `export_H_zscore_to_csv`, `export_Corr_to_csv`, and plotting helpers, plus `NaN`-safe Moran's I gene filtering.
- Remove the Linux-only `tests/server_smoke.py` script and consolidate unit tests into `tests/test_runtime.py` and `tests/test_core.py`.

## 1.2.0

- Fix gradient clipping placement, HSG Moran's I filtering, symmetric SAG edge pruning, and Leiden/Louvain final clustering on the learned embedding.
- Store observation-pair graphs in `adata.obsp` with legacy `adata.obsm` read compatibility and add optional candidate-neighbor consensus mode.
- Cache normalized GCN graphs, keep gene–topic correlation sparse, replace `POT` label refinement with nearest-neighbor queries, and add Moran's I cache validation.
- Align tutorial metadata by barcode, make tutorial paths portable, and make R/Mclust and Louvain optional dependencies.

## 1.1.9

- Compute the weighted graph reconstruction loss on positive edges without allocating a dense spot-by-spot similarity matrix.
- Materialize legacy dense adjacency attributes lazily on access.
- Convert inputs explicitly for R Mclust to support newer `rpy2` releases.
- Fix the HSG rank-sum call, `pre_cluster` return value, `load_model` on a fresh instance, and redundant eval forward passes.
