# Changelog

## 2.0.0.dev0

- **SAGE v2.0 unified continuous GPR architecture (`architecture="v2"`, default)**:
  - Add `DualBranchEncoder` combining a linear GCN path with a gated `ELU + LayerNorm` nonlinear residual branch and **learnable 2-hop Generalized PageRank (GPR)** spatial propagation (`softmax(hop_logits)`), preserving Euclidean latent geometry for downstream GMM clustering.
  - Replace discrete platform/gene-count heuristics with **pure spatial point-process granularity** (`spatial_granularity` via `IQR(d1)/median(d1)` and `median(d7/d6)`), eliminating hardcoded `n_features` thresholds and discrete regime loss branches so new technologies (e.g., Xenium 5K, CosMx 6K, Visium HD) generalize smoothly.
  - Replace positive-only dense/edge BCE with **Consensus-Debiased InfoNCE** (via SimCLR-style MLP `ProjectionHead` + symmetric cross-view alignment) guarded by the `pre_domain` collision rate (Herfindahl–Hirschman index) so false negatives in large or under-segmented domains are avoided.
  - Add variance-normalized MSE reconstruction (`MSE / Var(X)`) with smooth Scaled Cosine Error (`sce_loss`) and hidden-space `FastDecoder` propagation to keep reconstruction scale-invariant from 33-gene imaging panels to whole-transcriptome ST.
  - Keep full published-paper backward compatibility via `SAGE(..., architecture="v1")`.
- **Zero-R pure-Python exact `EEE-GMM` (`SAGE/_gmm.py`, `clustering(..., method="gmm")`, default)**:
  - Mathematically matches R `mclust(..., modelNames="EEE")` with Ward hierarchical + KMeans++ multi-start EM (~30x faster, zero R/`rpy2` requirement), supports unsupervised BIC cluster count selection (`n_clusters="auto"`), and outputs posterior probabilities (`adata.obsm["domain_prob"]`) and normalized boundary uncertainty (`adata.obs["domain_uncertainty"]`). Also supported inside `consensus_clustering(..., method="gmm")`.
  - Keep legacy R Mclust available via `clustering(..., method="mclust")` with multi-start maximum-likelihood selection (`mclust_seeds=(42, 7, 13)`).
- **GPU-accelerated NMF (`perform_nmf(..., device="auto")`, `topics_selection(..., device="auto")`)**:
  - Uses PyTorch CUDA NNDSVDA + multiplicative-update NMF on large matrices (>100x faster on 18k+ spot tissues) with automatic CPU fallback.
- **One-line zero-R entry point (`SAGE.run_pipeline`)**:
  - Runs preprocessing, `consensus_mode="auto"`, GPU NMF topic/HSG selection, graph topology optimization, SAGE v2 training, and pure-Python `EEE-GMM` clustering in one call (routes automatically to `SAGE.integrate_slices` when `batch_key` has `>= 2` slices).
- **Ultra-large tissue scalability (`100k–500k+` cells, Phase 2 Pillar A)**:
  - Add stratified KD-tree spatial-tile mini-batch training and k-hop halo chunked inference (`SAGE(..., mini_batch="auto", tile_size=2048, tiles_per_batch=4, halo_hops=1)`), automatically activated when `n_obs > 20,000` so 250,000-cell × 3,000-gene datasets train under 3 GB VRAM.
  - Add $O(N \log N)$ `pynndescent` ANN search in `cosine_topk` above 20,000 spots (exact blocked cosine below 20,000), `MiniBatchKMeans` initialization in `EEE-GMM` above 30,000 spots, and memory-bounded row-streaming GPU-NMF for huge sparse expression matrices.
- **Multi-slice / 3D / cross-donor joint modeling (`SAGE.integrate_slices`, `SAGE(..., batch_key=...)`, Phase 2 Pillar B)**:
  - Add `CondBatchDecoder` (learnable zero-initialized per-batch bias in gene space) and within-batch `batch_aware_edge_infonce` so donor/slice shifts are absorbed by the decoder while preserving homologous biological domains across sections.
  - Add one-line `SAGE.integrate_slices(adatas, ...)` with automatic gene / `var["gene_ids"]` alignment, block-diagonal per-slice spatial graphs, per-slice z-scored PCA cross-slice homologous feature graph, automatic mini-batch scaling above 20,000 combined spots, joint `EEE-GMM` clustering, and strictly per-slice spatial refinement (`batch_key` in `clustering`, `refine_label`, `construct_interaction_KNN`, `consensus_clustering`, `optimize_graph_topology`).
- **Biological interpretability & downstream spatial analysis toolbox (`SAGE/analysis.py`, `SAGE/plot.py`, Phase 3)**:
  - Add `find_domain_markers` (sparse-safe vectorized Welch's t-test with BH-FDR, specificity scoring, and multi-slice replicability tracking via `batch_key`) and `compare_domain_conditions` (within-domain differential expression across developmental stages or treatments).
  - Add `analyze_domain_boundaries` & `find_interface_genes` combining `EEE-GMM` posterior uncertainty (`domain_uncertainty`, `domain_prob`) with per-slice spatial neighbor mixing to map transition interfaces and discover interface-enriched genes.
  - Add `spatial_neighborhood_enrichment` (fast vectorized within-slice permutation z-scores and empirical p-values for domain-domain contacts) and `summarize_spatial_architecture` (domain compactness, uncertainty, SAGE v2 spatial-vs-feature fusion gate weights, and per-slice composition tables).
  - Add headless publication-ready plotting helpers in `SAGE/plot.py`: `plot_domain_uncertainty`, `plot_neighborhood_enrichment`, `plot_domain_markers_dotplot`, and `plot_slice_composition`.
- Add v2 Phase 1–3 regression tests in `tests/test_v2.py`, `tests/test_phase2.py`, and `tests/test_phase3.py` (46 passing tests total).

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
