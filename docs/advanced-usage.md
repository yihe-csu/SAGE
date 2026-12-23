# Advanced usage

See the [README](../README.md) for installation, the DLPFC quick start, and dataset tutorials.

## Optional dependencies

- For CUDA, install a compatible PyTorch build before installing SAGE. `SAGE(..., device="cuda:0")` runs on GPU and `device="cpu"` runs on CPU.
- Leiden and KMeans run without R. Mclust requires R, the R package `mclust`, and `python -m pip install ".[mclust]"`. Set `R_HOME` before launching Python if rpy2 cannot locate R.
- Louvain requires `python -m pip install ".[louvain]"`.

## Tutorial settings

The tutorials use the repository root as their base directory. Set `SAGE_BASE_PATH` to point to another directory containing `Dataset`; results are written under `Result` in that directory.

Set `SAGE_EPOCHS` to shorten a tutorial run for a quick environment check. On a headless server, set `MPLBACKEND=Agg` to save figures without opening plot windows.

## One-line zero-R pipeline & architecture versions

- `SAGE.run_pipeline(adata, n_clusters="auto")` runs the complete zero-R SAGE v2.0 pipeline (preprocessing, auto-scaled consensus clustering, GPU-accelerated NMF topic/HSG selection, graph topology optimization, continuous GPR-GNN training, and pure-Python `EEE-GMM` clustering with posterior probabilities and boundary uncertainty).
- `SAGE(..., architecture="v2")` (default on `v2-dev`) uses `DualBranchEncoder` with learnable 2-hop GPR propagation, SimCLR projection-head Consensus-Debiased InfoNCE, variance-normalized reconstruction, continuous pure point-process geometry (`spatial_granularity`), and `AdamW + CosineAnnealingLR`.
- `SAGE(..., architecture="v1")` reproduces the exact published paper architecture and training objective (`SAGE_model` with positive-edge BCE and dynamic loss schedule).
- `clustering(..., method="gmm")` (default) runs pure-Python exact `EEE` (tied full-covariance) multi-start GMM with zero R dependency, supports `n_clusters="auto"` via BIC, and writes `adata.obsm["domain_prob"]` and `adata.obs["domain_uncertainty"]`. Pass `method="mclust"` (with `mclust_seeds=(42, 7, 13)` or `None`) for the legacy R backend.
- `topics_selection(..., device="auto")` / `perform_nmf(..., device="auto")` automatically accelerates NMF on CUDA GPUs for large spatial datasets while preserving CPU `sklearn` fallback.

## Multi-slice / 3D / cross-donor integration

- `SAGE.integrate_slices([adata1, adata2, ...], n_clusters=7, slice_names=...)` (or `SAGE.run_pipeline(adata_concat, batch_key="slice", ...)`) jointly models multiple tissue sections, serial 3D slices, or multi-donor cohorts:
  - Automatically aligns shared genes (falling back to `var["gene_ids"]` when slices mix gene symbols and Ensembl IDs).
  - Builds strictly block-diagonal per-slice spatial graphs (`construct_interaction_KNN(..., batch_key=...)`) and a dense cross-slice homologous feature graph from per-slice z-scored PCA (`obsm["X_pca_z"]`).
  - Trains SAGE v2 with `CondBatchDecoder` (absorbing slice/donor technical gene biases) and within-batch `batch_aware_edge_infonce`, automatically activating spatial-tile mini-batch training when combined spots exceed `20,000`.
  - Runs joint `EEE-GMM` clustering across all slices with strictly per-slice spatial label refinement (`clustering(..., batch_key=...)`).
- For custom low-level workflows, pass `batch_key="slice"` to `construct_interaction_KNN`, `optimize_graph_topology`, `consensus_clustering`, `SAGE`, and `clustering`/`refine_label`.

## Memory and scaling options

- `SAGE(..., mini_batch="auto", tile_size=2048, tiles_per_batch=4, halo_hops=1)` keeps the full expression matrix on CPU and trains on stratified KD-tree spatial-tile subgraphs (~8k spots/step) with halo-expanded chunked inference whenever `adata.n_obs > 20,000` (pass `mini_batch=True` or `False` to override). This scales SAGE v2 to 250,000+ cells × 3,000 genes within ~2–3 GB GPU VRAM.
- `cosine_topk` uses exact blocked cosine search for `<= 20,000` spots and automatically switches to $O(N \log N)$ `pynndescent` approximate nearest neighbors above `20,000` spots (falling back to exact search if `pynndescent` is unavailable).
- `consensus_clustering(..., consensus_mode="auto")` (default) uses exact `"full"` consensus for datasets with `<= 10,000` spots and automatically switches to memory-bounded sparse `"candidate"` mode (`consensus_k=15`) on larger high-resolution tissues (e.g., 18k+ spot Stereo-seq). Pass `"full"` or `"candidate"` to override explicitly.
- `SAGE(..., store_reconstruction="auto")` stores reconstructed expression matrices in full-batch mode (`<= 20,000` spots) and automatically skips storing them in mini-batch mode to avoid multi-GB RAM bloat (pass `True` or `False` to override).
- `SAGE(..., max_grad_norm=2.0)` controls gradient clipping after backpropagation (pass `max_grad_norm=None` to disable clipping).
- SAGE stores observation-pair graphs (`adj`, `adj_opt`, `adj_feat`, `consensus_freq`) in `adata.obsp` so `adata` subsetting keeps graphs aligned, and still accepts legacy square matrices in `adata.obsm`.

## Biological interpretability & downstream analysis (Phase 3)

After `SAGE.run_pipeline` or `SAGE.integrate_slices`, use `SAGE.analysis` (also re-exported at top-level `SAGE`) and `SAGE.plot` for zero-R downstream discovery:

- `SAGE.find_domain_markers(adata, domain_key="domain", batch_key="slice")`: fast sparse-safe Welch's t-test + BH-FDR domain markers with cross-slice replicability (`n_slices_up`, `frac_slices_up`).
- `SAGE.compare_domain_conditions(adata, condition_key="stage", group1="E10.5", group2="E9.5")`: within-domain differential expression across stages or experimental conditions.
- `SAGE.analyze_domain_boundaries(adata, batch_key="slice")` and `SAGE.find_interface_genes(adata, domain_a, domain_b, batch_key="slice")`: combine `EEE-GMM` posterior uncertainty with spatial neighbor mixing to identify anatomical/tumor transition boundaries and interface-specific genes.
- `SAGE.spatial_neighborhood_enrichment(adata, batch_key="slice", n_perms=200)`: within-slice permutation z-scores quantifying domain-domain spatial co-localization and exclusion.
- `SAGE.summarize_spatial_architecture(adata, batch_key="slice")`: domain compactness, posterior uncertainty, SAGE v2 spatial-vs-feature fusion gate weights (`alpha`), and per-slice composition tables.
- Publication-ready headless plots in `SAGE.plot`: `plot_domain_uncertainty`, `plot_neighborhood_enrichment`, `plot_domain_markers_dotplot`, and `plot_slice_composition`.

## Running unit tests

Run the regression tests from the repository root after installing SAGE:

```sh
python -m unittest discover -s tests
```
