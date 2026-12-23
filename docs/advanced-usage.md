# Advanced usage

See the [README](../README.md) for installation, the DLPFC quick start, and dataset tutorials.

## Optional dependencies

- For CUDA, install a compatible PyTorch build before installing SAGE. `SAGE(..., device="cuda:0")` runs on GPU and `device="cpu"` runs on CPU.
- Leiden and KMeans run without R. Mclust requires R, the R package `mclust`, and `python -m pip install ".[mclust]"`. Set `R_HOME` before launching Python if rpy2 cannot locate R.
- Louvain requires `python -m pip install ".[louvain]"`.

## Tutorial settings

The tutorials use the repository root as their base directory. Set `SAGE_BASE_PATH` to point to another directory containing `Dataset`; results are written under `Result` in that directory.

Set `SAGE_EPOCHS` to shorten a tutorial run for a quick environment check. On a headless server, set `MPLBACKEND=Agg` to save figures without opening plot windows.

## Architecture versions (v2.0 vs published v1)

- `SAGE(..., architecture="v2")` (default on `v2-dev`) uses the dual-branch residual encoder (`DualBranchEncoder`), SimCLR projection-head Consensus-Debiased InfoNCE, variance-normalized reconstruction, pure geometric regime adaptation (`visium_hex`, `highres_whole`, `imaging_niche`), and `AdamW + CosineAnnealingLR`.
- `SAGE(..., architecture="v1")` reproduces the exact published paper architecture and training objective (`SAGE_model` with positive-edge BCE and dynamic loss schedule).
- `clustering(..., method="mclust", mclust_seeds=(42, 7, 13))` selects the highest-log-likelihood Mclust EM initialization across seeds (strictly unsupervised). Pass `mclust_seeds=None` to run single-seed Mclust matching v1.

## Memory and scaling options

- `consensus_clustering(..., consensus_mode="auto")` (default) uses exact `"full"` consensus for datasets with `<= 10,000` spots and automatically switches to memory-bounded sparse `"candidate"` mode (`consensus_k=15`) on larger high-resolution tissues (e.g., 18k+ spot Stereo-seq). Pass `"full"` or `"candidate"` to override explicitly.
- `SAGE(..., store_reconstruction=False)` skips storing the three reconstructed gene-expression matrices in `adata.obsm` when only the fused embeddings (`emb_latent_att`, `emb_latent_coord`, `emb_latent_feat`, `alpha`) are needed.
- `SAGE(..., max_grad_norm=2.0)` controls gradient clipping after backpropagation (pass `max_grad_norm=None` to disable clipping).
- SAGE stores observation-pair graphs (`adj`, `adj_opt`, `adj_feat`, `consensus_freq`) in `adata.obsp` so `adata` subsetting keeps graphs aligned, and still accepts legacy square matrices in `adata.obsm`.

## Running unit tests

Run the regression tests from the repository root after installing SAGE:

```sh
python -m unittest discover -s tests
```
