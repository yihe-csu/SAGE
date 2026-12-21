# Advanced usage

See the [README](../README.md) for installation, the DLPFC quick start, and dataset tutorials.

## Optional dependencies

- For CUDA, install a compatible PyTorch build before installing SAGE. The training API accepts `device="cpu"` and `device="cuda"`.
- Leiden and KMeans run without R. Mclust requires R, the R package `mclust`, and `python -m pip install ".[mclust]"`. Set `R_HOME` before launching Python if rpy2 cannot locate R.
- Louvain requires `python -m pip install ".[louvain]"`.

## Tutorial settings

The tutorials use the repository as their base directory. Set `SAGE_BASE_PATH` to use a different directory containing `Dataset`. The scripts write their results under `Result` in that base directory.

Set `SAGE_EPOCHS` to shorten a tutorial run for a setup check. On a headless server, set `MPLBACKEND=Agg` to save figures without opening plot windows.

## Consensus and graph construction

- `consensus_clustering(..., consensus_mode="candidate")` restricts co-assignment calculations to spatial and expression neighbors. The default `"full"` computes the full consensus graph in row blocks.
- `optimize_graph_topology(..., feature_rep="topic", candidate_k=15, max_added_degree=10, feature_base="independent")` enables a separate topic-based feature graph. The defaults use PCA and build on the original spatial graph.
- SAGE stores observation-pair matrices in `adata.obsp` and can read legacy square matrices in `adata.obsm`. Rebuild legacy graphs before subsetting or reordering observations.
- Exact cosine Top-k search normalizes the input once and manages memory by processing both dimensions of the similarity matrix in blocks.

## Training and memory

- `SAGE(..., swav_weight=1)` enables differentiable SwAV. `swav_warmup_epochs`, `swav_ramp_epochs`, `swav_update_interval`, and `swav_temperature` control its schedule.
- Use `activation="relu"`, `negative_edge_weight`, and `attention_balance="global"` to evaluate individual model options. `activation_scope="encoder"` applies ReLU in the encoder only. `"both"` uses it in both stages. `lamda1` and `lamda2` set the base reconstruction and attention weights.
- Set `store_reconstruction=False` to return embeddings and attention without storing reconstructed gene matrices. `reconstruction_block_size=512` computes the reconstruction loss in gene blocks and recomputes each block during backpropagation. The default computes the standard dense training loss.
- `profile=True` records time spent in the forward pass, loss, and backward update.
- `model.train(checkpoint_epochs=(10, 30, 50))` saves embeddings in `model.embedding_checkpoints` using the trained weights after each specified epoch.

## Repeated runs and final clustering

- A consensus run replaces `adata.obsm["clusters_results"]`. Pass `run_key="baseline"` to `consensus_clustering` to keep a named copy of the labels and configuration.
- Topic selection reuses gene Moran’s I scores only when the observations, genes, expression, coordinates, and spatial graph match the cached calculation.
- `clustering(..., method="mclust", mclust_seeds=(42, 7, 13))` fits the same mixture from several initializations and chooses the fit with the highest log likelihood. The default fits once with seed 42. `adata.uns["sage_mclust_selection"]` stores the selected seed and candidate log likelihoods.

## Reproducibility and developer checks

Record the seed, device, package versions, sample, and graph settings for each run. Compare model options on the same preprocessed observations and gene and edge sets.

Run regression tests from the repository root after installing SAGE.

```sh
python -m unittest discover -s tests
```

For a short comparison of model settings on a DLPFC Matrix Market dataset, run the server smoke script from the repository root. Replace `INPUT_DIR` with the path to the sample. When working from a source checkout, add the repository root to `PYTHONPATH` if needed.

```sh
python tests/server_smoke.py INPUT_DIR --epochs 30 --checkpoints 10 30 --variants default swav_delayed relu_encoder
```
