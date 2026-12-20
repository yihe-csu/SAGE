# Changelog

## 1.2.0

- Correct gradient clipping, HSG filtering, SAG pruning, and final embedding-based clustering.
- Add opt-in differentiable SwAV and graph/architecture ablation parameters.
- Store observation-pair matrices in AnnData obsp and support blockwise full or sparse candidate consensus.
- Reuse normalized GCN graphs, aggregate hidden features before decoder projection, and allow embedding-only output.
- Keep expression sparse for NMF and gene–topic correlations and replace dense label refinement with nearest-neighbor queries.
- Align tutorial metadata by barcode, make paths portable, and support optional R/Mclust installation.
- Bound temporary memory in full consensus graph construction while preserving edge order and weights.
- Add optional likelihood-based Mclust initialization and persist the selected seed and fit scores.
- Correct ARI calculation in the human breast cancer tutorial.
- Add Moran's I cache validation, named consensus runs, blockwise reconstruction, and embedding checkpoints.

## 1.1.9

- Compute the existing weighted graph reconstruction loss at positive edges, including self-loops. Training avoids allocating a dense spot-by-spot similarity matrix for this loss.
- Materialize the legacy dense adjacency attributes on access.
- Convert inputs explicitly for R Mclust, supporting rpy2 versions that removed global NumPy conversion.
- Fix the HSG rank-sum call and the pre-clustering return value. Support loading weights into a fresh model and reuse one inference pass for all outputs.
