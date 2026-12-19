# Changelog

## 1.1.9

- Compute the existing weighted graph reconstruction loss at positive edges, including self-loops. Training avoids allocating a dense spot-by-spot similarity matrix for this loss.
- Materialize the legacy dense adjacency attributes on access.
- Convert inputs explicitly for R Mclust, supporting rpy2 versions that removed global NumPy conversion.
- Fix the HSG rank-sum call and the pre-clustering return value. Support loading weights into a fresh model and reuse one inference pass for all outputs.
