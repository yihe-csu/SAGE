"""Observation-pair graph storage and exact nearest-neighbor helpers."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors


def pairwise(adata, key):
    """Read new obsp graphs and accept legacy obsm graphs before subsetting."""
    for mapping in (getattr(adata, "obsp", {}), adata.obsm):
        if key in mapping:
            graph = mapping[key]
            n = getattr(adata, "n_obs", graph.shape[0])
            if graph.shape != (n, n):
                raise ValueError(f"Graph {key!r} is misaligned. Rebuild it after subsetting legacy data.")
            return graph
    raise KeyError(f"Missing graph {key!r}. Run the preceding SAGE graph step.")


def spatial_neighbors(positions, count):
    positions = np.asarray(positions)
    if positions.ndim != 2 or not np.isfinite(positions).all():
        raise ValueError("Spatial coordinates must be a finite 2-D matrix.")
    n = len(positions)
    k = min(count, max(n - 1, 0))
    if k <= 0:
        return np.empty((n, 0), dtype=np.intp)
    model = NearestNeighbors(n_neighbors=k + 1).fit(positions)
    candidates = model.kneighbors(positions, return_distance=False)
    return np.asarray([row[row != i][:k] for i, row in enumerate(candidates)])


def stable_topk(scores, k):
    """Select up to k largest values, resolving boundary ties by index."""
    if k == 0:
        return np.empty(0, dtype=np.intp)
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    above = np.flatnonzero(scores > cutoff)
    ties = np.flatnonzero(scores == cutoff)[:k - len(above)]
    indices = np.concatenate((above, ties))
    return indices[np.lexsort((indices, -scores[indices]))]


def cosine_topk(embedding, count, block_size=256):
    """Exact cosine search using a bounded query block and stable tie order."""
    if count < 1 or block_size < 1:
        raise ValueError("count and block_size must be positive.")
    n = embedding.shape[0]
    k = min(count, max(n - 1, 0))
    result = np.empty((n, k), dtype=np.intp)
    if not k:
        return result
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        scores = cosine_similarity(embedding[start:stop], embedding)
        scores[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        for offset, row in enumerate(scores):
            result[start + offset] = stable_topk(row, k)
    return result
