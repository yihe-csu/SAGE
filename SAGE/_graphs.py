"""Observation-pair graph storage and exact nearest-neighbor helpers."""

import numpy as np
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import safe_sparse_dot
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


def cosine_topk(embedding, count, block_size=256, *, reference_block_size=4096):
    """Exact cosine search with a bounded query and reference score block."""
    if min(count, block_size, reference_block_size) < 1:
        raise ValueError("Neighbor count and block sizes must be positive.")
    n = embedding.shape[0]
    k = min(count, max(n - 1, 0))
    result = np.empty((n, k), dtype=np.intp)
    if not k:
        return result
    normalized = normalize(embedding, norm="l2", copy=True)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        queries = normalized[start:stop]
        best_ids = np.empty((stop - start, 0), dtype=np.intp)
        best_scores = np.empty((stop - start, 0), dtype=normalized.dtype)
        for left in range(0, n, reference_block_size):
            right = min(left + reference_block_size, n)
            scores = safe_sparse_dot(queries, normalized[left:right].T, dense_output=True)
            overlapping = np.arange(max(start, left), min(stop, right))
            scores[overlapping - start, overlapping - left] = -np.inf
            if left == 0 and right == n:
                best_ids = np.stack([stable_topk(row, k) for row in scores])
                break
            width = min(k, best_ids.shape[1] + right - left)
            ids = np.empty((stop - start, width), dtype=np.intp)
            values = np.empty((stop - start, width), dtype=scores.dtype)
            for offset, row in enumerate(scores):
                top = stable_topk(row, min(k, len(row)))
                candidates = np.concatenate((best_ids[offset], top + left))
                similarities = np.concatenate((best_scores[offset], row[top]))
                order = np.lexsort((candidates, -similarities))[:width]
                ids[offset], values[offset] = candidates[order], similarities[order]
            best_ids, best_scores = ids, values
        result[start:stop] = best_ids
    return result


def dense_weighted_edges(probabilities, block_size):
    """Copy nonzero edges in row-major order with bounded index temporaries."""
    edges = np.empty((np.count_nonzero(probabilities), 2), dtype=np.intp)
    weights = np.empty(len(edges), dtype=probabilities.dtype)
    offset = 0
    for start in range(0, len(probabilities), block_size):
        block = probabilities[start:start + block_size]
        rows, columns = np.nonzero(block)
        end = offset + len(rows)
        edges[offset:end, 0] = rows + start
        edges[offset:end, 1] = columns
        weights[offset:end] = block[rows, columns]
        offset = end
    return edges, weights
