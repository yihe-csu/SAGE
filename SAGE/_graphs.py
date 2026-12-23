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


def detect_spatial_regime(coords, n_features):
    """Classify spatial tissue geometry purely from coordinates and feature dimensionality.

    - ``visium_hex``: regular hexagonal grid where 7th neighbor jumps to ring-2 (d7/d6 > 1.35).
    - ``highres_whole``: dense/square high-resolution whole-transcriptome grid (n_features >= 1200).
    - ``imaging_niche``: irregular single-cell targeted imaging panel (n_features < 1200).
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    k = min(8, n)
    if k < 8:
        return "visium_hex" if n_features >= 1200 else "imaging_niche"
    dists, _ = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(coords)
    ratio = float(np.median(dists[:, 7] / np.maximum(dists[:, 6], 1e-8)))
    if ratio > 1.35:
        return "visium_hex"
    if n_features >= 1200:
        return "highres_whole"
    return "imaging_niche"


def build_v2_graphs(adata, n_features, block_size=256):
    """Build geometry-adaptive spatial and feature graphs for SAGE v2."""
    import scipy.sparse as sp

    if "spatial" in adata.obsm:
        regime = detect_spatial_regime(adata.obsm["spatial"], n_features)
    else:
        regime = "visium_hex"

    if regime in {"visium_hex", "highres_whole"}:
        adj_coord = pairwise(adata, "adj_opt").tocsr(copy=True).astype(np.float32)
        adj_feat = pairwise(adata, "adj_feat").tocsr(copy=True).astype(np.float32)
        return adj_coord, adj_feat, regime

    # Targeted single-cell imaging: multi-cell Gaussian-consensus niche graph + independent feature kNN
    n = adata.n_obs
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    k_eff = min(18, max(n - 1, 1))
    dists, idx = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords).kneighbors(coords)
    nbr_idx, nbr_dist = idx[:, 1:], dists[:, 1:]
    sigma = float(np.median(nbr_dist)) + 1e-8
    w = np.exp(-0.5 * (nbr_dist / sigma) ** 2).ravel().astype(np.float32)
    rows = np.repeat(np.arange(n), k_eff)
    cols = nbr_idx.ravel()
    try:
        cf = pairwise(adata, "consensus_freq")
        c_scores = np.asarray(cf[rows, cols]).ravel() if sp.issparse(cf) else cf[rows, cols]
        w = w * (0.35 + 0.65 * np.asarray(c_scores, dtype=np.float32))
    except KeyError:
        pass
    adj_coord = sp.csr_matrix((w, (rows, cols)), shape=(n, n))
    adj_coord = adj_coord.maximum(adj_coord.T)

    if "X_pca" in adata.obsm:
        k_feat = min(15, max(n - 1, 1))
        top_f = cosine_topk(adata.obsm["X_pca"], k_feat, block_size=block_size)
        f_rows = np.repeat(np.arange(n), top_f.shape[1])
        adj_feat = sp.csr_matrix(
            (np.ones(len(f_rows), dtype=np.float32), (f_rows, top_f.ravel())), shape=(n, n)
        )
        adj_feat = adj_feat.maximum(adj_feat.T)
    else:
        adj_feat = pairwise(adata, "adj_feat").tocsr(copy=True).astype(np.float32)

    return adj_coord, adj_feat, regime
