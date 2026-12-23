"""Observation-pair graph storage and exact nearest-neighbor helpers."""

import os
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


def spatial_neighbors(positions, count, *, batch_ids=None):
    positions = np.asarray(positions)
    if positions.ndim != 2 or not np.isfinite(positions).all():
        raise ValueError("Spatial coordinates must be a finite 2-D matrix.")
    n = len(positions)
    k = min(count, max(n - 1, 0))
    if k <= 0:
        return np.empty((n, 0), dtype=np.intp)
    if batch_ids is None:
        model = NearestNeighbors(n_neighbors=k + 1).fit(positions)
        candidates = model.kneighbors(positions, return_distance=False)
        return np.asarray([row[row != i][:k] for i, row in enumerate(candidates)], dtype=np.intp)

    batch_arr = np.asarray(batch_ids)
    if len(batch_arr) != n:
        raise ValueError("batch_ids length must match spatial coordinates.")
    result = np.full((n, k), -1, dtype=np.intp)
    for b in np.unique(batch_arr):
        idx = np.flatnonzero(batch_arr == b)
        kb = min(k, max(len(idx) - 1, 0))
        if kb <= 0:
            continue
        model = NearestNeighbors(n_neighbors=kb + 1).fit(positions[idx])
        cand = model.kneighbors(positions[idx], return_distance=False)
        for local_i, row in enumerate(cand):
            nbrs = row[row != local_i][:kb]
            result[idx[local_i], :len(nbrs)] = idx[nbrs]
    return result


def stable_topk(scores, k):
    """Select up to k largest values, resolving boundary ties by index."""
    if k == 0:
        return np.empty(0, dtype=np.intp)
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    above = np.flatnonzero(scores > cutoff)
    ties = np.flatnonzero(scores == cutoff)[:k - len(above)]
    indices = np.concatenate((above, ties))
    return indices[np.lexsort((indices, -scores[indices]))]


def cosine_topk(
    embedding,
    count,
    block_size=256,
    *,
    reference_block_size=4096,
    approx_threshold=20000,
    random_state=42,
):
    """Cosine kNN search: exact blocked for N <= approx_threshold, fast O(N log N) ANN above."""
    if min(count, block_size, reference_block_size) < 1:
        raise ValueError("Neighbor count and block sizes must be positive.")
    n = embedding.shape[0]
    k = min(count, max(n - 1, 0))
    result = np.empty((n, k), dtype=np.intp)
    if not k:
        return result
    normalized = normalize(embedding, norm="l2", copy=True)

    if approx_threshold is not None and n > approx_threshold:
        try:
            from pynndescent import NNDescent

            # On L2-normalized vectors, squared Euclidean distance 2(1 - cos) is strictly monotonic
            # with cosine distance and hits pynndescent's fastest compiled kernel.
            index = NNDescent(
                np.asarray(normalized, dtype=np.float32),
                metric="euclidean",
                n_neighbors=min(k + 2, n),
                random_state=int(random_state),
                n_jobs=min(8, os.cpu_count() or 1),
            )
            nbr_idx, _ = index.neighbor_graph
            for i in range(n):
                row = nbr_idx[i]
                cleaned = row[(row != i) & (row >= 0)]
                if len(cleaned) >= k:
                    result[i] = cleaned[:k]
                else:
                    # Rare fallback for duplicate/degenerate rows
                    result[i, :len(cleaned)] = cleaned
                    fill = (i + 1) % n
                    result[i, len(cleaned):] = fill
            return result
        except ImportError:
            pass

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


def spatial_tiles_kdtree(coords, target_size=2048, *, batch_ids=None):
    """Partition spatial coordinates into contiguous KD-tree tiles for mini-batch subgraph training.

    When ``batch_ids`` is given, partitions each slice independently so every tile lies
    entirely within a single tissue section.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    target_size = max(int(target_size), 1)
    tiles = []

    def _split(idx, depth):
        if len(idx) <= target_size:
            tiles.append(np.sort(idx))
            return
        axis = depth % coords.shape[1]
        order = idx[np.argsort(coords[idx, axis], kind="mergesort")]
        mid = len(order) // 2
        _split(order[:mid], depth + 1)
        _split(order[mid:], depth + 1)

    if batch_ids is None:
        _split(np.arange(n, dtype=np.intp), 0)
    else:
        batch_arr = np.asarray(batch_ids)
        for b in np.unique(batch_arr):
            _split(np.flatnonzero(batch_arr == b), 0)
    return tiles


def induced_subgraph_csr(adj_csr, node_idx):
    """Extract the induced CSR subgraph on ``node_idx``."""
    return adj_csr[node_idx][:, node_idx].tocsr()


def expand_khop_halo(adj_csr, seed_nodes, hops=1):
    """Expand ``seed_nodes`` by ``hops`` graph hops for boundary-free chunked inference.

    Returns ``(halo_nodes, seed_pos)`` where ``halo_nodes[seed_pos] == seed_nodes``.
    """
    seed = np.unique(np.asarray(seed_nodes, dtype=np.intp))
    halo = seed
    for _ in range(int(hops)):
        nbrs = adj_csr[halo].indices
        if nbrs.size:
            halo = np.union1d(halo, nbrs)
    seed_pos = np.searchsorted(halo, seed)
    return halo, seed_pos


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


def spatial_granularity(coords):
    """Quantify tissue spatial granularity purely from coordinate point-process geometry.

    Returns ``(granularity, irregularity, fine_ratio)`` all in ``[0, 1]`` with zero
    dependence on gene panel size:
    - ``irregularity``: normalized IQR of 1st-nearest-neighbor distances
      (``~0.00`` on regular capture grids like Visium / Visium HD / Stereo-seq;
      ``1.00`` on single-cell coordinate tissues like MERFISH / Xenium / CosMx / osmFISH).
    - ``fine_ratio``: deviation from a 6-neighbor hexagonal spot lattice via ``median(d7/d6)``
      (``0.00`` on 55um hexagonal Visium; ``1.00`` on square high-res grids and single-cell data).
    - ``granularity``: continuous niche-aggregation scale ``0.30 * fine_ratio + 0.70 * irregularity``.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    k = min(8, n)
    if k < 8:
        return 0.0, 0.0, 0.0
    dists, _ = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(coords)
    d1 = dists[:, 1]
    q25, q50, q75 = np.percentile(d1, [25, 50, 75])
    iqr_ratio = float((q75 - q25) / max(q50, 1e-8))
    irregularity = float(np.clip(iqr_ratio / 0.30, 0.0, 1.0))

    d76 = float(np.median(dists[:, 7] / np.maximum(dists[:, 6], 1e-8)))
    fine_ratio = float(np.clip((1.60 - d76) / 0.45, 0.0, 1.0))
    granularity = float(np.clip(0.30 * fine_ratio + 0.70 * irregularity, 0.0, 1.0))
    return granularity, irregularity, fine_ratio


def detect_spatial_regime(coords, n_features=None):
    """Classify spatial tissue geometry purely from spatial point-process coordinates.

    Kept for readable diagnostics and backward compatibility; ``n_features`` is
    accepted for compatibility and is no longer required for classification.
    """
    _, irregularity, fine_ratio = spatial_granularity(coords)
    if irregularity >= 0.25:
        return "imaging_niche"
    if fine_ratio >= 0.50:
        return "highres_whole"
    return "visium_hex"


def build_v2_graphs(adata, n_features=None, block_size=256, *, batch_key=None):
    """Build pure-geometry spatial and feature graphs for SAGE v2.

    Returns ``(adj_coord, adj_feat, regime, granularity, irregularity)``.
    """
    import scipy.sparse as sp

    batch_ids = None
    if batch_key is not None and batch_key in adata.obs:
        batch_ids = adata.obs[batch_key].to_numpy()

    if "spatial" in adata.obsm and adata.n_obs >= 8:
        if batch_ids is not None:
            # Compute spatial geometry on the largest slice to avoid cross-slice distance artifacts
            uniq, cnts = np.unique(batch_ids, return_counts=True)
            ref_coords = adata.obsm["spatial"][batch_ids == uniq[np.argmax(cnts)]]
            granularity, irregularity, fine_ratio = spatial_granularity(ref_coords)
        else:
            granularity, irregularity, fine_ratio = spatial_granularity(adata.obsm["spatial"])
        if irregularity >= 0.25:
            regime = "imaging_niche"
        elif fine_ratio >= 0.50:
            regime = "highres_whole"
        else:
            regime = "visium_hex"
    else:
        granularity, irregularity, regime = 0.0, 0.0, "visium_hex"

    if irregularity < 0.25:
        adj_coord = pairwise(adata, "adj_opt").tocsr(copy=True).astype(np.float32)
        adj_feat = pairwise(adata, "adj_feat").tocsr(copy=True).astype(np.float32)
        return adj_coord, adj_feat, regime, granularity, irregularity

    # Irregular single-cell coordinates: multi-cell Gaussian-consensus niche graph + feature kNN
    n = adata.n_obs
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    if batch_ids is None:
        k_eff = min(18, max(n - 1, 1))
        dists, idx = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords).kneighbors(coords)
        nbr_idx, nbr_dist = idx[:, 1:], dists[:, 1:]
        sigma = float(np.median(nbr_dist)) + 1e-8
        w = np.exp(-0.5 * (nbr_dist / sigma) ** 2).ravel().astype(np.float32)
        rows = np.repeat(np.arange(n), k_eff)
        cols = nbr_idx.ravel()
    else:
        rows_list, cols_list, w_list = [], [], []
        for b in np.unique(batch_ids):
            b_idx = np.flatnonzero(batch_ids == b)
            kb = min(18, max(len(b_idx) - 1, 0))
            if kb <= 0:
                continue
            d_b, i_b = NearestNeighbors(n_neighbors=kb + 1).fit(coords[b_idx]).kneighbors(coords[b_idx])
            nb_i, nb_d = i_b[:, 1:], d_b[:, 1:]
            sig_b = float(np.median(nb_d)) + 1e-8
            rows_list.append(np.repeat(b_idx, kb))
            cols_list.append(b_idx[nb_i.ravel()])
            w_list.append(np.exp(-0.5 * (nb_d / sig_b) ** 2).ravel().astype(np.float32))
        rows = np.concatenate(rows_list) if rows_list else np.empty(0, dtype=np.intp)
        cols = np.concatenate(cols_list) if cols_list else np.empty(0, dtype=np.intp)
        w = np.concatenate(w_list) if w_list else np.empty(0, dtype=np.float32)
    try:
        cf = pairwise(adata, "consensus_freq")
        if len(rows) > 0:
            c_scores = np.asarray(cf[rows, cols]).ravel() if sp.issparse(cf) else cf[rows, cols]
            w = w * (0.35 + 0.65 * np.asarray(c_scores, dtype=np.float32))
    except KeyError:
        pass
    adj_coord = sp.csr_matrix((w, (rows, cols)), shape=(n, n))
    adj_coord = adj_coord.maximum(adj_coord.T)

    if batch_ids is not None:
        # Preserve multi-slice homologous feature graph constructed in integrate_slices / preprocess
        adj_feat = pairwise(adata, "adj_feat").tocsr(copy=True).astype(np.float32)
    elif "X_pca" in adata.obsm:
        k_feat = min(15, max(n - 1, 1))
        top_f = cosine_topk(adata.obsm["X_pca"], k_feat, block_size=block_size)
        f_rows = np.repeat(np.arange(n), top_f.shape[1])
        adj_feat = sp.csr_matrix(
            (np.ones(len(f_rows), dtype=np.float32), (f_rows, top_f.ravel())), shape=(n, n)
        )
        adj_feat = adj_feat.maximum(adj_feat.T)
    else:
        adj_feat = pairwise(adata, "adj_feat").tocsr(copy=True).astype(np.float32)

    return adj_coord, adj_feat, regime, granularity, irregularity
