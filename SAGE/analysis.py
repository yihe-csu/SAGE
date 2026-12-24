"""Biological interpretability and downstream spatial analysis toolbox for SAGE v2.0.

Provides sparse-safe, zero-R, multi-slice-aware downstream methods leveraging SAGE v2's
posterior probabilities (``domain_prob``), boundary uncertainty (``domain_uncertainty``),
and dual-view fusion weights (``alpha``):

1. ``find_domain_markers``: Fast vectorized Welch's t-test domain markers with BH-FDR,
   specificity scoring, and cross-slice replicability tracking.
2. ``compare_domain_conditions``: Within-domain differential expression across
   developmental stages, treatments, or biological conditions.
3. ``analyze_domain_boundaries`` & ``find_interface_genes``: Spatial transition-zone
   mapping and interface-specific gene discovery between adjacent domains.
4. ``spatial_neighborhood_enrichment``: Within-slice permutation-tested domain-domain
   spatial contact enrichment (macro-architecture z-scores and p-values).
5. ``summarize_spatial_architecture``: Domain-level & per-slice composition, spatial
   compactness, posterior uncertainty, and spatial-vs-transcriptomic gate weights.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from . import _seeds
from ._graphs import spatial_neighbors
from ._lr_db import get_lr_database


def _bh_fdr(pvals):
    """Exact Benjamini-Hochberg FDR adjustment preserving array order."""
    p = np.asarray(pvals, dtype=np.float64)
    n = p.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    p_clean = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    order = np.argsort(p_clean, kind="mergesort")
    ranks = np.arange(1, n + 1, dtype=np.float64)
    scaled = p_clean[order] * (n / ranks)
    adjusted_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    adjusted = np.empty(n, dtype=np.float64)
    adjusted[order] = np.clip(adjusted_sorted, 0.0, 1.0)
    return adjusted


def _get_expr_matrix(adata, layer=None):
    X = adata.layers[layer] if layer is not None else adata.X
    if sp.issparse(X):
        return X.tocsr()
    return np.asarray(X, dtype=np.float64)


def _is_log_scale(X):
    if sp.issparse(X):
        vmax = float(X.data.max()) if X.nnz > 0 else 0.0
    else:
        vmax = float(np.nanmax(X)) if X.size > 0 else 0.0
    return vmax <= 25.0


def _group_moments(X, mask):
    """Sparse-safe mean, unbiased variance, and expressing fraction for a boolean row mask."""
    idx = np.flatnonzero(mask)
    n = idx.size
    n_vars = X.shape[1]
    if n == 0:
        z = np.zeros(n_vars, dtype=np.float64)
        return z, z, z, 0
    sub = X[idx]
    if sp.issparse(sub):
        mean = np.asarray(sub.mean(axis=0), dtype=np.float64).ravel()
        sq_mean = np.asarray(sub.multiply(sub).mean(axis=0), dtype=np.float64).ravel()
        pct = np.asarray(sub.getnnz(axis=0), dtype=np.float64) / n
    else:
        sub_f = np.asarray(sub, dtype=np.float64)
        mean = sub_f.mean(axis=0)
        sq_mean = np.mean(sub_f * sub_f, axis=0)
        pct = np.mean(sub_f > 0, axis=0)
    var = np.maximum(sq_mean - mean * mean, 0.0)
    if n > 1:
        var = var * (n / (n - 1.0))
    return mean, var, pct, n


def _welch_de(X, mask1, mask2, *, log_scale=True):
    """Vectorized sparse-safe Welch's two-sample t-test + log2FC + BH-FDR."""
    m1, v1, pct1, n1 = _group_moments(X, mask1)
    m2, v2, pct2, n2 = _group_moments(X, mask2)
    n_vars = X.shape[1]
    if n1 < 2 or n2 < 2:
        ones = np.ones(n_vars, dtype=np.float64)
        zeros = np.zeros(n_vars, dtype=np.float64)
        return zeros, pct1, pct2, zeros, ones, ones

    if log_scale:
        log2fc = (m1 - m2) / np.log(2.0)
    else:
        log2fc = np.log2((np.maximum(m1, 0.0) + 1e-4) / (np.maximum(m2, 0.0) + 1e-4))

    s1 = v1 / n1
    s2 = v2 / n2
    se2 = s1 + s2
    se = np.sqrt(se2)
    t_stat = np.divide(m1 - m2, se, out=np.zeros(n_vars, dtype=np.float64), where=se > 1e-12)

    denom = (s1 * s1) / max(n1 - 1, 1) + (s2 * s2) / max(n2 - 1, 1)
    df = np.divide(se2 * se2, denom, out=np.full(n_vars, float(n1 + n2 - 2)), where=denom > 1e-24)
    df = np.maximum(df, 1.0)
    pvals = np.where(se > 1e-12, 2.0 * stats.t.sf(np.abs(t_stat), df), 1.0)
    fdr = _bh_fdr(pvals)
    return log2fc, pct1, pct2, t_stat, pvals, fdr


def _build_per_slice_spatial_adj(adata, n_neighbors=6, batch_key=None):
    """Symmetric binary CSR spatial adjacency graph built strictly within each slice."""
    if "spatial" not in adata.obsm:
        raise ValueError("Spatial analysis requires coordinates in adata.obsm['spatial'].")
    batch_ids = (
        adata.obs[batch_key].astype(str).to_numpy()
        if (batch_key is not None and batch_key in adata.obs)
        else None
    )
    nbrs = spatial_neighbors(adata.obsm["spatial"], int(n_neighbors), batch_ids=batch_ids)
    n, k = nbrs.shape
    rows = np.repeat(np.arange(n, dtype=np.intp), k)
    cols = nbrs.ravel()
    valid = cols >= 0
    rows, cols = rows[valid], cols[valid]
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n, n))
    adj = adj.maximum(adj.T)
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj


def find_domain_markers(
    adata,
    domain_key="domain",
    *,
    batch_key=None,
    layer=None,
    n_top=50,
    min_pct=0.05,
    min_logfc=0.25,
    fdr_threshold=0.05,
    store_key="sage_domain_markers",
):
    """Identify domain-specific marker genes (with optional multi-slice replicability).

    Uses vectorized sparse-safe Welch's t-test with Benjamini-Hochberg FDR and a
    composite specificity score ``log2fc * max(pct_in - pct_out, 0)``. When ``batch_key``
    is provided, also quantifies how many slices replicate positive upregulation
    (``n_slices_up`` and ``frac_slices_up``) to distinguish conserved anatomical markers
    from single-slice artifacts.
    """
    if domain_key not in adata.obs:
        raise ValueError(f"Missing domain column {domain_key!r} in adata.obs.")
    X = _get_expr_matrix(adata, layer=layer)
    log_scale = _is_log_scale(X)
    genes = adata.var_names.astype(str).to_numpy()
    domains = adata.obs[domain_key].astype(str).to_numpy()
    uniq_domains = sorted(np.unique(domains), key=lambda x: (len(x), x))

    has_batch = batch_key is not None and batch_key in adata.obs and adata.obs[batch_key].nunique() >= 2
    batch_arr = adata.obs[batch_key].astype(str).to_numpy() if has_batch else None
    uniq_batches = sorted(np.unique(batch_arr)) if has_batch else []

    frames = []
    for dom in uniq_domains:
        in_mask = domains == dom
        out_mask = ~in_mask
        if in_mask.sum() < 2 or out_mask.sum() < 2:
            continue
        log2fc, pct_in, pct_out, t_stat, pvals, fdr = _welch_de(
            X, in_mask, out_mask, log_scale=log_scale
        )
        spec = log2fc * np.maximum(pct_in - pct_out, 0.0)
        keep = (log2fc >= float(min_logfc)) & (pct_in >= float(min_pct)) & (fdr <= float(fdr_threshold))
        cand_idx = np.flatnonzero(keep)
        if cand_idx.size == 0:
            # Fallback: return top positive genes by t_stat if strict thresholds yield none
            pos_idx = np.flatnonzero(log2fc > 0)
            if pos_idx.size == 0:
                continue
            order = pos_idx[np.argsort(-t_stat[pos_idx])[: int(n_top)]]
        else:
            order = cand_idx[np.argsort(-spec[cand_idx])[: int(n_top)]]

        df_dom = pd.DataFrame(
            {
                "domain": dom,
                "gene": genes[order],
                "log2fc": log2fc[order],
                "pct_in": pct_in[order],
                "pct_out": pct_out[order],
                "t_stat": t_stat[order],
                "pval": pvals[order],
                "fdr": fdr[order],
                "specificity": spec[order],
            }
        )

        if has_batch and len(order) > 0:
            X_sub = X[:, order]
            n_tested = 0
            n_up = np.zeros(len(order), dtype=int)
            for b in uniq_batches:
                bm = batch_arr == b
                m_in_b = bm & in_mask
                m_out_b = bm & out_mask
                if m_in_b.sum() >= 2 and m_out_b.sum() >= 2:
                    n_tested += 1
                    mean_in_b, _, _, _ = _group_moments(X_sub, m_in_b)
                    mean_out_b, _, _, _ = _group_moments(X_sub, m_out_b)
                    n_up += (mean_in_b > mean_out_b).astype(int)
            df_dom["n_slices_up"] = n_up
            df_dom["n_slices_tested"] = n_tested
            df_dom["frac_slices_up"] = n_up / max(n_tested, 1)

        frames.append(df_dom)

    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["domain", "gene", "log2fc", "pct_in", "pct_out", "t_stat", "pval", "fdr", "specificity"]
    )
    if store_key is not None:
        adata.uns[store_key] = {
            dom: grp["gene"].tolist() for dom, grp in result.groupby("domain", sort=False)
        }
    return result


def compare_domain_conditions(
    adata,
    condition_key,
    *,
    domain_key="domain",
    group1=None,
    group2=None,
    domains=None,
    layer=None,
    min_cells=10,
    n_top=50,
    fdr_threshold=0.05,
):
    """Test within-domain differential gene expression between two conditions or stages.

    Ideal for developmental sequences (e.g., E9.5 vs E10.5) or case-control cohorts
    after ``SAGE.integrate_slices`` so transcriptional shifts are localized to specific
    matched spatial domains rather than confounded by tissue composition changes.
    """
    if condition_key not in adata.obs:
        raise ValueError(f"Missing condition column {condition_key!r} in adata.obs.")
    if domain_key not in adata.obs:
        raise ValueError(f"Missing domain column {domain_key!r} in adata.obs.")

    cond_arr = adata.obs[condition_key].astype(str).to_numpy()
    uniq_conds = sorted(np.unique(cond_arr))
    if group1 is None or group2 is None:
        if len(uniq_conds) < 2:
            raise ValueError(f"Need at least 2 conditions in obs[{condition_key!r}].")
        group1 = uniq_conds[0] if group1 is None else str(group1)
        group2 = uniq_conds[1] if group2 is None else str(group2)
    else:
        group1, group2 = str(group1), str(group2)

    X = _get_expr_matrix(adata, layer=layer)
    log_scale = _is_log_scale(X)
    genes = adata.var_names.astype(str).to_numpy()
    dom_arr = adata.obs[domain_key].astype(str).to_numpy()
    target_domains = (
        [str(d) for d in domains]
        if domains is not None
        else sorted(np.unique(dom_arr), key=lambda x: (len(x), x))
    )

    frames = []
    for dom in target_domains:
        dm = dom_arr == dom
        m1 = dm & (cond_arr == group1)
        m2 = dm & (cond_arr == group2)
        if m1.sum() < int(min_cells) or m2.sum() < int(min_cells):
            continue
        log2fc, pct1, pct2, t_stat, pvals, fdr = _welch_de(X, m1, m2, log_scale=log_scale)
        sig = np.flatnonzero(fdr <= float(fdr_threshold))
        if sig.size > 0:
            order = sig[np.argsort(-np.abs(t_stat[sig]))[: int(n_top)]]
        else:
            order = np.argsort(-np.abs(t_stat))[: int(n_top)]
        frames.append(
            pd.DataFrame(
                {
                    "domain": dom,
                    "gene": genes[order],
                    "group1": group1,
                    "group2": group2,
                    "n_group1": int(m1.sum()),
                    "n_group2": int(m2.sum()),
                    "log2fc": log2fc[order],
                    "pct_group1": pct1[order],
                    "pct_group2": pct2[order],
                    "t_stat": t_stat[order],
                    "pval": pvals[order],
                    "fdr": fdr[order],
                }
            )
        )

    if not frames:
        return pd.DataFrame(
            columns=[
                "domain", "gene", "group1", "group2", "n_group1", "n_group2",
                "log2fc", "pct_group1", "pct_group2", "t_stat", "pval", "fdr",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def analyze_domain_boundaries(
    adata,
    *,
    domain_key="domain",
    prob_key="domain_prob",
    uncertainty_key="domain_uncertainty",
    batch_key=None,
    n_neighbors=6,
    uncertainty_quantile=0.80,
):
    """Map spatial transition boundaries combining EEE-GMM uncertainty and neighbor mixing.

    Annotates ``adata.obs`` with:
    - ``neighbor_mixing``: fraction of per-slice spatial neighbors in a different domain.
    - ``spatial_transition_score``: composite ``[0, 1]`` boundary score.
    - ``is_boundary``: boolean boundary/interface spot indicator.
    - ``boundary_pair``: canonical ``"A<->B"`` domain pair label (``"interior"`` otherwise).

    Returns a DataFrame summarizing each detected domain-domain interface.
    """
    if domain_key not in adata.obs:
        raise ValueError(f"Missing domain column {domain_key!r} in adata.obs.")
    domains = adata.obs[domain_key].astype(str).to_numpy()
    n = len(domains)
    adj = _build_per_slice_spatial_adj(adata, n_neighbors=n_neighbors, batch_key=batch_key)

    # Compute per-spot neighbor mixing and dominant foreign neighbor domain
    neighbor_mixing = np.zeros(n, dtype=np.float32)
    foreign_dom = np.full(n, "", dtype=object)
    indptr, indices = adj.indptr, adj.indices
    for i in range(n):
        nbrs = indices[indptr[i] : indptr[i + 1]]
        if nbrs.size == 0:
            continue
        diff = nbrs[domains[nbrs] != domains[i]]
        if diff.size > 0:
            neighbor_mixing[i] = diff.size / nbrs.size
            vals, cnts = np.unique(domains[diff], return_counts=True)
            foreign_dom[i] = vals[int(np.argmax(cnts))]

    if uncertainty_key in adata.obs:
        unc = np.asarray(adata.obs[uncertainty_key], dtype=np.float32)
    elif prob_key in adata.obsm:
        probs = np.clip(np.asarray(adata.obsm[prob_key], dtype=np.float64), 1e-12, 1.0)
        k = max(probs.shape[1], 2)
        unc = (-np.sum(probs * np.log(probs), axis=1) / np.log(k)).astype(np.float32)
    else:
        unc = np.zeros(n, dtype=np.float32)

    has_unc = float(np.max(unc)) > 0
    transition_score = (0.5 * neighbor_mixing + 0.5 * unc) if has_unc else neighbor_mixing.copy()
    unc_thr = float(np.quantile(unc, uncertainty_quantile)) if has_unc else 1.0
    is_boundary = (neighbor_mixing > 0) | (has_unc & (unc > unc_thr) & (unc >= 0.25))

    # Build canonical domain pair labels ("A<->B")
    pair_labels = np.full(n, "interior", dtype=object)
    probs_arr = np.asarray(adata.obsm[prob_key], dtype=np.float64) if prob_key in adata.obsm else None
    # Map 1-based GMM column index to sorted domain names if shapes align
    uniq_doms = sorted(np.unique(domains), key=lambda x: (len(x), x))
    for i in np.flatnonzero(is_boundary):
        d1 = domains[i]
        d2 = foreign_dom[i]
        if not d2 and probs_arr is not None and probs_arr.shape[1] == len(uniq_doms):
            top2 = np.argsort(-probs_arr[i])[:2]
            sec_idx = top2[1] if uniq_doms[top2[0]] == d1 else top2[0]
            if probs_arr[i, sec_idx] >= 0.15:
                d2 = uniq_doms[sec_idx]
        if d2 and d2 != d1:
            a, b = sorted((d1, d2), key=lambda x: (len(x), x))
            pair_labels[i] = f"{a}<->{b}"

    adata.obs["neighbor_mixing"] = neighbor_mixing
    adata.obs["spatial_transition_score"] = transition_score.astype(np.float32)
    adata.obs["is_boundary"] = is_boundary
    adata.obs["boundary_pair"] = pd.Categorical(pair_labels)

    rows = []
    for pair in sorted(set(pair_labels) - {"interior"}):
        m = pair_labels == pair
        a, b = pair.split("<->")
        rows.append(
            {
                "boundary_pair": pair,
                "domain_a": a,
                "domain_b": b,
                "n_boundary_spots": int(m.sum()),
                "mean_uncertainty": float(np.mean(unc[m])),
                "mean_neighbor_mixing": float(np.mean(neighbor_mixing[m])),
                "mean_transition_score": float(np.mean(transition_score[m])),
            }
        )
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values("n_boundary_spots", ascending=False).reset_index(drop=True)
    return summary


def find_interface_genes(
    adata,
    domain_a,
    domain_b,
    *,
    domain_key="domain",
    prob_key="domain_prob",
    batch_key=None,
    layer=None,
    n_neighbors=6,
    min_boundary_spots=8,
    n_top=50,
):
    """Discover genes specifically enriched at the physical interface between two domains.

    Tests interface spots touching ``domain_a`` and ``domain_b`` against BOTH the pure
    interior of ``domain_a`` and the pure interior of ``domain_b``, returning genes with
    ``min_log2fc = min(log2fc_vs_a, log2fc_vs_b)`` and ``max_fdr = max(fdr_vs_a, fdr_vs_b)``.
    """
    if domain_key not in adata.obs:
        raise ValueError(f"Missing domain column {domain_key!r} in adata.obs.")
    da, db = str(domain_a), str(domain_b)
    domains = adata.obs[domain_key].astype(str).to_numpy()
    adj = _build_per_slice_spatial_adj(adata, n_neighbors=n_neighbors, batch_key=batch_key)

    mask_a = domains == da
    mask_b = domains == db
    if mask_a.sum() < 2 or mask_b.sum() < 2:
        raise ValueError(f"Both domains {da!r} and {db!r} must have at least 2 spots.")

    # Spots in A touching B, or spots in B touching A
    touches_b = np.asarray(adj @ mask_b.astype(np.float64)).ravel() > 0
    touches_a = np.asarray(adj @ mask_a.astype(np.float64)).ravel() > 0
    interface_mask = (mask_a & touches_b) | (mask_b & touches_a)
    interior_a = mask_a & (~touches_b)
    interior_b = mask_b & (~touches_a)

    if interface_mask.sum() < int(min_boundary_spots):
        return pd.DataFrame(
            columns=[
                "gene", "n_interface", "log2fc_vs_a", "log2fc_vs_b", "min_log2fc",
                "pct_interface", "pct_a", "pct_b", "fdr_vs_a", "fdr_vs_b", "max_fdr",
            ]
        )
    # Fallback if a thin layer has no strict non-touching interior
    if interior_a.sum() < 2:
        interior_a = mask_a
    if interior_b.sum() < 2:
        interior_b = mask_b

    X = _get_expr_matrix(adata, layer=layer)
    log_scale = _is_log_scale(X)
    genes = adata.var_names.astype(str).to_numpy()

    lfc_a, pct_int, pct_a, _, _, fdr_a = _welch_de(X, interface_mask, interior_a, log_scale=log_scale)
    lfc_b, _, pct_b, _, _, fdr_b = _welch_de(X, interface_mask, interior_b, log_scale=log_scale)

    min_lfc = np.minimum(lfc_a, lfc_b)
    max_fdr = np.maximum(fdr_a, fdr_b)
    pos = np.flatnonzero(min_lfc > 0)
    if pos.size == 0:
        order = np.argsort(-min_lfc)[: int(n_top)]
    else:
        score = min_lfc[pos] * np.maximum(pct_int[pos] - 0.5 * (pct_a[pos] + pct_b[pos]), 0.01)
        order = pos[np.argsort(-score)[: int(n_top)]]

    return pd.DataFrame(
        {
            "gene": genes[order],
            "n_interface": int(interface_mask.sum()),
            "log2fc_vs_a": lfc_a[order],
            "log2fc_vs_b": lfc_b[order],
            "min_log2fc": min_lfc[order],
            "pct_interface": pct_int[order],
            "pct_a": pct_a[order],
            "pct_b": pct_b[order],
            "fdr_vs_a": fdr_a[order],
            "fdr_vs_b": fdr_b[order],
            "max_fdr": max_fdr[order],
        }
    )


def spatial_neighborhood_enrichment(
    adata,
    *,
    domain_key="domain",
    batch_key=None,
    n_neighbors=6,
    n_perms=200,
    random_seed=_seeds.DEFAULT_SEED,
    store_key="sage_neighborhood_enrichment",
):
    """Compute within-slice permutation z-scores for spatial domain-domain contacts.

    Quantifies tissue macro-architecture (e.g., cortical laminar adjacency or
    tumor-immune co-localization vs exclusion) via fast sparse matrix multiplications.
    """
    if domain_key not in adata.obs:
        raise ValueError(f"Missing domain column {domain_key!r} in adata.obs.")
    if int(n_perms) < 10:
        raise ValueError("n_perms must be at least 10.")

    adj = _build_per_slice_spatial_adj(adata, n_neighbors=n_neighbors, batch_key=batch_key)
    domains = adata.obs[domain_key].astype(str).to_numpy()
    uniq_doms = sorted(np.unique(domains), key=lambda x: (len(x), x))
    k = len(uniq_doms)
    dom_to_idx = {d: i for i, d in enumerate(uniq_doms)}
    codes = np.array([dom_to_idx[d] for d in domains], dtype=np.intp)
    n = len(codes)

    def _contact_matrix(c_arr):
        H = sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n), c_arr)), shape=(n, k))
        return (H.T @ (adj @ H)).toarray()

    obs = _contact_matrix(codes)

    batch_indices = []
    if batch_key is not None and batch_key in adata.obs:
        b_arr = adata.obs[batch_key].astype(str).to_numpy()
        for b in np.unique(b_arr):
            batch_indices.append(np.flatnonzero(b_arr == b))
    else:
        batch_indices.append(np.arange(n, dtype=np.intp))

    rng = np.random.default_rng(int(random_seed))
    sum_m = np.zeros((k, k), dtype=np.float64)
    sum_m2 = np.zeros((k, k), dtype=np.float64)
    ge_cnt = np.zeros((k, k), dtype=np.int64)
    le_cnt = np.zeros((k, k), dtype=np.int64)
    perm_codes = codes.copy()

    for _ in range(int(n_perms)):
        for idx in batch_indices:
            perm_codes[idx] = rng.permutation(codes[idx])
        m = _contact_matrix(perm_codes)
        sum_m += m
        sum_m2 += m * m
        ge_cnt += m >= obs
        le_cnt += m <= obs

    expected = sum_m / float(n_perms)
    var = np.maximum(sum_m2 / float(n_perms) - expected * expected, 0.0)
    std = np.sqrt(var)
    zscore = np.divide(obs - expected, std, out=np.zeros_like(obs), where=std > 1e-8)
    pval = np.minimum(1.0, (2.0 * np.minimum(ge_cnt, le_cnt) + 1.0) / (float(n_perms) + 1.0))

    res = {
        "zscore": pd.DataFrame(zscore, index=uniq_doms, columns=uniq_doms),
        "observed": pd.DataFrame(obs, index=uniq_doms, columns=uniq_doms),
        "expected": pd.DataFrame(expected, index=uniq_doms, columns=uniq_doms),
        "pval": pd.DataFrame(pval, index=uniq_doms, columns=uniq_doms),
    }
    if store_key is not None:
        adata.uns[store_key] = {
            "domains": uniq_doms,
            "zscore": zscore,
            "observed": obs,
            "expected": expected,
            "pval": pval,
        }
    return res


def summarize_spatial_architecture(
    adata,
    *,
    domain_key="domain",
    batch_key=None,
    n_neighbors=6,
):
    """Summarize domain abundance, spatial compactness, uncertainty, and SAGE v2 fusion gates."""
    if domain_key not in adata.obs:
        raise ValueError(f"Missing domain column {domain_key!r} in adata.obs.")
    domains = adata.obs[domain_key].astype(str).to_numpy()
    uniq_doms = sorted(np.unique(domains), key=lambda x: (len(x), x))
    n = len(domains)

    adj = _build_per_slice_spatial_adj(adata, n_neighbors=n_neighbors, batch_key=batch_key)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    alpha = np.asarray(adata.obsm["alpha"], dtype=np.float64) if "alpha" in adata.obsm else None
    unc = (
        np.asarray(adata.obs["domain_uncertainty"], dtype=np.float64)
        if "domain_uncertainty" in adata.obs
        else None
    )

    rows = []
    for dom in uniq_doms:
        m = domains == dom
        same_nbrs = np.asarray(adj[m] @ m.astype(np.float64)).ravel()
        valid_deg = deg[m] > 0
        compactness = float(np.mean(same_nbrs[valid_deg] / deg[m][valid_deg])) if valid_deg.any() else 0.0
        row = {
            "domain": dom,
            "n_spots": int(m.sum()),
            "proportion": float(m.sum() / max(n, 1)),
            "spatial_compactness": round(compactness, 4),
        }
        if unc is not None:
            row["mean_uncertainty"] = round(float(np.mean(unc[m])), 4)
        if alpha is not None and alpha.shape[1] >= 2:
            row["mean_alpha_spatial"] = round(float(np.mean(alpha[m, 0])), 4)
            row["mean_alpha_feature"] = round(float(np.mean(alpha[m, 1])), 4)
        rows.append(row)

    domain_summary = pd.DataFrame(rows)
    out = {"domain_summary": domain_summary}

    if batch_key is not None and batch_key in adata.obs:
        ct = pd.crosstab(adata.obs[batch_key].astype(str), adata.obs[domain_key].astype(str))
        ct = ct.reindex(columns=uniq_doms, fill_value=0)
        out["slice_counts"] = ct
        out["slice_composition"] = ct.div(ct.sum(axis=1).replace(0, 1), axis=0)
    return out


def score_interface_lr(
    adata,
    domain_a,
    domain_b,
    *,
    domain_key="domain",
    batch_key=None,
    lr_pairs=None,
    species="auto",
    layer=None,
    n_neighbors=6,
    n_perms=200,
    min_edges=10,
    random_seed=_seeds.DEFAULT_SEED,
):
    """Score directional Ligand-Receptor (L-R) signaling across a physical domain-domain interface.

    Tests both ``A->B`` (ligand expressed in ``domain_a``, receptor in ``domain_b``) and
    ``B->A`` directions strictly on physical cross-domain edges of the per-slice spatial graph,
    with permutation z-scores and Benjamini-Hochberg FDR against random edge endpoints.
    """
    if domain_key not in adata.obs:
        raise ValueError(f"Missing domain column {domain_key!r} in adata.obs.")
    da, db = str(domain_a), str(domain_b)
    domains = adata.obs[domain_key].astype(str).to_numpy()
    adj = _build_per_slice_spatial_adj(adata, n_neighbors=n_neighbors, batch_key=batch_key)
    coo = adj.tocoo()

    # Directed edges from A -> B
    ab_mask = (domains[coo.row] == da) & (domains[coo.col] == db)
    u_a = coo.row[ab_mask]
    v_b = coo.col[ab_mask]
    n_edges = len(u_a)
    if n_edges < int(min_edges):
        return pd.DataFrame(
            columns=[
                "direction", "ligand", "receptor", "pathway", "category",
                "score", "zscore", "pval", "fdr", "pct_ligand", "pct_receptor", "n_edges",
            ]
        )

    db_df = (
        lr_pairs.copy()
        if lr_pairs is not None
        else get_lr_database(species=species, var_names=adata.var_names)
    )
    if "pathway" not in db_df.columns:
        db_df["pathway"] = "custom"
    if "category" not in db_df.columns:
        db_df["category"] = "custom"

    var_map = {str(g): i for i, g in enumerate(adata.var_names)}
    valid_rows = []
    for r in db_df.itertuples(index=False):
        li = var_map.get(str(r.ligand))
        ri = var_map.get(str(r.receptor))
        if li is not None and ri is not None:
            valid_rows.append((str(r.ligand), str(r.receptor), str(r.pathway), str(r.category), li, ri))
    if not valid_rows:
        return pd.DataFrame(
            columns=[
                "direction", "ligand", "receptor", "pathway", "category",
                "score", "zscore", "pval", "fdr", "pct_ligand", "pct_receptor", "n_edges",
            ]
        )

    X = _get_expr_matrix(adata, layer=layer)
    # Extract only the compact matrix of active L-R genes (typically ~100-200 columns)
    uniq_gene_idx = sorted({x[4] for x in valid_rows} | {x[5] for x in valid_rows})
    g_pos = {gi: k for k, gi in enumerate(uniq_gene_idx)}
    X_sub = X[:, uniq_gene_idx]
    X_arr = X_sub.toarray().astype(np.float64) if sp.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)

    n_obs = adata.n_obs
    l_cols = np.array([g_pos[x[4]] for x in valid_rows], dtype=np.intp)
    r_cols = np.array([g_pos[x[5]] for x in valid_rows], dtype=np.intp)

    # Observed directional scores on physical A<->B edges
    Xa_L = X_arr[u_a][:, l_cols]
    Xb_R = X_arr[v_b][:, r_cols]
    obs_ab = np.mean(Xa_L * Xb_R, axis=0)
    pct_l_ab = np.mean(Xa_L > 0, axis=0)
    pct_r_ab = np.mean(Xb_R > 0, axis=0)

    Xb_L = X_arr[v_b][:, l_cols]
    Xa_R = X_arr[u_a][:, r_cols]
    obs_ba = np.mean(Xb_L * Xa_R, axis=0)
    pct_l_ba = np.mean(Xb_L > 0, axis=0)
    pct_r_ba = np.mean(Xa_R > 0, axis=0)

    # Vectorized null permutations sampling random tissue edges of same count n_edges
    rng = np.random.default_rng(int(random_seed))
    n_p = int(n_perms)
    m_pairs = len(valid_rows)
    null_sum = np.zeros(m_pairs, dtype=np.float64)
    null_sum2 = np.zeros(m_pairs, dtype=np.float64)
    ge_ab = np.zeros(m_pairs, dtype=np.int64)
    ge_ba = np.zeros(m_pairs, dtype=np.int64)

    all_src = coo.row
    all_dst = coo.col
    n_total_e = len(all_src)
    for _ in range(n_p):
        e_idx = rng.integers(0, n_total_e, size=n_edges)
        su, sv = all_src[e_idx], all_dst[e_idx]
        s_null = np.mean(X_arr[su][:, l_cols] * X_arr[sv][:, r_cols], axis=0)
        null_sum += s_null
        null_sum2 += s_null * s_null
        ge_ab += s_null >= obs_ab
        ge_ba += s_null >= obs_ba

    null_mu = null_sum / float(n_p)
    null_sd = np.sqrt(np.maximum(null_sum2 / float(n_p) - null_mu * null_mu, 0.0))

    records = []
    for direction, obs, pct_l, pct_r, ge in [
        (f"{da}->{db}", obs_ab, pct_l_ab, pct_r_ab, ge_ab),
        (f"{db}->{da}", obs_ba, pct_l_ba, pct_r_ba, ge_ba),
    ]:
        z = np.divide(obs - null_mu, null_sd, out=np.zeros_like(obs), where=null_sd > 1e-10)
        pval = (ge + 1.0) / (float(n_p) + 1.0)
        fdr = _bh_fdr(pval)
        for idx_i, meta in enumerate(valid_rows):
            if obs[idx_i] <= 0:
                continue
            records.append(
                {
                    "direction": direction,
                    "ligand": meta[0],
                    "receptor": meta[1],
                    "pathway": meta[2],
                    "category": meta[3],
                    "score": float(obs[idx_i]),
                    "zscore": float(z[idx_i]),
                    "pval": float(pval[idx_i]),
                    "fdr": float(fdr[idx_i]),
                    "pct_ligand": float(pct_l[idx_i]),
                    "pct_receptor": float(pct_r[idx_i]),
                    "n_edges": int(n_edges),
                }
            )
    if not records:
        return pd.DataFrame(
            columns=[
                "direction", "ligand", "receptor", "pathway", "category",
                "score", "zscore", "pval", "fdr", "pct_ligand", "pct_receptor", "n_edges",
            ]
        )
    df = pd.DataFrame(records).sort_values(["zscore", "score"], ascending=[False, False]).reset_index(drop=True)
    return df


def compute_spatial_gradient(
    adata,
    start_domain,
    end_domain=None,
    *,
    domain_key="domain",
    emb_key="emb_latent_att",
    batch_key=None,
    layer=None,
    n_neighbors=10,
    n_top_genes=50,
):
    """Compute a continuous spatial-latent transition gradient (pseudotime in [0, 1]) & driver genes.

    Solves a harmonic diffusion potential on the combined spatial + latent graph anchored at
    ``start_domain`` (0.0) and ``end_domain`` (1.0), or normalized geodesic latent distance
    from ``start_domain`` when ``end_domain`` is omitted. Stores ``adata.obs['spatial_gradient']``
    and returns top gradient-correlated genes with BH-FDR.
    """
    if domain_key not in adata.obs:
        raise ValueError(f"Missing domain column {domain_key!r} in adata.obs.")
    domains = adata.obs[domain_key].astype(str).to_numpy()
    start_mask = domains == str(start_domain)
    if not start_mask.any():
        raise ValueError(f"start_domain {start_domain!r} not found in adata.obs[{domain_key!r}].")

    adj = _build_per_slice_spatial_adj(adata, n_neighbors=n_neighbors, batch_key=batch_key)
    n = adata.n_obs

    if end_domain is not None:
        end_mask = domains == str(end_domain)
        if not end_mask.any():
            raise ValueError(f"end_domain {end_domain!r} not found in adata.obs[{domain_key!r}].")
        # Solve harmonic boundary-value diffusion u = W u with u(start)=0, u(end)=1
        deg = np.asarray(adj.sum(axis=1)).ravel()
        inv_deg = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        W = sp.diags(inv_deg) @ adj
        u = np.full(n, 0.5, dtype=np.float64)
        u[start_mask] = 0.0
        u[end_mask] = 1.0
        free = ~(start_mask | end_mask)
        for _ in range(150):
            u_new = W @ u
            u[free] = u_new[free]
            u[start_mask] = 0.0
            u[end_mask] = 1.0
        grad = np.clip(u, 0.0, 1.0).astype(np.float32)
    else:
        if emb_key not in adata.obsm:
            raise ValueError(f"Missing embedding {emb_key!r} in adata.obsm.")
        emb = np.asarray(adata.obsm[emb_key], dtype=np.float64)
        centroid = emb[start_mask].mean(axis=0, keepdims=True)
        dist = np.linalg.norm(emb - centroid, axis=1)
        lo, hi = float(np.quantile(dist, 0.01)), float(np.quantile(dist, 0.99))
        grad = np.clip((dist - lo) / max(hi - lo, 1e-8), 0.0, 1.0).astype(np.float32)

    adata.obs["spatial_gradient"] = grad

    # Fast sparse-safe Pearson correlation with every gene
    X = _get_expr_matrix(adata, layer=layer)
    g_c = grad.astype(np.float64) - float(np.mean(grad))
    g_norm = float(np.linalg.norm(g_c))
    n_vars = X.shape[1]
    if g_norm < 1e-12 or n < 3:
        return pd.DataFrame(columns=["gene", "corr", "pval", "fdr"])

    if sp.issparse(X):
        means = np.asarray(X.mean(axis=0), dtype=np.float64).ravel()
        sq_means = np.asarray(X.multiply(X).mean(axis=0), dtype=np.float64).ravel()
        cov = np.asarray(X.T @ g_c, dtype=np.float64).ravel()
        x_norm = np.sqrt(np.maximum(n * (sq_means - means * means), 0.0))
    else:
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = Xc.T @ g_c
        x_norm = np.linalg.norm(Xc, axis=0)

    corr = np.divide(cov, x_norm * g_norm, out=np.zeros(n_vars, dtype=np.float64), where=x_norm > 1e-12)
    corr = np.clip(corr, -0.999999, 0.999999)
    t_val = corr * np.sqrt((n - 2.0) / np.maximum(1.0 - corr * corr, 1e-12))
    pvals = np.where(x_norm > 1e-12, 2.0 * stats.t.sf(np.abs(t_val), df=n - 2), 1.0)
    fdr = _bh_fdr(pvals)

    order = np.argsort(-np.abs(corr))[: int(n_top_genes)]
    genes = adata.var_names.astype(str).to_numpy()
    return pd.DataFrame(
        {
            "gene": genes[order],
            "corr": corr[order],
            "pval": pvals[order],
            "fdr": fdr[order],
        }
    )
