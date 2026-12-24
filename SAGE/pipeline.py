"""High-level one-line SAGE v2.0 single-slice and multi-slice pipelines."""

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch

from . import _seeds
from ._graphs import cosine_topk, spatial_granularity, spatial_tiles_kdtree
from .SAGE import SAGE
from .preprocess import (
    consensus_clustering,
    construct_interaction_KNN,
    genes_selection,
    get_feature,
    optimize_graph_topology,
    topics_selection,
)
from .utils import clustering


def _looks_like_raw_counts(X):
    """Detect raw integer UMI counts even on low-count high-resolution bins (Stereo-seq / Xenium)."""
    import scipy.sparse as sp

    if sp.issparse(X):
        vals = X.data
    else:
        arr = np.asarray(X)
        vals = arr[arr != 0]
    if vals.size == 0:
        return False
    sample = vals[: min(vals.size, 100_000)]
    if float(np.max(sample)) < 5.0 or float(np.min(sample)) < 0.0:
        return False
    return bool(np.allclose(sample, np.round(sample), atol=1e-4))


def _resolve_device(device):
    if device is None or str(device) == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def run_pipeline(
    adata,
    n_clusters="auto",
    *,
    device="auto",
    epochs=600,
    n_hvg=3000,
    n_topics=30,
    consensus_method="auto",
    clustering_method="gmm",
    k_range=(3, 12),
    refinement="auto",
    radius=30,
    architecture="v2",
    random_seed=_seeds.DEFAULT_SEED,
    store_reconstruction=False,
    compute_markers=True,
    preprocess_data=True,
    layer=None,
    copy=False,
    batch_key=None,
    mini_batch="auto",
    tile_size=2048,
    tiles_per_batch=4,
    hmrf_beta="auto",
    cov_shrink=0.0,
    extra_views=None,
    return_trainer=False,
):
    """Run the end-to-end zero-R SAGE v2.0 workflow in one call and return ``AnnData``.

    Parameters
    ----------
    adata : AnnData
        Spatial transcriptomics dataset with coordinates in ``adata.obsm['spatial']``.
    n_clusters : int or "auto", default "auto"
        Number of spatial domains. When ``"auto"`` and ``clustering_method="gmm"``,
        selects ``K`` automatically by maximizing EEE-GMM BIC over ``k_range``.
    device : str or torch.device, default "auto"
        ``"auto"`` picks ``cuda:0`` if available, otherwise ``cpu``.
    clustering_method : {"gmm", "mclust", "leiden", "louvain", "kmeans"}, default "gmm"
        Final domain clustering method. ``"gmm"`` uses pure-Python exact EEE-GMM
        (no R required) and outputs ``domain_prob`` and ``domain_uncertainty``.
    refinement : bool or "auto", default "auto"
        Whether to apply spatial majority voting. ``"auto"`` enables refinement on
        coarse hexagonal capture spots (e.g., Visium) and disables it on fine-resolution
        grids and single-cell tissues so small anatomical structures are preserved.
    """
    if "spatial" not in adata.obsm:
        raise ValueError("run_pipeline requires spatial coordinates in adata.obsm['spatial'].")

    work = adata.copy() if copy else adata
    if layer is not None:
        work.X = work.layers[layer].copy()
    dev = _resolve_device(device)

    if batch_key is not None and batch_key in work.obs and work.obs[batch_key].nunique() >= 2:
        return integrate_slices(
            work,
            n_clusters=n_clusters,
            batch_key=batch_key,
            device=dev,
            epochs=epochs,
            n_hvg=n_hvg,
            clustering_method=clustering_method,
            k_range=k_range,
            refinement=refinement,
            radius=radius,
            mini_batch=mini_batch,
            tile_size=tile_size,
            tiles_per_batch=tiles_per_batch,
            random_seed=random_seed,
            store_reconstruction=store_reconstruction,
            preprocess_data=preprocess_data,
            layer=None,
            hmrf_beta=hmrf_beta,
            cov_shrink=cov_shrink,
            extra_views=extra_views,
            return_trainer=return_trainer,
        )

    # 1. Standard preprocessing if needed
    if preprocess_data:
        is_raw = _looks_like_raw_counts(work.X)
        if is_raw:
            if work.n_vars > 50:
                min_c = min(5, max(1, work.n_obs // 20))
                sc.pp.filter_genes(work, min_cells=min_c)
                sc.pp.filter_genes(work, min_counts=min_c)
            n_top = min(int(n_hvg), work.n_vars)
            if n_top < work.n_vars:
                try:
                    sc.pp.highly_variable_genes(work, flavor="seurat_v3", n_top_genes=n_top)
                except Exception:
                    sc.pp.highly_variable_genes(work, n_top_genes=n_top)
            else:
                work.var["highly_variable"] = True
            sc.pp.normalize_total(work, target_sum=1e4)
            sc.pp.log1p(work)
            n_hvg_sel = int(work.var["highly_variable"].sum())
            n_pcs = min(50, work.n_obs - 1, max(n_hvg_sel - 1, 1))
            sc.pp.pca(
                work,
                n_comps=max(n_pcs, 2),
                mask_var="highly_variable",
                random_state=random_seed,
            )
        else:
            if work.n_vars > 50 and "highly_variable" not in work.var:
                sc.pp.filter_genes(work, min_cells=min(5, max(1, work.n_obs // 20)))
            if "highly_variable" not in work.var:
                n_top = min(int(n_hvg), work.n_vars)
                if n_top < work.n_vars:
                    sc.pp.highly_variable_genes(work, n_top_genes=n_top)
                else:
                    work.var["highly_variable"] = True
            if "X_pca" not in work.obsm:
                n_hvg_sel = int(work.var["highly_variable"].sum())
                n_pcs = min(50, work.n_obs - 1, max(n_hvg_sel - 1, 1))
                sc.pp.pca(
                    work,
                    n_comps=max(n_pcs, 2),
                    mask_var="highly_variable",
                    random_state=random_seed,
                )

    granularity, irregularity, _ = spatial_granularity(work.obsm["spatial"])

    # 2. Zero-R multi-resolution consensus clustering
    if consensus_method == "auto":
        c_method = "gmm" if (granularity < 0.15 and work.n_obs <= 8000) else "leiden"
    else:
        c_method = consensus_method
    res_range = (2, 9, 1) if c_method in {"gmm", "mclust", "kmeans"} else (0.3, 2.3, 0.3)
    pca_dims = min(25, work.obsm["X_pca"].shape[1])
    consensus_clustering(
        work,
        method=c_method,
        resolution_range=res_range,
        n_neighbors=6,
        use_rep="X_pca",
        dims=pca_dims,
        radius=20,
        refinement=(granularity < 0.15),
        consensus_mode="auto",
        random_seed=random_seed,
    )

    # 3. GPU-accelerated NMF topic modeling & HSG selection
    # For ultra-large tissues (> 30k spots), run topic/HSG discovery on a spatially stratified
    # 20k subsample and project the selected HSGs back to the full matrix for fast O(N) scaling.
    eff_topics = min(int(n_topics), work.n_obs - 1, work.n_vars)
    if eff_topics >= 2 and work.n_vars > 50:
        n_genes = min(int(n_hvg), work.n_vars)
        if work.n_obs > 30_000:
            tiles = spatial_tiles_kdtree(work.obsm["spatial"], target_size=1024)
            rng_sub = np.random.default_rng(int(random_seed))
            per_tile = max(1, 20_000 // max(len(tiles), 1))
            sub_idx = np.sort(
                np.concatenate(
                    [
                        t if len(t) <= per_tile else rng_sub.choice(t, size=per_tile, replace=False)
                        for t in tiles
                    ]
                )
            )
            sub_ad = work[sub_idx].copy()
            topics_selection(sub_ad, n_topics=eff_topics, device=dev)
            genes_selection(sub_ad, n_genes=n_genes, compute_markers=compute_markers)
            work.var["HSG"] = sub_ad.var["HSG"].reindex(work.var_names, fill_value=False).to_numpy()
            if "genes_mri" in sub_ad.var:
                work.var["genes_mri"] = sub_ad.var["genes_mri"].reindex(work.var_names).to_numpy()
            if "marker_genes_all_dict" in sub_ad.uns:
                work.uns["marker_genes_all_dict"] = sub_ad.uns["marker_genes_all_dict"]
            get_feature(work)
        else:
            topics_selection(work, n_topics=eff_topics, device=dev)
            genes_selection(work, n_genes=n_genes, compute_markers=compute_markers)
            get_feature(work)
    else:
        work.var["HSG"] = True
        get_feature(work)

    # 4. Graph topology optimization
    optimize_graph_topology(work, n_neig_coord=6, cut_side_thr=0.3, min_neighbor=2, n_neig_feat=15)

    # 5. SAGE v2 training
    trainer = SAGE(
        work,
        device=dev,
        epochs=epochs,
        random_seed=random_seed,
        architecture=architecture,
        store_reconstruction=store_reconstruction,
        mini_batch=mini_batch,
        tile_size=tile_size,
        tiles_per_batch=tiles_per_batch,
        extra_views=extra_views,
    )
    result = trainer.train()

    # 6. Final clustering (+ boundary uncertainty & optional BIC auto-K)
    do_refine = (granularity < 0.15) if refinement == "auto" else bool(refinement)
    eff_radius = min(int(radius), max(1, work.n_obs // 10))
    clustering(
        result,
        result.obsm["emb_latent_att"],
        method=clustering_method,
        n_clusters=n_clusters,
        radius=eff_radius,
        refinement=do_refine,
        k_range=k_range,
        hmrf_beta=hmrf_beta,
        cov_shrink=cov_shrink,
    )
    return (result, trainer) if return_trainer else result


def _align_slice_genes(slices):
    """Align shared genes across slices, falling back to var['gene_ids'] if gene symbols mismatch."""
    aligned = []
    for a in slices:
        sub = a.copy()
        sub.var_names_make_unique()
        aligned.append(sub)

    common = set(aligned[0].var_names)
    for sub in aligned[1:]:
        common &= set(sub.var_names)

    if len(common) < 100 and all("gene_ids" in sub.var for sub in aligned):
        for sub in aligned:
            sub.var["original_var_name"] = sub.var_names.astype(str)
            sub.var_names = sub.var["gene_ids"].astype(str)
            sub.var_names_make_unique()
        common = set(aligned[0].var_names)
        for sub in aligned[1:]:
            common &= set(sub.var_names)
    elif len(common) < 100:
        # Handle mixed Ensembl var_names in some slices and var['gene_ids'] in others
        rekeyed = []
        for sub in aligned:
            if "gene_ids" in sub.var:
                s2 = sub.copy()
                s2.var_names = s2.var["gene_ids"].astype(str)
                s2.var_names_make_unique()
                rekeyed.append(s2)
            else:
                rekeyed.append(sub)
        common_alt = set(rekeyed[0].var_names)
        for sub in rekeyed[1:]:
            common_alt &= set(sub.var_names)
        if len(common_alt) > len(common):
            aligned, common = rekeyed, common_alt

    if len(common) == 0:
        raise ValueError("No overlapping genes found across slices.")
    shared = sorted(common)
    return [sub[:, shared].copy() for sub in aligned]


def integrate_slices(
    adatas,
    n_clusters="auto",
    *,
    batch_key="batch",
    slice_names=None,
    device="auto",
    epochs=600,
    n_hvg=3000,
    n_pcs=30,
    n_neig_coord=6,
    n_neig_feat=15,
    clustering_method="gmm",
    k_range=(3, 12),
    refinement="auto",
    radius=30,
    mini_batch="auto",
    tile_size=2048,
    tiles_per_batch=4,
    random_seed=_seeds.DEFAULT_SEED,
    store_reconstruction=False,
    preprocess_data=True,
    layer=None,
    cross_batch_pull=0.0,
    hmrf_beta="auto",
    cov_shrink=0.0,
    extra_views=None,
    return_trainer=False,
):
    """Jointly integrate multiple spatial transcriptomics slices (multi-section / 3D / multi-donor).

    Builds strictly per-slice block-diagonal spatial graphs, a dense cross-slice homologous
    feature graph from per-slice z-scored PCA, and trains SAGE v2 with a Conditional Batch-Bias
    Decoder (``CondBatchDecoder``) and within-batch Debiased InfoNCE. Automatically activates
    spatial-tile mini-batch training when combined spots exceed 20,000, and applies spatial
    label refinement strictly per slice.

    Parameters
    ----------
    adatas : list of AnnData, dict[str, AnnData], or concatenated AnnData
        Multiple spatial slices, or a single concatenated ``AnnData`` containing ``batch_key``.
    n_clusters : int or "auto", default "auto"
        Shared number of spatial domains across all slices.
    batch_key : str, default "batch"
        Column in ``adata.obs`` identifying tissue slices.
    """
    dev = _resolve_device(device)

    if isinstance(adatas, dict):
        names = list(adatas.keys())
        slices = [adatas[k] for k in names]
    elif isinstance(adatas, (list, tuple)):
        slices = list(adatas)
        names = list(slice_names) if slice_names is not None else [f"slice_{i}" for i in range(len(slices))]
    else:
        slices = None
        work = adatas.copy()
        if batch_key not in work.obs:
            raise ValueError(f"Concatenated AnnData must contain adata.obs[{batch_key!r}].")

    if slices is not None:
        if len(slices) < 2:
            raise ValueError("integrate_slices requires at least 2 slices.")
        for i, s in enumerate(slices):
            if "spatial" not in s.obsm:
                raise ValueError(f"Slice {names[i]!r} is missing adata.obsm['spatial'].")
        aligned = _align_slice_genes(slices)
        if layer is not None:
            for s in aligned:
                s.X = s.layers[layer].copy()
        work = ad.concat(aligned, label=batch_key, keys=names, index_unique="-", join="inner")
        for s in aligned:
            if "gene_ids" in s.var:
                work.var["gene_ids"] = s[:, work.var_names].var["gene_ids"].astype(str).to_numpy()
                break
    else:
        if "spatial" not in work.obsm:
            raise ValueError("integrate_slices requires spatial coordinates in adata.obsm['spatial'].")
        if layer is not None:
            work.X = work.layers[layer].copy()

    work.obs[batch_key] = work.obs[batch_key].astype(str).astype("category")
    if work.obs[batch_key].nunique() < 2:
        raise ValueError(f"integrate_slices requires at least 2 distinct values in obs[{batch_key!r}].")

    # 1. Per-slice normalization & shared HVG selection
    if preprocess_data:
        raw_counts = _looks_like_raw_counts(work.X)
        n_top = min(int(n_hvg), work.n_vars)
        if raw_counts:
            if work.n_vars > 50:
                sc.pp.filter_genes(work, min_cells=min(5, max(1, work.n_obs // 50)))
                n_top = min(int(n_hvg), work.n_vars)
            if n_top < work.n_vars:
                try:
                    sc.pp.highly_variable_genes(
                        work, flavor="seurat_v3", n_top_genes=n_top, batch_key=batch_key
                    )
                except Exception:
                    sc.pp.highly_variable_genes(work, flavor="seurat_v3", n_top_genes=n_top)
            else:
                work.var["highly_variable"] = True
            sc.pp.normalize_total(work, target_sum=1e4)
            sc.pp.log1p(work)
        else:
            # For already log-normalized matrices, rank genes by mean within-slice variance
            # to retain spatially structured markers rather than ultra-sparse dispersion noise.
            if n_top < work.n_vars:
                X_mat = work.X.tocsr() if sp.issparse(work.X) else np.asarray(work.X, dtype=np.float32)
                b_vals = work.obs[batch_key].to_numpy()
                var_acc = np.zeros(work.n_vars, dtype=np.float64)
                n_b = 0
                for b in np.unique(b_vals):
                    m = b_vals == b
                    if int(m.sum()) < 2:
                        continue
                    sub = X_mat[m]
                    if sp.issparse(sub):
                        mu = np.asarray(sub.mean(axis=0)).ravel()
                        mu2 = np.asarray(sub.power(2).mean(axis=0)).ravel()
                        var_acc += np.maximum(mu2 - mu * mu, 0.0)
                    else:
                        var_acc += np.var(sub, axis=0)
                    n_b += 1
                var_score = var_acc / max(n_b, 1)
                top_idx = np.argsort(var_score)[::-1][:n_top]
                hvg_sel = np.zeros(work.n_vars, dtype=bool)
                hvg_sel[top_idx] = True
                work.var["highly_variable"] = hvg_sel
            else:
                work.var["highly_variable"] = True
    elif "highly_variable" not in work.var:
        work.var["highly_variable"] = True

    hvg_mask = work.var["highly_variable"].to_numpy(dtype=bool)
    X_hvg = work[:, hvg_mask].X
    X_feat = X_hvg.toarray().astype(np.float32, copy=False) if sp.issparse(X_hvg) else np.asarray(X_hvg, dtype=np.float32)
    work.obsm["feat"] = X_feat
    work.var["HSG"] = hvg_mask

    # 2. Global PCA + per-slice z-scored PCA for homologous cross-slice alignment
    eff_pcs = min(int(n_pcs), work.n_obs - 1, max(X_feat.shape[1] - 1, 1))
    sc.pp.pca(work, n_comps=max(eff_pcs, 2), mask_var="highly_variable", random_state=random_seed)
    pca_raw = np.asarray(work.obsm["X_pca"], dtype=np.float32)
    pca_z = np.empty_like(pca_raw)
    batch_arr = work.obs[batch_key].to_numpy()
    for b in np.unique(batch_arr):
        m = batch_arr == b
        sub = pca_raw[m]
        std = sub.std(axis=0, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        pca_z[m] = (sub - sub.mean(axis=0, keepdims=True)) / std
    work.obsm["X_pca_z"] = pca_z

    # 3. Block-diagonal per-slice spatial graph + dense cross-slice homologous feature graph
    construct_interaction_KNN(work, n_neighbors=n_neig_coord, batch_key=batch_key)
    work.obsp["adj_opt"] = work.obsp["adj"].tocsr()

    k_feat = min(int(n_neig_feat), max(work.n_obs - 1, 1))
    top_f = cosine_topk(pca_z, k_feat, random_state=random_seed)
    f_rows = np.repeat(np.arange(work.n_obs), top_f.shape[1])
    adj_feat = sp.csr_matrix(
        (np.ones(len(f_rows), dtype=np.float32), (f_rows, top_f.ravel())),
        shape=(work.n_obs, work.n_obs),
    )
    work.obsp["adj_feat"] = adj_feat.maximum(adj_feat.T)

    # Fast batch-aligned initial pre_domain for cross-view debiasing
    sc.pp.neighbors(
        work,
        use_rep="X_pca_z",
        n_neighbors=min(15, work.n_obs - 1),
        key_added="sage_multi_init",
        random_state=random_seed,
    )
    try:
        sc.tl.leiden(
            work,
            resolution=0.8,
            random_state=random_seed,
            neighbors_key="sage_multi_init",
            flavor="igraph",
            n_iterations=2,
            directed=False,
        )
    except Exception:
        sc.tl.leiden(work, resolution=0.8, random_state=random_seed, neighbors_key="sage_multi_init")
    work.obs["pre_domain"] = work.obs["leiden"].astype("category")

    # 4. Joint Multi-Slice SAGE v2 training (auto mini-batch when combined N > 20,000)
    trainer = SAGE(
        work,
        device=dev,
        epochs=epochs,
        random_seed=random_seed,
        architecture="v2",
        store_reconstruction=store_reconstruction,
        batch_key=batch_key,
        mini_batch=mini_batch,
        tile_size=tile_size,
        tiles_per_batch=tiles_per_batch,
        cross_batch_pull=cross_batch_pull,
        extra_views=extra_views,
    )
    result = trainer.train()

    # 5. Joint EEE-GMM clustering + per-slice spatial refinement
    uniq_b, cnts_b = np.unique(batch_arr, return_counts=True)
    ref_coords = result.obsm["spatial"][batch_arr == uniq_b[np.argmax(cnts_b)]]
    granularity, _, _ = spatial_granularity(ref_coords)
    do_refine = (granularity < 0.15) if refinement == "auto" else bool(refinement)
    min_slice_n = int(np.min(cnts_b))
    eff_radius = min(int(radius), max(1, min_slice_n // 10))

    clustering(
        result,
        result.obsm["emb_latent_att"],
        method=clustering_method,
        n_clusters=n_clusters,
        radius=eff_radius,
        refinement=do_refine,
        k_range=k_range,
        batch_key=batch_key,
        hmrf_beta=hmrf_beta,
        cov_shrink=cov_shrink,
    )
    return (result, trainer) if return_trainer else result
