"""Inductive Query-to-Reference Spatial Mapping, OOD Lesion Detection & Expression Denoising.

Enables zero-shot transfer of a pretrained SAGE v2.0 spatial atlas onto unseen patient
sections or query biopsies in < 2 seconds without retraining, while quantifying
out-of-distribution (OOD) Mahalanobis anomalies and producing batch-corrected denoised
gene expression.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.neighbors import NearestNeighbors
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from ._graphs import (
    cosine_topk,
    expand_khop_halo,
    induced_subgraph_csr,
    spatial_granularity,
    spatial_neighbors,
    spatial_tiles_kdtree,
)
from .model import SAGEv2Model


def _looks_like_raw(X):
    vals = X.data if sp.issparse(X) else np.asarray(X)[np.asarray(X) != 0]
    if vals.size == 0:
        return False
    sample = vals[: min(vals.size, 100_000)]
    if float(np.max(sample)) < 5.0 or float(np.min(sample)) < 0.0:
        return False
    return bool(np.allclose(sample, np.round(sample), atol=1e-4))


def fit_reference_gmm_stats(embeddings, labels, *, reg_covar=1e-5):
    """Compute tied full-covariance (EEE) Gaussian statistics and OOD thresholds from a reference."""
    X = np.asarray(embeddings, dtype=np.float64)
    lbl = np.asarray(labels, dtype=str)
    if X.ndim != 2 or len(X) != len(lbl) or len(X) < 2:
        raise ValueError("Reference embeddings and labels must be aligned with at least 2 spots.")
    n, d = X.shape
    domain_names = sorted(np.unique(lbl).tolist(), key=lambda s: (len(s), s))
    k = len(domain_names)

    means = np.zeros((k, d), dtype=np.float64)
    weights = np.zeros(k, dtype=np.float64)
    cov_sum = np.zeros((d, d), dtype=np.float64)
    for i, dom in enumerate(domain_names):
        m = lbl == dom
        sub = X[m]
        weights[i] = sub.shape[0] / float(n)
        means[i] = sub.mean(axis=0)
        diff = sub - means[i]
        cov_sum += diff.T @ diff

    cov = cov_sum / float(n)
    cov = 0.5 * (cov + cov.T) + reg_covar * np.eye(d, dtype=np.float64)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(cov + 1e-3 * np.eye(d, dtype=np.float64))
    log_det = float(2.0 * np.sum(np.log(np.diag(L))))

    # Calibrate reference Mahalanobis distance distribution for OOD anomaly detection
    _, _, _, mahal = _score_eee_gaussian(X, means, L, log_det, weights)
    return {
        "domain_names": domain_names,
        "means": means.astype(np.float64),
        "cov_chol": L.astype(np.float64),
        "log_det": log_det,
        "weights": weights.astype(np.float64),
        "mahal_mean": float(np.mean(mahal)),
        "mahal_std": float(max(np.std(mahal), 1e-6)),
        "mahal_q95": float(np.quantile(mahal, 0.95)),
        "mahal_q99": float(np.quantile(mahal, 0.99)),
    }


def _score_eee_gaussian(X, means, L, log_det, weights):
    """Evaluate exact EEE-GMM posteriors, entropy uncertainty, and min Mahalanobis distance."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    k = means.shape[0]
    const = -0.5 * d * np.log(2.0 * np.pi)
    Y = np.linalg.solve(L, X.T)
    M = np.linalg.solve(L, means.T)
    y2 = np.sum(Y * Y, axis=0, keepdims=True).T
    m2 = np.sum(M * M, axis=0, keepdims=True)
    sq_dist = np.maximum(y2 + m2 - 2.0 * (Y.T @ M), 0.0)
    mahal = np.sqrt(np.min(sq_dist, axis=1))

    log_prob = const - 0.5 * log_det - 0.5 * sq_dist + np.log(np.maximum(weights, 1e-15))[None, :]
    max_lp = np.max(log_prob, axis=1, keepdims=True)
    log_sum = max_lp + np.log(np.sum(np.exp(log_prob - max_lp), axis=1, keepdims=True))
    probs = np.exp(log_prob - log_sum)
    pred_idx = np.argmax(probs, axis=1)
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    uncertainty = np.clip(entropy / max(np.log(max(k, 2)), 1e-8), 0.0, 1.0)
    return pred_idx, probs.astype(np.float32), uncertainty.astype(np.float32), mahal.astype(np.float32)


def _extract_reference_genes(adata_ref):
    if "HSG" in adata_ref.var:
        mask = adata_ref.var["HSG"].to_numpy(dtype=bool)
    elif "highly_variable" in adata_ref.var:
        mask = adata_ref.var["highly_variable"].to_numpy(dtype=bool)
    else:
        mask = np.ones(adata_ref.n_vars, dtype=bool)
    if not mask.any():
        mask = np.ones(adata_ref.n_vars, dtype=bool)
    genes = adata_ref.var_names[mask].astype(str).tolist()
    gene_ids = (
        adata_ref.var["gene_ids"].to_numpy()[mask].astype(str).tolist()
        if "gene_ids" in adata_ref.var
        else None
    )
    return genes, gene_ids


def build_reference_bundle(trainer, adata_ref=None, *, domain_key="domain"):
    """Package a trained SAGE v2 model + gene list + EEE-GMM stats into a portable dict."""
    if trainer.model is None or trainer.architecture != "v2":
        raise ValueError("Reference bundle requires a trained SAGE v2 model.")
    ref = trainer.adata if adata_ref is None else adata_ref
    if domain_key not in ref.obs:
        raise ValueError(f"Missing domain labels {domain_key!r} in reference adata.obs.")
    if "emb_latent_att" not in ref.obsm:
        raise ValueError("Missing reference embeddings in adata.obsm['emb_latent_att'].")

    hsg_genes, hsg_gene_ids = _extract_reference_genes(ref)
    if len(hsg_genes) != trainer.dim_input:
        raise ValueError(
            f"Reference gene count ({len(hsg_genes)}) does not match model dim_input ({trainer.dim_input})."
        )
    gmm_stats = fit_reference_gmm_stats(ref.obsm["emb_latent_att"], ref.obs[domain_key])
    model_cfg = {
        "dim_in_features": int(trainer.dim_input),
        "dim_hid_features": int(trainer.dim_hid),
        "dim_out_features": int(trainer.dim_output),
        "n_batches": int(trainer.n_batches) if trainer.n_batches > 1 else None,
        "gpr_init_logits": (
            trainer.model.encode_gcn_coord.hop_logits.detach().cpu().tolist()
            if trainer.model.encode_gcn_coord.hop_logits is not None
            else None
        ),
        "use_niche_dispersion": bool(getattr(trainer.model, "use_niche_dispersion", False)),
    }
    return {
        "model_state": {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()},
        "model_config": model_cfg,
        "hsg_genes": hsg_genes,
        "hsg_gene_ids": hsg_gene_ids,
        "gmm_stats": gmm_stats,
        "regime": trainer.regime,
        "spatial_granularity": float(trainer.spatial_granularity),
        "spatial_irregularity": float(trainer.spatial_irregularity),
    }


def save_reference(trainer, path, adata_ref=None, *, domain_key="domain"):
    """Save a self-contained SAGE v2 reference atlas bundle (.pt) for zero-shot query mapping."""
    bundle = build_reference_bundle(trainer, adata_ref=adata_ref, domain_key=domain_key)
    torch.save(bundle, path)
    return bundle


def load_reference(path):
    """Load a saved SAGE v2 reference atlas bundle."""
    return torch.load(path, map_location="cpu", weights_only=False)


def _align_query_matrix(adata_query, ref_genes, *, ref_gene_ids=None, layer=None, preprocess_query=True):
    import scanpy as sc

    q = adata_query.copy()
    if layer is not None:
        q.X = q.layers[layer].copy()
    if preprocess_query and _looks_like_raw(q.X):
        sc.pp.normalize_total(q, target_sum=1e4)
        sc.pp.log1p(q)
    q.var_names_make_unique()

    # Collect candidate query identifier namespaces (var_names + common symbol/Ensembl alias columns)
    q_maps = [{str(g): i for i, g in enumerate(q.var_names.astype(str))}]
    for col in ("gene_ids", "gene_symbol", "symbol", "feature_name", "gene_name"):
        if col in q.var:
            q_maps.append({str(g): i for i, g in enumerate(q.var[col].astype(str))})

    ref_lists = [list(ref_genes)]
    if ref_gene_ids is not None and len(ref_gene_ids) == len(ref_genes):
        ref_lists.append(list(ref_gene_ids))

    best_overlap = -1
    best_ref = ref_lists[0]
    best_map = q_maps[0]
    for rlist in ref_lists:
        for qmap in q_maps:
            ov = sum(1 for g in rlist if g in qmap)
            if ov > best_overlap:
                best_overlap = ov
                best_ref = rlist
                best_map = qmap

    n_obs = q.n_obs
    n_ref = len(best_ref)
    X_q = q.X.tocsc() if sp.issparse(q.X) else np.asarray(q.X, dtype=np.float32)
    X_aligned = np.zeros((n_obs, n_ref), dtype=np.float32)
    matched = 0
    for j, g in enumerate(best_ref):
        idx = best_map.get(g)
        if idx is not None:
            col = X_q[:, idx]
            X_aligned[:, j] = col.toarray().ravel() if sp.issparse(col) else np.asarray(col, dtype=np.float32).ravel()
            matched += 1
    return X_aligned, matched / max(n_ref, 1)


def _build_query_graphs(coords, X_feat, *, n_neig_coord=6, n_neig_feat=15, random_state=42):
    n = len(coords)
    _, irreg, _ = spatial_granularity(coords)
    if irreg >= 0.25:
        k_c = min(18, max(n - 1, 1))
        dists, idx = NearestNeighbors(n_neighbors=k_c + 1).fit(coords).kneighbors(coords)
        nbr_i, nbr_d = idx[:, 1:], dists[:, 1:]
        sigma = float(np.median(nbr_d)) + 1e-8
        w = np.exp(-0.5 * (nbr_d / sigma) ** 2).ravel().astype(np.float32)
        rows = np.repeat(np.arange(n), k_c)
        adj_c = sp.csr_matrix((w, (rows, nbr_i.ravel())), shape=(n, n))
    else:
        nbr_i = spatial_neighbors(coords, min(int(n_neig_coord), max(n - 1, 1)))
        rows = np.repeat(np.arange(n), nbr_i.shape[1])
        adj_c = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, nbr_i.ravel())), shape=(n, n))
    adj_c = adj_c.maximum(adj_c.T)

    # Fast PCA on query features for feature kNN graph
    k_f = min(int(n_neig_feat), max(n - 1, 1))
    from sklearn.decomposition import PCA

    n_pcs = min(30, n - 1, max(X_feat.shape[1] - 1, 1))
    if n_pcs >= 2 and X_feat.shape[1] > 32:
        q_pca = PCA(n_components=n_pcs, random_state=random_state).fit_transform(X_feat)
    else:
        q_pca = X_feat
    top_f = cosine_topk(q_pca, k_f, random_state=random_state)
    f_rows = np.repeat(np.arange(n), top_f.shape[1])
    adj_f = sp.csr_matrix((np.ones(len(f_rows), dtype=np.float32), (f_rows, top_f.ravel())), shape=(n, n))
    adj_f = adj_f.maximum(adj_f.T)
    return adj_c, adj_f


def _csr_to_ei_ew(adj, device):
    csr = adj.tocsr(copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    coo = csr.tocoo()
    mask = coo.data > 0
    return (
        torch.as_tensor(np.stack((coo.row[mask], coo.col[mask])), dtype=torch.long, device=device),
        torch.as_tensor(coo.data[mask], dtype=torch.float32, device=device),
    )


def map_query_to_reference(
    adata_query,
    reference,
    adata_ref=None,
    *,
    domain_key="domain",
    device="auto",
    n_neig_coord=6,
    n_neig_feat=15,
    ood_z_threshold=2.5,
    preprocess_query=True,
    layer=None,
    copy=True,
    random_state=42,
):
    """Inductively project an unseen query tissue onto a pretrained SAGE v2 reference atlas.

    Zero retraining required: aligns genes, constructs query spatial/feature graphs, runs a
    single encoder forward pass (automatically halo-chunked if ``n_obs > 20,000``), transfers
    domain labels & posteriors via the frozen reference ``EEE-GMM``, and computes standardized
    Mahalanobis out-of-distribution scores (``ood_score``, ``is_ood``) to flag novel or
    pathological regions absent from the reference.
    """
    if "spatial" not in adata_query.obsm:
        raise ValueError("map_query_to_reference requires adata_query.obsm['spatial'].")

    if isinstance(reference, dict) and "model_state" in reference:
        bundle = reference
    elif isinstance(reference, str):
        bundle = load_reference(reference)
    else:
        bundle = build_reference_bundle(reference, adata_ref=adata_ref, domain_key=domain_key)

    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if (device is None or str(device) == "auto")
        else torch.device(device)
    )
    cfg = bundle["model_config"]
    model = SAGEv2Model(
        cfg["dim_in_features"],
        cfg["dim_hid_features"],
        cfg["dim_out_features"],
        dropout=0.0,
        gpr_init_logits=cfg.get("gpr_init_logits"),
        n_batches=cfg.get("n_batches"),
        use_niche_dispersion=bool(cfg.get("use_niche_dispersion", False)),
    ).to(dev)
    model.load_state_dict(bundle["model_state"])
    model.eval()

    q = adata_query.copy() if copy else adata_query
    X_aligned, overlap_frac = _align_query_matrix(
        q,
        bundle["hsg_genes"],
        ref_gene_ids=bundle.get("hsg_gene_ids"),
        layer=layer,
        preprocess_query=preprocess_query,
    )
    coords = np.asarray(q.obsm["spatial"], dtype=np.float64)
    adj_c, adj_f = _build_query_graphs(
        coords, X_aligned, n_neig_coord=n_neig_coord, n_neig_feat=n_neig_feat, random_state=random_state
    )
    adj_comb = (adj_c + adj_f).tocsr()
    n_obs = q.n_obs
    out_dim = int(cfg["dim_out_features"])

    with torch.no_grad():
        if n_obs > 20_000:
            tiles = spatial_tiles_kdtree(coords, target_size=2048)
            emb_att = np.empty((n_obs, out_dim), dtype=np.float32)
            alpha_arr = np.empty((n_obs, 2), dtype=np.float32)
            for start in range(0, len(tiles), 4):
                seed_nodes = np.unique(np.concatenate(tiles[start : start + 4]))
                halo, seed_pos = expand_khop_halo(adj_c, seed_nodes, hops=1)
                xb = torch.as_tensor(X_aligned[halo], dtype=torch.float32, device=dev)
                c_ei, c_ew = _csr_to_ei_ew(induced_subgraph_csr(adj_c, halo), dev)
                f_ei, f_ew = _csr_to_ei_ew(induced_subgraph_csr(adj_f, halo), dev)
                cb_ei, cb_ew = _csr_to_ei_ew(induced_subgraph_csr(adj_comb, halo), dev)
                ng = (
                    gcn_norm(c_ei, c_ew, num_nodes=len(halo), dtype=xb.dtype),
                    gcn_norm(f_ei, f_ew, num_nodes=len(halo), dtype=xb.dtype),
                    gcn_norm(cb_ei, cb_ew, num_nodes=len(halo), dtype=xb.dtype),
                )
                out = model(xb, ng, reconstruct=False)
                emb_att[seed_nodes] = out["emb_latent_att"].detach().cpu().numpy()[seed_pos]
                alpha_arr[seed_nodes] = out["alpha"].detach().cpu().numpy()[seed_pos]
        else:
            xb = torch.as_tensor(X_aligned, dtype=torch.float32, device=dev)
            c_ei, c_ew = _csr_to_ei_ew(adj_c, dev)
            f_ei, f_ew = _csr_to_ei_ew(adj_f, dev)
            cb_ei, cb_ew = _csr_to_ei_ew(adj_comb, dev)
            ng = (
                gcn_norm(c_ei, c_ew, num_nodes=n_obs, dtype=xb.dtype),
                gcn_norm(f_ei, f_ew, num_nodes=n_obs, dtype=xb.dtype),
                gcn_norm(cb_ei, cb_ew, num_nodes=n_obs, dtype=xb.dtype),
            )
            out = model(xb, ng, reconstruct=False)
            emb_att = out["emb_latent_att"].detach().cpu().numpy()
            alpha_arr = out["alpha"].detach().cpu().numpy()

    gmm = bundle["gmm_stats"]
    pred_idx, probs, unc, mahal = _score_eee_gaussian(
        emb_att, gmm["means"], gmm["cov_chol"], gmm["log_det"], gmm["weights"]
    )
    dom_names = gmm["domain_names"]
    pred_labels = [dom_names[i] for i in pred_idx]
    ood_z = ((mahal - gmm["mahal_mean"]) / max(gmm["mahal_std"], 1e-6)).astype(np.float32)
    is_ood = (mahal > gmm["mahal_q99"]) | (ood_z > float(ood_z_threshold))

    q.obsm["emb_latent_att"] = emb_att
    q.obsm["alpha"] = alpha_arr
    q.obsm["domain_prob"] = probs
    q.obs["domain"] = pd.Categorical(pred_labels, categories=dom_names)
    q.obs["domain_uncertainty"] = unc
    q.obs["mahalanobis_dist"] = mahal
    q.obs["ood_score"] = ood_z
    q.obs["is_ood"] = is_ood
    q.uns["sage_query_mapping"] = {
        "gene_overlap_frac": round(float(overlap_frac), 4),
        "reference_domains": dom_names,
        "ood_fraction": round(float(np.mean(is_ood)), 4),
        "mahal_q99_ref": round(float(gmm["mahal_q99"]), 4),
    }
    return q


def denoise_expression(
    trainer,
    adata=None,
    *,
    batch_index=None,
    obsm_key="sage_denoised",
    clip_nonnegative=True,
):
    """Reconstruct batch-corrected, spatially denoised expression from a trained SAGE v2 decoder.

    For multi-slice ``CondBatchDecoder`` models, ``batch_index=None`` removes slice-specific
    additive technical biases (setting batch bias to zero) so reconstructed profiles are directly
    comparable across donors and slices. Supports both full-batch and halo-chunked mini-batch.
    """
    if trainer.model is None or trainer.architecture != "v2":
        raise ValueError("denoise_expression requires a trained SAGE v2 model.")
    target = trainer.adata if adata is None else adata
    n_obs = trainer.adata.n_obs
    d_in = trainer.dim_input
    dev = trainer.device

    trainer.model.eval()
    with torch.no_grad():
        if trainer._use_mini_batch:
            recon = np.empty((n_obs, d_in), dtype=np.float32)
            rng = np.random.default_rng(trainer.random_seed)
            tile_order = trainer._interleaved_tile_order(rng)
            k_tiles = min(trainer.tiles_per_batch, len(tile_order))
            for start in range(0, len(tile_order), k_tiles):
                grp = tile_order[start : start + k_tiles]
                seed_nodes = np.unique(np.concatenate([trainer._tiles[t] for t in grp]))
                halo, seed_pos = expand_khop_halo(trainer._adj_coord_csr, seed_nodes, hops=trainer.halo_hops)
                xb, ng, _, _, _ = trainer._subgraph_tensors(halo)
                b_arg = (
                    torch.full((len(halo),), int(batch_index), dtype=torch.long, device=dev)
                    if (batch_index is not None and trainer.n_batches > 1)
                    else None
                )
                out = trainer.model(xb, ng, reconstruct=True, batch_ids=b_arg)
                recon[seed_nodes] = out["emb_recon_att"].detach().cpu().numpy()[seed_pos]
        else:
            b_arg = (
                torch.full((n_obs,), int(batch_index), dtype=torch.long, device=dev)
                if (batch_index is not None and trainer.n_batches > 1)
                else None
            )
            out = trainer.model(trainer.features, trainer._normalized_graphs, reconstruct=True, batch_ids=b_arg)
            recon = out["emb_recon_att"].detach().cpu().numpy()

    if clip_nonnegative:
        recon = np.maximum(recon, 0.0)
    target.obsm[obsm_key] = recon
    return recon
