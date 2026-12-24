"""Pure-Python Spatial HMRF-EEE-GMM (tied or shrunk full-covariance) clustering.

Extends R ``mclust::Mclust(..., modelNames="EEE")`` into pure Python without R/``rpy2``,
adding an optional spatial Potts/MRF neighbor-posterior prior (``hmrf_beta > 0``) and
optional tied-to-full covariance shrinkage (``cov_shrink in [0, 1]``). Also provides
unsupervised BIC model selection for ``n_clusters="auto"`` and per-spot normalized
entropy boundary uncertainty.
"""

import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, MiniBatchKMeans


def _ward_init_labels(X, k, seed=42, max_sub=2000):
    n = X.shape[0]
    if k >= n:
        return np.arange(n) % k
    if n <= max_sub:
        Z = linkage(X, method="ward")
        return fcluster(Z, t=k, criterion="maxclust") - 1
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_sub, replace=False)
    Z = linkage(X[idx], method="ward")
    sub_labels = fcluster(Z, t=k, criterion="maxclust") - 1
    centroids = []
    for c in range(k):
        mask = sub_labels == c
        if mask.any():
            centroids.append(X[idx[mask]].mean(axis=0))
        else:
            centroids.append(X[rng.integers(0, n)])
    centroids = np.vstack(centroids)
    return np.argmin(cdist(X, centroids, metric="sqeuclidean"), axis=1)


def _row_norm_spatial_adj(spatial_adj, n):
    if spatial_adj is None:
        return None
    A = spatial_adj.tocsr().astype(np.float64, copy=True)
    if A.shape != (n, n):
        raise ValueError(f"spatial_adj shape {A.shape} does not match embedding rows ({n}).")
    A.setdiag(0)
    A.eliminate_zeros()
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_deg = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    return sp.diags(inv_deg) @ A


def fit_eee_gmm(
    data,
    n_clusters,
    *,
    spatial_adj=None,
    hmrf_beta=0.0,
    cov_shrink=0.0,
    seeds=(42, 7, 13),
    max_iter=300,
    tol=1e-5,
    reg_covar=1e-5,
):
    """Fit a multi-start tied/shrunk-covariance Spatial HMRF-EEE Gaussian Mixture Model.

    Parameters
    ----------
    spatial_adj : scipy.sparse matrix or None, default None
        Optional sparse spatial adjacency graph (block-diagonal per slice for multi-slice).
    hmrf_beta : float, default 0.0
        Spatial Potts/MRF coupling weight applied to neighbor posteriors in the E-step
        (``0.0`` recovers exact non-spatial ``mclust`` EEE-GMM; ``1.5`` is recommended when
        ``spatial_adj`` is available).
    cov_shrink : float, default 0.0
        Blend factor in ``[0, 1]`` between tied covariance ``Sigma_tied`` (``0.0`` = exact EEE)
        and per-cluster covariance ``Sigma_k`` (``1.0`` = VVV).

    Returns a dict with ``labels`` (1-based int array), ``probs`` (N x K posterior),
    ``loglik`` (float), ``bic`` (float), and ``uncertainty`` (N normalized Shannon
    entropy in ``[0, 1]``).
    """
    X = np.asarray(data, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or not np.isfinite(X).all():
        raise ValueError("EEE-GMM requires a finite 2-D embedding with at least 2 observations.")
    n, d = X.shape
    k = int(n_clusters)
    beta = float(hmrf_beta)
    shrink = float(cov_shrink)
    if not 1 <= k <= n:
        raise ValueError(f"n_clusters must be between 1 and {n}, got {k}.")
    if beta < 0.0:
        raise ValueError(f"hmrf_beta must be nonnegative, got {beta}.")
    if not 0.0 <= shrink <= 1.0:
        raise ValueError(f"cov_shrink must be in [0, 1], got {shrink}.")
    if k == 1:
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / n + reg_covar * np.eye(d, dtype=np.float64)
        L = np.linalg.cholesky(cov)
        log_det = 2.0 * np.sum(np.log(np.diag(L)))
        Y = np.linalg.solve(L, Xc.T)
        ll = float(np.sum(-0.5 * d * np.log(2.0 * np.pi) - 0.5 * log_det - 0.5 * np.sum(Y * Y, axis=0)))
        n_params = d + d * (d + 1) // 2
        bic = 2.0 * ll - n_params * np.log(n)
        return {
            "labels": np.ones(n, dtype=int),
            "probs": np.ones((n, 1), dtype=np.float32),
            "loglik": ll,
            "bic": float(bic),
            "uncertainty": np.zeros(n, dtype=np.float32),
        }

    W = _row_norm_spatial_adj(spatial_adj, n) if (spatial_adj is not None and beta > 0.0) else None
    Xc = X - X.mean(axis=0, keepdims=True)
    XtX = Xc.T @ Xc
    eye_d = np.eye(d, dtype=np.float64)
    const = -0.5 * d * np.log(2.0 * np.pi)

    seed_list = tuple(dict.fromkeys(int(s) for s in (seeds or (42,))))
    inits = []
    # Mclust-style Ward hierarchical initialization(s)
    for s in (seed_list if n > 2000 else (seed_list[0],)):
        inits.append(_ward_init_labels(Xc, k, seed=s))
    # Multi-start KMeans++ initializations (MiniBatchKMeans for ultra-large tissues > 30k)
    for s in seed_list:
        if n > 30_000:
            km = MiniBatchKMeans(
                n_clusters=k, n_init=3, batch_size=4096, random_state=s
            ).fit_predict(Xc)
        else:
            km = KMeans(n_clusters=k, n_init=5, random_state=s).fit_predict(Xc)
        inits.append(km)

    best_obj = -np.inf
    best_ll = -np.inf
    best_probs = None
    best_labels = None
    eff_max_iter = min(int(max_iter), 150) if shrink > 0.0 else int(max_iter)

    for init_lbl in inits:
        resp = np.full((n, k), 1e-4 / max(k - 1, 1), dtype=np.float64)
        resp[np.arange(n), init_lbl] = 1.0 - 1e-4
        prev_obj = -np.inf
        obj = -np.inf
        gauss_ll = -np.inf

        for it in range(eff_max_iter):
            nk = resp.sum(axis=0) + 1e-10
            weights = nk / n
            means = (resp.T @ Xc) / nk[:, None]
            # Exact tied covariance: (X^T X - sum_k N_k mu_k mu_k^T) / N
            cov_tied = (XtX - (means.T * nk) @ means) / n
            cov_tied = 0.5 * (cov_tied + cov_tied.T) + reg_covar * eye_d

            if shrink <= 0.0:
                try:
                    L = np.linalg.cholesky(cov_tied)
                except np.linalg.LinAlgError:
                    L = np.linalg.cholesky(cov_tied + 1e-3 * eye_d)
                log_det = 2.0 * np.sum(np.log(np.diag(L)))
                Y = np.linalg.solve(L, Xc.T)
                M = np.linalg.solve(L, means.T)
                y2 = np.sum(Y * Y, axis=0, keepdims=True).T
                m2 = np.sum(M * M, axis=0, keepdims=True)
                sq_dist = np.maximum(y2 + m2 - 2.0 * (Y.T @ M), 0.0)
                log_lik_mat = const - 0.5 * log_det - 0.5 * sq_dist
            else:
                log_lik_mat = np.empty((n, k), dtype=np.float64)
                for c in range(k):
                    rc = resp[:, c]
                    mc = means[c]
                    cov_k = ((Xc.T * rc) @ Xc) / max(nk[c], 1.0) - np.outer(mc, mc)
                    cov_c = (1.0 - shrink) * cov_tied + shrink * cov_k
                    cov_c = 0.5 * (cov_c + cov_c.T) + reg_covar * eye_d
                    try:
                        Lc = np.linalg.cholesky(cov_c)
                    except np.linalg.LinAlgError:
                        Lc = np.linalg.cholesky(cov_c + 1e-3 * eye_d)
                    ld_c = 2.0 * np.sum(np.log(np.diag(Lc)))
                    Yc = np.linalg.solve(Lc, Xc.T)
                    Mc = np.linalg.solve(Lc, mc)
                    sq_c = np.maximum(
                        np.sum(Yc * Yc, axis=0) + float(np.dot(Mc, Mc)) - 2.0 * (Mc @ Yc),
                        0.0,
                    )
                    log_lik_mat[:, c] = const - 0.5 * ld_c - 0.5 * sq_c

            log_base = log_lik_mat + np.log(np.maximum(weights, 1e-15))[None, :]
            if W is not None and it >= 3:
                eff_beta = beta * min(1.0, (it - 2) / 5.0)
                nbr_resp = W @ resp
                # Zero-mean centered Potts prior: rewards local spatial enrichment over global
                # prevalence, preventing majority-cluster takeover or degenerate 1-cluster collapse.
                log_prob = log_base + eff_beta * (nbr_resp - resp.mean(axis=0, keepdims=True))
            else:
                log_prob = log_base

            max_lp = np.max(log_prob, axis=1, keepdims=True)
            log_sum = max_lp + np.log(np.sum(np.exp(log_prob - max_lp), axis=1, keepdims=True))
            obj = float(np.sum(log_sum))
            resp = np.exp(log_prob - log_sum)

            # Evaluate pure Gaussian log-likelihood for BIC comparability
            max_lb = np.max(log_base, axis=1, keepdims=True)
            gauss_ll = float(np.sum(max_lb + np.log(np.sum(np.exp(log_base - max_lb), axis=1, keepdims=True))))

            min_it = 10 if W is not None else 0
            if it >= min_it and abs(obj - prev_obj) <= tol * (1.0 + abs(obj)):
                break
            prev_obj = obj

        cand_labels = np.argmax(resp, axis=1) + 1
        cand_active = int(len(np.unique(cand_labels)))
        score_key = (cand_active == k, gauss_ll if W is not None else obj)
        if np.isfinite(obj) and (best_labels is None or score_key > best_obj):
            best_obj = score_key
            best_ll = gauss_ll
            best_probs = resp
            best_labels = cand_labels

    if best_labels is None:
        raise RuntimeError("EEE-GMM failed to converge across all initializations.")

    eff_cov_params = d * (d + 1) // 2 if shrink <= 0.0 else int(round((1.0 + shrink * (k - 1)) * d * (d + 1) // 2))
    n_params = (k - 1) + k * d + eff_cov_params
    bic = 2.0 * best_ll - n_params * np.log(n)
    entropy = -np.sum(best_probs * np.log(np.clip(best_probs, 1e-12, 1.0)), axis=1)
    uncertainty = entropy / max(np.log(k), 1e-8)

    return {
        "labels": best_labels,
        "probs": best_probs.astype(np.float32),
        "loglik": float(best_ll),
        "bic": float(bic),
        "uncertainty": np.clip(uncertainty, 0.0, 1.0).astype(np.float32),
    }


def select_k_eee_gmm(
    data,
    k_range=(3, 12),
    *,
    spatial_adj=None,
    hmrf_beta=0.0,
    cov_shrink=0.0,
    seeds=(42, 7, 13),
    max_iter=300,
    tol=1e-5,
    reg_covar=1e-5,
):
    """Automatically select the cluster count ``K`` maximizing EEE-GMM BIC."""
    lo, hi = int(k_range[0]), int(k_range[1])
    n = np.asarray(data).shape[0]
    lo = max(2, min(lo, n - 1))
    hi = max(lo, min(hi, n - 1))

    best_fit = None
    best_k = lo
    bic_curve = {}
    for k in range(lo, hi + 1):
        fit = fit_eee_gmm(
            data,
            k,
            spatial_adj=spatial_adj,
            hmrf_beta=hmrf_beta,
            cov_shrink=cov_shrink,
            seeds=seeds,
            max_iter=max_iter,
            tol=tol,
            reg_covar=reg_covar,
        )
        bic_curve[k] = fit["bic"]
        if best_fit is None or fit["bic"] > best_fit["bic"]:
            best_fit = fit
            best_k = k
    best_fit["selected_k"] = best_k
    best_fit["bic_curve"] = bic_curve
    return best_fit
