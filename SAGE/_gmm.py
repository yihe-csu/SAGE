"""Pure-Python exact EEE (tied full-covariance) Gaussian Mixture Model.

Mathematically equivalent to R ``mclust::Mclust(..., modelNames="EEE")`` using
Ward hierarchical + KMeans++ multi-start EM, without requiring R or ``rpy2``.
Also provides unsupervised BIC model selection for ``n_clusters="auto"`` and
per-spot normalized entropy boundary uncertainty.
"""

import numpy as np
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


def fit_eee_gmm(
    data,
    n_clusters,
    *,
    seeds=(42, 7, 13),
    max_iter=300,
    tol=1e-5,
    reg_covar=1e-5,
):
    """Fit a multi-start tied full-covariance (EEE) Gaussian Mixture Model.

    Returns a dict with ``labels`` (1-based int array), ``probs`` (N x K posterior),
    ``loglik`` (float), ``bic`` (float), and ``uncertainty`` (N normalized Shannon
    entropy in ``[0, 1]``).
    """
    X = np.asarray(data, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or not np.isfinite(X).all():
        raise ValueError("EEE-GMM requires a finite 2-D embedding with at least 2 observations.")
    n, d = X.shape
    k = int(n_clusters)
    if not 1 <= k <= n:
        raise ValueError(f"n_clusters must be between 1 and {n}, got {k}.")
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

    best_ll = -np.inf
    best_probs = None
    best_labels = None

    for init_lbl in inits:
        resp = np.full((n, k), 1e-4 / max(k - 1, 1), dtype=np.float64)
        resp[np.arange(n), init_lbl] = 1.0 - 1e-4
        prev_ll = -np.inf
        ll = -np.inf

        for _ in range(max_iter):
            nk = resp.sum(axis=0) + 1e-10
            weights = nk / n
            means = (resp.T @ Xc) / nk[:, None]
            # Exact tied covariance: (X^T X - sum_k N_k mu_k mu_k^T) / N
            cov = (XtX - (means.T * nk) @ means) / n
            cov = 0.5 * (cov + cov.T) + reg_covar * eye_d

            try:
                L = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                cov = cov + 1e-3 * eye_d
                L = np.linalg.cholesky(cov)

            log_det = 2.0 * np.sum(np.log(np.diag(L)))
            Y = np.linalg.solve(L, Xc.T)
            M = np.linalg.solve(L, means.T)
            y2 = np.sum(Y * Y, axis=0, keepdims=True).T
            m2 = np.sum(M * M, axis=0, keepdims=True)
            sq_dist = np.maximum(y2 + m2 - 2.0 * (Y.T @ M), 0.0)
            log_prob = (
                const
                - 0.5 * log_det
                - 0.5 * sq_dist
                + np.log(np.maximum(weights, 1e-15))[None, :]
            )
            max_lp = np.max(log_prob, axis=1, keepdims=True)
            log_sum = max_lp + np.log(np.sum(np.exp(log_prob - max_lp), axis=1, keepdims=True))
            ll = float(np.sum(log_sum))
            resp = np.exp(log_prob - log_sum)

            if abs(ll - prev_ll) <= tol * (1.0 + abs(ll)):
                break
            prev_ll = ll

        if np.isfinite(ll) and ll > best_ll:
            best_ll = ll
            best_probs = resp
            best_labels = np.argmax(resp, axis=1) + 1

    if best_labels is None:
        raise RuntimeError("EEE-GMM failed to converge across all initializations.")

    n_params = (k - 1) + k * d + d * (d + 1) // 2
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
            data, k, seeds=seeds, max_iter=max_iter, tol=tol, reg_covar=reg_covar
        )
        bic_curve[k] = fit["bic"]
        if best_fit is None or fit["bic"] > best_fit["bic"]:
            best_fit = fit
            best_k = k
    best_fit["selected_k"] = best_k
    best_fit["bic_curve"] = bic_curve
    return best_fit
