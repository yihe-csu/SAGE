from . import _seeds
from ._gmm import fit_eee_gmm, select_k_eee_gmm
from ._graphs import spatial_neighbors
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import pearsonr, zscore
from sklearn.decomposition import PCA, NMF
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import umap
import scanpy as sc
import time
import os
import re

def mclust_R(adata, data, num_cluster, modelNames="EEE", random_seed=_seeds.DEFAULT_SEED, *, seeds=None):
    """Cluster with R Mclust using explicit rpy2 NumPy conversion.

    When ``seeds`` is provided (e.g. ``(42, 7, 13)``), runs unsupervised multi-start
    fitting and selects the initialization with the highest EM log-likelihood.
    """
    try:
        from rpy2 import robjects
        from rpy2.robjects import numpy2ri
    except (ImportError, OSError, ValueError) as error:
        raise RuntimeError("Mclust requires R, the R mclust package, and SAGE's mclust extra.") from error
    robjects.r.library("mclust")
    r_random_seed = robjects.r["set.seed"]
    rmclust = robjects.r(
        "function(data, G, modelNames) mclust::Mclust(data, G = G, modelNames = modelNames)"
    )
    r_data = numpy2ri.converter.py2rpy(np.asarray(data))

    if seeds is None:
        r_random_seed(random_seed)
        labels = np.asarray(rmclust(r_data, num_cluster, modelNames).rx2("classification"), dtype=int)
    else:
        best_ll = -np.inf
        labels = None
        for seed in dict.fromkeys(int(s) for s in seeds):
            try:
                r_random_seed(seed)
                fit = rmclust(r_data, num_cluster, modelNames)
                ll = float(fit.rx2("loglik")[0])
                cls = np.asarray(fit.rx2("classification"), dtype=int)
                if np.isfinite(ll) and cls.shape == (adata.n_obs,) and ll > best_ll:
                    best_ll = ll
                    labels = cls
            except Exception:
                continue
        if labels is None:
            raise RuntimeError("No successful Mclust initialization across provided seeds.")

    adata.obs["mclust"] = pd.Categorical(labels)
    return adata


def _resolve_hmrf_adj(adata, *, batch_key=None):
    for key in ("adj_opt", "adj"):
        if key in adata.obsp and sp.issparse(adata.obsp[key]):
            return adata.obsp[key]
    if "spatial" in adata.obsm and adata.n_obs >= 4:
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        batch_ids = adata.obs[batch_key].to_numpy() if (batch_key is not None and batch_key in adata.obs) else None
        nbrs = spatial_neighbors(coords, min(6, adata.n_obs - 1), batch_ids=batch_ids)
        rows = np.repeat(np.arange(adata.n_obs), nbrs.shape[1])
        cols = nbrs.ravel()
        valid = cols >= 0
        if valid.any():
            A = sp.csr_matrix(
                (np.ones(int(valid.sum()), dtype=np.float32), (rows[valid], cols[valid])),
                shape=(adata.n_obs, adata.n_obs),
            )
            return A.maximum(A.T)
    return None


def clustering(
    adata,
    data,
    method="gmm",
    n_clusters=7,
    radius=50,
    res=1,
    refinement=False,
    *,
    mclust_seeds=(42, 7, 13),
    k_range=(3, 12),
    batch_key=None,
    hmrf_beta="auto",
    cov_shrink=0.0,
):
    """Cluster an embedding and optionally refine labels with spatial majority voting.

    ``method="gmm"`` (default) fits a pure-Python Spatial HMRF-EEE Gaussian Mixture Model
    without requiring R or ``rpy2``: when spatial graph/coordinates are present and
    ``hmrf_beta="auto"`` (or ``> 0``), couples the E-step with a Potts/MRF neighbor-posterior
    prior (``beta=1.5`` by default) and optional tied-to-full covariance shrinkage
    (``cov_shrink``). Supports ``n_clusters="auto"`` via BIC over ``k_range`` and stores
    posterior probabilities (``adata.obsm['domain_prob']``) and normalized boundary
    uncertainty (``adata.obs['domain_uncertainty']``).
    ``method="mclust"`` runs the legacy R Mclust backend.
    """
    if method == "gmm":
        spatial_adj = None
        if hmrf_beta == "auto":
            spatial_adj = _resolve_hmrf_adj(adata, batch_key=batch_key)
            eff_beta = 1.5 if spatial_adj is not None else 0.0
        else:
            eff_beta = float(hmrf_beta)
            if eff_beta > 0.0:
                spatial_adj = _resolve_hmrf_adj(adata, batch_key=batch_key)
        if n_clusters == "auto":
            fit = select_k_eee_gmm(
                data,
                k_range=k_range,
                spatial_adj=spatial_adj,
                hmrf_beta=eff_beta,
                cov_shrink=cov_shrink,
                seeds=mclust_seeds,
            )
            k_used = fit["selected_k"]
            adata.uns["sage_gmm_bic_curve"] = fit["bic_curve"]
        else:
            k_used = int(n_clusters)
            fit = fit_eee_gmm(
                data,
                k_used,
                spatial_adj=spatial_adj,
                hmrf_beta=eff_beta,
                cov_shrink=cov_shrink,
                seeds=mclust_seeds,
            )
        adata.obs["gmm"] = pd.Categorical(fit["labels"])
        adata.obs["domain"] = adata.obs["gmm"]
        adata.obsm["domain_prob"] = fit["probs"]
        adata.obs["domain_uncertainty"] = fit["uncertainty"]
        adata.uns["sage_gmm_bic"] = fit["bic"]
        tag = f"Spatial HMRF-EEE-GMM (beta={eff_beta:g})" if (spatial_adj is not None and eff_beta > 0) else "pure-Python EEE-GMM"
        print(f">>> Clustering completed using {tag} with {k_used} clusters (BIC={fit['bic']:.1f}).")
        print(">>> adata.obs['domain'], ['gmm'], ['domain_uncertainty'] & adata.obsm['domain_prob'] generated!")

    elif method == "mclust":
        adata = mclust_R(adata, data=data, num_cluster=n_clusters, seeds=mclust_seeds)
        adata.obs["domain"] = adata.obs["mclust"]
        print(f">>> Clustering completed using mclust with {n_clusters} clusters.")
        print(">>> adata.obs['domain'] & ['mclust'] generated!")

    elif method == "kmeans":
        Kmeans = KMeans(n_clusters=n_clusters, random_state=_seeds.DEFAULT_SEED, n_init=10)
        cluster_labels = Kmeans.fit_predict(data)
        adata.obs["Kmeans"] = cluster_labels
        adata.obs["domain"] = adata.obs["Kmeans"]
        print(f">>> Clustering completed using Kmeans with {n_clusters} clusters.")
        print(">>> adata.obs['domain'] & ['Kmeans'] generated!")

    elif method in {"leiden", "louvain"}:
        if data.shape[0] != adata.n_obs or adata.n_obs < 2:
            raise ValueError("Clustering requires an embedding aligned to at least two observations.")
        adata.obsm["X_sage_cluster"] = data
        sc.pp.neighbors(
            adata, use_rep="X_sage_cluster", n_neighbors=min(15, adata.n_obs),
            key_added="sage_cluster_neighbors", random_state=_seeds.DEFAULT_SEED,
        )
        getattr(sc.tl, method)(
            adata, random_state=_seeds.DEFAULT_SEED, resolution=res,
            neighbors_key="sage_cluster_neighbors",
        )
        adata.obs["domain"] = adata.obs[method]

    else:
        raise ValueError(f"Unsupported clustering method: {method}")

    if refinement:
        adata.obs["domain_raw"] = adata.obs["domain"].copy()
        adata.obs["domain_refined"] = refine_label(adata, radius, key="domain", batch_key=batch_key)
        adata.obs["domain"] = adata.obs["domain_refined"]

    return adata


def refine_label(adata, radius=50, key="label", *, batch_key=None):
    """Predict each label by voting among up to radius spatial neighbors (per slice if batch_key is set)."""
    if radius < 0:
        raise ValueError("radius must be nonnegative.")
    labels = adata.obs[key].astype(str).to_numpy()
    batch_ids = adata.obs[batch_key].to_numpy() if (batch_key is not None and batch_key in adata.obs) else None
    neighbors = spatial_neighbors(adata.obsm["spatial"], radius, batch_ids=batch_ids)
    if neighbors.shape[1] == 0:
        return labels.tolist()
    result = []
    for i, indices in enumerate(neighbors):
        valid = indices[indices >= 0]
        if valid.size == 0:
            result.append(labels[i])
            continue
        # Ties retain the label of the closest neighbor among the tied labels.
        votes = labels[valid].tolist()
        counts = {}
        for label in votes:
            counts[label] = counts.get(label, 0) + 1
        result.append(max(counts, key=counts.get))
    return result


def _gpu_nmf_mu(X, n_topics, max_iter, random_state, device, tol=1e-4):
    """PyTorch CUDA NNDSVDA-initialized multiplicative-update NMF.

    Uses full GPU dense matmul for typical tissues (<= 1.5 GB dense float32) and
    automatically switches to memory-bounded GPU row-streaming for ultra-large sparse
    tissues (100k-500k+ cells) so peak VRAM stays below 1 GB.
    """
    import torch
    from sklearn.utils.extmath import randomized_svd

    dev = torch.device(device)
    n_obs, n_vars = X.shape
    streaming = sp.issparse(X) and (n_obs * n_vars * 4 > 1_500_000_000)

    if streaming:
        X_csr = X.tocsr().astype(np.float32, copy=False)
        x_norm2 = float(np.sum(X_csr.data.astype(np.float64) ** 2))
        avg_val = max(float(X_csr.data.sum()) / max(n_obs * n_vars, 1), 1e-6)
        chunk_rows = max(1024, min(16384, 200_000_000 // max(n_vars * 4, 1)))

        if min(n_obs, n_vars) > n_topics:
            U_np, S_np, Vt_np = randomized_svd(
                X_csr, n_components=n_topics, n_iter=4, random_state=int(random_state)
            )
            U = torch.as_tensor(U_np, dtype=torch.float32, device=dev)
            S = torch.as_tensor(S_np, dtype=torch.float32, device=dev)
            V = torch.as_tensor(Vt_np.T, dtype=torch.float32, device=dev)
        else:
            U = S = V = None
        X_t = None
    else:
        X_dense = X.toarray() if sp.issparse(X) else np.asarray(X)
        X_t = torch.as_tensor(X_dense, dtype=torch.float32, device=dev)
        x_norm2 = float((X_t * X_t).sum().item())
        avg_val = max(float(X_t.mean().item()), 1e-6)
        torch.manual_seed(int(random_state))
        q = min(n_topics + 10, min(n_obs, n_vars) - 1)
        if q >= n_topics:
            U, S, V = torch.svd_lowrank(X_t, q=q, niter=4)
            U, S, V = U[:, :n_topics], S[:n_topics], V[:, :n_topics]
        else:
            U = S = V = None

    torch.manual_seed(int(random_state))
    if U is not None:
        W = torch.zeros((n_obs, n_topics), dtype=torch.float32, device=dev)
        H = torch.zeros((n_topics, n_vars), dtype=torch.float32, device=dev)
        W[:, 0] = torch.sqrt(S[0].clamp_min(0.0)) * U[:, 0].abs()
        H[0, :] = torch.sqrt(S[0].clamp_min(0.0)) * V[:, 0].abs()
        for j in range(1, n_topics):
            u, v = U[:, j], V[:, j]
            up, un = u.clamp_min(0.0), (-u).clamp_min(0.0)
            vp, vn = v.clamp_min(0.0), (-v).clamp_min(0.0)
            mp = up.norm() * vp.norm()
            mn = un.norm() * vn.norm()
            if mp >= mn and mp > 1e-12:
                W[:, j] = torch.sqrt(S[j].clamp_min(0.0) * mp) * (up / up.norm().clamp_min(1e-12))
                H[j, :] = torch.sqrt(S[j].clamp_min(0.0) * mp) * (vp / vp.norm().clamp_min(1e-12))
            elif mn > 1e-12:
                W[:, j] = torch.sqrt(S[j].clamp_min(0.0) * mn) * (un / un.norm().clamp_min(1e-12))
                H[j, :] = torch.sqrt(S[j].clamp_min(0.0) * mn) * (vn / vn.norm().clamp_min(1e-12))
        eps_init = avg_val / 100.0
        W = torch.where(W == 0, torch.full_like(W, eps_init), W)
        H = torch.where(H == 0, torch.full_like(H, eps_init), H)
        del U, S, V
    else:
        W = torch.rand((n_obs, n_topics), dtype=torch.float32, device=dev).clamp_min(1e-4)
        H = torch.rand((n_topics, n_vars), dtype=torch.float32, device=dev).clamp_min(1e-4)

    eps = 1e-9
    prev_err = None
    n_iters = min(max_iter, 300 if not streaming else 120)
    for it in range(1, n_iters + 1):
        if streaming:
            WtX = torch.zeros((n_topics, n_vars), dtype=torch.float32, device=dev)
            for start in range(0, n_obs, chunk_rows):
                stop = min(start + chunk_rows, n_obs)
                xb = torch.as_tensor(X_csr[start:stop].toarray(), dtype=torch.float32, device=dev)
                WtX.addmm_(W[start:stop].T, xb)
            H.mul_(WtX / ((W.T @ W) @ H + eps))

            HHt = H @ H.T
            HT = H.T
            for start in range(0, n_obs, chunk_rows):
                stop = min(start + chunk_rows, n_obs)
                xb = torch.as_tensor(X_csr[start:stop].toarray(), dtype=torch.float32, device=dev)
                W[start:stop].mul_((xb @ HT) / (W[start:stop] @ HHt + eps))
        else:
            WtX = W.T @ X_t
            H.mul_(WtX / ((W.T @ W) @ H + eps))
            W.mul_((X_t @ H.T) / (W @ (H @ H.T) + eps))
        if it % 25 == 0:
            if streaming:
                cross = (H * WtX).sum()
            else:
                cross = (H * (W.T @ X_t)).sum()
            err = float(torch.clamp(x_norm2 - 2.0 * cross + ((W.T @ W) * (H @ H.T)).sum(), min=0.0).sqrt().item())
            if prev_err is not None and abs(prev_err - err) / max(prev_err, 1e-8) < tol:
                break
            prev_err = err
    W_np = W.detach().cpu().numpy()
    H_np = H.detach().cpu().numpy()
    del X_t, W, H
    torch.cuda.empty_cache()
    return W_np, H_np


def perform_nmf(adata, n_topics=20, random_state=_seeds.DEFAULT_SEED, max_iter=500, *, device="auto"):

    # Start timing
    start_time = time.time()

    X = adata.X
    if sp.issparse(X):
        X = X.tocsr()
        values = X.data
    else:
        X = np.asarray(X)
        values = X
    if not 1 <= n_topics <= min(X.shape):
        raise ValueError("n_topics must be between 1 and the smaller dimension of adata.X.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("NMF requires finite, nonnegative expression.")

    use_gpu = False
    gpu_dev = None
    if device is not None and str(device) != "cpu":
        try:
            import torch

            if str(device) == "auto":
                if torch.cuda.is_available() and X.shape[0] * X.shape[1] >= 500_000:
                    use_gpu = True
                    gpu_dev = "cuda:0"
            elif str(device).startswith("cuda") and torch.cuda.is_available():
                use_gpu = True
                gpu_dev = str(device)
        except ImportError:
            use_gpu = False

    if use_gpu:
        W_nmf, H_nmf = _gpu_nmf_mu(X, n_topics=n_topics, max_iter=max_iter, random_state=random_state, device=gpu_dev)
        backend = f"GPU ({gpu_dev})"
    else:
        # Dense float32 is ~3x faster in scikit-learn NMF for typical ST matrices; keep sparse for huge datasets.
        if sp.issparse(X) and X.shape[0] * X.shape[1] <= 100_000_000:
            X = X.toarray().astype(np.float32, copy=False)
        nmf_model = NMF(n_components=n_topics, init='nndsvd', random_state=random_state, max_iter=max_iter)
        W_nmf = nmf_model.fit_transform(X)  # Spot × Topic matrix
        H_nmf = nmf_model.components_       # Topic × Gene matrix
        backend = "CPU"

    # Save the results into AnnData object
    adata.obsm["W_nmf"] = W_nmf  # Each spot's topic weights
    adata.varm["H_nmf"] = H_nmf.T  # Each gene's topic contributions

    ranges = np.ptp(W_nmf, axis=0)
    adata.obsm["W_nmf_norm"] = np.divide(
        W_nmf - W_nmf.min(axis=0), ranges, out=np.zeros_like(W_nmf), where=ranges > 0
    )
    # End timing
    end_time = time.time()

    print(f">>> NMF completed ({backend}). {n_topics} topics identified. Time taken: {end_time - start_time:.2f} seconds")

    return adata

def calculate_MRI_for_topics(adata):

    # Extract the topic matrix H from NMF
    W = adata.obsm["W_nmf"]  # Topic matrix (spots × topics)
    
    # Build adjacency matrix

    if "sage_spatial_neighbors_connectivities" not in adata.obsp:
        sc.pp.neighbors(
            adata, use_rep="spatial", n_neighbors=min(7, adata.n_obs),
            key_added="sage_spatial_neighbors", random_state=_seeds.DEFAULT_SEED,
        )
    # Calculate Moran's I for each topic
    topics_MRI = sc.metrics.morans_i(adata.obsp["sage_spatial_neighbors_connectivities"], W.T)

    # Store Moran's I value for each topic
    topic_mri_list = []

    # Calculate Moran's I for each topic
    for i in range(W.shape[1]):  # Iterate all topics
        adata.obs[f"Topic_{i}"] = W[:, i]
        topic_mri_list.append((i, round(topics_MRI[i], 4)))  # Store topic index and Moran's I value
    
    # Store Moran's I list into adata.uns
    adata.uns["topic_mri_list"] = topic_mri_list

    return adata, topic_mri_list

def filter_and_update_nmf_topics(adata, topic_mri_list, threshold=0.2):

    filtered_topics = []
    filtered_MRI = []
    
    # Filter topics that meet the condition
    for idx, mri_idx in enumerate(topic_mri_list):
        mri_value = mri_idx[1]
        if mri_value > threshold:
            filtered_topics.append(idx)  # Record the column index that meets the condition
            filtered_MRI.append(mri_value)  # Save the corresponding Moran's I value

    # Store the result as a tuple
    filtered_topic_mri_list = [(filtered_topics[i], filtered_MRI[i]) for i in range(len(filtered_topics))]

    # Reconstruct W according to the filtered columns
    W = adata.obsm["W_nmf"]
    filtered_W = W[:, filtered_topics]

    # Update the result into adata
    adata.obsm["W_nmf_filtered"] = filtered_W
    adata.uns["filtered_topic_mri_list"] = filtered_topic_mri_list

    # Convert to DataFrame
    filtered_topic_mri_df = pd.DataFrame(filtered_topic_mri_list, columns=["Topic", "Moran's I"])
    filtered_topic_mri_df = filtered_topic_mri_df.sort_values(by="Moran's I", ascending=False)

    return adata

def fit_rf_and_extract_importance(adata):
 
    # Get the filtered NMF topic matrix
    W_filtered = adata.obsm["W_nmf_filtered"]
    
    # Check if domain label (pre-cluster label) exists
    if "pre_domain" not in adata.obs:
        raise ValueError("The 'pre_domain' column is missing in adata.obs. Please ensure it is computed before calling this function.")
    
    # Get domain label (pre-cluster label)
    y = adata.obs["pre_domain"]
    if W_filtered.shape[1] == 0:
        raise ValueError("No NMF topic passed Moran's I. Lower moran_threshold or adjust n_topics.")
    if y.isna().any():
        raise ValueError("pre_domain contains missing labels.")

    # Fit random forest model
    model = RandomForestClassifier(n_estimators=100, random_state=_seeds.DEFAULT_SEED)
    model.fit(W_filtered, y)
    
    # Get feature importance
    topic_importance = model.feature_importances_

    # Sort by feature importance
    sorted_indices = np.argsort(topic_importance)[::-1]
    sorted_importance = topic_importance[sorted_indices]  # Sorted importance scores

    # Save information
    sorted_indices_imp = [(sorted_indices[i], sorted_importance[i]) for i in range(len(sorted_importance))]
    adata.uns["sorted_indices_imp"] = sorted_indices_imp

    return sorted_indices, sorted_importance

def filter_top_topics_by_importance(adata, threshold=0.1):

    # Get sorted_indices_imp information
    sorted_indices_imp = adata.uns.get("sorted_indices_imp", None)
    if sorted_indices_imp is None:
        raise ValueError("Cannot find 'sorted_indices_imp' in adata.uns, please ensure it is calculated and stored before calling this function.")

    # Get sorted topic indices and importance values
    sorted_indices = [item[0] for item in sorted_indices_imp]  # Sorted indices
    sorted_importance = [item[1] for item in sorted_indices_imp]  # Sorted importance

    # Calculate the threshold for removing the last 10%
    num_topics_to_remove = int(len(sorted_importance) * threshold)
    
    # Calculate the number of topics to keep
    num_topics_to_keep = len(sorted_importance) - num_topics_to_remove

    # Get the indices of the remaining topics
    filtered_indices = sorted_indices[:num_topics_to_keep]
    
    # Get filtered_topic_mri_list and get topic names in original order
    filtered_topic_mri_list = adata.uns.get("filtered_topic_mri_list", [])
    if not filtered_topic_mri_list:
        raise ValueError("Cannot find 'filtered_topic_mri_list' in adata.uns, please ensure it is calculated and stored before calling this function.")
    
    filtered_topics = [filtered_topic_mri_list[i][0] for i in filtered_indices]

    # Update adata.uns, save filtered topics
    adata.uns["final_topics"] = filtered_topics
    
    # Return the remaining topics
    return filtered_topics

def get_top_n_genes_for_topics(adata, n=500, use_rep="H_nmf"):

    # Select the matrix to use
    if use_rep not in adata.varm:
        raise ValueError(f"Cannot find '{use_rep}' matrix in adata.varm. Options: 'H_nmf', 'gene_topic_corr'")
    
    rep_matrix = adata.varm[use_rep]  # Selected gene importance matrix (gene × topic)

    # Get gene names
    gene_names = adata.var_names

    # Store the top n genes for each topic
    top_genes_all_dict = {}
    for topic_idx in range(rep_matrix.shape[1]):  # Iterate all topics
        # Get gene importance for current topic
        topic_gene_scores = rep_matrix[:, topic_idx]

        # Select the top n genes
        sorted_indices = np.argsort(topic_gene_scores)[::-1]  # Descending order
        top_gene_indices = sorted_indices[:n]  # Take the top n indices

        # Get gene names
        top_genes = gene_names[top_gene_indices]

        # Store in dictionary
        top_genes_all_dict[str(topic_idx)] = top_genes.tolist()

    # Store in adata.uns
    if use_rep == "H_nmf":
        adata.uns["top_genes_all_dict"] = top_genes_all_dict
    if use_rep == "gene_topic_corr":
        adata.uns["corr_top_genes_all_dict"] = top_genes_all_dict
    return adata    

def select_genes_from_hvgs(adata, total_genes=3000, lower_p=15, upper_p=95):

    topics_final_list = adata.uns["final_topics"].copy()
    n_topics = len(topics_final_list)

    sorted_indices_imp = adata.uns["sorted_indices_imp"]
    sorted_indices, sorted_importance = zip(*sorted_indices_imp)
    sorted_indices = list(sorted_indices)
    sorted_importance = list(sorted_importance)

    # Get the topic indices with the highest feature importance
    sorted_indices = sorted_indices[:n_topics]  # Get the top n_topics topic indices
    top_indices_weight = sorted_importance[:n_topics]  # Get the corresponding weights
    top_indices_weight = np.array(top_indices_weight)

    H_nmf_filtered = adata.varm["H_nmf"][:, topics_final_list]

    # Calculate the sum of each column
    col_sums = H_nmf_filtered.sum(axis=0, keepdims=True)  # axis=0 means sum by column, keepdims=True keeps the matrix shape
    col_sums[col_sums == 0] = 1  # Avoid division by zero
    # Normalize each column
    H_nmf_filtered_norm = H_nmf_filtered / col_sums  # Normalize each column

    # Calculate rank matrix
    sorted_rank_matrix = get_sorted_rank_matrix(H_nmf_filtered_norm)
    
    genes_counts_list = np.full(len(top_indices_weight), total_genes, dtype=int) 

    percentile_genes = get_genes_at_percentiles(
        adata, H_nmf_filtered_norm, sorted_indices, genes_counts_list, sorted_rank_matrix, lower_percentile=lower_p, upper_percentile=upper_p
    )
    
    svgs_set = select_SVGs(adata, percentile_genes, sorted_rank_matrix)
    no_svgs_set = select_no_SVGs(adata, percentile_genes, sorted_rank_matrix)

    adata.var["Svgs"] = adata.var.index.isin(svgs_set)
    adata.var["no_Svgs"] = adata.var.index.isin(no_svgs_set)
    adata.varm["sorted_rank_matrix"] = sorted_rank_matrix

    print(f"number_svgs:{len(svgs_set)}")
    print(f"number_no_svgs:{len(no_svgs_set)}")

def create_genes_add_column(adata, n_max):

    # Ensure svgs_rank and highly_variable columns exist
    if "svgs_rank" not in adata.var or "highly_variable" not in adata.var:
        raise ValueError("adata.var must contain 'svgs_rank' and 'highly_variable' columns")

    # Get the number of genes with Svgs column as True
    svgs_true_count = adata.var["Svgs"].sum()

    # Determine the relationship between the number of genes with Svgs as True and n
    if svgs_true_count < n_max:
        # If the number of genes with Svgs as True is less than n, select all genes with Svgs as True
        top_n_genes_idx = adata.var.loc[adata.var["Svgs"]].index
    else:
        # If the number of genes with Svgs as True is greater than or equal to n, select the top n genes
        top_n_genes_idx = adata.var.loc[adata.var["Svgs"]].sort_values(by="svgs_rank", ascending=True).index[:n_max]

    # Initialize genes_add column as False
    adata.var["genes_add"] = False

    # Update the boolean value of highly_variable and the top n svgs_rank genes
    adata.var.loc[adata.var["highly_variable"], "genes_add"] = True
    adata.var.loc[top_n_genes_idx, "genes_add"] = True

    return adata

def create_genes_del_column(adata, n_max):
    # Ensure no_svgs_rank and highly_variable columns exist
    if "no_svgs_rank" not in adata.var or "highly_variable" not in adata.var:
        raise ValueError("adata.var must contain 'no_svgs_rank' and 'highly_variable' columns")

    # Get the number of genes with no_Svgs column as True
    no_svgs_true_count = adata.var["no_Svgs"].sum()

    # Determine the relationship between the number of genes with no_Svgs as True and n
    if no_svgs_true_count < n_max:
        # If the number of genes with no_Svgs as True is less than n, select all genes with no_Svgs as True
        top_n_genes_idx = adata.var.loc[adata.var["no_Svgs"]].index
    else:
        # If the number of genes with no_Svgs as True is greater than or equal to n, select the top n genes
        top_n_genes_idx = adata.var.loc[adata.var["no_Svgs"]].sort_values(by="no_svgs_rank", ascending=False).index[:n_max]

    # Initialize genes_del column as False
    adata.var["genes_del"] = False

    # Update the boolean value of highly_variable and the top n svgs_rank genes
    adata.var.loc[adata.var["highly_variable"], "genes_del"] = True
    adata.var.loc[top_n_genes_idx, "genes_del"] = False

    return adata

def create_HSGs_column(adata):
    if "genes_del" not in adata.var or "highly_variable" not in adata.var or "genes_add" not in adata.var or "no_svgs_rank" not in adata.var:
        raise ValueError("adata.var must contain 'genes_del', 'highly_variable', 'genes_add', 'no_svgs_rank' columns")
    
    # Get genes with highly_variable as True and genes_del as False
    genes_del = adata.var.loc[(adata.var["highly_variable"] == True) & (adata.var["genes_del"] == False)].index

    # Sort by no_svgs_rank in descending order
    genes_del_sorted = adata.var.loc[genes_del].sort_values(by="no_svgs_rank", ascending=False).index

    n_del_max = len(adata.var[adata.var["genes_add"] == True]) - len(adata.var[adata.var["highly_variable"] == True])

    # Initialize counter
    removed_count = 0
    adata.var["HSG"] = adata.var["genes_add"] 

    # Gradually remove genes from genes_sets
    for gene in genes_del_sorted:
        if removed_count >= n_del_max:
            break

        adata.var.loc[gene, "HSG"] = False
        removed_count += 1
    return adata

def get_sorted_rank_matrix(H_nmf_filtered_norm):
 
    # Get the shape of H_nmf_filtered_norm (genes, topics)
    num_genes, num_topics = H_nmf_filtered_norm.shape
    
    # Create sorting matrix
    sorted_rank_matrix = np.zeros_like(H_nmf_filtered_norm, dtype=int)
    
    # Sort gene expression values for each topic in descending order
    for topic_idx in range(num_topics):
        # Get gene expression values for current topic
        topic_gene_expression = H_nmf_filtered_norm[:, topic_idx]
        
        # Get indices sorted by gene expression value in descending order
        sorted_indices = np.argsort(topic_gene_expression)[::-1]  # Descending order
        
        # Get the corresponding gene ranking
        sorted_rank_matrix[sorted_indices, topic_idx] = np.arange(1, num_genes + 1)
        
    return sorted_rank_matrix

def filter_genes_by_mri(adata, Svgs_dict, mri_percentile=25, reverse=True):
    genes_mri = adata.var["genes_mri"]
    genes_mri_dict = {gene: float(genes_mri[gene]) for gene in Svgs_dict.keys()}

    # Sort NaN deterministically to the removed end so Python's sort never sees incomparable keys.
    nan_key = np.inf if reverse else -np.inf
    sorted_genes_by_mri = sorted(
        genes_mri_dict.items(),
        key=lambda x: nan_key if np.isnan(x[1]) else x[1],
        reverse=reverse,
    )

    num_to_remove = int(len(sorted_genes_by_mri) * mri_percentile / 100)
    retained = dict(sorted_genes_by_mri[num_to_remove:])
    return {gene: rank_sum for gene, rank_sum in Svgs_dict.items() if gene in retained}

def get_genes_at_percentiles(adata, H_nmf_filtered_norm, sorted_indices, genes_counts_list, sorted_rank_matrix, lower_percentile=15, upper_percentile=95):

    num_topics = len(sorted_indices)
    percentile_genes = {}
    
    # Pre-build gene index dictionary for faster lookup
    gene_index_dict = {gene: idx for idx, gene in enumerate(adata.var_names)}

    for topic_idx in range(num_topics):

        # Get gene expression values selected for current topic
        n_genes = genes_counts_list[topic_idx]
        topic_gene_Imp = H_nmf_filtered_norm[:, topic_idx]

        # Get gene indices sorted by expression value in descending order
        sorted_gene_indices = np.argsort(topic_gene_Imp)[::-1][:n_genes]

        # Get sorted gene names
        sorted_gene_names = np.array(adata.var_names)[sorted_gene_indices]
        sorted_gene_Imp = topic_gene_Imp[sorted_gene_indices]
        total_sum = np.sum(sorted_gene_Imp)
        target_sum_lower = total_sum * (lower_percentile / 100)
        target_sum_upper = total_sum * (upper_percentile / 100)
        
        idx_lower = len(sorted_gene_Imp) - 1
        cumulative_sum = 0.0
        for idx, value in enumerate(sorted_gene_Imp):
            cumulative_sum += value
            if cumulative_sum >= target_sum_lower:
                idx_lower = idx
                break

        idx_upper = len(sorted_gene_Imp) - 1
        cumulative_sum = 0.0
        for idx, value in enumerate(sorted_gene_Imp):
            cumulative_sum += value
            if cumulative_sum >= target_sum_upper:
                idx_upper = idx
                break

        gene_lower_name = sorted_gene_names[idx_lower]
        gene_upper_name = sorted_gene_names[idx_upper]

        # Find gene ranking in sorted_rank_matrix (using dictionary index)
        rank_lower = sorted_rank_matrix[gene_index_dict[gene_lower_name], topic_idx]
        rank_upper = sorted_rank_matrix[gene_index_dict[gene_upper_name], topic_idx]

        # Save the gene and its ranking at lower and upper percentiles for current topic
        percentile_genes[topic_idx] = {
            'gene_lower': gene_lower_name,
            'rank_lower': rank_lower,
            'gene_upper': gene_upper_name,
            'rank_upper': rank_upper
        }

    percentile_genes_df = pd.DataFrame.from_dict(percentile_genes, orient='index')
    percentile_genes_df.reset_index(inplace=True)
    percentile_genes_df.rename(columns={'index': 'Topic'}, inplace=True)

    print("\n percentile_genes")
    print(percentile_genes_df)

    return percentile_genes

def select_SVGs(adata, percentile_genes, sorted_rank_matrix):

    Svgs_set = set()
    z_threshold = 1.96
    selected_topics = np.array(adata.uns["final_topics"])  # Filtered topics
    H_nmf = adata.varm["H_nmf"][:, selected_topics]  # Gene × filtered topics
    H_zscore = zscore(H_nmf, axis=0)  # Calculate Z-score

    for topic_idx, gene_info in percentile_genes.items():
        rank_lower = gene_info['rank_lower']
        
        # Get genes ranked in the top 25% for contribution
        genes_before_25 = np.where(sorted_rank_matrix[:, topic_idx] <= rank_lower)[0]
        
        # Filter genes with Z-score > 1.96
        selected_genes = genes_before_25[H_zscore[genes_before_25, topic_idx] > z_threshold]
        
        Svgs_set.update(adata.var_names[selected_genes])

    Svgs_dict = compute_gene_rank_sums(adata, Svgs_set, sorted_rank_matrix)
    Svgs_dict = filter_genes_by_mri(adata, Svgs_dict, mri_percentile=25, reverse=False)

    # Store in adata.var
    adata.var["svgs_rank"] = [Svgs_dict.get(gene, float('nan')) for gene in adata.var_names]
    # Store H_zscore in adata.varm
    adata.varm['H_zscore'] = H_zscore

    return set(Svgs_dict)

def select_no_SVGs(adata, percentile_genes, sorted_rank_matrix):

    # Convert adata.var_names to a dictionary to avoid calling np.where() each time
    gene_name_to_idx = {gene_name: idx for idx, gene_name in enumerate(adata.var_names)}

    no_svgs = set()  # Store genes that meet the condition

    # Extract boolean marker for highly variable genes
    hvg_bool = adata.var['highly_variable']

    # Get the list of highly variable gene names
    hvg_genes = adata.var_names[hvg_bool].tolist()

    # Traverse each gene in the gene list
    for gene in hvg_genes:
        # Skip if gene is not in adata.var_names
        if gene not in gene_name_to_idx:
            continue
        
        # Record whether the gene meets the condition in all topics
        is_valid = True
        
        # Traverse each topic
        for topic_idx, gene_info in percentile_genes.items():
            rank_upper = gene_info['rank_upper']

            gene_idx = gene_name_to_idx[gene]  # Quickly find gene position using dictionary
            # Get the gene's ranking in the topic
            gene_rank = sorted_rank_matrix[gene_idx, topic_idx].item()
            
            # If the gene's ranking in any topic is less than or equal to rank_upper, it does not meet the condition
            if gene_rank <= rank_upper:
                is_valid = False
                break
        
        # If the gene meets the condition in all topics, add it to the valid_genes set
        if is_valid:
            no_svgs.add(gene)
    
    no_Svgs_dict = compute_gene_rank_sums(adata, no_svgs, sorted_rank_matrix)

    no_Svgs_dict = filter_genes_by_mri(adata, no_Svgs_dict, mri_percentile=20, reverse=True)

    # Create a default value list (NaN for genes not in no_Svgs_dict) corresponding to adata.var.index
    no_svgs_rank_column = [no_Svgs_dict.get(gene, float('nan')) for gene in adata.var_names]

    # Add it as a new column in adata.var
    adata.var["no_svgs_rank"] = no_svgs_rank_column

    return set(no_Svgs_dict)

def compute_gene_rank_sums(adata, combined_genes, sorted_rank_matrix):

    gene_rank_sums = {}  # Initialize dictionary to store the sum of gene rankings

    # Convert adata.var_names to a dictionary to avoid calling np.where() each time
    gene_name_to_idx = {gene_name: idx for idx, gene_name in enumerate(adata.var_names)}

    # Traverse each gene and calculate the sum of its rankings in all topics
    for gene in combined_genes:
        rank_sum = 0  # Initialize the sum of rankings

        # Get the gene's ranking in the current topic
        gene_idx = gene_name_to_idx[gene]

        # Traverse each topic and get the gene's ranking in each topic
        for topic_idx in range(sorted_rank_matrix.shape[1]):

            gene_rank = sorted_rank_matrix[gene_idx, topic_idx]
            
            # Accumulate the gene's ranking in the current topic
            rank_sum += gene_rank
        
        # Add the gene's ranking sum to the dictionary
        gene_rank_sums[gene] = rank_sum

    return gene_rank_sums

def plot_loss(epochs_t, loss_list, loss_name):
    plt.figure(figsize=(10, 2)) 
    plt.plot(np.arange(epochs_t), loss_list)
    plt.ylabel(loss_name)
    plt.xlabel('iteration')
    plt.tight_layout()
    plt.show()

def get_H_zscore_value(adata, origin_topics_index, genes):

    # Ensure final_topics exists
    if "final_topics" not in adata.uns:
        raise ValueError("adata.uns['final_topics'] does not exist!")

    # Ensure H_zscore exists
    if "H_zscore" not in adata.varm:
        raise ValueError("adata.varm['H_zscore'] does not exist!")

    # Get the sorted topic array
    selected_topics = np.array(adata.uns["final_topics"])

    # Check if origin_topics_index is valid
    if origin_topics_index not in selected_topics:
        raise ValueError(f"origin_topics_index {origin_topics_index} is not in final_topics!")

    # Get the index of the topic
    filtered_index = np.where(selected_topics == origin_topics_index)[0][0]

    # Check if gene is in var_names
    if genes not in adata.var_names:
        raise ValueError(f"Gene {genes} is not in adata.var_names!")

    # Get the index of the gene
    genes_index = np.where(adata.var_names == genes)[0][0]

    # Get H_zscore value
    H_zscore_value = adata.varm['H_zscore'][genes_index, filtered_index]

    return H_zscore_value

def export_H_zscore_to_csv(adata, out_dir):

    # Get H_zscore
    H_zscore = adata.varm["H_zscore"]
    
    # Get gene names
    genes = adata.var_names
    
    # Get original topic indices
    original_topics_index = np.array(adata.uns["final_topics"])
    
    # Convert data to DataFrame, ensure column names use original_topics_index
    H_zscore_df = pd.DataFrame(H_zscore, 
                               index=genes, 
                               columns=original_topics_index)
    
    target_dir = out_dir or "."
    os.makedirs(target_dir, exist_ok=True)
    output_result = os.path.join(target_dir, "Zscore_genes_topics.csv")
    H_zscore_df.to_csv(output_result)
    print(f"Zscore CSV file has been saved to {output_result}")

def export_Corr_to_csv(adata, out_dir):

    # Get H_zscore
    Corr = adata.varm["gene_topic_corr"]
    
    # Get gene names
    genes = adata.var_names
    
    # Get original topic indices
    original_topics_index = np.array(adata.uns["final_topics"])

    # Only keep topics in original_topics_index
    Corr_filtered = Corr[:, original_topics_index]  # Select corresponding columns
    
    # Convert data to DataFrame, ensure column names use original_topics_index
    Corr_df = pd.DataFrame(Corr_filtered, 
                           index=genes, 
                           columns=original_topics_index)
    
    target_dir = out_dir or "."
    os.makedirs(target_dir, exist_ok=True)
    output_result = os.path.join(target_dir, "Corr_genes_topics.csv")
    Corr_df.to_csv(output_result)
    print(f"Corr CSV file has been saved to {output_result}")

############################## select marker genes for each topics (without multigenes)###############################

def compute_gene_topic_corr(adata, method="pearson", *, block_size=1024):
    """Compute gene by topic associations without densifying sparse expression."""
    if method not in {"pearson", "cosine"} or block_size < 1:
        raise ValueError("Expected pearson or cosine with positive block_size.")
    x = adata.X
    y = np.asarray(adata.obsm["W_nmf"], dtype=np.float64)
    if x.shape[0] == 0 or not np.isfinite(y).all():
        raise ValueError("Correlation requires observations and finite topic weights.")
    if sp.issparse(x):
        x = x.tocsc()
    if method == "pearson":
        y = y - y.mean(axis=0)
    y_norm = np.linalg.norm(y, axis=0)
    result = np.zeros((x.shape[1], y.shape[1]), dtype=np.float64)
    for start in range(0, x.shape[1], block_size):
        stop = min(x.shape[1], start + block_size)
        block = x[:, start:stop].astype(np.float64, copy=False)
        squares = block.multiply(block) if sp.issparse(block) else np.square(block)
        norm2 = np.asarray(squares.sum(axis=0)).ravel()
        if method == "pearson":
            norm2 -= np.asarray(block.sum(axis=0)).ravel() ** 2 / x.shape[0]
        denominator = np.sqrt(np.maximum(norm2, 0))[:, None] * y_norm
        np.divide(block.T @ y, denominator, out=result[start:stop], where=denominator > 0)
    adata.varm["gene_topic_corr"] = np.clip(result, -1, 1)


def generate_marker_genes_dict(adata, corr_threshold=0.2):

    # Get gene-topic correlation matrix (genes × topics)
    gene_topic_corr = adata.varm.get("gene_topic_corr", None)
    if gene_topic_corr is None:
        raise ValueError("Cannot find 'gene_topic_corr' in adata.varm.")

    genes, topics = gene_topic_corr.shape  # Matrix size
    rank_matrix = np.zeros((genes, topics), dtype=int)  # Store sorting matrix

    # 1. Calculate sorting matrix (gene ranking for each topic, starting from 1)
    for topic_idx in range(topics):
        sorted_indices = np.argsort(-gene_topic_corr[:, topic_idx])  # Descending order
        rank_matrix[sorted_indices, topic_idx] = np.arange(1, genes + 1)  # Ranking from 1 to genes

    # 2. Calculate mask matrix (each gene corresponds to only one best topic)
    mask_matrix = np.zeros((genes, topics), dtype=bool)  # Mask matrix
    best_topics = np.argmin(rank_matrix, axis=1)  # Each gene chooses the best topic
    mask_matrix[np.arange(genes), best_topics] = True  # Only the best topic is True

    # 3. Traverse each topic and filter genes that meet the condition
    marker_genes_all_dict = {}
    for topic_idx in range(topics):
        # Find genes related to this topic (row indices where mask matrix is True)
        topic_genes_idx = np.where(mask_matrix[:, topic_idx])[0]
        topic_gene_corrs = gene_topic_corr[topic_genes_idx, topic_idx]  # Extract correlation

        # Only keep genes with correlation greater than threshold
        valid_genes_mask = topic_gene_corrs > corr_threshold
        valid_genes_idx = topic_genes_idx[valid_genes_mask]  # Filter gene indices
        valid_gene_corrs = topic_gene_corrs[valid_genes_mask]  # Filter correlation

        # Sort by correlation in descending order
        sorted_indices = np.argsort(-valid_gene_corrs)  # Descending order
        sorted_genes = adata.var_names[valid_genes_idx[sorted_indices]].tolist()

        # Store in dictionary
        marker_genes_all_dict[str(topic_idx)] = sorted_genes

    # Store in adata.uns
    adata.uns['marker_genes_all_dict'] = marker_genes_all_dict

def cal_topics_dist_mat(adata, method="pearson"):

    # Get W_nmf matrix (spots × topics) and transpose to (topics × spots)
    W_nmf = adata.obsm.get("W_nmf", None)
    if W_nmf is None:
        raise ValueError("Cannot find 'W_nmf' in adata.obsm.")
    
    W_nmf_T = W_nmf.T  # Topics × Spots matrix

    # **Calculate similarity between topics**
    if method == "cosine":
        similarity_matrix = cosine_similarity(W_nmf_T)  # Cosine similarity
        distance_matrix = 1 - similarity_matrix  # Convert cosine similarity to distance
    elif method == "pearson":
        similarity_matrix = np.corrcoef(W_nmf_T)  # Pearson correlation coefficient
        distance_matrix = 1 - similarity_matrix  # Convert to distance
    else:
        raise ValueError("Unsupported similarity calculation method, please choose 'cosine' or 'pearson'.")
    return distance_matrix

def select_max_min_order(adata, distance_matrix):
    """Generate topic selection order by greedy strategy maximizing the minimum distance, only selecting topics in filtered_topics"""
    
    n_topics = distance_matrix.shape[0]
    filtered_topics = set(adata.uns["final_topics"])  # Convert to set for lookup
    candidates = list(filtered_topics & set(range(n_topics)))  # Only keep topics in filtered_topics

    if len(candidates) < 2:
        return [str(t) for t in candidates]  # If less than 2 candidate topics, return them directly
    
    # Calculate the maximum distance within filtered_topics
    max_dist = -np.inf
    pair = None
    
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            if distance_matrix[candidates[i], candidates[j]] > max_dist:
                max_dist = distance_matrix[candidates[i], candidates[j]]
                pair = (candidates[i], candidates[j])

    if pair is None:
        return []  # Should not happen, but prevent unexpected situations

    selected = list(pair)
    candidates = set(candidates) - set(pair)

    while candidates:
        best_topic = None
        best_min_dist = -np.inf

        for t in candidates:
            temp_selected = selected + [t]
            sub_matrix = distance_matrix[np.ix_(temp_selected, temp_selected)]
            np.fill_diagonal(sub_matrix, 0)  # Ignore diagonal
            non_zero_dists = sub_matrix[sub_matrix > 0]
            current_min_dist = np.min(non_zero_dists) if non_zero_dists.size > 0 else 0

            if current_min_dist > best_min_dist:
                best_min_dist = current_min_dist
                best_topic = t

        if best_topic is None:
            break  # No topics to select, terminate

        selected.append(best_topic)
        candidates.remove(best_topic)

    selected_filtered = [str(topic) for topic in selected]
    # Ensure only topics in filtered_topics are returned, and convert to string format
    return selected_filtered

def compute_umap_marker_genes(
    adata, 
    n_pca_components=50, 
    n_neighbors=15,
    method="umap",
    min_dist=0.1, 
    random_state=_seeds.DEFAULT_SEED,
    n_genes=None,  # Number of genes selected for each topic, default None
    topics_list=None  # Topics to plot, default None (all topics)
):

    # Get marker genes dictionary
    marker_genes_dict = adata.uns.get("marker_genes_all_dict", None)
    if marker_genes_dict is None:
        raise ValueError("Cannot find 'marker_genes_all_dict' in adata.uns, please compute marker genes first.")

    # Filter topics
    if topics_list is not None:
        selected_topics = {topic: marker_genes_dict[topic] for topic in topics_list if topic in marker_genes_dict}
    else:
        selected_topics = marker_genes_dict  # All topics
    # Get all genes under selected topics
    selected_genes = []
    for topic, genes in selected_topics.items():
        if n_genes is not None:
            selected_genes.extend(genes[:n_genes])  # Only take the top n_genes
        else:
            selected_genes.extend(genes)  # Take all genes

    # Unique set of selected genes
    selected_genes = list(set(selected_genes))
    # Ensure genes are in adata.var_names
    valid_genes = [gene for gene in selected_genes if gene in adata.var_names]
    if len(valid_genes) == 0:
        raise ValueError("Selected genes not found in adata.var_names, please check gene names.")

    # Get gene expression matrix (spots × selected_genes)
    gene_expr_matrix = adata[:, valid_genes].X.toarray() if hasattr(adata[:, valid_genes].X, "toarray") else adata[:, valid_genes].X

    gene_expr_matrix = gene_expr_matrix.T  # (selected_genes × spots)

    # PCA embedding
    pca = PCA(n_components=n_pca_components, random_state=random_state)
    gene_expr_pca = pca.fit_transform(gene_expr_matrix)

    # Choose embedding method
    if method == "umap":
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state)
    elif method == "tsne":
        reducer = TSNE(n_components=2, random_state=random_state)
    else:
        raise ValueError("method only supports 'umap' or 'tsne'")

    embedding = reducer.fit_transform(gene_expr_pca)  # (spots × 2)

    # Build DataFrame
    df = pd.DataFrame(embedding, columns=["UMAP1", "UMAP2"])
    df["Gene"] = valid_genes  # Record gene names

    # Build Gene → Topic mapping
    gene_to_topic = {gene: topic for topic, genes in selected_topics.items() for gene in genes if gene in valid_genes}
    df["Topic"] = df["Gene"].map(gene_to_topic)

    return df

def analyze_topics_and_umap(
    adata, 
    method="pearson",  
    corr_threshold=0.2,   
    n_pca_components=50, 
    n_neighbors=15,
    embedding_method="umap",  # Can choose "umap" or "tsne"
    min_dist=0.1, 
    random_state=_seeds.DEFAULT_SEED,
    n_genes=None,  
    topics_list=None  # Can be int or List
):

    # 1. Calculate gene-topic correlation matrix
    compute_gene_topic_corr(adata, method=method)

    # 2. Generate marker genes dictionary
    generate_marker_genes_dict(adata, corr_threshold=corr_threshold)

    # 3. Calculate distance matrix between topics
    distance_matrix = cal_topics_dist_mat(adata, method=method)

    # 4. Select the most dissimilar topics order
    selected_order = select_max_min_order(adata, distance_matrix)

    # 5. Determine topics to plot
    if isinstance(topics_list, int):  # If topics_list is int, take the first topics_list most dissimilar topics
        topics_list = selected_order[:topics_list]
    elif topics_list is None:  # If None, use all topics
        topics_list = selected_order

    # 6. Compute DataFrame for UMAP visualization
    marker_genes_umap_df = compute_umap_marker_genes(
        adata, 
        n_pca_components=n_pca_components, 
        n_neighbors=n_neighbors,
        method=embedding_method,  # Can choose "umap" or "tsne"
        min_dist=min_dist, 
        random_state=random_state, 
        n_genes=n_genes,  
        topics_list=topics_list  
    )

    return marker_genes_umap_df, topics_list

############################## select marker genes for each topics (multigenes)########################################

def generate_multi_marker_genes(adata, corr_threshold=0.2):

    gene_topic_corr = adata.varm.get("gene_topic_corr", None)
    if gene_topic_corr is None:
        raise ValueError("Cannot find 'gene_topic_corr' in adata.varm.")

    genes, topics = gene_topic_corr.shape
    marker_genes_dict = {}

    for topic_idx in range(topics):
        # All gene correlations for current topic
        topic_corrs = gene_topic_corr[:, topic_idx]
        
        # Genes with correlation > threshold
        valid_idx = np.where(topic_corrs > corr_threshold)[0]
        valid_corrs = topic_corrs[valid_idx]
        
        # Sort by correlation in descending order
        sorted_indices = np.argsort(-valid_corrs)
        sorted_valid_idx = valid_idx[sorted_indices]
        sorted_gene_names = adata.var_names[sorted_valid_idx]
        sorted_corrs = valid_corrs[sorted_indices]

        # Build (gene_name, corr_value) list
        gene_corr_pairs = [
            (gene, float(corr)) for gene, corr in zip(sorted_gene_names, sorted_corrs)
        ]

        # Store in dictionary
        marker_genes_dict[str(topic_idx)] = gene_corr_pairs

    adata.uns["marker_genes_multi_dict"] = marker_genes_dict

def match_domain_to_topic(adata, useref="domain", topic_key="W_nmf"):

    if useref not in adata.obs:
        raise ValueError(f"{useref} not in adata.obs")
    if topic_key not in adata.obsm:
        raise ValueError(f"{topic_key} not in adata.obsm")

    domains = adata.obs[useref].astype(str).values
    unique_domains = np.unique(domains)
    topic_probs = adata.obsm[topic_key]  # shape: (n_spots, n_topics)
    n_topics = topic_probs.shape[1]

    domain_mapping_topic = {}

    for domain in unique_domains:
        # Build one-hot vector for this domain
        domain_one_hot = (domains == domain).astype(float)  # shape: (n_spots,)

        # Calculate Pearson correlation with each topic probability column
        corrs = []
        for i in range(n_topics):
            topic_prob_vec = topic_probs[:, i]
            corr, _ = pearsonr(domain_one_hot, topic_prob_vec)
            corrs.append(corr)

        finite = np.isfinite(corrs)
        if not finite.any():
            continue
        best_topic_idx = int(np.argmax(np.where(finite, corrs, -np.inf)))
        domain_mapping_topic[domain] = f"Topic_{best_topic_idx}"
    adata.uns["domain_mapping_topic"] = domain_mapping_topic

    return domain_mapping_topic

def generate_domain_to_genes(adata, 
                             domain_topic_key="domain_mapping_topic", 
                             topic_gene_key="marker_genes_multi_dict", 
                             output_key="domain_to_genes"):

    # Check if required keys exist
    if domain_topic_key not in adata.uns:
        raise KeyError(f"{domain_topic_key} not found in adata.uns, please run domain-topic matching step first.")
    if topic_gene_key not in adata.uns:
        raise KeyError(f"{topic_gene_key} not found in adata.uns, please run marker gene identification step first.")

    domain_to_best_topic = adata.uns[domain_topic_key]
    marker_genes_multi_dict = adata.uns[topic_gene_key]

    # Build domain → genes mapping
    domain_to_genes = {}
    for domain, topic in domain_to_best_topic.items():
        topic_id_match = re.search(r"\d+", topic)
        topic_id = topic_id_match.group(0)
        gene_corr_pairs = marker_genes_multi_dict.get(topic_id, [])
        domain_to_genes[domain] = gene_corr_pairs 

    # Store in adata.uns
    adata.uns[output_key] = domain_to_genes
    print(f">>> generate adata.uns['{output_key}'], contain {len(domain_to_genes)} domain.")

    return domain_to_genes

def run_domain_gene_mapping_pipeline(
    adata,
    useref="domain",
    topic_key="W_nmf",
    corr_threshold=0.2,
    topic_gene_corr_key="gene_topic_corr",
    domain_mapping_topic_key="domain_mapping_topic",
    marker_genes_dict_key="marker_genes_multi_dict",
    domain_to_genes_key="domain_to_genes"
):

    if topic_gene_corr_key not in adata.varm:
        raise KeyError(f"{topic_gene_corr_key} not found in adata.varm.")
    
    print(">>> Step 1: Generating marker genes for topics...")
    generate_multi_marker_genes(adata, corr_threshold=corr_threshold)

    print(">>> Step 2: Matching domains to best topics...")
    match_domain_to_topic(adata, useref=useref, topic_key=topic_key)

    print(">>> Step 3: Generating domain → genes dictionary...")
    generate_domain_to_genes(
        adata,
        domain_topic_key=domain_mapping_topic_key,
        topic_gene_key=marker_genes_dict_key,
        output_key=domain_to_genes_key
    )
    print(">>> Pipeline completed.")
