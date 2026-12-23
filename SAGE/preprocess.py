from . import _seeds
from ._moran import gene_moran_key
from ._graphs import cosine_topk, dense_weighted_edges, pairwise, spatial_neighbors, stable_topk
import os
import torch
import random
import numpy as np
import scanpy as sc
import scipy
import scipy.sparse as sp
import pandas as pd
from torch.backends import cudnn
from sklearn.neighbors import NearestNeighbors 
from sklearn.cluster import KMeans
from tqdm import tqdm
from . import utils
from .utils import mclust_R, refine_label
import time
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import igraph as ig
import leidenalg

def construct_interaction_KNN(adata, n_neighbors=7, *, batch_key=None):
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be positive.")
    batch_ids = adata.obs[batch_key].to_numpy() if (batch_key is not None and batch_key in adata.obs) else None
    indices = spatial_neighbors(adata.obsm["spatial"], n_neighbors, batch_ids=batch_ids)
    n, k = indices.shape
    rows = np.repeat(np.arange(n), k)
    cols = indices.ravel()
    valid = cols >= 0
    rows, cols = rows[valid], cols[valid]
    directed = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    adata.obsp["adj"] = directed.maximum(directed.T)


def compute_cosine_similarity_matrix(adata, use_rep='X_pca'):
    embedding = adata.obsm[use_rep]
    cos_sim_mat = cosine_similarity(embedding)
    np.fill_diagonal(cos_sim_mat, 0) 
    adata.obsm["cos_sim_mat"] = cos_sim_mat
    return cos_sim_mat

def optimize_cut_adj_matrix(adata, threshold=0.2, min_neighbors=1):
    """Prune weakest undirected edges while protecting both endpoints."""
    if min_neighbors < 0:
        raise ValueError("min_neighbors must be nonnegative.")
    adj = pairwise(adata, "adj").tocsr()
    consensus = pairwise(adata, "consensus_freq")
    edges = sp.triu(adj, k=1).tocoo()
    scores = np.asarray(consensus[edges.row, edges.col]).ravel() if edges.nnz else np.empty(0)
    degree = np.diff(adj.indptr).copy()
    cut_spots = np.zeros(adj.shape[0], dtype=int)
    retained = np.ones(edges.nnz, dtype=bool)
    for idx in np.argsort(scores, kind="stable"):
        if scores[idx] >= threshold:
            break
        i, j = edges.row[idx], edges.col[idx]
        if degree[i] > min_neighbors and degree[j] > min_neighbors:
            retained[idx] = False
            degree[i] -= 1
            degree[j] -= 1
            cut_spots[[i, j]] = 1

    upper = sp.csr_matrix(
        (edges.data[retained], (edges.row[retained], edges.col[retained])), shape=adj.shape
    )
    result = upper + upper.T + sp.diags(adj.diagonal(), format="csr")
    result.eliminate_zeros()
    return result, {
        "removed_edges": int((~retained).sum()),
        "final_neighbors_per_node": np.diff(result.indptr),
    }, cut_spots


################# feature graph #################

def construct_interaction_by_feat(adata, n_neighbors=7, *, block_size=256):
    if "X_pca" not in adata.obsm:
        raise ValueError("Missing adata.obsm['X_pca'] for feature graph construction.")
    top_neighbors = cosine_topk(adata.obsm["X_pca"], 7, block_size)
    return _add_feature_edges(pairwise(adata, "adj"), pairwise(adata, "consensus_freq"), top_neighbors, n_neighbors)


def _add_feature_edges(adj, consensus, top_neighbors, max_added_degree):
    if max_added_degree < 0:
        raise ValueError("max_added_degree must be nonnegative.")
    result = adj.tolil(copy=True)
    added = np.zeros(result.shape[0], dtype=int)
    k = top_neighbors.shape[1]
    for i, neighbors in enumerate(top_neighbors):
        if sp.issparse(consensus):
            row = consensus.getrow(i)
            scores = dict(zip(row.indices, row.data))
            strong = {j for j, p in scores.items() if j != i and p == 1}
            eligible = sorted((j for j in scores if j != i), key=lambda j: (-scores[j], j))
        else:
            row = consensus[i]
            scores = row
            strong = set(np.flatnonzero(row == 1)) - {i}
            eligible = ()
            if len(strong) < k:
                ranking = np.array(row, dtype=float)
                ranking[i] = -np.inf
                eligible = stable_topk(ranking, k)
        allowed = strong if len(strong) >= k else strong | set(eligible[:k])
        ranked = sorted(allowed.intersection(neighbors), key=lambda j: (-scores[j], j))
        for j in ranked:
            if added[i] >= max_added_degree:
                break
            if i != j and added[j] < max_added_degree and result[i, j] == 0:
                result[i, j] = result[j, i] = 1
                added[i] += 1
                added[j] += 1

    return result.tocsr(), {
        "added_edges": int(added.sum() // 2),
        "final_added_edges_per_node": added,
    }


def optimize_add_adj_matrix(adj_matrix, pairwise_probabilities, cosine_sim_matrix, max_edges_per_spot):
    """Compatibility entry point for callers with a precomputed cosine matrix."""
    scores = cosine_sim_matrix.astype(float, copy=True)
    np.fill_diagonal(scores, -np.inf)
    top_neighbors = np.argsort(-scores, axis=1, kind="stable")[:, :min(7, max(0, scores.shape[0] - 1))]
    return _add_feature_edges(adj_matrix, pairwise_probabilities, top_neighbors, max_edges_per_spot)


def pre_cluster(adata, method="mclust", n_clusters=7, res=1, dims=25, radius=20, refinement=False):
    if 'highly_variable' not in adata.var.keys():
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
        
    if 'X_pca' not in adata.obsm.keys():
        hvg_bool = adata.var['highly_variable']
        hvg_genes = adata.var_names[hvg_bool].tolist()

        pca = PCA(n_components=dims, random_state=_seeds.DEFAULT_SEED)
        embedding = pca.fit_transform(adata[:, hvg_genes].X)
        adata.obsm['X_pca'] = embedding

    adata = utils.clustering(
        adata, 
        data=adata.obsm['X_pca'][:, :dims], 
        method=method, 
        n_clusters=n_clusters, 
        radius=radius, 
        res=res,
        refinement=refinement
    )
    
    adata.obs['domain'] = adata.obs['domain'].astype("int")
    adata.obs['domain'] = adata.obs['domain'].astype("category")
    adata.obs['pre_domain'] = adata.obs['domain']

    print(">>> Pre-clustering finished successfully!")
    print(f">>> Clustering labels stored in `adata.obs['pre_domain'] and ['{method}']`.")
    return adata

def topics_selection(adata, n_topics=10, *, moran_threshold=0.2, rf_drop_fraction=0.1, device="auto"):

    if adata.n_obs < 3:
        raise ValueError("Moran's I topic selection requires at least three observations.")
    if not 0 <= rf_drop_fraction < 1:
        raise ValueError("rf_drop_fraction must be in [0, 1).")
    if not np.isfinite(adata.obsm["spatial"]).all():
        raise ValueError("Spatial coordinates must be finite.")
    sc.pp.neighbors(
        adata, use_rep="spatial", n_neighbors=min(7, adata.n_obs),
        key_added="sage_spatial_neighbors", random_state=_seeds.DEFAULT_SEED,
    )
    connectivities = adata.obsp["sage_spatial_neighbors_connectivities"]
    cache_key = gene_moran_key(adata, connectivities)
    if "genes_mri" not in adata.var or adata.uns.get("sage_genes_moran_key") != cache_key:
        start_time = time.perf_counter()
        gene_vectors = adata.X.T
        if sp.issparse(gene_vectors):
            gene_vectors = gene_vectors.tocsr()
        adata.var["genes_mri"] = sc.metrics.morans_i(connectivities, gene_vectors)
        adata.uns["sage_genes_moran_key"] = cache_key
        print(f">>> Gene Moran's I calculated in {time.perf_counter() - start_time:.2f} seconds.")

    print(">>> Step1: Starting NMF calculation...")
    adata = utils.perform_nmf(adata, n_topics=n_topics, random_state=_seeds.DEFAULT_SEED, max_iter=500, device=device)

    print(">>> Step2: Filtering based on Topics Moran's I values...")
    adata, topic_mri_list = utils.calculate_MRI_for_topics(adata)
    adata = utils.filter_and_update_nmf_topics(adata, topic_mri_list, threshold=moran_threshold)
    
    print(">>> Step3: Filtering based on Random Forest importances...")
    sorted_indices, sorted_importance = utils.fit_rf_and_extract_importance(adata)
    final_topics_list = utils.filter_top_topics_by_importance(adata, threshold=rf_drop_fraction)

    adata.uns["sage_topic_config"] = {
        "n_topics": n_topics, "moran_threshold": moran_threshold, "rf_drop_fraction": rf_drop_fraction,
    }
    print(f">>> {len(final_topics_list)} topics selected !")

    print(">>> adata.obsm['W_nmf'], adata.varm['H_nmf'] generate!")
    print(">>> adata.uns['topic_mri_list'] generate!")
    print(">>> adata.uns['sorted_indices_imp'] generate!")
    print(">>> adata.uns['final_topics'] generate!")

def genes_selection(adata, n_genes=3000, lower_p=15, upper_p=95, *, compute_markers=True):
    adata = utils.get_top_n_genes_for_topics(adata, n=100)
    utils.select_genes_from_hvgs(adata, total_genes=n_genes, lower_p=lower_p, upper_p=upper_p)
    adata = utils.create_genes_add_column(adata, n_max=n_genes // 4)
    adata = utils.create_genes_del_column(adata, n_max=n_genes // 4)
    adata = utils.create_HSGs_column(adata)
    print(">>> HSGs selected!")
    print(">>> adata.var['HSG'] generated!")

    if not compute_markers:
        return adata

    ##### generate marker_genes_dict (by the way)#########
    # 1. Compute gene-topic correlation matrix
    utils.compute_gene_topic_corr(adata, method="pearson")
    print(">>> adata.varm['gene_topic_corr'] generate! (method='pearson')")
    # 2. Generate marker genes dictionary
    utils.generate_marker_genes_dict(adata, corr_threshold=0.2)
    print(">>> adata.uns['marker_genes_all_dict'] generate! (corr_threshold=0.2)")
    return adata

def get_feature(adata):
    """Extracts feature matrix from selected genes and generates augmented features."""

    HSG_bool = adata.var['HSG']
    HSGs = adata.var_names[HSG_bool].tolist()

    # Extract feature matrix, keep sparse format if possible to save memory
    feat = adata[:, HSGs].X

    if scipy.sparse.issparse(feat):
        feat = feat.toarray()  # Convert to dense only if needed
    if feat.shape[0] * feat.shape[1] > 20_000_000:
        feat = np.asarray(feat, dtype=np.float32)

    adata.obsm['feat'] = feat

def normalize_adj(adj, *, sparse=False):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1)).flatten()
    
    # Handle zero-degree nodes safely
    d_inv_sqrt = np.zeros_like(rowsum, dtype=float)
    nonzero_mask = rowsum > 0
    d_inv_sqrt[nonzero_mask] = np.power(rowsum[nonzero_mask], -0.5)

    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj_normalized = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
    return adj_normalized if sparse else adj_normalized.toarray()

def preprocess_adj(adj, *, sparse=False):
    """Normalize the adjacency and add identity, optionally keeping it sparse."""
    adj_normalized = normalize_adj(adj, sparse=True) + sp.eye(adj.shape[0])
    return adj_normalized if sparse else adj_normalized.toarray()

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def preprocess_adj_sparse(adj):
    adj = sp.coo_matrix(adj)
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_mx_to_torch_sparse_tensor(adj_normalized)    

def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8' 
    

def consensus_clustering(
    adata,
    method="leiden",
    resolution_range=(1.0, 5.0, 0.1),
    n_neighbors=7,
    use_rep="X_pca",
    dims=25,
    radius=20,
    refinement=True,
    *,
    random_seed=None,
    consensus_mode="auto",
    consensus_k=15,
    block_size=256,
    batch_key=None,
):
    """Run multi-resolution consensus clustering and store pre_domain and consensus_freq.

    ``consensus_mode='auto'`` uses ``'full'`` for datasets with <= 10,000 spots and
    switches to memory-bounded ``'candidate'`` mode on larger high-resolution tissues.
    """
    seed = _seeds.DEFAULT_SEED if random_seed is None else random_seed
    consensus_seed = _seeds.CONSENSUS_SEED if random_seed is None else random_seed
    cluster_labels = []       # Store labels for DataFrame
    param_list = []           # Store each tested parameter value

    start_time = time.time()
    
    if method != "leiden" and use_rep not in adata.obsm:
        raise ValueError(f"Missing adata.obsm[{use_rep!r}] for consensus clustering")
    params = np.arange(*resolution_range)
    if not params.size:
        raise ValueError("resolution_range must contain at least one value")

    # Ensure neighbor graph is computed (Leiden only)
    if method == 'leiden':
        sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=n_neighbors, key_added='sage_consensus_neighbors', random_state=consensus_seed)

    print(f">>> Starting {method} clustering...")

    # Iterate through resolution or cluster number range
    for param in tqdm(params, desc=f"Running {method} clustering"):
        if method == 'leiden':
            sc.tl.leiden(adata, resolution=param, random_state=consensus_seed, neighbors_key='sage_consensus_neighbors')
            labels = adata.obs['leiden'].astype(int).values
        
        elif method == 'kmeans':
            kmeans = KMeans(n_clusters=int(param), random_state=consensus_seed, n_init=10)
            labels = kmeans.fit_predict(adata.obsm[use_rep])
        
        elif method == 'gmm':
            fit = utils.fit_eee_gmm(adata.obsm[use_rep][:, :dims], int(param), seeds=(seed,))
            labels = fit["labels"]

        elif method == 'mclust': 
            mclust_R(adata, data=adata.obsm[use_rep][:, :dims], num_cluster=int(param), random_seed=seed)
            labels = adata.obs['mclust'].to_numpy(dtype=int, copy=True)
        else:
            raise ValueError("Method must be 'leiden', 'kmeans', 'gmm', or 'mclust'.")

        cluster_labels.append(labels)
        param_list.append(param)

    print(f">>> {method} clustering finished. Time elapsed: {time.time() - start_time:.2f} seconds")

    columns = [f"{method}_{p:.2f}" for p in param_list]
    if len(set(columns)) != len(columns):
        # Preserve the full parameters in run metadata even when formatted labels collide.
        columns = [f"{label}_step_{i}" for i, label in enumerate(columns)]
    clusters_df = pd.DataFrame(
        np.array(cluster_labels).T, 
        index=adata.obs.index,
        columns=columns
    )
    
    if block_size < 1 or consensus_mode not in {"auto", "full", "candidate"} or consensus_k < 1:
        raise ValueError("Expected auto, full, or candidate consensus and positive neighbor/block size.")
    effective_mode = ("full" if adata.n_obs <= 10000 else "candidate") if consensus_mode == "auto" else consensus_mode
    print(f">>> Computing consensus matrix (mode={effective_mode})...")
    labels = np.asarray(cluster_labels)
    n_runs, n = labels.shape
    if effective_mode == "full":
        # Accumulate one row block at a time and allocate only the final dense matrix.
        pairwise_probabilities = np.empty((n, n), dtype=np.float64)
        count_dtype = np.min_scalar_type(n_runs)
        for start in range(0, n, block_size):
            stop = min(start + block_size, n)
            counts = np.zeros((stop - start, n), dtype=count_dtype)
            for run_labels in labels:
                counts += run_labels[start:stop, None] == run_labels[None, :]
            np.divide(counts, n_runs, out=pairwise_probabilities[start:stop])
        np.fill_diagonal(pairwise_probabilities, 0)
        edges, weights = dense_weighted_edges(pairwise_probabilities, block_size)
    else:
        batch_ids = adata.obs[batch_key].to_numpy() if (batch_key is not None and batch_key in adata.obs) else None
        spatial = spatial_neighbors(adata.obsm["spatial"], consensus_k, batch_ids=batch_ids)
        transcriptomic = cosine_topk(adata.obsm[use_rep], consensus_k, block_size)
        neighbors = np.concatenate((spatial, transcriptomic), axis=1)
        source = np.repeat(np.arange(n), neighbors.shape[1])
        target = neighbors.ravel()
        valid = target >= 0
        source, target = source[valid], target[valid]
        mask = sp.csr_matrix((np.ones(len(source), dtype=bool), (source, target)), shape=(n, n))
        rows, cols = mask.maximum(mask.T).nonzero()
        weights = np.zeros(len(rows), dtype=np.float64)
        for run_labels in labels:
            weights += run_labels[rows] == run_labels[cols]
        weights /= n_runs
        retain = weights > 0
        rows, cols, weights = rows[retain], cols[retain], weights[retain]
        pairwise_probabilities = sp.csr_matrix((weights, (rows, cols)), shape=(n, n))
        edges = np.column_stack((rows, cols))
        del rows, cols

    print(">>> Performing final Leiden clustering on consensus graph...")
    graph = ig.Graph(n=n, edges=edges, directed=True)
    del edges
    partition = leidenalg.find_partition(
        graph, leidenalg.SurpriseVertexPartition, weights=weights, seed=seed
    )
    print(">>> Consensus clustering completed.")

    con_domain = np.array(partition.membership)
    adata.obs["pre_domain"] = con_domain
    if refinement:
        new_type = refine_label(adata, radius, key='pre_domain', batch_key=batch_key)
        adata.obs['pre_domain'] = new_type
    clusters_df[f'{method}_con'] = con_domain

    adata.obsm["clusters_results"] = clusters_df

    adata.obs["pre_domain"] = adata.obs["pre_domain"].astype("category")
    adata.obsp["consensus_freq"] = pairwise_probabilities
    adata.uns["sage_consensus_config"] = {
        "method": method, "parameters": params.tolist(), "use_rep": use_rep, "dims": dims,
        "seed": seed, "run_seed": consensus_seed, "refinement": refinement,
        "consensus_mode": consensus_mode, "consensus_k": consensus_k, "block_size": block_size,
    }

    print(">>> adata.obs['pre_domain'] generated!")
    print(">>> adata.obsp['consensus_freq'] generated!")
    print(">>> adata.obsm['clusters_results'] generated!")


def calculate_add_side_accuracy(adj_matrix_before, adj_matrix_after, ground_truth):
    # Convert adjacency matrices to COO format for easy access
    coo_before = adj_matrix_before.tocoo()
    coo_after = adj_matrix_after.tocoo()

    # Extract added edges
    added_edges = []
    for i, j in zip(coo_after.row, coo_after.col):
        if adj_matrix_before[i, j] == 0:  # Only consider new edges
            added_edges.append((i, j))
    
    # Count how many added edges connect nodes of the same class
    correct_additions = 0
    for i, j in added_edges:
        if ground_truth[i] == ground_truth[j]:
            correct_additions += 1
    
    # Calculate accuracy
    if len(added_edges) > 0:
        accuracy = correct_additions / len(added_edges)
    else:
        accuracy = 0.0  # If no new edges, accuracy is 0
    
    return accuracy

def calculate_cut_side_accuracy(adj_matrix_before, adj_matrix_after, ground_truth):

    # Get removed edges
    edges_before = set(tuple(sorted((i, j))) for i, j in zip(*adj_matrix_before.nonzero()) if i < j)
    edges_after = set(tuple(sorted((i, j))) for i, j in zip(*adj_matrix_after.nonzero()) if i < j)
    removed_edges = edges_before - edges_after  # Find removed edges

    # Count how many removed edges connect nodes of different classes
    correct_removed = 0
    total_removed = len(removed_edges)
    
    for i, j in removed_edges:
        if ground_truth[i] != ground_truth[j]:
            correct_removed += 1  # If connects different classes, correct removal

    # Calculate accuracy
    if total_removed > 0:
        accuracy = correct_removed / total_removed
    else:
        accuracy = 0.0  # If no edges removed, accuracy is 0
    
    return accuracy


def optimize_graph_topology(
    adata,
    n_neig_coord=6,
    cut_side_thr=0.1,
    min_neighbor=2,
    n_neig_feat=20,
    verbose=False,
    use_rep=None,
    *,
    batch_key=None,
):
    if verbose and (use_rep is None or use_rep not in adata.obs):
        raise ValueError("verbose diagnostics require an existing ground-truth column in use_rep.")
    # ----- Step 1: Construct initial coord-based graph -----
    construct_interaction_KNN(adata, n_neighbors=n_neig_coord, batch_key=batch_key)

    adj_opt, opt_info_1, cut_spots = optimize_cut_adj_matrix(
        adata,
        threshold=cut_side_thr,
        min_neighbors=min_neighbor,
    )
    adata.obsp["adj_opt"] = adj_opt
    adata.obs["cut_spots"] = cut_spots
    adata.obs["cut_spots"] = adata.obs["cut_spots"].astype("category")
    print(">>> adata.obsp['adj_opt'] generated!")

    if verbose:
        print(f"Removed edges (cut-side): {opt_info_1['removed_edges']}")
        adj = pairwise(adata, "adj")
        ground_truth = adata.obs[use_rep].values
        acc_cut = calculate_cut_side_accuracy(adj, adj_opt, ground_truth)
        print(f"Cut-side accuracy: {acc_cut:.3f}")

    # ----- Step 2: Construct feature-based graph -----
    adj_feat, opt_info_2 = construct_interaction_by_feat(adata, n_neighbors=n_neig_feat)
    adata.obsp["adj_feat"] = adj_feat
    print(">>> adata.obsp['adj_feat'] generated!")

    if verbose:
        print(f"Added edges (add-side): {opt_info_2['added_edges']}")
        adj = pairwise(adata, "adj")
        ground_truth = adata.obs[use_rep].values
        acc_add = calculate_add_side_accuracy(adj, adj_feat, ground_truth)
        print(f"Add-side accuracy: {acc_add:.3f}")
