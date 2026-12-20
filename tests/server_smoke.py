"""Short DLPFC screen for correctness and options, not a performance benchmark."""

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import SAGE
from SAGE._graphs import pairwise


def load_slice(folder, n_spots):
    matrix = folder / "filtered_feature_bc_matrix"
    a = sc.read_mtx(matrix / "matrix.mtx.gz").T.copy()
    a.X = a.X.tocsr()
    barcodes = pd.read_csv(matrix / "barcodes.tsv.gz", header=None, sep="\t")
    genes = pd.read_csv(matrix / "features.tsv.gz", header=None, sep="\t")
    meta = pd.read_csv(folder / "metadata.tsv", sep="\t").set_index("barcode", verify_integrity=True)
    positions = pd.read_csv(
        folder / "spatial" / "tissue_positions_list.csv", header=None,
        names=["barcode", "in_tissue", "row", "col", "pixel_row", "pixel_col"],
    ).set_index("barcode", verify_integrity=True)
    a.obs_names = barcodes[0].astype(str)
    a.var_names = genes[1].astype(str)
    a.var_names_make_unique()
    labels = meta.loc[a.obs_names, "layer_guess"]
    indices = np.flatnonzero(labels.notna())
    selected = np.sort(np.random.default_rng(42).choice(indices, min(len(indices), n_spots), replace=False))
    a = a[selected].copy()
    a.obs["truth"] = labels.loc[a.obs_names].astype(str)
    a.obsm["spatial"] = positions.loc[a.obs_names, ["pixel_col", "pixel_row"]].to_numpy()
    sc.pp.filter_genes(a, min_cells=5)
    most_expressed = np.argsort(np.asarray(a.X.sum(axis=0)).ravel(), kind="stable")[-1200:]
    a = a[:, np.sort(most_expressed)].copy()
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=350)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=20, mask_var="highly_variable", svd_solver="arpack", random_state=42)
    return a


def run(folder, n_spots, epochs, checkpoint_epochs=(), selected_variants=None):
    start = perf_counter()
    a = load_slice(folder, n_spots)
    SAGE.consensus_clustering(
        a, method="kmeans", resolution_range=(3, 7), refinement=False,
        random_seed=42, consensus_mode="full",
    )
    SAGE.topics_selection(a, n_topics=10, moran_threshold=0.1)
    SAGE.genes_selection(a, n_genes=350)
    SAGE.optimize_graph_topology(a, min_neighbor=2)
    print("Prepared", a.shape, "topics", len(a.uns["final_topics"]), "HSG", int(a.var.HSG.sum()))

    variants = {
        "default": ({}, {}),
        "uncached_gcn": ({}, {}),
        "swav": ({"swav_weight": 0.02}, {}),
        "relu": ({"activation": "relu"}, {}),
        "swav_delayed": ({
            "swav_weight": 0.02, "swav_warmup_epochs": epochs // 5,
            "swav_ramp_epochs": max(1, epochs // 10), "swav_update_interval": 20,
        }, {}),
        "relu_encoder": ({"activation": "relu", "activation_scope": "encoder"}, {}),
        "negative_edges": ({"negative_edge_weight": 0.2}, {}),
        "global_attention": ({"attention_balance": "global"}, {}),
        "topic_fag": ({}, {"feature_rep": "topic"}),
        "independent_fag": ({}, {"feature_base": "independent"}),
    }
    if selected_variants:
        unknown = set(selected_variants) - set(variants)
        if unknown:
            raise ValueError(f"Unknown variants: {sorted(unknown)}")
        variants = {name: variants[name] for name in selected_variants}
    results = {}
    for name, (model_options, graph_options) in variants.items():
        data = a.copy()
        if graph_options:
            SAGE.optimize_graph_topology(data, **graph_options)
        trainer = SAGE.SAGE(
            data, epochs=epochs, random_seed=42, store_reconstruction=False, profile=True, **model_options
        )
        if name == "uncached_gcn":
            trainer._normalized_graphs = None
        t = perf_counter()
        out = trainer.train(checkpoint_epochs=checkpoint_epochs)
        train_seconds = perf_counter() - t
        emb = out.obsm["emb_latent_att"]
        assert np.isfinite(emb).all()
        SAGE.clustering(out, emb, method="kmeans", n_clusters=out.obs.truth.nunique(), refinement=True, radius=8)
        stats = {
            "train_seconds": round(train_seconds, 3), "training_profile": trainer.training_profile,
            "ari": adjusted_rand_score(out.obs.truth, out.obs.domain),
            "nmi": normalized_mutual_info_score(out.obs.truth, out.obs.domain),
            "fag_nnz": pairwise(out, "adj_feat").nnz,
        }
        if name == "default":
            SAGE.clustering(out, emb, method="mclust", n_clusters=out.obs.truth.nunique())
            assert out.obs.domain.nunique() == out.obs.truth.nunique()
        by_epoch = {}
        for epoch, embedding in trainer.embedding_checkpoints.items():
            SAGE.clustering(
                out, embedding, method="kmeans", n_clusters=out.obs.truth.nunique(), refinement=True, radius=8,
            )
            by_epoch[epoch] = {
                "ari": adjusted_rand_score(out.obs.truth, out.obs.domain),
                "nmi": normalized_mutual_info_score(out.obs.truth, out.obs.domain),
            }
        if by_epoch:
            stats["checkpoints"] = by_epoch
        results[name] = stats
        print(name, stats, flush=True)
    return {
        "n_spots": a.n_obs, "n_genes": a.n_vars, "n_hsg": int(a.var.HSG.sum()),
        "n_topics": len(a.uns["final_topics"]), "epochs": epochs, "variants": results,
        "seconds": round(perf_counter() - start, 3),
        "process_peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--spots", default=800, type=int)
    parser.add_argument("--epochs", default=4, type=int)
    parser.add_argument("--output", default=Path("server_smoke.json"), type=Path)
    parser.add_argument("--checkpoints", nargs="*", type=int, default=())
    parser.add_argument("--variants", nargs="+")
    args = parser.parse_args()
    result = run(args.dataset, args.spots, args.epochs, args.checkpoints, args.variants)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
