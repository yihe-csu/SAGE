from . import _seeds
from ._graphs import (
    build_v2_graphs,
    expand_khop_halo,
    induced_subgraph_csr,
    pairwise,
    spatial_tiles_kdtree,
)
from functools import cached_property
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from .preprocess import preprocess_adj, get_feature, fix_seed
from .model import (
    SAGE_model,
    SAGEv2Model,
    debiased_cross_view_infonce,
    debiased_edge_infonce,
    sce_loss,
)


def _edge_index(adj, device):
    """Match float32 dense nonzero order, including duplicate and zero entries."""
    csr = adj.tocsr(copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    rows, cols = csr.astype(np.float32, copy=False).nonzero()
    return torch.as_tensor(np.stack((rows, cols)), dtype=torch.long, device=device)


def _edge_index_and_weight(adj, device):
    """Return positive edge indices and float32 edge weights."""
    csr = adj.tocsr(copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    coo = csr.tocoo()
    mask = coo.data > 0
    rows, cols, data = coo.row[mask], coo.col[mask], coo.data[mask]
    ei = torch.as_tensor(np.stack((rows, cols)), dtype=torch.long, device=device)
    ew = torch.as_tensor(data, dtype=torch.float32, device=device)
    return ei, ew


def _positive_loss_edges(adj, device):
    """Return the pairs selected by the legacy float32 normalized-adjacency mask."""
    normalized = preprocess_adj(adj, sparse=True).astype(np.float32)
    normalized.data[~(normalized.data > 0)] = 0
    return _edge_index(normalized, device)


class SAGE:
    def __init__(
        self,
        adata,
        device=torch.device("cpu"),
        learning_rate=None,
        weight_decay=None,
        epochs=600,
        dim_hid=None,
        dim_output=None,
        random_seed=_seeds.DEFAULT_SEED,
        lamda1=10,
        lamda2=1,
        *,
        architecture="v2",
        max_grad_norm=2.0,
        store_reconstruction="auto",
        log_every=10,
        batch_key=None,
        mini_batch="auto",
        tile_size=2048,
        tiles_per_batch=4,
        halo_hops=1,
        cross_batch_pull=0.0,
        extra_views=None,
    ):
        if architecture not in {"v2", "v1"}:
            raise ValueError("architecture must be 'v2' or 'v1'.")
        if mini_batch not in {"auto", True, False}:
            raise ValueError("mini_batch must be 'auto', True, or False.")
        if mini_batch is True and architecture != "v2":
            raise ValueError("mini_batch training requires architecture='v2'.")
        if min(int(tile_size), int(tiles_per_batch), int(halo_hops)) < 1:
            raise ValueError("tile_size, tiles_per_batch, and halo_hops must be positive.")
        if "pre_domain" not in adata.obs:
            raise ValueError("Missing adata.obs['pre_domain']. Run consensus_clustering first.")
        if "feat" not in adata.obsm and "HSG" not in adata.var:
            raise ValueError("Provide adata.obsm['feat'] or run genes_selection first.")
        for key in ("adj_opt", "adj_feat"):
            try:
                pairwise(adata, key)
            except KeyError as error:
                raise ValueError(str(error)) from error
        if adata.n_obs == 0 or adata.obs["pre_domain"].isna().any():
            raise ValueError("Training requires observations and a pre_domain label for each.")
        if batch_key is not None:
            if batch_key not in adata.obs:
                raise ValueError(f"Missing batch_key {batch_key!r} in adata.obs.")
            if adata.obs[batch_key].isna().any():
                raise ValueError(f"batch_key {batch_key!r} contains missing values.")
        if min(lamda1, lamda2) < 0:
            raise ValueError("Loss weights lamda1 and lamda2 must be nonnegative.")
        if max_grad_norm is not None and (not np.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be positive or None.")
        if log_every < 1:
            raise ValueError("log_every must be positive.")

        self.adata = adata.copy()
        self.device = torch.device(device)
        self.architecture = architecture
        self.epochs = epochs
        self.random_seed = random_seed
        self.lamda1 = lamda1
        self.lamda2 = lamda2
        self.max_grad_norm = max_grad_norm
        self.log_every = log_every
        self.batch_key = batch_key
        self.tile_size = int(tile_size)
        self.tiles_per_batch = int(tiles_per_batch)
        self.halo_hops = int(halo_hops)
        self.cross_batch_pull = float(cross_batch_pull)
        self._extra_view_dims = {}
        self._extra_cpu = {}
        self._extra_gpu = {}
        if extra_views is not None:
            if architecture != "v2":
                raise ValueError("extra_views multi-modal fusion requires architecture='v2'.")
            view_map = (
                {str(k): str(v) for k, v in extra_views.items()}
                if isinstance(extra_views, dict)
                else {str(k): str(k) for k in extra_views}
            )
            for vname, obsm_key in view_map.items():
                if obsm_key not in adata.obsm:
                    raise ValueError(f"Missing extra view obsm[{obsm_key!r}] in adata.obsm.")
                arr = np.asarray(adata.obsm[obsm_key], dtype=np.float32)
                if arr.ndim != 2 or arr.shape[0] != adata.n_obs or arr.shape[1] == 0 or not np.isfinite(arr).all():
                    raise ValueError(f"Extra view {obsm_key!r} must be a finite 2-D matrix aligned to n_obs.")
                self._extra_view_dims[vname] = int(arr.shape[1])
                self._extra_cpu[vname] = arr
        self._use_mini_batch = (architecture == "v2") and (
            mini_batch is True or (mini_batch == "auto" and self.adata.n_obs > 20_000)
        )
        if store_reconstruction == "auto":
            self.store_reconstruction = not self._use_mini_batch
        else:
            self.store_reconstruction = bool(store_reconstruction)
        self.n_clusters = adata.obs["pre_domain"].nunique()
        fix_seed(self.random_seed)

        self.model = None
        self.optimizer = None

        if batch_key is not None:
            b_codes, b_uniques = pd.factorize(self.adata.obs[batch_key])
            self.n_batches = int(len(b_uniques))
            self._batch_ids_cpu = b_codes.astype(np.int64) if self.n_batches > 1 else None
        else:
            self.n_batches = 1
            self._batch_ids_cpu = None
        self._batch_ids = None

        if "feat" not in self.adata.obsm:
            get_feature(self.adata)

        feat_arr = np.asarray(self.adata.obsm["feat"], dtype=np.float32)
        if feat_arr.ndim != 2 or feat_arr.shape[1] == 0 or not np.isfinite(feat_arr).all():
            raise ValueError("Training requires at least one feature and finite feature values.")
        self.dim_input = feat_arr.shape[1]

        if self._use_mini_batch:
            self._features_cpu = feat_arr
            self.features = torch.from_numpy(self._features_cpu)
        else:
            self._features_cpu = None
            self.features = torch.as_tensor(feat_arr, dtype=torch.float32, device=self.device)
            for vname, arr in self._extra_cpu.items():
                self._extra_gpu[vname] = torch.as_tensor(arr, dtype=torch.float32, device=self.device)

        if architecture == "v2":
            coord, feat, self.regime, self.spatial_granularity, self.spatial_irregularity = build_v2_graphs(
                self.adata, self.dim_input, batch_key=batch_key
            )
            self.adj_combine = (coord + feat).tocsr()
            default_hid = min(128, max(64, self.dim_input))
            default_out = 24
            self.learning_rate = 1.2e-3 if learning_rate is None else learning_rate
            self.weight_decay = 1e-4 if weight_decay is None else weight_decay
            self.dim_hid = default_hid if dim_hid is None else dim_hid
            self.dim_output = default_out if dim_output is None else dim_output
            pre_codes = pd.factorize(self.adata.obs["pre_domain"])[0].astype(np.int64)
            counts_np = np.bincount(pre_codes).astype(np.float64)
            self._pre_domain_hhi = float(np.sum((counts_np / max(counts_np.sum(), 1.0)) ** 2))
            self._cf_dense = None

            if self._use_mini_batch:
                self._adj_coord_csr = coord.tocsr()
                self._adj_feat_csr = feat.tocsr()
                self._adj_combine_csr = self.adj_combine
                self._pre_domain_cpu = pre_codes
                self._pre_domain = None
                self._x_var = max(float(np.var(self._features_cpu[: min(self.adata.n_obs, 50_000)])), 1e-4)
                if "spatial" in self.adata.obsm:
                    self._tiles = spatial_tiles_kdtree(
                        self.adata.obsm["spatial"],
                        target_size=self.tile_size,
                        batch_ids=self._batch_ids_cpu,
                    )
                else:
                    n_obs = self.adata.n_obs
                    self._tiles = [
                        np.arange(i, min(i + self.tile_size, n_obs), dtype=np.intp)
                        for i in range(0, n_obs, self.tile_size)
                    ]
                self._tile_batch_labels = (
                    [int(self._batch_ids_cpu[t[0]]) for t in self._tiles]
                    if self._batch_ids_cpu is not None
                    else [0] * len(self._tiles)
                )
            else:
                self._tiles = None
                self.adj_edge_index, c_ew = _edge_index_and_weight(coord, self.device)
                self.adj_feat_edge_index, f_ew = _edge_index_and_weight(feat, self.device)
                self.adj_combine_index, comb_ew = _edge_index_and_weight(self.adj_combine, self.device)
                self._normalized_graphs = (
                    gcn_norm(self.adj_edge_index, c_ew, num_nodes=self.adata.n_obs, dtype=self.features.dtype),
                    gcn_norm(self.adj_feat_edge_index, f_ew, num_nodes=self.adata.n_obs, dtype=self.features.dtype),
                    gcn_norm(self.adj_combine_index, comb_ew, num_nodes=self.adata.n_obs, dtype=self.features.dtype),
                )
                self._pre_domain = torch.as_tensor(pre_codes, dtype=torch.long, device=self.device)
                if self._batch_ids_cpu is not None:
                    self._batch_ids = torch.as_tensor(self._batch_ids_cpu, dtype=torch.long, device=self.device)
                need_cf = (self.spatial_granularity > 0.15) or (self._pre_domain_hhi > 0.25)
                if need_cf and self.adata.n_obs <= 12000 and self.n_batches == 1:
                    try:
                        cf = pairwise(self.adata, "consensus_freq")
                        if not sp.issparse(cf):
                            self._cf_dense = torch.as_tensor(np.asarray(cf, dtype=np.float16), device=self.device)
                    except KeyError:
                        pass
        else:
            self.regime = "legacy_v1"
            self.spatial_granularity = 0.0
            self.spatial_irregularity = 0.0
            self._tiles = None
            coord = pairwise(self.adata, "adj_opt")
            feat = pairwise(self.adata, "adj_feat")
            self.adj_combine = coord + feat
            self.adj_edge_index = _edge_index(coord, self.device)
            self.adj_feat_edge_index = _edge_index(feat, self.device)
            self.adj_combine_index = _edge_index(self.adj_combine, self.device)
            self._normalized_graphs = tuple(
                gcn_norm(edges, num_nodes=self.adata.n_obs, dtype=self.features.dtype)
                for edges in (self.adj_edge_index, self.adj_feat_edge_index, self.adj_combine_index)
            )
            self._coord_loss_edges = _positive_loss_edges(coord, self.device)
            self._feat_loss_edges = _positive_loss_edges(feat, self.device)
            self.learning_rate = 0.001 if learning_rate is None else learning_rate
            self.weight_decay = 0.0 if weight_decay is None else weight_decay
            self.dim_hid = 64 if dim_hid is None else dim_hid
            self.dim_output = 32 if dim_output is None else dim_output

        if min(self.dim_hid, self.dim_output) < 1:
            raise ValueError("Hidden and latent dimensions must be positive.")

    @cached_property
    def adj(self):
        """Legacy dense normalized coordinate adjacency, materialized on access."""
        return torch.as_tensor(preprocess_adj(pairwise(self.adata, "adj_opt")), dtype=torch.float32, device=self.device)

    @cached_property
    def adj_feat(self):
        """Legacy dense normalized feature adjacency, materialized on access."""
        return torch.as_tensor(preprocess_adj(pairwise(self.adata, "adj_feat")), dtype=torch.float32, device=self.device)

    @cached_property
    def graph_neigh(self):
        """Legacy dense spatial adjacency with self-loops, materialized on access."""
        key = "graph_neigh" if "graph_neigh" in self.adata.obsm else "adj"
        neighbors = pairwise(self.adata, key)
        dense = neighbors.toarray() if hasattr(neighbors, "toarray") else neighbors
        return torch.as_tensor(dense + np.eye(neighbors.shape[0]), dtype=torch.float32, device=self.device)

    def _new_model(self):
        if self.architecture == "v2":
            # Smooth continuous GPR prior from point-process granularity s in [0, 1]
            s_hop = float(self.spatial_granularity) ** 0.5
            gpr_init = (
                2.8 - 2.4 * s_hop,
                -1.0 + 0.9 * s_hop,
                -2.5 + 2.6 * s_hop,
            )
            return SAGEv2Model(
                self.dim_input,
                self.dim_hid,
                self.dim_output,
                dropout=0.05,
                gpr_init_logits=gpr_init,
                n_batches=self.n_batches if self.n_batches > 1 else None,
                extra_view_dims=self._extra_view_dims or None,
            ).to(self.device)
        return SAGE_model(self.dim_input, self.dim_hid, self.dim_output).to(self.device)

    def _forward(self, *, reconstruct=True):
        if self.architecture == "v2":
            return self.model(
                self.features,
                self._normalized_graphs,
                reconstruct=reconstruct,
                batch_ids=self._batch_ids,
                extra_features=self._extra_gpu or None,
            )
        return self.model(
            self.features,
            self.adj_edge_index,
            self.adj_feat_edge_index,
            self.adj_combine_index,
            normalized_graphs=self._normalized_graphs,
            reconstruct=reconstruct,
        )

    def _subgraph_tensors(self, node_idx):
        n_sub = len(node_idx)
        xb = torch.as_tensor(self._features_cpu[node_idx], dtype=torch.float32, device=self.device)
        c_ei, c_ew = _edge_index_and_weight(induced_subgraph_csr(self._adj_coord_csr, node_idx), self.device)
        f_ei, f_ew = _edge_index_and_weight(induced_subgraph_csr(self._adj_feat_csr, node_idx), self.device)
        cb_ei, cb_ew = _edge_index_and_weight(induced_subgraph_csr(self._adj_combine_csr, node_idx), self.device)
        ng = (
            gcn_norm(c_ei, c_ew, num_nodes=n_sub, dtype=xb.dtype),
            gcn_norm(f_ei, f_ew, num_nodes=n_sub, dtype=xb.dtype),
            gcn_norm(cb_ei, cb_ew, num_nodes=n_sub, dtype=xb.dtype),
        )
        batch_b = (
            torch.as_tensor(self._batch_ids_cpu[node_idx], dtype=torch.long, device=self.device)
            if self._batch_ids_cpu is not None
            else None
        )
        extra_b = (
            {
                vname: torch.as_tensor(arr[node_idx], dtype=torch.float32, device=self.device)
                for vname, arr in self._extra_cpu.items()
            }
            if self._extra_cpu
            else None
        )
        return xb, ng, c_ei, f_ei, batch_b, extra_b

    def _interleaved_tile_order(self, rng):
        """Interleave tiles across slices so every mini-batch/inference chunk spans multiple slices."""
        n_tiles = len(self._tiles)
        if self.n_batches <= 1:
            return rng.permutation(n_tiles).tolist()
        by_batch = {}
        for tid, b in enumerate(self._tile_batch_labels):
            by_batch.setdefault(b, []).append(tid)
        for tids in by_batch.values():
            rng.shuffle(tids)
        b_keys = list(by_batch.keys())
        rng.shuffle(b_keys)
        order = []
        max_len = max(len(v) for v in by_batch.values())
        for pos in range(max_len):
            for b in b_keys:
                if pos < len(by_batch[b]):
                    order.append(by_batch[b][pos])
        return order

    def _v2_step_loss(
        self,
        results,
        x_var,
        *,
        features=None,
        adj_edge_index=None,
        adj_feat_edge_index=None,
        pre_domain=None,
        consensus_freq=None,
        batch_ids=None,
    ):
        feats = self.features if features is None else features
        c_ei = self.adj_edge_index if adj_edge_index is None else adj_edge_index
        f_ei = self.adj_feat_edge_index if adj_feat_edge_index is None else adj_feat_edge_index
        pre_d = self._pre_domain if pre_domain is None else pre_domain
        cf = self._cf_dense if consensus_freq is None else consensus_freq
        b_ids = self._batch_ids if batch_ids is None else batch_ids

        loss_recon_coord = F.mse_loss(feats, results["emb_recon_coord"]) / x_var
        loss_recon_feat = F.mse_loss(feats, results["emb_recon_feat"]) / x_var
        loss_recon_att = F.mse_loss(feats, results["emb_recon_att"]) / x_var
        l_rec = (loss_recon_coord + loss_recon_feat + 2.0 * loss_recon_att) / 4.0

        pc = self.model.proj_coord(results["emb_latent_coord"])
        pf = self.model.proj_feat(results["emb_latent_feat"])
        pa = self.model.proj_att(results["emb_latent_att"])

        if b_ids is not None:
            # Multi-slice: mask cross-slice negatives in edge InfoNCE so homologous domains never repel
            edge_debias = dict(consensus_freq=None, pre_domain=None, batch_ids=b_ids)
            cv_debias = dict(consensus_freq=None, pre_domain=pre_d, batch_ids=b_ids)
        else:
            edge_debias = dict(consensus_freq=cf, pre_domain=None if cf is not None else pre_d)
            cv_debias = edge_debias

        # Continuous spatial-granularity weighting (s in [0, 1], zero discrete regime branches)
        s = float(self.spatial_granularity)
        w_rec = 6.0 - 3.0 * s
        w_graph = 0.40 + 0.60 * s
        w_c = 0.45 + 0.25 * s
        sce_w = 0.25 * (s ** 0.5)
        direct_nce = 0.15 * s

        if sce_w > 0:
            l_rec = l_rec + sce_w * sce_loss(results["emb_recon_att"], feats)

        l_edge_c = debiased_edge_infonce(pa, c_ei, **edge_debias)
        l_edge_f = debiased_edge_infonce(pa, f_ei, **edge_debias)
        l_cv = debiased_cross_view_infonce(pc, pf, **cv_debias)
        graph_loss = w_c * l_edge_c + (1.0 - w_c) * l_edge_f + 0.30 * l_cv

        if self.model.extra_projs is not None:
            ex_losses = [
                debiased_cross_view_infonce(
                    pa, self.model.extra_projs[vname](results[f"emb_latent_{vname}"]), **cv_debias
                )
                for vname in self.model.extra_view_names
            ]
            graph_loss = graph_loss + 0.20 * (sum(ex_losses) / len(ex_losses))

        if direct_nce > 0:
            za_n = F.normalize(results["emb_latent_att"], dim=-1)
            graph_loss = graph_loss + direct_nce * debiased_edge_infonce(
                za_n, c_ei, **edge_debias
            )

        if self.cross_batch_pull > 0 and b_ids is not None and f_ei.numel() > 0:
            cross_mask = b_ids[f_ei[0]] != b_ids[f_ei[1]]
            if cross_mask.any():
                c_edges = f_ei[:, cross_mask]
                if c_edges.size(1) > 16384:
                    perm = torch.randperm(c_edges.size(1), device=feats.device)[:16384]
                    c_edges = c_edges[:, perm]
                za = results["emb_latent_att"]
                l_pull = F.mse_loss(za[c_edges[0]], za[c_edges[1]]) / za.var().clamp_min(1e-4)
                graph_loss = graph_loss + self.cross_batch_pull * l_pull

        target_gate = 1.0 / float(results["alpha"].shape[1])
        loss_att = (results["alpha"].mean(dim=0) - target_gate).square().mean()
        total_loss = (
            (self.lamda1 / 10.0) * w_rec * l_rec
            + w_graph * graph_loss
            + (self.lamda2 * 0.5) * loss_att
        )
        # Store detached scalars so autograd graphs are freed immediately after backward().
        self.loss_recon_coord = loss_recon_coord.detach()
        self.loss_recon_feat = loss_recon_feat.detach()
        self.loss_recon_att = loss_recon_att.detach()
        self.graph_loss = graph_loss.detach()
        self.loss_att = loss_att.detach()
        return total_loss

    def _infer_mini_batch(self):
        """Halo-expanded chunked inference across spatial tiles with bounded GPU VRAM."""
        n_obs = self.adata.n_obs
        n_views = 2 + len(self._extra_view_dims)
        out_buffers = {
            "emb_latent_att": np.empty((n_obs, self.dim_output), dtype=np.float32),
            "emb_latent_coord": np.empty((n_obs, self.dim_output), dtype=np.float32),
            "emb_latent_feat": np.empty((n_obs, self.dim_output), dtype=np.float32),
            "alpha": np.empty((n_obs, n_views), dtype=np.float32),
        }
        for vname in self._extra_view_dims:
            out_buffers[f"emb_latent_{vname}"] = np.empty((n_obs, self.dim_output), dtype=np.float32)
        if self.store_reconstruction:
            for key in ("emb_recon_coord", "emb_recon_feat", "emb_recon_att"):
                out_buffers[key] = np.empty((n_obs, self.dim_input), dtype=np.float32)

        rng = np.random.default_rng(self.random_seed)
        tile_order = self._interleaved_tile_order(rng)
        k_tiles = min(self.tiles_per_batch, len(tile_order))

        with torch.no_grad():
            self.model.eval()
            for start in range(0, len(tile_order), k_tiles):
                grp = tile_order[start : start + k_tiles]
                seed_nodes = np.unique(np.concatenate([self._tiles[t] for t in grp]))
                halo_nodes, seed_pos = expand_khop_halo(
                    self._adj_coord_csr, seed_nodes, hops=self.halo_hops
                )
                xb, ng, _, _, batch_b, extra_b = self._subgraph_tensors(halo_nodes)
                res = self.model(
                    xb, ng, reconstruct=self.store_reconstruction, batch_ids=batch_b, extra_features=extra_b
                )
                for key, buf in out_buffers.items():
                    buf[seed_nodes] = res[key].detach().cpu().numpy()[seed_pos]
        return out_buffers

    def train(self, epochs_t=None):
        if epochs_t is None:
            epochs_t = self.epochs
        if epochs_t < 1:
            raise ValueError("epochs must be positive.")
        if self.model is None:
            self.model = self._new_model()
        if self.optimizer is None:
            if self.architecture == "v2":
                self.optimizer = torch.optim.AdamW(
                    self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
                )
            else:
                self.optimizer = torch.optim.Adam(
                    self.model.parameters(), self.learning_rate, weight_decay=self.weight_decay
                )
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs_t, eta_min=1e-4)
            if self.architecture == "v2"
            else None
        )
        mode_tag = f"mini-batch({len(self._tiles)} tiles)" if self._use_mini_batch else "full-batch"
        batch_tag = f", batches={self.n_batches}" if self.n_batches > 1 else ""
        print(f">>> SAGE ({self.architecture}, regime={self.regime}, {mode_tag}{batch_tag}) model ready, training begins.")

        self.model.train()
        epoch_bar = tqdm(range(epochs_t), desc="Training Progress", dynamic_ncols=True)

        if self._use_mini_batch:
            x_var = torch.tensor(self._x_var, dtype=torch.float32, device=self.device)
            rng = np.random.default_rng(self.random_seed)
            k_tiles = min(self.tiles_per_batch, len(self._tiles))
            tile_queue = []
            for epoch in epoch_bar:
                if len(tile_queue) < k_tiles:
                    tile_queue.extend(self._interleaved_tile_order(rng))
                chosen = tile_queue[:k_tiles]
                del tile_queue[:k_tiles]
                sub_nodes = np.unique(np.concatenate([self._tiles[t] for t in chosen]))
                xb, ng, c_ei, f_ei, batch_b, extra_b = self._subgraph_tensors(sub_nodes)
                pre_b = torch.as_tensor(self._pre_domain_cpu[sub_nodes], dtype=torch.long, device=self.device)
                results = self.model(xb, ng, reconstruct=True, batch_ids=batch_b, extra_features=extra_b)
                loss = self._v2_step_loss(
                    results,
                    x_var,
                    features=xb,
                    adj_edge_index=c_ei,
                    adj_feat_edge_index=f_ei,
                    pre_domain=pre_b,
                    consensus_freq=None,
                    batch_ids=batch_b,
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.max_grad_norm is not None:
                    self.last_grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.max_grad_norm, error_if_nonfinite=True
                    )
                self.optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                if (epoch + 1) % self.log_every == 0 or epoch + 1 == epochs_t:
                    epoch_bar.set_postfix(loss=f"{loss.item():.4f}")
        else:
            x_var = self.features.var().clamp_min(1e-4)
            for epoch in epoch_bar:
                results = self._forward(reconstruct=True)
                if self.architecture == "v2":
                    loss = self._v2_step_loss(results, x_var)
                else:
                    weights = self.get_dynamic_weights(epoch, epochs_t)
                    self.loss_att = self.model.calc_attn_reg(results)
                    self.graph_loss = self.model.calc_graph_loss(
                        results, self._coord_loss_edges, self._feat_loss_edges, edge_index=True
                    )
                    self.loss_recon_coord = F.mse_loss(self.features, results["emb_recon_coord"])
                    self.loss_recon_feat = F.mse_loss(self.features, results["emb_recon_feat"])
                    self.loss_recon_att = F.mse_loss(self.features, results["emb_recon_att"])
                    loss = (
                        weights["recon"] * ((self.loss_recon_coord + self.loss_recon_feat + self.loss_recon_att) / 3)
                        + weights["graph"] * self.graph_loss
                        + weights["att"] * self.loss_att
                    )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.max_grad_norm is not None:
                    self.last_grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.max_grad_norm, error_if_nonfinite=True
                    )
                self.optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                if (epoch + 1) % self.log_every == 0 or epoch + 1 == epochs_t:
                    epoch_bar.set_postfix(loss=f"{loss.item():.4f}")

        print(">>> Optimization finished for ST data!")

        if self._use_mini_batch:
            outputs_np = self._infer_mini_batch()
            for key, arr in outputs_np.items():
                setattr(self, key, torch.from_numpy(arr))
                output_key = key.replace("emb_recon_", "emb_rec_")
                self.adata.obsm[output_key] = arr
            if not self.store_reconstruction:
                for view in ("coord", "feat", "att"):
                    self.adata.obsm.pop(f"emb_rec_{view}", None)
        else:
            with torch.no_grad():
                self.model.eval()
                outputs = self._forward(reconstruct=self.store_reconstruction)
                for key, value in outputs.items():
                    setattr(self, key, value)
                    output_key = key.replace("emb_recon_", "emb_rec_")
                    self.adata.obsm[output_key] = value.detach().cpu().numpy()
                if not self.store_reconstruction:
                    for view in ("coord", "feat", "att"):
                        self.adata.obsm.pop(f"emb_rec_{view}", None)

        if self.architecture == "v2":
            self.adata.uns["sage_v2_info"] = {
                "regime": self.regime,
                "spatial_granularity": round(float(self.spatial_granularity), 4),
                "spatial_irregularity": round(float(self.spatial_irregularity), 4),
                "pre_domain_hhi": round(float(self._pre_domain_hhi), 4),
                "hop_weights": [round(float(v), 4) for v in (self.model.hop_weights or [])],
                "mini_batch": bool(self._use_mini_batch),
                "n_tiles": int(len(self._tiles)) if self._tiles is not None else 1,
                "n_batches": int(self.n_batches),
                "batch_key": self.batch_key,
                "extra_views": list(self._extra_view_dims.keys()),
            }

        return self.adata

    def get_dynamic_weights(self, epoch, max_epoch=300):
        """Dynamic loss weight schedule by training phase (used in legacy v1 architecture)."""
        weights = {
            "recon": float(self.lamda1),
            "graph": 10.0,
            "att": float(self.lamda2),
        }

        phase = epoch / max_epoch

        if phase < 0.3:
            weights["recon"] *= 1.0 - 0.2 * (phase / 0.3)
            weights["graph"] *= 0.8 + 0.2 * (phase / 0.3)
        elif phase < 0.7:
            progress = (phase - 0.3) / 0.4
            weights["recon"] *= 0.8 * (1 - progress) + 0.6 * progress
            weights["graph"] *= 1.2 * (1 - progress) + 1.5 * progress
        else:
            progress = (phase - 0.7) / 0.3
            weights["recon"] *= 0.5 * (1 - progress) + 0.3 * progress
            weights["graph"] = 8.0 * (1 - 0.5 * progress)

        return weights

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        state = torch.load(path, map_location=self.device, weights_only=True)
        if self.model is None:
            self.model = self._new_model()
        self.model.load_state_dict(state)
        self.model.eval()
