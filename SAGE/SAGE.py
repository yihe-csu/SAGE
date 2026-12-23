from . import _seeds
from ._graphs import build_v2_graphs, pairwise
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
        store_reconstruction=True,
        log_every=10,
    ):
        if architecture not in {"v2", "v1"}:
            raise ValueError("architecture must be 'v2' or 'v1'.")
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
        self.store_reconstruction = store_reconstruction
        self.log_every = log_every
        self.n_clusters = adata.obs["pre_domain"].nunique()
        fix_seed(self.random_seed)

        self.model = None
        self.optimizer = None

        if "feat" not in self.adata.obsm:
            get_feature(self.adata)

        self.features = torch.as_tensor(self.adata.obsm["feat"], dtype=torch.float32, device=self.device)
        if self.features.shape[1] == 0 or not torch.isfinite(self.features).all():
            raise ValueError("Training requires at least one feature and finite feature values.")
        self.dim_input = self.features.shape[1]

        if architecture == "v2":
            coord, feat, self.regime = build_v2_graphs(self.adata, self.dim_input)
            self.adj_combine = coord + feat
            self.adj_edge_index, c_ew = _edge_index_and_weight(coord, self.device)
            self.adj_feat_edge_index, f_ew = _edge_index_and_weight(feat, self.device)
            self.adj_combine_index, comb_ew = _edge_index_and_weight(self.adj_combine, self.device)
            self._normalized_graphs = (
                gcn_norm(self.adj_edge_index, c_ew, num_nodes=self.adata.n_obs, dtype=self.features.dtype),
                gcn_norm(self.adj_feat_edge_index, f_ew, num_nodes=self.adata.n_obs, dtype=self.features.dtype),
                gcn_norm(self.adj_combine_index, comb_ew, num_nodes=self.adata.n_obs, dtype=self.features.dtype),
            )
            default_hid = min(128, max(64, self.dim_input))
            default_out = 20 if self.regime == "highres_whole" else 24
            self.learning_rate = 1.2e-3 if learning_rate is None else learning_rate
            self.weight_decay = 1e-4 if weight_decay is None else weight_decay
            self.dim_hid = default_hid if dim_hid is None else dim_hid
            self.dim_output = default_out if dim_output is None else dim_output
            self._pre_domain = torch.as_tensor(
                pd.factorize(self.adata.obs["pre_domain"])[0], dtype=torch.long, device=self.device
            )
            counts = torch.bincount(self._pre_domain).float()
            self._pre_domain_hhi = float((counts / counts.sum()).square().sum().item())
            self._cf_dense = None
            need_cf = (self.regime != "visium_hex") or (self._pre_domain_hhi > 0.25)
            if need_cf and self.adata.n_obs <= 12000:
                try:
                    cf = pairwise(self.adata, "consensus_freq")
                    if not sp.issparse(cf):
                        self._cf_dense = torch.as_tensor(np.asarray(cf, dtype=np.float16), device=self.device)
                except KeyError:
                    pass
        else:
            self.regime = "legacy_v1"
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
            if self.regime == "imaging_niche":
                appnp_coord, appnp_alpha = 2, 0.55
            elif self.regime == "highres_whole":
                appnp_coord, appnp_alpha = 1, 0.15
            else:
                appnp_coord, appnp_alpha = 0, 0.0
            return SAGEv2Model(
                self.dim_input,
                self.dim_hid,
                self.dim_output,
                dropout=0.05,
                appnp_coord=appnp_coord,
                appnp_alpha=appnp_alpha,
            ).to(self.device)
        return SAGE_model(self.dim_input, self.dim_hid, self.dim_output).to(self.device)

    def _forward(self, *, reconstruct=True):
        if self.architecture == "v2":
            return self.model(self.features, self._normalized_graphs, reconstruct=reconstruct)
        return self.model(
            self.features,
            self.adj_edge_index,
            self.adj_feat_edge_index,
            self.adj_combine_index,
            normalized_graphs=self._normalized_graphs,
            reconstruct=reconstruct,
        )

    def _v2_step_loss(self, results, x_var):
        self.loss_recon_coord = F.mse_loss(self.features, results["emb_recon_coord"]) / x_var
        self.loss_recon_feat = F.mse_loss(self.features, results["emb_recon_feat"]) / x_var
        self.loss_recon_att = F.mse_loss(self.features, results["emb_recon_att"]) / x_var
        l_rec = (self.loss_recon_coord + self.loss_recon_feat + 2.0 * self.loss_recon_att) / 4.0

        pc = self.model.proj_coord(results["emb_latent_coord"])
        pf = self.model.proj_feat(results["emb_latent_feat"])
        pa = self.model.proj_att(results["emb_latent_att"])

        debias = dict(
            consensus_freq=self._cf_dense,
            pre_domain=None if self._cf_dense is not None else self._pre_domain,
        )
        if self.regime == "imaging_niche":
            w_rec, w_graph, w_c, sce_w, direct_nce = 3.0, 1.0, 0.70, 0.25, 0.15
        elif self.regime == "highres_whole":
            w_rec, w_graph, w_c, sce_w, direct_nce = 5.0, 0.45, 0.50, 0.25, 0.10
        else:  # visium_hex
            w_rec, w_graph, w_c, sce_w, direct_nce = 6.0, 0.40, 0.45, 0.0, 0.0

        if sce_w > 0:
            l_rec = l_rec + sce_w * sce_loss(results["emb_recon_att"], self.features)

        l_edge_c = debiased_edge_infonce(pa, self.adj_edge_index, **debias)
        l_edge_f = debiased_edge_infonce(pa, self.adj_feat_edge_index, **debias)
        l_cv = debiased_cross_view_infonce(pc, pf, **debias)
        self.graph_loss = w_c * l_edge_c + (1.0 - w_c) * l_edge_f + 0.30 * l_cv

        if direct_nce > 0:
            za_n = F.normalize(results["emb_latent_att"], dim=-1)
            self.graph_loss = self.graph_loss + direct_nce * debiased_edge_infonce(
                za_n, self.adj_edge_index, **debias
            )

        self.loss_att = (results["alpha"].mean(dim=0) - 0.5).square().mean()
        return (
            (self.lamda1 / 10.0) * w_rec * l_rec
            + w_graph * self.graph_loss
            + (self.lamda2 * 0.5) * self.loss_att
        )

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
        print(f">>> SAGE ({self.architecture}, regime={self.regime}) model ready, training begins.")

        x_var = self.features.var().clamp_min(1e-4)
        self.model.train()
        epoch_bar = tqdm(range(epochs_t), desc="Training Progress", dynamic_ncols=True)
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
