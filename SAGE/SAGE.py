from . import _seeds
from ._graphs import pairwise
from functools import cached_property
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from .preprocess import preprocess_adj, get_feature, fix_seed
from .model import SAGE_model


def _edge_index(adj, device):
    """Match float32 dense nonzero order, including duplicate and zero entries."""
    csr = adj.tocsr(copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    rows, cols = csr.astype(np.float32, copy=False).nonzero()
    return torch.as_tensor(np.stack((rows, cols)), dtype=torch.long, device=device)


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
        learning_rate=0.001,
        weight_decay=0.00,
        epochs=600,
        dim_hid=64,
        dim_output=32,
        random_seed=_seeds.DEFAULT_SEED,
        lamda1=10,
        lamda2=1,
        *,
        max_grad_norm=2.0,
        store_reconstruction=True,
        log_every=10,
    ):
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
        if min(dim_hid, dim_output) < 1:
            raise ValueError("Hidden and latent dimensions must be positive.")
        if min(lamda1, lamda2) < 0:
            raise ValueError("Loss weights lamda1 and lamda2 must be nonnegative.")
        if max_grad_norm is not None and (not np.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be positive or None.")
        if log_every < 1:
            raise ValueError("log_every must be positive.")

        self.adata = adata.copy()
        self.device = torch.device(device)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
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

        self.dim_input = self.features.shape[1]
        self.dim_hid = dim_hid
        self.dim_output = dim_output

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
        return SAGE_model(self.dim_input, self.dim_hid, self.dim_output).to(self.device)

    def _forward(self, *, reconstruct=True):
        return self.model(
            self.features,
            self.adj_edge_index,
            self.adj_feat_edge_index,
            self.adj_combine_index,
            normalized_graphs=self._normalized_graphs,
            reconstruct=reconstruct,
        )

    def train(self, epochs_t=None):
        if epochs_t is None:
            epochs_t = self.epochs
        if epochs_t < 1:
            raise ValueError("epochs must be positive.")
        if self.model is None:
            self.model = self._new_model()
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), self.learning_rate, weight_decay=self.weight_decay
            )
        print(">>> SAGE model construction completed, training begins.")

        self.model.train()
        epoch_bar = tqdm(range(epochs_t), desc="Training Progress", dynamic_ncols=True)
        for epoch in epoch_bar:
            results = self._forward(reconstruct=True)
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
        """Dynamic loss weight schedule by training phase."""
        weights = {
            "recon": float(self.lamda1),
            "graph": 10.0,
            "att": float(self.lamda2),
        }

        phase = epoch / max_epoch

        # Phase 1: 0-30% epochs - Feature learning
        if phase < 0.3:
            weights["recon"] *= 1.0 - 0.2 * (phase / 0.3)
            weights["graph"] *= 0.8 + 0.2 * (phase / 0.3)

        # Phase 2: 30-70% epochs - Structure optimization
        elif phase < 0.7:
            progress = (phase - 0.3) / 0.4
            weights["recon"] *= 0.8 * (1 - progress) + 0.6 * progress
            weights["graph"] *= 1.2 * (1 - progress) + 1.5 * progress

        # Phase 3: 70-100% epochs - Fine-tuning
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
