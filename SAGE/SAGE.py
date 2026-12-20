from . import _seeds
from ._graphs import pairwise
from functools import cached_property
from numbers import Integral
from time import perf_counter
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import negative_sampling
from .preprocess import preprocess_adj, get_feature, fix_seed
from .model import SAGE_model, SwAVLoss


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


class SAGE():
    def __init__(
        self, 
        adata,
        device=torch.device('cpu'),
        learning_rate=0.001,
        weight_decay=0.00,
        epochs=600, 
        dim_hid=64,
        dim_output=32,
        random_seed=_seeds.DEFAULT_SEED,
        lamda1=10,
        lamda2=1,
        *,
        swav_weight=0.0,
        max_grad_norm=2.0,
        store_reconstruction=True,
        profile=False,
        log_every=10,
        activation="none",
        dropout=0.0,
        negative_edge_weight=0.0,
        attention_balance="per_spot",
        reconstruction_block_size=None,
        swav_warmup_epochs=0,
        swav_ramp_epochs=0,
        swav_update_interval=10,
        swav_temperature=0.05,
        activation_scope="both",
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
        self.adata = adata.copy()
        self.device = torch.device(device)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.random_seed = random_seed
        self.lamda1 = lamda1
        self.lamda2 = lamda2
        if not np.isfinite(swav_weight) or swav_weight < 0 or (
            max_grad_norm is not None and (not np.isfinite(max_grad_norm) or max_grad_norm <= 0)
        ):
            raise ValueError("swav_weight must be nonnegative and max_grad_norm positive or None.")
        if (
            not all(isinstance(value, Integral) for value in (
                swav_warmup_epochs, swav_ramp_epochs, swav_update_interval
            ))
            or min(swav_warmup_epochs, swav_ramp_epochs) < 0
            or swav_update_interval < 1
            or not np.isfinite(swav_temperature)
            or swav_temperature <= 0
        ):
            raise ValueError("Invalid SwAV warmup, ramp, update interval, or temperature.")
        self.swav_weight = swav_weight
        self.swav_warmup_epochs = swav_warmup_epochs
        self.swav_ramp_epochs = swav_ramp_epochs
        self.swav_update_interval = swav_update_interval
        self.swav_temperature = swav_temperature
        if log_every < 1:
            raise ValueError("log_every must be positive.")
        self.max_grad_norm = max_grad_norm
        self.store_reconstruction = store_reconstruction
        if reconstruction_block_size is not None and (
            not isinstance(reconstruction_block_size, Integral) or reconstruction_block_size < 1
        ):
            raise ValueError("reconstruction_block_size must be a positive integer or None.")
        self.reconstruction_block_size = reconstruction_block_size
        self.profile = profile
        self.log_every = log_every
        if not 0 <= dropout < 1 or negative_edge_weight < 0 or min(lamda1, lamda2) < 0:
            raise ValueError("Expected 0 <= dropout < 1 and nonnegative loss weights.")
        if attention_balance not in {"per_spot", "global"} or activation not in {"none", "relu"}:
            raise ValueError("Unsupported activation or attention_balance.")
        if adata.n_obs == 0 or adata.obs["pre_domain"].isna().any():
            raise ValueError("Training requires observations and a pre_domain label for each.")
        if min(dim_hid, dim_output) < 1:
            raise ValueError("Hidden and latent dimensions must be positive.")
        if activation_scope not in {"both", "encoder", "decoder"}:
            raise ValueError("Unsupported activation_scope.")
        self.activation = activation
        self.activation_scope = activation_scope
        self.dropout = dropout
        self.negative_edge_weight = negative_edge_weight
        self.attention_balance = attention_balance
        self.n_clusters = adata.obs["pre_domain"].nunique()
        fix_seed(self.random_seed)

        # Initialize model, loss function, and optimizer
        self.model = None
        self.loss_CSL = None
        self.optimizer = None
        self.swav_loss = None

        if 'feat' not in self.adata.obsm.keys():
            get_feature(self.adata)

        self.features = torch.as_tensor(self.adata.obsm["feat"], dtype=torch.float32, device=self.device)
        if self.features.shape[1] == 0 or not torch.isfinite(self.features).all():
            raise ValueError("Training requires at least one feature and finite feature values.")
        coord = pairwise(self.adata, "adj_opt")
        feat = pairwise(self.adata, "adj_feat")
        self.adj_combine = coord + feat
        self.adj_edge_index = _edge_index(coord, device)
        self.adj_feat_edge_index = _edge_index(feat, device)
        self.adj_combine_index = _edge_index(self.adj_combine, device)
        self._normalized_graphs = tuple(
            gcn_norm(edges, num_nodes=self.adata.n_obs, dtype=self.features.dtype)
            for edges in (self.adj_edge_index, self.adj_feat_edge_index, self.adj_combine_index)
        )
        self._coord_loss_edges = _positive_loss_edges(coord, device)
        self._feat_loss_edges = _positive_loss_edges(feat, device)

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
        return SAGE_model(
            self.dim_input, self.dim_hid, self.dim_output, dropout=self.dropout,
            activation=self.activation, activation_scope=self.activation_scope,
        ).to(self.device)

    def _forward(self, *, reconstruct):
        return self.model(
            self.features, self.adj_edge_index, self.adj_feat_edge_index, self.adj_combine_index,
            normalized_graphs=self._normalized_graphs, reconstruct=reconstruct,
        )

    def _swav_multiplier(self, epoch):
        if epoch < self.swav_warmup_epochs:
            return 0.
        if self.swav_ramp_epochs:
            remaining = epoch - self.swav_warmup_epochs + 1
            return self.swav_weight * min(1., remaining / self.swav_ramp_epochs)
        return self.swav_weight

    def train(self, epochs_t=None, *, checkpoint_epochs=()):
        """Fit and optionally retain fused embeddings at 1-based training epochs."""
        if epochs_t is None:
            epochs_t = self.epochs
        if epochs_t < 1:
            raise ValueError("epochs must be positive.")
        checkpoints = set(checkpoint_epochs)
        if any(not isinstance(epoch, Integral) or not 1 <= epoch <= epochs_t for epoch in checkpoints):
            raise ValueError("checkpoint_epochs must be integers in [1, epochs].")
        self.embedding_checkpoints = {}
        if self.model is None:
            self.model = self._new_model()
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(self.model.parameters(), self.learning_rate, weight_decay=self.weight_decay)
        print(">>> SAGE model construction completed, training begins.")

        self.model.train()
        epoch_bar = tqdm(range(epochs_t), desc="Training Progress", dynamic_ncols=True)
        timing = self.training_profile = {
            "forward": 0., "loss": 0., "reconstruction": 0., "backward_step": 0.,
        }

        def timestamp():
            if not self.profile:
                return 0.
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return perf_counter()

        block_size = self.reconstruction_block_size
        use_blocks = block_size is not None and block_size < self.dim_input and self._normalized_graphs is not None
        for epoch in epoch_bar:
            start = timestamp()
            results = self._forward(reconstruct=not use_blocks)
            after_forward = timestamp()
            timing["forward"] += after_forward - start

            weights = self.get_dynamic_weights(epoch, epochs_t)
            swav_coefficient = self._swav_multiplier(epoch) * weights["kl"]
            self.loss_KL = self.features.new_zeros(())
            if swav_coefficient:
                if self.swav_loss is None:
                    self.swav_loss = SwAVLoss(
                        n_clusters=self.n_clusters, random_seed=self.random_seed,
                        epsilon=self.swav_temperature, update_interval=self.swav_update_interval,
                    )
                self.loss_KL = self.swav_loss(
                    results["emb_latent_coord"], results["emb_latent_feat"],
                    results["emb_latent_att"], epoch=epoch,
                )

            self.loss_att = self.model.calc_attn_reg(results, self.attention_balance)
            self.graph_loss = self.model.calc_graph_loss(
                results, self._coord_loss_edges, self._feat_loss_edges, edge_index=True
            )
            if self.negative_edge_weight:
                negative_edges = negative_sampling(
                    self.adj_combine_index, num_nodes=self.adata.n_obs,
                    num_neg_samples=self.adj_combine_index.shape[1], method="sparse",
                )
                if negative_edges.numel():
                    src, dst = negative_edges
                    z = results["emb_latent_att"]
                    self.graph_loss = self.graph_loss + self.negative_edge_weight * F.softplus(
                        (z[src] * z[dst]).sum(dim=1)
                    ).mean()
            before_reconstruction = timestamp()
            if use_blocks:
                reconstruction_losses = self.model.reconstruction_losses(
                    results, self._normalized_graphs, self.features, block_size
                )
            else:
                reconstruction_losses = tuple(
                    F.mse_loss(self.features, results[f"emb_recon_{view}"])
                    for view in ("coord", "feat", "att")
                )
            self.loss_recon_coord, self.loss_recon_feat, self.loss_recon_att = reconstruction_losses

            after_reconstruction = timestamp()
            timing["reconstruction"] += after_reconstruction - before_reconstruction
            loss = (
                weights['recon'] * ((self.loss_recon_coord + self.loss_recon_feat + self.loss_recon_att) / 3) +
                weights['graph'] * self.graph_loss +
                swav_coefficient * self.loss_KL +
                weights['att'] * self.loss_att
            )

            before_backward = timestamp()
            timing["loss"] += before_reconstruction - after_forward + before_backward - after_reconstruction
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.max_grad_norm is not None:
                self.last_grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.max_grad_norm, error_if_nonfinite=True
                )
            self.optimizer.step()
            timing["backward_step"] += timestamp() - before_backward
            if (epoch + 1) % self.log_every == 0 or epoch + 1 == epochs_t:
                epoch_bar.set_postfix(loss=f"{loss.item():.4f}")
            if epoch + 1 in checkpoints and epoch + 1 != epochs_t:
                self.model.eval()
                with torch.no_grad():
                    z = self._forward(reconstruct=False)["emb_latent_att"]
                    self.embedding_checkpoints[epoch + 1] = z.cpu().numpy()
                self.model.train()

        print(">>> Optimization finished for ST data!")

        with torch.no_grad():
            self.model.eval()

            outputs = self._forward(reconstruct=self.store_reconstruction)
            if epochs_t in checkpoints:
                self.embedding_checkpoints[epochs_t] = outputs["emb_latent_att"].cpu().numpy()
            for key, value in outputs.items():
                setattr(self, key, value)
                output_key = key.replace("emb_recon_", "emb_rec_")
                self.adata.obsm[output_key] = value.detach().cpu().numpy()
            if not self.store_reconstruction:
                for view in ("coord", "feat", "att"):
                    self.adata.obsm.pop(f"emb_rec_{view}", None)

            return self.adata

    def get_dynamic_weights(self, epoch, max_epoch=300):
        """Dynamic weight calculation by phase"""
        # Basic weight configuration
        weights = {
            'recon': float(self.lamda1),   # Feature reconstruction group
            'graph': 10.0,   # Graph structure
            'kl': 5.0,       # Clustering loss
            'att': float(self.lamda2)       # Attention regularization
        }

        phase = epoch / max_epoch

        # Phase 1: 0-30% epochs - Feature learning
        if phase < 0.3:
            weights['recon'] *= 1.0 - 0.2 * (phase / 0.3)  # Slowly decay
            weights['graph'] *= 0.8 + 0.2 * (phase / 0.3)  # Slowly increase
            weights['kl'] *= 0.5 * (phase / 0.3)           # Linear growth from 0

        # Phase 2: 30-70% epochs - Structure optimization
        elif phase < 0.7:
            progress = (phase - 0.3) / 0.4
            weights['recon'] *= 0.8 * (1 - progress) + 0.6 * progress
            weights['graph'] *= 1.2 * (1 - progress) + 1.5 * progress
            weights['kl'] *= 1.0 + 2.0 * progress

        # Phase 3: 70-100% epochs - Clustering fine-tuning
        else:
            progress = (phase - 0.7) / 0.3
            weights['recon'] *= 0.5 * (1 - progress) + 0.3 * progress
            weights['graph'] = 8.0 * (1 - 0.5 * progress)
            weights['kl'] = 15.0 * (1 + 0.2 * progress)

        return weights

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        state = torch.load(path, map_location=self.device, weights_only=True)
        if self.model is None:
            self.model = self._new_model()
        self.model.load_state_dict(state)
        self.model.eval()
