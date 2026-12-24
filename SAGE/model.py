from . import _seeds
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch_geometric.nn import GCNConv
from sklearn.cluster import KMeans


class Encoder_GCN(nn.Module):
    def __init__(self, in_feat, hidden_feat, out_feat, dropout=0.0, act=None):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.act = act

        self.gc1 = GCNConv(in_feat, hidden_feat)
        self.fc1 = nn.Linear(hidden_feat, out_feat)

    def forward(self, x, edge_index_adj, normalized=None):
        if normalized is None:
            x = self.gc1(x, edge_index_adj)
        else:
            edges, weights = normalized
            x = self.gc1.propagate(edges, x=self.gc1.lin(x), edge_weight=weights, size=None)
            if self.gc1.bias is not None:
                x = x + self.gc1.bias
        if self.act is not None:
            x = self.act(x)
        return self.fc1(self.dropout(x))


class Decoder_GCN(nn.Module):
    def __init__(self, in_feat, hidden_feat, out_feat, dropout=0.0, act=None):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.act = act

        self.fc1 = nn.Linear(in_feat, hidden_feat)
        self.gc1 = GCNConv(hidden_feat, out_feat)

    def forward(self, x, edge_index_adj, normalized=None):
        x = self.fc1(x)
        if self.act is not None:
            x = self.act(x)
        x = self.dropout(x)
        if normalized is None:
            return self.gc1(x, edge_index_adj)
        edges, weights = normalized
        x = self.gc1.propagate(edges, x=x, edge_weight=weights, size=None)
        return F.linear(x, self.gc1.lin.weight, self.gc1.bias)


class InnerProductDecoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, z):
        return torch.sigmoid(torch.matmul(z, z.t()))


class AttentionLayer(nn.Module):
    def __init__(self, in_feat, out_feat, dropout=0.0, act=F.relu):
        super().__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat

        self.w_omega = Parameter(torch.FloatTensor(in_feat, out_feat))
        self.u_omega = Parameter(torch.FloatTensor(out_feat, 1))

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.w_omega)
        torch.nn.init.xavier_uniform_(self.u_omega)

    def forward(self, emb1, emb2):
        views = torch.stack((emb1, emb2), dim=1)
        scores = (torch.tanh(views @ self.w_omega) @ self.u_omega).squeeze(-1)
        alpha = F.softmax(scores, dim=1)
        return (views.transpose(1, 2) @ alpha.unsqueeze(-1)).squeeze(-1), alpha


class SAGE_model(nn.Module):
    def __init__(self, dim_in_features, dim_hid_features, dim_out_features, dropout=0.0, act=None):
        super().__init__()
        self.dim_in_features = dim_in_features
        self.dim_hid_features = dim_hid_features
        self.dim_out_features = dim_out_features
        self.dropout = dropout
        # Keep the historical PReLU parameter for backward-compatible checkpoint loading.
        self.act = nn.PReLU() if act is None else act

        self.encode_gcn_coord = Encoder_GCN(dim_in_features, dim_hid_features, dim_out_features, dropout=dropout)
        self.encode_gcn_feat = Encoder_GCN(dim_in_features, dim_hid_features, dim_out_features, dropout=dropout)
        self.decode_gcn = Decoder_GCN(dim_out_features, dim_hid_features, dim_in_features, dropout=dropout)
        self.decode_gcn_att = Decoder_GCN(dim_out_features, dim_hid_features, dim_in_features, dropout=dropout)
        self.attentionlayer = AttentionLayer(dim_out_features, dim_out_features)

    def forward(
        self,
        features,
        adj_coord_ei,
        adj_feat_ei,
        adj_combine_ei,
        *,
        normalized_graphs=None,
        reconstruct=True,
    ):
        coord, feat, combined = normalized_graphs or (None, None, None)
        emb_latent_coord = self.encode_gcn_coord(features, adj_coord_ei, coord)
        emb_latent_feat = self.encode_gcn_feat(features, adj_feat_ei, feat)
        emb_latent_att, alpha = self.attentionlayer(emb_latent_coord, emb_latent_feat)
        results = {
            "emb_latent_att": emb_latent_att,
            "emb_latent_coord": emb_latent_coord,
            "emb_latent_feat": emb_latent_feat,
            "alpha": alpha,
        }
        if reconstruct:
            results.update(
                emb_recon_coord=self.decode_gcn(emb_latent_coord, adj_coord_ei, coord),
                emb_recon_feat=self.decode_gcn(emb_latent_feat, adj_feat_ei, feat),
                emb_recon_att=self.decode_gcn_att(emb_latent_att, adj_combine_ei, combined),
            )
        return results

    def bce_loss(self, adj_reconstructed, adj_original):
        return F.binary_cross_entropy(adj_reconstructed.to(torch.float32), adj_original.to(torch.float32))

    def calc_graph_loss(self, results, adj_coord, adj_feat, *, edge_index=False):
        """Compute the weighted positive-edge BCE for the two graph views."""
        z = results["emb_latent_att"]
        if edge_index:
            coord_src, coord_dst = adj_coord
            feat_src, feat_dst = adj_feat
            coord_prob = torch.sigmoid((z[coord_src] * z[coord_dst]).sum(dim=1))
            feat_prob = torch.sigmoid((z[feat_src] * z[feat_dst]).sum(dim=1))
        else:
            sim_matrix = torch.sigmoid(torch.mm(z, z.T))
            coord_prob = sim_matrix[adj_coord > 0]
            feat_prob = sim_matrix[adj_feat > 0]
        loss_coord = F.binary_cross_entropy(coord_prob, torch.ones_like(coord_prob))
        loss_feat = F.binary_cross_entropy(feat_prob, torch.ones_like(feat_prob))
        return 0.3 * loss_coord + 0.7 * loss_feat

    def calc_attn_reg(self, results):
        return (results["alpha"] - 0.5).square().mean()


def _balanced_assignments(log_scores, n_iters):
    """Balance cluster mass to N/K while returning probability rows."""
    n, k = log_scores.shape
    log_total = log_scores.new_tensor(n / k).log()
    for _ in range(n_iters):
        log_scores = log_scores + (log_total - torch.logsumexp(log_scores, dim=0, keepdim=True))
        log_scores = log_scores - torch.logsumexp(log_scores, dim=1, keepdim=True)
    return log_scores.exp()


def sinkhorn_knopp(Q, n_iters=10, epsilon=1e-3):
    """Balance a nonnegative assignment matrix (epsilon is kept for API compatibility)."""
    if Q.ndim != 2 or min(Q.shape) == 0 or n_iters < 1:
        raise ValueError("Expected a nonempty 2-D assignment matrix and n_iters >= 1.")
    if not torch.isfinite(Q).all() or (Q < 0).any():
        raise ValueError("Assignments must be finite and nonnegative.")
    Q = Q.float()
    return _balanced_assignments(Q.clamp_min(torch.finfo(Q.dtype).tiny).log(), n_iters)


class SwAVLoss(nn.Module):
    def __init__(
        self, n_clusters=10, epsilon=0.05, n_iters=10, update_interval=10, *, random_seed=_seeds.DEFAULT_SEED
    ):
        super().__init__()
        if min(n_clusters, n_iters, update_interval) < 1 or epsilon <= 0:
            raise ValueError("SwAV needs positive clusters, iterations, update interval, and temperature.")
        self.n_clusters = n_clusters
        self.temperature = epsilon
        self.n_iters = n_iters
        self.update_interval = update_interval
        self.random_seed = random_seed
        self.current_epoch = 0
        self._last_refresh_epoch = None
        self.kmeans = None
        self.register_buffer("centers", None, persistent=False)

    @torch.no_grad()
    def fit_kmeans(self, z):
        self.kmeans = KMeans(n_clusters=self.n_clusters, n_init=3, random_state=self.random_seed)
        self.kmeans.fit(z.detach().float().cpu().numpy())
        self.centers = torch.as_tensor(self.kmeans.cluster_centers_, device=z.device)

    def _should_update_clusters(self, epoch):
        if self.centers is None:
            return True
        if epoch is None:
            return False
        return (
            self._last_refresh_epoch is None
            or epoch < self.current_epoch
            or epoch - self._last_refresh_epoch >= self.update_interval
        )

    def forward(self, z1, z2, z3, epoch=None):
        if self._should_update_clusters(epoch):
            self.fit_kmeans(z3)
            self._last_refresh_epoch = epoch
        logits1 = -torch.cdist(z1.float(), self.centers) / self.temperature
        logits2 = -torch.cdist(z2.float(), self.centers) / self.temperature
        with torch.no_grad():
            targets1 = _balanced_assignments(logits1, self.n_iters)
            targets2 = _balanced_assignments(logits2, self.n_iters)
        if epoch is not None:
            self.current_epoch = epoch
        return 0.5 * (
            F.kl_div(F.log_softmax(logits1, dim=1), targets2, reduction="batchmean")
            + F.kl_div(F.log_softmax(logits2, dim=1), targets1, reduction="batchmean")
        )


# ============================ SAGE v2.0 Architecture ============================


class DualBranchEncoder(nn.Module):
    """Residual linear + nonlinear GCN encoder with learnable multi-hop GPR propagation.

    The linear branch preserves whole-transcriptome marker amplitude for Gaussian clustering,
    while the gated ELU+LayerNorm branch captures nonlinear interactions. When
    ``gpr_init_logits`` is provided, applies learnable 2-hop Generalized PageRank (GPR)
    weights ``softmax(hop_logits)`` to adapt the spatial receptive field continuously.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        out_dim,
        dropout=0.05,
        appnp_steps=0,
        appnp_alpha=0.2,
        gpr_init_logits=None,
        use_niche_dispersion=False,
    ):
        super().__init__()
        self.appnp_steps = appnp_steps
        self.appnp_alpha = appnp_alpha
        self.use_niche_dispersion = bool(use_niche_dispersion)

        self.gc_lin = GCNConv(in_dim, hid_dim)
        self.fc_lin = nn.Linear(hid_dim, out_dim)

        self.gc_nl = GCNConv(in_dim, hid_dim)
        self.norm_nl = nn.LayerNorm(hid_dim)
        self.fc_nl = nn.Linear(hid_dim, out_dim)
        self.nl_scale = nn.Parameter(torch.tensor(0.20))
        self.drop = nn.Dropout(dropout)
        if self.use_niche_dispersion:
            self.disp_proj = nn.Sequential(
                nn.Linear(hid_dim, hid_dim),
                nn.LayerNorm(hid_dim),
                nn.ELU(),
                nn.Linear(hid_dim, out_dim),
            )
            self.disp_scale = nn.Parameter(torch.tensor(0.15))
        else:
            self.disp_proj = None
            self.disp_scale = None
        if gpr_init_logits is not None:
            self.hop_logits = nn.Parameter(torch.tensor(gpr_init_logits, dtype=torch.float32))
        else:
            self.hop_logits = None

    @staticmethod
    def _propagate_cached(conv, x, normalized):
        edges, weights = normalized
        h = conv.propagate(edges, x=conv.lin(x), edge_weight=weights, size=None)
        if conv.bias is not None:
            h = h + conv.bias
        return h

    def forward(self, x, normalized):
        edges, weights = normalized
        z_lin = self.fc_lin(self._propagate_cached(self.gc_lin, x, normalized))
        if self.use_niche_dispersion:
            h_self = self.gc_nl.lin(x)
            mu = self.gc_nl.propagate(edges, x=h_self, edge_weight=weights, size=None)
            h_nl_pre = mu + self.gc_nl.bias if self.gc_nl.bias is not None else mu
            h_nl = F.elu(self.norm_nl(h_nl_pre))
            z0 = z_lin + self.nl_scale * self.fc_nl(self.drop(h_nl))
            # 2nd-order local neighborhood dispersion: Std_{N(i)}(h_j) = sqrt(E[h^2] - E[h]^2)
            mu2 = self.gc_nl.propagate(edges, x=h_self * h_self, edge_weight=weights, size=None)
            std_nbr = torch.sqrt((mu2 - mu * mu).clamp_min(1e-5))
            z0 = z0 + self.disp_scale * self.disp_proj(std_nbr)
        else:
            h_nl = F.elu(self.norm_nl(self._propagate_cached(self.gc_nl, x, normalized)))
            z0 = z_lin + self.nl_scale * self.fc_nl(self.drop(h_nl))
        if self.hop_logits is not None:
            z1 = self.gc_lin.propagate(edges, x=z0, edge_weight=weights, size=None)
            z2 = self.gc_lin.propagate(edges, x=z1, edge_weight=weights, size=None)
            w = F.softmax(self.hop_logits, dim=0)
            return w[0] * z0 + w[1] * z1 + w[2] * z2
        if self.appnp_steps > 0:
            z = z0
            for _ in range(self.appnp_steps):
                z_prop = self.gc_lin.propagate(edges, x=z, edge_weight=weights, size=None)
                z = (1.0 - self.appnp_alpha) * z0 + self.appnp_alpha * z_prop
            return z
        return z0


class FastDecoder(nn.Module):
    """Hidden-space graph propagation followed by linear gene projection."""

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.gc1 = GCNConv(hid_dim, out_dim)

    def forward(self, z, normalized, batch_ids=None):
        edges, weights = normalized
        h = self.gc1.propagate(edges, x=self.fc1(z), edge_weight=weights, size=None)
        return F.linear(h, self.gc1.lin.weight, self.gc1.bias)


class CondBatchDecoder(nn.Module):
    """Batch-conditioned hidden-space decoder absorbing slice/donor technical shifts."""

    def __init__(self, in_dim, hid_dim, out_dim, n_batches):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.gc1 = GCNConv(hid_dim, out_dim)
        self.batch_bias = nn.Embedding(int(n_batches), out_dim)
        nn.init.zeros_(self.batch_bias.weight)

    def forward(self, z, normalized, batch_ids):
        edges, weights = normalized
        h = self.gc1.propagate(edges, x=self.fc1(z), edge_weight=weights, size=None)
        out = F.linear(h, self.gc1.lin.weight, self.gc1.bias)
        if batch_ids is not None:
            out = out + self.batch_bias(batch_ids)
        return out


class GatedFusion(nn.Module):
    """Adaptive per-spot dual-view fusion."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Tanh(), nn.Linear(dim, 2))

    def forward(self, z1, z2):
        alpha = F.softmax(self.gate(torch.cat((z1, z2), dim=-1)), dim=-1)
        return alpha[:, 0:1] * z1 + alpha[:, 1:2] * z2, alpha


class MultiModalGatedFusion(nn.Module):
    """Generalized M-view per-spot gated fusion with optional modality dropout.

    Supports spatial + transcriptomic views plus arbitrary additional modalities
    (e.g., H&E histology foundation-model embeddings, spatial proteomics, or ATAC).
    """

    def __init__(self, dim, n_views, modality_dropout=0.10):
        super().__init__()
        self.n_views = int(n_views)
        self.modality_dropout = float(modality_dropout)
        self.gate = nn.Sequential(
            nn.Linear(dim * self.n_views, dim),
            nn.Tanh(),
            nn.Linear(dim, self.n_views),
        )

    def forward(self, views):
        stacked = torch.stack(views, dim=1)  # (N, M, D)
        logits = self.gate(torch.cat(views, dim=-1))  # (N, M)
        if self.training and self.modality_dropout > 0 and self.n_views > 2:
            # Randomly drop extra modalities (views >= 2) per spot so core ST views remain robust
            drop = torch.rand((logits.size(0), self.n_views - 2), device=logits.device) < self.modality_dropout
            logits = logits.clone()
            logits[:, 2:] = logits[:, 2:].masked_fill(drop, -1e4)
        alpha = F.softmax(logits, dim=-1)
        fused = (stacked * alpha.unsqueeze(-1)).sum(dim=1)
        return fused, alpha


class ModalityEncoder(nn.Module):
    """Lightweight residual MLP encoder projecting auxiliary modalities (H&E / protein / ATAC) into latent z."""

    def __init__(self, in_dim, hid_dim, out_dim, dropout=0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ProjectionHead(nn.Module):
    """SimCLR-style MLP projection head isolating contrastive geometry from Euclidean z."""

    def __init__(self, dim, proj_dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, proj_dim))

    def forward(self, z):
        return F.normalize(self.net(z), dim=-1)


def sce_loss(x_hat, x_true, gamma=2.0):
    """Scaled Cosine Error (GraphMAE-style) for scale-invariant gene profile alignment."""
    cos = F.cosine_similarity(x_hat, x_true, dim=-1, eps=1e-8)
    return ((1.0 - cos).clamp_min(0.0) ** gamma).mean()


def debiased_edge_infonce(
    p,
    edge_index,
    *,
    pre_domain=None,
    consensus_freq=None,
    batch_ids=None,
    cf_threshold=0.8,
    num_neg=64,
    tau=0.25,
    max_edges=32768,
):
    """Consensus- and batch-debiased Edge InfoNCE avoiding false-negative domain splitting.

    When ``batch_ids`` is supplied (multi-slice integration), cross-slice negatives are
    masked so contrastive repulsion acts strictly within each tissue section and never
    pushes homologous biological domains from different donors/slices apart.
    """
    src, dst = edge_index
    if src.numel() == 0:
        return p.new_zeros(())
    if src.numel() > max_edges:
        perm = torch.randperm(src.numel(), device=p.device)[:max_edges]
        src, dst = src[perm], dst[perm]
    pos = (p[src] * p[dst]).sum(dim=-1, keepdim=True) / tau
    neg_idx = torch.randint(0, p.size(0), (num_neg,), device=p.device)
    neg = (p[src] @ p[neg_idx].T) / tau

    mask = None
    if consensus_freq is not None:
        mask = consensus_freq[src][:, neg_idx] >= cf_threshold
    elif pre_domain is not None:
        mask = pre_domain[src].unsqueeze(1) == pre_domain[neg_idx].unsqueeze(0)

    if batch_ids is not None:
        cross_batch = batch_ids[src].unsqueeze(1) != batch_ids[neg_idx].unsqueeze(0)
        mask = cross_batch if mask is None else (mask | cross_batch)

    if mask is not None:
        all_same = mask.all(dim=1, keepdim=True)
        neg = neg.masked_fill(mask & (~all_same), -1e4)

    logits = torch.cat((pos, neg), dim=1)
    return F.cross_entropy(logits, torch.zeros(logits.size(0), dtype=torch.long, device=p.device))


def batch_aware_edge_infonce(
    p,
    edge_index,
    batch_ids,
    *,
    pre_domain=None,
    consensus_freq=None,
    cf_threshold=0.8,
    num_neg=64,
    tau=0.25,
    max_edges=32768,
):
    """Multi-slice within-batch Debiased Edge InfoNCE."""
    return debiased_edge_infonce(
        p,
        edge_index,
        pre_domain=pre_domain,
        consensus_freq=consensus_freq,
        batch_ids=batch_ids,
        cf_threshold=cf_threshold,
        num_neg=num_neg,
        tau=tau,
        max_edges=max_edges,
    )


def debiased_cross_view_infonce(
    p1,
    p2,
    *,
    pre_domain=None,
    consensus_freq=None,
    batch_ids=None,
    cf_threshold=0.8,
    batch_size=1024,
    tau=0.25,
):
    """Consensus- and batch-debiased symmetric cross-view InfoNCE aligning spatial & feature views."""
    n = p1.size(0)
    if n > batch_size:
        idx = torch.randperm(n, device=p1.device)[:batch_size]
        u, v = p1[idx], p2[idx]
    else:
        idx = None
        u, v = p1, p2
    b = u.size(0)
    logits = (u @ v.T) / tau
    eye = torch.eye(b, dtype=torch.bool, device=p1.device)

    mask = None
    if consensus_freq is not None:
        cf_sub = consensus_freq[idx][:, idx] if idx is not None else consensus_freq
        mask = (cf_sub >= cf_threshold) & (~eye)
    elif pre_domain is not None:
        d = pre_domain[idx] if idx is not None else pre_domain
        mask = (d.unsqueeze(1) == d.unsqueeze(0)) & (~eye)

    if batch_ids is not None:
        b_sub = batch_ids[idx] if idx is not None else batch_ids
        cross_b = (b_sub.unsqueeze(1) != b_sub.unsqueeze(0)) & (~eye)
        mask = cross_b if mask is None else (mask | cross_b)

    if mask is not None:
        l1 = logits.masked_fill(mask, -1e4)
        l2 = logits.T.masked_fill(mask.T, -1e4)
    else:
        l1, l2 = logits, logits.T
    labels = torch.arange(b, device=p1.device)
    return 0.5 * (F.cross_entropy(l1, labels) + F.cross_entropy(l2, labels))


class SAGEv2Model(nn.Module):
    """SAGE v2.0 dual-view / multi-modal residual GPR contrastive autoencoder."""

    def __init__(
        self,
        dim_in_features,
        dim_hid_features=64,
        dim_out_features=24,
        dropout=0.05,
        appnp_coord=0,
        appnp_alpha=0.2,
        gpr_init_logits=None,
        n_batches=None,
        extra_view_dims=None,
        use_niche_dispersion=True,
    ):
        super().__init__()
        self.dim_in_features = dim_in_features
        self.dim_hid_features = dim_hid_features
        self.dim_out_features = dim_out_features
        self.n_batches = int(n_batches) if n_batches is not None else 1
        self.extra_view_names = list(extra_view_dims.keys()) if extra_view_dims else []
        self.use_niche_dispersion = bool(use_niche_dispersion)

        self.encode_gcn_coord = DualBranchEncoder(
            dim_in_features,
            dim_hid_features,
            dim_out_features,
            dropout=dropout,
            appnp_steps=appnp_coord,
            appnp_alpha=appnp_alpha,
            gpr_init_logits=gpr_init_logits,
            use_niche_dispersion=self.use_niche_dispersion,
        )
        self.encode_gcn_feat = DualBranchEncoder(
            dim_in_features, dim_hid_features, dim_out_features,
            dropout=dropout, appnp_steps=0,
        )
        if self.extra_view_names:
            self.extra_encoders = nn.ModuleDict(
                {
                    name: ModalityEncoder(int(extra_view_dims[name]), dim_hid_features, dim_out_features, dropout=dropout)
                    for name in self.extra_view_names
                }
            )
            self.extra_projs = nn.ModuleDict(
                {name: ProjectionHead(dim_out_features, 32) for name in self.extra_view_names}
            )
            self.attentionlayer = MultiModalGatedFusion(dim_out_features, 2 + len(self.extra_view_names))
        else:
            self.extra_encoders = None
            self.extra_projs = None
            self.attentionlayer = GatedFusion(dim_out_features)
        if self.n_batches > 1:
            self.decode_gcn_coord = CondBatchDecoder(
                dim_out_features, dim_hid_features, dim_in_features, self.n_batches
            )
            self.decode_gcn_feat = CondBatchDecoder(
                dim_out_features, dim_hid_features, dim_in_features, self.n_batches
            )
            self.decode_gcn_att = CondBatchDecoder(
                dim_out_features, dim_hid_features, dim_in_features, self.n_batches
            )
        else:
            self.decode_gcn_coord = FastDecoder(dim_out_features, dim_hid_features, dim_in_features)
            self.decode_gcn_feat = FastDecoder(dim_out_features, dim_hid_features, dim_in_features)
            self.decode_gcn_att = FastDecoder(dim_out_features, dim_hid_features, dim_in_features)
        self.proj_coord = ProjectionHead(dim_out_features, 32)
        self.proj_feat = ProjectionHead(dim_out_features, 32)
        self.proj_att = ProjectionHead(dim_out_features, 32)

    @property
    def hop_weights(self):
        if self.encode_gcn_coord.hop_logits is None:
            return None
        return F.softmax(self.encode_gcn_coord.hop_logits.detach(), dim=0).cpu().tolist()

    def forward(self, features, normalized_graphs, *, reconstruct=True, batch_ids=None, extra_features=None):
        ng_c, ng_f, ng_comb = normalized_graphs
        emb_latent_coord = self.encode_gcn_coord(features, ng_c)
        emb_latent_feat = self.encode_gcn_feat(features, ng_f)
        if self.extra_view_names:
            extra_embs = {}
            view_list = [emb_latent_coord, emb_latent_feat]
            for name in self.extra_view_names:
                z_ex = self.extra_encoders[name](extra_features[name])
                extra_embs[name] = z_ex
                view_list.append(z_ex)
            emb_latent_att, alpha = self.attentionlayer(view_list)
        else:
            extra_embs = None
            emb_latent_att, alpha = self.attentionlayer(emb_latent_coord, emb_latent_feat)
        results = {
            "emb_latent_att": emb_latent_att,
            "emb_latent_coord": emb_latent_coord,
            "emb_latent_feat": emb_latent_feat,
            "alpha": alpha,
        }
        if extra_embs is not None:
            for name, z_ex in extra_embs.items():
                results[f"emb_latent_{name}"] = z_ex
        if reconstruct:
            results.update(
                emb_recon_coord=self.decode_gcn_coord(emb_latent_coord, ng_c, batch_ids),
                emb_recon_feat=self.decode_gcn_feat(emb_latent_feat, ng_f, batch_ids),
                emb_recon_att=self.decode_gcn_att(emb_latent_att, ng_comb, batch_ids),
            )
        return results
