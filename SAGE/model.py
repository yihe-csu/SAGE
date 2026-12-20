from . import _seeds
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GCNConv
from sklearn.cluster import KMeans

class Encoder_GCN(nn.Module):
    def __init__(self, in_feat, hidden_feat,out_feat, dropout=0.0, act=None):
        super(Encoder_GCN, self).__init__()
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
        super(Decoder_GCN, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.act = act

        self.fc1 = nn.Linear(in_feat, hidden_feat)
        self.gc1 = GCNConv(hidden_feat, out_feat)

    def _hidden(self, x):
        x = self.fc1(x)
        if self.act is not None:
            x = self.act(x)
        return self.dropout(x)

    def _aggregate(self, x, normalized):
        edges, weights = normalized
        return self.gc1.propagate(edges, x=x, edge_weight=weights, size=None)

    def forward(self, x, edge_index_adj, normalized=None):
        x = self._hidden(x)
        if normalized is None:
            return self.gc1(x, edge_index_adj)
        x = self._aggregate(x, normalized)
        return F.linear(x, self.gc1.lin.weight, self.gc1.bias)

    def reconstruction_mse(self, z, normalized, target, block_size):
        """Recompute only a block of gene predictions at a time in backward."""
        hidden = self._aggregate(self._hidden(z), normalized)
        weight = self.gc1.lin.weight
        bias = self.gc1.bias
        total = hidden.new_zeros(())
        for start in range(0, target.size(1), block_size):
            genes = slice(start, start + block_size)
            total = total + checkpoint(
                _reconstruction_sse, hidden, weight[genes],
                None if bias is None else bias[genes], target[:, genes],
                use_reentrant=False, preserve_rng_state=False,
            )
        return total / target.numel()


def _reconstruction_sse(hidden, weight, bias, target):
    return F.mse_loss(F.linear(hidden, weight, bias), target, reduction="sum")


class InnerProductDecoder(nn.Module):
    def __init__(self):
        super(InnerProductDecoder, self).__init__()

    def forward(self, z):
        adj_reconstructed = torch.sigmoid(torch.matmul(z, z.t()))  # Decode edges by inner product
        return adj_reconstructed


class AttentionLayer(torch.nn.Module):
    
    def __init__(self, in_feat, out_feat, dropout=0.0, act=F.relu):
        super(AttentionLayer, self).__init__()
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
    
    def __init__(
        self, dim_in_features, dim_hid_features, dim_out_features, dropout=0.0, act=None, *,
        activation="none", activation_scope="both",
    ):
        super().__init__()
        self.dim_in_features = dim_in_features
        self.dim_hid_features = dim_hid_features
        self.dim_out_features = dim_out_features
        self.dropout = dropout
        if activation not in {"none", "relu"}:
            raise ValueError("activation must be none or relu.")
        if activation_scope not in {"both", "encoder", "decoder"}:
            raise ValueError("activation_scope must be both, encoder, or decoder.")
        # Keep the historical PReLU weight in the state dict for older checkpoints.
        self.act = nn.PReLU() if act is None else act
        encoder_act = F.relu if activation == "relu" and activation_scope != "decoder" else None
        decoder_act = F.relu if activation == "relu" and activation_scope != "encoder" else None
        encoder = (self.dim_in_features, self.dim_hid_features, self.dim_out_features)
        decoder = (self.dim_out_features, self.dim_hid_features, self.dim_in_features)
        self.encode_gcn_coord = Encoder_GCN(*encoder, dropout=dropout, act=encoder_act)
        self.encode_gcn_feat = Encoder_GCN(*encoder, dropout=dropout, act=encoder_act)
        self.decode_gcn = Decoder_GCN(*decoder, dropout=dropout, act=decoder_act)
        self.decode_gcn_att = Decoder_GCN(*decoder, dropout=dropout, act=decoder_act)

        self.attentionlayer = AttentionLayer(self.dim_out_features,self.dim_out_features)
        
    def forward(
        self, features, adj_coord_ei, adj_feat_ei, adj_combine_ei, *,
        normalized_graphs=None, reconstruct=True,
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

    def reconstruction_losses(self, outputs, normalized_graphs, target, block_size):
        decoders = (self.decode_gcn, self.decode_gcn, self.decode_gcn_att)
        return tuple(
            decoder.reconstruction_mse(outputs[f"emb_latent_{view}"], graph, target, block_size)
            for view, decoder, graph in zip(("coord", "feat", "att"), decoders, normalized_graphs)
        )

    def bce_loss(self, adj_reconstructed, adj_original):
  
        # Convert to float type
        adj_original = adj_original.to(torch.float32)
        adj_reconstructed = adj_reconstructed.to(torch.float32)

        # BCE loss, calculate the difference between the reconstructed probability of each node pair and the original adjacency matrix
        loss = F.binary_cross_entropy(adj_reconstructed, adj_original)

        return loss

    def calc_graph_loss(self, results, adj_coord, adj_feat, *, edge_index=False):
        """Compute the weighted positive-edge BCE for the two graph views."""
        z = results['emb_latent_att']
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

    def calc_attn_reg(self, results, mode="per_spot"):
        alpha = results["alpha"]
        if mode == "global":
            alpha = alpha.mean(dim=0)
        elif mode != "per_spot":
            raise ValueError("attention_balance must be per_spot or global.")
        return (alpha - 0.5).square().mean()

def _balanced_assignments(log_scores, n_iters):
    """Balance cluster mass to N/K while returning probability rows."""
    n, k = log_scores.shape
    log_total = log_scores.new_tensor(n / k).log()
    for _ in range(n_iters):
        log_scores = log_scores + (
            log_total - torch.logsumexp(log_scores, dim=0, keepdim=True)
        )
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
