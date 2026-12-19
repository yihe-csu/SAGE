from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
import scanpy as sc
import torch

import SAGE
from test_runtime import example


class CorrectnessTests(TestCase):
    def test_swav_is_differentiable_and_refreshes(self):
        torch.manual_seed(42)
        left = torch.randn(24, 4, requires_grad=True)
        right = torch.randn(24, 4, requires_grad=True)
        loss = SAGE.SwAVLoss(3, update_interval=2)
        with patch.object(loss, "fit_kmeans", wraps=loss.fit_kmeans) as refresh:
            value = loss(left, right, (left + right) / 2, epoch=0)
            for grad in torch.autograd.grad(value, (left, right)):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.norm().item(), 0)
            loss(left, right, left, epoch=1)
            loss(left, right, left, epoch=2)
            self.assertEqual(refresh.call_count, 2)

    def test_sinkhorn_rectangular_margins(self):
        q = SAGE.sinkhorn_knopp(torch.rand(32, 4) + 0.1, n_iters=30)
        torch.testing.assert_close(q.sum(1), torch.ones(32))
        torch.testing.assert_close(q.sum(0), torch.full((4,), 8.))

    def test_clipping_uses_current_gradients(self):
        trainer = SAGE.SAGE(example(), epochs=1, max_grad_norm=0.01)
        trainer.train()
        norm = torch.stack([p.grad.norm() for p in trainer.model.parameters() if p.grad is not None]).norm()
        self.assertLessEqual(norm.item(), 0.01001)
        self.assertGreater(trainer.last_grad_norm.item(), 0.01)

    def test_final_leiden_uses_supplied_embedding(self):
        a = example()
        a.obsm["spatial"] = np.random.default_rng(91).random((a.n_obs, 2))
        sc.pp.neighbors(a, use_rep="spatial", n_neighbors=4)
        x = a.obsm["X_pca"]
        SAGE.clustering(a, x, method="leiden")
        self.assertEqual(a.uns["neighbors"]["params"]["use_rep"], "spatial")
        self.assertEqual(a.uns["sage_cluster_neighbors"]["params"]["use_rep"], "X_sage_cluster")
        np.testing.assert_array_equal(a.obsm["X_sage_cluster"], x)

    def test_pruning_minimum_degree_and_unique_edge_count(self):
        a = SimpleNamespace(obsm={"adj": sp.csr_matrix(np.ones((4, 4)) - np.eye(4)),
                                  "consensus_freq": np.zeros((4, 4))})
        result, stats, _ = SAGE.optimize_cut_adj_matrix(a)
        self.assertTrue((np.diff(result.indptr) >= 1).all())
        self.assertEqual(stats["removed_edges"], (a.obsm["adj"].nnz - result.nnz) // 2)
        self.assertEqual((result != result.T).nnz, 0)

    def test_hsg_candidates_respect_moran_filter(self):
        a = example()
        genes = {0: {"rank_lower": 60}}
        ranks = np.ones((a.n_vars, len(a.uns["final_topics"])), dtype=int)
        candidate = a.var_names[0]
        a.varm["H_nmf"][:] = 0.
        a.varm["H_nmf"][0, 2] = 10.
        with patch("SAGE.utils.filter_genes_by_mri", return_value={}) as filter_fn:
            self.assertEqual(SAGE.select_SVGs(a, genes, ranks), set())
            self.assertIn(candidate, filter_fn.call_args.args[1])

    def test_consensus_seed_repeats_partition(self):
        outputs = []
        for _ in range(2):
            a = example()
            SAGE.consensus_clustering(a, method="kmeans", resolution_range=(2, 5),
                                      refinement=False, random_seed=13)
            outputs.append(a.obs["pre_domain"].to_numpy())
        np.testing.assert_array_equal(*outputs)

class EfficiencyTests(TestCase):
    def test_cached_decoder_matches_gcn_output_and_gradients(self):
        trainer = SAGE.SAGE(example())
        model = SAGE.SAGE_model(trainer.dim_input, trainer.dim_hid, trainer.dim_output)
        features = trainer.features.detach().requires_grad_()
        args = (features, trainer.adj_edge_index, trainer.adj_feat_edge_index, trainer.adj_combine_index)
        reference = model(*args)
        optimized = model(*args, normalized_graphs=trainer._normalized_graphs)
        for key in reference:
            torch.testing.assert_close(optimized[key], reference[key], atol=1e-6, rtol=1e-5)
        old_loss = sum(v.square().mean() for v in reference.values())
        new_loss = sum(v.square().mean() for v in optimized.values())
        for actual, expected in zip(torch.autograd.grad(new_loss, (features, model.decode_gcn.gc1.lin.weight)),
                                    torch.autograd.grad(old_loss, (features, model.decode_gcn.gc1.lin.weight))):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_refine_labels_bounds_and_optional_outputs(self):
        a = example()
        a.obsm["spatial"] = np.arange(a.n_obs)[:, None]
        self.assertEqual(len(SAGE.refine_label(a, 999, "pre_domain")), a.n_obs)
        m = SAGE.SAGE(a, epochs=1, store_reconstruction=False, profile=True)
        out = m.train()
        self.assertNotIn("emb_rec_att", out.obsm)
        self.assertGreater(m.training_profile["forward"], 0)

    def test_gene_correlation_dense_and_sparse(self):
        a = example()
        column = np.ones(a.n_obs, dtype=np.float32)
        a.X[:, 0] = column
        b = a.copy()
        b.X = sp.csr_matrix(b.X)
        for method in ("pearson", "cosine"):
            SAGE.compute_gene_topic_corr(a, method=method, block_size=13)
            SAGE.compute_gene_topic_corr(b, method=method, block_size=11)
            np.testing.assert_allclose(a.varm["gene_topic_corr"], b.varm["gene_topic_corr"], atol=1e-12)
            self.assertTrue(np.isfinite(a.varm["gene_topic_corr"]).all())
        SAGE.compute_gene_topic_corr(a)
        np.testing.assert_allclose(a.varm["gene_topic_corr"][1, 0],
                                   np.corrcoef(a.X[:, 1], a.obsm["W_nmf"][:, 0])[0, 1])

    def test_candidate_consensus_and_subset_csr(self):
        a = example()
        a.obsm["spatial"] = np.random.default_rng(12).random((a.n_obs, 2))
        SAGE.consensus_clustering(a, method="kmeans", resolution_range=(2, 5),
                                  refinement=False, consensus_mode="candidate", consensus_k=5, block_size=4)
        SAGE.optimize_graph_topology(a, candidate_k=5, block_size=4)
        order = np.arange(a.n_obs)[::-2].copy()
        sub = a[order].copy()
        for name in ("consensus_freq", "adj_opt", "adj_feat"):
            self.assertTrue(sp.issparse(sub.obsp[name]))
            np.testing.assert_array_equal(sub.obsp[name].toarray(), a.obsp[name][order][:, order].toarray())
        SAGE.SAGE(sub, epochs=1, store_reconstruction=False).train()

class OptionTests(TestCase):
    def test_attention_preserves_singleton_dimensions(self):
        for n, d in [(1, 4), (4, 1), (1, 1)]:
            x = torch.ones((n, d))
            out, alpha = SAGE.AttentionLayer(d, d)(x, x)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(alpha.shape, (n, 2))
            torch.testing.assert_close(out, x)

    def test_optional_training_and_graph_parameters(self):
        a = example()
        a.obsm["spatial"] = np.random.default_rng(15).random((a.n_obs, 2))
        a.obsm["W_nmf_norm"] = a.obsm["W_nmf"]
        SAGE.consensus_clustering(a, method="kmeans", resolution_range=(2, 5), refinement=False)
        SAGE.optimize_graph_topology(a, feature_rep="topic", feature_base="independent",
                                     max_added_degree=3, candidate_k=6)
        self.assertTrue((np.diff(a.obsp["adj_feat"].indptr) <= 3).all())
        trainer = SAGE.SAGE(a, epochs=2, activation="relu", dropout=0.1, swav_weight=1.,
                            negative_edge_weight=0.2, attention_balance="global", lamda1=3, lamda2=2)
        out = trainer.train()
        self.assertTrue(np.isfinite(out.obsm["emb_latent_att"]).all())
        self.assertEqual(trainer.get_dynamic_weights(0)["recon"], 3)
        self.assertEqual(trainer.get_dynamic_weights(0)["att"], 2)

    def test_marker_plot_with_named_domain_preserves_input(self):
        import matplotlib.pyplot as plt
        a = example()
        a.obsm["spatial"] = np.random.default_rng(75).random((a.n_obs, 2))
        a.obs["domain"] = ["first" if i % 2 else "second" for i in range(a.n_obs)]
        a.obs["Topic_0"] = a.obsm["W_nmf"][:, 0]
        a.uns["domain_mapping_topic"] = {"first": "Topic_0"}
        a.uns["domain_to_genes"] = {"first": [(a.var_names[0], 0.9)]}
        saved_obs = a.obs.copy()
        font_size = plt.rcParams["font.size"]
        try:
            fig, axes = SAGE.plot.plot_marker_genes(a, domain="first", fontsize=19)
            self.assertEqual(len(fig.axes), 3)
            self.assertTrue(axes)
            self.assertTrue(a.obs.equals(saved_obs))
            self.assertEqual(plt.rcParams["font.size"], font_size)
        finally:
            plt.close("all")
