from pathlib import Path
from tempfile import NamedTemporaryFile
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

class FollowUpTests(TestCase):
    def test_consensus_save_after_overwrite_and_rounding_collision(self):
        a = example()
        path = None
        try:
            with NamedTemporaryFile(suffix=".h5ad", delete=False) as handle:
                path = Path(handle.name)
            for _ in range(2):
                SAGE.consensus_clustering(
                    a, method="kmeans", resolution_range=(2., 2.003, .001),
                    refinement=False, run_key="screen",
                )
            self.assertTrue(a.obsm["clusters_results"].columns.is_unique)
            self.assertTrue(a.obsm["clusters_results_screen"].equals(a.obsm["clusters_results"]))
            a.write_h5ad(path)
            restored = sc.read_h5ad(path)
            self.assertTrue(restored.obsm["clusters_results"].equals(a.obsm["clusters_results"]))
        finally:
            if path is not None:
                path.unlink(missing_ok=True)

    def test_moran_cache_reuses_only_matching_input(self):
        a = example()
        a.obsm["spatial"] = np.random.default_rng(71).random((a.n_obs, 2))
        opts = {"n_topics": 3, "moran_threshold": -2.0}
        with patch.object(sc.metrics, "morans_i", wraps=sc.metrics.morans_i) as moran:
            SAGE.topics_selection(a, **opts)
            self.assertEqual(moran.call_count, 2)
            SAGE.topics_selection(a, **opts)
            self.assertEqual(moran.call_count, 3)
            a.X[0, 0] += 1
            SAGE.topics_selection(a, **opts)
            self.assertEqual(moran.call_count, 5)
            sub = a[::2].copy()
            SAGE.topics_selection(sub, **opts)
            self.assertEqual(moran.call_count, 7)
        expected = sc.metrics.morans_i(sub.obsp["sage_spatial_neighbors_connectivities"], sub.X.T)
        np.testing.assert_allclose(sub.var["genes_mri"], expected)

    def test_topk_two_axes_matches_dense_including_zero_and_tied_rows(self):
        from sklearn.metrics.pairwise import cosine_similarity
        from SAGE._graphs import cosine_topk

        x = np.random.default_rng(15).normal(size=(19, 8))
        x[0] = 0
        x[3] = x[18]
        matrix = cosine_similarity(x)
        np.fill_diagonal(matrix, -np.inf)
        expected = np.argsort(-matrix, axis=1, kind="stable")[:, :6]
        for data in (x, sp.csr_matrix(x)):
            result = cosine_topk(data, 6, block_size=3, reference_block_size=4)
            np.testing.assert_array_equal(result, expected)

    def test_reconstruction_blocks_match_loss_and_gradients(self):
        trainer = SAGE.SAGE(example(), reconstruction_block_size=2)
        model = trainer._new_model()
        x = trainer.features
        full = model(x, trainer.adj_edge_index, trainer.adj_feat_edge_index,
                     trainer.adj_combine_index, normalized_graphs=trainer._normalized_graphs)
        losses = model.reconstruction_losses(full, trainer._normalized_graphs, x, 2)
        expected = tuple((full[f"emb_recon_{view}"] - x).square().mean()
                         for view in ("coord", "feat", "att"))
        torch.testing.assert_close(torch.stack(losses), torch.stack(expected))
        params = (*model.decode_gcn.parameters(), *model.decode_gcn_att.parameters(),
                  model.encode_gcn_coord.gc1.lin.weight)
        ref = torch.autograd.grad(sum(expected), params, retain_graph=True)
        got = torch.autograd.grad(sum(losses), params)
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_warmup_scoped_relu_and_checkpoints(self):
        trainer = SAGE.SAGE(
            example(), epochs=5, swav_weight=0.02, swav_warmup_epochs=2, swav_ramp_epochs=2,
            swav_update_interval=2, activation="relu", activation_scope="encoder",
            reconstruction_block_size=2, store_reconstruction=False,
        )
        self.assertEqual([trainer._swav_multiplier(i) for i in range(4)], [0., 0., 0.01, 0.02])
        out = trainer.train(checkpoint_epochs=(1, 3, 5))
        self.assertIsNotNone(trainer.model.encode_gcn_coord.act)
        self.assertIsNone(trainer.model.decode_gcn.act)
        self.assertEqual(trainer.swav_loss._last_refresh_epoch, 4)
        self.assertEqual(set(trainer.embedding_checkpoints), {1, 3, 5})
        np.testing.assert_array_equal(trainer.embedding_checkpoints[5], out.obsm["emb_latent_att"])
        self.assertNotIn("emb_rec_att", out.obsm)
