from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch

import SAGE
from test_runtime import example


class CoreCorrectnessTests(TestCase):
    def test_clipping_uses_current_gradients(self):
        trainer = SAGE.SAGE(example(), epochs=1, max_grad_norm=0.01)
        trainer.train()
        norm = torch.stack([p.grad.norm() for p in trainer.model.parameters() if p.grad is not None]).norm()
        self.assertLessEqual(norm.item(), 0.01001)
        self.assertGreater(trainer.last_grad_norm.item(), 0.01)

    def test_dynamic_weights_honor_lamda_parameters(self):
        trainer = SAGE.SAGE(example(), lamda1=3, lamda2=2, architecture="v1")
        weights = trainer.get_dynamic_weights(0, max_epoch=100)
        self.assertEqual(weights["recon"], 3.0)
        self.assertEqual(weights["att"], 2.0)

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
        a = SimpleNamespace(
            obsm={
                "adj": sp.csr_matrix(np.ones((4, 4)) - np.eye(4)),
                "consensus_freq": np.zeros((4, 4)),
            }
        )
        result, stats, _ = SAGE.optimize_cut_adj_matrix(a)
        self.assertTrue((np.diff(result.indptr) >= 1).all())
        self.assertEqual(stats["removed_edges"], (a.obsm["adj"].nnz - result.nnz) // 2)
        self.assertEqual((result != result.T).nnz, 0)

    def test_hsg_candidates_respect_moran_filter_and_nan(self):
        a = example()
        a.var.loc[a.var_names[0], "genes_mri"] = np.nan
        filtered = SAGE.utils.filter_genes_by_mri(
            a, {a.var_names[0]: 1, a.var_names[1]: 2, a.var_names[2]: 3, a.var_names[3]: 4},
            mri_percentile=25, reverse=False,
        )
        self.assertNotIn(a.var_names[0], filtered)

        genes = {0: {"rank_lower": 60}}
        ranks = np.ones((a.n_vars, len(a.uns["final_topics"])), dtype=int)
        candidate = a.var_names[1]
        a.varm["H_nmf"][:] = 0.0
        a.varm["H_nmf"][1, 2] = 10.0
        with patch("SAGE.utils.filter_genes_by_mri", return_value={}) as filter_fn:
            self.assertEqual(SAGE.select_SVGs(a, genes, ranks), set())
            self.assertIn(candidate, filter_fn.call_args.args[1])

    def test_swav_and_sinkhorn_backward_compat(self):
        torch.manual_seed(42)
        q = SAGE.sinkhorn_knopp(torch.rand(32, 4) + 0.1, n_iters=30)
        torch.testing.assert_close(q.sum(1), torch.ones(32))
        torch.testing.assert_close(q.sum(0), torch.full((4,), 8.0))

        left = torch.randn(24, 4, requires_grad=True)
        right = torch.randn(24, 4, requires_grad=True)
        loss = SAGE.SwAVLoss(3, update_interval=2)
        value = loss(left, right, (left + right) / 2, epoch=0)
        for grad in torch.autograd.grad(value, (left, right)):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)

    def test_cached_decoder_matches_gcn_output_and_gradients(self):
        trainer = SAGE.SAGE(example(), architecture="v1")
        model = SAGE.SAGE_model(trainer.dim_input, trainer.dim_hid, trainer.dim_output)
        features = trainer.features.detach().requires_grad_()
        args = (features, trainer.adj_edge_index, trainer.adj_feat_edge_index, trainer.adj_combine_index)
        reference = model(*args)
        optimized = model(*args, normalized_graphs=trainer._normalized_graphs)
        for key in reference:
            torch.testing.assert_close(optimized[key], reference[key], atol=1e-6, rtol=1e-5)
        old_loss = sum(v.square().mean() for v in reference.values())
        new_loss = sum(v.square().mean() for v in optimized.values())
        for actual, expected in zip(
            torch.autograd.grad(new_loss, (features, model.decode_gcn.gc1.lin.weight)),
            torch.autograd.grad(old_loss, (features, model.decode_gcn.gc1.lin.weight)),
        ):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_attention_preserves_singleton_dimensions(self):
        for n, d in [(1, 4), (4, 1), (1, 1)]:
            x = torch.ones((n, d))
            out, alpha = SAGE.AttentionLayer(d, d)(x, x)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(alpha.shape, (n, 2))
            torch.testing.assert_close(out, x)


class EfficiencyAndIOTests(TestCase):
    def test_nmf_sparse_and_dense_equivalence(self):
        a = example()
        b = a.copy()
        b.X = sp.csr_matrix(b.X)
        SAGE.utils.perform_nmf(a, n_topics=3, max_iter=50)
        SAGE.utils.perform_nmf(b, n_topics=3, max_iter=50)
        np.testing.assert_allclose(a.obsm["W_nmf"], b.obsm["W_nmf"], atol=1e-5)

    def test_gene_correlation_dense_and_sparse(self):
        a = example()
        a.X[:, 0] = 1.0
        b = a.copy()
        b.X = sp.csr_matrix(b.X)
        for method in ("pearson", "cosine"):
            SAGE.compute_gene_topic_corr(a, method=method, block_size=13)
            SAGE.compute_gene_topic_corr(b, method=method, block_size=11)
            np.testing.assert_allclose(a.varm["gene_topic_corr"], b.varm["gene_topic_corr"], atol=1e-12)
            self.assertTrue(np.isfinite(a.varm["gene_topic_corr"]).all())

    def test_candidate_consensus_and_subset_csr(self):
        a = example()
        a.obsm["spatial"] = np.random.default_rng(12).random((a.n_obs, 2))
        SAGE.consensus_clustering(
            a, method="kmeans", resolution_range=(2, 5),
            refinement=False, consensus_mode="candidate", consensus_k=5, block_size=4,
        )
        SAGE.optimize_graph_topology(a)
        order = np.arange(a.n_obs)[::-2].copy()
        sub = a[order].copy()
        for name in ("consensus_freq", "adj_opt", "adj_feat"):
            self.assertTrue(sp.issparse(sub.obsp[name]))
            np.testing.assert_array_equal(sub.obsp[name].toarray(), a.obsp[name][order][:, order].toarray())
        out = SAGE.SAGE(sub, epochs=1, store_reconstruction=False).train()
        self.assertNotIn("emb_rec_att", out.obsm)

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

    def test_csv_exports_use_portable_paths(self):
        a = example()
        a.varm["H_zscore"] = np.ones((a.n_vars, len(a.uns["final_topics"])))
        a.varm["gene_topic_corr"] = np.ones((a.n_vars, 3))
        with TemporaryDirectory() as tmp:
            SAGE.utils.export_H_zscore_to_csv(a, out_dir=tmp)
            SAGE.utils.export_Corr_to_csv(a, out_dir=tmp)
            self.assertTrue((Path(tmp) / "Zscore_genes_topics.csv").is_file())
            self.assertTrue((Path(tmp) / "Corr_genes_topics.csv").is_file())

    def test_plot_helpers_handle_none_out_dir_and_preserve_input(self):
        a = example()
        a.obsm["spatial"] = np.random.default_rng(75).random((a.n_obs, 2))
        a.obs["domain"] = ["first" if i % 2 else "second" for i in range(a.n_obs)]
        a.obs["Topic_0"] = a.obsm["W_nmf"][:, 0]
        a.uns["domain_mapping_topic"] = {"first": "Topic_0"}
        a.uns["domain_to_genes"] = {"first": [(a.var_names[0], 0.9)]}
        a.uns["top_genes_all_dict"] = {"2": [a.var_names[0]], "0": [a.var_names[1]]}
        a.uns["marker_genes_all_dict"] = {"2": [a.var_names[0]], "0": [a.var_names[1]]}
        a.varm["H_zscore"] = np.ones((a.n_vars, len(a.uns["final_topics"])))
        a.varm["gene_topic_corr"] = np.ones((a.n_vars, 3))
        a.obsm["W_nmf_filtered"] = a.obsm["W_nmf"][:, :1]
        a.uns["filtered_topic_mri_list"] = [(0, 0.5)]
        saved_obs = a.obs.copy()
        try:
            fig, axes = SAGE.plot.plot_marker_genes(a, domain="first", fontsize=19)
            self.assertEqual(len(fig.axes), 3)
            self.assertTrue(axes)
            SAGE.plot.visualize_top_genes_with_zscore(a, n=1, out_dir=None)
            SAGE.plot.visualize_top_genes_with_corr(a, n=1, out_dir=None)
            with TemporaryDirectory() as tmp:
                SAGE.plot.visualize_filtered_topics_by_mri(a, out_dir=tmp)
                saved_file = Path(tmp) / "select_topics_by_mri" / "Topic_0_MRI_0.50.png"
                self.assertTrue(saved_file.is_file())
                self.assertGreater(saved_file.stat().st_size, 0)
            self.assertTrue(a.obs.equals(saved_obs))
        finally:
            plt.close("all")
