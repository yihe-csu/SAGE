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
