import unittest
from unittest.mock import patch

from anndata import AnnData
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score
import torch

import SAGE
from SAGE._graphs import build_v2_graphs, detect_spatial_regime, spatial_granularity
from SAGE.model import (
    debiased_cross_view_infonce,
    debiased_edge_infonce,
    sce_loss,
)
from test_runtime import example


def _hex_grid(rows=8, cols=8):
    coords = []
    for r in range(rows):
        for c in range(cols):
            x = c + (0.5 if r % 2 else 0.0)
            y = r * (np.sqrt(3) / 2.0)
            coords.append((x, y))
    return np.asarray(coords, dtype=np.float64)


def _square_grid(rows=8, cols=8):
    gx, gy = np.meshgrid(np.arange(cols), np.arange(rows))
    return np.column_stack((gx.ravel(), gy.ravel())).astype(np.float64)


class SAGEv2Tests(unittest.TestCase):
    def test_spatial_granularity_gene_count_independent(self):
        hex_coords = _hex_grid(8, 8)
        sq_coords = _square_grid(8, 8)
        rng = np.random.default_rng(7)
        irreg_coords = rng.uniform(0, 100, size=(64, 2))

        g_hex, ir_hex, f_hex = spatial_granularity(hex_coords)
        g_sq, ir_sq, f_sq = spatial_granularity(sq_coords)
        g_irr, ir_irr, f_irr = spatial_granularity(irreg_coords)

        self.assertLess(ir_hex, 0.05)
        self.assertLess(f_hex, 0.05)
        self.assertLess(g_hex, 0.05)

        self.assertLess(ir_sq, 0.05)
        self.assertGreater(f_sq, 0.9)
        self.assertAlmostEqual(g_sq, 0.30, delta=0.05)

        self.assertGreater(ir_irr, 0.9)
        self.assertGreater(g_irr, 0.9)

        # Gene-count independent regime detection (e.g. Xenium 5K stays imaging_niche)
        self.assertEqual(detect_spatial_regime(hex_coords, n_features=3000), "visium_hex")
        self.assertEqual(detect_spatial_regime(sq_coords, n_features=3000), "highres_whole")
        self.assertEqual(detect_spatial_regime(irreg_coords, n_features=5000), "imaging_niche")

    def test_build_v2_graphs_all_regimes_and_sparse_consensus(self):
        a = example()
        rng = np.random.default_rng(42)
        a.obsm["spatial"] = rng.uniform(0, 50, size=(a.n_obs, 2))
        cf_dense = np.full((a.n_obs, a.n_obs), 0.5, dtype=np.float32)
        np.fill_diagonal(cf_dense, 0.0)
        a.obsp["consensus_freq"] = cf_dense
        c_adj, f_adj, regime, gran, irreg = build_v2_graphs(a, n_features=5000)
        self.assertEqual(regime, "imaging_niche")
        self.assertGreater(irreg, 0.5)
        self.assertGreater(gran, 0.5)
        self.assertEqual(c_adj.shape, (a.n_obs, a.n_obs))
        self.assertEqual((c_adj != c_adj.T).nnz, 0)
        self.assertEqual((f_adj != f_adj.T).nnz, 0)

        a.obsp["consensus_freq"] = sp.csr_matrix(cf_dense)
        c_adj_sp, _, regime_sp, _, _ = build_v2_graphs(a, n_features=100)
        self.assertEqual(regime_sp, "imaging_niche")
        np.testing.assert_allclose(c_adj.toarray(), c_adj_sp.toarray(), atol=1e-6)

        a.obsm["spatial"] = _square_grid(4, 6)
        c_hr, f_hr, regime_hr, gran_hr, irreg_hr = build_v2_graphs(a, n_features=3000)
        self.assertEqual(regime_hr, "highres_whole")
        self.assertLess(irreg_hr, 0.05)
        self.assertAlmostEqual(gran_hr, 0.30, delta=0.05)
        np.testing.assert_array_equal(c_hr.toarray(), a.obsm["adj_opt"].toarray())
        np.testing.assert_array_equal(f_hr.toarray(), a.obsm["adj_feat"].toarray())

        a_hex = AnnData(np.zeros((64, 6), dtype=np.float32))
        a_hex.obsm["spatial"] = _hex_grid(8, 8)
        g_hex = sp.diags([np.ones(63)] * 2, [-1, 1], format="csr")
        a_hex.obsm["adj_opt"] = g_hex
        a_hex.obsm["adj_feat"] = g_hex
        _, _, regime_hex, gran_hex, _ = build_v2_graphs(a_hex, n_features=3000)
        self.assertEqual(regime_hex, "visium_hex")
        self.assertLess(gran_hex, 0.05)

    def test_debiased_losses_finite_and_edge_cases(self):
        torch.manual_seed(0)
        z1 = torch.randn(16, 8, requires_grad=True)
        z2 = torch.randn(16, 8, requires_grad=True)
        p1 = torch.nn.functional.normalize(z1, dim=-1)
        p2 = torch.nn.functional.normalize(z2, dim=-1)
        ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
        pre = torch.tensor([0] * 8 + [1] * 8, dtype=torch.long)
        cf = (pre.unsqueeze(1) == pre.unsqueeze(0)).to(torch.float16)

        empty_ei = torch.empty((2, 0), dtype=torch.long)
        self.assertEqual(debiased_edge_infonce(p1, empty_ei).item(), 0.0)

        l_edge = debiased_edge_infonce(p1, ei, pre_domain=pre, num_neg=8)
        l_cv = debiased_cross_view_infonce(p1, p2, pre_domain=pre)
        l_edge_cf = debiased_edge_infonce(p1, ei, consensus_freq=cf, num_neg=8)
        l_cv_cf = debiased_cross_view_infonce(p1, p2, consensus_freq=cf)
        all_same = torch.zeros(16, dtype=torch.long)
        l_same = debiased_edge_infonce(p1, ei, pre_domain=all_same, num_neg=4)
        l_sce = sce_loss(p1, p2)

        for val in (l_edge, l_cv, l_edge_cf, l_cv_cf, l_same, l_sce):
            self.assertTrue(torch.isfinite(val).item())
        total = l_edge + l_cv + l_edge_cf + l_cv_cf + l_same + l_sce
        total.backward()
        self.assertTrue(torch.isfinite(z1.grad).all())
        self.assertTrue(torch.isfinite(z2.grad).all())

    def test_v2_gpr_training_and_metadata(self):
        # 1) visium_hex
        a_vis = example()
        a_vis.obsm["feat"] = a_vis.X.copy()
        trainer = SAGE.SAGE(a_vis, epochs=2, architecture="v2", store_reconstruction=True)
        self.assertEqual(trainer.regime, "visium_hex")
        self.assertEqual(trainer.dim_output, 24)
        out = trainer.train()
        self.assertEqual(out.obsm["emb_latent_att"].shape, (a_vis.n_obs, 24))
        info = out.uns["sage_v2_info"]
        self.assertEqual(len(info["hop_weights"]), 3)
        self.assertAlmostEqual(sum(info["hop_weights"]), 1.0, places=3)
        for key in (
            "emb_rec_coord",
            "emb_rec_feat",
            "emb_rec_att",
            "emb_latent_coord",
            "emb_latent_feat",
            "emb_latent_att",
            "alpha",
        ):
            self.assertTrue(np.isfinite(out.obsm[key]).all())

        # 2) imaging_niche with store_reconstruction=False
        a_img = example()
        a_img.obsm["spatial"] = np.random.default_rng(3).uniform(0, 10, (24, 2))
        trainer = SAGE.SAGE(a_img, epochs=2, architecture="v2", store_reconstruction=False)
        self.assertEqual(trainer.regime, "imaging_niche")
        self.assertGreater(trainer.spatial_granularity, 0.8)
        out = trainer.train()
        self.assertNotIn("emb_rec_att", out.obsm)
        self.assertTrue(np.isfinite(out.obsm["emb_latent_att"]).all())

    def test_invalid_architecture_raises(self):
        with self.assertRaisesRegex(ValueError, "architecture"):
            SAGE.SAGE(example(), architecture="v3")

    def test_consensus_mode_auto_and_zero_r_gmm(self):
        a = example()
        a.obsm["spatial"] = _square_grid(4, 6)
        SAGE.consensus_clustering(
            a, method="gmm", resolution_range=(2, 4), refinement=False, consensus_mode="auto"
        )
        self.assertFalse(sp.issparse(a.obsp["consensus_freq"]))
        self.assertIn("pre_domain", a.obs)

    def test_visium_hhi_guard_selects_consensus_freq_when_coarse(self):
        a = example()
        cf = np.eye(a.n_obs, dtype=np.float32)
        a.obsp["consensus_freq"] = cf

        a.obs["pre_domain"] = np.arange(a.n_obs) % 2
        t_coarse = SAGE.SAGE(a, architecture="v2")
        self.assertGreater(t_coarse._pre_domain_hhi, 0.25)
        self.assertIsNotNone(t_coarse._cf_dense)

        a.obs["pre_domain"] = np.arange(a.n_obs) % 6
        t_fine = SAGE.SAGE(a, architecture="v2")
        self.assertLessEqual(t_fine._pre_domain_hhi, 0.25)
        self.assertIsNone(t_fine._cf_dense)

    def test_pure_python_eee_gmm_auto_k_and_uncertainty(self):
        rng = np.random.default_rng(42)
        centers = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 6.0, 0.0]])
        y_true = np.repeat([0, 1, 2], 30)
        emb = centers[y_true] + rng.normal(0.0, 0.5, size=(90, 3))
        a = AnnData(np.abs(emb).astype(np.float32))

        SAGE.clustering(a, emb, method="gmm", n_clusters=3, refinement=False)
        self.assertGreater(adjusted_rand_score(y_true, a.obs["domain"].to_numpy()), 0.95)
        self.assertEqual(a.obsm["domain_prob"].shape, (90, 3))
        np.testing.assert_allclose(a.obsm["domain_prob"].sum(axis=1), np.ones(90), atol=1e-5)
        self.assertTrue(((a.obs["domain_uncertainty"] >= 0.0) & (a.obs["domain_uncertainty"] <= 1.0)).all())

        # Automatic BIC K selection
        SAGE.clustering(a, emb, method="gmm", n_clusters="auto", k_range=(2, 5), refinement=False)
        self.assertEqual(a.obs["domain"].nunique(), 3)
        self.assertIn("sage_gmm_bic_curve", a.uns)

    def test_run_pipeline_end_to_end_zero_r(self):
        rng = np.random.default_rng(11)
        x = rng.gamma(shape=1.5, scale=1.0, size=(36, 40)).astype(np.float32)
        # Inject 3 clear spatial blocks so clustering + refinement preserve all 3 domains
        x[:12, :12] += 4.0
        x[12:24, 12:24] += 4.0
        x[24:, 24:36] += 4.0
        a = AnnData(x)
        a.obsm["spatial"] = _square_grid(6, 6)
        out = SAGE.run_pipeline(
            a,
            n_clusters=3,
            device="cpu",
            epochs=2,
            n_topics=4,
            compute_markers=False,
            copy=True,
        )
        self.assertEqual(out.obs["domain"].nunique(), 3)
        self.assertIn("domain_uncertainty", out.obs)
        self.assertIn("domain_prob", out.obsm)
        self.assertIn("sage_v2_info", out.uns)
        self.assertTrue(np.isfinite(out.obsm["emb_latent_att"]).all())


if __name__ == "__main__":
    unittest.main()
