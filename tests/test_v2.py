import unittest
from unittest.mock import patch

from anndata import AnnData
import numpy as np
import scipy.sparse as sp
import torch

import SAGE
from SAGE._graphs import build_v2_graphs, detect_spatial_regime
from SAGE.model import (
    DualBranchEncoder,
    FastDecoder,
    GatedFusion,
    SAGEv2Model,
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
    def test_detect_spatial_regime(self):
        hex_coords = _hex_grid(8, 8)
        sq_coords = _square_grid(8, 8)
        rng = np.random.default_rng(7)
        irreg_coords = rng.uniform(0, 100, size=(64, 2))

        self.assertEqual(detect_spatial_regime(hex_coords, n_features=3000), "visium_hex")
        self.assertEqual(detect_spatial_regime(sq_coords, n_features=3000), "highres_whole")
        self.assertEqual(detect_spatial_regime(irreg_coords, n_features=155), "imaging_niche")
        self.assertEqual(detect_spatial_regime(irreg_coords[:5], n_features=155), "imaging_niche")
        self.assertEqual(detect_spatial_regime(irreg_coords[:5], n_features=2000), "visium_hex")

    def test_build_v2_graphs_all_regimes_and_sparse_consensus(self):
        a = example()
        rng = np.random.default_rng(42)
        # Irregular imaging regime with dense consensus_freq
        a.obsm["spatial"] = rng.uniform(0, 50, size=(a.n_obs, 2))
        cf_dense = np.full((a.n_obs, a.n_obs), 0.5, dtype=np.float32)
        np.fill_diagonal(cf_dense, 0.0)
        a.obsp["consensus_freq"] = cf_dense
        c_adj, f_adj, regime = build_v2_graphs(a, n_features=100)
        self.assertEqual(regime, "imaging_niche")
        self.assertEqual(c_adj.shape, (a.n_obs, a.n_obs))
        self.assertEqual((c_adj != c_adj.T).nnz, 0)
        self.assertEqual((f_adj != f_adj.T).nnz, 0)

        # Sparse consensus_freq compatibility in imaging_niche
        a.obsp["consensus_freq"] = sp.csr_matrix(cf_dense)
        c_adj_sp, _, regime_sp = build_v2_graphs(a, n_features=100)
        self.assertEqual(regime_sp, "imaging_niche")
        np.testing.assert_allclose(c_adj.toarray(), c_adj_sp.toarray(), atol=1e-6)

        # High-res whole-transcriptome regime reuses adj_opt / adj_feat
        a.obsm["spatial"] = _square_grid(4, 6)
        c_hr, f_hr, regime_hr = build_v2_graphs(a, n_features=3000)
        self.assertEqual(regime_hr, "highres_whole")
        np.testing.assert_array_equal(c_hr.toarray(), a.obsm["adj_opt"].toarray())
        np.testing.assert_array_equal(f_hr.toarray(), a.obsm["adj_feat"].toarray())

        # Hexagonal Visium regime (use 8x8 interior-dominated grid for d7/d6 geometry)
        a_hex = AnnData(np.zeros((64, 6), dtype=np.float32))
        a_hex.obsm["spatial"] = _hex_grid(8, 8)
        g_hex = sp.diags([np.ones(63)] * 2, [-1, 1], format="csr")
        a_hex.obsm["adj_opt"] = g_hex
        a_hex.obsm["adj_feat"] = g_hex
        _, _, regime_hex = build_v2_graphs(a_hex, n_features=3000)
        self.assertEqual(regime_hex, "visium_hex")

    def test_debiased_losses_finite_and_edge_cases(self):
        torch.manual_seed(0)
        z1 = torch.randn(16, 8, requires_grad=True)
        z2 = torch.randn(16, 8, requires_grad=True)
        p1 = torch.nn.functional.normalize(z1, dim=-1)
        p2 = torch.nn.functional.normalize(z2, dim=-1)
        ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
        pre = torch.tensor([0] * 8 + [1] * 8, dtype=torch.long)
        cf = (pre.unsqueeze(1) == pre.unsqueeze(0)).to(torch.float16)

        # Empty edge index returns zero
        empty_ei = torch.empty((2, 0), dtype=torch.long)
        self.assertEqual(debiased_edge_infonce(p1, empty_ei).item(), 0.0)

        # Pre-domain debiasing
        l_edge = debiased_edge_infonce(p1, ei, pre_domain=pre, num_neg=8)
        l_cv = debiased_cross_view_infonce(p1, p2, pre_domain=pre)
        # Consensus-freq debiasing
        l_edge_cf = debiased_edge_infonce(p1, ei, consensus_freq=cf, num_neg=8)
        l_cv_cf = debiased_cross_view_infonce(p1, p2, consensus_freq=cf)
        # All-same domain fallback should stay finite
        all_same = torch.zeros(16, dtype=torch.long)
        l_same = debiased_edge_infonce(p1, ei, pre_domain=all_same, num_neg=4)
        l_sce = sce_loss(p1, p2)

        for val in (l_edge, l_cv, l_edge_cf, l_cv_cf, l_same, l_sce):
            self.assertTrue(torch.isfinite(val).item())
        total = l_edge + l_cv + l_edge_cf + l_cv_cf + l_same + l_sce
        total.backward()
        self.assertTrue(torch.isfinite(z1.grad).all())
        self.assertTrue(torch.isfinite(z2.grad).all())

    def test_v2_training_across_all_regimes_and_store_reconstruction(self):
        # 1) visium_hex (no spatial coords defaults to visium_hex)
        a_vis = example()
        a_vis.obsm["feat"] = a_vis.X.copy()
        trainer = SAGE.SAGE(a_vis, epochs=2, architecture="v2", store_reconstruction=True)
        self.assertEqual(trainer.regime, "visium_hex")
        self.assertEqual(trainer.dim_output, 24)
        out = trainer.train()
        self.assertEqual(out.obsm["emb_latent_att"].shape, (a_vis.n_obs, 24))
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

        # 2) imaging_niche
        a_img = example()
        a_img.obsm["spatial"] = np.random.default_rng(3).uniform(0, 10, (24, 2))
        trainer = SAGE.SAGE(a_img, epochs=2, architecture="v2", store_reconstruction=True)
        self.assertEqual(trainer.regime, "imaging_niche")
        self.assertEqual(trainer.dim_output, 24)
        out = trainer.train()
        self.assertEqual(out.obsm["emb_latent_att"].shape, (a_img.n_obs, 24))
        self.assertTrue(np.isfinite(out.obsm["emb_latent_att"]).all())

        # 3) highres_whole with store_reconstruction=False and dim_output=20
        a = example()
        a.obsm["spatial"] = _square_grid(4, 6)
        with patch("SAGE._graphs.detect_spatial_regime", return_value="highres_whole"):
            trainer = SAGE.SAGE(a, epochs=2, architecture="v2", store_reconstruction=False)
            self.assertEqual(trainer.regime, "highres_whole")
            self.assertEqual(trainer.dim_output, 20)
            out = trainer.train()
            self.assertNotIn("emb_rec_att", out.obsm)
            self.assertEqual(out.obsm["emb_latent_att"].shape, (a.n_obs, 20))

    def test_invalid_architecture_raises(self):
        with self.assertRaisesRegex(ValueError, "architecture"):
            SAGE.SAGE(example(), architecture="v3")

    def test_consensus_mode_auto_resolves_by_size(self):
        a = example()
        a.obsm["spatial"] = _square_grid(4, 6)
        # Small dataset -> dense
        SAGE.consensus_clustering(
            a, method="kmeans", resolution_range=(2, 4), refinement=False, consensus_mode="auto"
        )
        self.assertFalse(sp.issparse(a.obsp["consensus_freq"]))

    def test_visium_hhi_guard_selects_consensus_freq_when_coarse(self):
        a = example()
        cf = np.eye(a.n_obs, dtype=np.float32)
        a.obsp["consensus_freq"] = cf

        # Coarse pre_domain (2 equal clusters -> HHI = 0.5 > 0.25) loads consensus_freq
        a.obs["pre_domain"] = np.arange(a.n_obs) % 2
        t_coarse = SAGE.SAGE(a, architecture="v2")
        self.assertGreater(t_coarse._pre_domain_hhi, 0.25)
        self.assertIsNotNone(t_coarse._cf_dense)

        # Fine-grained pre_domain (6 equal clusters -> HHI = 0.167 <= 0.25) keeps pre_domain debiasing
        a.obs["pre_domain"] = np.arange(a.n_obs) % 6
        t_fine = SAGE.SAGE(a, architecture="v2")
        self.assertLessEqual(t_fine._pre_domain_hhi, 0.25)
        self.assertIsNone(t_fine._cf_dense)


if __name__ == "__main__":
    unittest.main()
