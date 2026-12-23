"""Tests for SAGE v2.0 Phase 2: Spatial-Tile Mini-Batch Scalability & Multi-Slice Integration."""

import unittest

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

import SAGE
from SAGE._graphs import (
    cosine_topk,
    expand_khop_halo,
    induced_subgraph_csr,
    spatial_tiles_kdtree,
)
from SAGE.model import CondBatchDecoder, batch_aware_edge_infonce
from SAGE.preprocess import construct_interaction_KNN
from SAGE.utils import refine_label


def _make_slice(n_side=6, n_genes=40, batch_shift=0.0, seed=0, ensembl_only=False):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(n_side, dtype=float), np.arange(n_side, dtype=float))
    coords = np.column_stack((xs.ravel(), ys.ravel()))
    n = coords.shape[0]
    labels = (coords[:, 0] >= (n_side / 2)).astype(int)

    base = np.zeros((n, n_genes), dtype=np.float32)
    base[labels == 0, : n_genes // 2] = 4.0
    base[labels == 1, n_genes // 2 :] = 4.0
    gene_bias = rng.normal(batch_shift, 0.5, size=(1, n_genes)).astype(np.float32) if batch_shift != 0 else 0.0
    X = np.clip(base + gene_bias + rng.normal(0.0, 0.3, size=(n, n_genes)).astype(np.float32), 0.0, None)

    var_ids = [f"ENSG{i:06d}" for i in range(n_genes)]
    var_names = var_ids if ensembl_only else [f"G{i}" for i in range(n_genes)]
    adata = ad.AnnData(X=X)
    adata.var_names = var_names
    adata.var["gene_ids"] = var_ids
    adata.obsm["spatial"] = coords
    adata.obs["true_domain"] = pd.Categorical(labels.astype(str))
    return adata


class Phase2ScalabilityAndMultiSliceTests(unittest.TestCase):
    def test_spatial_tiles_kdtree_single_and_multi_slice(self):
        s1 = _make_slice(n_side=6, seed=1)
        s2 = _make_slice(n_side=6, seed=2)
        coords = np.vstack((s1.obsm["spatial"], s2.obsm["spatial"]))
        batch_ids = np.array([0] * s1.n_obs + [1] * s2.n_obs)

        tiles = spatial_tiles_kdtree(coords, target_size=16)
        all_idx = np.concatenate(tiles)
        self.assertEqual(len(all_idx), len(coords))
        self.assertEqual(set(all_idx.tolist()), set(range(len(coords))))
        self.assertTrue(all(len(t) <= 16 for t in tiles))

        b_tiles = spatial_tiles_kdtree(coords, target_size=16, batch_ids=batch_ids)
        self.assertEqual(set(np.concatenate(b_tiles).tolist()), set(range(len(coords))))
        for t in b_tiles:
            self.assertLessEqual(len(t), 16)
            self.assertEqual(len(np.unique(batch_ids[t])), 1)

    def test_expand_khop_halo_and_induced_subgraph(self):
        rows = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 5])
        cols = np.array([1, 0, 2, 1, 3, 2, 4, 3, 5, 4])
        adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(6, 6))

        halo1, pos1 = expand_khop_halo(adj, np.array([2, 3]), hops=1)
        self.assertEqual(halo1.tolist(), [1, 2, 3, 4])
        self.assertEqual(halo1[pos1].tolist(), [2, 3])

        halo2, pos2 = expand_khop_halo(adj, np.array([2, 3]), hops=2)
        self.assertEqual(halo2.tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(halo2[pos2].tolist(), [2, 3])

        sub = induced_subgraph_csr(adj, np.array([1, 2, 3]))
        self.assertEqual(sub.shape, (3, 3))
        self.assertEqual(sub.nnz, 4)

    def test_cosine_topk_ann_path_no_self_loops(self):
        rng = np.random.default_rng(7)
        emb = np.vstack((
            rng.normal(2.0, 0.1, size=(20, 8)),
            rng.normal(-2.0, 0.1, size=(20, 8)),
        )).astype(np.float32)
        top = cosine_topk(emb, 5, approx_threshold=10, random_state=42)
        self.assertEqual(top.shape, (40, 5))
        for i in range(40):
            self.assertNotIn(i, top[i])
        self.assertGreater(float((top[:20] < 20).mean()), 0.9)

    def test_per_slice_spatial_neighbors_and_refinement(self):
        s1 = _make_slice(n_side=5, seed=10)
        s2 = _make_slice(n_side=5, seed=11)
        comb = ad.concat([s1, s2], label="batch", keys=["A", "B"], index_unique="-")
        comb.obs["dom"] = ["1"] * s1.n_obs + ["2"] * s2.n_obs

        construct_interaction_KNN(comb, n_neighbors=4, batch_key="batch")
        coo = comb.obsp["adj"].tocoo()
        b_arr = comb.obs["batch"].to_numpy()
        self.assertTrue(bool(np.all(b_arr[coo.row] == b_arr[coo.col])))

        refined = refine_label(comb, radius=6, key="dom", batch_key="batch")
        self.assertEqual(refined[: s1.n_obs], ["1"] * s1.n_obs)
        self.assertEqual(refined[s1.n_obs :], ["2"] * s2.n_obs)

    def test_cond_batch_decoder_and_batch_aware_infonce(self):
        torch.manual_seed(0)
        dec = CondBatchDecoder(in_dim=8, hid_dim=16, out_dim=12, n_batches=3)
        z = torch.randn(10, 8, requires_grad=True)
        ei = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
        ew = torch.ones(4, dtype=torch.float32)
        b = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1, 2, 0], dtype=torch.long)
        out = dec(z, (ei, ew), b)
        self.assertEqual(tuple(out.shape), (10, 12))
        out.sum().backward()
        self.assertIsNotNone(dec.batch_bias.weight.grad)
        self.assertGreater(dec.batch_bias.weight.grad.abs().sum().item(), 0.0)

        p = torch.nn.functional.normalize(torch.randn(10, 8), dim=-1)
        loss = batch_aware_edge_infonce(p, ei, b, num_neg=6)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertGreater(loss.item(), 0.0)

    def test_mini_batch_training_and_halo_inference(self):
        adata = _make_slice(n_side=8, n_genes=32, seed=42)
        adata.obsm["feat"] = adata.X.copy()
        adata.obs["pre_domain"] = adata.obs["true_domain"].copy()
        construct_interaction_KNN(adata, n_neighbors=4)
        adata.obsp["adj_opt"] = adata.obsp["adj"].tocsr()
        adata.obsp["adj_feat"] = adata.obsp["adj"].tocsr()

        trainer = SAGE.SAGE(
            adata,
            device="cpu",
            epochs=6,
            architecture="v2",
            mini_batch=True,
            tile_size=16,
            tiles_per_batch=2,
            halo_hops=1,
        )
        self.assertTrue(trainer._use_mini_batch)
        self.assertFalse(trainer.store_reconstruction)
        out = trainer.train()
        self.assertEqual(out.obsm["emb_latent_att"].shape, (64, 24))
        self.assertTrue(bool(np.isfinite(out.obsm["emb_latent_att"]).all()))
        self.assertNotIn("emb_rec_att", out.obsm)
        info = out.uns["sage_v2_info"]
        self.assertTrue(info["mini_batch"])
        self.assertEqual(info["n_tiles"], 4)
        self.assertEqual(info["n_batches"], 1)

    def test_integrate_slices_end_to_end_and_gene_alignment(self):
        s1 = _make_slice(n_side=6, n_genes=40, batch_shift=0.0, seed=1, ensembl_only=False)
        s2 = _make_slice(n_side=6, n_genes=40, batch_shift=2.5, seed=2, ensembl_only=True)

        res = SAGE.integrate_slices(
            [s1, s2],
            n_clusters=2,
            slice_names=["sliceA", "sliceB"],
            device="cpu",
            epochs=15,
            n_hvg=40,
            n_pcs=10,
            mini_batch=False,
            preprocess_data=False,
        )
        self.assertEqual(res.n_obs, s1.n_obs + s2.n_obs)
        self.assertEqual(res.obsm["emb_latent_att"].shape, (res.n_obs, 24))
        self.assertEqual(res.obsm["domain_prob"].shape, (res.n_obs, 2))
        self.assertIn("domain_uncertainty", res.obs)
        self.assertEqual(res.uns["sage_v2_info"]["n_batches"], 2)
        self.assertFalse(res.uns["sage_v2_info"]["mini_batch"])
        self.assertEqual(set(res.obs["batch"].unique()), {"sliceA", "sliceB"})

        comb = ad.concat(
            [s1, _make_slice(n_side=6, n_genes=40, batch_shift=2.0, seed=3)],
            label="donor",
            keys=["D1", "D2"],
            index_unique="-",
        )
        res_mb = SAGE.run_pipeline(
            comb,
            n_clusters=2,
            batch_key="donor",
            device="cpu",
            epochs=10,
            n_hvg=40,
            mini_batch=True,
            tile_size=18,
            tiles_per_batch=2,
            preprocess_data=False,
        )
        self.assertTrue(res_mb.uns["sage_v2_info"]["mini_batch"])
        self.assertEqual(res_mb.uns["sage_v2_info"]["n_batches"], 2)
        self.assertEqual(res_mb.obsm["emb_latent_att"].shape, (comb.n_obs, 24))


if __name__ == "__main__":
    unittest.main()
