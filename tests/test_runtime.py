import ast
import inspect
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from anndata import AnnData
import numpy as np
import scipy.sparse as sp
import torch

import SAGE


def example():
    rng = np.random.default_rng(73)
    a = AnnData(rng.random((24, 60), dtype=np.float32))
    a.var["highly_variable"] = np.arange(60) < 30
    a.var["genes_mri"] = rng.random(60)
    a.obsm["X_pca"] = a.X[:, :4].copy()
    a.obsm["W_nmf"] = rng.random((24, 3))
    a.varm["H_nmf"] = rng.random((60, 3)) ** 8
    a.uns["final_topics"] = [2, 0]
    a.uns["sorted_indices_imp"] = [(2, 0.6), (0, 0.3), (1, 0.1)]
    a.obs["pre_domain"] = np.arange(24) % 3
    graph = sp.diags([np.ones(23)] * 2, [-1, 1], format="csr")
    a.obsm["adj_opt"] = graph
    a.obsm["adj_feat"] = graph + graph @ graph
    a.obsm["graph_neigh"] = graph.toarray()
    a.obsm["feat"] = a.X[:, :6].copy()
    return a


class RuntimeTests(unittest.TestCase):
    def test_genes(self):
        a = example()
        SAGE.genes_selection(a, n_genes=30)
        self.assertGreaterEqual(a.var["HSG"].sum(), 30)
        self.assertEqual(a.varm["gene_topic_corr"].shape, (60, 3))

    def test_precluster(self):
        a = example()
        self.assertIs(SAGE.pre_cluster(a, method="kmeans", n_clusters=3), a)
        self.assertEqual(a.obs.pre_domain.nunique(), 3)

    def test_edges(self):
        a = example()
        g = sp.coo_matrix(
            ([2.0, 1.0, -1.0, 0.0, 4.0], ([4, 3, 3, 2, 1], [0, 1, 1, 0, 3])),
            shape=(24, 24),
        ).tocsr()
        g.sort_indices()
        a.obsm["adj_opt"] = g
        model = SAGE.SAGE(a, architecture="v1")
        for graph, edges in [
            (g, model.adj_edge_index),
            (a.obsm["adj_feat"], model.adj_feat_edge_index),
            (g + a.obsm["adj_feat"], model.adj_combine_index),
        ]:
            expected = torch.tensor(graph.toarray(), dtype=torch.float32).nonzero().t()
            self.assertTrue(torch.equal(edges, expected))

    def test_sparse_graph_loss_matches_dense_value_and_gradient(self):
        a = example()
        a.obsm["adj_opt"] = sp.csr_matrix(
            ([2.0, -1.0, 3.0, 4.0], ([0, 0, 1, 2], [0, 1, 0, 1])), shape=(24, 24)
        )
        trainer = SAGE.SAGE(a, architecture="v1")
        net = SAGE.SAGE_model(trainer.dim_input, trainer.dim_hid, trainer.dim_output)
        for dense_adj, edges in (
            (trainer.adj, trainer._coord_loss_edges),
            (trainer.adj_feat, trainer._feat_loss_edges),
        ):
            self.assertTrue(torch.equal((dense_adj > 0).nonzero().T, edges))
        z = torch.randn((a.n_obs, trainer.dim_output), requires_grad=True)
        outputs = {"emb_latent_att": z}
        dense = net.calc_graph_loss(outputs, trainer.adj, trainer.adj_feat)
        sparse = net.calc_graph_loss(
            outputs, trainer._coord_loss_edges, trainer._feat_loss_edges, edge_index=True
        )
        torch.testing.assert_close(sparse, dense)
        torch.testing.assert_close(torch.autograd.grad(sparse, z)[0], torch.autograd.grad(dense, z)[0])

    def test_single_eval(self):
        m = SAGE.SAGE(example(), epochs=1, architecture="v1")
        m.model = SAGE.SAGE_model(m.dim_input, m.dim_hid, m.dim_output)
        with patch.object(m.model, "forward", wraps=m.model.forward) as forward:
            out = m.train()
            self.assertEqual(forward.call_count, 2)
        self.assertTrue({"adj", "adj_feat", "graph_neigh"}.isdisjoint(vars(m)))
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

    def test_bad_input(self):
        a = example()
        del a.obsm["adj_feat"]
        with self.assertRaisesRegex(ValueError, "adj_feat"):
            SAGE.SAGE(a)

    def test_tutorials_signatures_and_sanity(self):
        tutorials = list((Path(__file__).resolve().parents[1] / "Tutorials").glob("*.py"))
        self.assertGreaterEqual(len(tutorials), 4)
        for path in tutorials:
            self.assertNotIn(" ", path.name, f"Tutorial filename contains spaces: {path.name}")
            source = path.read_text(encoding="utf-8-sig")
            self.assertNotIn("delim_whitespace", source)
            if "result.h5" in source:
                self.assertIn("write_h5ad", source, f"{path.name} reads result.h5 without saving it")
            tree = ast.parse(source)
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call):
                    continue
                name = ast.unparse(call.func)
                if name.startswith("SAGE."):
                    with self.subTest(script=path.name, name=name):
                        fn = SAGE
                        for part in name.split(".")[1:]:
                            fn = getattr(fn, part)
                        inspect.signature(fn).bind(*call.args, **{k.arg: k.value for k in call.keywords})

    def test_consensus(self):
        a = example()
        SAGE.consensus_clustering(
            a, method="kmeans", resolution_range=(2, 5), refinement=False, block_size=5
        )
        labels = a.obsm["clusters_results"].iloc[:, :3].to_numpy()
        expected = (labels[:, None, :] == labels[None, :, :]).mean(axis=2)
        np.fill_diagonal(expected, 0)
        np.testing.assert_array_equal(a.obsp["consensus_freq"], expected)
        rows, cols = expected.nonzero()
        graph = SAGE.preprocess.ig.Graph(n=a.n_obs, edges=np.column_stack((rows, cols)), directed=True)
        graph.es["weight"] = expected[rows, cols]
        leiden = SAGE.preprocess.leidenalg
        baseline = leiden.find_partition(graph, leiden.SurpriseVertexPartition, weights="weight", seed=42)
        np.testing.assert_array_equal(a.obs["pre_domain"].to_numpy(), baseline.membership)

    def test_mclust_wrapper(self):
        a = example()
        calls = []
        r = MagicMock()
        r.__getitem__.return_value = calls.append
        labels_a = np.tile([1, 2], a.n_obs // 2)
        labels_b = np.tile([2, 1], a.n_obs // 2)
        fits = [
            {"classification": labels_a, "loglik": [-20.0]},
            {"classification": labels_b, "loglik": [-5.0]},
            {"classification": labels_a, "loglik": [-12.0]},
        ]
        fit_iter = iter(fits)
        r.return_value = lambda data, clusters, model_name: SimpleNamespace(rx2=next(fit_iter).__getitem__)
        numpy2ri = SimpleNamespace(converter=SimpleNamespace(py2rpy=np.asarray))
        robjects = SimpleNamespace(r=r, numpy2ri=numpy2ri)
        modules = {"rpy2": SimpleNamespace(robjects=robjects), "rpy2.robjects": robjects}
        with patch.dict("sys.modules", modules):
            with patch("SAGE.utils.refine_label", return_value=list(map(str, labels_b))) as refine:
                SAGE.clustering(a, a.obsm["X_pca"], method="mclust", n_clusters=2, refinement=True)
                refine.assert_called_once()
            self.assertEqual(calls, [42, 7, 13])
            np.testing.assert_array_equal(a.obs["domain_raw"].to_numpy(), labels_b)

            calls.clear()
            r.return_value = lambda data, clusters, model_name: SimpleNamespace(
                rx2={"classification": labels_a, "loglik": [-10.0]}.__getitem__
            )
            SAGE.clustering(a, a.obsm["X_pca"], method="mclust", n_clusters=2, refinement=False, mclust_seeds=None)
            self.assertEqual(calls, [42])
            np.testing.assert_array_equal(a.obs["domain"].to_numpy(), labels_a)

    def test_checkpoint_on_fresh_instance(self):
        a = example()
        for arch in ("v1", "v2"):
            with self.subTest(architecture=arch):
                trained = SAGE.SAGE(a, architecture=arch)
                trained.model = trained._new_model()
                buf = BytesIO()
                trained.save_model(buf)
                buf.seek(0)
                restored = SAGE.SAGE(a, architecture=arch)
                restored.load_model(buf)
                self.assertFalse(restored.model.training)
                for name, value in trained.model.state_dict().items():
                    self.assertTrue(torch.equal(value, restored.model.state_dict()[name]))


if __name__ == "__main__":
    unittest.main()
