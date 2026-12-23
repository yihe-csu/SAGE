"""Tests for SAGE v2.0 Phase 3: Biological Interpretability & Downstream Spatial Analysis."""

import os
import tempfile
import unittest

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import scipy.sparse as sp

matplotlib.use("Agg")

import SAGE
from SAGE.analysis import (
    analyze_domain_boundaries,
    compare_domain_conditions,
    find_domain_markers,
    find_interface_genes,
    spatial_neighborhood_enrichment,
    summarize_spatial_architecture,
)
from SAGE.plot import (
    plot_domain_markers_dotplot,
    plot_domain_uncertainty,
    plot_neighborhood_enrichment,
    plot_slice_composition,
)


def _make_layered_slices(n_slices=2, n_x=12, n_y=8, n_genes=30, seed=42):
    """Create layered tissue slices with known domain markers, interface gene, and stage DE gene."""
    rng = np.random.default_rng(seed)
    slices = []
    for s_idx in range(n_slices):
        xs, ys = np.meshgrid(np.arange(n_x, dtype=float), np.arange(n_y, dtype=float))
        coords = np.column_stack((xs.ravel(), ys.ravel()))
        n = coords.shape[0]
        # 3 vertical layers along x: Layer 1 (x < 4), Layer 2 (4 <= x < 8), Layer 3 (x >= 8)
        dom = np.where(coords[:, 0] < 4, "1", np.where(coords[:, 0] < 8, "2", "3"))

        X = rng.normal(0.5, 0.15, size=(n, n_genes)).clip(0.0, None).astype(np.float32)
        # Canonical domain markers: G0-G2 -> dom 1, G3-G5 -> dom 2, G6-G8 -> dom 3
        X[dom == "1", 0:3] += 3.5
        X[dom == "2", 3:6] += 3.5
        X[dom == "3", 6:9] += 3.5
        # Interface-specific gene G9 upregulated at the 1<->2 border (x in {3, 4})
        border_12 = (coords[:, 0] == 3) | (coords[:, 0] == 4)
        X[border_12, 9] += 4.0
        # Condition/stage-remodeled gene G10 upregulated specifically in dom 2 of slice 1
        if s_idx == 1:
            X[dom == "2", 10] += 3.8

        a = ad.AnnData(X=sp.csr_matrix(X))
        a.var_names = [f"G{i}" for i in range(n_genes)]
        a.obsm["spatial"] = coords
        a.obs["domain"] = pd.Categorical(dom)
        # Synthetic posterior probabilities with higher uncertainty on borders
        probs = np.full((n, 3), 0.02, dtype=np.float32)
        for idx_i, d_str in enumerate(dom):
            probs[idx_i, int(d_str) - 1] = 0.96
        probs[border_12, 0] = 0.48
        probs[border_12, 1] = 0.48
        probs[border_12, 2] = 0.04
        a.obsm["domain_prob"] = probs
        ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1) / np.log(3.0)
        a.obs["domain_uncertainty"] = ent.astype(np.float32)
        a.obsm["alpha"] = np.column_stack((np.full(n, 0.65, dtype=np.float32), np.full(n, 0.35, dtype=np.float32)))
        slices.append(a)

    comb = ad.concat(slices, label="stage", keys=[f"S{i}" for i in range(n_slices)], index_unique="-")
    return comb


class Phase3BiologicalInterpretabilityTests(unittest.TestCase):
    def test_find_domain_markers_sparse_and_slice_replicability(self):
        adata = _make_layered_slices(n_slices=2)
        df = find_domain_markers(adata, domain_key="domain", batch_key="stage", n_top=10)
        self.assertIn("sage_domain_markers", adata.uns)
        self.assertIn("frac_slices_up", df.columns)
        for dom, expected in [("1", {"G0", "G1", "G2"}), ("2", {"G3", "G4", "G5"}), ("3", {"G6", "G7", "G8"})]:
            top3 = set(df[df["domain"] == dom]["gene"].head(3))
            self.assertEqual(top3, expected)
            self.assertTrue((df[df["domain"] == dom].head(3)["frac_slices_up"] == 1.0).all())
            self.assertTrue((df[df["domain"] == dom].head(3)["fdr"] < 1e-5).all())

    def test_compare_domain_conditions_localizes_stage_shift(self):
        adata = _make_layered_slices(n_slices=2)
        de = compare_domain_conditions(
            adata, condition_key="stage", domain_key="domain", group1="S1", group2="S0", n_top=5
        )
        dom2 = de[de["domain"] == "2"]
        self.assertEqual(dom2.iloc[0]["gene"], "G10")
        self.assertGreater(dom2.iloc[0]["log2fc"], 3.0)
        self.assertLess(dom2.iloc[0]["fdr"], 1e-5)

    def test_boundary_analysis_and_interface_genes(self):
        adata = _make_layered_slices(n_slices=2)
        summary = analyze_domain_boundaries(adata, domain_key="domain", batch_key="stage", n_neighbors=4)
        self.assertIn("is_boundary", adata.obs)
        self.assertIn("boundary_pair", adata.obs)
        self.assertIn("spatial_transition_score", adata.obs)
        pairs = set(summary["boundary_pair"])
        self.assertIn("1<->2", pairs)
        self.assertIn("2<->3", pairs)
        # Domain 1 and 3 do not touch physically
        self.assertNotIn("1<->3", pairs)

        iface = find_interface_genes(adata, "1", "2", domain_key="domain", batch_key="stage", n_neighbors=4)
        self.assertEqual(iface.iloc[0]["gene"], "G9")
        self.assertGreater(iface.iloc[0]["min_log2fc"], 3.0)
        self.assertLess(iface.iloc[0]["max_fdr"], 1e-5)

    def test_spatial_neighborhood_enrichment_and_architecture_summary(self):
        adata = _make_layered_slices(n_slices=2)
        ne = spatial_neighborhood_enrichment(
            adata, domain_key="domain", batch_key="stage", n_neighbors=4, n_perms=100, random_seed=42
        )
        z = ne["zscore"]
        # Within-domain contacts strongly enriched; distant layers 1 and 3 strongly depleted
        self.assertGreater(z.loc["1", "1"], 3.0)
        self.assertGreater(z.loc["2", "2"], 3.0)
        self.assertLess(z.loc["1", "3"], -3.0)
        self.assertIn("sage_neighborhood_enrichment", adata.uns)

        arch = summarize_spatial_architecture(adata, domain_key="domain", batch_key="stage", n_neighbors=4)
        self.assertEqual(len(arch["domain_summary"]), 3)
        self.assertIn("mean_alpha_spatial", arch["domain_summary"].columns)
        self.assertEqual(arch["slice_composition"].shape, (2, 3))
        self.assertTrue(np.allclose(arch["slice_composition"].sum(axis=1), 1.0))

    def test_phase3_publication_plots_headless_save(self):
        adata = _make_layered_slices(n_slices=2)
        markers = find_domain_markers(adata, domain_key="domain", batch_key="stage", n_top=5)
        ne = spatial_neighborhood_enrichment(adata, domain_key="domain", batch_key="stage", n_neighbors=4, n_perms=50)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "uncertainty.png")
            p2 = os.path.join(tmp, "enrichment.png")
            p3 = os.path.join(tmp, "dotplot.png")
            p4 = os.path.join(tmp, "composition.png")
            plot_domain_uncertainty(adata, batch_key="stage", slice_name="S0", save_path=p1)
            plot_neighborhood_enrichment(ne, save_path=p2)
            plot_domain_markers_dotplot(adata, markers, top_n=3, save_path=p3)
            plot_slice_composition(adata, batch_key="stage", save_path=p4)
            for path in (p1, p2, p3, p4):
                self.assertTrue(os.path.exists(path))
                self.assertGreater(os.path.getsize(path), 1000)

    def test_top_level_exports(self):
        for fn in (
            "find_domain_markers",
            "compare_domain_conditions",
            "analyze_domain_boundaries",
            "find_interface_genes",
            "spatial_neighborhood_enrichment",
            "summarize_spatial_architecture",
        ):
            self.assertTrue(hasattr(SAGE, fn))


if __name__ == "__main__":
    unittest.main()
