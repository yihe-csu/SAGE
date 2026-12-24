"""Curated high-confidence Human & Mouse spatial Ligand-Receptor (L-R) database.

Covers canonical tumor-microenvironment, immune-chemotaxis, ECM/stromal remodeling,
angiogenic, neural/cortical, and developmental signaling axes (CellChatDB / CellPhoneDB
consensus pairs) with zero external downloads required. Users may also supply any custom
DataFrame with ``ligand`` and ``receptor`` columns to ``score_interface_lr``.
"""

import pandas as pd

# (ligand, receptor, pathway, category) — Human HGNC symbols
_HUMAN_LR_PAIRS = [
    # Chemokine & immune recruitment
    ("CXCL12", "CXCR4", "CXCL", "immune"),
    ("CXCL13", "CXCR5", "CXCL", "immune"),
    ("CXCL9", "CXCR3", "CXCL", "immune"),
    ("CXCL10", "CXCR3", "CXCL", "immune"),
    ("CXCL11", "CXCR3", "CXCL", "immune"),
    ("CXCL14", "CXCR4", "CXCL", "immune"),
    ("CXCL8", "CXCR1", "CXCL", "immune"),
    ("CXCL8", "CXCR2", "CXCL", "immune"),
    ("CCL2", "CCR2", "CCL", "immune"),
    ("CCL5", "CCR5", "CCL", "immune"),
    ("CCL5", "CCR1", "CCL", "immune"),
    ("CCL19", "CCR7", "CCL", "immune"),
    ("CCL21", "CCR7", "CCL", "immune"),
    ("CCL3", "CCR5", "CCL", "immune"),
    ("CCL4", "CCR5", "CCL", "immune"),
    ("CCL18", "PITPNM3", "CCL", "immune"),
    ("CX3CL1", "CX3CR1", "CX3C", "immune"),
    # Immune checkpoint & macrophage/lymphocyte crosstalk
    ("CD274", "PDCD1", "PD-L1", "immune_checkpoint"),
    ("PDCD1LG2", "PDCD1", "PD-L2", "immune_checkpoint"),
    ("CD80", "CTLA4", "CD80/CTLA4", "immune_checkpoint"),
    ("CD86", "CTLA4", "CD86/CTLA4", "immune_checkpoint"),
    ("CD86", "CD28", "CD86/CD28", "immune"),
    ("LGALS9", "HAVCR2", "GALECTIN", "immune_checkpoint"),
    ("LGALS9", "CD44", "GALECTIN", "immune"),
    ("MIF", "CD74", "MIF", "immune"),
    ("MIF", "CXCR4", "MIF", "immune"),
    ("APP", "CD74", "APP", "immune"),
    ("COPA", "CD74", "COPA", "immune"),
    ("CSF1", "CSF1R", "CSF", "immune"),
    ("IL34", "CSF1R", "CSF", "immune"),
    ("LTB", "LTBR", "LT", "immune"),
    ("TNF", "TNFRSF1A", "TNF", "immune"),
    ("TNF", "TNFRSF1B", "TNF", "immune"),
    ("TNFSF13B", "TNFRSF13B", "BAFF", "immune"),
    ("TNFSF13B", "TNFRSF17", "BAFF", "immune"),
    ("IFNG", "IFNGR1", "IFN-II", "immune"),
    ("IL1B", "IL1R1", "IL1", "immune"),
    ("IL6", "IL6R", "IL6", "immune"),
    ("C3", "C3AR1", "COMPLEMENT", "immune"),
    ("C1QA", "CD93", "COMPLEMENT", "immune"),
    ("CD47", "SIRPA", "CD47", "immune_checkpoint"),
    ("HLA-E", "KLRC1", "MHC-I", "immune_checkpoint"),
    # ECM, CAF, & invasive tumor-stroma margin
    ("FN1", "ITGB1", "FN1", "ecm"),
    ("FN1", "ITGA5", "FN1", "ecm"),
    ("FN1", "ITGAV", "FN1", "ecm"),
    ("FN1", "CD44", "FN1", "ecm"),
    ("FN1", "SDC1", "FN1", "ecm"),
    ("FN1", "SDC4", "FN1", "ecm"),
    ("COL1A1", "ITGB1", "COLLAGEN", "ecm"),
    ("COL1A1", "ITGA1", "COLLAGEN", "ecm"),
    ("COL1A1", "CD44", "COLLAGEN", "ecm"),
    ("COL1A1", "SDC1", "COLLAGEN", "ecm"),
    ("COL1A1", "DDR1", "COLLAGEN", "ecm"),
    ("COL1A2", "ITGB1", "COLLAGEN", "ecm"),
    ("COL1A2", "CD44", "COLLAGEN", "ecm"),
    ("COL3A1", "DDR1", "COLLAGEN", "ecm"),
    ("COL3A1", "ITGB1", "COLLAGEN", "ecm"),
    ("COL4A1", "ITGB1", "COLLAGEN", "ecm"),
    ("COL6A1", "ITGB1", "COLLAGEN", "ecm"),
    ("COL6A2", "ITGB1", "COLLAGEN", "ecm"),
    ("COL6A3", "ITGB1", "COLLAGEN", "ecm"),
    ("SPP1", "CD44", "SPP1", "ecm"),
    ("SPP1", "ITGAV", "SPP1", "ecm"),
    ("SPP1", "ITGB1", "SPP1", "ecm"),
    ("THBS1", "CD47", "THBS", "ecm"),
    ("THBS1", "SDC1", "THBS", "ecm"),
    ("THBS2", "CD47", "THBS", "ecm"),
    ("THBS2", "CD36", "THBS", "ecm"),
    ("COMP", "CD36", "COMP", "ecm"),
    ("COMP", "ITGB3", "COMP", "ecm"),
    ("COMP", "CD47", "COMP", "ecm"),
    ("POSTN", "ITGAV", "PERIOSTIN", "ecm"),
    ("POSTN", "ITGB5", "PERIOSTIN", "ecm"),
    ("LAMA4", "ITGB1", "LAMININ", "ecm"),
    ("LAMB1", "ITGB1", "LAMININ", "ecm"),
    ("LAMC1", "ITGB1", "LAMININ", "ecm"),
    ("TNC", "ITGB1", "TENASCIN", "ecm"),
    ("TNC", "SDC4", "TENASCIN", "ecm"),
    ("VTN", "ITGAV", "VTN", "ecm"),
    # Growth factors, EMT, & angiogenesis
    ("MDK", "NCL", "MK", "growth"),
    ("MDK", "SDC1", "MK", "growth"),
    ("MDK", "SDC4", "MK", "growth"),
    ("MDK", "LRP1", "MK", "growth"),
    ("PTN", "NCL", "PTN", "growth"),
    ("PTN", "SDC3", "PTN", "growth"),
    ("PTN", "PTPRZ1", "PTN", "growth"),
    ("TGFB1", "TGFBR1", "TGFb", "growth"),
    ("TGFB1", "TGFBR2", "TGFb", "growth"),
    ("TGFB2", "TGFBR2", "TGFb", "growth"),
    ("TGFB3", "TGFBR2", "TGFb", "growth"),
    ("VEGFA", "KDR", "VEGF", "angiogenesis"),
    ("VEGFA", "FLT1", "VEGF", "angiogenesis"),
    ("VEGFA", "NRP1", "VEGF", "angiogenesis"),
    ("VEGFB", "FLT1", "VEGF", "angiogenesis"),
    ("PGF", "FLT1", "VEGF", "angiogenesis"),
    ("ANGPT1", "TEK", "ANGPT", "angiogenesis"),
    ("ANGPT2", "TEK", "ANGPT", "angiogenesis"),
    ("PDGFA", "PDGFRA", "PDGF", "growth"),
    ("PDGFB", "PDGFRB", "PDGF", "growth"),
    ("PDGFC", "PDGFRA", "PDGF", "growth"),
    ("EGF", "EGFR", "EGF", "growth"),
    ("AREG", "EGFR", "EGF", "growth"),
    ("HBEGF", "EGFR", "EGF", "growth"),
    ("TGFA", "EGFR", "EGF", "growth"),
    ("NRG1", "ERBB3", "NRG", "growth"),
    ("NRG1", "ERBB4", "NRG", "growth"),
    ("IGF1", "IGF1R", "IGF", "growth"),
    ("IGF2", "IGF1R", "IGF", "growth"),
    ("HGF", "MET", "HGF", "growth"),
    ("FGF2", "FGFR1", "FGF", "growth"),
    ("FGF7", "FGFR2", "FGF", "growth"),
    ("GAS6", "AXL", "GAS", "growth"),
    ("PROS1", "AXL", "PROS", "growth"),
    # Developmental, Notch, WNT, & neural/cortical signaling
    ("JAG1", "NOTCH1", "NOTCH", "development"),
    ("JAG1", "NOTCH2", "NOTCH", "development"),
    ("JAG1", "NOTCH3", "NOTCH", "development"),
    ("DLL1", "NOTCH1", "NOTCH", "development"),
    ("DLL4", "NOTCH1", "NOTCH", "development"),
    ("WNT5A", "FZD1", "ncWNT", "development"),
    ("WNT5A", "FZD5", "ncWNT", "development"),
    ("WNT5A", "ROR2", "ncWNT", "development"),
    ("BMP4", "BMPR1A", "BMP", "development"),
    ("BMP4", "BMPR2", "BMP", "development"),
    ("BMP7", "BMPR2", "BMP", "development"),
    ("SHH", "PTCH1", "HH", "development"),
    ("SEMA3A", "NRP1", "SEMA3", "neural"),
    ("SEMA3C", "NRP1", "SEMA3", "neural"),
    ("SEMA4D", "PLXNB1", "SEMA4", "neural"),
    ("EFNA1", "EPHA2", "EPHA", "neural"),
    ("EFNB1", "EPHB2", "EPHB", "neural"),
    ("EFNB2", "EPHB4", "EPHB", "neural"),
    ("NRXN1", "NLGN1", "NRXN", "neural"),
    ("NRXN2", "NLGN2", "NRXN", "neural"),
    ("NRXN3", "NLGN1", "NRXN", "neural"),
    ("BDNF", "NTRK2", "NT", "neural"),
    ("NTF3", "NTRK3", "NT", "neural"),
    ("SLIT2", "ROBO1", "SLIT", "neural"),
    ("RELN", "LRP8", "RELN", "neural"),
    ("RELN", "VLDLR", "RELN", "neural"),
    ("PSAP", "GPR37", "PSAP", "neural"),
    ("PSAP", "GPR37L1", "PSAP", "neural"),
    ("APOE", "LRP1", "APOE", "neural"),
    ("APOE", "TREM2", "APOE", "neural"),
    ("C1QB", "LRP1", "COMPLEMENT", "neural"),
    ("CDH1", "CDH1", "CDH1", "adhesion"),
    ("CDH2", "CDH2", "CDH", "adhesion"),
    ("NCAM1", "NCAM1", "NCAM", "neural"),
    ("CADM1", "CADM1", "CADM", "neural"),
]


def _human_to_mouse_symbol(sym):
    if sym.startswith("HLA-"):
        return "H2-" + sym[4:].capitalize()
    return sym[0].upper() + sym[1:].lower()


def get_lr_database(species="auto", var_names=None):
    """Return a DataFrame(ligand, receptor, pathway, category) for human or mouse genes."""
    if species == "auto" and var_names is not None:
        sample = [str(g) for g in list(var_names)[:2000]]
        n_upper = sum(1 for g in sample if g.isupper() and any(c.isalpha() for c in g))
        n_title = sum(1 for g in sample if len(g) >= 2 and g[0].isupper() and g[1:].islower())
        species = "mouse" if n_title > n_upper else "human"
    elif species == "auto":
        species = "human"

    sp_low = str(species).lower()
    if sp_low in {"human", "hs", "homo_sapiens"}:
        rows = _HUMAN_LR_PAIRS
    elif sp_low in {"mouse", "mm", "mus_musculus"}:
        rows = [
            (_human_to_mouse_symbol(l), _human_to_mouse_symbol(r), p, c)
            for l, r, p, c in _HUMAN_LR_PAIRS
        ]
    else:
        raise ValueError("species must be 'auto', 'human', or 'mouse'.")
    return pd.DataFrame(rows, columns=["ligand", "receptor", "pathway", "category"])
