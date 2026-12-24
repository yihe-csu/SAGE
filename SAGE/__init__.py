#!/usr/bin/env python
"""
# Author: Yi he
# File Name: __init__.py
# Description:
"""

__author__ = "Yi He"
__email__ = "heyi@stu.csust.edu.cn"
__version__ = "2.0.0.dev0"

from . import analysis, model, pipeline, plot, preprocess, reference, utils
from .SAGE import SAGE
from .analysis import (
    analyze_domain_boundaries,
    compare_domain_conditions,
    compute_spatial_gradient,
    find_domain_markers,
    find_interface_genes,
    score_interface_lr,
    spatial_neighborhood_enrichment,
    summarize_spatial_architecture,
)
from .pipeline import integrate_slices, run_pipeline
from .preprocess import consensus_clustering, genes_selection, optimize_graph_topology, topics_selection
from .reference import (
    build_reference_bundle,
    denoise_expression,
    load_reference,
    map_query_to_reference,
    save_reference,
)
from .utils import clustering

__all__ = [
    "SAGE", "analysis", "model", "pipeline", "plot", "preprocess", "reference", "utils", "clustering",
    "run_pipeline", "integrate_slices",
    "find_domain_markers", "compare_domain_conditions",
    "analyze_domain_boundaries", "find_interface_genes",
    "score_interface_lr", "compute_spatial_gradient",
    "spatial_neighborhood_enrichment", "summarize_spatial_architecture",
    "build_reference_bundle", "save_reference", "load_reference",
    "map_query_to_reference", "denoise_expression",
    "consensus_clustering", "genes_selection", "optimize_graph_topology", "topics_selection",
]


def __getattr__(name):
    # Preserve direct access to historical helpers without exporting dependency modules.
    if not name.startswith("_"):
        for module in (analysis, reference, plot, model, preprocess, utils):
            value = getattr(module, name, None)
            if getattr(value, "__module__", None) == module.__name__:
                return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
