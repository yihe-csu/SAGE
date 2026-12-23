#!/usr/bin/env python
"""
# Author: Yi he
# File Name: __init__.py
# Description:
"""

__author__ = "Yi He"
__email__ = "heyi@stu.csust.edu.cn"
__version__ = "2.0.0.dev0"

from . import model, plot, preprocess, utils
from .SAGE import SAGE
from .preprocess import consensus_clustering, genes_selection, optimize_graph_topology, topics_selection
from .utils import clustering

__all__ = [
    "SAGE", "model", "plot", "preprocess", "utils", "clustering",
    "consensus_clustering", "genes_selection", "optimize_graph_topology", "topics_selection",
]


def __getattr__(name):
    # Preserve direct access to historical helpers without exporting dependency modules.
    if not name.startswith("_"):
        for module in (plot, model, preprocess, utils):
            value = getattr(module, name, None)
            if getattr(value, "__module__", None) == module.__name__:
                return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
