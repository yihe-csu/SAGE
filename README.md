# **SAGE: Spatially aware Genes Selection and Dual-view Embedding Fusion for Domain Identification in Spatial Transcriptomics**

![figure1](./docs/imgs/SAGE_Logo.png)

## Overview
`SAGE` is a unified framework for identifying spatially informative genes and segmenting spatial tissue domains from spatial transcriptomics data across resolutions. `SAGE` consists of two integrated components: a hybrid **gene selection module** that combines statistical filtering with topic modeling, and **SAGE neural network** for learning spatial representations from both physical and transcriptomic similarity graphs.

![figure1](./docs/imgs/SAGE_overview_Fig_1.png)

Using `SAGE` you can do:
* **Identify spatially informative genes** by integrating variability, topic modeling, and spatial autocorrelation.

* **Segment spatial domain**s using a dual-view graph neural network that captures both physical proximity and gene expression similarity.

* **Discover functional gene modules and spatial co-expression patterns** for biological interpretation.


## Installation

Create a Python 3.12 environment and install from the repository root.

```sh
conda create -n sage python=3.12
conda activate sage
python -m pip install .
```

For CUDA, install a compatible PyTorch build before installing SAGE. The training API accepts
`device="cpu"` and `device="cuda"`. Leiden and KMeans run without R. The Mclust tutorials
require R with the `mclust` R package, plus `python -m pip install ".[mclust]"`.
Configure `R_HOME` before launching Python if rpy2 cannot locate R. Louvain requires
`python -m pip install ".[louvain]"`.

## Training and benchmarking

- Record the seed, device, package versions, sample, and graph settings in every run.
  Compare model variants using the same preprocessed observations and gene and edge sets.
- `consensus_clustering(..., consensus_mode="candidate")` restricts co-assignment
  calculations to spatial and expression neighbors. The default `"full"` computes the
  full consensus graph in row blocks.
- `optimize_graph_topology(..., feature_rep="topic", candidate_k=15,
  max_added_degree=10, feature_base="independent")` enables a separate topic-based feature
  graph. The defaults use PCA and build on the original spatial graph.
- New observation-pair matrices are stored under `adata.obsp`. The model reads legacy
  square matrices in `adata.obsm`. Rebuild legacy graphs before subsetting or reordering.
- `SAGE(..., swav_weight=1)` enables differentiable SwAV. It is opt-in. The
  `activation="relu"`, `negative_edge_weight`, and `attention_balance="global"` settings
  can be evaluated independently. `lamda1` and `lamda2` set base reconstruction and
  attention weights.
- Set `store_reconstruction=False` to return embeddings and attention without storing
  reconstructed gene matrices. For timing, `profile=True` records forward, loss and
  backward/update durations on the trainer.
- Set `SAGE_BASE_PATH` to locate the tutorials' `Dataset` directory and choose a local
  `Result` directory. Set `SAGE_EPOCHS` for quick tutorial runs. Run regression tests with
  `python -m unittest discover -s tests`.

## Tutorials

[How to use SAGE](https://github.com/yihe-csu/SAGE/wiki/How-to-use-SAGE): Before using SAGE, activate the `SAGE_ENV` environment and set required environment variables.

[Tutorial 1](https://github.com/yihe-csu/SAGE/wiki/Tutorial-1:-Application-on-10x-Visium-human-dorsolateral-prefrontal-cortex-(DLPFC)-dataset): Application on 10x Visium human dorsolateral prefrontal cortex (DLPFC) dataset.

[Tutorial 2](https://github.com/yihe-csu/SAGE/wiki/Tutorial-2:-Application-on-Human-Breast-Cancer-(HBC)-dataset.): Application on Human Breast Cancer (HBC) dataset.

[Tutorial 3](https://github.com/yihe-csu/SAGE/wiki/Tutorial-3:-Application-on-Mouse-Brain-Dataset): Application on Mouse Brain dataset

[Tutorial 4](https://github.com/yihe-csu/SAGE/wiki/Tutorial-4:-Application-on-Zebrafish-Melanoma-Dataset): Application on Zebrafish Melanoma Dataset


## Reference and Citation
He Y, Xu Y, Ding L, et al. SAGE: Spatially Aware Gene Selection and Dual‐View Embedding Fusion for Domain Identification in Spatial Transcriptomics[J]. **_Advanced Science_**, 2026: e20333.

## Improvements
We welcome any comments about `SAGE`, and if you find bugs or have any ideas, feel free to leave a comment [FAQ](https://github.com/yihe-csu/SAGE/labels/FAQ).
`SAGE` doesn't fully test on `macOS`.

---

## 

