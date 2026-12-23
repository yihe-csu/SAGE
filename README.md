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

Clone the repository and install SAGE in a Python 3.12 environment.

```sh
git clone https://github.com/yihe-csu/SAGE.git
cd SAGE
conda create -n sage python=3.12
conda activate sage
python -m pip install .
```

SAGE runs on CPU or CUDA. See [advanced usage](./docs/advanced-usage.md#optional-dependencies) for CUDA setup and optional dependencies.

## Quick start with DLPFC

The repository includes [DLPFC slice 151673](./Dataset/DLPFC_151673) with 10x Visium expression data, spatial files, and cortical layer annotations.

The tutorial uses Mclust. With R installed, run the following commands from the repository root in the `sage` environment.

```sh
Rscript -e "install.packages('mclust', repos='https://cloud.r-project.org')"
python -m pip install ".[mclust]"
python Tutorials/SAGE_DLPFC_Domain_Prediction.py
```

Open `Result/DLPFC_151673/result_data/151673_Manual_Domain.png` to see the inferred spatial domains alongside the manual annotations. The same directory contains the spot labels in `clusters.csv` and the learned embedding in `embedding.txt`.

## Tutorials

[How to use SAGE](https://github.com/yihe-csu/SAGE/wiki/How-to-use-SAGE): Use the `sage` environment from the installation steps.

[Tutorial 1](https://github.com/yihe-csu/SAGE/wiki/Tutorial-1:-Application-on-10x-Visium-human-dorsolateral-prefrontal-cortex-(DLPFC)-dataset): Application on 10x Visium human dorsolateral prefrontal cortex (DLPFC) dataset.

[Tutorial 2](https://github.com/yihe-csu/SAGE/wiki/Tutorial-2:-Application-on-Human-Breast-Cancer-(HBC)-dataset.): Application on Human Breast Cancer (HBC) dataset.

[Tutorial 3](https://github.com/yihe-csu/SAGE/wiki/Tutorial-3:-Application-on-Mouse-Brain-Dataset): Application on Mouse Brain dataset

[Tutorial 4](https://github.com/yihe-csu/SAGE/wiki/Tutorial-4:-Application-on-Zebrafish-Melanoma-Dataset): Application on Zebrafish Melanoma Dataset


See [advanced usage](./docs/advanced-usage.md) for optional settings and developer checks.

## Version updates

**[v1.2.1](https://github.com/yihe-csu/SAGE/blob/main/CHANGELOG.md)** consolidates the v1.2 maintenance improvements into a clean, reproducible codebase aligned with the published paper: streamlined API, faster NMF and GCN training, reduced memory usage, cross-platform fixes, and updated tutorials.

See the [changelog](./CHANGELOG.md) for the full version history.

## Reference and Citation
He Y, Xu Y, Ding L, et al. SAGE: Spatially Aware Gene Selection and Dual‐View Embedding Fusion for Domain Identification in Spatial Transcriptomics[J]. **_Advanced Science_**, 2026: e20333.

## Improvements
We welcome any comments about `SAGE`, and if you find bugs or have any ideas, feel free to leave a comment [FAQ](https://github.com/yihe-csu/SAGE/labels/FAQ).
`SAGE` doesn't fully test on `macOS`.
