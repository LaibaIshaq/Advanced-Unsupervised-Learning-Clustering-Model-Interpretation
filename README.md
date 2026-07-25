# Advanced Unsupervised Learning Notebook

## Overview

This repository contains a Jupyter Notebook focused on advanced unsupervised learning concepts, including data preparation, exploratory analysis, dimensionality reduction, clustering, visualization, and evaluation. The notebook is designed as a complete workflow and should be executed sequentially from start to finish.

## Datasets

The notebook automatically downloads the required datasets from Kaggle using `kagglehub`.

### Dataset 1

**CC General Dataset**
Kaggle: `arjunbhasin2013/ccdata`

### Dataset 2

**Fashion-MNIST CSV Dataset**
Kaggle: `zalando-research/fashionmnist`

No manual download is required if Kaggle authentication is configured correctly.

## Requirements

Install the following Python libraries before running the notebook.

```bash
pip install kagglehub numpy pandas matplotlib seaborn scipy scikit-learn umap-learn shap
```

## Python Libraries Used

```python
import kagglehub
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA, KernelPCA, FastICA
from sklearn.manifold import TSNE
import umap

from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
    DBSCAN,
    MeanShift,
    estimate_bandwidth,
    SpectralClustering
)

from sklearn.mixture import GaussianMixture
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.neighbors import NearestNeighbors

from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import shap
```

## Running the Notebook

Clone this repository.

Install the required dependencies.

Ensure internet access is available for downloading the datasets through `kagglehub`.

Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab.

Run all cells in order. Some sections depend on variables and outputs generated in earlier cells.

## Notes

The notebook is intended to be executed sequentially.

Random seeds are set where appropriate to improve reproducibility.

Ensure all required libraries are installed before execution to avoid import errors.
