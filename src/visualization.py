\
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

try:
    import umap
except Exception:
    umap = None

def embed_2d(Z: np.ndarray, method: str = "umap", random_state: int = 42):
    if method == "tsne":
        return TSNE(n_components=2, random_state=random_state, init="pca", learning_rate="auto").fit_transform(Z)
    if method == "umap":
        if umap is None:
            raise RuntimeError("umap-learn not installed.")
        return umap.UMAP(n_components=2, random_state=random_state).fit_transform(Z)
    raise ValueError(f"Unknown method: {method}")



def save_scatter(E2: np.ndarray, y: np.ndarray, out_path: str, title: str = ""):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 6))
    plt.scatter(E2[:, 0], E2[:, 1], c=y, s=10)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

 