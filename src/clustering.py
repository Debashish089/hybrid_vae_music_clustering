\
from __future__ import annotations
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def cluster_latents(Z: np.ndarray, method: str = "kmeans", k: int = 10, **kwargs):
    if method == "kmeans":
        model = KMeans(n_clusters=k, n_init="auto", random_state=42)
        return model.fit_predict(Z), model
    if method == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k)
        return model.fit_predict(Z), model
    if method == "dbscan":
        model = DBSCAN(**kwargs)
        return model.fit_predict(Z), model
    raise ValueError(f"Unknown method: {method}")

def baseline_pca_kmeans(X: np.ndarray, k: int = 10, pca_dim: int = 16):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=pca_dim, random_state=42)
    Z = pca.fit_transform(Xs)
    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    y = km.fit_predict(Z)
    return Z, y, {"pca_explained_var": float(np.sum(pca.explained_variance_ratio_))}
