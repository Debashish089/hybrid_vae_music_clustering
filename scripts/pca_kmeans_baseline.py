import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score

from src.datasets import scan_gtzan, AudioLyricsDataset
import matplotlib.pyplot as plt


def main():
    # Load GTZAN dataset
    items = scan_gtzan("data/gtzan")

    # Build dataset to extract MFCC features
    ds = AudioLyricsDataset(
        items,
        feature_mode="mfcc"
    )

    # Extract features
    X = []
    labels = []
    for i in range(len(ds)):
        sample = ds[i]
        X.append(sample["x"].numpy())
        labels.append(items[i].label)

    X = np.array(X)

    # PCA
    pca = PCA(n_components=20, random_state=42)
    X_pca = pca.fit_transform(X)

    # KMeans
    k = len(set(labels))
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    y = kmeans.fit_predict(X_pca)

    # Metrics
    sil = silhouette_score(X_pca, y)
    ch = calinski_harabasz_score(X_pca, y)

    print("PCA + KMeans baseline")
    print(f"Silhouette Score: {sil:.4f}")
    print(f"Calinski–Harabasz Index: {ch:.4f}")

    # 2D PCA for visualization
    pca_2d = PCA(n_components=2)
    X_2d = pca_2d.fit_transform(X)

    plt.figure(figsize=(6, 5))
    plt.scatter(
    X_2d[:, 0],
    X_2d[:, 1],
    c=y,          # numeric cluster ids
    s=10,
    cmap="tab10"
    )
    plt.title("PCA + KMeans Clusters")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig("runs/pca_kmeans_clusters.png", dpi=150)
    plt.show()



if __name__ == "__main__":
    main()
