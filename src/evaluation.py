\
from __future__ import annotations
from collections import Counter
import numpy as np

from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

def clustering_metrics(Z: np.ndarray, y: np.ndarray, y_true: list[str] | None = None):
    uniq = set(y.tolist())
    if len(uniq - {-1}) < 2:
        return {"error": "Need >=2 clusters (excluding noise) to compute standard metrics."}

    out = {
        "silhouette": float(silhouette_score(Z, y)),
        "calinski_harabasz": float(calinski_harabasz_score(Z, y)),
        "davies_bouldin": float(davies_bouldin_score(Z, y)),
        "n_clusters": int(len(uniq - {-1})),
        "n_noise": int(np.sum(y == -1)),
    }
    if y_true is not None:
        y_true_arr = np.array(y_true, dtype=object)
        mask = y_true_arr != None
        if int(mask.sum()) > 0:
            yt = y_true_arr[mask]
            yp = np.array(y)[mask]
            out["ari"] = float(adjusted_rand_score(yt, yp))
            out["nmi"] = float(normalized_mutual_info_score(yt, yp))
            out["purity"] = float(cluster_purity(yt, yp))
            out["n_labeled"] = int(mask.sum())
    return out



def cluster_purity(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    total_correct = 0
    for c in np.unique(y_pred):
        idx = y_pred == c
        labels = y_true[idx]

        if len(labels) == 0:
            continue

        most_common = Counter(labels).most_common(1)[0][1]
        total_correct += most_common

    return total_correct / len(y_true)
