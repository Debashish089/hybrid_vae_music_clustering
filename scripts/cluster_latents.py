\
import argparse
from pathlib import Path
import numpy as np
import json

from src.utils import latest_run_dir, save_json
from src.clustering import cluster_latents
from src.evaluation import clustering_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/latest")
    ap.add_argument("--method", choices=["kmeans", "agglomerative", "dbscan"], default="kmeans")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--min-samples", type=int, default=5)
    ap.add_argument("--use-labels", action="store_true")
    args = ap.parse_args()

    run_dir = args.run_dir
    if run_dir.endswith("latest"):
        run_dir = latest_run_dir() or run_dir.replace("/latest", "")
    run_dir = Path(run_dir)

    Z = np.load(run_dir / "latents.npy")

    labels = None
    if args.use_labels:
        meta_path = run_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            labels = meta.get("labels")


    meta_path = run_dir / "meta.json"
    if labels is None and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = meta.get("labels")

    kwargs = {}
    if args.method == "dbscan":
        kwargs = {"eps": args.eps, "min_samples": args.min_samples}

    y, _ = cluster_latents(Z, method=args.method, k=args.k, **kwargs)
    np.save(run_dir / "cluster_ids.npy", y)

    m = clustering_metrics(Z, y, y_true=labels if args.use_labels else None)
    save_json(m, run_dir / "clustering_metrics.json")
    print(m)

if __name__ == "__main__":
    main()
