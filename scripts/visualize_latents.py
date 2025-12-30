\
import argparse
from pathlib import Path
import numpy as np

from src.utils import latest_run_dir
from src.visualization import embed_2d, save_scatter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/latest")
    ap.add_argument("--method", choices=["umap", "tsne"], default="umap")
    args = ap.parse_args()

    run_dir = args.run_dir
    if run_dir.endswith("latest"):
        run_dir = latest_run_dir() or run_dir.replace("/latest", "")
    run_dir = Path(run_dir)

    Z = np.load(run_dir / "latents.npy")
    y_path = run_dir / "cluster_ids.npy"
    y = np.load(y_path) if y_path.exists() else np.zeros(len(Z), dtype=int)

    E2 = embed_2d(Z, method=args.method)
    out = run_dir / "viz" / f"{args.method}_clusters.png"
    save_scatter(E2, y, str(out), title=f"{args.method.upper()} latent clusters")
    np.save(run_dir / "viz" / f"{args.method}_2d.npy", E2)
    print(f"Saved {out}")

if __name__ == "__main__":
    main()
