\
# VAE for Hybrid Language Music Clustering (Unsupervised)

This repo implements
- Feature extraction from audio (MFCC / mel-spectrogram) and  lyrics embeddings
- VAE / ConvVAE / Beta-VAE training
- Clustering on latent features (K-Means + other options)
- Visualization (t-SNE / UMAP)
- Evaluation metrics (Silhouette, Calinski–Harabasz, Davies–Bouldin; ARI/NMI

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

## 2) Datasets


--English+Bangla songs merged from two diffrent dataset from kaggle and for lyrics, only English songs are used
Dataset Link: https://drive.google.com/file/d/1UcbUV5PNZffy_gswMrtSlVwQvzgCnyhO/view?usp=sharing


## 3) Quickstart

### (A) Audio-only with MFCC + basic VAE + KMeans

```bash
python scripts/train_vae.py --dataset gtzan --features mfcc --latent-dim 16 --epochs 30
python scripts/cluster_latents.py --run-dir runs/latest --method kmeans --k 17 --use-labels
python scripts/visualize_latents.py --run-dir runs/latest --method umap
```

### (B) Beta-VAE + clustering

```bash
python scripts/train_vae.py --dataset gtzan --features mfcc --latent-dim 16 --beta 4.0 --epochs 50
python scripts/cluster_latents.py --run-dir runs/latest --method agglomerative --k 17 --use-labels
```

### (c) For English songs lyrics

```
python -m scripts.train_vae --dataset lyrics --features lyrics --latent-dim 16 --epochs 5 --beta 1.0 

python -m scripts.cluster_latents --run-dir runs/latest --method kmeans --k 10 --use-labels

python -m scripts.visualize_latents --run-dir runs/latest --method umap

```



## 4) Outputs
Each run creates:
- `runs/<timestamp>/model.pt`, `train_history.json`
- `runs/<timestamp>/latents.npy`, `cluster_ids.npy`
- `runs/<timestamp>/clustering_metrics.json`
- `runs/<timestamp>/viz/*.png`

