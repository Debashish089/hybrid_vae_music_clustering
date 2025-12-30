\
import argparse
from pathlib import Path
import numpy as np

from src.utils import timestamp, ensure_dir, save_json
from src.datasets import scan_gtzan, scan_gtzan_lyrics_only, AudioLyricsDataset


from src.models import VAE
from src.train import train_vae_vector, extract_latents_vector

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gtzan", "jamendo", "lyrics"], required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--features", choices=["mfcc", "melspec", "lyrics", "hybrid"], default="mfcc")
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--beta", type=float, default=1.0, help="beta for beta-VAE (1.0 = standard VAE)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    run_dir = Path("runs") / timestamp()
    ensure_dir(run_dir)

    if args.dataset == "gtzan":
        items = scan_gtzan(str(Path(args.data_root) / "gtzan"))
    

    elif args.dataset == "lyrics":
        
        items = scan_gtzan_lyrics_only(
        str(Path(args.data_root) / "gtzan_lyrics")
        )

    

    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    ds = AudioLyricsDataset(items, feature_mode=args.features)

    input_dim = int(ds[0]["x"].shape[0])
    model = VAE(input_dim=input_dim, latent_dim=args.latent_dim, beta=args.beta)

    save_json({**vars(args), "input_dim": input_dim}, run_dir / "config.json")
    train_vae_vector(model, ds, str(run_dir), epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    Z, labels, languages = extract_latents_vector(model, ds)
    np.save(run_dir / "latents.npy", Z)
    save_json({"labels": labels, "languages": languages}, run_dir / "meta.json")

    print(f"Saved run to {run_dir}")

if __name__ == "__main__":
    main()
