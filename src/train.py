\
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .utils import ensure_dir, save_json

def train_vae_vector(model, train_ds, run_dir: str, epochs: int = 30, batch_size: int = 64, lr: float = 1e-3, device: str | None = None):
    ensure_dir(run_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    model.train()
    for ep in range(1, epochs + 1):
        pbar = tqdm(dl, desc=f"epoch {ep}/{epochs}")
        meters = {"loss": 0.0, "recon_mse": 0.0, "kld": 0.0, "n": 0}
        for batch in pbar:
            batch = {"x": batch["x"]}
            x = batch["x"].to(device)
            opt.zero_grad(set_to_none=True)
            recon, mu, logvar, z = model(x)
            loss, parts = model.loss(x, recon, mu, logvar)
            loss.backward()
            opt.step()

            bs = x.size(0)
            meters["loss"] += loss.item() * bs
            meters["recon_mse"] += parts["recon_mse"] * bs
            meters["kld"] += parts["kld"] * bs
            meters["n"] += bs
            pbar.set_postfix({k: meters[k]/meters["n"] for k in ["loss","recon_mse","kld"]})

        epoch_stats = {k: meters[k]/meters["n"] for k in ["loss","recon_mse","kld"]}
        epoch_stats["epoch"] = ep
        history.append(epoch_stats)
        save_json({"history": history}, Path(run_dir) / "train_history.json")

    torch.save(model.state_dict(), Path(run_dir) / "model.pt")
    return history

@torch.no_grad()
def extract_latents_vector(model, ds, batch_size: int = 128, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    Z = []
    labels = []
    languages = []

    for batch in dl:
        x = batch["x"].to(device)
        _, mu, logvar, z = model(x)
        Z.append(mu.detach().cpu().numpy())

    Z = np.concatenate(Z, axis=0)
    return Z, labels, languages

