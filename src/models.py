\
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16, hidden_dims=(256, 128), beta: float = 1.0):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.beta = beta

        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.encoder = nn.Sequential(*enc_layers)
        self.mu = nn.Linear(prev, latent_dim)
        self.logvar = nn.Linear(prev, latent_dim)

        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec_layers += [nn.Linear(prev, input_dim)]
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z

    def loss(self, x, recon, mu, logvar):
        recon_loss = F.mse_loss(recon, x, reduction="mean")
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + self.beta * kld, {"recon_mse": float(recon_loss.item()), "kld": float(kld.item())}

class ConvVAE(nn.Module):
    # Convolutional VAE for 2D spectrogram-like inputs. Input shape: [B, 1, F, T].
    def __init__(self, n_freq: int, n_time: int, latent_dim: int = 32, beta: float = 1.0):
        super().__init__()
        self.n_freq = n_freq
        self.n_time = n_time
        self.latent_dim = latent_dim
        self.beta = beta

        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_freq, n_time)
            h = self.enc(dummy)
            self._enc_shape = h.shape[1:]
            flat = h.view(1, -1).shape[1]

        self.mu = nn.Linear(flat, latent_dim)
        self.logvar = nn.Linear(flat, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, flat)

        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
        )

    def encode(self, x):
        h = self.enc(x)
        hflat = h.view(x.size(0), -1)
        return self.mu(hflat), self.logvar(hflat)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        hflat = self.dec_fc(z)
        h = hflat.view(z.size(0), *self._enc_shape)
        xrec = self.dec(h)
        return xrec[..., : self.n_freq, : self.n_time]

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z

    def loss(self, x, recon, mu, logvar):
        recon_loss = F.mse_loss(recon, x, reduction="mean")
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + self.beta * kld, {"recon_mse": float(recon_loss.item()), "kld": float(kld.item())}
