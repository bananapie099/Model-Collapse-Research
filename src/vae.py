"""Unconditional convolutional VAE for Fashion-MNIST (the generative model of Testbed 2).

The VAE never sees class labels. The decoder is Bernoulli: it outputs a mean value in [0, 1] per pixel, and the
generated images ARE these means (no Bernoulli sampling), so images are grey-level like the real data.
Every generation trains a new VAE from scratch with VAE_SETTINGS; only the seed changes.
"""

import copy
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LATENT_DIM = 16
# Identical in every generation. "epochs" was chosen once in stage 0 (one-off check scripts/check_fmnist_gen0.py, now in
# git history; seeds 0-4, results/fmnist/stage0/epochs*.csv) and then frozen: 50.
VAE_SETTINGS = {
    "latent_dim": LATENT_DIM,
    "optimizer": "Adam",
    "lr": 1e-3,
    "batch_size": 128,
    "epochs": 50,
    "loss": "BCE (sum over pixels) + KL, averaged over the batch",
}


def device():
    """cuda if available, else cpu."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_torch(threads=None):
    """Deterministic algorithms and a fixed number of CPU threads (CPU float results can depend on it)."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    if threads:
        torch.set_num_threads(int(threads))
    return torch.get_num_threads()


class ConvVAE(nn.Module):
    """Encoder: conv 1->32 (4x4, stride 2, 28->14), conv 32->64 (14->7), fc 256, then mu and log-variance (16 each).
    Decoder: fc 256, fc 64*7*7, transposed conv 64->32 (7->14), transposed conv 32->1 (14->28), sigmoid."""

    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
        )
        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)
        self.dec_fc = nn.Sequential(nn.Linear(latent_dim, 256), nn.ReLU(), nn.Linear(256, 64 * 7 * 7), nn.ReLU())
        self.dec = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def decode_logits(self, z):
        return self.dec(self.dec_fc(z).view(-1, 64, 7, 7))

    def decode(self, z):
        """Mean pixel values in [0, 1]."""
        return torch.sigmoid(self.decode_logits(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode_logits(z), mu, logvar


def vae_loss(logits, x, mu, logvar):
    """Negative ELBO per image: Bernoulli reconstruction (BCE summed over pixels) + KL to N(0, I)."""
    bce = F.binary_cross_entropy_with_logits(logits, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (bce + kl) / len(x)


def train_vae(x, seed, epochs=None, dev=None, checkpoints=(), settings=None):
    """Train a new VAE from scratch on x (float32 (n, 1, 28, 28) in [0, 1]).

    seed fixes the weight initialisation and the reparameterisation noise (torch.manual_seed) and the per-epoch
    shuffles (numpy Generator), so a fit is reproducible on the same machine and settings.
    checkpoints: epoch counts < epochs at which a copy of the model is kept (constant learning rate, so a checkpoint at
    epoch e equals a run of e epochs from scratch with the same seed).
    Returns (model in eval mode, log dict with train_time_s, final_loss, and "checkpoints": {e: (model, log)}).
    """
    s = {**VAE_SETTINGS, **(settings or {})}
    epochs = s["epochs"] if epochs is None else epochs
    dev = dev or device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ConvVAE(s["latent_dim"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    data = torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)
    n, bs = len(data), s["batch_size"]
    t0 = time.time()
    saved, loss_epoch = {}, np.nan
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(n), device=dev)
        total = 0.0
        for start in range(0, n, bs):
            xb = data[perm[start : start + bs]]
            logits, mu, logvar = model(xb)
            loss = vae_loss(logits, xb, mu, logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        loss_epoch = total / n
        if epoch in checkpoints and epoch < epochs:
            saved[epoch] = (
                copy.deepcopy(model).eval(),
                {"train_time_s": time.time() - t0, "final_loss": loss_epoch, "epochs": epoch},
            )
    model.eval()
    return model, {"train_time_s": time.time() - t0, "final_loss": loss_epoch, "epochs": epochs, "checkpoints": saved}


@torch.no_grad()
def sample_vae(model, n, rng, batch=2_000):
    """n new images: z ~ N(0, I) drawn with the numpy Generator rng, decoded to mean pixel values.
    Returns float32 (n, 1, 28, 28) in [0, 1]."""
    z = rng.standard_normal((n, model.latent_dim)).astype(np.float32)
    dev = next(model.parameters()).device
    out = [model.decode(torch.as_tensor(z[i : i + batch], device=dev)).cpu().numpy() for i in range(0, n, batch)]
    return np.concatenate(out) if out else np.zeros((0, 1, 28, 28), np.float32)
