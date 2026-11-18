"""CNN classifier for Fashion-MNIST, used only for evaluation (the image version of assign_true_cluster).

Trained once on the full, balanced official training split (scripts/train_fmnist_classifier.py). It labels model
images with a class, and its penultimate layer (128 features) is the feature space of FID, density and coverage.
Off distribution rule: an image is off distribution if its highest class probability is below a threshold, set so
that 1% of real held-out images fall below it (under the true class proportions).
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER_DIR = ROOT / "results" / "fmnist" / "classifier"
CLASSIFIER_SEED = 0  # torch seed and shuffles of the one classifier fit
CLASSIFIER_SETTINGS = {"optimizer": "Adam", "lr": 1e-3, "batch_size": 128, "epochs": 15, "dropout": 0.3}
OFF_QUANTILE = 0.01
N_FEATURES = 128


class FashionCNN(nn.Module):
    """conv 1->32 (3x3) + max pool, conv 32->64 (3x3) + max pool, fc 1600->128 (features), dropout, fc 128->n_outputs
    (10 classes for the evaluation classifier, 2 for the provenance detector of src/image_strategies.py)."""

    def __init__(self, dropout=CLASSIFIER_SETTINGS["dropout"], n_outputs=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.fc1 = nn.Linear(64 * 5 * 5, N_FEATURES)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(N_FEATURES, n_outputs)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 28 -> 26 -> 13
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # 13 -> 11 -> 5
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.fc2(self.drop(self.features(x)))


def train_classifier(x, y, dev, seed=CLASSIFIER_SEED, settings=None, log=print):
    """Train FashionCNN on x (float32 (n, 1, 28, 28)) and labels y with a fixed seed. settings may set "n_outputs"
    (default 10). The mean loss of the last epoch is stored as model.final_loss."""
    s = {**CLASSIFIER_SETTINGS, **(settings or {})}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FashionCNN(s["dropout"], s.get("n_outputs", 10)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    data, labels = torch.as_tensor(x, device=dev), torch.as_tensor(np.asarray(y), device=dev).long()
    n, bs = len(data), s["batch_size"]
    t0 = time.time()
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(n), device=dev)
        total = 0.0
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            loss = F.cross_entropy(model(data[idx]), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        log(f"  epoch {epoch:2d}  loss {total / n:.4f}  ({time.time() - t0:.0f}s)")
    model.eval()
    model.final_loss = total / n
    return model


@torch.no_grad()
def predict(model, x, batch=2_000):
    """(class probabilities (n, n_outputs), penultimate features (n, 128)) as float64 numpy arrays."""
    dev = next(model.parameters()).device
    probs, feats = [], []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(np.asarray(x[i : i + batch], dtype=np.float32), device=dev)
        f = model.features(xb)
        probs.append(F.softmax(model.fc2(f), dim=1).cpu().numpy())
        feats.append(f.cpu().numpy())
    return np.concatenate(probs).astype(np.float64), np.concatenate(feats).astype(np.float64)


def weighted_quantile(values, sample_weights, q):
    """q quantile of values with sample weights (inverse of the weighted empirical CDF, lower value)."""
    order = np.argsort(values, kind="stable")
    v, w = np.asarray(values)[order], np.asarray(sample_weights, dtype=float)[order]
    cdf = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(cdf, q)])


def class_weights_per_image(y, weights):
    """Weight of each image so that every class k carries total weight weights[k] (true proportions)."""
    counts = np.bincount(y, minlength=len(weights))
    return np.asarray(weights)[y] / counts[y]


def off_threshold(max_prob, y, weights, q=OFF_QUANTILE):
    """Threshold on the highest class probability below which a share q of real images falls, under the true class
    proportions (each test image weighted by w_k / number of test images of class k)."""
    return weighted_quantile(max_prob, class_weights_per_image(y, weights), q)


def perfect_model_reference(probs, y, weights, threshold):
    """What a perfect model would score: the classifier and the off distribution rule applied to real images,
    weighted to the true proportions. Returns {"share": (10,), "share_over_weight": (10,), "off": float}."""
    w_img = class_weights_per_image(y, weights)
    pred = probs.argmax(1)
    on = probs.max(1) >= threshold
    share = np.array([w_img[(pred == k) & on].sum() for k in range(len(weights))]) / w_img.sum()
    return {
        "share": share,
        "share_over_weight": share / np.asarray(weights),
        "off": float(w_img[~on].sum() / w_img.sum()),
    }


def save_classifier(model, info, out=CLASSIFIER_DIR):
    """Save the classifier weights and its info dict (JSON) to the folder out."""
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "classifier.pt")
    (out / "classifier.json").write_text(json.dumps(info, indent=1) + "\n")


def load_classifier(dev=None, folder=CLASSIFIER_DIR):
    """(model in eval mode, info dict with threshold, reference shares, accuracy ...)."""
    dev = dev or torch.device("cpu")
    model = FashionCNN()
    model.load_state_dict(torch.load(folder / "classifier.pt", map_location=dev))
    model.to(dev).eval()
    return model, json.loads((folder / "classifier.json").read_text())
