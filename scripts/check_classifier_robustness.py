"""Robustness check of the Fashion-MNIST evaluation classifier (no reruns: uses the images saved by each run).

Usage (from the repository root):
    python3 scripts/check_classifier_robustness.py [--threads 8]

1. Trains a second, independent classifier B: a different architecture (three conv layers with batch norm), a
   different seed, and only 50,000 of the 60,000 official training images (5,000 per class). The other 10,000
   (1,000 per class) are a validation split that sets B's off-distribution threshold (1% of real validation images
   below it under the true class proportions), so the threshold never touches the test split.
2. Labels every saved evaluation image (generations 0, 5, 10, 20 of every run) with the original classifier A
   (its original threshold, recomputed and checked against the saved labels) and with B.
3. Writes per run and generation the share / true weight per class and the off-distribution share under A and B,
   their agreement, and grids of the images that A labels Bag at generation 20 (for a visual check).

Outputs: results/fmnist/classifier_check/{classifier_b.pt, classifier_b.json, shares.csv, summary.csv,
bag_gen20_<condition>.png}.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_fmnist_dataset import official_data  # noqa: E402
from src.classifier import load_classifier, off_threshold, predict  # noqa: E402
from src.fmnist_data import CLASS_NAMES, make_config, to_float  # noqa: E402
from src.image_metrics import OFF_DISTRIBUTION, label_images  # noqa: E402
from src.vae import setup_torch  # noqa: E402

OUT = ROOT / "results" / "fmnist" / "classifier_check"
RESULTS = ROOT / "results" / "fmnist"
SEED_B = 12345
N_VAL_PER_CLASS = 1_000
SETTINGS_B = {"optimizer": "Adam", "lr": 1e-3, "batch_size": 128, "epochs": 15, "dropout": 0.3}
WATCH = ["Trouser", "Bag", "Ankle boot", "Sandal", "Coat", "Sneaker"]


class WideCNN(nn.Module):
    """conv 1->32, conv 32->64 + pool, conv 64->128 + pool (all 3x3, padding 1, batch norm), fc 6272->256, dropout,
    fc 256->10. Same predict() interface as FashionCNN (features + fc2)."""

    def __init__(self, dropout=SETTINGS_B["dropout"]):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32)
        self.c2, self.b2 = nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64)
        self.c3, self.b3 = nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, 10)

    def features(self, x):
        x = F.relu(self.b1(self.c1(x)))
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)  # 28 -> 14
        x = F.max_pool2d(F.relu(self.b3(self.c3(x))), 2)  # 14 -> 7
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.fc2(self.drop(self.features(x)))


def train_b(x, y):
    """Train WideCNN on float images x and labels y with SEED_B."""
    torch.manual_seed(SEED_B)
    rng = np.random.default_rng(SEED_B)
    model = WideCNN()
    opt = torch.optim.Adam(model.parameters(), lr=SETTINGS_B["lr"])
    data, labels = torch.as_tensor(x), torch.as_tensor(y).long()
    n, bs = len(data), SETTINGS_B["batch_size"]
    t0 = time.time()
    for epoch in range(1, SETTINGS_B["epochs"] + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(n))
        total = 0.0
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            loss = F.cross_entropy(model(data[idx]), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"  epoch {epoch:2d}  loss {total / n:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return model


def split_train_val(y):
    """Indices of a class-balanced validation split (N_VAL_PER_CLASS per class) and the rest."""
    rng = np.random.default_rng(SEED_B)
    val = np.concatenate([rng.choice(np.flatnonzero(y == k), N_VAL_PER_CLASS, replace=False) for k in range(10)])
    train = np.setdiff1d(np.arange(len(y)), val)
    return train, val


def shares_over_weight(labels, weights):
    """(share / true weight per class (10,), off-distribution share), shares as fractions of all images."""
    per_class = np.array([np.mean(labels == k) for k in range(10)])
    return per_class / weights, float(np.mean(labels == OFF_DISTRIBUTION))


def runs():
    """(condition name, seed, samples.npz path) for every saved run."""
    for p in sorted(RESULTS.rglob("seed*/samples.npz")):
        cond = str(p.parent.parent.relative_to(RESULTS))
        if cond.startswith(("classifier", "stage0")):
            continue
        yield cond, int(p.parent.name[4:]), p


def bag_grid(images_by_seed, cond, out):
    """Up to 16 images per seed that A labels Bag at generation 20, one row per seed."""
    rows = [imgs[:16] for imgs in images_by_seed.values()]
    if not any(len(r) for r in rows):
        return
    fig, axes = plt.subplots(len(rows), 16, figsize=(16 * 0.6, len(rows) * 0.7))
    axes = np.atleast_2d(axes)
    for i, (seed, imgs) in enumerate(images_by_seed.items()):
        for j in range(16):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(imgs):
                ax.imshow(imgs[j], cmap="gray_r", vmin=0, vmax=255)
        axes[i, 0].set_title(f"seed {seed}", fontsize=6, loc="left")
    fig.suptitle(f"{cond}: images labelled Bag by the evaluation classifier, generation 20", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    setup_torch(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    config = make_config()
    weights = np.asarray(config.weights)

    xtr, ytr, xte, yte = official_data()
    clf_a, info_a = load_classifier()
    thr_a = info_a["threshold"]

    path_b = OUT / "classifier_b.pt"
    if path_b.exists():
        clf_b = WideCNN()
        clf_b.load_state_dict(torch.load(path_b))
        clf_b.eval()
        info_b = json.loads((OUT / "classifier_b.json").read_text())
    else:
        tr, val = split_train_val(ytr)
        print(f"training classifier B on {len(tr)} images, validation {len(val)}", flush=True)
        clf_b = train_b(to_float(xtr[tr]), ytr[tr])
        pv, _ = predict(clf_b, to_float(xtr[val]))
        thr_b = off_threshold(pv.max(1), ytr[val], weights)
        pt, _ = predict(clf_b, to_float(xte))
        pa, _ = predict(clf_a, to_float(xte))
        pred_b, pred_a = pt.argmax(1), pa.argmax(1)
        info_b = {
            "threshold": thr_b,
            "test_accuracy": float(np.mean(pred_b == yte)),
            "per_class_test_accuracy": {CLASS_NAMES[k]: float(np.mean(pred_b[yte == k] == k)) for k in range(10)},
            "test_agreement_with_a": float(np.mean(pred_b == pred_a)),
            "a_threshold": thr_a,
            "a_threshold_on_b_validation_split_note": "A was trained on all 60,000 training images, so it has no "
            "clean validation split; its threshold stays the original one.",
            "seed": SEED_B,
            "settings": SETTINGS_B,
            "n_train": int(len(tr)),
            "n_val": int(len(val)),
        }
        torch.save(clf_b.state_dict(), path_b)
        (OUT / "classifier_b.json").write_text(json.dumps(info_b, indent=1) + "\n")
    thr_b = info_b["threshold"]
    print(json.dumps(info_b, indent=1), flush=True)

    rows = []
    bag_imgs = {}
    for cond, seed, p in runs():
        z = np.load(p)
        for g in sorted(int(k[8:]) for k in z.files if k.startswith("eval_gen")):
            imgs = z[f"eval_gen{g}"]
            pa, _ = predict(clf_a, to_float(imgs))
            pb, _ = predict(clf_b, to_float(imgs))
            la, lb = label_images(pa, thr_a), label_images(pb, thr_b)
            saved = z[f"eval_labels_gen{g}"]
            sa, offa = shares_over_weight(la, weights)
            sb, offb = shares_over_weight(lb, weights)
            row = {
                "condition": cond,
                "seed": seed,
                "generation": g,
                "a_matches_saved_labels": float(np.mean(la == saved)),
                "agreement": float(np.mean(la == lb)),
                "off_a": offa,
                "off_b": offb,
            }
            for name in WATCH:
                k = CLASS_NAMES.index(name)
                row[f"{name}_a"] = sa[k]
                row[f"{name}_b"] = sb[k]
                # Of the images A gives class k, the share B also gives class k.
                row[f"{name}_b_agrees_on_a"] = float(np.mean(lb[la == k] == k)) if np.any(la == k) else np.nan
            rows.append(row)
            if g == 20:
                bag_imgs.setdefault(cond, {})[seed] = imgs[la == CLASS_NAMES.index("Bag")]
        print(f"{cond} seed {seed} done", flush=True)

    with open(OUT / "shares.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Median over seeds per condition and generation.
    keys = sorted({(r["condition"], r["generation"]) for r in rows})
    cols = [c for c in rows[0] if c not in ("condition", "seed", "generation")]
    summary = []
    for cond, g in keys:
        sel = [r for r in rows if r["condition"] == cond and r["generation"] == g]
        summary.append(
            {"condition": cond, "generation": g, "n_seeds": len(sel)}
            | {c: float(np.nanmedian([r[c] for r in sel])) for c in cols}
        )
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    for cond, by_seed in bag_imgs.items():
        bag_grid(by_seed, cond, OUT / f"bag_gen20_{cond.replace('/', '_')}.png")
    print("done", flush=True)


if __name__ == "__main__":
    main()
