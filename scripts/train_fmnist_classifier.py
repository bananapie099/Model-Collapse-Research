"""Train the evaluation classifier once and set the off distribution rule.

Usage (from the repository root):
    python3 scripts/train_fmnist_classifier.py [--threads 8]

Trains src.classifier.FashionCNN on the full, balanced official train split (60,000 images), then on the official
test split reports overall and per class accuracy, the confusion matrix, the off distribution threshold (1% of real
test images below it under the true class proportions) and the perfect model reference (share / true weight that the
classifier and the rule give real data). Writes results/fmnist/classifier/{classifier.pt, classifier.json,
confusion_matrix.csv, per_class.csv} and figures/fmnist/classifier_confusion.png.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_fmnist_dataset import load_or_make_fmnist, official_data  # noqa: E402
from src.classifier import (  # noqa: E402
    CLASSIFIER_DIR,
    CLASSIFIER_SEED,
    CLASSIFIER_SETTINGS,
    OFF_QUANTILE,
    off_threshold,
    perfect_model_reference,
    predict,
    save_classifier,
    train_classifier,
)
from src.fmnist_data import CLASS_NAMES, make_config, to_float  # noqa: E402
from src.vae import device, setup_torch  # noqa: E402

FIGURES = ROOT / "figures" / "fmnist"


def confusion_figure(cm, out):
    """Row-normalised confusion matrix (true class rows, predicted class columns), counts written in the cells."""
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black",
                )
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    fig.colorbar(im, ax=ax, label="share of the true class")
    ax.set_title(
        f"Evaluation classifier on the official test split (10,000 images)\naccuracy {np.trace(cm) / cm.sum():.3f}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    """Command line: train and save the evaluation classifier."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    threads = setup_torch(args.threads)
    dev = device()
    print(f"device: {dev}, torch {torch.__version__}, threads {threads}")
    xtr, ytr, xte, yte = official_data()
    config = make_config()
    t0 = time.time()
    model = train_classifier(to_float(xtr), ytr, dev)
    train_time = time.time() - t0

    probs, _ = predict(model, to_float(xte))
    pred = probs.argmax(1)
    cm = np.zeros((10, 10), int)
    np.add.at(cm, (yte, pred), 1)
    acc = float(np.mean(pred == yte))
    per_class = np.diag(cm) / cm.sum(1)
    thr = off_threshold(probs.max(1), yte, config.weights, OFF_QUANTILE)
    ref = perfect_model_reference(probs, yte, config.weights, thr)
    # Check on seed 0's held-out subset: share of images below the threshold (about 1% expected).
    d0 = load_or_make_fmnist(0)
    p0, _ = predict(model, d0["x_test"])
    below0 = float(np.mean(p0.max(1) < thr))

    info = {
        "accuracy": acc,
        "per_class_accuracy": per_class.tolist(),
        "class_names": list(CLASS_NAMES),
        "off_quantile": OFF_QUANTILE,
        "threshold": thr,
        "reference_share": ref["share"].tolist(),
        "reference_share_over_weight": ref["share_over_weight"].tolist(),
        "reference_off_share": ref["off"],
        "reference_rare_share": float(ref["share"][list(config.rare_idx)].sum()),
        "reference_typical_share": float(ref["share"][list(config.typical_idx)].sum()),
        "below_threshold_seed0_test": below0,
        "weights": config.weights.tolist(),
        "rare_idx": list(config.rare_idx),
        "settings": CLASSIFIER_SETTINGS,
        "seed": CLASSIFIER_SEED,
        "train_time_s": train_time,
        "device": str(dev),
        "threads": threads,
        "torch": torch.__version__,
    }
    save_classifier(model, info)
    with open(CLASSIFIER_DIR / "confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted", *CLASS_NAMES])
        for k in range(10):
            w.writerow([CLASS_NAMES[k], *cm[k]])
    with open(CLASSIFIER_DIR / "per_class.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["class", "name", "type", "true_weight", "accuracy", "reference_share", "reference_share_over_weight"]
        )
        for k in range(10):
            w.writerow(
                [
                    k,
                    CLASS_NAMES[k],
                    "rare" if k in config.rare_idx else "typical",
                    f"{config.weights[k]:.6f}",
                    f"{per_class[k]:.4f}",
                    f"{ref['share'][k]:.6f}",
                    f"{ref['share_over_weight'][k]:.4f}",
                ]
            )
    FIGURES.mkdir(parents=True, exist_ok=True)
    confusion_figure(cm, FIGURES / "classifier_confusion.png")

    print(f"\ntrain time {train_time:.0f}s; test accuracy {acc:.4f}")
    print(
        f"off distribution threshold (highest probability, {OFF_QUANTILE:.0%} of real test images below it under the "
        f"true proportions): {thr:.4f}; seed 0 held-out subset below it: {below0:.4f}"
    )
    print(f"\n{'class':>2} {'name':<12} {'type':<8} {'weight':>7} {'acc':>6} {'ref share/w':>11}")
    for k in range(10):
        kind = "rare" if k in config.rare_idx else "typical"
        print(
            f"{k:>2} {CLASS_NAMES[k]:<12} {kind:<8} {config.weights[k]:>7.4f} {per_class[k]:>6.3f} "
            f"{ref['share_over_weight'][k]:>11.3f}"
        )
    print(
        f"reference off share {ref['off']:.4f}, rare share {info['reference_rare_share']:.4f}, typical share "
        f"{info['reference_typical_share']:.4f}"
    )
    print("\nconfusion matrix (rows true, columns predicted):")
    print("      " + " ".join(f"{k:>5}" for k in range(10)))
    for k in range(10):
        print(f"{k:>5} " + " ".join(f"{v:>5}" for v in cm[k]))
    print(f"\nSaved {CLASSIFIER_DIR.relative_to(ROOT)} and {(FIGURES / 'classifier_confusion.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
