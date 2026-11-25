"""Visual check of the Sandal and Trouser losses without prevention (Fashion-MNIST): are the classes really no longer
generated, or are sandal-/trouser-like images labeled as other classes by the evaluation classifier?"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Usage: python scripts/check_fmnist_rare_loss.py [repo root] [output folder]
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/fmnist/visual_check"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from src.classifier import load_classifier, predict
from src.fmnist_data import to_float
from src.image_metrics import label_images

NAMES = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
model, info = load_classifier(folder=ROOT / "results/fmnist/classifier")
thr = info["threshold"]
probs_cache = {}

def probs_of(seed, key):
    if (seed, key) not in probs_cache:
        d = np.load(ROOT / f"results/fmnist/no_prevention/seed{seed}/samples.npz")
        probs_cache[(seed, key)] = (predict(model, to_float(d[key]))[0], d[key], d.get(key.replace("eval_", "eval_labels_")))
    return probs_cache[(seed, key)]

print(f"threshold {thr:.3f}")
for cls in (5, 1):
    print(f"\n=== {NAMES[cls]} ({cls}) ===")
    print("seed gen | labeled | top-2 (P>0.2) but labeled other | P>0.5 | stored labels reproduced")
    for seed in range(5):
        for g in (0, 5, 10, 20):
            p, x, stored = probs_of(seed, f"eval_gen{g}")
            lab = label_images(p, thr)
            same = np.mean(lab == stored) if stored is not None else float('nan')
            second = np.argsort(p, 1)[:, -2]
            near = np.sum((lab != cls) & (second == cls) & (p[:, cls] > 0.2))
            print(f"  {seed}  {g:3d} | {np.sum(lab == cls):7d} | {near:7d}                         | {np.sum(p[:, cls] > 0.5):5d} | {same:.4f}")

def grid(ax, imgs, title, ncol=16):
    imgs = list(imgs)[:ncol * 2]
    canvas = np.ones((2 * 29, ncol * 29)) * 255
    for i, im in enumerate(imgs):
        r, c = divmod(i, ncol)
        canvas[r * 29:r * 29 + 28, c * 29:c * 29 + 28] = im
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=8, loc="left"); ax.axis("off")

for cls in (5, 1):
    seed = 0
    d = np.load(ROOT / f"results/fmnist/no_prevention/seed{seed}/samples.npz")
    pr, _ = predict(model, to_float(d["x_gen0"]))
    real = d["x_gen0"][pr.argmax(1) == cls]
    rows = [(real, f"real training images classified {NAMES[cls]} (generation 0 training set)")]
    for g in (0, 5, 10, 20):
        p, x, _ = probs_of(seed, f"eval_gen{g}")
        lab = label_images(p, thr)
        rows.append((x[lab == cls], f"generation {g}: generated images labeled {NAMES[cls]} (n = {np.sum(lab == cls)})"))
        other = np.flatnonzero(lab != cls)
        top = other[np.argsort(-p[other, cls])][:32]
        labs = ", ".join(f"{NAMES[l] if l >= 0 else 'off'}" for l in lab[top[:8]])
        rows.append((x[top], f"generation {g}: highest P({NAMES[cls]}) among images labeled otherwise "
                             f"(P = {p[top[0], cls]:.2f} to {p[top[-1], cls]:.2f}; first labels: {labs})"))
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, 1.45 * len(rows)))
    for ax, (imgs, t) in zip(axes, rows):
        grid(ax, imgs, t)
    fig.tight_layout(); fig.savefig(OUT / f"check_{NAMES[cls].lower()}_seed{seed}.png", dpi=110); plt.close(fig)
print("\nsaved grids to", OUT)
