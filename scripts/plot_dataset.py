"""Plot a saved dataset: training scatter with true Gaussian ellipses, and a weight bar chart.

Usage (from the repository root):
    python scripts/plot_dataset.py --seed 0
    python scripts/plot_dataset.py --seed 0 --rarest-weight 0.005
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_dataset import dataset_path  # noqa: E402
from src.data import GMMConfig, rare_share  # noqa: E402

COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728", "#8c564b"]


def add_cov_ellipse(ax, mean, cov, n_std, color, **kw):
    """Draw the n_std standard deviation ellipse of a 2D Gaussian."""
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    w, h = 2 * n_std * np.sqrt(vals[::-1])
    ax.add_patch(Ellipse(mean, w, h, angle=angle, fill=False, edgecolor=color, **kw))


def cluster_label(k, config, share):
    """Legend text: index, true weight, empirical share and rare marker."""
    tag = " (rare)" if k in config.rare_idx else ""
    return f"cluster {k}{tag}: w={config.weights[k]:.2f}, emp={share[k]:.3f}"


def plot_scatter(x, y, config, seed, out):
    """Scatter of the training set with 1 and 2 std ellipses of each true component."""
    _, _, share, _ = rare_share(y, config)
    fig, ax = plt.subplots(figsize=(7, 7))
    for k in range(config.n_components):
        c = COLORS[k % len(COLORS)]
        pts = x[y == k]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=10,
            alpha=0.6,
            color=c,
            marker="^" if k in config.rare_idx else "o",
            label=cluster_label(k, config, share),
        )
        add_cov_ellipse(ax, config.means[k], config.covs[k], 1, c, lw=1.5)
        add_cov_ellipse(ax, config.means[k], config.covs[k], 2, c, lw=1.0, ls="--")
    ax.plot([], [], color="gray", lw=1.5, label="1 std (true)")
    ax.plot([], [], color="gray", lw=1.0, ls="--", label="2 std (true)")
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(f"True {config.n_components}-component GMM, training set (n={len(x)}, seed={seed})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9, frameon=False)
    ax.grid(alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_weights(y, config, seed, out):
    """Bar chart of true weight vs empirical share per cluster."""
    _, _, share, _ = rare_share(y, config)
    K = config.n_components
    idx = np.arange(K)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(idx - 0.2, config.weights, width=0.4, label="true weight", color="#888888")
    ax.bar(idx + 0.2, share, width=0.4, label="empirical share (train)", color=[COLORS[k % len(COLORS)] for k in idx])
    ax.set_xticks(idx, [f"{k}\n(rare)" if k in config.rare_idx else str(k) for k in idx])
    ax.set_xlabel("cluster")
    ax.set_ylabel("probability")
    ax.set_title(f"True weights vs empirical shares (n={len(y)}, seed={seed})")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    """Command line: plot the 2D dataset of one seed (scatter) and its true mixture weights."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--rarest-weight", type=float, default=None, help="plot the rare-weight variant saved with the same flag"
    )
    args = parser.parse_args()

    path = dataset_path(args.seed, args.rarest_weight)
    d = np.load(path)
    config = GMMConfig.from_dict(d)
    x, y = d["x_train"], d["y_train"]

    stem = path.stem.replace("gmm2d", "gmm2d_real", 1)
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    scatter_out = fig_dir / f"{stem}.png"
    weights_out = fig_dir / f"{path.stem.replace('gmm2d', 'gmm2d_weights', 1)}.png"
    plot_scatter(x, y, config, args.seed, scatter_out)
    plot_weights(y, config, args.seed, weights_out)
    print(f"Saved {scatter_out.relative_to(ROOT)}")
    print(f"Saved {weights_out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
