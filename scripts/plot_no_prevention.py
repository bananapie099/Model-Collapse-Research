"""Figures and half-life table for the no-prevention experiment.

Usage (from the repository root):
    python scripts/plot_no_prevention.py
    python scripts/plot_no_prevention.py --results results/no_prevention_pilot --figures figures/no_prevention_pilot

Figure A: training data at saved generations (first seed), coloured by true cluster.
Figure B: rare-cluster and typical shares over generations, normalised to generation 0.
Figure C: Wasserstein-2 distance to the real test set over generations, with two noise floors.
Half lives (first generation with normalised share <= 0.5) are printed and saved to <results>/half_life.csv.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.plot_dataset import COLORS  # noqa: E402
from src.data import GMMConfig, assign_true_cluster  # noqa: E402

THRESHOLD = 0.5


def load_runs(results_dir):
    """Load metrics.csv (as a dict of arrays) and samples.npz for every seed{N} folder, sorted by seed."""
    runs = []
    for d in sorted(results_dir.glob("seed*"), key=lambda p: int(p.name[4:])):
        with open(d / "metrics.csv") as f:
            rows = list(csv.DictReader(f))
        metrics = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
        runs.append({"seed": int(d.name[4:]), "metrics": metrics, "samples": np.load(d / "samples.npz")})
    if not runs:
        raise FileNotFoundError(f"no seed* folders in {results_dir}")
    return runs


def normalised(values):
    """Values divided by their generation-0 value (NaN if the generation-0 value is 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return values / values[0] if values[0] > 0 else np.full_like(values, np.nan)


def half_life(norm_values, threshold=THRESHOLD):
    """First generation >= 1 with normalised value <= threshold, or None if it never gets there (censored)."""
    below = np.flatnonzero(norm_values[1:] <= threshold)
    return int(below[0]) + 1 if below.size else None


def series(config):
    """(column, label, colour) for each rare cluster and the combined typical share."""
    out = [(f"share_{k}", f"cluster {k} (rare, w={config.weights[k]:.2f})", COLORS[k % len(COLORS)])
           for k in config.rare_idx]
    out.append(("typical_share", f"typical combined (w={config.weights[list(config.typical_idx)].sum():.2f})", "black"))
    return out


def mean_std(runs, column, norm=True):
    """Mean and std across seeds of a metric (optionally normalised to generation 0)."""
    stack = np.array([normalised(r["metrics"][column]) if norm else r["metrics"][column] for r in runs])
    return stack.mean(axis=0), stack.std(axis=0)


def figure_a(run, config, out):
    """Scatter of the training data at the saved generations, same limits in every panel."""
    samples = run["samples"]
    gens = [int(g) for g in samples["generations"]]
    data = {g: samples[f"x_gen{g}"] for g in gens}
    allx = np.concatenate(list(data.values()))
    lo, hi = np.percentile(allx, 0.1, axis=0) - 1, np.percentile(allx, 99.9, axis=0) + 1
    lim = (min(lo.min(), -7), max(hi.max(), 7))

    fig, axes = plt.subplots(1, len(gens), figsize=(4.2 * len(gens), 4.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, gens):
        x = data[g]
        y = assign_true_cluster(x, config)
        for k in range(config.n_components):
            pts = x[y == k]
            tag = " (rare)" if k in config.rare_idx else ""
            ax.scatter(pts[:, 0], pts[:, 1], s=6, alpha=0.6, color=COLORS[k % len(COLORS)],
                       marker="^" if k in config.rare_idx else "o", label=f"cluster {k}{tag}, w={config.weights[k]:.2f}")
        ax.scatter(*config.means.T, marker="x", color="black", s=30, lw=1, label="true means")
        ax.set_title(f"generation {g}")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$x_2$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"No prevention: training data by generation (seed {run['seed']}, coloured by true cluster)")
    fig.subplots_adjust(left=0.04, right=0.99, top=0.86, bottom=0.2, wspace=0.08)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, markerscale=2)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_b(runs, config, out):
    """Normalised shares of each rare cluster and the typical total, mean ± std across seeds."""
    gens = runs[0]["metrics"]["generation"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for column, label, color in series(config):
        m, s = mean_std(runs, column)
        ax.plot(gens, m, color=color, lw=1.6, label=label)
        ax.fill_between(gens, m - s, m + s, color=color, alpha=0.2, lw=0)
    ax.axhline(1.0, color="gray", lw=0.8)
    ax.axhline(THRESHOLD, color="gray", lw=0.8, ls=":", label="half of generation 0")
    ax.set_xlabel("generation")
    ax.set_ylabel("share / share at generation 0")
    ax.set_ylim(bottom=0)
    ax.set_xlim(gens[0], gens[-1])
    ax.set_title(f"No prevention: share over generations (mean ± std, {len(runs)} seed{'s' * (len(runs) > 1)})")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_c(runs, out):
    """Wasserstein-2 distance to the real test set, mean ± std across seeds, with both noise floors."""
    gens = runs[0]["metrics"]["generation"]
    m, s = mean_std(runs, "wasserstein2", norm=False)
    floor_train = np.mean([float(r["samples"]["noise_floor_train"]) for r in runs])
    floor_fresh = np.mean([float(r["samples"]["noise_floor_fresh"]) for r in runs])
    n_train = len(runs[0]["samples"]["x_gen0"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(gens, m, color="#1f77b4", lw=1.6, label="model samples vs real test set")
    ax.fill_between(gens, m - s, m + s, color="#1f77b4", alpha=0.2, lw=0)
    ax.axhline(floor_fresh, color="black", ls="--", lw=1,
               label=f"noise floor: 2000 fresh real vs test ({floor_fresh:.3f})")
    ax.axhline(floor_train, color="gray", ls="--", lw=1,
               label=f"noise floor: {n_train} real train vs test ({floor_train:.3f})")
    ax.set_xlabel("generation")
    ax.set_ylabel("Wasserstein-2 distance")
    ax.set_ylim(bottom=0)
    ax.set_xlim(gens[0], gens[-1])
    ax.set_title(f"No prevention: distance to real data (mean ± std, {len(runs)} seed{'s' * (len(runs) > 1)})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def half_life_table(runs, config, out):
    """Half lives per seed for each rare cluster and the combined rare share; print and save as CSV."""
    G = int(runs[0]["metrics"]["generation"][-1])
    columns = [(f"share_{k}", f"cluster{k}_w{config.weights[k]:g}") for k in config.rare_idx]
    columns.append(("rare_share", "rare_combined"))

    fmt = lambda h: f"> {G}" if h is None else str(h)  # noqa: E731
    table = []
    values = {name: [] for _, name in columns}
    for r in runs:
        row = {"seed": r["seed"]}
        for col, name in columns:
            h = half_life(normalised(r["metrics"][col]))
            values[name].append(h)
            row[name] = fmt(h)
        table.append(row)
    summary = {"seed": "mean (non-censored)"}
    for _, name in columns:
        hs = [h for h in values[name] if h is not None]
        summary[name] = f"{np.mean(hs):.1f} ({len(hs)}/{len(runs)} seeds)" if hs else f"> {G} (all censored)"
    table.append(summary)

    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed"] + [name for _, name in columns])
        writer.writeheader()
        writer.writerows(table)

    widths = {k: max(len(k), *(len(str(row[k])) for row in table)) for k in table[0]}
    print("Half life (first generation with share <= 0.5 x generation 0):")
    print("  ".join(k.ljust(widths[k]) for k in widths))
    for row in table:
        print("  ".join(str(row[k]).ljust(widths[k]) for k in widths))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "no_prevention")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures" / "no_prevention")
    args = parser.parse_args()

    runs = load_runs(args.results)
    config = GMMConfig.from_dict(runs[0]["samples"])
    args.figures.mkdir(parents=True, exist_ok=True)
    for r in runs:
        for k in config.rare_idx:
            if r["metrics"][f"share_{k}"][0] == 0:
                print(f"warning: seed {r['seed']} cluster {k} has share 0 at generation 0; normalised curve is NaN")

    outputs = {
        "fig_a_scatter.png": lambda p: figure_a(runs[0], config, p),
        "fig_b_shares.png": lambda p: figure_b(runs, config, p),
        "fig_c_wasserstein.png": lambda p: figure_c(runs, p),
    }
    for name, make in outputs.items():
        make(args.figures / name)
        print(f"Saved {args.figures / name}")
    half_life_table(runs, config, args.results / "half_life.csv")
    print(f"Saved {args.results / 'half_life.csv'}")


if __name__ == "__main__":
    main()
