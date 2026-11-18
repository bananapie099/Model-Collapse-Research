"""Figures, half-life and extinction tables for the no-prevention experiment.

Usage (from the repository root):
    python scripts/plot_no_prevention.py
    python scripts/plot_no_prevention.py --results results_final/no_prevention_rarest0.005 --figures figures_final/no_prevention_rarest0.005
    python scripts/plot_no_prevention.py --half-life-threshold 0.5 --extinction-threshold 0.001

All shares are divided by the cluster's TRUE weight (1.0 = perfectly preserved), not by the generation-0 model.
Figure A: training data at saved generations (first seed), coloured by true cluster (grey = off-distribution).
Figure B: share / true weight over generations, one thin line per seed and the median in bold;
          one panel per rare cluster and one for the typical clusters combined.
Figure C: Wasserstein-2 distance to the real test set (mean ± std across seeds), with two noise floors.
Figure D: survival curves, the fraction of seeds in which each cluster is not yet extinct (the legend
          names clusters that never go extinct, whose lines overlap at 1.0).
Half life = first generation (from 0) with share / true weight <= --half-life-threshold;
extinction = first generation with share < --extinction-threshold. Either is "> G" (censored) if never reached.
Tables are printed and saved to <results>/half_life.csv and <results>/extinction.csv.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.plot_dataset import COLORS  # noqa: E402
from src.data import OFF_DISTRIBUTION, GMMConfig, assign_true_cluster  # noqa: E402

HALF_LIFE_THRESHOLD = 0.5
EXTINCTION_THRESHOLD = 0.001  # fewer than 10 of the 10,000 evaluation samples


def load_samples(seed_dir):
    """samples.npz of a seed folder, or, if it is missing (not committed), run_info.json as a dict of arrays: the
    noise floors, n_samples and the config, but no saved training sets."""
    if (seed_dir / "samples.npz").exists():
        return np.load(seed_dir / "samples.npz")
    if (seed_dir / "run_info.json").exists():
        return {k: np.asarray(v) for k, v in json.loads((seed_dir / "run_info.json").read_text()).items()}
    raise FileNotFoundError(f"neither samples.npz nor run_info.json in {seed_dir}")


def cluster_title(config, k):
    """Panel title of a cluster by its true weight, e.g. "1% cluster (w=0.01)"."""
    w = float(config.weights[k])
    return f"{100 * w:g}% cluster (w={w:g})"


def load_runs(results_dir):
    """Load metrics.csv (as a dict of arrays) and samples.npz (or run_info.json, see load_samples) for every
    seed{N} folder, sorted by seed."""
    runs = []
    for d in sorted(results_dir.glob("seed*"), key=lambda p: int(p.name[4:])):
        with open(d / "metrics.csv") as f:
            rows = list(csv.DictReader(f))
        metrics = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
        runs.append({"seed": int(d.name[4:]), "metrics": metrics, "samples": load_samples(d)})
    if not runs:
        raise FileNotFoundError(f"no seed* folders in {results_dir}")
    return runs


def first_generation(mask):
    """First generation (index) where mask is True, or None if never (censored)."""
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def half_life(norm_values, threshold=HALF_LIFE_THRESHOLD):
    """First generation >= 0 with share / true weight <= threshold, or None (censored)."""
    return first_generation(norm_values <= threshold)


def extinction(shares, threshold=EXTINCTION_THRESHOLD):
    """First generation >= 0 with share < threshold, or None (censored)."""
    return first_generation(shares < threshold)


def series(config):
    """(column, true weight, label, colour) for each rare cluster and the combined typical share."""
    out = [
        (f"share_{k}", config.weights[k], f"cluster {k} (rare, w={config.weights[k]:.3g})", COLORS[k % len(COLORS)])
        for k in config.rare_idx
    ]
    w_typ = config.weights[list(config.typical_idx)].sum()
    out.append(("typical_share", w_typ, f"typical combined (w={w_typ:.3g})", "black"))
    return out


def setting(runs):
    """Title suffix with n per generation and the number of seeds."""
    n = int(runs[0]["samples"]["n_samples"])
    return f"n = {n:,} per generation, {len(runs)} seed{'s' * (len(runs) > 1)}"


def figure_a(run, config, n_seeds, out):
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
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=6,
                alpha=0.6,
                color=COLORS[k % len(COLORS)],
                marker="^" if k in config.rare_idx else "o",
                label=f"cluster {k}{tag}, w={config.weights[k]:.3g}",
            )
        off = x[y == OFF_DISTRIBUTION]
        ax.scatter(
            off[:, 0], off[:, 1], s=6, alpha=0.6, color="#aaaaaa", marker="s", label="off-distribution (> 3 std)"
        )
        ax.scatter(*config.means.T, marker="x", color="black", s=30, lw=1, label="true means")
        ax.set_title(f"generation {g}")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$x_2$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"No prevention: training data by generation, coloured by true cluster "
        f"(seed {run['seed']} of {n_seeds}; n = {int(samples['n_samples']):,} per generation)"
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.86, bottom=0.2, wspace=0.08)
    fig.legend(handles, labels, loc="lower center", ncol=(len(labels) + 1) // 2, frameon=False, markerscale=2)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_b(runs, config, out, threshold):
    """Share / true weight per seed (thin) and median across seeds (bold), one panel per series."""
    gens = runs[0]["metrics"]["generation"]
    panels = series(config)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), sharex=True)
    for ax, (column, weight, label, color) in zip(axes, panels):
        stack = np.array([r["metrics"][column] / weight for r in runs])
        for values in stack:
            ax.plot(gens, values, color=color, lw=0.7, alpha=0.35)
        ax.plot(gens, np.median(stack, axis=0), color=color, lw=2.4)
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.axhline(threshold, color="gray", lw=0.8, ls=":")
        ax.set_title(label)
        ax.set_xlabel("generation")
        ax.set_ylim(bottom=0)
        ax.set_xlim(gens[0], gens[-1])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share / true weight")
    handles = [
        plt.Line2D([], [], color="gray", lw=0.7, alpha=0.6, label="one seed (colour of the panel)"),
        plt.Line2D([], [], color="gray", lw=2.4, label="median across seeds"),
        plt.Line2D([], [], color="gray", lw=0.8, label="true weight (1.0)"),
        plt.Line2D([], [], color="gray", lw=0.8, ls=":", label=f"{threshold:g} x true weight (half life)"),
    ]
    fig.suptitle(f"No prevention: share relative to the true weight ({setting(runs)})")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_c(runs, out):
    """Wasserstein-2 distance to the real test set, mean ± std across seeds, with both noise floors."""
    gens = runs[0]["metrics"]["generation"]
    stack = np.array([r["metrics"]["wasserstein2"] for r in runs])
    m, s = stack.mean(axis=0), stack.std(axis=0)
    floor_train = np.mean([float(r["samples"]["noise_floor_train"]) for r in runs])
    floor_fresh = np.mean([float(r["samples"]["noise_floor_fresh"]) for r in runs])
    n_train = len(runs[0]["samples"]["x_gen0"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(gens, m, color="#1f77b4", lw=1.6, label="model samples vs real test set (mean ± std)")
    ax.fill_between(gens, m - s, m + s, color="#1f77b4", alpha=0.2, lw=0)
    ax.axhline(
        floor_fresh, color="black", ls="--", lw=1, label=f"noise floor: 2000 fresh real vs test ({floor_fresh:.3f})"
    )
    ax.axhline(
        floor_train, color="gray", ls="--", lw=1, label=f"noise floor: {n_train} real train vs test ({floor_train:.3f})"
    )
    ax.set_xlabel("generation")
    ax.set_ylabel("Wasserstein-2 distance")
    ax.set_ylim(bottom=0)
    ax.set_xlim(gens[0], gens[-1])
    ax.set_title(f"No prevention: distance to real data ({setting(runs)})")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_d(runs, config, out, threshold):
    """Fraction of seeds in which each cluster is not yet extinct, per generation (step plot)."""
    gens = runs[0]["metrics"]["generation"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    never_extinct = []
    for k in range(config.n_components):
        ext = [extinction(r["metrics"][f"share_{k}"], threshold) for r in runs]
        alive = np.array([[e is None or g < e for g in gens] for e in ext]).mean(axis=0)
        if np.all(alive == 1):
            never_extinct.append(k)
        kind = "rare" if k in config.rare_idx else "typical"
        ax.step(
            gens,
            alive,
            where="post",
            color=COLORS[k % len(COLORS)],
            lw=1.8,
            ls="-" if k in config.rare_idx else "--",
            label=f"cluster {k} ({kind}, w={config.weights[k]:.3g})",
        )
    ax.set_xlabel("generation")
    ax.set_ylabel("fraction of seeds not yet extinct")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(gens[0], gens[-1])
    ax.set_title(f"No prevention: cluster survival, extinct = share < {threshold:g} ({setting(runs)})")
    note = None
    if len(never_extinct) > 1:
        typ = [k for k in never_extinct if k not in config.rare_idx]
        names = ", ".join(str(k) for k in never_extinct)
        what = "typical clusters" if len(typ) == len(never_extinct) else "clusters"
        note = f"{what} {names} never go extinct:\ntheir lines overlap at 1.0"
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        title=note,
        title_fontsize=8.5,
        alignment="left",
    )
    ax.grid(alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def summarise(values, G):
    """Summary rows for a list of first-passage generations (None = censored)."""
    hit = [h for h in values if h is not None]
    censored = len(values) - len(hit)
    med = np.median([np.inf if h is None else h for h in values])
    return {
        "median": f"> {G}" if np.isinf(med) else f"{med:g}",
        "mean (non-censored)": f"{np.mean(hit):.1f}" if hit else "-",
        "censored seeds": f"{censored}/{len(values)}",
    }


def first_passage_table(runs, columns, fn, out, title):
    """Per-seed first-passage generations for each column plus summary rows; print and save as CSV.

    columns: list of (metrics column, true weight or None, CSV name); fn(values) -> generation or None,
    where values are divided by the true weight when one is given.
    """
    G = int(runs[0]["metrics"]["generation"][-1])
    fmt = lambda h: f"> {G}" if h is None else str(h)  # noqa: E731
    table, values = [], {name: [] for _, _, name in columns}
    for r in runs:
        row = {"seed": r["seed"]}
        for col, weight, name in columns:
            v = r["metrics"][col]
            h = fn(v / weight if weight else v)
            values[name].append(h)
            row[name] = fmt(h)
        table.append(row)
    summaries = {name: summarise(values[name], G) for _, _, name in columns}
    for stat in ("median", "mean (non-censored)", "censored seeds"):
        table.append({"seed": stat, **{name: summaries[name][stat] for name in summaries}})

    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed"] + [name for _, _, name in columns])
        writer.writeheader()
        writer.writerows(table)

    widths = {k: max(len(k), *(len(str(row[k])) for row in table)) for k in table[0]}
    print(title)
    print("  ".join(k.ljust(widths[k]) for k in widths))
    for row in table:
        print("  ".join(str(row[k]).ljust(widths[k]) for k in widths))


def main():
    """Command line: Experiment 1 figures and the half-life and extinction tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results_final" / "no_prevention")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures_final" / "no_prevention")
    parser.add_argument(
        "--half-life-threshold",
        type=float,
        default=HALF_LIFE_THRESHOLD,
        help="half life: first generation with share / true weight <= this",
    )
    parser.add_argument(
        "--extinction-threshold",
        type=float,
        default=EXTINCTION_THRESHOLD,
        help="extinction: first generation with share < this",
    )
    args = parser.parse_args()

    runs = load_runs(args.results)
    config = GMMConfig.from_dict(runs[0]["samples"])
    args.figures.mkdir(parents=True, exist_ok=True)
    hl, ex = args.half_life_threshold, args.extinction_threshold

    outputs = {
        "fig_a_scatter.png": lambda p: figure_a(runs[0], config, len(runs), p),
        "fig_b_shares.png": lambda p: figure_b(runs, config, p, hl),
        "fig_c_wasserstein.png": lambda p: figure_c(runs, p),
        "fig_d_survival.png": lambda p: figure_d(runs, config, p, ex),
    }
    for name, make in outputs.items():
        make(args.figures / name)
        print(f"Saved {args.figures / name}")

    rare_cols = [(f"share_{k}", config.weights[k], f"cluster{k}_w{config.weights[k]:.3g}") for k in config.rare_idx]
    hl_cols = rare_cols + [("rare_share", config.weights[list(config.rare_idx)].sum(), "rare_combined")]
    first_passage_table(
        runs,
        hl_cols,
        lambda v: half_life(v, hl),
        args.results / "half_life.csv",
        f"Half life (first generation with share / true weight <= {hl:g}):",
    )
    print(f"Saved {args.results / 'half_life.csv'}\n")
    all_cols = [(f"share_{k}", None, f"cluster{k}_w{config.weights[k]:.3g}") for k in range(config.n_components)]
    first_passage_table(
        runs,
        all_cols,
        lambda v: extinction(v, ex),
        args.results / "extinction.csv",
        f"Extinction (first generation with share < {ex:g}):",
    )
    print(f"Saved {args.results / 'extinction.csv'}")


if __name__ == "__main__":
    main()
