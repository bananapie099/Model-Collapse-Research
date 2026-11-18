"""Figures and summary of provenance filtering with a trained detector on Fashion-MNIST (Experiment 7).

Usage (from the repository root):
    python3 scripts/plot_fmnist_provenance.py
    python3 scripts/plot_fmnist_provenance.py --condition provenance_trained_r0.5 --figures figures/fmnist/provenance

Reads results/fmnist/{no_prevention, fresh_real, <condition>}/seed{N}/ (run_fmnist.py) and writes, at 300 dpi, to
figures/fmnist/provenance/:
  fig_a_shares.png         share / true weight per rare class and for the typical classes, per seed and median, with
                           the perfect model reference, compared with no prevention and fresh real data,
  fig_b_survival.png       fraction of seeds in which each rare class is not yet extinct (share >= 0.001),
  fig_c_detector.png       detector accuracy on the web pool (all, real kept, synthetic removed) and the share of
                           real pool images kept per class (true labels), median over seeds,
  fig_d_train_real_share.png  share of real images in the training set and the number of top-up images, per seed,
  fig_e_fid_coverage.png   FID and coverage, median and range over seeds, with the noise floors,
  fig_f_samples.png        64 evaluation images at generations 0, 10, 20 for each seed with saved samples (seed 0 first),
  fig_g_rare_grids.png     evaluation images the classifier assigns to each rare class at generations 0, 10, 20, seed 0.
Also writes results/fmnist/<condition>/detector_summary.csv (per generation, median over seeds and min-max: detector
accuracy, train_real_share, topped_up, retain_real_k, removed_synthetic_k) and updates results/fmnist/summary.csv
with every condition (scripts/plot_fmnist.summary_table: the baselines plus this condition).
Rare shares are medians over seeds, never means.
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
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.plot_fmnist import (  # noqa: E402
    CONDITIONS,
    REF_COLOR,
    STRATEGY_CONDITIONS,
    band,
    class_title,
    draw_tile,
    figure_rare_grids,
    figure_shares,
    figure_survival,
    floor_value,
    load_runs,
    load_samples,
    rare_order,
    setting,
    stack,
    style,
    summary_table,
)
from src.fmnist_data import FMNISTConfig  # noqa: E402

RESULTS = ROOT / "results" / "fmnist"
FIGURES = ROOT / "figures" / "fmnist" / "provenance"
CONDITION = "provenance_trained_r0.5"
SAMPLE_GENERATIONS = (0, 10, 20)
# Rare classes: categorical slots 1, 2, 4 (blue, orange, yellow); typical classes grey. The condition colours of the
# other figures are not used here (this figure shows classes, not conditions).
CLASS_COLORS = {1: "#2a78d6", 8: "#eb6834", 9: "#eda100"}
TYPICAL_COLOR = "#9a9a9a"
ACC_STYLES = (
    ("det_acc", "all pool images", "#1baf7a", "-"),
    ("det_acc_real", "real images labelled real", "#2a78d6", "-"),
    ("det_acc_synthetic", "VAE images labelled synthetic", "#eb6834", "-"),
)


def rows_from(runs):
    """Generations 1..G (row g describes how generation g's training set was built; row 0 is NaN)."""
    return runs[0]["metrics"]["generation"][1:]


def figure_detector(runs, config, out):
    """Figure: detector accuracy over generations and per-class retention of real images."""
    g = rows_from(runs)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    for col, label, color, ls in ACC_STYLES:
        v = stack(runs, col)[:, 1:]
        ax.fill_between(g, v.min(0), v.max(0), color=color, alpha=0.18, lw=0)
        ax.plot(g, np.median(v, 0), color=color, ls=ls, lw=2, label=label)
    ax.set_ylabel("share (median, range across seeds)")
    ax.set_title("Detector accuracy on the web pool (10,000 real + 10,000 VAE images)", fontsize=9)
    ax.set_ylim(0, 1.02)
    ax = axes[1]
    for k in config.typical_idx:
        ax.plot(g, np.median(stack(runs, f"retain_real_{k}")[:, 1:], 0), color=TYPICAL_COLOR, lw=0.9, alpha=0.8)
    ax.plot([], [], color=TYPICAL_COLOR, lw=0.9, label="typical classes (one line each)")
    for k in rare_order(config):
        v = stack(runs, f"retain_real_{k}")[:, 1:]
        ax.fill_between(g, v.min(0), v.max(0), color=CLASS_COLORS[k], alpha=0.15, lw=0)
        ax.plot(g, np.median(v, 0), color=CLASS_COLORS[k], lw=2, label=class_title(config, k))
    ax.set_ylabel("share of real pool images labelled real")
    ax.set_title("Real images kept per true class (median; bands: seed range, rare classes)", fontsize=9)
    ax.set_ylim(0, 1.02)
    for ax in axes:
        ax.set_xlabel("generation whose training set is built")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(f"Trained detector, P(real) > 0.5 ({setting({CONDITION: runs})})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_train_real_share(runs, out):
    """Figure: share of real images in the training sets and top-up images per generation."""
    g = rows_from(runs)
    color = style(CONDITION)[1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, ylabel, title in (
        (
            axes[0],
            "train_real_share",
            "share of real images in the training set",
            "Real share of the next training set (10,000 images)",
        ),
        (axes[1], "topped_up", "images", "Top-up images (pool images labelled synthetic added to reach 10,000)"),
    ):
        v = stack(runs, col)[:, 1:]
        for r, row in zip(runs, v):
            ax.plot(g, row, color=color, lw=0.7, alpha=0.4)
        ax.plot(g, np.median(v, 0), color=color, lw=2.2, label="median over seeds (thin: one line per seed)")
        if col == "topped_up":
            syn = np.median(stack(runs, "topped_up_synthetic")[:, 1:], 0)
            ax.plot(g, syn, color=REF_COLOR, lw=1.4, ls="--", label="of which VAE images (median)")
        ax.set_xlabel("generation whose training set is built")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1.02 if col == "train_real_share" else None)
        if col == "topped_up":
            ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False, loc="lower left" if col == "train_real_share" else "upper center")
    fig.suptitle(f"Provenance filter with a trained detector ({setting({CONDITION: runs})})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_fid_coverage(conditions, out, coverage_legend=None):
    """coverage_legend: optional legend keyword arguments for the coverage panel (default: lower left)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, col, ylabel in (
        (axes[0], "fid", "FID on classifier features (lower = closer to real)"),
        (axes[1], "coverage", "coverage (real images with a sample nearby)"),
    ):
        for name, runs in conditions.items():
            label, color, ls = style(name)
            band(ax, runs, col, color, ls, label)
        floors = (
            (f"fresh_{col}", "--", "noise floor: 10,000 fresh real images"),
            (f"train_{col}", ":", "noise floor: generation-0 training set"),
        )
        for key, ls, text in floors:
            v = floor_value(conditions, key)
            if v is not None:
                ax.axhline(v, color=REF_COLOR, ls=ls, lw=1.2, label=f"{text} ({v:.2f})")
        ax.set_xlabel("generation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0, top=1.02 if col == "coverage" else None)
        ax.grid(alpha=0.25)
        if col == "coverage" and coverage_legend:
            ax.legend(fontsize=7, frameon=False, **coverage_legend)
        else:
            ax.legend(fontsize=7, frameon=False, loc="center left" if col == "fid" else "lower left")
    fig.suptitle(
        f"FID and coverage of 10,000 evaluation images vs the held-out test set ({setting(conditions)})", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_samples(
    runs,
    out,
    generations=SAMPLE_GENERATIONS,
    title="Provenance filter (trained detector): evaluation images (first 64 of 10,000)",
):
    """Figure: evaluation images of the condition at the given generations, one row per seed."""
    runs = [r for r in runs if load_samples(r) is not None]
    if not runs:
        return
    fig, axes = plt.subplots(
        len(runs), len(generations), figsize=(3.0 * len(generations), 3.15 * len(runs)), squeeze=False
    )
    for i, run in enumerate(runs):
        s = load_samples(run)
        for j, g in enumerate(generations):
            imgs = s[f"eval_gen{g}"][:64] if f"eval_gen{g}" in s else []
            draw_tile(axes[i, j], imgs, title=f"generation {g}" if i == 0 else None, empty="not saved")
        axes[i, 0].set_ylabel(f"seed {run['seed']}", fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def detector_summary(runs, config, out):
    """Write detector_summary.csv: per generation, median [min, max] over seeds of the detector columns."""
    cols = [
        "det_acc",
        "det_acc_real",
        "det_acc_synthetic",
        "train_real_share",
        "survivors",
        "topped_up",
        "topped_up_synthetic",
        *[f"retain_real_{k}" for k in range(config.n_components)],
        *[f"removed_synthetic_{k}" for k in range(config.n_components)],
        "removed_synthetic_off",
        "det_train_time_s",
        "strategy_time_s",
        "train_time_s",
    ]
    cols = [c for c in cols if c in runs[0]["metrics"]]
    rows = []
    for i, g in enumerate(runs[0]["metrics"]["generation"]):
        if i == 0:
            continue
        row = {"generation": int(g)}
        for c in cols:
            v = stack(runs, c)[:, i]
            row[c] = f"{np.nanmedian(v):.4g} [{np.nanmin(v):.4g}, {np.nanmax(v):.4g}]"
        rows.append(row)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Detector summary (median [min, max] over seeds) -> {out}")
    for c in ("det_acc_real", "det_acc_synthetic", "train_real_share", "topped_up"):
        if c in cols:
            v = stack(runs, c)[:, 1:]
            print(f"  {c:20s} all generations: median {np.median(v):.4f}, min {v.min():.4f}, max {v.max():.4f}")


def main():
    """Command line: provenance figures, detector summary and the shared summary.csv."""
    global CONDITION
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--condition", default=CONDITION)
    parser.add_argument("--classifier", type=Path, default=RESULTS / "classifier")
    parser.add_argument("--no-summary", action="store_true", help="do not rewrite results/fmnist/summary.csv")
    args = parser.parse_args()
    CONDITION = args.condition
    runs = load_runs(args.results / CONDITION)
    if not runs:
        raise SystemExit(f"no runs in {args.results / CONDITION}")
    conditions = {name: r for name, *_ in CONDITIONS if (r := load_runs(args.results / name))}
    conditions[CONDITION] = runs
    config = FMNISTConfig.from_dict(runs[0]["info"]["config"])
    clf = json.loads((args.classifier / "classifier.json").read_text())
    reference = {
        "share_over_weight": np.asarray(clf["reference_share_over_weight"]),
        "typical_share": clf["reference_typical_share"],
    }
    args.figures.mkdir(parents=True, exist_ok=True)
    figure_shares(conditions, config, reference, args.figures / "fig_a_shares.png")
    figure_survival(conditions, config, args.figures / "fig_b_survival.png")
    figure_detector(runs, config, args.figures / "fig_c_detector.png")
    figure_train_real_share(runs, args.figures / "fig_d_train_real_share.png")
    figure_fid_coverage(conditions, args.figures / "fig_e_fid_coverage.png")
    figure_samples(runs, args.figures / "fig_f_samples.png")
    if load_samples(runs[0]) is not None:
        figure_rare_grids({CONDITION: runs}, config, args.figures / "fig_g_rare_grids.png", seed=runs[0]["seed"])
    detector_summary(runs, config, args.results / CONDITION / "detector_summary.csv")
    if not args.no_summary:
        everything = {name: r for name, *_ in CONDITIONS + STRATEGY_CONDITIONS if (r := load_runs(args.results / name))}
        summary_table(everything, config, args.results / "summary.csv")
    print(f"Saved figures to {args.figures}")


if __name__ == "__main__":
    main()
