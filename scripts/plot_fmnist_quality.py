"""Figures and summary of quality filtering with a classifier confidence score on Fashion-MNIST (Experiment 7).

Usage (from the repository root):
    python3 scripts/plot_fmnist_quality.py
    python3 scripts/plot_fmnist_quality.py --condition quality_conf_keep0.5 --figures figures/fmnist/quality

Reads results/fmnist/{no_prevention, fresh_real, <condition>}/seed{N}/ (run_fmnist.py) and writes, at 300 dpi, to
figures/fmnist/quality/:
  fig_a_shares.png      share / true weight per rare class and for the typical classes, per seed and median, with the
                        perfect model reference, compared with no prevention and fresh real data,
  fig_b_survival.png    fraction of seeds in which each rare class is not yet extinct (share >= 0.001),
  fig_c_kept.png        share of the candidates of each class that the filter keeps (classes by the evaluation
                        classifier): at generation 1 (median, one dot per seed) and over generations (median),
  fig_d_scores.png      mean score of the kept and of the dropped candidates and the score threshold (median, range),
  fig_e_fid_coverage.png  FID and coverage, median and range over seeds, with the noise floors,
  fig_f_samples.png     64 evaluation images at generations 0, 10, 20 for each seed with saved samples,
  fig_g_rare_grids.png  evaluation images the classifier assigns to each rare class at generations 0, 10, 20, seed 0.
Also writes results/fmnist/<condition>/quality_summary.csv (per generation, median over seeds and min-max: kept_k,
candidate shares, mean scores, threshold, correlation of the scorer with the evaluation classifier, times) and updates
results/fmnist/summary.csv with every condition (scripts/plot_fmnist.summary_table). Medians over seeds, never means.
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
    class_title,
    figure_rare_grids,
    figure_shares,
    figure_survival,
    load_runs,
    load_samples,
    rare_order,
    setting,
    stack,
    summary_table,
)
from scripts.plot_fmnist_provenance import CLASS_COLORS, TYPICAL_COLOR, figure_fid_coverage, figure_samples  # noqa: E402
from src.fmnist_data import CLASS_NAMES, FMNISTConfig  # noqa: E402

RESULTS = ROOT / "results" / "fmnist"
FIGURES = ROOT / "figures" / "fmnist" / "quality"
CONDITION = "quality_conf_keep0.5"
SCORE_STYLES = (
    ("score_mean_kept", "kept candidates (mean score)", "#2a78d6", "-"),
    ("score_mean_dropped", "dropped candidates (mean score)", "#eb6834", "-"),
    ("score_threshold", "threshold (10,000th highest score)", REF_COLOR, "--"),
)


def kept_columns(config):
    """Class indices plus 'off', the keys of the kept_* and cand_share_* columns."""
    return [*range(config.n_components), "off"]


def kept_label(config, k):
    """Display label of a kept_* key, marking the rare classes."""
    return "off distribution" if k == "off" else CLASS_NAMES[k] + (" (rare)" if k in config.rare_idx else "")


def figure_kept(runs, config, out):
    """Left: kept_k at generation 1 per class, median bar and one dot per seed. Right: kept_k over generations."""
    g = runs[0]["metrics"]["generation"][1:]
    cols = kept_columns(config)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    for i, k in enumerate(cols):
        v = stack(runs, f"kept_{k}")[:, 1]
        color = CLASS_COLORS.get(k, TYPICAL_COLOR)
        ax.bar(i, np.nanmedian(v), color=color, width=0.7)
        ax.scatter(np.full(len(v), i), v, s=10, color="black", zorder=3, lw=0)
    ax.axhline(0.5, color=REF_COLOR, ls=":", lw=1.2, label="keep = 0.5 (no preference)")
    ax.set_xticks(range(len(cols)), [kept_label(config, k) for k in cols], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("share of the class's candidates kept")
    ax.set_title("Generation 1 (scores of generation 0 VAE images): median, dots = seeds", fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax = axes[1]
    ends = []
    for k in config.typical_idx:
        m = np.nanmedian(stack(runs, f"kept_{k}")[:, 1:], 0)
        ax.plot(g, m, color=TYPICAL_COLOR, lw=0.9)
        last = np.flatnonzero(np.isfinite(m))
        if len(last):
            ends.append([m[last[-1]], CLASS_NAMES[k], g[last[-1]]])
    ends.sort()
    for i in range(1, len(ends)):  # spread the end labels so they do not overlap
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.04)
    for y, name, x in ends:
        ax.annotate(
            name, (g[-1], y), xytext=(4, 0), textcoords="offset points", fontsize=6, color="#555555", va="center"
        )
    ax.plot([], [], color=TYPICAL_COLOR, lw=0.9, label="typical classes (one line each)")
    for k in rare_order(config):
        ax.plot(
            g,
            np.nanmedian(stack(runs, f"kept_{k}")[:, 1:], 0),
            color=CLASS_COLORS[k],
            lw=2,
            label=class_title(config, k),
        )
    ax.plot(
        g, np.nanmedian(stack(runs, "kept_off")[:, 1:], 0), color="black", lw=1.4, ls="--", label="off distribution"
    )
    ax.set_xlabel("generation whose training set is built")
    ax.set_ylabel("share of the class's candidates kept (median)")
    ax.set_title("Over generations (median over seeds; gaps: no candidates of the class)", fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(right=g[-1] + (g[-1] - g[0]) * 0.18)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(
        f"Candidates kept by the confidence filter, classes by the evaluation classifier "
        f"({setting({CONDITION: runs})})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_scores(runs, out):
    """Figure: mean confidence score of kept and dropped candidates per generation."""
    g = runs[0]["metrics"]["generation"][1:]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for col, label, color, ls in SCORE_STYLES:
        v = stack(runs, col)[:, 1:]
        ax.fill_between(g, v.min(0), v.max(0), color=color, alpha=0.15, lw=0)
        ax.plot(g, np.median(v, 0), color=color, ls=ls, lw=2, label=label)
    ax.set_xlabel("generation whose training set is built")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("scorer confidence (median, range across seeds)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title(f"Scores of the 20,000 candidates ({setting({CONDITION: runs})})", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def quality_summary(runs, config, out):
    """Write quality_summary.csv: per generation, median [min, max] over seeds of the filter columns."""
    cols = [
        "train_size",
        "score_threshold",
        "score_mean_kept",
        "score_mean_dropped",
        *[f"kept_{k}" for k in kept_columns(config)],
        *[f"cand_share_{k}" for k in kept_columns(config)],
        *[f"score_mean_{k}" for k in kept_columns(config)],
        "scorer_eval_corr",
        "scorer_eval_spearman",
        "scorer_eval_label_agreement",
        "eval_conf_mean_kept",
        "eval_conf_mean_dropped",
        "sample_time_s",
        "score_time_s",
        "scorer_train_time_s",
        "strategy_time_s",
        "train_time_s",
        "eval_time_s",
    ]
    cols = [c for c in cols if c in runs[0]["metrics"]]
    rows = []
    for i, g in enumerate(runs[0]["metrics"]["generation"]):
        if i == 0:
            continue
        row = {"generation": int(g)}
        for c in cols:
            v = stack(runs, c)[:, i]
            row[c] = f"{np.nanmedian(v):.4g} [{np.nanmin(v):.4g}, {np.nanmax(v):.4g}]" if np.isfinite(v).any() else ""
        rows.append(row)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Quality summary (median [min, max] over seeds) -> {out}")
    print(
        "  kept_k at generation 1 (median over seeds): "
        + ", ".join(
            f"{kept_label(config, k)} {np.nanmedian(stack(runs, f'kept_{k}')[:, 1]):.2f}" for k in kept_columns(config)
        )
    )
    for r in runs:
        sc = r["info"].get("scorer", {})
        print(
            f"  seed {r['seed']}: scorer test accuracy {sc.get('test_accuracy', np.nan):.4f}, corr with the "
            f"evaluation classifier at generation 1 {r['metrics']['scorer_eval_corr'][1]:.3f}"
        )


def main():
    """Command line: quality filtering figures, quality summary and the shared summary.csv."""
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
    figure_kept(runs, config, args.figures / "fig_c_kept.png")
    figure_scores(runs, args.figures / "fig_d_scores.png")
    figure_fid_coverage(conditions, args.figures / "fig_e_fid_coverage.png")
    figure_samples(
        runs,
        args.figures / "fig_f_samples.png",
        title="Quality filter (confidence, keep 50%): evaluation images (first 64 of 10,000)",
    )
    if load_samples(runs[0]) is not None:
        figure_rare_grids(
            {CONDITION: runs},
            config,
            args.figures / "fig_g_rare_grids.png",
            seed=runs[0]["seed"],
            label="quality filter",
        )
    quality_summary(runs, config, args.results / CONDITION / "quality_summary.csv")
    if not args.no_summary:
        everything = {name: r for name, *_ in CONDITIONS + STRATEGY_CONDITIONS if (r := load_runs(args.results / name))}
        summary_table(everything, config, args.results / "summary.csv")
    print(f"Saved figures to {args.figures}")


if __name__ == "__main__":
    main()
