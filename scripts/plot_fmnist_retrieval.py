"""Figures and summary of retrieval anchoring and its direct-reuse baseline on Fashion-MNIST (Experiment 7).

Usage (from the repository root):
    python3 scripts/plot_fmnist_retrieval.py
    python3 scripts/plot_fmnist_retrieval.py --condition retrieval_uniform_m10000_frac0.25_s0.5_pilot --no-summary

Reads results/fmnist/{no_prevention, fresh_real, <condition>, <reuse>}/seed{N}/ (run_fmnist.py; the reuse baseline is
optional) and writes, at 300 dpi, to figures/fmnist/retrieval/:
  fig_a_shares.png        share / true weight per rare class and for the typical classes, with the perfect model
                          reference: anchoring vs direct reuse vs no prevention vs fresh real data,
  fig_b_survival.png      fraction of seeds in which each rare class is not yet extinct (share >= 0.001),
  fig_c_fidelity.png      anchor fidelity per rare class over generations: share of the retrieved bank images of class k
                          whose anchored image the evaluation classifier labels k (one line per seed, median bold),
  fig_d_retrieved_anchored.png  per rare class: share among the retrieved bank images (true labels), among the anchored
                          images and in the training sets of anchoring and reuse (evaluation classifier), median,
  fig_e_fid_coverage.png  FID and coverage, median and range over seeds, with the noise floors,
  fig_f_samples.png       64 evaluation images at generations 0, 10, 20 for each seed (anchoring; fig_f_samples_reuse.png
                          for the reuse baseline),
  fig_g_pairs.png         bank images (top row) and their anchored images (bottom row) for each rare class at
                          generations 1, 10, 20, seed 0 (from seed0/anchor_pairs.npz),
  fig_h_rare_grids.png    evaluation images the classifier assigns to each rare class at generations 0, 10, 20, seed 0.
Also writes results/fmnist/<condition>/retrieval_summary.csv (per generation, median [min, max] over seeds: retrieved_k,
anchored_k, anchor_fidelity_k, train_k, n_distinct_bank, anchor time), results/fmnist/<condition>/wilcoxon.csv (late
share per rare class, anchoring vs reuse, paired by seed) and updates results/fmnist/summary.csv with every condition
(scripts/plot_fmnist.summary_table). Medians over seeds, never means.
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
    draw_tile,
    figure_rare_grids,
    figure_shares,
    figure_survival,
    load_runs,
    load_samples,
    rare_order,
    setting,
    stack,
    style,
    summary_table,
)
from scripts.plot_fmnist_provenance import figure_fid_coverage, figure_samples  # noqa: E402
from src.fmnist_data import CLASS_NAMES, FMNISTConfig  # noqa: E402

RESULTS = ROOT / "results" / "fmnist"
FIGURES = ROOT / "figures" / "fmnist" / "retrieval"
CONDITION = "retrieval_uniform_m10000_frac0.25_s0.5"
REUSE = "real_reuse_injection0.25"
PAIR_GENERATIONS = (1, 10, 20)
LATE = (11, 20)


def late_share(runs, k, late=LATE):
    """Per seed: mean share / true weight of class k over generations late[0]..late[1] (as summary_table)."""
    g = np.asarray(runs[0]["metrics"]["generation"])
    sel = (g >= late[0]) & (g <= late[1])
    return {r["seed"]: float(np.mean(np.asarray(r["metrics"][f"norm_share_{k}"])[sel])) for r in runs}


def figure_fidelity(runs, config, out):
    """Figure: anchor fidelity per rare class over generations (one line per seed, median bold)."""
    g = runs[0]["metrics"]["generation"][1:]
    rare = rare_order(config)
    fig, axes = plt.subplots(1, len(rare), figsize=(4 * len(rare), 3.8), sharey=True)
    color = style(CONDITION)[1]
    for ax, k in zip(axes, rare):
        v = stack(runs, f"anchor_fidelity_{k}")[:, 1:]
        for row in v:
            ax.plot(g, row, color=color, lw=0.7, alpha=0.35)
        ax.plot(g, np.nanmedian(v, 0), color=color, lw=2, label="median over seeds (thin: one line per seed)")
        ax.set_title(class_title(config, k), fontsize=10)
        ax.set_xlabel("generation whose training set is built")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("anchored images still labelled as\ntheir bank image's class")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(
        f"Anchor fidelity: retrieved bank images of each rare class, encoded and decoded by the current VAE "
        f"({setting({CONDITION: runs})})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_retrieved_anchored(runs, reuse, config, out):
    """Per rare class: retrieved (true labels), anchored and training-set shares (evaluation classifier), median."""
    g = runs[0]["metrics"]["generation"][1:]
    rare = rare_order(config)
    anchor_color = style(CONDITION)[1]
    fig, axes = plt.subplots(1, len(rare), figsize=(4 * len(rare), 4.2))
    for ax, k in zip(axes, rare):
        lines = [
            (runs, f"retrieved_{k}", "retrieved bank images (true labels)", REF_COLOR, ":"),
            (runs, f"anchored_{k}", "anchored images (classifier)", anchor_color, "-"),
            (runs, f"train_{k}", "training set, anchoring (classifier)", anchor_color, "--"),
        ]
        if reuse:
            lines.append((reuse, f"train_{k}", "training set, direct reuse (classifier)", style(REUSE)[1], "--"))
        for rs, col, label, color, ls in lines:
            v = stack(rs, col)[:, 1:]
            ax.fill_between(g, np.nanmin(v, 0), np.nanmax(v, 0), color=color, alpha=0.12, lw=0)
            ax.plot(g, np.nanmedian(v, 0), color=color, ls=ls, lw=1.8, label=label)
        ax.axhline(config.weights[k], color="black", lw=0.8, ls="-.", label="true weight of the class")
        ax.set_title(class_title(config, k), fontsize=10)
        ax.set_xlabel("generation whose training set is built")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("share of the images (median, range across seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, loc="lower center", ncol=len(labels))
    fig.suptitle(
        f"Rare classes among the retrieved, anchored and training images ({setting({CONDITION: runs})})", fontsize=10
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_pairs(run, config, out, generations=PAIR_GENERATIONS, m=8):
    """Bank images (top) and their anchored images (bottom) per rare class and generation, one seed."""
    path = run["dir"] / "anchor_pairs.npz"
    samples = load_samples(run)
    if not path.exists() or samples is None:
        print(f"  no anchor pairs or samples for seed {run['seed']}: {out.name} skipped")
        return
    pairs, bank = np.load(path), samples["x_gen0"]  # x_gen0 is the generation-0 set, i.e. the bank, in bank order
    rare = rare_order(config)
    fig, axes = plt.subplots(
        len(rare), len(generations), figsize=(3.6 * len(generations), 1.75 * len(rare)), squeeze=False
    )
    for j, g in enumerate(generations):
        for i, k in enumerate(rare):
            ax = axes[i, j]
            if f"bank_idx_gen{g}" not in pairs:
                draw_tile(ax, [], empty="not saved")
                continue
            sel = np.flatnonzero(pairs[f"true_label_gen{g}"] == k)[:m]
            if not len(sel):
                draw_tile(ax, [], empty="none retrieved")
                continue
            imgs = np.concatenate([bank[pairs[f"bank_idx_gen{g}"][sel]], pairs[f"anchored_gen{g}"][sel]])
            same = int(np.sum(pairs[f"anchored_label_gen{g}"][sel] == k))
            ncol = len(sel)
            draw_tile(ax, imgs, ncol, title=f"gen {g}: {same} of {ncol} still labelled {CLASS_NAMES[k]}")
    for i, k in enumerate(rare):
        axes[i, 0].set_ylabel(f"{class_title(config, k)}\ntop: bank\nbottom: anchored", fontsize=8)
    fig.suptitle(
        f"Bank images and their anchored images (encoded and decoded by the current VAE), seed {run['seed']}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def retrieval_summary(runs, out):
    """Write retrieval_summary.csv: per generation, median [min, max] over seeds of the retrieval columns."""
    cols = [
        "n_distinct_bank",
        "reused_real",
        "new_real",
        *[f"retrieved_{k}" for k in range(10)],
        *[f"anchored_{k}" for k in [*range(10), "off"]],
        *[f"anchor_fidelity_{k}" for k in range(10)],
        *[f"train_{k}" for k in [*range(10), "off"]],
        "anchor_time_s",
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
    print(f"Retrieval summary (median [min, max] over seeds) -> {out}")


def wilcoxon_table(runs, reuse, config, out):
    """Late share per rare class, anchoring vs reuse, paired by seed (two-sided Wilcoxon signed-rank test)."""
    from scipy.stats import wilcoxon

    rows = []
    for k in rare_order(config):
        a, b = late_share(runs, k), late_share(reuse, k)
        seeds = sorted(set(a) & set(b))
        x, y = np.array([a[s] for s in seeds]), np.array([b[s] for s in seeds])
        diff = x - y
        p = float(wilcoxon(x, y).pvalue) if len(seeds) and np.any(diff != 0) else np.nan
        rows.append(
            {
                "class": k,
                "name": CLASS_NAMES[k],
                "seeds": len(seeds),
                "late_share_anchoring_median": f"{np.median(x):.3f}",
                "late_share_reuse_median": f"{np.median(y):.3f}",
                "median_difference": f"{np.median(diff):.3f}",
                "anchoring_higher": int(np.sum(diff > 0)),
                "reuse_higher": int(np.sum(diff < 0)),
                "wilcoxon_p": f"{p:.4f}",
                "per_seed_anchoring": " ".join(f"{v:.3f}" for v in x),
                "per_seed_reuse": " ".join(f"{v:.3f}" for v in y),
            }
        )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Late share (generations {LATE[0]}-{LATE[1]}), anchoring vs reuse, paired by seed -> {out}")
    for r in rows:
        print(
            f"  {r['name']}: anchoring {r['late_share_anchoring_median']}, reuse {r['late_share_reuse_median']}, "
            f"median difference {r['median_difference']} (anchoring higher in {r['anchoring_higher']} of "
            f"{r['seeds']}), p = {r['wilcoxon_p']}"
        )


def main():
    """Command line: retrieval figures, retrieval summary, Wilcoxon table and the shared summary.csv."""
    global CONDITION
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--condition", default=CONDITION)
    parser.add_argument("--reuse", default=REUSE)
    parser.add_argument("--classifier", type=Path, default=RESULTS / "classifier")
    parser.add_argument("--no-summary", action="store_true", help="do not rewrite results/fmnist/summary.csv")
    args = parser.parse_args()
    if args.condition != CONDITION:  # e.g. the pilot: same style as the main condition
        STRATEGY_CONDITIONS.append((args.condition, style(CONDITION)[0] + " (pilot)", *style(CONDITION)[1:]))
        CONDITION = args.condition
    runs = load_runs(args.results / CONDITION)
    if not runs:
        raise SystemExit(f"no runs in {args.results / CONDITION}")
    reuse = load_runs(args.results / args.reuse)
    conditions = {name: r for name, *_ in CONDITIONS if (r := load_runs(args.results / name))}
    conditions[CONDITION] = runs
    if reuse:
        conditions[args.reuse] = reuse
    config = FMNISTConfig.from_dict(runs[0]["info"]["config"])
    clf = json.loads((args.classifier / "classifier.json").read_text())
    reference = {
        "share_over_weight": np.asarray(clf["reference_share_over_weight"]),
        "typical_share": clf["reference_typical_share"],
    }
    args.figures.mkdir(parents=True, exist_ok=True)
    figure_shares(conditions, config, reference, args.figures / "fig_a_shares.png")
    figure_survival(conditions, config, args.figures / "fig_b_survival.png")
    figure_fidelity(runs, config, args.figures / "fig_c_fidelity.png")
    figure_retrieved_anchored(runs, reuse, config, args.figures / "fig_d_retrieved_anchored.png")
    figure_fid_coverage(
        conditions,
        args.figures / "fig_e_fid_coverage.png",
        coverage_legend={"loc": "upper right", "bbox_to_anchor": (1, 0.93)},
    )
    figure_samples(
        runs,
        args.figures / "fig_f_samples.png",
        title="Retrieval anchoring (uniform, 25%, s 0.5): evaluation images (first 64 of 10,000)",
    )
    if reuse:
        figure_samples(
            reuse,
            args.figures / "fig_f_samples_reuse.png",
            title="Direct reuse of generation-0 images (25%): evaluation images (first 64 of 10,000)",
        )
    seed0 = min(r["seed"] for r in runs)
    figure_pairs(next(r for r in runs if r["seed"] == seed0), config, args.figures / "fig_g_pairs.png")
    grid_conditions = {CONDITION: runs, **({args.reuse: reuse} if reuse else {})}
    if load_samples(runs[0]) is not None:
        figure_rare_grids(
            grid_conditions,
            config,
            args.figures / "fig_h_rare_grids.png",
            seed=seed0,
            label={CONDITION: "anchoring", args.reuse: "reuse"},
        )
    retrieval_summary(runs, args.results / CONDITION / "retrieval_summary.csv")
    if reuse:
        wilcoxon_table(runs, reuse, config, args.results / CONDITION / "wilcoxon.csv")
    if not args.no_summary:
        everything = {name: r for name, *_ in CONDITIONS + STRATEGY_CONDITIONS if (r := load_runs(args.results / name))}
        summary_table(everything, config, args.results / "summary.csv")
    print(f"Saved figures to {args.figures}")


if __name__ == "__main__":
    main()
