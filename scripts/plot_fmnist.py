"""Figures and summary table of the Fashion-MNIST testbed (Experiment 7: baselines).

Usage (from the repository root):
    python3 scripts/plot_fmnist.py
    python3 scripts/plot_fmnist.py --experiment verification   # strategy 3, see scripts/plot_fmnist_verification.py
    python3 scripts/plot_fmnist.py --results results/fmnist --figures figures/fmnist

Reads results/fmnist/<condition>/seed{N}/{metrics.csv, run_info.json, samples.npz} (run_fmnist.py) and the classifier
info (results/fmnist/classifier/classifier.json, for the perfect model reference). Writes, at 300 dpi, to figures/fmnist/:
  fig_a_samples.png            sample grids at generations 0, 5, 10, 20 for seed 0, one row per condition,
  fig_b_shares.png             share / true weight per rare class and for the typical classes combined, one thin line
                               per seed, median in bold, perfect model reference dashed,
  fig_c_survival.png           fraction of seeds in which each rare class is not yet extinct (share >= 0.001),
  fig_d_fid.png                FID on classifier features, median and min-max range across seeds, both noise floors,
  fig_e_density_coverage.png   density and coverage, median and min-max range, fresh-real noise floor,
  fig_f_rare_grids.png         evaluation images the classifier assigns to each rare class, generations 0, 10, 20, seed 0,
  fig_g_shares_rel_gen0.png    as fig_b, but each share divided by the same class's share at generation 0 of the same
                               run (separates the loss caused by recursion from the VAE's distortion at generation 0),
  fig_h_confidence.png         mean classifier confidence, median and range, with the value of real images.
Summary table (printed and saved to results/fmnist/summary.csv), per condition and rare class (and the typical classes
combined, share = typical_share / summed typical weights), for the baselines AND
every strategy condition in STRATEGY_CONDITIONS that has results (the figures above show the baselines only; each
strategy has its own figure script, e.g. scripts/plot_fmnist_provenance.py): half life (first generation with share /
true weight <= 0.5), extinction (first generation with share < 0.001, fewer than 10 of 10,000 images), seeds never
extinct, time extinct (share of generations 1..G below 0.001), late share (per seed the mean share / true weight over
generations 11-20, i.e. G // 2 + 1 .. G, then the median over seeds), log deviation (per seed the median over the same
generations of |log(share / true weight)|, share / true weight floored at 0.001, then the median over seeds; 0 =
exact), final FID, coverage and density (median over seeds), real images (median over seeds): in training sets
(real_samples_used, new_real_used, reused_real_used), all fresh pool draws (fresh_drawn: equals new_real_used for the
baselines; for provenance filtering every web pool image, including those removed), draws with replacement
(fresh_with_replacement, i.e. repeated pool images) and real images reserved for a detector (detector_real), and
half life and late share relative to generation 0 (share / share at generation 0 of the same run).
Medians over seeds, never means.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.plot_no_prevention import (  # noqa: E402
    EXTINCTION_THRESHOLD,
    HALF_LIFE_THRESHOLD,
    extinction,
    half_life,
    summarise,
)
from src.fmnist_data import CLASS_NAMES, FMNISTConfig  # noqa: E402

RESULTS = ROOT / "results" / "fmnist"
FIGURES = ROOT / "figures" / "fmnist"
# (folder name, legend label, colour, line style). Colours: categorical slots 1 and 2 of the dataviz default palette.
CONDITIONS = [
    ("no_prevention", "no prevention", "#eb6834", "-"),
    ("fresh_real", "fresh real data", "#2a78d6", "-"),
]
# Strategy conditions: in the summary table, not in the baseline figures. Colours: categorical slots 3 and 4, then
# a darker step of slot 7 (violet) for retrieval anchoring.
STRATEGY_CONDITIONS = [
    ("provenance_trained_r0.5", "provenance filter (trained detector)", "#1baf7a", "-"),
    ("quality_conf_keep0.5", "quality filter (confidence, keep 50%)", "#eda100", "-"),
    # retrieval figures show no provenance condition, so aqua is reused for direct reuse (dashed as a second cue);
    # violet and aqua pass the colour-blind check against slots 1 and 2 (worst simulated Delta E 9.2)
    ("retrieval_uniform_m10000_frac0.25_s0.5", "retrieval anchoring (uniform, 25%, s 0.5)", "#4a3aa7", "-"),
    ("real_reuse_injection0.25", "direct reuse of generation-0 images (25%)", "#1baf7a", "--"),
]
LOG_DEV_FLOOR = 1e-3  # as scripts/plot_strategies.py: an absent class counts as 1/1000 of its true weight
GRID_GENERATIONS = (0, 5, 10, 20)
RARE_GRID_GENERATIONS = (0, 10, 20)
REF_COLOR = "#555555"


# ------------------------------------------------------------------------------------------------ image grids


def tile(images, ncol=8, pad=1):
    """(n, 28, 28) images (uint8 or float in [0, 1]) -> one 2D array with a white 1-pixel gap between images."""
    images = np.asarray(images, dtype=float).reshape(-1, 28, 28)
    if images.size and images.max() > 1.0:
        images = images / 255.0
    n = len(images)
    nrow = max(1, int(np.ceil(n / ncol)))
    out = np.ones((nrow * (28 + pad) - pad, ncol * (28 + pad) - pad))
    for i, im in enumerate(images):
        r, c = divmod(i, ncol)
        out[r * (28 + pad) : r * (28 + pad) + 28, c * (28 + pad) : c * (28 + pad) + 28] = 1.0 - im  # dark ink on white
    return out


def draw_tile(ax, images, ncol=8, title=None, empty="no images"):
    """Draw images as one grid on ax, or the text empty if there are none."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if len(images) == 0:
        ax.text(0.5, 0.5, empty, ha="center", va="center", transform=ax.transAxes, fontsize=8, color="#555555")
    else:
        ax.imshow(tile(images, ncol), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    if title:
        ax.set_title(title, fontsize=8)


def save_grid(images, out, title=None, ncol=8):
    """Save a grid of (up to) 64 images as a PNG."""
    images = np.asarray(images)[:64]
    fig, ax = plt.subplots(figsize=(ncol * 0.45 + 0.2, max(1, int(np.ceil(len(images) / ncol))) * 0.45 + 0.5))
    draw_tile(ax, images, ncol, title)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def class_images(images, labels, k, m=16):
    """The first m images labelled k."""
    return np.asarray(images)[np.flatnonzero(np.asarray(labels) == k)[:m]]


# ------------------------------------------------------------------------------------------------ loading


def load_runs(folder):
    """[{seed, metrics (dict of arrays), info (run_info.json), dir}] for every seed{N} folder, sorted by seed."""
    runs = []
    for d in sorted(folder.glob("seed*"), key=lambda p: int(p.name[4:])):
        if not (d / "metrics.csv").exists():
            continue
        with open(d / "metrics.csv") as f:
            rows = list(csv.DictReader(f))
        metrics = {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in rows[0]}
        info = json.loads((d / "run_info.json").read_text()) if (d / "run_info.json").exists() else {}
        runs.append({"seed": int(d.name[4:]), "metrics": metrics, "info": info, "dir": d})
    return runs


def stack(runs, col):
    """(seeds, generations) array of one metrics column over the runs."""
    return np.array([r["metrics"][col] for r in runs])


def load_samples(run):
    """The run's samples.npz, or None if it was not kept."""
    path = run["dir"] / "samples.npz"
    return np.load(path) if path.exists() else None


def rare_order(config):
    """Rare classes from rarest to most common (Trouser, Bag, Ankle boot)."""
    return sorted(config.rare_idx, key=lambda k: config.weights[k])


def class_title(config, k):
    """Class name with its true weight in percent, e.g. 'Trouser (1%)'."""
    return f"{CLASS_NAMES[k]} ({100 * config.weights[k]:g}%)"


def setting(conditions):
    """One-line description of n and the number of seeds, for figure titles."""
    runs = next(iter(conditions.values()))
    n = int(runs[0]["info"].get("n_samples", 10_000))
    seeds = len(runs)
    return f"n = {n:,} per generation, {seeds} seed{'s' * (seeds > 1)}"


# ------------------------------------------------------------------------------------------------ figures


def figure_samples(conditions, out, seed=0):
    """Figure: evaluation images of each condition at the saved generations (one seed)."""
    names = [c for c in conditions if any(r["seed"] == seed for r in conditions[c])]
    fig, axes = plt.subplots(
        len(names), len(GRID_GENERATIONS), figsize=(3.0 * len(GRID_GENERATIONS), 3.15 * len(names)), squeeze=False
    )
    for i, name in enumerate(names):
        run = next(r for r in conditions[name] if r["seed"] == seed)
        s = load_samples(run)
        for j, g in enumerate(GRID_GENERATIONS):
            imgs = s[f"eval_gen{g}"][:64] if s is not None and f"eval_gen{g}" in s else []
            draw_tile(axes[i, j], imgs, title=f"generation {g}" if i == 0 else None, empty="not saved")
        axes[i, 0].set_ylabel(style(name)[0], fontsize=10)
        axes[i, 0].yaxis.label.set_visible(True)
    fig.suptitle(f"Evaluation samples of the VAE (first 64 of 10,000), seed {seed}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def style(name):
    """(legend label, colour, line style) of a condition."""
    for c, label, color, ls in CONDITIONS + STRATEGY_CONDITIONS:
        if c == name:
            return label, color, ls
    return name, "#1baf7a", "-"


def figure_shares(conditions, config, reference, out, rel_gen0=False):
    """Share / true weight (rel_gen0=False, with the perfect model reference) or share / share at generation 0 of the
    same run (rel_gen0=True; 1.0 = as at generation 0)."""
    rare = rare_order(config)
    w_typ = config.weights[list(config.typical_idx)].sum()
    panels = [
        (f"share_{k}", config.weights[k], class_title(config, k), reference["share_over_weight"][k]) for k in rare
    ]
    panels.append(
        ("typical_share", w_typ, f"typical classes combined ({100 * w_typ:.0f}%)", reference["typical_share"] / w_typ)
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8), sharex=True)
    for ax, (col, w, title, ref) in zip(axes, panels):
        for name, runs in conditions.items():
            label, color, ls = style(name)
            v = stack(runs, col)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = v / v[:, :1] if rel_gen0 else v / w
            g = runs[0]["metrics"]["generation"]
            for row in v:
                ax.plot(g, row, color=color, lw=0.7, alpha=0.35)
            ax.plot(g, np.median(v, axis=0), color=color, lw=2.2, ls=ls, label=f"{label} (median)")
        if not rel_gen0:
            ax.axhline(ref, color=REF_COLOR, lw=1.2, ls="--", label=f"perfect model reference ({ref:.2f})")
        ax.axhline(1.0, color="#bbbbbb", lw=0.8, ls=":")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("generation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    axes[0].set_ylabel("share / share at generation 0" if rel_gen0 else "share / true weight")
    what = "the share at generation 0 of the same run" if rel_gen0 else "the true weight"
    fig.suptitle(
        f"Share of each rare class and of the typical classes, divided by {what} "
        f"(thin: one line per seed; bold: median; {setting(conditions)})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_survival(conditions, config, out, ex=EXTINCTION_THRESHOLD):
    """Figure: fraction of seeds in which each rare class is not yet extinct, per generation."""
    rare = rare_order(config)
    fig, axes = plt.subplots(1, len(rare), figsize=(4.2 * len(rare), 3.4), sharey=True)
    for ax, k in zip(axes, rare):
        for name, runs in conditions.items():
            label, color, ls = style(name)
            G = int(runs[0]["metrics"]["generation"][-1])
            first = [extinction(r["metrics"][f"share_{k}"], ex) for r in runs]
            alive = [np.mean([f is None or f > g for f in first]) for g in range(G + 1)]
            ax.step(range(G + 1), alive, where="post", color=color, ls=ls, lw=2, label=label)
        ax.set_title(class_title(config, k), fontsize=10)
        ax.set_xlabel("generation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("fraction of seeds not yet extinct")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(
        f"Survival of the rare classes (extinct: share < {ex:g}, fewer than 10 of 10,000 images; "
        f"{setting(conditions)})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def band(ax, runs, col, color, ls, label):
    """Plot the median over seeds of a column with its min-max range as a shaded band."""
    g = runs[0]["metrics"]["generation"]
    v = stack(runs, col)
    ax.fill_between(g, v.min(0), v.max(0), color=color, alpha=0.18, lw=0)
    ax.plot(g, np.median(v, 0), color=color, ls=ls, lw=2, label=f"{label} (median, range across seeds)")


def floor_value(conditions, key):
    """Median noise floor of a metric over all runs, or None if no run has one."""
    vals = [r["info"]["noise_floors"][key] for runs in conditions.values() for r in runs if "noise_floors" in r["info"]]
    return float(np.median(vals)) if vals else None


def figure_fid(conditions, out):
    """Figure: FID over generations per condition, with the noise floor."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, runs in conditions.items():
        label, color, ls = style(name)
        band(ax, runs, "fid", color, ls, label)
    for key, ls, text in (
        ("fresh_fid", "--", "noise floor: 10,000 fresh real images"),
        ("train_fid", ":", "noise floor: generation-0 training set"),
    ):
        v = floor_value(conditions, key)
        if v is not None:
            ax.axhline(v, color=REF_COLOR, ls=ls, lw=1.2, label=f"{text} ({v:.2f})")
    ax.set_xlabel("generation")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("FID on classifier features (lower = closer to real)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(
        f"FID between 10,000 evaluation images and the held-out test set\n({setting(conditions)})", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_density_coverage(conditions, out):
    """Figure: density and coverage over generations per condition, with the noise floors."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, what in (
        (axes[0], "density", "density (about 1 for real data; > 1: samples crowd into dense regions)"),
        (axes[1], "coverage", "coverage (share of real images with a sample nearby)"),
    ):
        for name, runs in conditions.items():
            band(ax, runs, col, style(name)[1], style(name)[2], style(name)[0])
        v = floor_value(conditions, f"fresh_{col}")
        if v is not None:
            ax.axhline(v, color=REF_COLOR, ls="--", lw=1.2, label=f"fresh real images ({v:.2f})")
        ax.set_xlabel("generation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(col)
        ax.set_title(what, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(f"Density and coverage on classifier features, k = 5 ({setting(conditions)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_confidence(conditions, out):
    """Figure: mean classifier confidence over generations, with the real-image level."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, runs in conditions.items():
        label, color, ls = style(name)
        band(ax, runs, "mean_confidence", color, ls, label)
    v = floor_value(conditions, "fresh_mean_confidence")
    if v is not None:
        ax.axhline(v, color=REF_COLOR, ls="--", lw=1.2, label=f"10,000 fresh real images ({v:.3f})")
    ax.set_xlabel("generation")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("mean highest class probability")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title(f"Mean classifier confidence of the evaluation images\n({setting(conditions)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_rare_grids(conditions, config, out, seed=0, m=16, label=None):
    """label: short column title instead of the condition's legend label (for long labels); a string, or a dict
    {condition: title}."""
    rare = rare_order(config)
    names = [c for c in conditions if any(r["seed"] == seed for r in conditions[c])]
    cols = [(name, g) for name in names for g in RARE_GRID_GENERATIONS]
    fig, axes = plt.subplots(len(rare), len(cols), figsize=(1.95 * len(cols), 2.2 * len(rare)), squeeze=False)
    for j, (name, g) in enumerate(cols):
        run = next(r for r in conditions[name] if r["seed"] == seed)
        s = load_samples(run)
        for i, k in enumerate(rare):
            if s is None or f"eval_gen{g}" not in s:
                draw_tile(axes[i, j], [], 4, empty="not saved")
                continue
            imgs = class_images(s[f"eval_gen{g}"], s[f"eval_labels_gen{g}"], k, m)
            n_k = int(np.sum(s[f"eval_labels_gen{g}"] == k))
            head = (label.get(name) if isinstance(label, dict) else label) or style(name)[0]
            draw_tile(
                axes[i, j],
                imgs,
                4,
                title=f"{head}, gen {g}\n{n_k} of 10,000" if i == 0 else f"{n_k} of 10,000",
                empty="none",
            )
        for i, k in enumerate(rare):
            axes[i, 0].set_ylabel(class_title(config, k), fontsize=9)
    fig.suptitle(f"Evaluation images the classifier assigns to each rare class (first {m}), seed {seed}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ summary


def censored_cell(s):
    """'median (mean of non-censored; censored seeds)' from a summarise() dict."""
    return f"{s['median']} ({s['mean (non-censored)']}; {s['censored seeds']})"


def class_summary(share, w, hl=HALF_LIFE_THRESHOLD, ex=EXTINCTION_THRESHOLD, divide_after_mean=False):
    """Per-class summary over seeds, shared by the Fashion-MNIST summary tables.

    share: (seeds, generations 0..G) array of one class's share (or typical_share); w: its true weight.
    Returns the formatted cells half_life, extinction, never_extinct, time_extinct, late_share, late_share_rel_gen0
    and log_deviation (late = generations G // 2 + 1 .. G; medians over seeds), plus rel (share / generation-0 share).
    divide_after_mean: late share as mean(share) / w (summary.csv) instead of mean(share / w) (injection and
    verification summaries). Equal in exact arithmetic, but the two can round differently in the last digit (fresh
    real data, Bag: 1.59 vs 1.58), so each table keeps the order it was written with.
    """
    G = share.shape[1] - 1
    late_from = G // 2 + 1
    v = share / w
    firsts = [extinction(r, ex) for r in share]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = share / share[:, :1]
    log_dev = np.median(np.abs(np.log(np.maximum(v[:, late_from:], LOG_DEV_FLOOR))), axis=1)
    late = share[:, late_from:].mean(axis=1) / w if divide_after_mean else v[:, late_from:].mean(axis=1)
    return {
        "half_life": censored_cell(summarise([half_life(r, hl) for r in v], G)),
        "extinction": censored_cell(summarise(firsts, G)),
        "never_extinct": f"{sum(f is None for f in firsts)}/{len(share)}",
        "time_extinct": f"{np.mean(share[:, 1:] < ex):.2f}",
        "late_share": f"{np.median(late):.2f}",
        "late_share_rel_gen0": f"{np.median(rel[:, late_from:].mean(axis=1)):.2f}",
        "log_deviation": f"{np.median(log_dev):.2f}",
        "rel": rel,
    }


def summary_table(conditions, config, out, hl=HALF_LIFE_THRESHOLD, ex=EXTINCTION_THRESHOLD):
    """Write results/fmnist/summary.csv: per condition and class, survival, late share, quality and real data."""
    rows = []
    for name, runs in conditions.items():
        G = int(runs[0]["metrics"]["generation"][-1])
        late_from = G // 2 + 1
        final = {c: np.median(stack(runs, c)[:, -1]) for c in ("fid", "coverage", "density")}
        real = {
            c: np.median(stack(runs, c)[:, -1])
            for c in ("real_samples_used", "new_real_used", "reused_real_used", "fresh_with_replacement")
        }
        # Fresh pool draws: the strategy logs them (fresh_drawn, row g = after building generation g's set); the
        # baselines put every fresh draw into a training set, so for them it equals new_real_used.
        real["fresh_drawn"] = (
            np.median(stack(runs, "fresh_drawn")[:, -1])
            if "fresh_drawn" in runs[0]["metrics"]
            else real["new_real_used"]
        )
        real["detector_real"] = (
            np.median(stack(runs, "detector_real_used")[:, -1]) if "detector_real_used" in runs[0]["metrics"] else 0
        )
        # rare classes, then the typical classes combined (typical_share / summed typical weights, as in the
        # injection and verification summaries)
        for k in rare_order(config) + ["typical"]:
            col = "typical_share" if k == "typical" else f"share_{k}"
            w = config.weights[list(config.typical_idx)].sum() if k == "typical" else config.weights[k]
            s = class_summary(stack(runs, col), w, hl, ex, divide_after_mean=True)
            hls_rel = summarise([half_life(r, hl) for r in s["rel"]], G)
            rows.append(
                {
                    "condition": name,
                    "class": k,
                    "name": "typical combined" if k == "typical" else CLASS_NAMES[k],
                    "true_weight": f"{w:g}",
                    "seeds": len(runs),
                    "half_life": s["half_life"],
                    "extinction": s["extinction"],
                    "never_extinct": s["never_extinct"],
                    "time_extinct": s["time_extinct"],
                    f"late_share_gen{late_from}_{G}": s["late_share"],
                    f"log_deviation_gen{late_from}_{G}": s["log_deviation"],
                    f"late_share_rel_gen0_gen{late_from}_{G}": s["late_share_rel_gen0"],
                    "half_life_rel_gen0": censored_cell(hls_rel),
                    "final_fid": f"{final['fid']:.2f}",
                    "final_coverage": f"{final['coverage']:.3f}",
                    "final_density": f"{final['density']:.3f}",
                    "real_samples_used": f"{real['real_samples_used']:.0f}",
                    "new_real_used": f"{real['new_real_used']:.0f}",
                    "reused_real_used": f"{real['reused_real_used']:.0f}",
                    "fresh_with_replacement": f"{real['fresh_with_replacement']:.0f}",
                    "fresh_drawn": f"{real['fresh_drawn']:.0f}",
                    "detector_real": f"{real['detector_real']:.0f}",
                }
            )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Summary: half life and extinction as median (mean of non-censored; censored seeds); half life: share / true "
        f"weight <= {hl:g}; extinction: share < {ex:g}; late share: mean share / true weight over generations "
        f"{late_from}-{G} per seed, median over seeds; final FID, coverage, density: median over seeds at generation "
        f"{G}; real samples: median over seeds"
    )
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    print("  ".join(k.ljust(widths[k]) for k in widths))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in widths))


def main():
    """Command line: baseline figures and the summary table (or the verification figures)."""
    if "--experiment" in sys.argv:
        i = sys.argv.index("--experiment")
        experiment = sys.argv[i + 1] if i + 1 < len(sys.argv) else ""
        rest = sys.argv[1:i] + sys.argv[i + 2 :]
        if experiment == "verification":  # multi-agent verification (strategy 3): its own figures and tables
            from scripts.plot_fmnist_verification import main as verification_main

            return verification_main(rest)
        if experiment != "baselines":
            raise SystemExit(f"--experiment must be baselines or verification, got {experiment!r}")
        sys.argv = [sys.argv[0], *rest]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--experiment",
        choices=("baselines", "verification"),
        default="baselines",
        help="baselines (default) or verification (scripts/plot_fmnist_verification.py)",
    )
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--classifier", type=Path, default=RESULTS / "classifier")
    args = parser.parse_args()
    conditions, everything = {}, {}
    for name, *_ in CONDITIONS + STRATEGY_CONDITIONS:
        runs = load_runs(args.results / name)
        if runs:
            everything[name] = runs
            if name in dict((c[0], c) for c in CONDITIONS):
                conditions[name] = runs
    if not conditions:
        raise SystemExit(f"no runs in {args.results}")
    first = next(iter(conditions.values()))[0]
    config = FMNISTConfig.from_dict(first["info"]["config"])
    clf = json.loads((args.classifier / "classifier.json").read_text())
    reference = {
        "share_over_weight": np.asarray(clf["reference_share_over_weight"]),
        "typical_share": clf["reference_typical_share"],
    }
    args.figures.mkdir(parents=True, exist_ok=True)
    figure_samples(conditions, args.figures / "fig_a_samples.png")
    figure_shares(conditions, config, reference, args.figures / "fig_b_shares.png")
    figure_survival(conditions, config, args.figures / "fig_c_survival.png")
    figure_fid(conditions, args.figures / "fig_d_fid.png")
    figure_density_coverage(conditions, args.figures / "fig_e_density_coverage.png")
    figure_rare_grids(conditions, config, args.figures / "fig_f_rare_grids.png")
    figure_shares(conditions, config, reference, args.figures / "fig_g_shares_rel_gen0.png", rel_gen0=True)
    figure_confidence(conditions, args.figures / "fig_h_confidence.png")
    summary_table(everything, config, args.results / "summary.csv")
    print(f"Saved figures to {args.figures}")


if __name__ == "__main__":
    main()
