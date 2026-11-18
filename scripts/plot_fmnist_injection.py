"""Figures and summary table of real data injection on Fashion-MNIST (Experiment 7, strategy 1).

Usage (from the repository root):
    python3 scripts/plot_fmnist_injection.py

Reads results/fmnist/real_data_injection/x{100x}/seed{N}/ (run_fmnist.py --strategy real_data_injection --frac x).
x = 0 and x = 1 are the stage 1 runs results/fmnist/no_prevention and results/fmnist/fresh_real; a folder
real_data_injection/x0 or x100, if present, is used instead. Writes, at 300 dpi, to figures/fmnist/real_data_injection/:
  fig_a_shares.png               share / true weight over generations, one panel per rare class (Ankle boot, Bag,
                                 Trouser) and one for the typical classes combined; one line per x (median over seeds,
                                 shaded 25% to 75%), x = 0 and x = 1 dashed, the perfect model reference dotted,
  fig_b_survival.png             fraction of seeds in which each rare class is not yet extinct (share >= 0.001),
  fig_c_equilibrium_vs_x.png     equilibrium share / true weight against x, one line per rare class, bars 25% to 75%,
  fig_d_equilibrium_vs_real.png  the same against the total number of real images used over the run,
  fig_e_fid_coverage.png         FID and coverage over generations, one line per x (median), with the noise floors,
  fig_f_samples.png              48 evaluation images at generation 20 for seed 0, one row per x.
Summary table (printed and saved to results/fmnist/real_data_injection/summary.csv), per x and rare class (and the
typical classes combined): half life (first generation with share / true weight <= 0.5), extinction (first generation
with share < 0.001), seeds never extinct, time extinct (share of generations 1..G below 0.001), late share (per seed
the mean share / true weight over generations 11-20, then the median over seeds), late share relative to generation 0,
log deviation (per seed the median over generations 11-20 of |log(share / true weight)|, share / true weight floored at
0.001, then the median over seeds; 0 = exact), equilibrium share (per seed the mean share / true weight over the last 5
generations, 16-20; median [25%, 75%] over seeds), real images used and fresh draws made with replacement (per seed at
generation G; median over seeds), final FID, coverage and density (median over seeds at generation G).
Medians over seeds for rare shares, never means.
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
    REF_COLOR,
    class_summary,
    class_title,
    draw_tile,
    load_runs,
    load_samples,
    stack,
)
from scripts.plot_no_prevention import (  # noqa: E402
    EXTINCTION_THRESHOLD,
    HALF_LIFE_THRESHOLD,
    extinction,
)
from src.fmnist_data import CLASS_NAMES, FMNISTConfig  # noqa: E402

RESULTS = ROOT / "results" / "fmnist"
FIGURES = ROOT / "figures" / "fmnist" / "real_data_injection"
EQUILIBRIUM_WINDOW = 5  # last generations averaged per seed for the equilibrium share
# x -> (legend label, colour, line style). The bounds use the stage 1 colours (dashed); the injected conditions one
# sequential green ramp, light to dark with growing x.
STYLES = {
    0.0: ("x = 0 (no prevention)", "#eb6834", "--"),
    0.05: ("x = 0.05", "#9fdcbd", "-"),
    0.10: ("x = 0.10", "#4cc493", "-"),
    0.25: ("x = 0.25", "#159a6a", "-"),
    0.50: ("x = 0.50", "#0b5a3e", "-"),
    1.0: ("x = 1 (fresh real data)", "#2a78d6", "--"),
}
CLASS_COLORS = {9: "#0e6e4b", 8: "#d68a1a", 1: "#8a3ffc"}  # Ankle boot, Bag, Trouser in fig_c and fig_d


def x_dirname(x):
    """Folder name of an injection fraction, e.g. 0.05 -> 'x5'."""
    return f"x{round(100 * x, 6):g}"


def load_groups(results):
    """{x: runs} for x = 0, 0.05, 0.10, 0.25, 0.50, 1 (the bounds from the stage 1 folders unless injection folders exist)."""
    groups, sources = {}, {}
    for x in STYLES:
        folder = results / "real_data_injection" / x_dirname(x)
        if not any(folder.glob("seed*/metrics.csv")):
            folder = {0.0: results / "no_prevention", 1.0: results / "fresh_real"}.get(x, folder)
        runs = load_runs(folder) if folder.exists() else []
        if runs:
            groups[x], sources[x] = runs, folder
    return groups, sources


def rare_panels(config):
    """Rare classes from most common to rarest (Ankle boot, Bag, Trouser)."""
    return sorted(config.rare_idx, key=lambda k: -config.weights[k])


def norm(runs, k, config):
    """(seeds, generations) share / true weight of class k, or of the typical classes combined for k = 'typical'."""
    if k == "typical":
        return stack(runs, "typical_share") / config.weights[list(config.typical_idx)].sum()
    return stack(runs, f"share_{k}") / config.weights[k]


def equilibrium(runs, k, config, window=EQUILIBRIUM_WINDOW):
    """Per seed: mean share / true weight over the last `window` generations."""
    return norm(runs, k, config)[:, -window:].mean(axis=1)


def quartiles(values):
    """25th, 50th and 75th percentile over the first axis."""
    return np.percentile(values, [25, 50, 75], axis=0)


def total_real(runs):
    """Median over seeds of the real images in the training sets up to the last generation."""
    return float(np.median(stack(runs, "real_samples_used")[:, -1]))


def setting(groups):
    """One-line description of n and the number of seeds, for figure titles."""
    seeds = max(len(r) for r in groups.values())
    return f"n = 10,000 per generation, {seeds} seeds"


def figure_shares(groups, config, reference, out):
    """Figure: share / true weight over generations per rare class and the typical classes, one line per x."""
    panels = rare_panels(config) + ["typical"]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.9))
    for ax, k in zip(axes, panels):
        for x, runs in groups.items():
            label, color, ls = STYLES[x]
            q25, med, q75 = quartiles(norm(runs, k, config))
            g = np.arange(len(med))
            if ls == "-":
                ax.fill_between(g, q25, q75, color=color, alpha=0.18, lw=0)
            ax.plot(g, med, color=color, ls=ls, lw=2, label=label)
        ref = (
            reference["typical_share"] / config.weights[list(config.typical_idx)].sum()
            if k == "typical"
            else reference["share_over_weight"][k]
        )
        ax.axhline(ref, color=REF_COLOR, ls=":", lw=1.4, label=f"perfect model reference ({ref:.2f})")
        ax.set_title("typical classes combined (89%)" if k == "typical" else class_title(config, k), fontsize=10)
        ax.set_xlabel("generation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share / true weight")
    handles, labels = axes[0].get_legend_handles_labels()
    handles = handles[:-1] + [plt.Line2D([], [], color=REF_COLOR, ls=":", lw=1.4)]
    labels = labels[:-1] + ["perfect model reference"]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(
        "Real data injection: share of each rare class and of the typical classes, divided by the true weight\n"
        f"(median over seeds, shaded 25% to 75%; {setting(groups)})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_survival(groups, config, out, ex=EXTINCTION_THRESHOLD):
    """Figure: fraction of seeds in which each rare class is not yet extinct, one line per x."""
    panels = rare_panels(config)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.6), sharey=True)
    for ax, k in zip(axes, panels):
        for x, runs in groups.items():
            label, color, ls = STYLES[x]
            G = int(runs[0]["metrics"]["generation"][-1])
            first = [extinction(r["metrics"][f"share_{k}"], ex) for r in runs]
            alive = [np.mean([f is None or f > g for f in first]) for g in range(G + 1)]
            ax.step(range(G + 1), alive, where="post", color=color, ls=ls, lw=2, label=label)
        ax.set_title(class_title(config, k), fontsize=10)
        ax.set_xlabel("generation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction of seeds not yet extinct")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(
        f"Real data injection: survival of the rare classes (extinct: share < {ex:g}, fewer than 10 of 10,000 "
        f"images; {setting(groups)})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def _equilibrium_plot(groups, config, reference, xvals, xlabel, title, out, xscale):
    """Shared body of the two equilibrium figures: equilibrium share per rare class against xvals."""
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    xs = list(groups)
    for k in rare_panels(config):
        q = np.array([quartiles(equilibrium(groups[x], k, config)) for x in xs])
        ax.errorbar(
            xvals,
            q[:, 1],
            yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]],
            color=CLASS_COLORS[k],
            marker="o",
            ms=6,
            lw=2,
            capsize=4,
            label=class_title(config, k),
        )
        ax.axhline(reference["share_over_weight"][k], color=CLASS_COLORS[k], ls=":", lw=1.2)
    ax.plot([], [], color=REF_COLOR, ls=":", lw=1.2, label="perfect model reference (same colour)")
    xscale(ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"equilibrium share / true weight\n(per seed: mean of the last {EQUILIBRIUM_WINDOW} generations)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_equilibrium_vs_x(groups, config, reference, out):
    """Figure: equilibrium share of each rare class against x."""
    xs = list(groups)

    def scale(ax):
        ax.set_xscale("symlog", linthresh=0.05)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:g}" for x in xs])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlim(-0.005, 1.3)

    _equilibrium_plot(
        groups,
        config,
        reference,
        xs,
        "x (fraction of fresh real images per generation, symlog scale)",
        f"Real data injection: equilibrium share vs x (median over seeds, bars 25% to 75%;\n{setting(groups)})",
        out,
        scale,
    )


def figure_equilibrium_vs_real(groups, config, reference, out):
    """Figure: equilibrium share of each rare class against the real images used (log x)."""
    real = [total_real(groups[x]) for x in groups]

    def scale(ax):
        ax.set_xscale("log")
        for x, r in zip(groups, real):
            ax.annotate(
                f"x = {x:g}",
                (r, 1),
                xycoords=("data", "axes fraction"),
                xytext=(0, -10),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color="#555555",
            )

    _equilibrium_plot(
        groups,
        config,
        reference,
        real,
        "real images used over the run (generation 0 + injected, log scale)",
        f"Real data injection: equilibrium share vs real data used\n(median over seeds, bars "
        f"25% to 75%; {setting(groups)})",
        out,
        scale,
    )


def figure_fid_coverage(groups, out):
    """Figure: FID and coverage over generations per x, with the noise floors."""
    floors = next(iter(groups.values()))[0]["info"].get("noise_floors", {})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, ylabel in (
        (axes[0], "fid", "FID on classifier features (lower = closer to real)"),
        (axes[1], "coverage", "coverage (higher = more of the real variety)"),
    ):
        for x, runs in groups.items():
            label, color, ls = STYLES[x]
            q25, med, q75 = quartiles(stack(runs, col))
            g = np.arange(len(med))
            if ls == "-":
                ax.fill_between(g, q25, q75, color=color, alpha=0.18, lw=0)
            ax.plot(g, med, color=color, ls=ls, lw=2, label=label)
        if f"fresh_{col}" in floors:
            ax.axhline(
                floors[f"fresh_{col}"],
                color=REF_COLOR,
                ls=":",
                lw=1.4,
                label=f"10,000 fresh real images ({floors[f'fresh_{col}']:.2f})",
            )
        if f"train_{col}" in floors:
            ax.axhline(
                floors[f"train_{col}"],
                color=REF_COLOR,
                ls="-.",
                lw=1.0,
                label=f"generation-0 training set ({floors[f'train_{col}']:.2f})",
            )
        ax.set_xlabel("generation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(
        f"Real data injection: FID and coverage (median over seeds, shaded 25% to 75%; {setting(groups)})", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_samples(groups, out, seed=0, n=48, ncol=16):
    """Figure: evaluation images per x at the saved generations (one seed)."""
    xs = [x for x in groups if any(r["seed"] == seed for r in groups[x])]
    fig, axes = plt.subplots(len(xs), 1, figsize=(ncol * 0.42 + 1.6, len(xs) * (n // ncol) * 0.42 + 0.9), squeeze=False)
    for ax, x in zip(axes[:, 0], xs):
        run = next(r for r in groups[x] if r["seed"] == seed)
        G = int(run["metrics"]["generation"][-1])
        s = load_samples(run)
        imgs = s[f"eval_gen{G}"][:n] if s is not None and f"eval_gen{G}" in s else []
        draw_tile(ax, imgs, ncol, empty="not saved")
        ax.set_title(STYLES[x][0], fontsize=9, loc="left")
    fig.suptitle(f"Evaluation images at generation 20 (first {n} of 10,000), seed {seed}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def summary_table(groups, config, out, hl=HALF_LIFE_THRESHOLD, ex=EXTINCTION_THRESHOLD):
    """Write the injection summary.csv: per x and class, survival, late and equilibrium share, quality."""
    rows = []
    for x, runs in groups.items():
        G = int(runs[0]["metrics"]["generation"][-1])
        late_from = G // 2 + 1
        final = {c: np.median(stack(runs, c)[:, -1]) for c in ("fid", "coverage", "density")}
        for k in rare_panels(config) + ["typical"]:
            w = config.weights[list(config.typical_idx)].sum() if k == "typical" else config.weights[k]
            s = class_summary(stack(runs, "typical_share" if k == "typical" else f"share_{k}"), w, hl, ex)
            eq = quartiles(equilibrium(runs, k, config))
            rows.append(
                {
                    "x": f"{x:g}",
                    "class": k,
                    "name": "typical combined" if k == "typical" else CLASS_NAMES[k],
                    "true_weight": f"{w:g}",
                    "seeds": len(runs),
                    "half_life": s["half_life"],
                    "extinction": s["extinction"],
                    "never_extinct": s["never_extinct"],
                    "time_extinct": s["time_extinct"],
                    f"late_share_gen{late_from}_{G}": s["late_share"],
                    f"late_share_rel_gen0_gen{late_from}_{G}": s["late_share_rel_gen0"],
                    f"log_dev_gen{late_from}_{G}": s["log_deviation"],
                    f"equilibrium_last{EQUILIBRIUM_WINDOW}": f"{eq[1]:.2f}",
                    "equilibrium_q25": f"{eq[0]:.2f}",
                    "equilibrium_q75": f"{eq[2]:.2f}",
                    "real_images_used": f"{total_real(runs):.0f}",
                    "fresh_with_replacement": f"{np.median(stack(runs, 'fresh_with_replacement')[:, -1]):.0f}",
                    "final_fid": f"{final['fid']:.2f}",
                    "final_coverage": f"{final['coverage']:.3f}",
                    "final_density": f"{final['density']:.3f}",
                }
            )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Summary: half life and extinction as median (mean of non-censored; censored seeds); half life: share / true "
        f"weight <= {hl:g}; extinction: share < {ex:g}; late share and log deviation over generations {late_from}-{G}; "
        f"equilibrium: mean of the last {EQUILIBRIUM_WINDOW} generations per seed, median [25%, 75%] over seeds; "
        f"final FID, coverage, density, real images and repeats: median over seeds at generation {G}"
    )
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    print("  ".join(k.ljust(widths[k]) for k in widths))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in widths))


def main():
    """Command line: injection figures and summary table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--classifier", type=Path, default=RESULTS / "classifier")
    args = parser.parse_args()
    groups, sources = load_groups(args.results)
    if not groups:
        raise SystemExit(f"no runs in {args.results}")
    for x, folder in sources.items():
        print(f"x = {x:g}: {len(groups[x])} seeds from {folder}")
    config = FMNISTConfig.from_dict(next(iter(groups.values()))[0]["info"]["config"])
    clf = json.loads((args.classifier / "classifier.json").read_text())
    reference = {
        "share_over_weight": np.asarray(clf["reference_share_over_weight"]),
        "typical_share": clf["reference_typical_share"],
    }
    args.figures.mkdir(parents=True, exist_ok=True)
    out_dir = args.results / "real_data_injection"
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_shares(groups, config, reference, args.figures / "fig_a_shares.png")
    figure_survival(groups, config, args.figures / "fig_b_survival.png")
    figure_equilibrium_vs_x(groups, config, reference, args.figures / "fig_c_equilibrium_vs_x.png")
    figure_equilibrium_vs_real(groups, config, reference, args.figures / "fig_d_equilibrium_vs_real.png")
    figure_fid_coverage(groups, args.figures / "fig_e_fid_coverage.png")
    figure_samples(groups, args.figures / "fig_f_samples.png")
    summary_table(groups, config, out_dir / "summary.csv")
    print(f"Saved figures to {args.figures}")


if __name__ == "__main__":
    main()
