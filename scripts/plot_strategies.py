"""Compare prevention strategies (Experiment 2: data provenance filtering).

Usage (from the repository root):
    python scripts/plot_strategies.py
    python scripts/plot_strategies.py --conditions no_prevention=results/no_prevention fresh_real=results/exp2_provenance/fresh_real

Each condition is a results folder with seed{N}/metrics.csv (from run_strategies.py or run_no_prevention.py).
By default: no prevention (Experiment 1, results/no_prevention) and every folder of results/exp2_provenance that
exists, in the order of CONDITIONS. Shares are divided by the true weight, as in plot_no_prevention.py.
Figure A: survival curves of the 1% and 3% clusters, one line per condition.
Figure B: median share / true weight of each rare cluster over generations, one line per condition.
Figure C: Wasserstein-2 to the real test set (mean ± std), one line per condition, with the fresh noise floor.
Figure D: share of real pool points kept by each detector, per true cluster (averaged over generations and seeds).
Figure E: rare-cluster share in the second half of the run vs total real data used, one point per condition.
Tables (printed and saved to <results>/summary.csv and <results>/retention.csv): half-life, extinction and censored
seeds per rare cluster, share of generations below the extinction threshold (extinction is not always permanent),
late share (median over seeds of the mean share / true weight over the second half of the run), final Wasserstein-2,
real data used, detector retention per cluster.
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

from scripts.plot_no_prevention import (  # noqa: E402
    EXTINCTION_THRESHOLD,
    HALF_LIFE_THRESHOLD,
    extinction,
    half_life,
    load_runs,
    summarise,
)
from src.data import GMMConfig  # noqa: E402

RESULTS = ROOT / "results" / "exp2_provenance"
# (name, folder, legend label, colour, line style); folders are relative to the repository root.
CONDITIONS = [
    ("no_prevention", "results/no_prevention", "no prevention (lower bound)", "black", ":"),
    ("provenance_symmetric_acc0.5", "results/exp2_provenance/provenance_symmetric_acc0.5",
     "detector acc 0.5 (plain web mixing)", "#d62728", "-"),
    ("provenance_symmetric_acc0.8", "results/exp2_provenance/provenance_symmetric_acc0.8",
     "detector acc 0.8", "#ff7f0e", "-"),
    ("provenance_symmetric_acc0.95", "results/exp2_provenance/provenance_symmetric_acc0.95",
     "detector acc 0.95", "#2ca02c", "-"),
    ("provenance_symmetric_acc1", "results/exp2_provenance/provenance_symmetric_acc1",
     "detector acc 1.0 (perfect)", "#1f77b4", "-"),
    ("provenance_biased_acc0.95", "results/exp2_provenance/provenance_biased_acc0.95",
     "biased detector acc 0.95", "#8c564b", "-."),
    ("provenance_trained", "results/exp2_provenance/provenance_trained", "trained detector (MLP)", "#9467bd", "-"),
    ("real_injection0.95", "results/exp2_provenance/real_injection0.95", "real injection 95%", "#17becf", "--"),
    ("fresh_real", "results/exp2_provenance/fresh_real", "fresh real (upper bound)", "gray", "--"),
]
STYLE = {name: (label, color, ls) for name, _, label, color, ls in CONDITIONS}


def load_conditions(pairs):
    """{name: runs} for the requested (name, folder) pairs that exist, in order."""
    out = {}
    for name, folder in pairs:
        path = folder if folder.is_absolute() else ROOT / folder
        if not any(path.glob("seed*")):
            print(f"skip {name}: no results in {path}")
            continue
        out[name] = load_runs(path)
    if not out:
        raise FileNotFoundError("no condition has results")
    return out


def style(name):
    """(label, colour, line style) of a condition; unknown names get a default style."""
    return STYLE.get(name, (name, None, "-"))


def setting(conditions):
    """Title suffix: n per generation and the number of seeds (a range if conditions differ)."""
    runs = next(iter(conditions.values()))
    n = int(runs[0]["samples"]["n_samples"])
    seeds = sorted({len(r) for r in conditions.values()})
    s = f"{seeds[0]}" if len(seeds) == 1 else f"{seeds[0]}-{seeds[-1]}"
    return f"n = {n:,} per generation, {s} seeds"


def stack(runs, column):
    """(seeds, generations) array of a metrics column."""
    return np.array([r["metrics"][column] for r in runs])


def survival(runs, k, threshold):
    """Fraction of seeds in which cluster k is not yet extinct, per generation."""
    gens = runs[0]["metrics"]["generation"]
    ext = [extinction(r["metrics"][f"share_{k}"], threshold) for r in runs]
    return np.array([[e is None or g < e for g in gens] for e in ext]).mean(axis=0)


def figure_a(conditions, config, out, threshold, clusters):
    """Survival curves of the given clusters, one panel per cluster, one line per condition."""
    fig, axes = plt.subplots(1, len(clusters), figsize=(6.5 * len(clusters), 4.6), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), clusters):
        for name, runs in conditions.items():
            label, color, ls = style(name)
            ax.step(runs[0]["metrics"]["generation"], survival(runs, k, threshold), where="post",
                    color=color, ls=ls, lw=1.8, label=label)
        ax.set_title(f"cluster {k} (rare, w={config.weights[k]:.3g})")
        ax.set_xlabel("generation")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("fraction of seeds not yet extinct")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.suptitle(f"Survival of rare clusters, extinct = share < {threshold:g} ({setting(conditions)})")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=(len(labels) + 1) // 2, frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_b(conditions, config, out, threshold):
    """Median share / true weight per rare cluster, one line per condition."""
    fig, axes = plt.subplots(1, len(config.rare_idx), figsize=(5.2 * len(config.rare_idx), 4.4))
    for ax, k in zip(axes, config.rare_idx):
        for name, runs in conditions.items():
            label, color, ls = style(name)
            ax.plot(runs[0]["metrics"]["generation"], np.median(stack(runs, f"share_{k}"), axis=0) / config.weights[k],
                    color=color, ls=ls, lw=1.6, label=label)
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.axhline(threshold, color="gray", lw=0.8, ls=":")
        ax.set_title(f"cluster {k} (rare, w={config.weights[k]:.3g})")
        ax.set_xlabel("generation")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("median share / true weight")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Rare-cluster share relative to the true weight, median across seeds ({setting(conditions)}); "
                 f"grey lines: 1.0 and {threshold:g}")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=(len(labels) + 1) // 2, frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_c(conditions, out):
    """Wasserstein-2 to the real test set, mean ± std across seeds, at the generations where it was computed."""
    fig, ax = plt.subplots(figsize=(9, 5))
    floors = []
    for name, runs in conditions.items():
        label, color, ls = style(name)
        w = stack(runs, "wasserstein2")
        ok = ~np.all(np.isnan(w), axis=0)
        gens = runs[0]["metrics"]["generation"][ok]
        m, s = np.nanmean(w[:, ok], axis=0), np.nanstd(w[:, ok], axis=0)
        ax.plot(gens, m, color=color, ls=ls, lw=1.6, label=label)
        ax.fill_between(gens, m - s, m + s, color=color, alpha=0.12, lw=0)
        floors += [float(r["samples"]["noise_floor_fresh"]) for r in runs]
    floor = float(np.mean(floors))
    ax.axhline(floor, color="black", lw=1, ls=(0, (1, 3)), label=f"noise floor: 2000 fresh real vs test ({floor:.3f})")
    ax.set_xlabel("generation")
    ax.set_ylabel("Wasserstein-2 distance (mean ± std)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Distance to real data ({setting(conditions)})")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def retention(runs, config):
    """{category: (mean, std across seeds)} of the detector's keep rate of real points per true cluster and its
    removal rate of synthetic points, each averaged over generations 1..G within a seed."""
    cats = {f"cluster {k}": f"retain_real_{k}" for k in range(config.n_components)}
    cats["synthetic removed"] = "det_acc_synthetic"
    out = {}
    for cat, col in cats.items():
        per_seed = np.nanmean(stack(runs, col)[:, 1:], axis=1)
        out[cat] = (float(np.nanmean(per_seed)), float(np.nanstd(per_seed)))
    return out


def figure_d(conditions, config, out):
    """Grouped bars: share of real pool points kept per true cluster (and synthetic points removed), per detector."""
    detectors = {name: runs for name, runs in conditions.items() if "retain_real_0" in runs[0]["metrics"]}
    if not detectors:
        print("skip figure D: no provenance conditions")
        return {}
    table = {name: retention(runs, config) for name, runs in detectors.items()}
    cats = list(next(iter(table.values())))
    x = np.arange(len(cats))
    width = 0.8 / len(detectors)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (name, ret) in enumerate(table.items()):
        label, color, _ = style(name)
        m = [ret[c][0] for c in cats]
        s = [ret[c][1] for c in cats]
        ax.bar(x - 0.4 + width * (i + 0.5), m, width, yerr=s, color=color, label=label, capsize=2,
               error_kw={"lw": 0.8})
    names = [f"{c}\n(w={config.weights[int(c.split()[1])]:.3g}{', rare' if int(c.split()[1]) in config.rare_idx else ''})"
             if c.startswith("cluster") else "synthetic\nremoved" for c in cats]
    ax.set_xticks(x, names)
    ax.set_ylabel("share of real pool points kept as real")
    ax.set_ylim(0, 1.05)
    ax.axvline(len(cats) - 1.5, color="gray", lw=0.8)
    ax.set_title("Detector retention of real data per true cluster (mean over generations; bars: std across seeds) "
                 f"({setting(detectors)})", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return table


def real_used(runs):
    """Mean total real points per run: in training sets (incl. generation 0) and for training a detector."""
    train = np.mean([r["metrics"]["real_samples_used"][-1] for r in runs])
    det = np.mean([r["metrics"]["detector_real_used"][-1] for r in runs]) if "detector_real_used" in runs[0]["metrics"] else 0.0
    return float(train), float(det)


def figure_e(conditions, config, out, threshold):
    """Late share / true weight of the two rarest clusters vs total real data used. Late share = mean share over the
    second half of the run per seed, median across seeds (one generation alone is too noisy, e.g. for an oscillating
    trained detector)."""
    rare = sorted(config.rare_idx, key=lambda k: config.weights[k])[:2][::-1]  # 3% then 1%
    fig, axes = plt.subplots(1, len(rare), figsize=(6.2 * len(rare), 4.6), sharex=True)
    for ax, k in zip(axes, rare):
        for name, runs in conditions.items():
            label, color, _ = style(name)
            train, det = real_used(runs)
            G = int(runs[0]["metrics"]["generation"][-1])
            final = np.median(stack(runs, f"share_{k}")[:, G // 2 + 1:].mean(axis=1)) / config.weights[k]
            alive = sum(extinction(r["metrics"][f"share_{k}"], threshold) is None for r in runs)
            ax.scatter((train + det) / 1000, final, color=color, s=60, label=label, edgecolor="black", lw=0.5,
                       marker="D" if det else "o", zorder=3)
            ax.annotate(f"{alive}/{len(runs)}", ((train + det) / 1000, final), textcoords="offset points",
                        xytext=(6, 4), fontsize=8)
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.set_title(f"cluster {k} (w={config.weights[k]:.3g}); label = seeds never extinct")
        ax.set_xlabel("total real points used per run (thousands; diamonds include detector training data)")
        ax.set_ylim(bottom=-0.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share / true weight, generations 51-100\n(mean per seed, median across seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Rare-data preservation vs real data used ({setting(conditions)})")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=(len(labels) + 1) // 2, frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def summary_table(conditions, config, hl, ex, out):
    """One row per condition: half-life and extinction per rare cluster, final W2, real data used."""
    rows = []
    for name, runs in conditions.items():
        G = int(runs[0]["metrics"]["generation"][-1])
        row = {"condition": name, "seeds": len(runs)}
        for k in config.rare_idx:
            w = config.weights[k]
            hls = summarise([half_life(r["metrics"][f"share_{k}"] / w, hl) for r in runs], G)
            exs = summarise([extinction(r["metrics"][f"share_{k}"], ex) for r in runs], G)
            row[f"half_life_{k}"] = f"{hls['median']} ({hls['mean (non-censored)']}; {hls['censored seeds']})"
            row[f"extinction_{k}"] = f"{exs['median']} ({exs['mean (non-censored)']}; {exs['censored seeds']})"
            # Extinction is not always permanent (a trained detector can bring a cluster back), so also report
            # the share of generations 1..G in which the cluster is below the extinction threshold.
            row[f"gens_extinct_{k}"] = f"{np.mean(stack(runs, f'share_{k}')[:, 1:] < ex):.2f}"
            # Robust to one-generation dips: per seed, mean share / true weight over the second half of the run.
            late = stack(runs, f"share_{k}")[:, G // 2 + 1:].mean(axis=1) / w
            row[f"late_share_{k}"] = f"{np.median(late):.2f}"
        w2 = stack(runs, "wasserstein2")[:, -1]
        row["final_w2"] = f"{np.mean(w2):.2f} ± {np.std(w2):.2f}"
        train, det = real_used(runs)
        row["real_train_used"] = f"{train:.0f}"
        row["real_detector_used"] = f"{det:.0f}"
        if "train_real_share" in runs[0]["metrics"]:
            row["train_real_share"] = f"{np.nanmean(stack(runs, 'train_real_share')[:, 1:]):.3f}"
        else:
            row["train_real_share"] = "-"
        rows.append(row)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary: median (mean of non-censored; censored seeds); half-life uses share / true weight <= {hl:g}, "
          f"extinction share < {ex:g}")
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    print("  ".join(k.ljust(widths[k]) for k in widths))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in widths))


def retention_table(table, out):
    """Save and print the Figure D numbers."""
    if not table:
        return
    cats = list(next(iter(table.values())))
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition"] + cats)
        for name, ret in table.items():
            writer.writerow([name] + [f"{ret[c][0]:.3f}" for c in cats])
    print("Detector retention (share of real pool points kept as real; last column: synthetic points removed):")
    print("condition".ljust(30) + "".join(c.replace("cluster ", "c").ljust(8) for c in cats))
    for name, ret in table.items():
        print(name.ljust(30) + "".join(f"{ret[c][0]:.3f}".ljust(8) for c in cats))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", nargs="+", default=None, metavar="NAME=FOLDER",
                        help="conditions to compare (default: CONDITIONS that have results)")
    parser.add_argument("--results", type=Path, default=RESULTS, help="where summary.csv and retention.csv go")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures" / "exp2_provenance")
    parser.add_argument("--half-life-threshold", type=float, default=HALF_LIFE_THRESHOLD)
    parser.add_argument("--extinction-threshold", type=float, default=EXTINCTION_THRESHOLD)
    args = parser.parse_args()

    pairs = ([(c.split("=", 1)[0], Path(c.split("=", 1)[1])) for c in args.conditions] if args.conditions
             else [(name, Path(folder)) for name, folder, *_ in CONDITIONS])
    conditions = load_conditions(pairs)
    config = GMMConfig.from_dict(next(iter(conditions.values()))[0]["samples"])
    hl, ex = args.half_life_threshold, args.extinction_threshold
    rarest_two = sorted(config.rare_idx, key=lambda k: config.weights[k])[:2]
    args.figures.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)

    figure_a(conditions, config, args.figures / "fig_a_survival.png", ex, rarest_two)
    figure_b(conditions, config, args.figures / "fig_b_shares.png", hl)
    figure_c(conditions, args.figures / "fig_c_wasserstein.png")
    table = figure_d(conditions, config, args.figures / "fig_d_retention.png")
    figure_e(conditions, config, args.figures / "fig_e_real_data.png", ex)
    print(f"Saved figures to {args.figures}")
    summary_table(conditions, config, hl, ex, args.results / "summary.csv")
    retention_table(table, args.results / "retention.csv")
    print(f"Saved {args.results / 'summary.csv'} and {args.results / 'retention.csv'}")


if __name__ == "__main__":
    main()
