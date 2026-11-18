"""Figures and summary table for the real data injection experiment.

Usage (from the repository root):
    python scripts/plot_real_data_injection.py
    python scripts/plot_real_data_injection.py --results results_final/real_data_injection --figures figures_final/real_data_injection

Figure D: normalised share over generations, one panel per rare cluster and one for the typical total, one line per x.
Figure E: equilibrium share (mean normalised share over the last 10 generations) against x.
Figure F: equilibrium share against the total number of real samples used over the run.
Figures D, E and F are drawn relative to the generation-0 share (fig_d_shares.png, ...) and relative to the
cluster's true weight in the real distribution (fig_d_shares_vs_true_weight.png, ...), each with the median and
25-75% range across seeds (main files) and with mean ± std (suffix _mean). Rare shares are heavy-tailed across
seeds (a stray model component can count as a rare cluster at many times its weight), so the median is the
reliable summary; the mean versions are kept for comparison.
Figure G: Wasserstein-2 distance over generations, one line per x, with the noise floor.
Figure H: training data at the final generation (first seed), one panel per x.
Figure A (fig_a_presence.png): per generation, the share of seeds in which each rare cluster is present (share >=
0.001) in that generation, one line per x. Experiment 3 has no survival figure: with real data a cluster can disappear
and come back, so presence is the meaningful curve.
Table: equilibrium share (median [25%, 75%] and mean ± std, both references), seeds extinct at the last
generation, half life and total real samples per x and rare cluster -> <results>/summary.csv.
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
from scripts.plot_no_prevention import cluster_title, load_runs  # noqa: E402
from src.data import OFF_DISTRIBUTION, GMMConfig, assign_true_cluster  # noqa: E402

EQUILIBRIUM_WINDOW = 10
THRESHOLD = 0.5  # half life: first generation with share <= THRESHOLD x generation-0 share
EXTINCTION_THRESHOLD = 0.001  # extinct: share < 0.001, fewer than 10 of the 10,000 evaluation samples (as in Exp. 1)
LOWER_COLOR = "#8a8a85"  # x = 0: no prevention
UPPER_COLOR = "#0d366b"  # x = 1: fresh real data only
RAMP = ["#6da7ec", "#3987e5", "#256abf", "#184f95"]  # intermediate x, light -> dark (one blue hue)

# What a share is divided by. "gen0": the share of the first model (trained on real data only);
# "weight": the cluster's true weight in the real distribution, so 1.0 means "as common as in reality".
REFERENCES = {
    "gen0": dict(
        ylabel="share / share at generation 0", line="generation-0 level", suffix="", title="relative to generation 0"
    ),
    "weight": dict(
        ylabel="share / true weight",
        line="true weight (as common as in reality)",
        suffix="_vs_true_weight",
        title="relative to true weight",
    ),
}

# How the seeds are summarised: median with 25-75% range (main figures) or mean ± std (suffix _mean).
STATS = {
    "median": dict(label="median, 25-75% range", suffix=""),
    "mean": dict(label="mean ± std", suffix="_mean"),
}


def summary(values, stat, axis=0):
    """(centre, lower, upper) across seeds: median and quartiles, or mean ± std."""
    if stat == "median":
        lo, mid, hi = np.nanpercentile(values, [25, 50, 75], axis=axis)
        return mid, lo, hi
    m, sd = np.nanmean(values, axis=axis), np.nanstd(values, axis=axis)
    return m, m - sd, m + sd


def injection_fraction(folder, samples):
    """x of a run folder: samples.npz's x (the old Experiment 3 runner, now in git history), else condition.json of run_strategies.py
    (real_data_injection: frac; no_prevention: 0)."""
    if "x" in samples:
        return float(samples["x"])
    condition = json.loads((folder / "condition.json").read_text())
    if condition["strategy"] == "no_prevention":
        return 0.0
    if condition["strategy"] == "real_data_injection":
        return float(condition["frac"])
    raise ValueError(f"{folder} is not a real data injection run")


def load_experiment(results_dir):
    """{x: list of runs} for every x*/ folder (folders may be symlinks to shared baselines), sorted by x."""
    groups = {}
    for d in results_dir.glob("x*"):
        if d.is_dir():
            runs = load_runs(d)
            groups[injection_fraction(d, runs[0]["samples"])] = runs
    if not groups:
        raise FileNotFoundError(f"no x*/ folders in {results_dir}")
    return dict(sorted(groups.items()))


def normalised(values):
    """Values divided by their generation-0 value (NaN if the generation-0 value is 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return values / values[0] if values[0] > 0 else np.full_like(values, np.nan)


def half_life(norm_values, threshold=THRESHOLD):
    """First generation >= 1 with normalised value <= threshold, or None if it never gets there (censored)."""
    below = np.flatnonzero(norm_values[1:] <= threshold)
    return int(below[0]) + 1 if below.size else None


def styles(xs):
    """Line style per x: dashed grey/navy for the x = 0 and x = 1 bounds, a blue ramp in between."""
    middle = [x for x in xs if 0 < x < 1]
    out = {}
    for x in xs:
        if x == 0:
            out[x] = dict(color=LOWER_COLOR, ls="--", label="x = 0 (lower bound: no prevention)")
        elif x == 1:
            out[x] = dict(color=UPPER_COLOR, ls="--", label="x = 1 (upper bound: fresh real only)")
        else:
            i = middle.index(x)
            j = round(i * (len(RAMP) - 1) / max(len(middle) - 1, 1)) if len(middle) <= len(RAMP) else i % len(RAMP)
            out[x] = dict(color=RAMP[j], ls="-", label=f"x = {x:g}")
    return out


def true_weight(config, column):
    """True weight of a share column: share_k -> weight of cluster k, typical_share / rare_share -> summed weights."""
    if column.startswith("share_"):
        return float(config.weights[int(column[6:])])
    idx = config.typical_idx if column == "typical_share" else config.rare_idx
    return float(config.weights[list(idx)].sum())


def stack(runs, column, ref="gen0", config=None):
    """(seeds, generations) array of a metric: raw (ref=None), divided by its generation-0 value (ref="gen0")
    or divided by its true weight (ref="weight", needs config)."""
    if ref is None:
        return np.array([r["metrics"][column] for r in runs])
    if ref == "weight":
        return np.array([r["metrics"][column] for r in runs]) / true_weight(config, column)
    return np.array([normalised(r["metrics"][column]) for r in runs])


def equilibrium(runs, column, ref="gen0", config=None, window=EQUILIBRIUM_WINDOW):
    """Per-seed mean relative share over the last `window` generations."""
    return np.nanmean(stack(runs, column, ref, config)[:, -window:], axis=1)


def total_real(runs):
    """Real samples used over the whole run (generation 0 training set + all injected samples)."""
    return int(runs[0]["metrics"]["real_samples_used"][-1])


def panels(config):
    """(column, title, colour) for each rare cluster and the combined typical share."""
    out = [(f"share_{k}", cluster_title(config, k), COLORS[k % len(COLORS)]) for k in config.rare_idx]
    out.append(
        ("typical_share", f"typical combined (w = {config.weights[list(config.typical_idx)].sum():.0%})", "black")
    )
    return out


def figure_d(groups, config, out, ref="gen0", stat="median"):
    """Relative shares over generations, centre line and band across seeds (see STATS), one line per x."""
    sty = styles(list(groups))
    cols = panels(config)
    fig, axes = plt.subplots(1, len(cols), figsize=(4.6 * len(cols), 4.4), sharex=True)
    for ax, (column, title, _) in zip(axes, cols):
        for x, runs in groups.items():
            gens = runs[0]["metrics"]["generation"]
            mid, lo, hi = summary(stack(runs, column, ref, config), stat)
            ax.plot(gens, mid, lw=1.8, **sty[x])
            ax.fill_between(gens, lo, hi, color=sty[x]["color"], alpha=0.15, lw=0)
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.axhline(THRESHOLD, color="gray", lw=0.8, ls=":")
        ax.set_title(title)
        ax.set_xlabel("generation")
        ax.set_xlim(gens[0], gens[-1])
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(REFERENCES[ref]["ylabel"])
    n_seeds = len(next(iter(groups.values())))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"Real data injection: share over generations, {REFERENCES[ref]['title']} "
        f"({STATS[stat]['label']}, {n_seeds} seed{'s' * (n_seeds > 1)})"
    )
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.85, bottom=0.22, wspace=0.18)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _equilibrium_plot(groups, config, xvals, xlabel, title, out, xscale=None, ref="gen0", stat="median"):
    """Equilibrium share of each rare cluster against xvals (one per x), error bars across seeds (see STATS)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for column, label, color in panels(config)[:-1]:
        mid, lo, hi = (
            np.array(v)
            for v in zip(*(summary(equilibrium(runs, column, ref, config), stat) for runs in groups.values()))
        )
        ax.errorbar(
            xvals, mid, yerr=[mid - lo, hi - mid], color=color, marker="o", ms=6, lw=1.8, capsize=4, label=label
        )
    ax.axhline(1.0, color="gray", lw=0.8, label=REFERENCES[ref]["line"])
    if xscale:
        ax.set_xscale(**xscale)
        if xscale["value"] == "symlog":
            ax.set_xlim(-0.01, max(xvals) * 1.15)
    ax.set_xticks(xvals)
    ax.set_xticklabels([f"{v:,}" if v >= 1000 else f"{v:g}" for v in xvals], rotation=30 if max(xvals) >= 1000 else 0)
    ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"equilibrium {REFERENCES[ref]['ylabel']}\n(per seed: mean of last {EQUILIBRIUM_WINDOW} generations)")
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_e(groups, config, out, ref="gen0", stat="median"):
    """Equilibrium share against x."""
    n_seeds = len(next(iter(groups.values())))
    _equilibrium_plot(
        groups,
        config,
        list(groups),
        "x (fraction of fresh real data per generation, symlog scale)",
        f"Real data injection: equilibrium share vs x, {REFERENCES[ref]['title']}\n"
        f"({STATS[stat]['label']} across seeds, {n_seeds} seed{'s' * (n_seeds > 1)})",
        out,
        xscale=dict(value="symlog", linthresh=0.05, linscale=0.6),
        ref=ref,
        stat=stat,
    )


def figure_f(groups, config, out, ref="gen0", stat="median"):
    """Equilibrium share against total real samples used over the run."""
    n_seeds = len(next(iter(groups.values())))
    G = int(next(iter(groups.values()))[0]["metrics"]["generation"][-1])
    _equilibrium_plot(
        groups,
        config,
        [total_real(runs) for runs in groups.values()],
        f"total real samples used over {G} generations (log scale)",
        f"Real data injection: equilibrium share vs real data budget, {REFERENCES[ref]['title']}\n"
        f"({STATS[stat]['label']} across seeds, {n_seeds} seed{'s' * (n_seeds > 1)})",
        out,
        xscale=dict(value="log"),
        ref=ref,
        stat=stat,
    )


def figure_presence(groups, config, out, threshold=EXTINCTION_THRESHOLD):
    """Share of seeds in which each rare cluster is present (share >= threshold) in that generation, one line per x."""
    sty = styles(list(groups))
    rare = sorted(config.rare_idx, key=lambda k: config.weights[k])  # 1%, 3%, 7%
    fig, axes = plt.subplots(1, len(rare), figsize=(5.2 * len(rare), 4.4), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), rare):
        for x, runs in groups.items():
            present = (stack(runs, f"share_{k}", ref=None) >= threshold).mean(axis=0)
            ax.step(runs[0]["metrics"]["generation"], present, where="post", lw=1.8, **sty[x])
        ax.set_title(cluster_title(config, k))
        ax.set_xlabel("generation")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("fraction of seeds with the cluster present")
    n_seeds = len(next(iter(groups.values())))
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.suptitle(
        f"Real data injection: presence of rare clusters ({n_seeds} seeds)\nPresence: share of seeds in which "
        f"the cluster is present (share >= {threshold:g}) in that generation; a cluster can disappear and "
        "come back.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_g(groups, out):
    """Wasserstein-2 distance over generations, one line per x, with the fresh noise floor."""
    sty = styles(list(groups))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for x, runs in groups.items():
        gens = runs[0]["metrics"]["generation"]
        s = stack(runs, "wasserstein2", ref=None)
        m, sd = s.mean(axis=0), s.std(axis=0)
        ax.plot(gens, m, lw=1.8, **sty[x])
        ax.fill_between(gens, m - sd, m + sd, color=sty[x]["color"], alpha=0.15, lw=0)
    runs = next(iter(groups.values()))
    floor = np.mean([float(r["samples"]["noise_floor_fresh"]) for r in runs])
    ax.axhline(
        floor, color="black", ls=(0, (2, 2)), lw=1.2, label=f"noise floor: 2000 fresh real vs test ({floor:.3f})"
    )
    ax.set_xlabel("generation")
    ax.set_ylabel("Wasserstein-2 distance to real test set")
    ax.set_xlim(gens[0], gens[-1])
    ax.set_ylim(bottom=0)
    ax.set_title(f"Real data injection: distance to real data (mean ± std, {len(runs)} seed{'s' * (len(runs) > 1)})")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_h(groups, config, out):
    """Training data at the final generation for the first seed, one panel per x, same limits."""
    G = int(next(iter(groups.values()))[0]["metrics"]["generation"][-1])
    seed = next(iter(groups.values()))[0]["seed"]
    data = {x: runs[0]["samples"][f"x_gen{G}"] for x, runs in groups.items()}
    allx = np.concatenate(list(data.values()))
    lo, hi = np.percentile(allx, 0.1, axis=0) - 1, np.percentile(allx, 99.9, axis=0) + 1
    lim = (min(lo.min(), -7), max(hi.max(), 7))

    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 4.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (x, pts_all) in zip(axes, data.items()):
        y = assign_true_cluster(pts_all, config)  # same 3-std rule as the metrics
        for k in range(config.n_components):
            pts = pts_all[y == k]
            tag = " (rare)" if k in config.rare_idx else ""
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=6,
                alpha=0.6,
                color=COLORS[k % len(COLORS)],
                marker="^" if k in config.rare_idx else "o",
                label=f"cluster {k}{tag}, w={config.weights[k]:.2f}",
            )
        off = pts_all[y == OFF_DISTRIBUTION]
        ax.scatter(
            off[:, 0], off[:, 1], s=6, alpha=0.6, color="#aaaaaa", marker="s", label="off-distribution (> 3 std)"
        )
        ax.scatter(*config.means.T, marker="x", color="black", s=30, lw=1, label="true means")
        ax.set_title(f"x = {x:g}")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$x_2$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"Real data injection: training data at generation {G} "
        f"(seed {seed}, coloured by true cluster, grey = off-distribution)"
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.86, bottom=0.2, wspace=0.08)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, markerscale=2)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def summary_table(groups, config, out):
    """Equilibrium share, extinction, half life and total real samples per x and rare cluster; print and save as CSV."""
    G = int(next(iter(groups.values()))[0]["metrics"]["generation"][-1])
    table = []
    for x, runs in groups.items():
        for k in config.rare_idx:
            column = f"share_{k}"
            eq = equilibrium(runs, column)
            eq_w = equilibrium(runs, column, "weight", config)
            hs = [half_life(normalised(r["metrics"][column])) for r in runs]
            done = [h for h in hs if h is not None]
            extinct = sum(r["metrics"][column][-1] < EXTINCTION_THRESHOLD for r in runs)
            q = {ref: np.nanpercentile(e, [25, 50, 75]) for ref, e in (("gen0", eq), ("weight", eq_w))}
            hl = (
                f"> {G}"
                if not done
                else (
                    f"{np.mean(done):.1f}"
                    if len(done) == len(runs)
                    else f"{np.mean(done):.1f} ({len(done)}/{len(runs)} seeds; rest > {G})"
                )
            )
            table.append(
                {
                    "x": f"{x:g}",
                    "cluster": k,
                    "weight": f"{config.weights[k]:g}",
                    "equilibrium_vs_true_weight_median": f"{q['weight'][1]:.3f}",
                    "equilibrium_vs_true_weight_q25": f"{q['weight'][0]:.3f}",
                    "equilibrium_vs_true_weight_q75": f"{q['weight'][2]:.3f}",
                    "equilibrium_median": f"{q['gen0'][1]:.3f}",
                    "equilibrium_q25": f"{q['gen0'][0]:.3f}",
                    "equilibrium_q75": f"{q['gen0'][2]:.3f}",
                    "equilibrium_mean": f"{np.nanmean(eq):.3f}",
                    "equilibrium_std": f"{np.nanstd(eq):.3f}",
                    "equilibrium_vs_true_weight_mean": f"{np.nanmean(eq_w):.3f}",
                    "equilibrium_vs_true_weight_std": f"{np.nanstd(eq_w):.3f}",
                    "extinct_at_last_generation": f"{extinct}/{len(runs)}",
                    "half_life": hl,
                    "half_life_per_seed": " ".join(f"> {G}" if h is None else str(h) for h in hs),
                    "real_samples_total": total_real(runs),
                }
            )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    shown = [
        {
            "x": r["x"],
            "cluster": f"{r['cluster']} ({float(r['weight']):.0%})",
            "vs true weight: median [25%, 75%]": (
                f"{r['equilibrium_vs_true_weight_median']} "
                f"[{r['equilibrium_vs_true_weight_q25']}, "
                f"{r['equilibrium_vs_true_weight_q75']}]"
            ),
            "mean ± std": f"{r['equilibrium_vs_true_weight_mean']} ± {r['equilibrium_vs_true_weight_std']}",
            f"extinct at gen {G}": r["extinct_at_last_generation"],
            "half life": r["half_life"],
            "real samples": f"{r['real_samples_total']:,}",
        }
        for r in table
    ]
    widths = {k: max(len(k), *(len(row[k]) for row in shown)) for k in shown[0]}
    print(
        f"Equilibrium = per seed, mean share / true weight over the last {EQUILIBRIUM_WINDOW} generations, then "
        f"summarised across seeds (the CSV also has the generation-0 reference);\nextinct = share < "
        f"{EXTINCTION_THRESHOLD} at generation {G}; half life = first generation with share <= {THRESHOLD} x "
        f"generation-0 share (mean over seeds that reach it)."
    )
    print("  ".join(k.ljust(widths[k]) for k in widths))
    for row in shown:
        print("  ".join(row[k].ljust(widths[k]) for k in widths))


def main():
    """Command line: Experiment 3 figures and summary table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results_final" / "real_data_injection")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures_final" / "real_data_injection")
    args = parser.parse_args()

    groups = load_experiment(args.results)
    config = GMMConfig.from_dict(next(iter(groups.values()))[0]["samples"])
    args.figures.mkdir(parents=True, exist_ok=True)
    for x, runs in groups.items():
        for r in runs:
            for k in config.rare_idx:
                if r["metrics"][f"share_{k}"][0] == 0:
                    print(
                        f"warning: x={x:g} seed {r['seed']} cluster {k} has share 0 at generation 0; "
                        "normalised curve is NaN"
                    )

    outputs = {}
    for stat, stat_opts in STATS.items():
        for ref, opts in REFERENCES.items():
            sfx = opts["suffix"] + stat_opts["suffix"]
            outputs[f"fig_d_shares{sfx}.png"] = lambda p, ref=ref, stat=stat: figure_d(groups, config, p, ref, stat)
            outputs[f"fig_e_equilibrium_vs_x{sfx}.png"] = lambda p, ref=ref, stat=stat: figure_e(
                groups, config, p, ref, stat
            )
            outputs[f"fig_f_equilibrium_vs_real{sfx}.png"] = lambda p, ref=ref, stat=stat: figure_f(
                groups, config, p, ref, stat
            )
    outputs.update(
        {
            "fig_a_presence.png": lambda p: figure_presence(groups, config, p),
            "fig_g_wasserstein.png": lambda p: figure_g(groups, p),
            "fig_h_scatter_final.png": lambda p: figure_h(groups, config, p),
        }
    )
    for name, make in outputs.items():
        make(args.figures / name)
        print(f"Saved {args.figures / name}")
    summary_table(groups, config, args.results / "summary.csv")
    print(f"Saved {args.results / 'summary.csv'}")


if __name__ == "__main__":
    main()
