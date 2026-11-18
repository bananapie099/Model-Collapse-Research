"""Compare prevention strategies (Experiment 2: data provenance filtering; Experiment 4: quality filtering;
Experiment 5: multi-agent verification; Experiment 6: retrieval anchoring).

Usage (from the repository root):
    python scripts/plot_strategies.py
    python scripts/plot_strategies.py --conditions no_prevention=results/no_prevention fresh_real=results/exp2_provenance/fresh_real
    python scripts/plot_strategies.py --experiment exp4      # results/exp4_quality -> figures/exp4_quality
    python scripts/plot_strategies.py --experiment exp5      # results/exp5_verification -> figures/exp5_verification

Each condition is a results folder with seed{N}/metrics.csv (from run_strategies.py or run_no_prevention.py).
By default: no prevention (Experiment 1, results/no_prevention) and every folder of results/exp2_provenance that
exists, in the order of CONDITIONS. Shares are divided by the true weight, as in plot_no_prevention.py.
Figure A: survival curves of the 1% and 3% clusters, one line per condition (fig_a_survival.png: not yet extinct, which
          suits conditions without real data), and presence (fig_a_presence.png: share of seeds in which the cluster
          is present, share >= the extinction threshold, in that generation; clusters can come back with real data).
Figures read samples.npz, or run_info.json where samples.npz is not committed (Experiment 4).
Figure B: median share / true weight of each rare cluster over generations, one line per condition.
Figure C: Wasserstein-2 to the real test set (mean ± std), one line per condition, with the fresh noise floor.
Figure D: share of real pool points kept by each detector, per true cluster (averaged over generations and seeds).
Figure E: rare-cluster share in the second half of the run vs total real data used, one point per condition.
Tables (printed and saved to <results>/summary.csv and <results>/retention.csv): half-life, extinction and censored
seeds per rare cluster, share of generations below the extinction threshold (extinction is not always permanent),
late share (median over seeds of the mean share / true weight over the second half of the run), final Wasserstein-2,
real data used, detector retention per cluster.

With --experiment exp4 (EXP4_CONDITIONS): Figure A survival and presence, Figure B shares, Figure C quality-filter retention per
true cluster, Figure D quality (true log-likelihood; coverage) vs late share of the 1% and 3% clusters, Figure E
coverage and density over generations, Figure F Wasserstein-2. summary.csv also has the equilibrium share
(Experiment 3: mean share / true weight over the last 10 generations, mean ± std across seeds) and the final quality
metrics; retention.csv has the filter retention; noise_floor.csv the quality of fresh real data.

With --experiment exp5 (EXP5_CONDITIONS, multi-agent verification): fig_a_survival / fig_a_presence (1% and 3%
clusters), fig_b_shares, fig_c_acceptance (share of candidates the verifiers accept per true cluster, off-distribution
and overall; mean over generations and generation 1; median across seeds with 25-75% whiskers), fig_d_quality_vs_rare
(with the Experiment 4 quality filters for comparison), fig_e_wasserstein (with both noise floors) and
fig_f_verifier_coverage (fixed verifiers: late share and extinction of the 1% cluster per seed vs its points in the
training set and the number of verifiers covering it). summary.csv as for exp6, with the equilibrium share as median
[25%, 75%]; acceptance.csv has the acceptance per true cluster; noise_floor.csv the quality of fresh real data.

With --experiment exp6 (EXP6_CONDITIONS, retrieval anchoring): fig_a_presence / fig_a_survival, fig_b_shares,
fig_c_anchoring (share / true weight of the retrieved bank points and the anchored points per rare cluster over
generations), fig_d_quality_vs_rare (true log-likelihood and coverage vs late share), fig_e_extinction (half-life,
seeds never extinct and time extinct per rare cluster), fig_f_wasserstein (with both noise floors), fig_g_real_data
(log deviation of the 1% cluster vs real data used, with the Experiment 3 and 4 conditions; fig_g_real_data_share:
the same with the late share). summary.csv also has the
new real data used (real points never seen before generation 0), the reused real points (bank size, or the reuse
pool for real_reuse_injection) and log_dev_k (median |log(share / true weight)| over generations 51-100, 0 = exact;
over- and under-representation count alike); fig_b and fig_c shade share / true weight above 1.5 as
over-representation; anchoring.csv has the bank composition and retrieval shares.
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

from scripts.plot_no_prevention import (  # noqa: E402
    EXTINCTION_THRESHOLD,
    HALF_LIFE_THRESHOLD,
    cluster_title,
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
    (
        "provenance_symmetric_acc0.5",
        "results/exp2_provenance/provenance_symmetric_acc0.5",
        "detector acc 0.5 (plain web mixing)",
        "#d62728",
        "-",
    ),
    (
        "provenance_symmetric_acc0.8",
        "results/exp2_provenance/provenance_symmetric_acc0.8",
        "detector acc 0.8",
        "#ff7f0e",
        "-",
    ),
    (
        "provenance_symmetric_acc0.95",
        "results/exp2_provenance/provenance_symmetric_acc0.95",
        "detector acc 0.95",
        "#2ca02c",
        "-",
    ),
    (
        "provenance_symmetric_acc1",
        "results/exp2_provenance/provenance_symmetric_acc1",
        "detector acc 1.0 (perfect)",
        "#1f77b4",
        "-",
    ),
    (
        "provenance_biased_acc0.95",
        "results/exp2_provenance/provenance_biased_acc0.95",
        "biased detector acc 0.95",
        "#8c564b",
        "-.",
    ),
    ("provenance_trained", "results/exp2_provenance/provenance_trained", "trained detector (MLP)", "#9467bd", "-"),
    ("real_injection0.95", "results/exp2_provenance/real_injection0.95", "real injection 95%", "#17becf", "--"),
    (
        "real_data_injection0.95",
        "results/exp2_provenance/real_data_injection0.95",
        "real injection 95%",
        "#17becf",
        "--",
    ),
    ("fresh_real", "results/exp2_provenance/fresh_real", "fresh real (upper bound)", "gray", "--"),
]
EXP4_RESULTS = ROOT / "results" / "exp4_quality"
EXP4_CONDITIONS = [
    ("no_prevention", "results/exp4_quality/no_prevention", "no prevention (lower bound)", "black", ":"),
    ("quality_self_keep0.9", "results/exp4_quality/quality_self_keep0.9", "quality, self, keep 0.9", "#fcae91", "-"),
    ("quality_self_keep0.75", "results/exp4_quality/quality_self_keep0.75", "quality, self, keep 0.75", "#fb6a4a", "-"),
    ("quality_self_keep0.5", "results/exp4_quality/quality_self_keep0.5", "quality, self, keep 0.5", "#de2d26", "-"),
    ("quality_self_keep0.25", "results/exp4_quality/quality_self_keep0.25", "quality, self, keep 0.25", "#a50f15", "-"),
    (
        "quality_reference_keep0.75",
        "results/exp4_quality/quality_reference_keep0.75",
        "quality, reference, keep 0.75",
        "#6baed6",
        "-.",
    ),
    (
        "quality_reference_keep0.5",
        "results/exp4_quality/quality_reference_keep0.5",
        "quality, reference, keep 0.5",
        "#2171b5",
        "-.",
    ),
    (
        "quality_self_keep0.5_real0.1",
        "results/exp4_quality/quality_self_keep0.5_real0.1",
        "quality, self, keep 0.5 + 10% fresh real",
        "#2ca02c",
        "--",
    ),
    (
        "real_data_injection0.1",
        "results/exp4_quality/real_data_injection0.1",
        "real data injection 10%",
        "#17becf",
        "--",
    ),
    ("fresh_real", "results/exp4_quality/fresh_real", "fresh real (upper bound)", "gray", "--"),
]
EXP6_RESULTS = ROOT / "results" / "exp6_retrieval"
EXP6_CONDITIONS = [
    ("no_prevention", "results/exp6_retrieval/no_prevention", "no prevention (lower bound)", "black", ":"),
    (
        "retrieval_uniform_m500_frac0.25_s0.5",
        "results/exp6_retrieval/retrieval_uniform_m500_frac0.25_s0.5",
        "uniform, m 500, 25%, s 0.5",
        "#1f77b4",
        "-",
    ),
    (
        "retrieval_uniform_m500_frac0.1_s0.5",
        "results/exp6_retrieval/retrieval_uniform_m500_frac0.1_s0.5",
        "uniform, m 500, 10%, s 0.5",
        "#9ecae1",
        "-",
    ),
    (
        "retrieval_uniform_m100_frac0.25_s0.5",
        "results/exp6_retrieval/retrieval_uniform_m100_frac0.25_s0.5",
        "uniform, m 100, 25%, s 0.5",
        "#9467bd",
        "-",
    ),
    (
        "retrieval_uniform_m500_frac0.25_s0",
        "results/exp6_retrieval/retrieval_uniform_m500_frac0.25_s0",
        "uniform, m 500, 25%, s 0",
        "#08306b",
        "-.",
    ),
    (
        "retrieval_query_m500_frac1_alpha0.5_s0.5",
        "results/exp6_retrieval/retrieval_query_m500_frac1_alpha0.5_s0.5",
        "query, m 500, 100%, alpha 0.5",
        "#ff7f0e",
        "-",
    ),
    (
        "retrieval_query_m500_frac1_alpha1_s0.5",
        "results/exp6_retrieval/retrieval_query_m500_frac1_alpha1_s0.5",
        "query, m 500, 100%, alpha 1",
        "#d62728",
        "-",
    ),
    (
        "retrieval_query_m500_frac0.25_alpha0.5_s0.5",
        "results/exp6_retrieval/retrieval_query_m500_frac0.25_alpha0.5_s0.5",
        "query, m 500, 25%, alpha 0.5",
        "#8c564b",
        "-.",
    ),
    (
        "retrieval_uniform_m1000_frac0.25_s0",
        "results/exp6_retrieval/retrieval_uniform_m1000_frac0.25_s0",
        "uniform, m 1000, 25%, s 0",
        "#6a51a3",
        "-.",
    ),
    (
        "real_reuse_injection0.25",
        "results/exp6_retrieval/real_reuse_injection0.25",
        "reuse real points 25%",
        "#2ca02c",
        "--",
    ),
    (
        "real_reuse_injection0.25_bank500",
        "results/exp6_retrieval/real_reuse_injection0.25_bank500",
        "reuse bank points 25% (m 500)",
        "#98df8a",
        "--",
    ),
    (
        "real_data_injection0.25",
        "results/exp6_retrieval/real_data_injection0.25",
        "fresh real injection 25%",
        "#17becf",
        "--",
    ),
    ("fresh_real", "results/exp6_retrieval/fresh_real", "fresh real (upper bound)", "gray", "--"),
]
EXP5_RESULTS = ROOT / "results" / "exp5_verification"
EXP5_CONDITIONS = [
    ("no_prevention", "results/exp5_verification/no_prevention", "no prevention (lower bound)", "black", ":"),
    (
        "verification_fixed_k3_all_q0.05",
        "results/exp5_verification/verification_fixed_k3_all_q0.05",
        "fixed, K 3, all, q 0.05",
        "#08306b",
        "-",
    ),
    (
        "verification_fixed_k3_majority_q0.05",
        "results/exp5_verification/verification_fixed_k3_majority_q0.05",
        "fixed, K 3, majority, q 0.05",
        "#2171b5",
        "-",
    ),
    (
        "verification_fixed_k3_any_q0.05",
        "results/exp5_verification/verification_fixed_k3_any_q0.05",
        "fixed, K 3, any, q 0.05",
        "#6baed6",
        "-",
    ),
    (
        "verification_fixed_k5_majority_q0.05",
        "results/exp5_verification/verification_fixed_k5_majority_q0.05",
        "fixed, K 5, majority, q 0.05",
        "#6a51a3",
        "-",
    ),
    (
        "verification_peer_k3_all_q0.05",
        "results/exp5_verification/verification_peer_k3_all_q0.05",
        "peer, K 3, all, q 0.05",
        "#e6550d",
        "-.",
    ),
    (
        "verification_peer_k3_majority_q0.05",
        "results/exp5_verification/verification_peer_k3_majority_q0.05",
        "peer, K 3, majority, q 0.05",
        "#fdae6b",
        "-.",
    ),
    (
        "verification_fixed_k3_majority_q0.2",
        "results/exp5_verification/verification_fixed_k3_majority_q0.2",
        "fixed, K 3, majority, q 0.20",
        "#8c564b",
        "-",
    ),
    (
        "verification_fixed_k3_majority_q0.05_real0.1",
        "results/exp5_verification/verification_fixed_k3_majority_q0.05_real0.1",
        "fixed, K 3, majority, q 0.05 + 10% fresh real",
        "#2ca02c",
        "--",
    ),
    (
        "quality_self_keep0.5",
        "results/exp5_verification/quality_self_keep0.5",
        "quality, self, keep 0.5",
        "#de2d26",
        "-",
    ),
    (
        "real_data_injection0.1",
        "results/exp5_verification/real_data_injection0.1",
        "real data injection 10%",
        "#17becf",
        "--",
    ),
    ("fresh_real", "results/exp5_verification/fresh_real", "fresh real (upper bound)", "gray", "--"),
]
# Experiment 4 quality filters, shown in the Experiment 5 trade-off figure (fig D) for comparison only.
EXP5_EXP4_COMPARISON = [
    (
        "exp4_quality_self_keep0.9",
        "results/exp4_quality/quality_self_keep0.9",
        "Exp 4: quality, self, keep 0.9",
        "#fcae91",
        "-",
    ),
    (
        "exp4_quality_self_keep0.75",
        "results/exp4_quality/quality_self_keep0.75",
        "Exp 4: quality, self, keep 0.75",
        "#fb6a4a",
        "-",
    ),
    (
        "exp4_quality_self_keep0.25",
        "results/exp4_quality/quality_self_keep0.25",
        "Exp 4: quality, self, keep 0.25",
        "#a50f15",
        "-",
    ),
    (
        "exp4_quality_reference_keep0.75",
        "results/exp4_quality/quality_reference_keep0.75",
        "Exp 4: quality, reference, keep 0.75",
        "#c994c7",
        "-.",
    ),
    (
        "exp4_quality_reference_keep0.5",
        "results/exp4_quality/quality_reference_keep0.5",
        "Exp 4: quality, reference, keep 0.5",
        "#ce1256",
        "-.",
    ),
]
STYLE = {
    name: (label, color, ls)
    for name, _, label, color, ls in EXP5_CONDITIONS
    + EXP5_EXP4_COMPARISON
    + CONDITIONS
    + EXP4_CONDITIONS
    + EXP6_CONDITIONS
}
JITTER = 0.012  # horizontal offset between conditions in the trade-off figure (share / true weight units)
OVER_REPRESENTED = 1.5  # Experiment 6 figures shade share / true weight above this as over-representation
LOG_DEV_FLOOR = 1e-3  # share / true weight floor for the log deviation (an absent cluster counts as 1e-3)
EQUILIBRIUM_GENERATIONS = 10  # Experiment 3: equilibrium share = mean share over the last 10 generations
QUALITY = (
    ("true_loglik", "true log-likelihood"),
    ("density", "density"),
    ("coverage", "coverage"),
    ("total_variance", "total variance"),
)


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
    """(label, colour, line style) of a condition; unknown names get a default style. Handles both the old
    Experiment 2 folder name real_injection0.95 and real_data_injection<frac> from run_strategies.py."""
    if name in STYLE:
        return STYLE[name]
    for prefix in ("real_data_injection", "real_injection"):
        if name.startswith(prefix):
            try:
                return f"real data injection {100 * float(name[len(prefix) :]):g}%", "#17becf", "--"
            except ValueError:
                break
    return name, None, "-"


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


SURVIVAL_CAPTION = (
    "Survival counts a cluster as gone from its first generation below the threshold on; this suits "
    "conditions without real data. With real data a cluster can come back: see fig_a_presence.png."
)
PRESENCE_CAPTION = (
    "Presence: share of seeds in which the cluster is present (share >= {t:g}) in that generation; "
    "a cluster can disappear and come back."
)


def survival_or_presence(runs, k, threshold, presence):
    """Survival (not yet extinct) or presence (share >= threshold in that generation) across seeds, per generation."""
    if presence:
        return (np.array([r["metrics"][f"share_{k}"] for r in runs]) >= threshold).mean(axis=0)
    return survival(runs, k, threshold)


def figure_a(conditions, config, out, threshold, clusters, presence=False, note=""):
    """Survival curves (or presence curves, presence=True) of the given clusters, one panel per cluster, one line per
    condition. note: an extra caption line."""
    fig, axes = plt.subplots(1, len(clusters), figsize=(6.5 * len(clusters), 4.6), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), clusters):
        for name, runs in conditions.items():
            label, color, ls = style(name)
            ax.step(
                runs[0]["metrics"]["generation"],
                survival_or_presence(runs, k, threshold, presence),
                where="post",
                color=color,
                ls=ls,
                lw=1.8,
                label=label,
            )
        ax.set_title(cluster_title(config, k))
        ax.set_xlabel("generation")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel(
        "fraction of seeds with the cluster present" if presence else "fraction of seeds not yet extinct"
    )
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    caption = PRESENCE_CAPTION.format(t=threshold) if presence else SURVIVAL_CAPTION
    title = "Presence of rare clusters" if presence else "Survival of rare clusters"
    fig.suptitle(
        f"{title}, extinct = share < {threshold:g} ({setting(conditions)})\n{caption}" + (f"\n{note}" if note else ""),
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=(len(labels) + 1) // 2, frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_b(conditions, config, out, threshold, over=False, cap=None):
    """Median share / true weight per rare cluster, one line per condition (over=True: shade over-representation).
    cap: {cluster: y maximum}; lines that go above it are marked at the top edge with their peak value."""
    fig, axes = plt.subplots(1, len(config.rare_idx), figsize=(5.2 * len(config.rare_idx), 4.4))
    for ax, k in zip(axes, config.rare_idx):
        for name, runs in conditions.items():
            label, color, ls = style(name)
            ax.plot(
                runs[0]["metrics"]["generation"],
                np.median(stack(runs, f"share_{k}"), axis=0) / config.weights[k],
                color=color,
                ls=ls,
                lw=1.6,
                label=label,
            )
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.axhline(threshold, color="gray", lw=0.8, ls=":")
        ax.set_title(cluster_title(config, k) + (f" (axis cut at {cap[k]:g})" if cap and k in cap else ""))
        ax.set_xlabel("generation")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        if cap and k in cap:
            mark_off_scale(ax, conditions, k, config.weights[k], cap[k])
        if over:
            mark_over(ax)
    axes[0].set_ylabel("median share / true weight")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"Rare-cluster share relative to the true weight, median across seeds ({setting(conditions)}); "
        f"grey lines: 1.0 and {threshold:g}"
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=(len(labels) + 1) // 2, frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def mark_off_scale(ax, conditions, k, w, top):
    """Cut the y axis at top; each line that goes above it gets an arrow at its first crossing and its peak value."""
    ax.set_ylim(0, top)
    n = 0
    for name, runs in conditions.items():
        med = np.median(stack(runs, f"share_{k}"), axis=0) / w
        if med.max() <= top:
            continue
        label, color, _ = style(name)
        gens = runs[0]["metrics"]["generation"]
        g = gens[np.argmax(med > top)]
        ax.annotate(
            "",
            xy=(g, top),
            xytext=(g, top * 0.88),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
            annotation_clip=False,
        )
        ax.text(
            0.02,
            0.02 + 0.08 * n,
            f"\u2191 {label}: peak {med.max():.1f}",
            transform=ax.transAxes,
            color=color,
            fontsize=7.5,
            va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1),
        )
        n += 1


def figure_c(conditions, out, train_floor=False):
    """Wasserstein-2 to the real test set, mean ± std across seeds, at the generations where it was computed, with the
    fresh noise floor (and, with train_floor=True, the floor of the 1,000 real training points)."""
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
    if train_floor:
        tf = float(np.mean([r["samples"]["noise_floor_train"] for runs in conditions.values() for r in runs]))
        ax.axhline(
            tf, color="black", lw=1, ls=(0, (4, 2)), label=f"noise floor: 1000 training points vs test ({tf:.3f})"
        )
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
        ax.bar(x - 0.4 + width * (i + 0.5), m, width, yerr=s, color=color, label=label, capsize=2, error_kw={"lw": 0.8})
    names = [
        f"{c}\n(w={config.weights[int(c.split()[1])]:.3g}{', rare' if int(c.split()[1]) in config.rare_idx else ''})"
        if c.startswith("cluster")
        else "synthetic\nremoved"
        for c in cats
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(names)  # set_xticks(x, labels) needs matplotlib >= 3.5
    ax.set_ylabel("share of real pool points kept as real")
    ax.set_ylim(0, 1.05)
    ax.axvline(len(cats) - 1.5, color="gray", lw=0.8)
    ax.set_title(
        "Detector retention of real data per true cluster (mean over generations; bars: std across seeds) "
        f"({setting(detectors)})",
        fontsize=10,
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return table


def real_used(runs):
    """Mean total real points per run: in training sets (incl. generation 0) and for training a detector."""
    train = np.mean([r["metrics"]["real_samples_used"][-1] for r in runs])
    det = (
        np.mean([r["metrics"]["detector_real_used"][-1] for r in runs])
        if "detector_real_used" in runs[0]["metrics"]
        else 0.0
    )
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
            final = np.median(stack(runs, f"share_{k}")[:, G // 2 + 1 :].mean(axis=1)) / config.weights[k]
            alive = sum(extinction(r["metrics"][f"share_{k}"], threshold) is None for r in runs)
            ax.scatter(
                (train + det) / 1000,
                final,
                color=color,
                s=60,
                label=label,
                edgecolor="black",
                lw=0.5,
                marker="D" if det else "o",
                zorder=3,
            )
            ax.annotate(
                f"{alive}/{len(runs)}",
                ((train + det) / 1000, final),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.set_title(f"{cluster_title(config, k)}; label = seeds never extinct")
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


def log_deviation(runs, k, w, G):
    """Per seed: median over generations G//2+1..G of |log(share / true weight)|, with share / true weight floored at
    LOG_DEV_FLOOR. 0 = exactly as common as in reality; under- and over-representation count alike (log 2 = 0.69 for
    half or double the true weight)."""
    ratio = np.maximum(stack(runs, f"share_{k}")[:, G // 2 + 1 :] / w, LOG_DEV_FLOOR)
    return np.median(np.abs(np.log(ratio)), axis=1)


def mark_over(ax, level=OVER_REPRESENTED):
    """Shade share / true weight above level as over-representation (keeps the current y limits)."""
    lo, hi = ax.get_ylim()
    if hi > level:
        ax.axhspan(level, hi, color="#d62728", alpha=0.07, lw=0)
        ax.axhline(level, color="#d62728", lw=0.8, ls="--")
        ax.text(
            0.99,
            level,
            f" over-represented (> {level:g}x)",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="#d62728",
        )
    ax.set_ylim(lo, hi)


def reused_and_new_real(name, runs):
    """(new real points used, reused real points) per run. New = real points in training sets that were not in the
    generation-0 training set; reused = the retrieval bank (reused_real_bank) or, for real_reuse_injection, the whole
    original training set it draws from. real_samples_used counts reused points as real, so it is not used for them."""
    m = runs[0]["metrics"]
    gen0 = float(m["real_samples_used"][0])
    if "reused_real_bank" in m:
        return 0.0, float(np.nanmax(m["reused_real_bank"]))
    if "reused_real_verifiers" in m:  # verification: fresh real points (if any) are new, the verifiers' data reused
        new = float(np.mean([r["metrics"]["real_samples_used"][-1] for r in runs])) - gen0
        return new, float(np.nanmax(m["reused_real_verifiers"]))
    if name.startswith("real_reuse_injection"):
        pool = name.rsplit("_bank", 1)[1] if "_bank" in name else None
        return 0.0, float(pool) if pool else gen0
    return float(np.mean([r["metrics"]["real_samples_used"][-1] for r in runs])) - gen0, 0.0


def summary_table(conditions, config, hl, ex, out, quality=False, bank=False, median_equilibrium=False):
    """One row per condition: half-life and extinction per rare cluster, final W2, real data used. With quality=True
    also the equilibrium share per rare cluster and the final quality metrics ("not measured" if a condition has
    none). With bank=True also new_real_used and reused_real (see reused_and_new_real) and log_dev_k (median over
    seeds of log_deviation). median_equilibrium=True gives the equilibrium share as median [25%, 75%] across seeds
    instead of mean ± std (Experiment 5: rare shares are summarised by medians)."""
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
            late = stack(runs, f"share_{k}")[:, G // 2 + 1 :].mean(axis=1) / w
            row[f"late_share_{k}"] = f"{np.median(late):.2f}"
            if bank:
                row[f"log_dev_{k}"] = f"{np.median(log_deviation(runs, k, w, G)):.2f}"
            if quality:
                eq = stack(runs, f"share_{k}")[:, -EQUILIBRIUM_GENERATIONS:].mean(axis=1) / w
                row[f"equilibrium_share_{k}"] = (
                    f"{np.median(eq):.2f} [{np.percentile(eq, 25):.2f}, {np.percentile(eq, 75):.2f}]"
                    if median_equilibrium
                    else f"{np.mean(eq):.2f} ± {np.std(eq):.2f}"
                )
        w2 = stack(runs, "wasserstein2")[:, -1]
        row["final_w2"] = f"{np.mean(w2):.2f} ± {np.std(w2):.2f}"
        if quality:
            for col, _ in QUALITY:
                if col in runs[0]["metrics"]:
                    v = stack(runs, col)[:, -1]
                    row[f"final_{col}"] = f"{np.mean(v):.3f} ± {np.std(v):.3f}"
                else:
                    row[f"final_{col}"] = "not measured"
        train, det = real_used(runs)
        row["real_train_used"] = f"{train:.0f}"
        row["real_detector_used"] = f"{det:.0f}"
        if bank:
            new, reused = reused_and_new_real(name, runs)
            row["new_real_used"] = f"{new:.0f}"
            row["reused_real"] = f"{reused:.0f}"
        if "train_real_share" in runs[0]["metrics"]:
            row["train_real_share"] = f"{np.nanmean(stack(runs, 'train_real_share')[:, 1:]):.3f}"
        else:
            row["train_real_share"] = "-"
        rows.append(row)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Summary: median (mean of non-censored; censored seeds); half-life uses share / true weight <= {hl:g}, "
        f"extinction share < {ex:g}"
    )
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


def filter_retention(runs, config):
    """{category: (mean, std across seeds)} of the share of quality-filter candidates kept, per true cluster and for
    off-distribution candidates, each averaged over generations 1..G within a seed."""
    cats = {f"cluster {k}": f"filter_retention_{k}" for k in range(config.n_components)}
    cats["off-distribution"] = "filter_retention_off"
    out = {}
    for cat, col in cats.items():
        per_seed = np.nanmean(stack(runs, col)[:, 1:], axis=1)
        out[cat] = (float(np.nanmean(per_seed)), float(np.nanstd(per_seed)))
    return out


def figure_filter_retention(conditions, config, out):
    """Grouped bars: share of quality-filter candidates kept per true cluster (and off-distribution), per condition."""
    filters = {name: runs for name, runs in conditions.items() if "filter_retention_0" in runs[0]["metrics"]}
    if not filters:
        print("skip filter retention figure: no quality-filter conditions")
        return {}
    table = {name: filter_retention(runs, config) for name, runs in filters.items()}
    cats = list(next(iter(table.values())))
    x = np.arange(len(cats))
    width = 0.8 / len(filters)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (name, ret) in enumerate(table.items()):
        label, color, _ = style(name)
        ax.bar(
            x - 0.4 + width * (i + 0.5),
            [ret[c][0] for c in cats],
            width,
            yerr=[ret[c][1] for c in cats],
            color=color,
            label=label,
            capsize=2,
            error_kw={"lw": 0.8},
        )
    names = [
        f"{c}\n(w={config.weights[int(c.split()[1])]:.3g}{', rare' if int(c.split()[1]) in config.rare_idx else ''})"
        if c.startswith("cluster")
        else "off-\ndistribution"
        for c in cats
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(names)  # set_xticks(x, labels) needs matplotlib >= 3.5
    ax.set_ylabel("share of candidates kept by the filter")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Quality-filter retention per true cluster (mean over generations; bars: std across seeds) "
        f"({setting(filters)})",
        fontsize=10,
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return table


def quality_floor(runs, col):
    """Mean over seeds of the quality metric of 2,000 fresh real points vs the test subsample (NaN if not stored)."""
    key = f"noise_floor_fresh_{col}"
    return float(np.mean([r["samples"][key] for r in runs])) if key in runs[0]["samples"] else np.nan


def figure_tradeoff(conditions, config, out):
    """SQ3 trade-off: final quality (true log-likelihood; coverage) vs late share of the 1% and 3% clusters, one
    point per condition and cluster (circle: rarest, triangle: second rarest), with the value of fresh real data.
    Points get a small horizontal offset per condition (JITTER), so overlapping points at 0 stay visible."""
    measured = {name: runs for name, runs in conditions.items() if "true_loglik" in runs[0]["metrics"]}
    if not measured:
        print("skip trade-off figure: no quality metrics")
        return
    rare = sorted(config.rare_idx, key=lambda k: config.weights[k])[:2]  # 1% then 3%
    markers = dict(zip(rare, ("o", "^")))
    offsets = {name: JITTER * (i - (len(measured) - 1) / 2) for i, name in enumerate(measured)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (col, label_q) in zip(axes, (QUALITY[0], QUALITY[2])):  # true log-likelihood, coverage
        for name, runs in measured.items():
            label, color, _ = style(name)
            G = int(runs[0]["metrics"]["generation"][-1])
            q = stack(runs, col)[:, -1]
            for k in rare:
                late = np.median(stack(runs, f"share_{k}")[:, G // 2 + 1 :].mean(axis=1)) / config.weights[k]
                ax.errorbar(
                    late + offsets[name],
                    np.mean(q),
                    yerr=np.std(q),
                    color=color,
                    marker=markers[k],
                    ms=7,
                    mec="black",
                    mew=0.5,
                    lw=0.8,
                    capsize=2,
                    label=label if k == rare[0] else None,
                    zorder=3,
                )
        floor = np.mean([quality_floor(runs, col) for runs in measured.values()])
        ax.axhline(floor, color="black", lw=1, ls=(0, (1, 3)))
        ax.annotate(
            f"real data ({floor:.2f})",
            (0.3, floor),
            xycoords=("axes fraction", "data"),
            ha="left",
            va="bottom",
            fontsize=9,
            xytext=(0, 2),
            textcoords="offset points",
        )
        ax.axvline(1.0, color="gray", lw=0.8)
        ax.set_xlabel(
            f"late share / true weight (generations {G // 2 + 1}-{G}, mean per seed, median across seeds;\n"
            "points shifted horizontally per condition for visibility)"
        )
        ax.set_ylabel(f"final {label_q}\n(generation {G}, mean ± std across seeds)")
        ax.set_xlim(-0.08, 1.08)
        ax.grid(alpha=0.3)
    axes[1].set_ylim(-0.03, 1.03)
    axes[0].set_title("true log-likelihood vs rare-data preservation", fontsize=10)
    axes[1].set_title("coverage vs rare-data preservation", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    shape = [
        plt.Line2D([], [], color="gray", marker=markers[k], ls="", mec="black", mew=0.5, label=cluster_title(config, k))
        for k in rare
    ]
    fig.suptitle(f"Quality vs rare-data preservation ({setting(measured)})")
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=3)
    fig.legend(
        handles + shape,
        labels + [h.get_label() for h in shape],
        loc="lower center",
        ncol=(len(labels) + len(shape) + 2) // 3,
        frameon=False,
        fontsize=8.5,
    )
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_density_coverage(conditions, out):
    """Median coverage and density over generations (where computed), one line per condition, with the floor."""
    measured = {name: runs for name, runs in conditions.items() if "density" in runs[0]["metrics"]}
    if not measured:
        print("skip density/coverage figure: no quality metrics")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, col in zip(axes, ("coverage", "density")):
        for name, runs in measured.items():
            label, color, ls = style(name)
            v = stack(runs, col)
            ok = ~np.all(np.isnan(v), axis=0)
            ax.plot(
                runs[0]["metrics"]["generation"][ok],
                np.nanmedian(v[:, ok], axis=0),
                color=color,
                ls=ls,
                lw=1.6,
                label=label,
            )
        floor = np.mean([quality_floor(runs, col) for runs in measured.values()])
        ax.axhline(floor, color="black", lw=1, ls=(0, (1, 3)), label=f"fresh real data ({floor:.3f})")
        ax.set_xlabel("generation")
        ax.set_ylabel(f"{col} (median across seeds)")
        ax.set_title(f"{col.capitalize()} (k = 5, 2,000 model samples vs 2,000 test points)", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Coverage and density over generations ({setting(measured)})")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=(len(labels) + 2) // 3, frameon=False, fontsize=8.5)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def filter_retention_table(table, out):
    """Save and print the filter-retention numbers."""
    if not table:
        return
    cats = list(next(iter(table.values())))
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition"] + cats)
        for name, ret in table.items():
            writer.writerow([name] + [f"{ret[c][0]:.3f}" for c in cats])
    print("Filter retention (share of candidates kept, per true cluster; last column: off-distribution):")
    print(
        "condition".ljust(32)
        + "".join(c.replace("cluster ", "c").replace("off-distribution", "off").ljust(8) for c in cats)
    )
    for name, ret in table.items():
        print(name.ljust(32) + "".join(f"{ret[c][0]:.3f}".ljust(8) for c in cats))


def noise_floor_table(conditions, out):
    """Quality metrics of 2,000 fresh real points vs the test subsample (mean over all runs), saved to out."""
    runs = [r for rs in conditions.values() for r in rs if "noise_floor_fresh_density" in r["samples"]]
    if not runs:
        return
    row = {"wasserstein2": float(np.mean([r["samples"]["noise_floor_fresh"] for r in runs]))}
    row.update({col: quality_floor(runs, col) for col, _ in QUALITY})
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow({k: f"{v:.4f}" for k, v in row.items()})
    print("Fresh real data (noise floor): " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()))


def main_exp4(conditions, config, args, hl, ex, rarest_two):
    """Experiment 4 figures and tables."""
    note = (
        "1% cluster: the six filter-only curves fall at generation 1 (keep 0.9 to 0.05, the others to 0) and "
        "overlap; 3% cluster: five overlap at 0 (all but keep 0.9)."
    )
    figure_a(conditions, config, args.figures / "fig_a_survival.png", ex, rarest_two, note=note)
    figure_a(conditions, config, args.figures / "fig_a_presence.png", ex, rarest_two, presence=True, note=note)
    figure_b(conditions, config, args.figures / "fig_b_shares.png", hl)
    table = figure_filter_retention(conditions, config, args.figures / "fig_c_filter_retention.png")
    figure_tradeoff(conditions, config, args.figures / "fig_d_quality_vs_rare.png")
    figure_density_coverage(conditions, args.figures / "fig_e_density_coverage.png")
    figure_c(conditions, args.figures / "fig_f_wasserstein.png")
    print(f"Saved figures to {args.figures}")
    summary_table(conditions, config, hl, ex, args.results / "summary.csv", quality=True)
    filter_retention_table(table, args.results / "retention.csv")
    noise_floor_table(conditions, args.results / "noise_floor.csv")
    print(
        f"Saved {args.results / 'summary.csv'}, {args.results / 'retention.csv'} and {args.results / 'noise_floor.csv'}"
    )


def rare_by_weight(config):
    """Rare clusters from the rarest up (1%, 3%, 7%)."""
    return sorted(config.rare_idx, key=lambda k: config.weights[k])


def figure_anchoring(conditions, config, out):
    """Median share / true weight of the retrieved bank points (top row) and the anchored training points (bottom
    row) per rare cluster over generations, one line per retrieval condition. Uniform retrieval keeps the bank's
    proportions; query retrieval only retrieves near the model's own samples."""
    anchored = {name: runs for name, runs in conditions.items() if "retrieved_comp_0" in runs[0]["metrics"]}
    if not anchored:
        print("skip anchoring figure: no retrieval conditions")
        return
    rare = rare_by_weight(config)
    fig, axes = plt.subplots(2, len(rare), figsize=(5.2 * len(rare), 7.6), sharex=True)
    for row, (prefix, what) in enumerate(
        (("retrieved_comp", "retrieved bank points"), ("anchored_comp", "anchored training points"))
    ):
        for ax, k in zip(axes[row], rare):
            for name, runs in anchored.items():
                label, color, ls = style(name)
                v = stack(runs, f"{prefix}_{k}")[:, 1:] / config.weights[k]
                ax.plot(
                    runs[0]["metrics"]["generation"][1:], np.median(v, axis=0), color=color, ls=ls, lw=1.6, label=label
                )
            ax.axhline(1.0, color="gray", lw=0.8)
            ax.set_title(f"{cluster_title(config, k)}: {what}", fontsize=10)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3)
            mark_over(ax)
        axes[row][0].set_ylabel(f"{what}:\nshare / true weight (median across seeds)")
    for ax in axes[-1]:
        ax.set_xlabel("generation")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(
        f"What retrieval brings into the training set ({setting(anchored)})\nUniform: bank points drawn "
        "uniformly; query: bank point nearest to a model sample. 1.0 = as common as in reality; above 1 = "
        "over-represented (shaded above 1.5).",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=(len(labels) + 1) // 2, frameon=False, fontsize=9)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_extinction(conditions, config, out, hl, ex):
    """Per condition and rare cluster: median half-life (censored seeds count as G), number of seeds in which the
    cluster never goes extinct, and the share of generations below the extinction threshold."""
    rare = rare_by_weight(config)
    names = list(conditions)
    y = np.arange(len(names))
    height = 0.8 / len(rare)
    colors = dict(zip(rare, ("#d62728", "#ff7f0e", "#1f77b4")))
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.42 * len(names) + 2.2), sharey=True)
    G = int(next(iter(conditions.values()))[0]["metrics"]["generation"][-1])
    for i, k in enumerate(rare):
        w = config.weights[k]
        hlv, never, frac = [], [], []
        for name in names:
            runs = conditions[name]
            h = [half_life(r["metrics"][f"share_{k}"] / w, hl) for r in runs]
            hlv.append(np.median([G + 1 if v is None else v for v in h]))
            never.append(sum(extinction(r["metrics"][f"share_{k}"], ex) is None for r in runs))
            frac.append(np.mean(stack(runs, f"share_{k}")[:, 1:] < ex))
        pos = y - 0.4 + height * (i + 0.5)
        kw = dict(height=height, color=colors[k], label=cluster_title(config, k))
        axes[0].barh(pos, hlv, **kw)
        axes[1].barh(pos, never, **kw)
        axes[2].barh(pos, frac, **kw)
    axes[0].axvline(G, color="gray", lw=0.8, ls=":")
    axes[0].set_xlabel(f"median half-life (generations; > {G} = never halved)")
    axes[1].set_xlabel(f"seeds in which the cluster never goes extinct (of {len(next(iter(conditions.values())))})")
    axes[2].set_xlabel(f"time extinct (share of generations with share < {ex:g})")
    axes[2].set_xlim(0, 1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([style(n)[0] for n in names])
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"Half-life and extinction of the rare clusters ({setting(conditions)}); half-life: share / true "
        f"weight <= {hl:g}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Results root for the default condition folders ("results/..." in the condition lists) and the reference points;
# set by --root (e.g. results_final for scripts/run_all.sh).
RESULTS_ROOT = "results"


def at_root(folder):
    """A default condition folder ("results/...") under RESULTS_ROOT, relative to the repository root."""
    folder = str(folder)
    return Path(RESULTS_ROOT + folder[len("results") :] if folder.startswith("results/") else folder)


def load_reference_points(config):
    """(label, runs, marker) for the Experiment 3 x values and the Experiment 4 conditions that have results."""
    out = []
    exp3 = ROOT / at_root("results/real_data_injection")
    for d in sorted(exp3.glob("x*"), key=lambda p: float(p.name[1:])):
        if any(d.glob("seed*")):
            out.append((f"Exp 3: {float(d.name[1:]):g}% fresh real", load_runs(d), "s"))
    for name, folder, *_ in EXP4_CONDITIONS:
        if name.startswith("quality") and any((ROOT / at_root(folder)).glob("seed*")):
            out.append((f"Exp 4: {style(name)[0]}", load_runs(ROOT / at_root(folder)), "^"))
    return out


Y_CAP = 3.0  # fig_g: late shares above this are drawn at the cap with their value written next to them


def figure_real_data(conditions, config, out, metric="log_dev"):
    """1% cluster vs total real points used (generation-0 training set + new real points; reused points are not new),
    one point per condition, with the Experiment 3 and 4 conditions; points at the same x are spread sideways.
    metric "log_dev": log deviation (median over seeds of log_deviation; 0 = exact, lower = better; loss and
    over-representation both count as bad), with no prevention as a reference line. metric "share": late share / true
    weight; values above Y_CAP are drawn at the cap and labelled."""
    k = rare_by_weight(config)[0]
    w = config.weights[k]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    def point(runs, name):
        G = int(runs[0]["metrics"]["generation"][-1])
        if metric == "log_dev":
            late = float(np.median(log_deviation(runs, k, w, G)))
        else:
            late = np.median(stack(runs, f"share_{k}")[:, G // 2 + 1 :].mean(axis=1)) / w
        new, _ = reused_and_new_real(name, runs)
        return float(runs[0]["metrics"]["real_samples_used"][0]) + new, late

    def draw(x, late, **kw):
        capped = metric == "share" and late > Y_CAP
        ax.scatter(x, min(late, Y_CAP) if capped else late, **kw)
        if capped:
            ax.annotate(f"{late:.1f} (off scale)", (x, Y_CAP), textcoords="offset points", xytext=(7, -3), fontsize=8)

    same = {}
    for name, runs in conditions.items():
        x, late = point(runs, name)
        same.setdefault(x, []).append((name, late))
    for x, items in same.items():
        for i, (name, late) in enumerate(items):
            label, color, _ = style(name)
            xj = x * 1.06 ** (i - (len(items) - 1) / 2)  # spread points that share an x
            draw(xj, late, color=color, marker="o", s=70, edgecolor="black", lw=0.5, label=label, zorder=3)
    at_start = []
    for label, runs, marker in load_reference_points(config):
        x, late = point(runs, label)
        if x == float(runs[0]["metrics"]["real_samples_used"][0]):  # no new real data: summarised in one label
            at_start.append((label, late))
            ax.scatter(x * 0.82, late, color="white", marker=marker, s=50, edgecolor="#555555", lw=1, zorder=2)
            continue
        ax.scatter(x, late, color="white", marker=marker, s=55, edgecolor="#555555", lw=1, zorder=2)
        ax.annotate(label, (x, late), textcoords="offset points", xytext=(6, -3), fontsize=7, color="#555555")
    if at_start:
        x0 = float(next(iter(conditions.values()))[0]["metrics"]["real_samples_used"][0])
        lo, hi = min(v for _, v in at_start), max(v for _, v in at_start)
        what = "log deviation" if metric == "log_dev" else "late share"
        values = f"{lo:.2f}" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f}-{hi:.2f}"
        ax.annotate(
            f"left of 1,000: {len(at_start)} Exp 3/4 conditions without new real data\n"
            f"(Exp 3 x = 0 and the Exp 4 filters), {what} {values}",
            (x0 * 0.82, hi),
            textcoords="offset points",
            xytext=(-10, -30 if metric == "log_dev" else 22),
            fontsize=7,
            color="#555555",
            ha="left",
        )
    ax.scatter([], [], color="white", marker="s", edgecolor="#555555", label="Experiment 3 (fresh real injection x)")
    ax.scatter([], [], color="white", marker="^", edgecolor="#555555", label="Experiment 4 (quality filtering)")
    ax.set_xscale("log")
    if metric == "log_dev":
        ax.axhline(0.0, color="gray", lw=0.8)
        if "no_prevention" in conditions:
            ref = point(conditions["no_prevention"], "no_prevention")[1]
            ax.axhline(ref, color="black", lw=1, ls=":", label=f"no prevention ({ref:.2f}; 6.91 = cluster absent)")
    else:
        ax.axhline(1.0, color="gray", lw=0.8)
    ax.set_xlabel(
        "total real points used per run (log scale): 1,000 at generation 0 + new real points\n"
        "(reused points, e.g. the retrieval bank, are not new; all retrieval and reuse conditions sit at 1,000,"
        " spread sideways)"
    )
    if metric == "log_dev":
        ax.set_ylabel(
            f"log deviation of the {cluster_title(config, k)}: median |log(share / true weight)|,\n"
            "generations 51-100, median across seeds (0 = exact, lower = better)"
        )
        ax.set_ylim(-0.15, 7.4)
    else:
        ax.set_ylabel(
            f"late share / true weight of the {cluster_title(config, k)}\n(generations 51-100, median across seeds)"
        )
        ax.set_ylim(-0.05, Y_CAP + 0.15)
    ax.grid(alpha=0.3)
    ax.set_title(
        f"Rare-data preservation vs real data used, Experiments 3, 4 and 6 ({setting(conditions)})", fontsize=10
    )
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def anchoring_table(conditions, folders, config, out):
    """Bank composition and retrieval shares per retrieval condition, saved and printed."""
    rare = rare_by_weight(config)
    rows = []
    for name, runs in conditions.items():
        if "retrieved_comp_0" not in runs[0]["metrics"]:
            continue
        infos = [json.loads((folders[name] / f"seed{r['seed']}" / "run_info.json").read_text()) for r in runs]
        counts = np.array([i["bank_counts"] for i in infos])
        G = int(runs[0]["metrics"]["generation"][-1])
        row = {"condition": name, "bank_m": infos[0]["bank_m"]}
        for k in rare:
            c = counts[:, k]
            row[f"bank_count_{k}"] = f"{np.median(c):g} [{c.min()}-{c.max()}]"
        for prefix in ("retrieved_comp", "anchored_comp"):
            for k in rare:
                v = stack(runs, f"{prefix}_{k}")[:, G // 2 + 1 :].mean(axis=1) / config.weights[k]
                row[f"late_{prefix}_{k}"] = f"{np.median(v):.2f}"
        row["n_distinct_bank"] = f"{np.mean(stack(runs, 'n_distinct_bank')[:, 1:]):.0f}"
        rows.append(row)
    if not rows:
        return
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Anchoring: bank points per rare cluster (median [min-max] over seeds); late (generations "
        f"{G // 2 + 1}-{G}) share / true weight of retrieved bank points and anchored points (median over seeds)"
    )
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    print("  ".join(k.ljust(widths[k]) for k in widths))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in widths))


def main_exp6(conditions, folders, config, args, hl, ex, rarest_two):
    """Experiment 6 figures and tables."""
    figure_a(conditions, config, args.figures / "fig_a_survival.png", ex, rarest_two)
    figure_a(conditions, config, args.figures / "fig_a_presence.png", ex, rarest_two, presence=True)
    figure_b(conditions, config, args.figures / "fig_b_shares.png", hl, over=True, cap={rare_by_weight(config)[0]: 2.0})
    figure_anchoring(conditions, config, args.figures / "fig_c_anchoring.png")
    figure_tradeoff(conditions, config, args.figures / "fig_d_quality_vs_rare.png")
    figure_extinction(conditions, config, args.figures / "fig_e_extinction.png", hl, ex)
    figure_c(conditions, args.figures / "fig_f_wasserstein.png", train_floor=True)
    figure_real_data(conditions, config, args.figures / "fig_g_real_data.png", metric="log_dev")
    figure_real_data(conditions, config, args.figures / "fig_g_real_data_share.png", metric="share")
    print(f"Saved figures to {args.figures}")
    summary_table(conditions, config, hl, ex, args.results / "summary.csv", quality=True, bank=True)
    anchoring_table(conditions, folders, config, args.results / "anchoring.csv")
    noise_floor_table(conditions, args.results / "noise_floor.csv")
    print(
        f"Saved {args.results / 'summary.csv'}, {args.results / 'anchoring.csv'} and {args.results / 'noise_floor.csv'}"
    )


def acceptance_summary(runs, config, generation=None):
    """{category: (median, 25%, 75%) across seeds} of the verification acceptance rate per true cluster, off-distribution
    and overall. Per seed: the mean over generations 1..G in which the category had candidates, or the value at one
    generation if given."""
    cats = {f"cluster {k}": f"accept_rate_{k}" for k in range(config.n_components)}
    cats.update({"off-distribution": "accept_rate_off", "overall": "accept_rate"})
    out = {}
    for cat, col in cats.items():
        v = stack(runs, col)
        per_seed = v[:, generation] if generation is not None else np.nanmean(v[:, 1:], axis=1)
        per_seed = per_seed[~np.isnan(per_seed)]
        out[cat] = (
            (float(np.median(per_seed)), float(np.percentile(per_seed, 25)), float(np.percentile(per_seed, 75)))
            if len(per_seed)
            else (np.nan, np.nan, np.nan)
        )
    return out


def figure_acceptance(conditions, config, out):
    """Grouped bars: share of candidates the verifiers accept per true cluster, off-distribution and overall, per
    verification condition; top: mean over all generations, bottom: generation 1 (before the model has drifted).
    Bars: median across seeds, whiskers: 25-75%."""
    verified = {name: runs for name, runs in conditions.items() if "accept_rate_0" in runs[0]["metrics"]}
    if not verified:
        print("skip acceptance figure: no verification conditions")
        return {}
    tables = {
        "all generations": {n: acceptance_summary(r, config) for n, r in verified.items()},
        "generation 1": {n: acceptance_summary(r, config, generation=1) for n, r in verified.items()},
    }
    cats = list(next(iter(tables["all generations"].values())))
    x = np.arange(len(cats))
    width = 0.8 / len(verified)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.6), sharex=True)
    for ax, (when, table) in zip(axes, tables.items()):
        for i, (name, acc) in enumerate(table.items()):
            label, color, _ = style(name)
            med = np.array([acc[c][0] for c in cats])
            err = np.array([[acc[c][0] - acc[c][1] for c in cats], [acc[c][2] - acc[c][0] for c in cats]])
            ax.bar(
                x - 0.4 + width * (i + 0.5),
                med,
                width,
                yerr=err,
                color=color,
                label=label,
                capsize=2,
                error_kw={"lw": 0.8},
            )
        ax.axvline(len(cats) - 2.5, color="gray", lw=0.8)
        ax.set_ylabel(f"share of candidates accepted\n({when})")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    names = [
        f"{c}\n(w={config.weights[int(c.split()[1])]:.3g}{', rare' if int(c.split()[1]) in config.rare_idx else ''})"
        if c.startswith("cluster")
        else c.replace("-", "-\n")
        for c in cats
    ]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[0].set_title(
        "Verification acceptance per true cluster (bars: median across seeds, whiskers: 25-75%; top: "
        "mean over the generations in which the cluster had candidates, bottom: generation 1) "
        f"({setting(verified)})",
        fontsize=10,
    )
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return tables


def acceptance_table(tables, out):
    """Save and print the acceptance per true cluster (median across seeds) for all generations and generation 1."""
    if not tables:
        return
    cats = list(next(iter(tables["all generations"].values())))
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "generations"] + cats)
        for when, table in tables.items():
            for name, acc in table.items():
                writer.writerow([name, when] + [f"{acc[c][0]:.3f}" for c in cats])
    for when, table in tables.items():
        print(f"Acceptance per true cluster ({when}; median across seeds; last columns: off-distribution, overall):")
        print(
            "condition".ljust(48)
            + "".join(c.replace("cluster ", "c").replace("off-distribution", "off")[:7].ljust(8) for c in cats)
        )
        for name, acc in table.items():
            print(name.ljust(48) + "".join(f"{acc[c][0]:.3f}".ljust(8) for c in cats))


def figure_verifier_coverage(conditions, folders, config, out, ex):
    """Fixed verifiers, one point per seed: late share / true weight (top), extinction generation (middle; never
    extinct drawn at G + 5) and generation-1 acceptance (bottom) of the rarest cluster against the number of its points in the original training set
    (= summed over the verifiers' disjoint parts; left) and against the number of verifiers with a fitted mean within
    3 true std of it (right)."""
    fixed = {
        name: runs
        for name, runs in conditions.items()
        if (folders[name] / f"seed{runs[0]['seed']}" / "run_info.json").exists()
        and "verifier_counts" in json.loads((folders[name] / f"seed{runs[0]['seed']}" / "run_info.json").read_text())
    }
    if not fixed:
        print("skip verifier coverage figure: no fixed-verifier conditions")
        return
    k = rare_by_weight(config)[0]
    w = config.weights[k]
    fig, axes = plt.subplots(3, 2, figsize=(13, 12.5), sharex="col")
    offsets = {name: 0.12 * (i - (len(fixed) - 1) / 2) for i, name in enumerate(fixed)}
    G = int(next(iter(fixed.values()))[0]["metrics"]["generation"][-1])
    for name, runs in fixed.items():
        label, color, _ = style(name)
        infos = [json.loads((folders[name] / f"seed{r['seed']}" / "run_info.json").read_text()) for r in runs]
        points = np.array([sum(part[k] for part in i["verifier_counts"]) for i in infos])
        covering = np.array([sum(c[k] for c in i["verifier_covers"]) for i in infos])
        late = stack(runs, f"share_{k}")[:, G // 2 + 1 :].mean(axis=1) / w
        ext = np.array([extinction(r["metrics"][f"share_{k}"], ex) for r in runs], dtype=object)
        ext = np.array([G + 5 if e is None else e for e in ext], dtype=float)
        accept1 = stack(runs, f"accept_rate_{k}")[:, 1]
        for col, xv in enumerate((points, covering)):
            for row, yv in enumerate((late, ext, accept1)):
                axes[row][col].scatter(
                    xv + offsets[name],
                    yv,
                    color=color,
                    s=28,
                    edgecolor="black",
                    lw=0.4,
                    label=label if (row, col) == (0, 0) else None,
                    zorder=3,
                )
    axes[0][0].set_ylabel(f"late share / true weight\n(generations {G // 2 + 1}-{G}, mean per seed)")
    axes[1][0].set_ylabel(f"extinction generation (share < {ex:g};\nnever extinct drawn at {G + 5})")
    axes[2][0].set_ylabel(f"share of the {w:.0%} cluster's candidates\naccepted in generation 1")
    axes[2][0].set_xlabel(f"points of the {w:.0%} cluster in the 1,000 training points (= over all verifiers' parts)")
    axes[2][1].set_xlabel(f"verifiers with a fitted mean within 3 true std of the {w:.0%} cluster")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.axhline(G + 5, color="gray", lw=0.8, ls=":")
    fig.suptitle(
        f"What fixed verifiers know about the {w:.0%} cluster, one point per seed ({setting(fixed)}); points "
        "shifted horizontally per condition",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main_exp5(conditions, folders, config, args, hl, ex, rarest_two):
    """Experiment 5 figures and tables."""
    figure_a(conditions, config, args.figures / "fig_a_survival.png", ex, rarest_two)
    figure_a(conditions, config, args.figures / "fig_a_presence.png", ex, rarest_two, presence=True)
    figure_b(conditions, config, args.figures / "fig_b_shares.png", hl, over=True, cap={rare_by_weight(config)[0]: 2.0})
    tables = figure_acceptance(conditions, config, args.figures / "fig_c_acceptance.png")
    comparison = {}
    if not args.conditions:  # the default set: add the Experiment 4 quality filters to the trade-off figure
        comparison = load_conditions([(name, at_root(folder)) for name, folder, *_ in EXP5_EXP4_COMPARISON])
    figure_tradeoff({**conditions, **comparison}, config, args.figures / "fig_d_quality_vs_rare.png")
    figure_c(conditions, args.figures / "fig_e_wasserstein.png", train_floor=True)
    figure_verifier_coverage(conditions, folders, config, args.figures / "fig_f_verifier_coverage.png", ex)
    print(f"Saved figures to {args.figures}")
    summary_table(
        conditions, config, hl, ex, args.results / "summary.csv", quality=True, bank=True, median_equilibrium=True
    )
    acceptance_table(tables, args.results / "acceptance.csv")
    noise_floor_table(conditions, args.results / "noise_floor.csv")
    print(
        f"Saved {args.results / 'summary.csv'}, {args.results / 'acceptance.csv'} and "
        f"{args.results / 'noise_floor.csv'}"
    )


def main():
    """Command line: figures and tables of one 2D strategy experiment (exp2, exp4, exp5 or exp6)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--experiment",
        choices=("exp2", "exp4", "exp5", "exp6"),
        default="exp2",
        help="default conditions and folders: exp2 (provenance), exp4 (quality filtering), exp5 "
        "(multi-agent verification) or exp6 (retrieval anchoring)",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        metavar="NAME=FOLDER",
        help="conditions to compare (default: the experiment's conditions that have results)",
    )
    parser.add_argument("--results", type=Path, default=None, help="where summary.csv and retention.csv go")
    parser.add_argument(
        "--figures", type=Path, default=None, help="default: figures_final/exp2_provenance or exp4_quality"
    )
    parser.add_argument("--half-life-threshold", type=float, default=HALF_LIFE_THRESHOLD)
    parser.add_argument("--extinction-threshold", type=float, default=EXTINCTION_THRESHOLD)
    parser.add_argument(
        "--root",
        default="results_final",
        help="results root that replaces results/ in the default condition folders, the reference "
        "points and the default --results (e.g. results_final)",
    )
    parser.add_argument("--figures-root", default="figures_final", help="figures root for the default --figures")
    args = parser.parse_args()
    global RESULTS_ROOT
    RESULTS_ROOT = args.root
    results, folder, default = {
        "exp2": (RESULTS, "exp2_provenance", CONDITIONS),
        "exp4": (EXP4_RESULTS, "exp4_quality", EXP4_CONDITIONS),
        "exp5": (EXP5_RESULTS, "exp5_verification", EXP5_CONDITIONS),
        "exp6": (EXP6_RESULTS, "exp6_retrieval", EXP6_CONDITIONS),
    }[args.experiment]
    args.results = args.results or ROOT / at_root(results.relative_to(ROOT))
    args.figures = args.figures or ROOT / args.figures_root / folder

    pairs = (
        [(c.split("=", 1)[0], Path(c.split("=", 1)[1])) for c in args.conditions]
        if args.conditions
        else [(name, at_root(folder)) for name, folder, *_ in default]
    )
    conditions = load_conditions(pairs)
    config = GMMConfig.from_dict(next(iter(conditions.values()))[0]["samples"])
    hl, ex = args.half_life_threshold, args.extinction_threshold
    rarest_two = sorted(config.rare_idx, key=lambda k: config.weights[k])[:2]
    args.figures.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    if args.experiment == "exp4":
        main_exp4(conditions, config, args, hl, ex, rarest_two)
        return
    if args.experiment == "exp5":
        folders = {name: (f if f.is_absolute() else ROOT / f) for name, f in pairs}
        main_exp5(conditions, folders, config, args, hl, ex, rarest_two)
        return
    if args.experiment == "exp6":
        folders = {name: (f if f.is_absolute() else ROOT / f) for name, f in pairs}
        main_exp6(conditions, folders, config, args, hl, ex, rarest_two)
        return

    figure_a(conditions, config, args.figures / "fig_a_survival.png", ex, rarest_two)
    figure_a(conditions, config, args.figures / "fig_a_presence.png", ex, rarest_two, presence=True)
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
