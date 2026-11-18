"""Figures and tables of multi-agent verification on Fashion-MNIST (Experiment 7, strategy 3).

Usage (from the repository root):
    python3 scripts/plot_fmnist.py --experiment verification
    python3 scripts/plot_fmnist_verification.py                 # the same

Reads results/fmnist/verification/<condition>/seed{N}/ (run_fmnist.py --strategy verification: metrics.csv,
run_info.json, verifiers.json, verification_examples.npz) and the baselines results/fmnist/no_prevention, fresh_real,
real_data_injection/x10 and quality_conf_keep0.5 (quality filtering, keep 50%; run on another computer, so
compared across seeds only), each if it exists. Writes to
results/fmnist/verification/:
  summary.csv     per condition and rare class (and the typical classes combined): half life, extinction, never
                  extinct, time extinct, late share (generations 11-20), late share relative to generation 0, log
                  deviation, equilibrium share (last 5 generations, median [25%, 75%] over seeds), final FID, coverage,
                  density and mean classifier confidence, new and reused real images, candidates drawn, cap reached,
                  median over seeds; rare shares by medians, never means,
  acceptance.csv  per condition and class (10 classes, off distribution, overall): acceptance at generation 1 and the
                  mean over all generations (per seed over the generations in which the class had candidates; median
                  over seeds),
and, at 300 dpi, to figures/fmnist/verification/:
  fig_a_survival.png            survival (not yet extinct) and presence (present in that generation) of Trouser and
                                Bag, one line per condition,
  fig_b_shares.png              median share / true weight of each rare class, perfect model reference dotted,
  fig_c_acceptance.png          acceptance per class per condition, generation 1 and the mean over all generations,
                                and overall acceptance over generations,
  fig_d_quality_vs_rare.png     final coverage and final mean classifier confidence against the late share of Trouser
                                and Bag, one point per condition (verification and baselines),
  fig_e_fid.png                 FID over generations with both noise floors,
  fig_f_verifier_knowledge.png  per seed and fixed verifier: acceptance of generated Trouser images at generation 1
                                against the verifier's accuracy on real Trouser test images and against the number
                                of trousers in its training part,
  fig_g_rejected.png            seed 0, main condition: accepted and rejected candidates per rare class at
                                generations 1 and 10.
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

from scripts.plot_fmnist import REF_COLOR, class_summary, class_title, draw_tile, load_runs, stack  # noqa: E402
from scripts.plot_fmnist_injection import (  # noqa: E402
    EQUILIBRIUM_WINDOW,
    equilibrium,
    norm,
    quartiles,
    rare_panels,
)
from scripts.plot_no_prevention import (  # noqa: E402
    EXTINCTION_THRESHOLD,
    HALF_LIFE_THRESHOLD,
    extinction,
)
from src.fmnist_data import CLASS_NAMES, FMNISTConfig  # noqa: E402

RESULTS = ROOT / "results" / "fmnist"
FIGURES = ROOT / "figures" / "fmnist" / "verification"
MAIN = "fixed_k3_majority_q0.05"
# (key, folder relative to results/fmnist, label, colour, line style). Verification conditions solid (main in purple,
# the rules in their own hues, + 10% real data dash-dot); baselines dashed, in their stage 1 / strategy 1 colours.
CONDITIONS = [
    ("majority", f"verification/{MAIN}", "fixed, majority (main)", "#8a3ffc", "-"),
    ("all", "verification/fixed_k3_all_q0.05", "fixed, all", "#c2185b", "-"),
    ("any", "verification/fixed_k3_any_q0.05", "fixed, any", "#d68a1a", "-"),
    ("majority_real", f"verification/{MAIN}_real0.1", "fixed, majority + 10% real", "#8a3ffc", "-."),
    ("peer", "verification/peer_k3_majority_q0.05", "peer, majority", "#6b6b6b", "-"),
    ("no_prevention", "no_prevention", "no prevention", "#eb6834", "--"),
    ("injection", "real_data_injection/x10", "10% real data, no verification", "#1baf7a", "--"),
    ("quality", "quality_conf_keep0.5", "quality filter, keep 50%", "#555555", ":"),
    ("fresh_real", "fresh_real", "fresh real data", "#2a78d6", "--"),
]
VERIFICATION = ("majority", "all", "any", "majority_real", "peer")
STYLE = {key: (label, color, ls) for key, _, label, color, ls in CONDITIONS}
OFF = "off"


def load_conditions(results, verification_root=None):
    """{key: runs} for every condition with results; verification_root replaces results/fmnist/verification."""
    out = {}
    for key, folder, *_ in CONDITIONS:
        path = results / folder
        if verification_root is not None and folder.startswith("verification/"):
            path = verification_root / folder.split("/", 1)[1]
        runs = load_runs(path) if path.exists() else []
        if runs:
            out[key] = runs
            for r in runs:
                v = r["dir"] / "verifiers.json"
                r["verifiers"] = json.loads(v.read_text()) if v.exists() else None
    return out


def setting(conds):
    """One-line description of n, seeds and G, for figure titles."""
    seeds = sorted({len(r) for k, r in conds.items() if k in VERIFICATION})
    G = int(next(iter(conds.values()))[0]["metrics"]["generation"][-1])
    return f"n = 10,000 per generation, {'/'.join(map(str, seeds))} seeds, G = {G}"


def col_or_nan(runs, col):
    """(seeds, generations) array of a column, NaN for runs that do not log it."""
    return np.array([r["metrics"].get(col, np.full(len(r["metrics"]["generation"]), np.nan)) for r in runs])


# ------------------------------------------------------------------------------------------------ tables


def acceptance_table(conds, out):
    """acceptance.csv: per condition and class, generation 1 and the mean over all generations (median over seeds)."""
    rows = []
    classes = [*range(10), OFF, "overall"]
    for key in VERIFICATION:
        if key not in conds:
            continue
        runs = conds[key]
        for c in classes:
            col = "accept_rate" if c == "overall" else f"accept_rate_{c}"
            v = col_or_nan(runs, col)[:, 1:]
            with np.errstate(all="ignore"):
                per_seed_mean = np.nanmean(v, axis=1)
            rows.append(
                {
                    "condition": key,
                    "folder": runs[0]["dir"].parent.name,
                    "class": c,
                    "name": CLASS_NAMES[c] if isinstance(c, int) else c,
                    "generation_1": f"{np.nanmedian(v[:, 0]):.3f}" if np.any(np.isfinite(v[:, 0])) else "",
                    "all_generations": (
                        f"{np.nanmedian(per_seed_mean):.3f}" if np.any(np.isfinite(per_seed_mean)) else ""
                    ),
                    "seeds": len(runs),
                }
            )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summary_table(conds, config, out, hl=HALF_LIFE_THRESHOLD, ex=EXTINCTION_THRESHOLD):
    """Write the verification summary.csv: per condition and class, survival, shares, real data, quality."""
    rows = []
    for key, runs in conds.items():
        G = int(runs[0]["metrics"]["generation"][-1])
        late_from = G // 2 + 1
        final = {c: np.median(stack(runs, c)[:, -1]) for c in ("fid", "coverage", "density", "mean_confidence")}
        new_real = np.median(stack(runs, "new_real_used")[:, -1])
        reused = (
            np.median(np.nansum(col_or_nan(runs, "reused_real_verifiers")[:, 1:2], axis=1))
            if key in VERIFICATION
            else np.median(stack(runs, "reused_real_used")[:, -1])
        )
        cand = np.median(np.nansum(col_or_nan(runs, "n_candidates")[:, 1:], axis=1))
        cap = int(np.nansum(col_or_nan(runs, "cap_reached")[:, 1:]))
        for k in rare_panels(config) + ["typical"]:
            w = config.weights[list(config.typical_idx)].sum() if k == "typical" else config.weights[k]
            s = class_summary(stack(runs, "typical_share" if k == "typical" else f"share_{k}"), w, hl, ex)
            eq = quartiles(equilibrium(runs, k, config))
            rows.append(
                {
                    "condition": key,
                    "label": STYLE[key][0],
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
                    "new_real_used": f"{new_real:.0f}",
                    "reused_real": f"{reused:.0f}",
                    "candidates_drawn": f"{cand:.0f}" if key in VERIFICATION else "",
                    "cap_reached_generations": cap if key in VERIFICATION else "",
                    "final_fid": f"{final['fid']:.2f}",
                    "final_coverage": f"{final['coverage']:.3f}",
                    "final_density": f"{final['density']:.3f}",
                    "final_confidence": f"{final['mean_confidence']:.3f}",
                }
            )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    print("  ".join(k.ljust(widths[k]) for k in widths))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in widths))
    return rows


# ------------------------------------------------------------------------------------------------ figures


def _finish(fig, out):
    """Lay out, save at 300 dpi and close a figure."""
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def _legend_below(fig, axes, ncol=4):
    """One legend for all panels, below the figure."""
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=8, frameon=False)


def figure_survival(conds, config, out, ex=EXTINCTION_THRESHOLD):
    """Figure: survival and presence of Bag and Trouser per condition."""
    classes = [k for k in rare_panels(config) if config.weights[k] <= 0.03]  # Bag, Trouser
    fig, axes = plt.subplots(
        2, len(classes), figsize=(5.2 * len(classes), 7.2), sharex=True, sharey=True, squeeze=False
    )
    for j, k in enumerate(classes):
        for i, (key, runs) in enumerate(conds.items()):
            label, color, ls = STYLE[key]
            # Lines that coincide (identical survival) stay visible: earlier conditions are drawn thicker, underneath.
            lw = 1.6 + 2.4 * (len(conds) - 1 - i) / max(len(conds) - 1, 1)
            share = stack(runs, f"share_{k}")
            G = share.shape[1] - 1
            firsts = [extinction(r, ex) for r in share]
            alive = [np.mean([f is None or f > g for f in firsts]) for g in range(G + 1)]
            present = (share >= ex).mean(axis=0)
            axes[0, j].step(range(G + 1), alive, where="post", color=color, ls=ls, lw=lw, label=label, alpha=0.9)
            axes[1, j].plot(range(G + 1), present, color=color, ls=ls, lw=lw, label=label, alpha=0.9)
        axes[0, j].set_title(f"{class_title(config, k)}: survival", fontsize=10)
        axes[1, j].set_title(f"{class_title(config, k)}: presence", fontsize=10)
        axes[1, j].set_xlabel("generation")
    axes[0, 0].set_ylabel("fraction of seeds not yet extinct")
    axes[1, 0].set_ylabel("fraction of seeds with the class present")
    for ax in axes.flat:
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _legend_below(fig, axes, ncol=3)
    fig.suptitle(
        f"Multi-agent verification: survival and presence of the rarest classes (extinct / absent: share < "
        f"{ex:g}; {setting(conds)})",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_shares(conds, config, reference, out):
    """Figure: share / true weight of each rare class over generations per condition."""
    rare = rare_panels(config)
    fig, axes = plt.subplots(1, len(rare), figsize=(4.6 * len(rare), 4.4), squeeze=False)
    for ax, k in zip(axes[0], rare):
        for key, runs in conds.items():
            label, color, ls = STYLE[key]
            v = norm(runs, k, config)
            ax.plot(np.arange(v.shape[1]), np.median(v, axis=0), color=color, ls=ls, lw=1.8, label=label)
        ref = reference["share_over_weight"][k]
        ax.axhline(ref, color=REF_COLOR, ls=":", lw=1.2, label="perfect model reference")
        ax.set_title(class_title(config, k), fontsize=10)
        ax.set_xlabel("generation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("share / true weight (median over seeds)")
    _legend_below(fig, axes, ncol=4)
    fig.suptitle(f"Multi-agent verification: share of each rare class / true weight ({setting(conds)})", fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_acceptance(conds, out):
    """Figure: acceptance per class at generation 1 and over all generations, overall acceptance."""
    keys = [k for k in VERIFICATION if k in conds]
    classes = [*range(10), OFF]
    names = [CLASS_NAMES[c] if c != OFF else "off distribution" for c in classes]
    fig, axes = plt.subplots(3, 1, figsize=(11, 10.5))
    width = 0.8 / max(len(keys), 1)
    for ax, gen1, title in (
        (axes[0], True, "generation 1 (first verification, samples of the first VAE)"),
        (
            axes[1],
            False,
            "mean over all generations (per seed, generations with candidates of the class; median over seeds)",
        ),
    ):
        for i, key in enumerate(keys):
            label, color, ls = STYLE[key]
            vals = []
            for c in classes:
                v = col_or_nan(conds[key], f"accept_rate_{c}")[:, 1:]
                with np.errstate(all="ignore"):
                    vals.append(np.nanmedian(v[:, 0]) if gen1 else np.nanmedian(np.nanmean(v, axis=1)))
            pos = np.arange(len(classes)) + (i - (len(keys) - 1) / 2) * width
            ax.bar(
                pos,
                vals,
                width * 0.9,
                color=color,
                alpha=0.85 if ls == "-" else 0.45,
                hatch="//" if ls != "-" else None,
                edgecolor="white",
                lw=0.5,
                label=label,
            )
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(names, fontsize=8)
        for t, c in zip(ax.get_xticklabels(), classes):
            if c in (1, 8, 9):
                t.set_fontweight("bold")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("share of candidates accepted")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, axis="y")
    for key in keys:
        label, color, ls = STYLE[key]
        v = col_or_nan(conds[key], "accept_rate")
        g = np.arange(v.shape[1])
        axes[2].plot(g[1:], np.nanmedian(v[:, 1:], axis=0), color=color, ls=ls, lw=1.8, marker="o", ms=3, label=label)
    axes[2].set_xlabel("generation (whose training set was verified)")
    axes[2].set_ylabel("overall acceptance (median over seeds)")
    axes[2].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[2].set_title("overall acceptance over generations", fontsize=10)
    axes[2].grid(alpha=0.25)
    _legend_below(fig, axes, ncol=len(keys))
    fig.suptitle(
        f"Multi-agent verification: acceptance per class\n(classes as labelled by the evaluation classifier; "
        f"rare classes in bold; {setting(conds)})",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_quality_vs_rare(conds, config, out):
    """Figure: final coverage and confidence against the late share of Trouser and Bag."""
    late = {}
    for key, runs in conds.items():
        G = int(runs[0]["metrics"]["generation"][-1])
        late[key] = {k: float(np.median(norm(runs, k, config)[:, G // 2 + 1 :].mean(axis=1))) for k in (1, 8)}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, (col, ylabel) in enumerate(
        (("coverage", "final coverage"), ("mean_confidence", "final mean classifier confidence"))
    ):
        for j, k in enumerate((1, 8)):
            ax = axes[i, j]
            for key, runs in conds.items():
                label, color, ls = STYLE[key]
                y = float(np.median(stack(runs, col)[:, -1]))
                marker = ("D" if key == "majority_real" else "o") if key in VERIFICATION else "s"
                ax.scatter(
                    late[key][k], y, s=70, color=color, marker=marker, edgecolor="white", lw=1.5, zorder=3, label=label
                )
            ax.set_xlabel(f"late share / true weight of {CLASS_NAMES[k]} (generations 11-20, median)")
            ax.set_ylabel(ylabel + " (median)")
            ax.grid(alpha=0.25)
    _legend_below(fig, axes, ncol=3)
    fig.suptitle(
        f"Quality against rare classes, one point per condition (circles and diamond: verification, squares: "
        f"baselines)\n{setting(conds)}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def figure_fid(conds, out):
    """Figure: FID over generations per condition, with the noise floor."""
    floors = next(iter(conds.values()))[0]["info"].get("noise_floors", {})
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, runs in conds.items():
        label, color, ls = STYLE[key]
        q25, med, q75 = quartiles(stack(runs, "fid"))
        g = np.arange(len(med))
        if key in VERIFICATION:
            ax.fill_between(g, q25, q75, color=color, alpha=0.15, lw=0)
        ax.plot(g, med, color=color, ls=ls, lw=1.8, label=label)
    for name, ls, text in (
        ("fresh_fid", ":", "10,000 fresh real images"),
        ("train_fid", "-.", "generation-0 training set"),
    ):
        if name in floors:
            ax.axhline(floors[name], color=REF_COLOR, ls=ls, lw=1.2, label=f"noise floor: {text} ({floors[name]:.2f})")
    ax.set_xlabel("generation")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("FID on classifier features (lower = closer to real)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_title(
        f"Multi-agent verification: FID (median, verification shaded 25% to 75%)\n{setting(conds)}", fontsize=10
    )
    _finish(fig, out)


def figure_verifier_knowledge(conds, out, k=1):
    """Figure: per fixed verifier, acceptance of class k against its accuracy and training count."""
    key = "majority" if "majority" in conds else next(c for c in VERIFICATION if c in conds)
    pts = []
    for r in conds[key]:
        if not r.get("verifiers"):
            continue
        for j, v in enumerate(r["verifiers"]["fixed"]):
            acc = v.get("test_accuracy_per_class", [np.nan] * 10)[k]
            count = v["train_counts"][k] + v["held_counts"][k]
            accept = r["metrics"].get(f"verifier_accept_{j}_class{k}", [np.nan, np.nan])[1]
            pts.append((r["seed"], j, acc, count, accept))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    if pts:
        p = np.array(pts, dtype=float)
        for ax, col, xlabel in (
            (axes[0], 2, f"verifier accuracy on real\n{CLASS_NAMES[k]} test images"),
            (axes[1], 3, f"{CLASS_NAMES[k]} images in the verifier's part\n(training + held out)"),
        ):
            sc = ax.scatter(p[:, col], p[:, 4], c=p[:, 0], cmap="viridis", s=60, edgecolor="white", lw=1, zorder=3)
            ax.set_xlabel(xlabel)
            ax.grid(alpha=0.25)
        fig.colorbar(sc, ax=axes, label="seed", shrink=0.8)
    axes[0].set_ylabel(f"share of generated {CLASS_NAMES[k]} candidates\nthis verifier accepts at generation 1")
    fig.suptitle(f"What fixed verifiers know: one point per seed and verifier ({STYLE[key][0]})", fontsize=10)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_rejected(conds, config, out, seed=0, generations=(1, 10)):
    """Figure: accepted and rejected candidates per rare class at the given generations (one seed)."""
    key = "majority" if "majority" in conds else next(c for c in VERIFICATION if c in conds)
    run = next((r for r in conds[key] if r["seed"] == seed), None)
    path = run["dir"] / "verification_examples.npz" if run else None
    ex = np.load(path) if path and path.exists() else {}
    rare = rare_panels(config)
    fig, axes = plt.subplots(
        len(rare), 2 * len(generations), figsize=(3.0 * 2 * len(generations), 3.3 * len(rare)), squeeze=False
    )
    for i, k in enumerate(rare):
        for j, g in enumerate(generations):
            for h, name in enumerate(("accepted", "rejected")):
                imgs = ex[f"gen{g}_class{k}_{name}"] if f"gen{g}_class{k}_{name}" in ex else []
                draw_tile(
                    axes[i, 2 * j + h],
                    imgs[:32],
                    ncol=8,
                    title=f"generation {g}, {name} ({min(len(imgs), 32)} shown)",
                    empty="none",
                )
        axes[i, 0].set_ylabel(class_title(config, k), fontsize=10)
        axes[i, 0].yaxis.label.set_visible(True)
    fig.suptitle(
        f"Candidates the evaluation classifier labels as each rare class: accepted and rejected by the "
        f"committee ({STYLE[key][0]}, seed {seed}; at most 32 shown)",
        fontsize=10,
    )
    _finish(fig, out)


def main(argv=None):
    """Command line: verification figures, summary and acceptance tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument(
        "--verification-results",
        type=Path,
        default=None,
        help="folder with the verification conditions (default: <results>/verification)",
    )
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--classifier", type=Path, default=RESULTS / "classifier")
    parser.add_argument(
        "--tables",
        type=Path,
        default=None,
        help="where summary.csv and acceptance.csv go (default: the verification results folder)",
    )
    args = parser.parse_args(argv)
    conds = load_conditions(args.results, args.verification_results)
    if not any(k in conds for k in VERIFICATION):
        raise SystemExit("no verification runs found")
    G = min(int(runs[0]["metrics"]["generation"][-1]) for k, runs in conds.items() if k in VERIFICATION)
    for key in list(conds):  # cut the baselines to the verification runs' length (pilots)
        for r in conds[key]:
            r["metrics"] = {c: v[: G + 1] for c, v in r["metrics"].items()}
    for key, runs in conds.items():
        print(f"{key}: {len(runs)} seeds from {runs[0]['dir'].parent}")
    config = FMNISTConfig.from_dict(next(iter(conds.values()))[0]["info"]["config"])
    clf = json.loads((args.classifier / "classifier.json").read_text())
    reference = {"share_over_weight": np.asarray(clf["reference_share_over_weight"])}
    tables = args.tables or args.verification_results or args.results / "verification"
    tables.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    summary_table(conds, config, tables / "summary.csv")
    acceptance_table(conds, tables / "acceptance.csv")
    figure_survival(conds, config, args.figures / "fig_a_survival.png")
    figure_shares(conds, config, reference, args.figures / "fig_b_shares.png")
    figure_acceptance(conds, args.figures / "fig_c_acceptance.png")
    figure_quality_vs_rare(conds, config, args.figures / "fig_d_quality_vs_rare.png")
    figure_fid(conds, args.figures / "fig_e_fid.png")
    figure_verifier_knowledge(conds, args.figures / "fig_f_verifier_knowledge.png")
    figure_rejected(conds, config, args.figures / "fig_g_rejected.png")
    print(f"Saved tables to {tables} and figures to {args.figures}")


if __name__ == "__main__":
    main()
