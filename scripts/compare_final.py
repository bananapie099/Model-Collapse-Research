"""Compare the final rerun with the previous runs, condition by condition.

Usage (from the repository root):
    python scripts/compare_final.py --new results_final --old archive/results_2d_previous --out docs/final_vs_previous.md

For every condition that exists in both, per seed: late share / true weight (mean over generations 51-G) and time
extinct (share of generations 1-G with share < 0.001) of the 1% and 3% clusters, final Wasserstein-2 and final
coverage. The table gives the median over seeds, old -> new, and the two-sided Mann-Whitney U test of old vs new
(the seeds are not paired: the runs were made in different environments, so a seed does not give the same path).
"""

import argparse
import csv
import json
import warnings
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

W = {5: 0.01, 4: 0.03}  # 1% and 3% clusters
EXTINCT = 0.001
# (experiment title, old folder, new folder, conditions); a condition is "name" or "old name=new name". Experiment 2
# used Experiment 1's no-prevention run, so it is compared only once (under Experiment 1).
EXPERIMENTS = [
    ("Experiment 1: no prevention", "", "", ["no_prevention", "no_prevention_rarest0.005"]),
    (
        "Experiment 2: provenance filtering",
        "exp2_provenance",
        "exp2_provenance",
        [
            "provenance_symmetric_acc0.5",
            "provenance_symmetric_acc0.8",
            "provenance_symmetric_acc0.95",
            "provenance_symmetric_acc1",
            "provenance_biased_acc0.95",
            "provenance_trained",
            "real_injection0.95=real_data_injection0.95",
            "fresh_real",
        ],
    ),
    (
        "Experiment 3: real data injection",
        "real_data_injection",
        "real_data_injection",
        ["x0", "x5", "x10", "x25", "x100"],
    ),
    (
        "Experiment 4: quality filtering",
        "exp4_quality",
        "exp4_quality",
        [
            "no_prevention",
            "quality_self_keep0.9",
            "quality_self_keep0.75",
            "quality_self_keep0.5",
            "quality_self_keep0.25",
            "quality_reference_keep0.75",
            "quality_reference_keep0.5",
            "quality_self_keep0.5_real0.1",
            "real_data_injection0.1",
            "fresh_real",
        ],
    ),
    (
        "Experiment 5: multi-agent verification",
        "exp5_verification",
        "exp5_verification",
        [
            "no_prevention",
            "verification_fixed_k3_all_q0.05",
            "verification_fixed_k3_majority_q0.05",
            "verification_fixed_k3_any_q0.05",
            "verification_fixed_k5_majority_q0.05",
            "verification_peer_k3_all_q0.05",
            "verification_peer_k3_majority_q0.05",
            "verification_fixed_k3_majority_q0.2",
            "verification_fixed_k3_majority_q0.05_real0.1",
            "quality_self_keep0.5",
            "real_data_injection0.1",
            "fresh_real",
        ],
    ),
    (
        "Experiment 6: retrieval anchoring",
        "exp6_retrieval",
        "exp6_retrieval",
        [
            "no_prevention",
            "retrieval_uniform_m500_frac0.25_s0.5",
            "retrieval_uniform_m500_frac0.1_s0.5",
            "retrieval_uniform_m100_frac0.25_s0.5",
            "retrieval_uniform_m500_frac0.25_s0",
            "retrieval_uniform_m1000_frac0.25_s0",
            "retrieval_query_m500_frac1_alpha0.5_s0.5",
            "retrieval_query_m500_frac1_alpha1_s0.5",
            "retrieval_query_m500_frac0.25_alpha0.5_s0.5",
            "real_reuse_injection0.25",
            "real_reuse_injection0.25_bank500",
            "real_data_injection0.25",
            "fresh_real",
        ],
    ),
]
METRICS = [
    ("late_5", "1% late share"),
    ("extinct_5", "1% time extinct"),
    ("late_4", "3% late share"),
    ("extinct_4", "3% time extinct"),
    ("w2", "final W2"),
    ("coverage", "final coverage"),
]


def per_seed(folder):
    """{metric: array over seeds} for a condition folder (None for a metric that was not measured)."""
    seeds = sorted(folder.glob("seed*"), key=lambda p: int(p.name[4:]))
    rows = [list(csv.DictReader(open(s / "metrics.csv"))) for s in seeds]
    col = lambda name: np.array([[float(r[name]) for r in rs] for rs in rows])  # noqa: E731
    out = {}
    G = len(rows[0]) - 1
    for k, w in W.items():
        share = col(f"share_{k}")
        out[f"late_{k}"] = share[:, G // 2 + 1 :].mean(axis=1) / w
        out[f"extinct_{k}"] = (share[:, 1:] < EXTINCT).mean(axis=1)
    out["w2"] = col("wasserstein2")[:, -1]
    out["coverage"] = col("coverage")[:, -1] if "coverage" in rows[0][0] else None
    return out


def cell(old, new):
    """'old -> new (p = ...)' with medians over seeds."""
    if old is None or new is None:
        return (
            "not measured"
            if new is None and old is None
            else (f"– → {np.median(new):.2f}" if old is None else f"{np.median(old):.2f} → –")
        )
    if np.array_equal(np.unique(old), np.unique(new)) and len(np.unique(old)) == 1:
        p = "identical"
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = f"p = {mannwhitneyu(old, new, alternative='two-sided').pvalue:.2f}"
    return f"{np.median(old):.2f} → {np.median(new):.2f} ({p})"


def environment(folder):
    """Short description of where an old run was made, from its run_info.json / condition.json if recorded."""
    info = folder / "seed0" / "run_info.json"
    if info.exists() and "reused_from" in json.loads(info.read_text()):
        return f"copied from {json.loads(info.read_text())['reused_from']}"
    return ""


def main():
    """Command line: write the old-vs-final comparison (Markdown) for every experiment."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", type=Path, default=Path("results_final"))
    parser.add_argument("--old", type=Path, default=Path("archive/results_2d_previous"))
    parser.add_argument("--out", type=Path, default=Path("docs/final_vs_previous.md"))
    args = parser.parse_args()

    lines = [
        f"# Final rerun vs previous runs ({date.today():%d %b %Y})",
        "",
        f"Generated by `scripts/compare_final.py --new {args.new} --old {args.old}`. Each cell: median over the "
        "seeds of the previous run → median of the final rerun, and the two-sided Mann-Whitney U test of the "
        'two sets of seeds ("identical": every seed has the same value in both, e.g. 0% time extinct). Late '
        "share = share / true weight averaged over generations 51-100 (1.0 = as common as in reality); time "
        "extinct = share of generations with share < 0.001; W2 and coverage at generation 100. The seeds are not "
        "paired: the previous runs were made with other computers or library versions, so the same seed does not "
        "follow the same path.",
        "",
    ]
    tests = significant = 0
    for title, old_dir, new_dir, names in EXPERIMENTS:
        lines += [
            f"## {title}",
            "",
            "| condition | " + " | ".join(label for _, label in METRICS) + " |",
            "|---" * (len(METRICS) + 1) + "|",
        ]
        for name in names:
            old_name, new_name = name.split("=") if "=" in name else (name, name)
            old_folder, new_folder = args.old / old_dir / old_name, args.new / new_dir / new_name
            if not any(old_folder.glob("seed*")) or not any(new_folder.glob("seed*")):
                lines.append(f"| {name} | " + " | ".join(["missing"] * len(METRICS)) + " |")
                continue
            old, new = per_seed(old_folder), per_seed(new_folder)
            cells = [cell(old[m], new[m]) for m, _ in METRICS]
            for c in cells:
                if "p = " in c:
                    tests += 1
                    significant += float(c.split("p = ")[1].rstrip(")")) < 0.05
            label = name.replace("=", " → ")
            note = environment(old_folder)
            lines.append(f"| {label}{' (' + note + ')' if note else ''} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## Summary",
        "",
        f"{significant} of {tests} tests give p < 0.05; about {0.05 * tests:.0f} are expected by chance alone "
        "if the old and new runs come from the same distribution (no correction for multiple tests).",
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    print(f"wrote {args.out}: {significant} of {tests} tests with p < 0.05")


if __name__ == "__main__":
    main()
