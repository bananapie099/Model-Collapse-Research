"""One summary table for every Experiment 7 (Fashion-MNIST) condition, from the three per-experiment summary files.

Usage (from the repository root):
    python3 scripts/combine_fmnist_summary.py

Reads, without changing them:
  results/fmnist/summary.csv                       no_prevention, fresh_real, provenance, quality, retrieval, reuse
                                                   (scripts/plot_fmnist.summary_table),
  results/fmnist/real_data_injection/summary.csv   one block per x (scripts/plot_fmnist_injection.py),
  results/fmnist/verification/summary.csv          the four verification conditions, plus copies of no_prevention,
                                                   fresh_real and 10% injection (scripts/plot_fmnist_verification.py),
and writes results/fmnist/summary_all.csv: one row per (condition, class) for Trouser, Bag, Ankle boot and the typical
classes combined, where the source file has that row. It is the input for the cross-strategy figures.

Rules:
  - Each condition is taken from its own experiment's file only. The copies are dropped: x = 0 and x = 1 of the
    injection file and the no_prevention, fresh_real and injection rows of the verification file. So no_prevention and
    fresh_real have no "typical combined" row here, because summary.csv has none.
  - A cell is left empty when the source file has no such value. Nothing is filled in or recomputed.
  - Column mapping: log_dev_gen11_20 -> log_deviation_gen11_20; real_samples_used (summary.csv) and real_images_used
    (injection file) -> real_used_total (all real images in the training sets of generations 0 to 20, the 10,000 of
    generation 0 included; the injection file has no new/reused split); reused_real (verification file) ->
    reused_real_used (there: the generation-0 images the fixed verifiers were trained on; the verification file has
    no total).
  - computer: "M1" or "WSL" from the "computer" field of the runs' run_info.json where it exists (quality, retrieval,
    reuse), otherwise from the docs (README Testbed 2: stage 1, injection and verification ran on the WSL2 computer;
    docs/google_doc_updates.md, provenance section: Apple M1).

Prints the table sorted by Trouser late share (highest first).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fmnist"

COLUMNS = ["condition", "strategy", "class", "name", "true_weight", "seeds", "half_life", "extinction",
           "never_extinct", "time_extinct", "late_share_gen11_20", "late_share_rel_gen0_gen11_20",
           "log_deviation_gen11_20", "final_fid", "final_coverage", "final_density", "new_real_used",
           "reused_real_used", "real_used_total", "computer"]
CLASSES = ["1", "8", "9", "typical"]  # Trouser, Bag, Ankle boot, typical combined

# condition in results/fmnist/summary.csv -> strategy
MAIN = {"no_prevention": "no prevention",
        "fresh_real": "fresh real data",
        "provenance_trained_r0.5": "provenance filtering",
        "quality_conf_keep0.5": "quality filtering",
        "retrieval_uniform_m10000_frac0.25_s0.5": "retrieval anchoring",
        "real_reuse_injection0.25": "direct reuse"}
# x in real_data_injection/summary.csv -> condition (x = 0 and x = 1 are the no_prevention and fresh_real runs)
INJECTION = {0.05: "real_data_injection0.05", 0.1: "real_data_injection0.1",
             0.25: "real_data_injection0.25", 0.5: "real_data_injection0.5"}
# condition in verification/summary.csv -> condition (the folder name under verification/, prefixed)
VERIFICATION = {"majority": "verification_fixed_k3_majority_q0.05",
                "majority_real": "verification_fixed_k3_majority_q0.05_real0.1",
                "all": "verification_fixed_k3_all_q0.05",
                "any": "verification_fixed_k3_any_q0.05"}
# computer for the runs whose run_info.json has no "computer" field (see the docstring for the sources)
COMPUTER_FROM_DOCS = {"no_prevention": "WSL", "fresh_real": "WSL", "provenance_trained_r0.5": "M1",
                      **{c: "WSL" for c in INJECTION.values()}, **{c: "WSL" for c in VERIFICATION.values()}}


def condition_folder(condition):
    """results/fmnist/ folder that holds the seed runs of a condition of summary_all.csv."""
    if condition.startswith("real_data_injection"):
        x = float(condition[len("real_data_injection"):])
        return RESULTS / "real_data_injection" / f"x{round(100 * x)}"
    if condition.startswith("verification_"):
        return RESULTS / "verification" / condition[len("verification_"):]
    return RESULTS / condition


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def computer(condition):
    """"M1" or "WSL" from run_info.json where recorded, else from the docs. Fails if the seeds disagree."""
    found = set()
    for info in sorted(condition_folder(condition).glob("seed*/run_info.json")):
        comp = json.loads(info.read_text()).get("computer")
        if comp is not None:
            found.add("M1" if "Apple M1" in comp.get("cpu", "") else "WSL" if "WSL" in comp.get("os", "") else "?")
    if len(found) > 1 or "?" in found:
        raise ValueError(f"{condition}: run_info.json computers {found}")
    return found.pop() if found else COMPUTER_FROM_DOCS.get(condition, "")


def row(src, condition, strategy, rename=None):
    """Harmonised row from a source row; columns the source does not have stay empty."""
    rename = rename or {}
    out = {c: "" for c in COLUMNS}
    for k, v in src.items():
        k = rename.get(k, k)
        if k in out:
            out[k] = v
    out.update(condition=condition, strategy=strategy, computer=computer(condition))
    return out


def combine():
    rows = []
    for r in read_csv(RESULTS / "summary.csv"):
        if r["condition"] in MAIN and r["class"] in CLASSES:
            rows.append(row(r, r["condition"], MAIN[r["condition"]], {"real_samples_used": "real_used_total"}))
    unknown = {r["condition"] for r in read_csv(RESULTS / "summary.csv")} - set(MAIN)
    for r in read_csv(RESULTS / "real_data_injection" / "summary.csv"):
        if float(r["x"]) in INJECTION and r["class"] in CLASSES:
            rows.append(row(r, INJECTION[float(r["x"])], "real data injection",
                            {"log_dev_gen11_20": "log_deviation_gen11_20", "real_images_used": "real_used_total"}))
    for r in read_csv(RESULTS / "verification" / "summary.csv"):
        if r["condition"] in VERIFICATION and r["class"] in CLASSES:
            rows.append(row(r, VERIFICATION[r["condition"]], "multi-agent verification",
                            {"log_dev_gen11_20": "log_deviation_gen11_20", "reused_real": "reused_real_used"}))
    if unknown:
        raise ValueError(f"results/fmnist/summary.csv has conditions this script does not know: {sorted(unknown)}")
    keys = [(r["condition"], r["class"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate (condition, class) rows")
    order = {c: i for i, c in enumerate(CLASSES)}
    trouser = {r["condition"]: float(r["late_share_gen11_20"]) for r in rows if r["class"] == "1"}
    rows.sort(key=lambda r: (-trouser.get(r["condition"], -1), r["condition"], order[r["class"]]))
    return rows


def write(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def print_table(rows):
    cols = ["condition", "name", "seeds", "late_share_gen11_20", "late_share_rel_gen0_gen11_20", "extinction",
            "final_fid", "final_coverage", "real_used_total", "computer"]
    width = {c: max(len(c), *(len(r[c]) for r in rows)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for r in rows:
        print("  ".join(r[c].ljust(width[c]) for c in cols))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=RESULTS / "summary_all.csv")
    args = p.parse_args(argv)
    rows = combine()
    write(rows, args.out)
    print_table(rows)
    print(f"\n{len(rows)} rows, {len({r['condition'] for r in rows})} conditions -> {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
