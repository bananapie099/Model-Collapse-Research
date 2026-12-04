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
    injection file and the no_prevention, fresh_real and injection rows of the verification file.
  - Apart from the real-data columns below, a cell is left empty when the source file has no such value. Nothing else
    is filled in or recomputed.
  - Column mapping: log_dev_gen11_20 -> log_deviation_gen11_20.

Real-data columns (counts of real images, cumulative over generations 0 to 20):
  - new_real_used: real images outside the generation-0 set that went into a training set. From summary.csv and the
    verification file as they are. Injection rows: real_images_used - 10,000 (real_images_used is the total of the
    training sets, generation 0 included, and injection reuses nothing, so the rest is new).
  - reused_real_used: generation-0 images put into a later training set again (retrieval anchoring and direct reuse,
    from summary.csv). Injection rows: 0. Verification rows: 0 (the verification file's reused_real counts the
    verifiers' training images, which are never in a training set of the VAE; see real_used_by_judge).
  - real_used_total = 10,000 (the generation-0 set) + new_real_used, for every row. Reused images are not added again:
    they are already part of the generation-0 set. So this counts distinct real images in the training sets, which
    differs from summary.csv's real_samples_used (that one counts every reuse again, e.g. 60,000 for retrieval).
  - real_used_by_judge: real images used only to train the judge that decides which images enter a training set, never
    trained on by the VAE, so they are counted neither as new nor as reused. Verification: the verifiers' 10,000
    generation-0 images (the verification file's reused_real). Provenance: the 5,000 real images reserved per seed for
    the detector (summary.csv's detector_real; drawn from the fresh pool, not in new_real_used). Quality filtering: the
    60,000 images of the official Fashion-MNIST training split that the confidence scorer was trained on (n_train of
    the "scorer" field in the runs' run_info.json). All other conditions: 0 (no judge).
  - computer: "M1" or "WSL" from the "computer" field of the runs' run_info.json where it exists (quality, retrieval,
    reuse), otherwise from the docs (docs/fmnist_testbed.md: stage 1, injection and verification ran on the WSL2 computer;
    docs/google_doc_updates.md, provenance section: Apple M1). Conditions whose seeds ran on both computers (the extra
    seeds 5-9 of no_prevention, fresh_real, retrieval and reuse) get "M1+WSL".

Prints the table sorted by Trouser late share (highest first).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fmnist"

COLUMNS = [
    "condition",
    "strategy",
    "class",
    "name",
    "true_weight",
    "seeds",
    "half_life",
    "extinction",
    "never_extinct",
    "time_extinct",
    "late_share_gen11_20",
    "late_share_rel_gen0_gen11_20",
    "log_deviation_gen11_20",
    "final_fid",
    "final_coverage",
    "final_density",
    "new_real_used",
    "reused_real_used",
    "real_used_total",
    "real_used_by_judge",
    "computer",
]
CLASSES = ["1", "8", "9", "typical"]  # Trouser, Bag, Ankle boot, typical combined
GEN0 = 10_000  # real images in the generation-0 training set

# condition in results/fmnist/summary.csv -> strategy
MAIN = {
    "no_prevention": "no prevention",
    "fresh_real": "fresh real data",
    "provenance_trained_r0.5": "provenance filtering",
    "quality_conf_keep0.5": "quality filtering",
    "retrieval_uniform_m10000_frac0.25_s0.5": "retrieval anchoring",
    "real_reuse_injection0.25": "direct reuse",
}
# x in real_data_injection/summary.csv -> condition (x = 0 and x = 1 are the no_prevention and fresh_real runs)
INJECTION = {
    0.05: "real_data_injection0.05",
    0.1: "real_data_injection0.1",
    0.25: "real_data_injection0.25",
    0.5: "real_data_injection0.5",
}
# condition in verification/summary.csv -> condition (the folder name under verification/, prefixed)
VERIFICATION = {
    "majority": "verification_fixed_k3_majority_q0.05",
    "majority_real": "verification_fixed_k3_majority_q0.05_real0.1",
    "all": "verification_fixed_k3_all_q0.05",
    "any": "verification_fixed_k3_any_q0.05",
}
# computer for the runs whose run_info.json has no "computer" field (see the docstring for the sources)
COMPUTER_FROM_DOCS = {
    "no_prevention": "WSL",
    "fresh_real": "WSL",
    "provenance_trained_r0.5": "M1",
    **{c: "WSL" for c in INJECTION.values()},
    **{c: "WSL" for c in VERIFICATION.values()},
}


def condition_folder(condition):
    """results/fmnist/ folder that holds the seed runs of a condition of summary_all.csv."""
    if condition.startswith("real_data_injection"):
        x = float(condition[len("real_data_injection") :])
        return RESULTS / "real_data_injection" / f"x{round(100 * x)}"
    if condition.startswith("verification_"):
        return RESULTS / "verification" / condition[len("verification_") :]
    return RESULTS / condition


def read_csv(path):
    """Rows of a CSV file as a list of dicts."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def computer(condition):
    """ "M1", "WSL" or "M1+WSL" (seeds on both) from run_info.json where recorded, else from the docs."""
    found = set()
    for info in sorted(condition_folder(condition).glob("seed*/run_info.json")):
        comp = json.loads(info.read_text()).get("computer")
        if comp is not None:
            found.add("M1" if "Apple M1" in comp.get("cpu", "") else "WSL" if "WSL" in comp.get("os", "") else "?")
    if "?" in found:
        raise ValueError(f"{condition}: run_info.json computers {found}")
    return "+".join(sorted(found)) if found else COMPUTER_FROM_DOCS.get(condition, "")


def scorer_images(condition):
    """Real images the quality scorer was trained on (n_train in run_info.json), the same for every seed."""
    n = {
        json.loads(p.read_text())["scorer"]["n_train"] for p in condition_folder(condition).glob("seed*/run_info.json")
    }
    if len(n) != 1:
        raise ValueError(f"{condition}: scorer n_train {n}")
    return str(n.pop())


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
    """All rows of summary_all.csv: harmonised, without copies, sorted by Trouser late share."""
    rows = []
    for r in read_csv(RESULTS / "summary.csv"):
        if r["condition"] in MAIN and r["class"] in CLASSES:
            out = row(r, r["condition"], MAIN[r["condition"]])
            out["real_used_by_judge"] = (
                r["detector_real"]
                if r["condition"].startswith("provenance")
                else scorer_images(r["condition"])
                if r["condition"].startswith("quality")
                else "0"
            )
            rows.append(out)
    unknown = {r["condition"] for r in read_csv(RESULTS / "summary.csv")} - set(MAIN)
    for r in read_csv(RESULTS / "real_data_injection" / "summary.csv"):
        if float(r["x"]) in INJECTION and r["class"] in CLASSES:
            out = row(
                r, INJECTION[float(r["x"])], "real data injection", {"log_dev_gen11_20": "log_deviation_gen11_20"}
            )
            out.update(
                new_real_used=str(int(r["real_images_used"]) - GEN0), reused_real_used="0", real_used_by_judge="0"
            )
            rows.append(out)
    for r in read_csv(RESULTS / "verification" / "summary.csv"):
        if r["condition"] in VERIFICATION and r["class"] in CLASSES:
            out = row(
                r,
                VERIFICATION[r["condition"]],
                "multi-agent verification",
                {"log_dev_gen11_20": "log_deviation_gen11_20"},
            )
            out.update(reused_real_used="0", real_used_by_judge=r["reused_real"])
            rows.append(out)
    for r in rows:
        r["real_used_total"] = str(GEN0 + int(r["new_real_used"]))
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
    """Write the rows to path as CSV with the COLUMNS header."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def print_table(rows):
    """Print the main columns of the rows as an aligned text table."""
    cols = [
        "condition",
        "name",
        "seeds",
        "late_share_gen11_20",
        "late_share_rel_gen0_gen11_20",
        "extinction",
        "final_fid",
        "final_coverage",
        "real_used_total",
        "computer",
    ]
    width = {c: max(len(c), *(len(r[c]) for r in rows)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for r in rows:
        print("  ".join(r[c].ljust(width[c]) for c in cols))


def main(argv=None):
    """Command line: build summary_all.csv, write it and print it."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=RESULTS / "summary_all.csv")
    args = p.parse_args(argv)
    rows = combine()
    write(rows, args.out)
    print_table(rows)
    print(f"\n{len(rows)} rows, {len({r['condition'] for r in rows})} conditions -> {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
