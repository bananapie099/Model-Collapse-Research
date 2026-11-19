"""Tests for results/fmnist/summary_all.csv (scripts/combine_fmnist_summary.py), the combined Experiment 7 table.
They read the committed results, so no runs are needed.

Run with `python3 -m pytest tests` or `python3 tests/test_fmnist_summary_all.py`.
"""

import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.combine_fmnist_summary import COLUMNS, GEN0, RESULTS, combine, condition_folder  # noqa: E402
from src.fmnist_data import make_config  # noqa: E402

CONFIG = make_config()
TYPICAL_WEIGHT = CONFIG.weights[list(CONFIG.typical_idx)].sum()  # 0.89, the typical classes combined


def table():
    """Rows of the committed summary_all.csv."""
    with open(RESULTS / "summary_all.csv", newline="") as f:
        return list(csv.DictReader(f))


def seed_metrics(folder):
    """metrics.csv files of a condition folder, one per seed."""
    return sorted(folder.glob("seed*/metrics.csv"))


def condition_folders():
    """Every folder under results/fmnist/ with seed results, except the pilots (gitignored, not in any summary)."""
    folders = {p.parent.parent for p in RESULTS.glob("**/seed*/metrics.csv")}
    return {f for f in folders if not f.name.endswith("_pilot")}


def test_file_is_up_to_date():
    rows = table()
    assert list(rows[0].keys()) == COLUMNS
    assert rows == combine(), "rerun python3 scripts/combine_fmnist_summary.py"


def test_every_condition_folder_appears_exactly_once():
    rows = table()
    conditions = {r["condition"] for r in rows}
    by_folder = {}
    for c in conditions:
        by_folder.setdefault(condition_folder(c), []).append(c)
    assert all(len(c) == 1 for c in by_folder.values()), by_folder
    assert set(by_folder) == condition_folders()
    keys = [(r["condition"], r["class"]) for r in rows]
    assert len(keys) == len(set(keys))
    for c in conditions:
        assert sorted(r["class"] for r in rows if r["condition"] == c) == ["1", "8", "9", "typical"], c


def test_seeds_match_the_seed_folders():
    for r in table():
        assert int(r["seeds"]) == len(seed_metrics(condition_folder(r["condition"]))), r["condition"]


def test_late_share_matches_metrics():
    """Median over seeds of the mean share / true weight over generations 11 to 20, to 2 decimals."""
    for r in table():
        per_seed = []
        for path in seed_metrics(condition_folder(r["condition"])):
            with open(path, newline="") as f:
                late = [g for g in csv.DictReader(f) if 11 <= int(g["generation"]) <= 20]
            assert len(late) == 10, path
            if r["class"] == "typical":
                per_seed.append(statistics.fmean(float(g["typical_share"]) / TYPICAL_WEIGHT for g in late))
            else:
                per_seed.append(statistics.fmean(float(g[f"norm_share_{r['class']}"]) for g in late))
        expected = statistics.median(per_seed)
        assert abs(float(r["late_share_gen11_20"]) - expected) <= 0.005 + 1e-9, (r["condition"], r["name"], expected)


def last_generation(folder, col):
    """Per seed, the value of a metrics.csv column at the last generation."""
    out = []
    for path in seed_metrics(folder):
        with open(path, newline="") as f:
            out.append(float(list(csv.DictReader(f))[-1][col]))
    return out


def test_real_data_columns():
    """new and reused real images match the runs (median over seeds at generation 20, as in the summaries; provenance
    keeps a different number of real images per seed), total = 10,000 + new, and the judge counts."""
    judge = {"provenance_trained_r0.5": 5_000, "quality_conf_keep0.5": 60_000}
    for r in table():
        folder = condition_folder(r["condition"])
        new = statistics.median(last_generation(folder, "new_real_used"))
        reused = statistics.median(last_generation(folder, "reused_real_used"))
        assert new == float(r["new_real_used"]), r["condition"]
        assert reused == float(r["reused_real_used"]), r["condition"]
        assert int(r["real_used_total"]) == GEN0 + int(r["new_real_used"])
        # the loop's own count of training-set real images (every reuse counted again) = total + reused
        assert statistics.median(last_generation(folder, "real_samples_used")) == float(r["real_used_total"]) + reused
        expected = GEN0 if r["condition"].startswith("verification_") else judge.get(r["condition"], 0)
        assert int(r["real_used_by_judge"]) == expected, r["condition"]


def test_typical_rows_match_their_copies():
    """The typical rows of no_prevention and fresh_real in summary.csv equal the copies in the injection and
    verification summaries, on every column they share."""

    def read(path):
        with open(RESULTS / path, newline="") as f:
            return [
                {("log_deviation_gen11_20" if k == "log_dev_gen11_20" else k): v for k, v in r.items()}
                for r in csv.DictReader(f)
                if r["class"] == "typical"
            ]

    main = {r["condition"]: r for r in read("summary.csv")}
    inj = {float(r["x"]): r for r in read("real_data_injection/summary.csv")}
    ver = {r["condition"]: r for r in read("verification/summary.csv")}
    for cond, copies in (
        ("no_prevention", (inj[0.0], ver["no_prevention"])),
        ("fresh_real", (inj[1.0], ver["fresh_real"])),
    ):
        for copy in copies:
            shared = [k for k in copy if k in main[cond] and k != "condition"]
            assert len(shared) >= 14
            assert {k: main[cond][k] for k in shared} == {k: copy[k] for k in shared}, cond


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
