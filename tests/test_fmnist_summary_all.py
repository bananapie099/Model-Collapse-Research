"""Tests for results/fmnist/summary_all.csv (scripts/combine_fmnist_summary.py), the combined Experiment 7 table.
They read the committed results, so no runs are needed.

Run with `python3 -m pytest tests` or `python3 tests/test_fmnist_summary_all.py`.
"""

import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.combine_fmnist_summary import COLUMNS, RESULTS, combine, condition_folder  # noqa: E402

TYPICAL_WEIGHT = 0.89  # 1 - (0.01 + 0.03 + 0.07)


def table():
    with open(RESULTS / "summary_all.csv", newline="") as f:
        return list(csv.DictReader(f))


def seed_metrics(folder):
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
        assert {r["class"] for r in rows if r["condition"] == c} >= {"1", "8", "9"}, c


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
