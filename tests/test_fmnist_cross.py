"""Tests for the cross-strategy figure of Experiment 7 (scripts/plot_fmnist_cross.py). They read the committed
results/fmnist/summary_all.csv and write the figure to a temporary folder.

Run with `python -m pytest tests` or `python tests/test_fmnist_cross.py`.
"""

import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plot_fmnist_cross import SUMMARY, main  # noqa: E402


def test_runs_and_plots_every_condition_once():
    with open(SUMMARY, newline="") as f:
        trouser = {r["condition"]: r for r in csv.DictReader(f) if r["class"] == "1"}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "fig.png"
        drawn = main(["--out", str(out)])
        assert out.stat().st_size > 0
    for panel, col in (("A", "late_share_gen11_20"), ("B", "final_fid")):
        assert sorted(c for c, _, _ in drawn[panel]) == sorted(trouser), panel  # one point per condition, none extra
        for cond, x, y in drawn[panel]:  # plotted at the CSV values (before any sideways spread)
            assert (x, y) == (float(trouser[cond]["real_used_total"]), float(trouser[cond][col])), (panel, cond)


if __name__ == "__main__":
    test_runs_and_plots_every_condition_once()
    print("test_runs_and_plots_every_condition_once: ok")
