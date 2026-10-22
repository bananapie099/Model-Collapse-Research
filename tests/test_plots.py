"""Tests for run_info.json and the samples.npz fallback of the plotting scripts.

Run with `python -m pytest tests` or `python tests/test_plots.py`.
"""

import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plot_no_prevention import cluster_title, load_runs  # noqa: E402
from scripts.run_no_prevention import save_results  # noqa: E402
from src.data import GMMConfig, make_config  # noqa: E402


def test_run_info_replaces_samples_npz():
    """Without samples.npz, load_runs reads run_info.json: same noise floors, n_samples and config."""
    config = make_config()
    metrics = [{"generation": 0, "share_0": 0.4}, {"generation": 1, "share_0": 0.39}]
    floors = {"train": 1.01, "fresh": 0.6400000000000001, "fresh_density": 0.99}
    args = Namespace(generations=1, n_samples=1000)
    tmp = Path(tempfile.mkdtemp())
    try:
        save_results(tmp / "seed0", metrics, {0: np.zeros((3, 2))}, floors, config, 0, args)
        full = load_runs(tmp)[0]["samples"]
        (tmp / "seed0" / "samples.npz").unlink()
        light = load_runs(tmp)[0]["samples"]
        for key in ("noise_floor_train", "noise_floor_fresh", "noise_floor_fresh_density", "n_samples", "seed"):
            assert light[key] == full[key], key
        assert "x_gen0" not in light
        a, b = GMMConfig.from_dict(full), GMMConfig.from_dict(light)
        assert np.array_equal(a.means, b.means) and np.array_equal(a.weights, b.weights) and a.rare_idx == b.rare_idx
    finally:
        shutil.rmtree(tmp)


def test_cluster_title():
    config = make_config()
    assert [cluster_title(config, k) for k in (5, 4, 3)] == ["1% cluster (w=0.01)", "3% cluster (w=0.03)",
                                                             "7% cluster (w=0.07)"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
