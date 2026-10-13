"""Tests for src/data.py. Run with `python -m pytest tests` or `python tests/test_data.py`."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    DEFAULT_WEIGHTS,
    assign_true_cluster,
    make_config,
    rare_share,
    sample_real,
    with_rarest_weight,
)

N = 100_000


def test_sampled_shares_match_weights():
    """Empirical shares for n=100,000 are within ~4 standard errors of the true weights."""
    config = make_config()
    _, y = sample_real(N, np.random.default_rng(123), config)
    _, share = rare_share(y, config)
    se = np.sqrt(config.weights * (1 - config.weights) / N)
    assert np.all(np.abs(share - config.weights) < 4 * se), (share, config.weights)


def test_assign_true_cluster_recovers_labels():
    """Posterior assignment matches the generating labels for well separated clusters."""
    config = make_config()
    x, y = sample_real(N, np.random.default_rng(456), config)
    acc = np.mean(assign_true_cluster(x, config) == y)
    assert acc > 0.999, acc


def test_rare_clusters_and_geometry():
    """Rare clusters are the two smallest, not adjacent, and all means lie on radius 5."""
    config = make_config()
    assert config.rare_idx == (3, 4)
    assert np.allclose(np.linalg.norm(config.means, axis=1), 5.0)
    angles = np.mod(np.arctan2(config.means[:, 1], config.means[:, 0]), 2 * np.pi)
    order = list(np.argsort(angles))
    pos = {k: order.index(k) for k in config.rare_idx}
    gap = abs(pos[3] - pos[4])
    assert min(gap, 5 - gap) > 1


def test_rarest_weight_variant():
    """The 1% variant keeps the sum at 1 and the ratios of the other weights."""
    w = with_rarest_weight(DEFAULT_WEIGHTS, 0.01)
    assert np.isclose(w.sum(), 1.0)
    assert np.isclose(w[4], 0.01)
    assert np.allclose(w[:4] / w[0], np.array(DEFAULT_WEIGHTS[:4]) / DEFAULT_WEIGHTS[0])
    assert make_config(w).rare_idx == (3, 4)


def test_rare_share_values():
    """rare_share counts rare labels and per-cluster fractions correctly."""
    rare, per = rare_share(np.array([0, 0, 1, 3, 4]))
    assert np.isclose(rare, 0.4)
    assert np.allclose(per, [0.4, 0.2, 0.0, 0.2, 0.2])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
