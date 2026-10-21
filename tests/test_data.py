"""Tests for src/data.py. Run with `python -m pytest tests` or `python tests/test_data.py`."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    DEFAULT_WEIGHTS,
    OFF_DISTRIBUTION,
    assign_true_cluster,
    covered_clusters,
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
    _, _, share, off = rare_share(y, config)
    assert off == 0
    se = np.sqrt(config.weights * (1 - config.weights) / N)
    assert np.all(np.abs(share - config.weights) < 4 * se), (share, config.weights)


def test_assign_true_cluster_recovers_labels():
    """Old rule (max_std=None): posterior assignment matches the generating labels, nothing is off."""
    config = make_config()
    x, y = sample_real(N, np.random.default_rng(456), config)
    labels = assign_true_cluster(x, config, max_std=None)
    assert np.all(labels >= 0)
    assert np.mean(labels == y) > 0.999


def test_max_std_rule_on_real_data():
    """Default rule (3 std): ~exp(-4.5) = 1.1% of true samples are off-distribution, the rest keep their label."""
    config = make_config()
    x, y = sample_real(N, np.random.default_rng(456), config)
    labels = assign_true_cluster(x, config)
    off = labels == OFF_DISTRIBUTION
    assert abs(off.mean() - np.exp(-4.5)) < 0.002, off.mean()
    assert np.mean(labels[~off] == y[~off]) > 0.999


def test_far_points_are_off_distribution():
    """A point between clusters or far outside the circle is -1 with max_std=3, but gets a cluster with max_std=None."""
    config = make_config()
    sd = np.sqrt(config.covs[5][0, 0])
    points = np.array([
        [0.0, 0.0],                                          # centre of the circle, 5 / 0.71 = 7 std from every mean
        3 * config.means[5],                                 # far outside, nearest to the 1% cluster
        config.means[5] + [2.9 * sd, 0.0],                   # just inside 3 std of the 1% cluster
        config.means[5] + [3.1 * sd, 0.0],                   # just outside
    ])
    assert list(assign_true_cluster(points, config)) == [-1, -1, 5, -1]
    old = assign_true_cluster(points, config, max_std=None)
    assert np.all(old >= 0) and old[1] == 5 and old[3] == 5


def test_rare_share_off_distribution():
    """-1 labels count for no cluster but stay in the denominator; their share is returned separately."""
    rare, typical, per, off = rare_share(np.array([0, 0, 1, 5, -1, -1, 3, 2, 0, -1]))
    assert np.isclose(off, 0.3)
    assert np.allclose(per, [0.3, 0.1, 0.1, 0.1, 0.0, 0.1])
    assert np.isclose(rare, 0.2) and np.isclose(typical, 0.5)
    assert np.isclose(rare + typical + off, 1.0)


def test_covered_clusters():
    """A true cluster is covered only if some fitted mean lies within 3 true std of its mean."""
    config = make_config()
    sd = np.sqrt(config.covs[0][0, 0])
    fitted = config.means.copy()
    fitted[5] = config.means[5] + [3.5 * sd, 0]   # missed
    fitted[4] = config.means[4] + [0, 2.5 * sd]   # still matched
    assert list(covered_clusters(fitted, config)) == [True] * 5 + [False]


def test_rare_clusters_and_geometry():
    """6 clusters on radius 5, 60 degrees apart, with typical and rare alternating."""
    config = make_config()
    assert config.n_components == 6
    assert config.rare_idx == (3, 4, 5)
    assert config.typical_idx == (0, 1, 2)
    assert np.allclose(np.linalg.norm(config.means, axis=1), 5.0)
    angles = np.mod(np.arctan2(config.means[:, 1], config.means[:, 0]), 2 * np.pi)
    order = np.argsort(angles)
    assert np.allclose(np.diff(angles[order]), np.pi / 3)
    is_rare = np.isin(order, config.rare_idx)
    assert np.all(is_rare != np.roll(is_rare, 1)), order


def test_rarest_weight_variant():
    """Changing the rarest weight keeps the sum at 1, the other ratios and the geometry."""
    w = with_rarest_weight(DEFAULT_WEIGHTS, 0.005)
    assert np.isclose(w.sum(), 1.0)
    assert np.isclose(w[5], 0.005)
    assert np.allclose(w[:5] / w[0], np.array(DEFAULT_WEIGHTS[:5]) / DEFAULT_WEIGHTS[0])
    config = make_config(w)
    assert config.rare_idx == (3, 4, 5)
    assert np.allclose(config.means, make_config().means)


def test_rare_share_values():
    """rare_share returns combined rare, combined typical and per-cluster fractions."""
    rare, typical, per, off = rare_share(np.array([0, 0, 1, 3, 4, 5, 5, 2, 0, 1]))
    assert off == 0
    assert np.isclose(rare, 0.4)
    assert np.isclose(typical, 0.6)
    assert np.allclose(per, [0.3, 0.2, 0.1, 0.1, 0.1, 0.2])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
