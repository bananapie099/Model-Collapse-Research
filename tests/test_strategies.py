"""Tests for src/strategies.py and the real-sample count in src/loop.py.

Run with `python -m pytest tests` or `python tests/test_strategies.py`.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import make_config, sample_real  # noqa: E402
from src.loop import fit_gmm, next_training_set, run_loop, sample_gmm  # noqa: E402
from src.strategies import (  # noqa: E402
    RealData,
    fresh_real,
    no_prevention,
    real_injection,
    real_reuse_injection,
)

N = 1_000


def setup(seed=0):
    """(config, x_train, x_test, fitted gmm, its N samples, RealData, loop rng) for a small example."""
    config = make_config()
    train_ss, test_ss = np.random.SeedSequence(seed).spawn(2)
    x_train, _ = sample_real(N, np.random.default_rng(train_ss), config)
    x_test, _ = sample_real(2_000, np.random.default_rng(test_ss), config)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    gmm = fit_gmm(x_train, config.n_components, rng)
    synthetic = sample_gmm(gmm, N, rng)
    return config, x_train, x_test, gmm, synthetic, RealData.from_seed(x_train, config, seed), rng


def contains_rows(big, small):
    """True if every row of small occurs in big."""
    return {tuple(r) for r in small} <= {tuple(r) for r in big}


def test_no_prevention_returns_synthetic_unchanged():
    _, _, _, gmm, synthetic, real, rng = setup()
    copy = synthetic.copy()
    x, n_real = no_prevention(gmm, synthetic, real, rng)
    assert x is synthetic and np.array_equal(x, copy) and n_real == 0
    assert next_training_set(gmm, synthetic, real, rng) is synthetic


def test_real_injection_split():
    """real_injection(0.1) with n=1000: the first 900 synthetic samples + 100 new real points."""
    _, x_train, _, gmm, synthetic, real, rng = setup()
    x, n_real = real_injection(0.1)(gmm, synthetic, real, rng)
    assert x.shape == (N, 2) and n_real == 100
    assert np.array_equal(x[:900], synthetic[:900])
    assert not contains_rows(synthetic, x[900:])
    assert not contains_rows(x_train, x[900:])


def test_real_reuse_injection_draws_from_original():
    _, x_train, _, gmm, synthetic, real, rng = setup()
    x, n_real = real_reuse_injection(0.1)(gmm, synthetic, real, rng)
    assert x.shape == (N, 2) and n_real == 100
    assert np.array_equal(x[:900], synthetic[:900])
    assert contains_rows(x_train, x[900:]) and len({tuple(r) for r in x[900:]}) == 100


def test_fresh_real_returns_new_points_every_call():
    _, x_train, _, gmm, synthetic, real, rng = setup()
    a, n_a = fresh_real(gmm, synthetic, real, rng)
    b, n_b = fresh_real(gmm, synthetic, real, rng)
    assert a.shape == b.shape == (N, 2) and n_a == n_b == N
    assert not np.array_equal(a, x_train) and not contains_rows(x_train, a[:10])
    assert not np.array_equal(a, b)


def test_fresh_stream_is_reproducible():
    """Same seed -> same fresh points; different seeds -> different points."""
    config, x_train, *_ = setup()
    a = RealData.from_seed(x_train, config, 7).fresh(50)
    assert np.array_equal(a, RealData.from_seed(x_train, config, 7).fresh(50))
    assert not np.array_equal(a, RealData.from_seed(x_train, config, 8).fresh(50))


def test_real_samples_used_is_cumulative():
    """metrics real_samples_used = 1000 (generation 0) + 100 per later generation for real_injection(0.1),
    + n for fresh_real, and stays at 1000 for no prevention."""
    config, x_train, x_test, *_ = setup()
    G = 3
    for strategy, per_gen in [(real_injection(0.1), 100), (fresh_real, N), (no_prevention, 0), (next_training_set, 0)]:
        rng = np.random.default_rng(0)
        real = RealData.from_seed(x_train, config, 0)
        metrics, _, _ = run_loop(x_train, x_test, config, G, N, rng, real=real, build_training_set=strategy,
                                 n_eval=500, n_wasserstein=200)
        used = [row["real_samples_used"] for row in metrics]
        assert used == [N + g * per_gen for g in range(G + 1)], (strategy, used)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
