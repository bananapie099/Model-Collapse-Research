"""Tests for src/strategies.py. Run with `python -m pytest tests` or `python tests/test_strategies.py`."""

import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import make_config, sample_real  # noqa: E402
from src.loop import run_loop  # noqa: E402
from src.strategies import RealSampler, n_real, no_prevention, real_data_injection  # noqa: E402

CONFIG = make_config()


def _synthetic(n=1000):
    """Stand-in synthetic samples, far from the true mixture so they can be told apart from real ones."""
    return np.random.default_rng(0).normal(100.0, 1.0, size=(n, 2))


def test_n_real_rounds_to_nearest():
    assert n_real(0.0, 1000) == 0
    assert n_real(0.05, 1000) == 50
    assert n_real(0.1, 1000) == 100
    assert n_real(1.0, 1000) == 1000
    assert n_real(0.0125, 100) == 1   # 1.25 -> 1
    assert n_real(0.015, 100) == 2    # 1.5 -> 2 (half up)
    assert n_real(0.025, 100) == 3    # 2.5 -> 3, where Python's round would give 2


def test_injection_size_and_composition():
    synthetic = _synthetic()
    for x in (0.05, 0.1, 0.25, 1.0):
        sampler = RealSampler(CONFIG, np.random.default_rng(1))
        out = real_data_injection(synthetic, sampler, None, x)
        n_real_rows = int((np.abs(out) < 50).all(axis=1).sum())
        assert out.shape == synthetic.shape
        assert n_real_rows == n_real(x, len(synthetic)) == sampler.n_drawn


def test_fresh_samples_are_new_every_call():
    sampler = RealSampler(CONFIG, np.random.default_rng(1))
    a, b = sampler(100), sampler(100)
    assert sampler.n_drawn == 200
    assert not np.isin(a, b).any()


def test_zero_and_no_prevention_return_synthetic_unchanged():
    synthetic = _synthetic()
    sampler = RealSampler(CONFIG, np.random.default_rng(1))
    assert real_data_injection(synthetic, sampler, None, 0.0) is synthetic
    assert no_prevention(synthetic, sampler, None) is synthetic
    assert sampler.n_drawn == 0


def test_generation_zero_identical_across_x():
    """Gen-0 metrics do not depend on x; the cumulative real count grows by round(x*n) per generation."""
    x_train, _ = sample_real(300, np.random.default_rng(10), CONFIG)
    x_test, _ = sample_real(500, np.random.default_rng(11), CONFIG)
    runs = {}
    for x in (0.0, 0.1, 1.0):
        metrics, saved, _ = run_loop(
            x_train, x_test, CONFIG, 2, 300, np.random.default_rng(12),
            strategy=partial(real_data_injection, x=x), real_sampler=RealSampler(CONFIG, np.random.default_rng(13)),
            n_eval=500, n_wasserstein=100)
        runs[x] = metrics
        assert [r["real_samples_used"] for r in metrics] == [300 + g * n_real(x, 300) for g in range(3)]
        assert np.array_equal(saved[0], x_train)
    assert runs[0.0][0] == runs[0.1][0] == runs[1.0][0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
