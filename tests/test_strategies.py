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
    provenance_filter,
    real_data_injection,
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


def test_real_data_injection_split():
    """real_data_injection(0.1) with n=1000: the first 900 synthetic samples + 100 new real points, shuffled."""
    _, x_train, _, gmm, synthetic, real, rng = setup()
    state = rng.bit_generator.state
    x, n_real = real_data_injection(0.1)(gmm, synthetic, real, rng)
    assert x.shape == (N, 2) and n_real == 100
    from_synthetic = np.array([tuple(r) in {tuple(s) for s in synthetic[:900]} for r in x])
    assert from_synthetic.sum() == 900 and not from_synthetic[-100:].all()  # shuffled, not appended
    assert not contains_rows(synthetic, x[~from_synthetic]) and not contains_rows(x_train, x[~from_synthetic])
    assert rng.bit_generator.state == state  # the loop stream is not touched


def test_real_data_injection_rounding_and_bounds():
    """x * n rounds to the nearest integer with halves up; x = 0 returns synthetic unchanged; x = 1 is all real."""
    _, _, _, gmm, synthetic, real, rng = setup()
    assert real_data_injection(0.0)(gmm, synthetic, real, rng) == (synthetic, 0)
    assert real_data_injection(0.0125)(gmm, synthetic[:100], real, rng)[1] == 1  # 1.25 -> 1
    assert real_data_injection(0.025)(gmm, synthetic[:100], real, rng)[1] == 3   # 2.5 -> 3 (round() gives 2)
    x, n_real = real_data_injection(1.0)(gmm, synthetic, real, rng)
    assert n_real == N and not contains_rows(synthetic, x[:20])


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
    """metrics real_samples_used = 1000 (generation 0) + 100 per later generation for real_data_injection(0.1),
    + n for fresh_real, and stays at 1000 for no prevention."""
    config, x_train, x_test, *_ = setup()
    G = 3
    for strategy, per_gen in [(real_data_injection(0.1), 100), (fresh_real, N), (no_prevention, 0), (next_training_set, 0)]:
        rng = np.random.default_rng(0)
        real = RealData.from_seed(x_train, config, 0)
        metrics, _, _ = run_loop(x_train, x_test, config, G, N, rng, real=real, build_training_set=strategy,
                                 n_eval=500, n_wasserstein=200)
        used = [row["real_samples_used"] for row in metrics]
        assert used == [N + g * per_gen for g in range(G + 1)], (strategy, used)


def test_provenance_pool_composition():
    """The pool has 2 * n_pool points, a share r of them fresh real."""
    _, _, _, gmm, synthetic, real, rng = setup()
    for r, n_real_pool in [(0.5, 1500), (0.3, 900)]:
        _, _, log = provenance_filter("symmetric", acc=0.8, r=r)(gmm, synthetic, real, rng)
        assert log["pool_real"] == n_real_pool and log["pool_synthetic"] == 3000 - n_real_pool


def test_provenance_perfect_detector_keeps_only_real():
    _, x_train, _, gmm, synthetic, real, rng = setup()
    x, n_real, log = provenance_filter("symmetric", acc=1.0)(gmm, synthetic, real, rng)
    assert x.shape == (N, 2) and n_real == N
    assert log["train_real_share"] == 1.0 and log["det_acc"] == 1.0
    assert not contains_rows(synthetic, x[:20]) and not contains_rows(x_train, x[:20])


def test_provenance_uninformative_detector_keeps_half_real():
    _, _, _, gmm, synthetic, real, rng = setup()
    shares = [provenance_filter("symmetric", acc=0.5)(gmm, synthetic, real, rng)[2]["train_real_share"]
              for _ in range(5)]
    assert abs(np.mean(shares) - 0.5) < 0.03, shares


def test_provenance_training_set_size_and_logs():
    """Every detector returns exactly n points and all extra logs."""
    config, _, _, gmm, synthetic, real, rng = setup()
    keys = {"train_size", "train_real_share", "pool_real", "pool_synthetic", "det_acc", "det_acc_real",
            "det_acc_synthetic"} | {f"retain_real_{k}" for k in range(config.n_components)}
    for detector in ("symmetric", "biased", "trained"):
        x, n_real, log = provenance_filter(detector, acc=0.95)(gmm, synthetic, real, rng)
        assert x.shape == (N, 2) and log["train_size"] == N and 0 < n_real <= N
        assert keys <= set(log), (detector, keys - set(log))
        assert ("detector_real_used" in log) == (detector == "trained")


def test_density_biased_detector_removes_rare_real_data_more():
    """Overall real accuracy stays ~acc, but the 1% cluster (all low density) keeps only ~1 - 12.5%."""
    _, _, _, gmm, synthetic, real, rng = setup()
    _, _, log = provenance_filter("biased", acc=0.95, n_pool=20_000)(gmm, synthetic, real, rng)
    assert abs(log["det_acc_real"] - 0.95) < 0.01, log["det_acc_real"]
    assert abs(log["retain_real_5"] - 0.875) < 0.05 and log["retain_real_0"] > 0.95, log


def test_loop_writes_extra_columns():
    """Extra logs become metrics columns: NaN in row 0, detector_real_used summed over generations."""
    config, x_train, x_test, *_ = setup()
    rng = np.random.default_rng(0)
    real = RealData.from_seed(x_train, config, 0)
    metrics, _, _ = run_loop(x_train, x_test, config, 2, N, rng, real=real,
                             build_training_set=provenance_filter("trained"), n_eval=500, n_wasserstein=200,
                             w2_every=2)
    assert all(set(row) == set(metrics[0]) for row in metrics)
    assert np.isnan(metrics[0]["det_acc"]) and not np.isnan(metrics[1]["det_acc"])
    assert [row["detector_real_used"] for row in metrics] == [0, 1000, 2000]
    assert np.isnan(metrics[1]["wasserstein2"]) and not np.isnan(metrics[2]["wasserstein2"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
