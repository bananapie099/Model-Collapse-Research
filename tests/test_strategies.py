"""Tests for src/strategies.py and the real-sample count in src/loop.py.

Run with `python -m pytest tests` or `python tests/test_strategies.py`.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import make_config, sample_real  # noqa: E402
from src.loop import fit_gmm, next_training_set, run_loop, sample_gmm  # noqa: E402
from src.quality import density_coverage  # noqa: E402
from src.strategies import (  # noqa: E402
    RealData,
    agreement,
    fresh_real,
    multi_agent_verification,
    no_prevention,
    provenance_filter,
    quality_filter,
    real_data_injection,
    real_reuse_injection,
    retrieval_anchor,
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
    assert real_data_injection(0.025)(gmm, synthetic[:100], real, rng)[1] == 3  # 2.5 -> 3 (round() gives 2)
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
    for strategy, per_gen in [
        (real_data_injection(0.1), 100),
        (fresh_real, N),
        (no_prevention, 0),
        (next_training_set, 0),
    ]:
        rng = np.random.default_rng(0)
        real = RealData.from_seed(x_train, config, 0)
        metrics, _, _ = run_loop(
            x_train, x_test, config, G, N, rng, real=real, build_training_set=strategy, n_eval=500, n_wasserstein=200
        )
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
    shares = [
        provenance_filter("symmetric", acc=0.5)(gmm, synthetic, real, rng)[2]["train_real_share"] for _ in range(5)
    ]
    assert abs(np.mean(shares) - 0.5) < 0.03, shares


def test_provenance_training_set_size_and_logs():
    """Every detector returns exactly n points and all extra logs."""
    config, _, _, gmm, synthetic, real, rng = setup()
    keys = {
        "train_size",
        "train_real_share",
        "pool_real",
        "pool_synthetic",
        "det_acc",
        "det_acc_real",
        "det_acc_synthetic",
    } | {f"retain_real_{k}" for k in range(config.n_components)}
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
    metrics, _, _ = run_loop(
        x_train,
        x_test,
        config,
        2,
        N,
        rng,
        real=real,
        build_training_set=provenance_filter("trained"),
        n_eval=500,
        n_wasserstein=200,
        w2_every=2,
    )
    assert all(set(row) == set(metrics[0]) for row in metrics)
    assert np.isnan(metrics[0]["det_acc"]) and not np.isnan(metrics[1]["det_acc"])
    assert [row["detector_real_used"] for row in metrics] == [0, 1000, 2000]
    assert np.isnan(metrics[1]["wasserstein2"]) and not np.isnan(metrics[2]["wasserstein2"])


def test_quality_filter_returns_n_points():
    """Every scorer and keep level returns exactly n points and the filter logs."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    for scorer in ("self", "reference"):
        for keep in (0.9, 0.5, 0.25):
            x, n_real, log = quality_filter(scorer, keep, seed=0, x_train=x_train, config=config)(
                gmm, synthetic, real, rng
            )
            assert x.shape == (N, 2) and n_real == 0
            assert log["n_candidates"] == int(np.ceil(round(N / keep, 9)))
            assert {f"filter_retention_{k}" for k in range(6)} | {f"train_comp_{k}" for k in range(6)} <= set(log)


def test_quality_filter_keep1_is_no_prevention():
    """keep = 1 returns synthetic unchanged, and a short run equals no prevention."""
    config, x_train, x_test, gmm, synthetic, real, rng = setup()
    assert quality_filter("self", 1.0, seed=0)(gmm, synthetic, real, rng) == (synthetic, 0)
    runs = []
    for strategy in (no_prevention, quality_filter("self", 1.0, seed=0)):
        metrics, _, _ = run_loop(
            x_train,
            x_test,
            config,
            3,
            N,
            np.random.default_rng(0),
            real=RealData.from_seed(x_train, config, 0),
            build_training_set=strategy,
            n_eval=500,
            n_wasserstein=200,
        )
        runs.append(metrics)
    assert runs[0] == runs[1]


def test_quality_filter_self_keeps_highest_scores():
    """The self scorer keeps exactly the n candidates with the highest gmm.score_samples."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    x, _, log = quality_filter("self", 0.5, seed=0)(gmm, synthetic, real, rng)
    scores = gmm.score_samples(x)
    extra = sample_gmm(gmm, N, np.random.default_rng(np.random.SeedSequence(0, spawn_key=(5,))))
    all_scores = np.sort(gmm.score_samples(np.concatenate([synthetic, extra])))[::-1]
    assert np.allclose(np.sort(scores)[::-1], all_scores[:N])
    assert contains_rows(np.concatenate([synthetic, extra]), x)


def test_quality_filter_real_frac():
    """real_frac = 0.1: 900 filtered synthetic points + exactly 100 new real points."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    x, n_real, _ = quality_filter("self", 0.5, real_frac=0.1, seed=0)(gmm, synthetic, real, rng)
    extra = sample_gmm(gmm, N, np.random.default_rng(np.random.SeedSequence(0, spawn_key=(5,))))
    from_model = np.array([tuple(r) in {tuple(c) for c in np.concatenate([synthetic, extra])} for r in x])
    assert x.shape == (N, 2) and n_real == 100 and from_model.sum() == 900
    assert not from_model[-100:].all()  # shuffled, not appended


def test_quality_filter_never_touches_loop_rng():
    """The loop rng state is the same after one call with keep = 0.5 as with keep = 1.0 (also for the reference
    scorer and with fresh real data)."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    state = rng.bit_generator.state
    quality_filter("self", 1.0, seed=0)(gmm, synthetic, real, rng)
    assert rng.bit_generator.state == state
    for kwargs in ({"scorer": "self"}, {"scorer": "reference"}, {"scorer": "self", "real_frac": 0.1}):
        quality_filter(keep=0.5, seed=0, x_train=x_train, config=config, **kwargs)(gmm, synthetic, real, rng)
        assert rng.bit_generator.state == state, kwargs


def test_density_coverage_same_distribution():
    """Two large samples of the same distribution have density and coverage close to 1."""
    config = make_config()
    a, _ = sample_real(5_000, np.random.default_rng(1), config)
    b, _ = sample_real(5_000, np.random.default_rng(2), config)
    density, coverage = density_coverage(a, b)
    assert abs(density - 1) < 0.05 and abs(coverage - 1) < 0.05, (density, coverage)


def test_density_coverage_hand_example():
    """1D example with k = 1: real 0, 1, 3 have NN radii 1, 1, 2; fake 0.5 is in 2 balls, fakes 10 and 20 in none.
    density = (2 + 0 + 0) / (1 * 3) = 2/3; coverage: real 0 and 1 have a fake within their radius, real 3 does not.
    (prdc also needs k + 2 fake points for their own k-NN radii.)"""
    real = np.array([[0.0], [1.0], [3.0]])
    fake = np.array([[0.5], [10.0], [20.0]])
    density, coverage = density_coverage(real, fake, k=1)
    assert np.isclose(density, 2 / 3) and np.isclose(coverage, 2 / 3), (density, coverage)


def test_quality_every_zero_leaves_columns_unchanged():
    """quality_every = 0 writes the same columns as before; quality_every > 0 adds the quality columns, NaN in
    between, without changing any other value."""
    config, x_train, x_test, *_ = setup()
    out = {}
    for every in (0, 2):
        out[every] = run_loop(
            x_train,
            x_test,
            config,
            3,
            N,
            np.random.default_rng(0),
            real=RealData.from_seed(x_train, config, 0),
            n_eval=500,
            n_wasserstein=200,
            quality_every=every,
        )
    base = (
        ["generation"]
        + [f"share_{k}" for k in range(6)]
        + ["rare_share", "typical_share", "off_distribution_share", "wasserstein2", "real_samples_used"]
    )
    assert list(out[0][0][0]) == base and set(out[0][2]) == {"train", "fresh"}
    quality = ["true_loglik", "density", "coverage", "total_variance"]
    assert list(out[2][0][0]) == base + quality and "fresh_density" in out[2][2]
    for row0, row2 in zip(out[0][0], out[2][0]):
        assert {k: row2[k] for k in base} == row0
    assert [np.isnan(row["density"]) for row in out[2][0]] == [False, True, False, False]


def retrieval(config, x_train, **kwargs):
    """retrieval_anchor for seed 0 with the given settings."""
    return retrieval_anchor(seed=0, x_train=x_train, config=config, **kwargs)


def test_retrieval_returns_n_points_and_no_new_real_data():
    """Every mode returns exactly n points, n_real = 0 and the logs."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    for kwargs in ({"mode": "uniform"}, {"mode": "query", "frac": 1.0}, {"mode": "uniform", "m": 100, "s": 0.0}):
        x, n_real, log = retrieval(config, x_train, **kwargs)(gmm, synthetic, real, rng)
        assert x.shape == (N, 2) and n_real == 0, kwargs
        assert log["reused_real_bank"] == kwargs.get("m", 500) and log["n_distinct_bank"] > 0
        assert {f"anchored_comp_{k}" for k in range(6)} | {f"retrieved_comp_{k}" for k in range(6)} <= set(log)


def test_retrieval_never_touches_loop_rng():
    config, x_train, _, gmm, synthetic, real, rng = setup()
    state = rng.bit_generator.state
    for kwargs in ({"mode": "uniform"}, {"mode": "query", "frac": 1.0}, {"mode": "query", "frac": 0.25, "alpha": 0.5}):
        retrieval(config, x_train, **kwargs)(gmm, synthetic, real, rng)
        assert rng.bit_generator.state == state, kwargs


def test_retrieval_bank_is_fixed_subset_of_x_train():
    """The bank is m distinct points of x_train, the same in every generation and for every new strategy of the seed;
    a smaller bank is a subset of a larger one."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    strategy = retrieval(config, x_train, m=500)
    bank = strategy.bank.copy()
    assert bank.shape == (500, 2) and len({tuple(r) for r in bank}) == 500 and contains_rows(x_train, bank)
    for _ in range(3):
        strategy(gmm, synthetic, real, rng)
    assert np.array_equal(strategy.bank, bank)
    assert np.array_equal(retrieval(config, x_train, m=500).bank, bank)
    assert contains_rows(bank, retrieval(config, x_train, m=100).bank)
    assert sum(strategy.bank_counts) <= 500


def test_retrieval_uniform_s0_returns_bank_points():
    """uniform, s = 0: the anchored part (the rows not from synthetic) are exact bank points."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    strategy = retrieval(config, x_train, mode="uniform", frac=0.25, s=0.0)
    x, _, _ = strategy(gmm, synthetic, real, rng)
    from_plain = np.array([tuple(r) in {tuple(p) for p in synthetic[:750]} for r in x])
    assert from_plain.sum() == 750 and contains_rows(strategy.bank, x[~from_plain])


def test_retrieval_query_alpha1_s0_returns_bank_points():
    """query, alpha = 1, s = 0, frac = 1: every training point is the bank point nearest to a model sample."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    strategy = retrieval(config, x_train, mode="query", frac=1.0, alpha=1.0, s=0.0)
    x, _, _ = strategy(gmm, synthetic, real, rng)
    assert contains_rows(strategy.bank, x)


def test_retrieval_frac0_is_no_prevention():
    """frac = 0 returns synthetic unchanged, and a short run equals no prevention."""
    config, x_train, x_test, gmm, synthetic, real, rng = setup()
    assert retrieval(config, x_train, frac=0.0)(gmm, synthetic, real, rng) == (synthetic, 0)
    runs = []
    for strategy in (no_prevention, retrieval(config, x_train, frac=0.0)):
        metrics, _, _ = run_loop(
            x_train,
            x_test,
            config,
            3,
            N,
            np.random.default_rng(0),
            real=RealData.from_seed(x_train, config, 0),
            build_training_set=strategy,
            n_eval=500,
            n_wasserstein=200,
        )
        runs.append(metrics)
    assert runs[0] == runs[1]


def test_real_reuse_injection_pool_draws_from_bank():
    """With pool = the retrieval bank, the reused points come from the bank only; pool=None is unchanged; a bank of
    m = 1000 is all of x_train."""
    from src.strategies import memory_bank

    config, x_train, _, gmm, synthetic, real, rng = setup()
    bank = memory_bank(x_train, 500, 0)
    x, n_real = real_reuse_injection(0.25, pool=bank)(gmm, synthetic, real, rng)
    assert x.shape == (N, 2) and n_real == 250 and contains_rows(bank, x[750:])
    assert len({tuple(r) for r in x[750:]}) == 250
    a = real_reuse_injection(0.25)(gmm, synthetic, real, np.random.default_rng(3))[0]
    b = real_reuse_injection(0.25, pool=None)(gmm, synthetic, real, np.random.default_rng(3))[0]
    assert np.array_equal(a, b)
    full = memory_bank(x_train, 1000, 0)
    assert {tuple(r) for r in full} == {tuple(r) for r in x_train}


def verification(config, x_train, **kwargs):
    """multi_agent_verification for seed 0 with fast verifier fits (n_init = 1)."""
    return multi_agent_verification(seed=0, x_train=x_train, config=config, verifier_n_init=1, **kwargs)


def test_agreement_rules_hand_example():
    """all / majority / any on hand-made votes: K = 3 voters (columns = candidates), and K = 5 for the majority."""
    votes = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]], bool)
    assert agreement(votes, "all").tolist() == [True, False, False, False]
    assert agreement(votes, "majority").tolist() == [True, True, False, False]
    assert agreement(votes, "any").tolist() == [True, True, True, False]
    five = np.array(
        [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]], bool
    )  # 5, 4, 3, 2, 1, 0 votes
    assert agreement(five, "majority").tolist() == [True, True, True, False, False, False]
    try:
        agreement(votes, "most")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown rule accepted")


def test_verification_fixed_training_size_and_rule():
    """Fixed and peer verifiers, every rule: exactly n points, all accepted by the rule, in the order drawn."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    for kind in ("fixed", "peer"):
        for rule in ("all", "majority", "any"):
            strategy = verification(config, x_train, verifier=kind, rule=rule)
            x, n_real, log = strategy(gmm, synthetic, real, rng)
            assert x.shape == (N, 2) and n_real == 0 and log["train_size"] == N and log["cap_reached"] == 0
            votes = np.array([g.score_samples(x) >= tau for g, tau in strategy.verifiers])
            assert agreement(votes, rule).all(), (kind, rule)
            assert log["n_candidates"] % N == 0 and log["n_candidates"] >= N
            accepted_first = synthetic[
                agreement(np.array([g.score_samples(synthetic) >= tau for g, tau in strategy.verifiers]), rule)
            ]
            assert np.array_equal(x[: len(accepted_first)], accepted_first[:N])  # first batch = loop samples, in order
            assert {f"accept_rate_{k}" for k in range(6)} | {"accept_rate_off", "verifier_accept_2"} <= set(log)


def test_verification_cap():
    """A threshold almost no candidate passes: the cap stops at max_factor * n candidates and train_size < n."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    small = synthetic[:100]
    x, _, log = verification(config, x_train, rule="all", q=0.999, max_factor=5)(gmm, small, real, rng)
    assert log["cap_reached"] == 1 and log["n_candidates"] == 500 and len(x) == log["train_size"] < 100


def test_verification_fixed_parts_and_composition():
    """Fixed verifiers: k disjoint parts that together are x_train; composition and coverage per verifier."""
    config, x_train, _, _, _, _, _ = setup()
    for k in (3, 5):
        strategy = verification(config, x_train, k=k)
        joined = np.concatenate(strategy.parts)
        assert len(strategy.parts) == k and sorted(joined.tolist()) == list(range(N))
        assert len(strategy.verifier_counts) == k and all(len(c) == 6 for c in strategy.verifier_counts)
        assert sum(map(sum, strategy.verifier_counts)) <= N and len(strategy.verifier_covers[0]) == 6


def test_verification_peer_refits_every_generation():
    """Peer verifiers get new fits and thresholds every call; fixed verifiers never change."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    peer = verification(config, x_train, verifier="peer")
    peer(gmm, synthetic, real, rng)
    first = [tau for _, tau in peer.verifiers]
    peer(gmm, synthetic, real, rng)
    assert [tau for _, tau in peer.verifiers] != first
    fixed = verification(config, x_train)
    before = list(fixed.verifiers)
    fixed(gmm, synthetic, real, rng)
    assert all(a is b for a, b in zip(before, fixed.verifiers))


def test_verification_real_frac():
    """real_frac = 0.1: 900 verified model samples + exactly 100 new real points, shuffled."""
    config, x_train, _, gmm, synthetic, real, rng = setup()
    x, n_real, log = verification(config, x_train, real_frac=0.1)(gmm, synthetic, real, rng)
    from_model = np.array([tuple(r) in {tuple(c) for c in synthetic} for r in x])
    assert x.shape == (N, 2) and n_real == 100 and log["train_size"] == N
    assert from_model.sum() == 900 or log["n_candidates"] > N  # all 900 from the first batch unless more were needed
    assert not from_model[-100:].all()


def test_verification_never_touches_loop_rng_and_gen0_is_no_prevention():
    """The loop rng is untouched, so generation 0 of a run equals no prevention for the same seed."""
    config, x_train, x_test, gmm, synthetic, real, rng = setup()
    state = rng.bit_generator.state
    for kwargs in ({"verifier": "fixed", "rule": "all"}, {"verifier": "peer"}, {"real_frac": 0.1}):
        verification(config, x_train, **kwargs)(gmm, synthetic, real, rng)
        assert rng.bit_generator.state == state, kwargs
    rows = []
    for strategy in (no_prevention, verification(config, x_train)):
        metrics, _, _ = run_loop(
            x_train,
            x_test,
            config,
            1,
            N,
            np.random.default_rng(0),
            real=RealData.from_seed(x_train, config, 0),
            build_training_set=strategy,
            n_eval=500,
            n_wasserstein=200,
        )
        rows.append(metrics[0])
    assert {k: rows[0][k] for k in rows[0]} == {k: rows[1][k] for k in rows[0]}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
