"""Tests for src/image_strategies.py (provenance filtering with a trained detector, quality filtering with a classifier
confidence score) and the pool exclusion of src/fmnist_data.py. Small fake images, so no download is needed; the VAE and the detector train for 1 epoch.

Run with `python3 -m pytest tests/test_image_strategies.py` or `python3 tests/test_image_strategies.py`.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fmnist_data import (  # noqa: E402
    EVAL_SPAWN_KEY,
    LOOP_SPAWN_KEY,
    FMNISTRealData,
    build_split,
    class_counts,
    make_config,
    stream,
    to_float,
)
from src.image_strategies import ProvenanceTrained, QualityConfidence, select, top_scores  # noqa: E402
from src.strategies import no_prevention  # noqa: E402

N, N_DET, PER_CLASS = 200, 50, 80
SKIP = {"train_time_s", "eval_time_s", "det_train_time_s", "strategy_time_s", "scorer_train_time_s", "sample_time_s",
        "score_time_s"}


def fake_setup(seed=0):
    """Random uint8 images (pixel 0 of each image is unique, so draws can be identified), the split and the models."""
    import torch

    from src.classifier import FashionCNN
    from src.image_metrics import Reference
    from src.vae import setup_torch

    setup_torch(2)
    rng = np.random.default_rng(seed)
    images = (rng.random((10 * PER_CLASS, 28, 28)) * 255).astype(np.uint8)
    labels = np.repeat(np.arange(10), PER_CLASS)
    split = build_split(labels, labels, seed, n=N)
    torch.manual_seed(0)
    clf = FashionCNN().eval()
    ref = Reference(clf, to_float(images[split["test"]]))
    return images, labels, split, clf, ref


def run(setup, strategy_name, G=2, checkpoint=None, progress=None, strategy=None, seed=0):
    from src.image_loop import run_image_loop

    images, labels, split, clf, ref = setup
    x_train = to_float(images[split["gen0"]])
    real = FMNISTRealData.from_seed(x_train, images, split["pool"], seed)
    if strategy is None:
        strategy = no_prevention if strategy_name == "no_prevention" else ProvenanceTrained(
            seed, clf, 0.0, 0.5, n_detector=N_DET, settings={"epochs": 1})
    out = run_image_loop(x_train, ref, make_config(), G, N, stream(seed, LOOP_SPAWN_KEY), stream(seed, EVAL_SPAWN_KEY),
                         real, strategy, clf, threshold=0.0, epochs=1, n_eval=100, n_floor=100,
                         save_generations=tuple(range(G + 1)), progress=progress, checkpoint=checkpoint)
    return out, real, strategy


def same_row(a, b, keys=None):
    for k in keys or a:
        if k in SKIP:
            continue
        assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])), (a["generation"], k, a[k], b[k])


# ------------------------------------------------------------------------------------------------ real data

def test_fresh_labelled_same_images_as_fresh():
    images = (np.random.default_rng(0).random((10 * 300, 28, 28)) * 255).astype(np.uint8)
    labels = np.repeat(np.arange(10), 300)
    split = build_split(labels, labels, 0, n=1_000)
    a = FMNISTRealData.from_seed(None, images, split["pool"], 0)
    b = FMNISTRealData.from_seed(None, images, split["pool"], 0)
    for m in (500, 1_000, 1_000):  # the third draw needs replacement in every class
        x_a, y_a = a.fresh_labelled(m)
        x_b = b.fresh(m)
        assert np.array_equal(x_a, x_b)
        assert np.array_equal(np.bincount(y_a, minlength=10), class_counts(m))
        assert a.get_state()["rng"] == b.get_state()["rng"]
    assert a.n_with_replacement == b.n_with_replacement > 0


def test_exclude_removes_images_from_every_later_draw():
    labels = np.repeat(np.arange(10), 300)
    images = np.zeros((len(labels), 28, 28), np.uint16)
    images[:, 0, 0] = np.arange(len(labels))
    split = build_split(labels, labels, 0, n=1_000)
    real = FMNISTRealData.from_seed(None, images, split["pool"], 0)
    drop = np.concatenate([p[:20] for p in split["pool"]])
    real.exclude(drop)
    drawn = np.concatenate([real.fresh_indices(1_000)[0] for _ in range(5)])  # with replacement after the first ones
    assert real.n_with_replacement > 0
    assert not set(drawn) & set(drop)
    try:
        real.exclude(drop)
        raise AssertionError("exclude after a draw must fail")
    except RuntimeError:
        pass


def test_reserved_set_disjoint_on_the_real_splits():
    """On the stored splits of seeds 0-4 (indices only): the 5,000 reserved images have the true proportions, are
    official TRAIN images (the test set indexes the official test split) not in generation 0, and none of them appears
    in 20 web pools of 10,000 fresh images (drawn with replacement once classes run out)."""
    from src.fmnist_data import N_CLASSES

    root = Path(__file__).resolve().parents[1] / "data"
    for seed in range(5):
        path = root / f"fmnist_seed{seed}.npz"
        if not path.exists():
            continue
        d = np.load(path)
        pool = [d[f"pool_{k}"] for k in range(N_CLASSES)]
        images = np.zeros((60_000, 1, 1), np.uint8)  # only indices matter here
        real = FMNISTRealData.from_seed(None, images, pool, seed)
        strategy = ProvenanceTrained(seed)
        strategy.reserve(real)
        reserved = strategy.reserved
        assert len(np.unique(reserved)) == 5_000 and reserved.max() < 60_000
        labels = np.concatenate([np.full(len(p), k) for k, p in enumerate(pool)])
        lookup = dict(zip(np.concatenate(pool), labels))
        assert np.array_equal(np.bincount([lookup[i] for i in reserved], minlength=10), class_counts(5_000))
        assert not set(reserved) & set(d["gen0"])
        web = np.concatenate([real.fresh_indices(10_000)[0] for _ in range(20)])
        assert real.n_with_replacement > 0
        assert not set(web) & set(reserved)
        # Reproducible: the same seed reserves the same images.
        again = ProvenanceTrained(seed)
        again.reserve(FMNISTRealData.from_seed(None, images, pool, seed))
        assert np.array_equal(again.reserved, reserved)


# ------------------------------------------------------------------------------------------------ selection

def test_select_size_and_top_up():
    rng = np.random.default_rng(0)
    p = rng.random(2 * N)
    # Enough survivors: n of them, no duplicates, only survivors.
    judged = p > 0.3
    keep, top = select(p, judged, N, np.random.default_rng(1))
    assert len(keep) == N and len(np.unique(keep)) == N and judged[keep].all() and len(top) == 0
    # Too few survivors: all of them plus the highest-P(real) of the rest.
    judged = p > 0.9
    keep, top = select(p, judged, N, np.random.default_rng(1))
    assert len(keep) == N and len(np.unique(keep)) == N
    assert set(np.flatnonzero(judged)) <= set(keep) and len(top) == N - judged.sum()
    assert p[top].min() >= p[~judged & ~np.isin(np.arange(2 * N), top)].max()


# ------------------------------------------------------------------------------------------------ the loop

def test_generation0_identical_to_no_prevention_and_loop_stream_untouched():
    setup = fake_setup()
    (m_a, s_a, f_a), _, _ = run(setup, "no_prevention")
    (m_b, s_b, f_b), _, _ = run(setup, "provenance")
    same_row(m_a[0], m_b[0], keys=list(m_a[0]))
    assert np.array_equal(s_a["x_gen0"], s_b["x_gen0"]) and np.array_equal(s_a["eval_gen0"], s_b["eval_gen0"])
    assert f_a == f_b
    # The strategy never draws from the loop stream, so every VAE seed is the same as with no prevention.
    assert [r["vae_seed"] for r in m_a] == [r["vae_seed"] for r in m_b]
    assert not np.array_equal(s_a["x_gen1"], s_b["x_gen1"])


def test_training_set_size_logs_and_disjoint_detector_set():
    setup = fake_setup()
    images, labels, split, clf, ref = setup
    G = 3
    calls = []

    class Spy(ProvenanceTrained):
        def __call__(self, model, synthetic, real, rng=None):
            used_before = list(real.used)
            n_drawn = real.n_drawn
            x, n_real, log = super().__call__(model, synthetic, real, rng)
            calls.append({"x": x, "n_real": n_real, "log": log, "used_before": used_before, "n_drawn": n_drawn,
                          "queue": [q.copy() for q in real.queue], "used_after": list(real.used)})
            return x, n_real, log

    strategy = Spy(0, clf, 0.0, 0.5, n_detector=N_DET, settings={"epochs": 1})
    (metrics, saved, _), real, strategy = run(setup, "provenance", G=G, strategy=strategy)
    reserved = set(strategy.reserved)
    # The reserved set: n_detector images with the true proportions, from the fresh pool.
    assert len(reserved) == N_DET
    assert np.array_equal(np.bincount(labels[strategy.reserved], minlength=10), class_counts(N_DET))
    assert not reserved & set(split["gen0"])                        # never in the generation-0 set
    assert not reserved & set(np.concatenate(real.pool))            # removed from the pool (also for replacement)
    pool_ids = {im.tobytes() for im in images[strategy.reserved]}
    for c in calls:
        assert len(c["x"]) == N
        log = c["log"]
        assert log["train_size"] == N and log["pool_real"] == N and log["pool_synthetic"] == N
        assert 0 <= log["topped_up_synthetic"] <= log["topped_up"]
        assert log["topped_up"] == max(N - log["survivors"], 0)
        assert log["detector_real_used"] == N_DET
        # Every web-pool real image of this generation came from the queues without the reserved set.
        web = np.concatenate([q[b:a] for q, b, a in zip(c["queue"], c["used_before"], c["used_after"])])
        assert not set(web) & reserved
        # No training image is a reserved detector image.
        train_ids = {im.tobytes() for im in np.rint(c["x"].reshape(N, 28, 28) * 255).astype(np.uint8)}
        assert not train_ids & pool_ids
    # The fresh pool runs out in this small setup, so replacement draws happen and are still disjoint.
    assert real.n_with_replacement > 0
    for row in metrics[1:]:
        assert row["train_size"] == N
        for k in range(10):
            assert 0 <= row[f"retain_real_{k}"] <= 1 or np.isnan(row[f"retain_real_{k}"])


def test_resume_gives_identical_results():
    setup = fake_setup(1)

    class Stop(Exception):
        pass

    def stop_at_2(row):
        if row["generation"] == 2:
            raise Stop

    (full, full_saved, full_floors), _, _ = run(setup, "provenance", G=3)
    ckpt = Path(tempfile.mkdtemp()) / "checkpoint.pkl"
    try:
        run(setup, "provenance", G=3, checkpoint=ckpt, progress=stop_at_2)
    except Stop:
        pass
    assert ckpt.exists()
    (resumed, res_saved, res_floors), _, _ = run(setup, "provenance", G=3, checkpoint=ckpt)
    assert len(full) == len(resumed) == 4
    for a, b in zip(full, resumed):
        assert a.keys() == b.keys()
        same_row(a, b)
    assert full_saved.keys() == res_saved.keys()
    assert all(np.array_equal(full_saved[k], res_saved[k]) for k in full_saved)
    assert full_floors == res_floors


# ------------------------------------------------------------------------------------------------ quality filtering

def quality(setup, seed=0, scorer_path=None, cls=QualityConfidence):
    images, labels, split, clf, ref = setup
    return cls(seed, clf, 0.0, 0.5, scorer_path=scorer_path, settings={"epochs": 1},
               data=(images, labels, images[split["test"]], labels[split["test"]]))


def test_top_scores_keeps_the_highest():
    scores = np.array([0.3, 0.9, 0.5, 0.9, 0.1, 0.7])
    kept, thr = top_scores(scores, 3)
    assert kept.tolist() == [False, True, False, True, False, True] and thr == 0.7
    kept, thr = top_scores(np.array([0.5, 0.5, 0.5]), 2)  # ties: lower index first
    assert kept.tolist() == [True, True, False] and thr == 0.5


def test_quality_generation0_identical_to_no_prevention():
    setup = fake_setup()
    (m_a, s_a, f_a), _, _ = run(setup, "no_prevention")
    (m_b, s_b, f_b), _, strategy = run(setup, "quality", strategy=quality(setup))
    same_row(m_a[0], m_b[0], keys=list(m_a[0]))
    assert np.array_equal(s_a["x_gen0"], s_b["x_gen0"]) and np.array_equal(s_a["eval_gen0"], s_b["eval_gen0"])
    assert f_a == f_b
    assert [r["vae_seed"] for r in m_a] == [r["vae_seed"] for r in m_b]  # the loop stream is never used
    assert m_b[-1]["real_samples_used"] == N and m_b[-1]["new_real_used"] == 0


def test_quality_keeps_the_n_highest_scores():
    from src.vae import sample_vae

    setup = fake_setup()
    calls = []

    class Spy(QualityConfidence):
        def __call__(self, model, synthetic, real=None, rng=None):
            before = np.random.Generator(np.random.PCG64())
            before.bit_generator.state = self.cand_rng.bit_generator.state
            x, n_real, log = super().__call__(model, synthetic, real, rng)
            candidates = np.concatenate([synthetic, sample_vae(model, len(synthetic), before)])
            calls.append((x, n_real, log, candidates, predict(self.scorer, candidates)[0].max(1)))
            return x, n_real, log

    from src.classifier import predict
    (metrics, _, _), _, strategy = run(setup, "quality", G=3, strategy=quality(setup, cls=Spy))
    assert len(calls) == 3
    for x, n_real, log, candidates, scores in calls:
        assert len(x) == N and n_real == 0 and log["train_size"] == N and log["n_candidates"] == 2 * N
        kept = np.zeros(len(scores), bool)
        kept[np.argsort(-scores, kind="stable")[:N]] = True
        assert np.array_equal(x, candidates[kept])                  # the N highest scores, in candidate order
        assert scores[kept].min() >= scores[~kept].max()
        assert log["score_threshold"] == scores[kept].min()
        assert log["score_mean_kept"] >= log["score_mean_dropped"]
        for k in [*range(10), "off"]:
            assert np.isnan(log[f"kept_{k}"]) or 0 <= log[f"kept_{k}"] <= 1
    for row in metrics[1:]:
        assert row["train_size"] == N


def test_scorer_is_not_the_evaluation_classifier():
    import torch

    from src.classifier import CLASSIFIER_SEED
    from src.fmnist_data import SCORER_SPAWN_KEY

    setup = fake_setup()
    clf = setup[3]
    strategy = quality(setup)
    run(setup, "quality", G=1, strategy=strategy)
    assert strategy.scorer is not None and strategy.scorer is not clf
    assert strategy.scorer_seed != CLASSIFIER_SEED
    assert strategy.scorer_seed == int(stream(0, SCORER_SPAWN_KEY).integers(2**31 - 1))
    assert not torch.equal(strategy.scorer.fc2.weight, clf.fc2.weight)
    assert strategy.scorer_seed != quality(setup, seed=1).scorer_seed


def test_quality_resume_gives_identical_results_and_loads_the_scorer():
    setup = fake_setup(1)
    tmp = Path(tempfile.mkdtemp())

    class Stop(Exception):
        pass

    def stop_at_2(row):
        if row["generation"] == 2:
            raise Stop

    (full, full_saved, full_floors), _, _ = run(setup, "quality", G=3, seed=1,
                                                strategy=quality(setup, 1, tmp / "a" / "scorer.pt"))
    ckpt = tmp / "checkpoint.pkl"
    try:
        run(setup, "quality", G=3, seed=1, checkpoint=ckpt, progress=stop_at_2,
            strategy=quality(setup, 1, tmp / "b" / "scorer.pt"))
    except Stop:
        pass
    assert ckpt.exists() and (tmp / "b" / "scorer.pt").exists()
    resumed_strategy = quality(setup, 1, tmp / "b" / "scorer.pt")
    (resumed, res_saved, res_floors), _, _ = run(setup, "quality", G=3, seed=1, checkpoint=ckpt,
                                                 strategy=resumed_strategy)
    assert resumed_strategy.scorer_info["loaded"]  # loaded from scorer.pt, not retrained
    assert len(full) == len(resumed) == 4
    for a, b in zip(full, resumed):
        assert a.keys() == b.keys()
        same_row(a, b)
    assert all(np.array_equal(full_saved[k], res_saved[k]) for k in full_saved)
    assert full_floors == res_floors

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
