"""Tests for src/fmnist_data.py and generation 0 of src/image_loop.py. They use fake labels and small fake images,
so no download is needed.

Run with `python3 -m pytest tests` or `python3 tests/test_fmnist_data.py`.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fmnist_data import (  # noqa: E402
    CLASS_WEIGHTS,
    EVAL_SPAWN_KEY,
    LOOP_SPAWN_KEY,
    FMNISTRealData,
    build_split,
    class_counts,
    largest_proportional_size,
    make_config,
    stream,
    to_float,
)
from src.strategies import fresh_real, no_prevention  # noqa: E402

# Official split sizes: 6,000 train and 1,000 test images per class.
TRAIN_LABELS = np.repeat(np.arange(10), 6_000)
TEST_LABELS = np.repeat(np.arange(10), 1_000)


def test_class_counts_exact():
    c = class_counts(10_000)
    assert c.sum() == 10_000
    assert (c[1], c[8], c[9]) == (100, 300, 700)  # Trouser, Bag, Ankle boot
    typical = np.delete(c, [1, 8, 9])
    assert set(typical) <= {1271, 1272} and typical.sum() == 8_900
    for m in (1, 7, 999, 12_345):
        assert class_counts(m).sum() == m
        assert np.all(np.abs(class_counts(m) - m * CLASS_WEIGHTS) < 1)


def test_gen0_has_exact_proportions_every_seed():
    for seed in range(5):
        split = build_split(TRAIN_LABELS, TEST_LABELS, seed)
        assert len(split["gen0"]) == 10_000
        assert np.array_equal(np.bincount(TRAIN_LABELS[split["gen0"]], minlength=10), class_counts(10_000))


def test_test_set_is_largest_proportional_subset():
    split = build_split(TRAIN_LABELS, TEST_LABELS, 0)
    n = len(split["test"])
    assert n == largest_proportional_size(np.full(10, 1_000))
    assert np.array_equal(np.bincount(TEST_LABELS[split["test"]], minlength=10), class_counts(n))
    assert np.any(class_counts(n + 1) > 1_000)  # one more image would need more than a class has
    assert len(np.unique(split["test"])) == n


def test_no_overlap_between_gen0_pool_and_test():
    split = build_split(TRAIN_LABELS, TEST_LABELS, 3)
    gen0, pool = set(split["gen0"]), set(np.concatenate(split["pool"]))
    assert not gen0 & pool
    assert gen0 | pool == set(range(len(TRAIN_LABELS)))  # every train image is in exactly one of them
    for k, p in enumerate(split["pool"]):
        assert np.all(TRAIN_LABELS[p] == k)
    # The test indices point into the official TEST split, never into the train split used for gen0 and the pool.
    assert split["test"].max() < len(TEST_LABELS) and len(set(split["test"])) == len(split["test"])


def test_split_reproducible_and_seed_dependent():
    a, b = build_split(TRAIN_LABELS, TEST_LABELS, 7), build_split(TRAIN_LABELS, TEST_LABELS, 7)
    assert np.array_equal(a["gen0"], b["gen0"]) and np.array_equal(a["test"], b["test"])
    assert not np.array_equal(a["gen0"], build_split(TRAIN_LABELS, TEST_LABELS, 8)["gen0"])


def fake_real(seed=0, per_class=6_000):
    """FMNISTRealData over fake images whose pixel 0 stores the image index (so draws can be identified)."""
    labels = np.repeat(np.arange(10), per_class)
    images = np.zeros((len(labels), 28, 28), np.uint16)
    images[:, 0, 0] = np.arange(len(labels))
    split = build_split(labels, TEST_LABELS, seed, n=1_000)
    return FMNISTRealData.from_seed(None, images, split["pool"], seed), labels, split


def test_fresh_without_replacement_until_class_runs_out():
    real, labels, split = fake_real(per_class=300)
    pool_size = np.array([len(p) for p in split["pool"]])
    seen = []
    total = 0
    for _ in range(3):
        idx, lab = real.fresh_indices(1_000)
        assert np.array_equal(np.bincount(lab, minlength=10), class_counts(1_000))
        assert np.all(labels[idx] == lab)
        assert not set(idx) & set(np.concatenate(split["gen0"][None]))  # never a generation-0 image
        seen.append(idx)
        total += 1_000
    counts = np.bincount(np.concatenate([lab for lab in [labels[i] for i in seen]]), minlength=10)
    expected_repl = np.maximum(counts - pool_size, 0).sum()
    assert real.n_with_replacement == expected_repl > 0
    # Before a class runs out, no pool image is drawn twice.
    first = seen[0]
    assert len(np.unique(first)) == len(first)


def test_fresh_reproducible():
    a, _, _ = fake_real(seed=4)
    b, _, _ = fake_real(seed=4)
    assert np.array_equal(a.fresh_indices(500)[0], b.fresh_indices(500)[0])


def test_strategies_work_with_image_real_data():
    real, _, _ = fake_real()
    synthetic = np.zeros((200, 1, 28, 28), np.float32)
    x, n = no_prevention(None, synthetic, real, None)
    assert x is synthetic and n == 0
    x, n = fresh_real(None, synthetic, real, None)
    assert x.shape == (200, 1, 28, 28) and n == 200 and real.n_drawn == 200


def test_generation0_identical_across_conditions():
    """For the same seed, generation 0 (training set, VAE, evaluation) does not depend on the strategy."""
    import torch

    from src.classifier import FashionCNN
    from src.image_loop import run_image_loop
    from src.image_metrics import Reference
    from src.vae import setup_torch

    setup_torch(2)
    rng = np.random.default_rng(0)
    images = (rng.random((10 * 60, 28, 28)) * 255).astype(np.uint8)
    labels = np.repeat(np.arange(10), 60)
    split = build_split(labels, labels, 0, n=200)
    torch.manual_seed(0)
    clf = FashionCNN().eval()
    ref = Reference(clf, to_float(images[split["test"]]))
    config = make_config()
    x_train = to_float(images[split["gen0"]])
    runs = {}
    for name, strategy in (("no_prevention", no_prevention), ("fresh_real", fresh_real)):
        real = FMNISTRealData.from_seed(x_train, images, split["pool"], 0)
        runs[name] = run_image_loop(
            x_train,
            ref,
            config,
            1,
            200,
            stream(0, LOOP_SPAWN_KEY),
            stream(0, EVAL_SPAWN_KEY),
            real,
            strategy,
            clf,
            threshold=0.0,
            epochs=1,
            n_eval=100,
            n_floor=100,
            save_generations=(0, 1),
        )
    (m_a, s_a, f_a), (m_b, s_b, f_b) = runs["no_prevention"], runs["fresh_real"]
    skip = {"train_time_s", "eval_time_s"}
    assert {k: v for k, v in m_a[0].items() if k not in skip} == {k: v for k, v in m_b[0].items() if k not in skip}
    assert np.array_equal(s_a["x_gen0"], s_b["x_gen0"]) and np.array_equal(s_a["eval_gen0"], s_b["eval_gen0"])
    assert f_a == f_b
    # Generation 1 differs: fresh real data vs the VAE's own samples.
    assert not np.array_equal(s_a["x_gen1"], s_b["x_gen1"])
    assert m_b[1]["real_samples_used"] == 400 and m_a[1]["real_samples_used"] == 200


def test_evaluation_images_saved_every_generation():
    """The evaluation images and labels are saved for every generation, the training sets only at save_generations."""
    import torch

    from src.classifier import FashionCNN
    from src.image_loop import run_image_loop
    from src.image_metrics import Reference
    from src.vae import setup_torch

    setup_torch(2)
    rng = np.random.default_rng(0)
    images = (rng.random((10 * 60, 28, 28)) * 255).astype(np.uint8)
    labels = np.repeat(np.arange(10), 60)
    split = build_split(labels, labels, 0, n=200)
    torch.manual_seed(0)
    clf = FashionCNN().eval()
    ref = Reference(clf, to_float(images[split["test"]]))
    x_train = to_float(images[split["gen0"]])
    real = FMNISTRealData.from_seed(x_train, images, split["pool"], 0)
    _, saved, _ = run_image_loop(
        x_train,
        ref,
        make_config(),
        2,
        200,
        stream(0, LOOP_SPAWN_KEY),
        stream(0, EVAL_SPAWN_KEY),
        real,
        no_prevention,
        clf,
        threshold=0.0,
        epochs=1,
        n_eval=100,
        n_floor=100,
        save_generations=(0,),
    )
    for g in (0, 1, 2):
        assert saved[f"eval_gen{g}"].shape == (100, 28, 28) and saved[f"eval_labels_gen{g}"].shape == (100,)
    assert "x_gen0" in saved and "x_gen1" not in saved and "x_gen2" not in saved


def test_resume_from_checkpoint_gives_identical_results(tmp_path=None):
    """A run interrupted after generation 1 and resumed from its checkpoint equals an uninterrupted run."""
    import tempfile

    import torch

    from src.classifier import FashionCNN
    from src.image_loop import run_image_loop
    from src.image_metrics import Reference
    from src.vae import setup_torch

    setup_torch(2)
    rng = np.random.default_rng(1)
    images = (rng.random((10 * 60, 28, 28)) * 255).astype(np.uint8)
    labels = np.repeat(np.arange(10), 60)
    split = build_split(labels, labels, 0, n=200)
    torch.manual_seed(0)
    clf = FashionCNN().eval()
    ref = Reference(clf, to_float(images[split["test"]]))
    config = make_config()
    x_train = to_float(images[split["gen0"]])

    def run(checkpoint=None, progress=None):
        real = FMNISTRealData.from_seed(x_train, images, split["pool"], 0)
        return run_image_loop(
            x_train,
            ref,
            config,
            3,
            200,
            stream(0, LOOP_SPAWN_KEY),
            stream(0, EVAL_SPAWN_KEY),
            real,
            fresh_real,
            clf,
            threshold=0.0,
            epochs=1,
            n_eval=100,
            n_floor=100,
            save_generations=(0, 2, 3),
            progress=progress,
            checkpoint=checkpoint,
        )

    class Stop(Exception):
        pass

    def stop_at_2(row):
        if row["generation"] == 2:
            raise Stop

    full = run()
    folder = Path(tmp_path or tempfile.mkdtemp())
    ckpt = folder / "checkpoint.pkl"
    try:
        run(ckpt, stop_at_2)
    except Stop:
        pass
    assert ckpt.exists()
    resumed = run(ckpt)
    skip = {"train_time_s", "eval_time_s"}
    for a, b in zip(full[0], resumed[0]):
        assert a.keys() == b.keys()
        for k in a:
            if k not in skip:
                assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])), (a["generation"], k, a[k], b[k])
    assert len(full[0]) == len(resumed[0]) == 4
    assert full[0][-1]["fresh_with_replacement"] == resumed[0][-1]["fresh_with_replacement"]
    assert full[1].keys() == resumed[1].keys()
    assert all(np.array_equal(full[1][k], resumed[1][k]) for k in full[1])
    assert full[2] == resumed[2]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
