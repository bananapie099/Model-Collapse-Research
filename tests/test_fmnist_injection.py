"""Tests for real data injection on the Fashion-MNIST testbed (Experiment 7, strategy 1). They use small fake images,
so no download is needed.

Run with `python3 -m pytest tests` or `python3 tests/test_fmnist_injection.py`.
"""

import sys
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
from src.strategies import _split, no_prevention, real_data_injection  # noqa: E402

TEST_LABELS = np.repeat(np.arange(10), 1_000)


def coded_real(seed=0, per_class=6_000, n=10_000):
    """FMNISTRealData over fake images that store their own index in two pixels (index = 256 * a + b), so every
    injected image can be traced back to the official train split."""
    labels = np.repeat(np.arange(10), per_class)
    idx = np.arange(len(labels))
    images = np.zeros((len(labels), 28, 28), np.uint8)
    images[:, 0, 0], images[:, 0, 1] = idx // 256, idx % 256
    split = build_split(labels, TEST_LABELS, seed, n=n)
    real = FMNISTRealData.from_seed(to_float(images[split["gen0"]]), images, split["pool"], seed)
    return real, labels, split


def decode(x):
    """Image index stored in the two pixels of float images (n, 1, 28, 28)."""
    a = np.rint(x[:, 0, 0, 0] * 255).astype(int)
    b = np.rint(x[:, 0, 0, 1] * 255).astype(int)
    return 256 * a + b


def test_training_set_size_and_class_counts():
    synthetic = np.full((10_000, 1, 28, 28), 0.5, np.float32)  # never decodes to a valid two-pixel code
    for x in (0.05, 0.10, 0.25, 0.50):
        real, labels, split = coded_real()
        train, n_real = real_data_injection(x)(None, synthetic, real, None)
        m = _split(10_000, x)[1]
        assert len(train) == 10_000 and n_real == m == round(10_000 * x)
        injected = train[np.any(train != 0.5, axis=(1, 2, 3))]
        assert len(injected) == m
        assert np.array_equal(np.bincount(labels[decode(injected)], minlength=10), class_counts(m))
        assert np.array_equal(real.drawn_per_class, class_counts(m))


def test_injected_images_never_from_gen0_or_test():
    real, labels, split = coded_real(seed=3)
    synthetic = np.full((10_000, 1, 28, 28), 0.5, np.float32)
    gen0 = set(split["gen0"])
    seen = []
    for _ in range(5):
        train, _ = real_data_injection(0.25)(None, synthetic, real, None)
        injected = decode(train[np.any(train != 0.5, axis=(1, 2, 3))])
        assert not set(injected) & gen0
        assert set(injected) <= set(np.concatenate(split["pool"]))  # only fresh-pool images of the train split
        seen.append(injected)
    # The test set indices point into the official TEST split, a different array, so a train index can never be one.
    assert real.n_with_replacement == 0  # 6,000 per class: 5 x 318 typical images fit in the unused pool
    assert len(np.unique(np.concatenate(seen))) == 5 * 2_500


def test_repeats_counted_when_pool_runs_out():
    real, labels, split = coded_real(per_class=1_400, n=1_000)  # typical pool about 1,273 per class
    synthetic = np.full((1_000, 1, 28, 28), 0.5, np.float32)
    total = np.zeros(10, int)
    for _ in range(6):
        real_data_injection(0.25)(None, synthetic, real, None)  # 250 per generation, about 32 per typical class
        total += class_counts(250)
    assert np.array_equal(real.drawn_per_class, total)
    assert real.n_with_replacement == 0  # 6 x 32 < 1,273
    for _ in range(40):
        real_data_injection(0.25)(None, synthetic, real, None)
    pool_size = np.array([len(p) for p in split["pool"]])
    expected = np.maximum(real.drawn_per_class - pool_size, 0).sum()
    assert real.n_with_replacement == expected > 0


def _tiny_run(strategy, seed=0, n_generations=2):
    """Run the image loop on small fake data for a few generations; returns metrics and saved arrays."""
    import torch

    from src.classifier import FashionCNN
    from src.image_loop import run_image_loop
    from src.image_metrics import Reference
    from src.vae import setup_torch

    setup_torch(2)
    rng = np.random.default_rng(0)
    images = (rng.random((10 * 60, 28, 28)) * 255).astype(np.uint8)
    labels = np.repeat(np.arange(10), 60)
    split = build_split(labels, labels, seed, n=200)
    torch.manual_seed(0)
    clf = FashionCNN().eval()
    ref = Reference(clf, to_float(images[split["test"]]))
    x_train = to_float(images[split["gen0"]])
    real = FMNISTRealData.from_seed(x_train, images, split["pool"], seed)
    return run_image_loop(
        x_train,
        ref,
        make_config(),
        n_generations,
        200,
        stream(seed, LOOP_SPAWN_KEY),
        stream(seed, EVAL_SPAWN_KEY),
        real,
        strategy,
        clf,
        threshold=0.0,
        epochs=1,
        n_eval=100,
        n_floor=100,
        save_generations=(0, 1, 2),
    )


SKIP = {"train_time_s", "eval_time_s"}


def same_rows(a, b):
    """True if two metrics rows are equal (NaN equals NaN), ignoring the timing columns."""
    return all(k in SKIP or a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])) for k in a) and a.keys() == b.keys()


def test_generation0_identical_across_x_and_x0_is_no_prevention():
    runs = {x: _tiny_run(real_data_injection(x)) for x in (0.0, 0.10, 0.25)}
    base = _tiny_run(no_prevention)
    for x, (m, s, f) in runs.items():
        assert same_rows(m[0], base[0][0]) and np.array_equal(s["eval_gen0"], base[1]["eval_gen0"]) and f == base[2]
    # x = 0 is exactly no prevention in every generation.
    assert all(same_rows(a, b) for a, b in zip(runs[0.0][0], base[0]))
    assert all(np.array_equal(runs[0.0][1][k], base[1][k]) for k in base[1])
    # x = 0.25: 50 of the 200 training images are fresh, with exact class counts, logged per generation.
    m25 = runs[0.25][0]
    for row in m25[1:]:
        assert [row[f"fresh_real_{k}"] for k in range(10)] == class_counts(50).tolist()
        assert row["fresh_repeats"] == 0
    assert m25[0]["fresh_real_1"] == 0 and m25[-1]["real_samples_used"] == 200 + 2 * 50
    assert not np.array_equal(runs[0.25][1]["x_gen1"], base[1]["x_gen1"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
