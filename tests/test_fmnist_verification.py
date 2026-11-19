"""Tests for multi-agent verification on the Fashion-MNIST testbed (Experiment 7, strategy 3). Small fake images, so
no download is needed.

Run with `python3 -m pytest tests` or `python3 tests/test_fmnist_verification.py`.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classifier import FashionCNN  # noqa: E402
from src.fmnist_data import (  # noqa: E402
    EVAL_SPAWN_KEY,
    LOOP_SPAWN_KEY,
    FMNISTRealData,
    build_split,
    make_config,
    stream,
    to_float,
)
from src.image_verification import image_agreement, multi_agent_verification_images  # noqa: E402
from src.strategies import no_prevention  # noqa: E402

FAST = {"epochs": 1}  # verifier training settings for the tests


def test_rules_on_hand_made_votes():
    # 3 verifiers, 6 candidates. accept[j, i]: verifier j is confident enough; pred[j, i]: its class.
    accept = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 1], [1, 1, 0, 0, 0, 0]], bool)
    pred = np.array([[3, 3, 3, 3, 3, 1], [3, 3, 4, 3, 3, 1], [3, 5, 3, 3, 3, 1]])
    # 0: all accept, one class; 1: all accept, classes differ (2 agree); 2: 2 accept, classes differ;
    # 3: 1 accepts; 4: none accept; 5: 1 accepts (class 1).
    ok, cls = image_agreement(accept, pred, "all")
    assert ok.tolist() == [True, False, False, False, False, False] and cls.tolist() == [3, -1, -1, -1, -1, -1]
    ok, cls = image_agreement(accept, pred, "majority")
    assert ok.tolist() == [True, True, False, False, False, False] and cls.tolist() == [3, 3, -1, -1, -1, -1]
    ok, cls = image_agreement(accept, pred, "any")
    assert ok.tolist() == [True, True, True, True, False, True] and cls.tolist() == [3, 3, 3, 3, -1, 1]
    # the accepted sets are nested: all within majority within any
    a, m, y = (image_agreement(accept, pred, r)[0] for r in ("all", "majority", "any"))
    assert np.all(a <= m) and np.all(m <= y)


class LogitModel(nn.Module):
    """Stand-in verifier: its logits are the first 10 pixels of row 0 times 20, so a candidate whose row 0 holds a
    one-hot vector is classified with confidence close to 1, and a blank one gets probability 0.1 per class."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def features(self, x):
        return 20 * x[:, 0, 0, :10]

    def fc2(self, f):
        return f


class FakeVAE(nn.Module):
    """decode(z): a one-hot image of class int(10 * Phi(z_1)) if z_0 > cut, else a blank image."""

    latent_dim = 2

    def __init__(self, cut):
        super().__init__()
        self.cut = cut
        self.dummy = nn.Parameter(torch.zeros(1))

    def decode(self, z):
        x = torch.zeros(len(z), 1, 28, 28)
        cls = (10 * torch.special.ndtr(z[:, 1])).long().clamp(0, 9)
        good = z[:, 0] > self.cut
        x[good, 0, 0, cls[good]] = 1.0
        return x


def small_data(seed=0, per_class=60, n=300):
    """Fake images, labels and a split, small enough for fast tests."""
    rng = np.random.default_rng(seed)
    images = (rng.random((10 * per_class, 28, 28)) * 255).astype(np.uint8)
    labels = np.repeat(np.arange(10), per_class)
    split = build_split(labels, labels, seed, n=n)
    return images, labels, split


def make_strategy(rule="majority", max_factor=20, real_frac=0.0, seed=0, labeler=None, verifier="fixed"):
    """A verification strategy on the small fake data; returns it with its training data."""
    images, labels, split = small_data(seed)
    x_train, y_train = to_float(images[split["gen0"]]), labels[split["gen0"]]
    s = multi_agent_verification_images(
        verifier,
        k=3,
        rule=rule,
        q=0.05,
        real_frac=real_frac,
        max_factor=max_factor,
        seed=seed,
        x_train=x_train,
        y_train=y_train,
        labeler=labeler or (lambda x: np.zeros(len(x), int)),
        rare_idx=(1,),
        settings=FAST,
    )
    return s, x_train, y_train


def candidates(n, cut, seed=1):
    """A fake VAE and its sampled candidate images."""
    from src.vae import sample_vae

    vae = FakeVAE(cut)
    return vae, sample_vae(vae, n, np.random.default_rng(seed))


def test_fixed_training_size_and_first_accepted_in_order():
    s, _, _ = make_strategy()
    s.committee = [(LogitModel(), 0.5) for _ in range(3)]
    vae, synthetic = candidates(1_000, cut=0.0)  # about half of the candidates are confident one-hot images
    train, n_real, log = s(vae, synthetic, None, None)
    assert n_real == 0 and len(train) == 1_000 and log["train_size"] == 1_000 and log["cap_reached"] == 0
    assert np.all(train.reshape(len(train), -1).max(1) == 1.0)  # only confident candidates
    # the first accepted candidates of the loop's own batch come first, in the order drawn
    good = synthetic[synthetic.reshape(len(synthetic), -1).max(1) == 1.0]
    assert np.array_equal(train[: len(good)], good)
    assert log["n_candidates"] in (2_000, 3_000) and 0.4 < log["accept_rate"] < 0.6


def test_cap_reached_logs_smaller_training_set():
    s, _, _ = make_strategy(max_factor=3)
    s.committee = [(LogitModel(), 0.5) for _ in range(3)]
    vae, synthetic = candidates(1_000, cut=1.5)  # about 7% confident
    train, _, log = s(vae, synthetic, None, None)
    assert log["cap_reached"] == 1 and log["n_candidates"] == 3_000
    assert log["train_size"] == len(train) < 1_000 and len(train) == round(log["accept_rate"] * 3_000)


def test_verifier_parts_disjoint_and_counts():
    s, x_train, y_train = make_strategy()
    parts = s.parts
    assert len(parts) == 3 and sum(len(p) for p in parts) == len(x_train)
    assert len(np.unique(np.concatenate(parts))) == len(x_train)
    for p, info in zip(parts, s.verifier_info):
        counts = np.add(info["train_counts"], info["held_counts"])
        assert np.array_equal(counts, np.bincount(y_train[p], minlength=10))
        assert info["held_counts"] and sum(info["held_counts"]) == round(0.2 * len(p))


def test_evaluation_classifier_is_never_a_verifier():
    clf = FashionCNN().eval()
    a, _, _ = make_strategy(labeler=lambda x: np.zeros(len(x), int))
    b, _, _ = make_strategy(labeler=lambda x: np.full(len(x), 1))
    assert all(m is not clf for m, _ in a.committee)
    vae, synthetic = candidates(300, cut=0.0)
    ta, _, la = a(vae, synthetic, None, None)
    tb, _, lb = b(vae, synthetic, None, None)
    # the labeler changes only the logs (acceptance per class), never which candidates are accepted
    assert np.array_equal(ta, tb) and la["accept_rate"] == lb["accept_rate"]
    assert np.isnan(la["accept_rate_1"]) and np.isnan(lb["accept_rate_0"])


def _tiny_run(strategy, seed=0, n_generations=2, checkpoint=None, progress=None):
    """Run the image loop with a strategy on the small fake data; returns metrics and saved arrays."""
    from src.image_loop import run_image_loop
    from src.image_metrics import Reference
    from src.vae import setup_torch

    setup_torch(2)
    images, labels, split = small_data(seed)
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
        300,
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
        checkpoint=checkpoint,
        progress=progress,
    )


SKIP = {"train_time_s", "eval_time_s"}


def same_values(a, b, keys):
    """True if two metrics rows agree on keys (NaN equals NaN), ignoring the timing columns."""
    return all(k in SKIP or a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])) for k in keys)


class CoinModel(nn.Module):
    """Stand-in verifier that is confident (one class, logit 20) on about half of any set of images and unsure on the
    rest, deterministically from each image's mean pixel value."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def features(self, x):
        v = torch.floor(x.mean((1, 2, 3)) * 1e5)
        out = torch.zeros(len(x), 10)
        sure = (v % 2) == 0
        out[sure, (v[sure] % 10).long()] = 20.0
        return out

    def fc2(self, f):
        return f


def coin_strategy(**kw):
    """A verification strategy whose verifiers accept at random (coin models)."""
    s = make_strategy(**kw)[0]
    s.committee = [(CoinModel(), 0.5) for _ in range(3)]
    return s


def test_generation0_identical_to_no_prevention():
    base = _tiny_run(no_prevention)
    ver = _tiny_run(coin_strategy(rule="all"))
    assert same_values(ver[0][0], base[0][0], base[0][0].keys())
    assert np.array_equal(ver[1]["eval_gen0"], base[1]["eval_gen0"]) and ver[2] == base[2]
    assert np.isnan(ver[0][0]["accept_rate"]) and 0.3 < ver[0][1]["accept_rate"] < 0.7
    assert ver[0][1]["n_candidates"] > 300  # the candidate stream was used
    assert not np.array_equal(ver[1]["x_gen1"], base[1]["x_gen1"])


def _interrupted_and_resumed(make, path):
    """Run that stops at generation 2 and resumes from the checkpoint at path."""

    class Stop(Exception):
        pass

    def stop_at_2(row):
        if row["generation"] == 2:
            raise Stop

    try:
        _tiny_run(make(), n_generations=3, checkpoint=path, progress=stop_at_2)
    except Stop:
        pass
    assert path.exists()
    return _tiny_run(make(), n_generations=3, checkpoint=path)


def _same_runs(a, b):
    """True if two tiny runs have the same metrics and saved arrays."""
    return (
        len(a[0]) == len(b[0]) == 4
        and all(same_values(x, y, x.keys()) for x, y in zip(a[0], b[0]))
        and all(np.array_equal(a[1][k], b[1][k]) for k in a[1])
    )


def test_resume_from_checkpoint_gives_identical_results(tmp_path=None):
    import tempfile

    path = Path(tmp_path or tempfile.mkdtemp()) / "checkpoint.pkl"
    make = lambda: coin_strategy(rule="majority")  # noqa: E731
    assert _same_runs(_tiny_run(make(), n_generations=3), _interrupted_and_resumed(make, path))


def test_peer_resume_gives_identical_results(tmp_path=None):
    """Peer verifiers are retrained every generation from the previous accepted set: that set, its committee labels
    and the verifier stream must survive a restart. train_verifier is replaced by a stand-in that uses the stream."""
    import tempfile

    import src.image_verification as iv

    def fake_train(x, y, q, rng, dev, settings=None):
        rng.permutation(len(x))
        info = {
            "train_counts": np.bincount(y, minlength=10).tolist(),
            "held_counts": [0] * 10,
            "tau": 0.5,
            "seed": int(rng.integers(1000)),
            "label_sum": int(np.sum(y)),
        }
        return CoinModel(), 0.5, info

    original = iv.train_verifier
    iv.train_verifier = fake_train
    try:
        path = Path(tmp_path or tempfile.mkdtemp()) / "checkpoint.pkl"
        make = lambda: make_strategy(rule="majority", verifier="peer")[0]  # noqa: E731
        full_strategy = make()
        full = _tiny_run(full_strategy, n_generations=3)
        made = []

        def make_new():  # a new strategy object for the interrupted run and another for the resumed run
            made.append(make())
            return made[-1]

        path_run = _interrupted_and_resumed(make_new, path)
        assert len(made) == 2 and made[0] is not made[1]
        assert _same_runs(full, path_run)
        assert len(full_strategy.peer_info) == 2  # retrained at generations 2 and 3
        assert full_strategy.peer_info == made[1].peer_info
    finally:
        iv.train_verifier = original


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
