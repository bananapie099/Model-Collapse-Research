"""Fashion-MNIST with imbalanced classes: the second model-collapse testbed.

Three classes are rare (Ankle boot 7%, Bag 3%, Trouser 1%); the other seven are typical and share the remaining 89%
equally. For each seed:
  - generation 0 training set: n = 10,000 images of the official training split with exactly these proportions
    (class_counts), drawn with stream SeedSequence(seed, spawn_key=(0,)),
  - fresh real pool: every other official training image, kept per class (FMNISTRealData draws from it),
  - held-out test set: the largest subset of the official test split with the true proportions, stream key (1,).
Pixels are uint8 on disk and scaled to [0, 1] (to_float) when used.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "fashion_mnist"

CLASS_NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
N_CLASSES = 10
# The class weights, in one place: {class index: weight} for the rare classes; the typical classes share the rest.
RARE_WEIGHTS = {9: 0.07, 8: 0.03, 1: 0.01}  # Ankle boot, Bag, Trouser


def make_weights(rare_weights=None):
    """(10,) class weights: the rare weights as given, every other class (1 - their sum) / number of typical classes."""
    rare_weights = RARE_WEIGHTS if rare_weights is None else rare_weights
    typical = [k for k in range(N_CLASSES) if k not in rare_weights]
    w = np.full(N_CLASSES, (1.0 - sum(rare_weights.values())) / len(typical))
    for k, v in rare_weights.items():
        w[k] = v
    return w


CLASS_WEIGHTS = make_weights()
N_TRAIN = 10_000

# Spawn keys of SeedSequence(seed). Same layout as the 2D code: 0 generation-0 set, 1 test set, 2 loop, 3 fresh real,
# 4 detector of provenance filtering (its reserved real images, torch seeds and VAE samples), 5 the provenance filter
# (subsampling the images judged real), 6 the scorer of quality filtering (its torch seed; the 2D reference scorer), 8 the
# candidates of quality filtering (latents of the extra VAE images), 11 retrieval anchoring and its direct-reuse
# baseline (which bank images, the latent noise, the shuffle; the 2D retrieval key; the 2D bank key 10 is not needed,
# because the bank is the whole generation-0 set). 12 is new: evaluation (latents of the evaluation
# images and the fresh-real noise floor), separate from the loop so that evaluating never changes the training sets.
TRAIN_SPAWN_KEY = (0,)
TEST_SPAWN_KEY = (1,)
LOOP_SPAWN_KEY = (2,)
REAL_SPAWN_KEY = (3,)
DETECTOR_SPAWN_KEY = (4,)
FILTER_SPAWN_KEY = (5,)
SCORER_SPAWN_KEY = (6,)
CANDIDATE_SPAWN_KEY = (8,)
RETRIEVAL_SPAWN_KEY = (11,)
EVAL_SPAWN_KEY = (12,)
SPAWN_KEYS = {
    "train": list(TRAIN_SPAWN_KEY),
    "test": list(TEST_SPAWN_KEY),
    "loop": list(LOOP_SPAWN_KEY),
    "fresh_real": list(REAL_SPAWN_KEY),
    "detector": list(DETECTOR_SPAWN_KEY),
    "filter": list(FILTER_SPAWN_KEY),
    "scorer": list(SCORER_SPAWN_KEY),
    "candidates": list(CANDIDATE_SPAWN_KEY),
    "retrieval": list(RETRIEVAL_SPAWN_KEY),
    "evaluation": list(EVAL_SPAWN_KEY),
}


def stream(seed, key):
    """numpy Generator of SeedSequence(seed, spawn_key=key)."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(key)))


@dataclass(frozen=True)
class FMNISTConfig:
    """Class weights of the true distribution; same attributes as src.data.GMMConfig that the plots use."""

    weights: np.ndarray
    rare_idx: tuple

    @property
    def n_components(self):
        return len(self.weights)

    @property
    def typical_idx(self):
        return tuple(k for k in range(self.n_components) if k not in self.rare_idx)

    def to_dict(self):
        return {"weights": self.weights, "rare_idx": np.asarray(self.rare_idx, dtype=int)}

    @classmethod
    def from_dict(cls, d):
        return cls(weights=np.asarray(d["weights"], dtype=float), rare_idx=tuple(int(k) for k in d["rare_idx"]))


def make_config(rare_weights=None):
    """FMNISTConfig with the rare classes of rare_weights (default RARE_WEIGHTS)."""
    rare_weights = RARE_WEIGHTS if rare_weights is None else rare_weights
    return FMNISTConfig(weights=make_weights(rare_weights), rare_idx=tuple(sorted(rare_weights)))


def class_counts(n, weights=CLASS_WEIGHTS):
    """Exact integer counts per class summing to n: floor(n * w), then the leftover units go to the largest
    remainders (ties to the lower class index). n = 10,000: Trouser 100, Bag 300, Ankle boot 700, typical 1271/1272."""
    w = np.asarray(weights, dtype=float)
    raw = n * w
    counts = np.floor(raw + 1e-9).astype(int)
    rest = n - counts.sum()
    order = np.lexsort((np.arange(len(w)), -(raw - counts)))  # largest remainder first, then lower index
    counts[order[:rest]] += 1
    return counts


def largest_proportional_size(available, weights=CLASS_WEIGHTS):
    """Largest N with class_counts(N) <= available for every class (available: images per class)."""
    available = np.asarray(available)
    n = int(available.sum())
    while n > 0 and np.any(class_counts(n, weights) > available):
        n -= 1
    return n


def _draw_per_class(labels, counts, rng):
    """For each class k, counts[k] indices of labels == k without replacement; returns sorted indices."""
    idx = [rng.choice(np.flatnonzero(labels == k), size=c, replace=False) for k, c in enumerate(counts)]
    return np.sort(np.concatenate(idx))


def build_split(train_labels, test_labels, seed, n=N_TRAIN, weights=CLASS_WEIGHTS):
    """Indices of one seed: {"gen0": (n,) into the train split, "pool": list of per-class index arrays into the train
    split (every train image not in gen0), "test": indices into the test split}. Uses labels only."""
    train_labels, test_labels = np.asarray(train_labels), np.asarray(test_labels)
    gen0 = _draw_per_class(train_labels, class_counts(n, weights), stream(seed, TRAIN_SPAWN_KEY))
    in_gen0 = np.zeros(len(train_labels), bool)
    in_gen0[gen0] = True
    pool = [np.flatnonzero((train_labels == k) & ~in_gen0) for k in range(len(weights))]
    available = np.bincount(test_labels, minlength=len(weights))
    n_test = largest_proportional_size(available, weights)
    test = _draw_per_class(test_labels, class_counts(n_test, weights), stream(seed, TEST_SPAWN_KEY))
    return {"gen0": gen0, "pool": pool, "test": test}


def load_fashion_mnist(root=DATA_DIR):
    """(x_train uint8 (60000, 28, 28), y_train, x_test uint8 (10000, 28, 28), y_test); downloads with torchvision."""
    from torchvision.datasets import FashionMNIST

    root = Path(root)
    tr = FashionMNIST(root, train=True, download=True)
    te = FashionMNIST(root, train=False, download=True)
    return tr.data.numpy(), tr.targets.numpy(), te.data.numpy(), te.targets.numpy()


def to_float(x):
    """uint8 images -> float32 in [0, 1] with a channel axis: (n, 1, 28, 28). Float input is only reshaped."""
    x = np.asarray(x)
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    return x.reshape(len(x), 1, 28, 28).astype(np.float32, copy=False)


def to_uint8(x):
    """float images in [0, 1] -> uint8 (n, 28, 28), for saving."""
    return np.clip(np.rint(np.asarray(x).reshape(len(x), 28, 28) * 255), 0, 255).astype(np.uint8)


class FMNISTRealData:
    """Real data for a strategy; same interface as src.strategies.RealData.

    original: the generation-0 training set (float, (n, 1, 28, 28)).
    fresh(m): m real images with class_counts(m), from the fresh pool (never in generation 0). Each class is consumed
              without replacement in a random order; once a class runs out, its remaining draws are uniform with
              replacement from the whole class pool. The draw is shuffled with rng. n_with_replacement is the
              running total of draws made with replacement, drawn_per_class the running total of draws per class.
    fresh_labelled(m): the same images and their true classes (fresh calls it, so both use the same random numbers).
    exclude(indices): remove pool images for the rest of the run (e.g. a detector's reserved real images), before
              the first fresh draw. Uses no random numbers.
    rng: the fresh-data stream SeedSequence(seed, spawn_key=(3,)), so drawing fresh data never changes the loop stream.
    """

    def __init__(self, original, pool_images, pool, rng, weights=CLASS_WEIGHTS):
        self.original = original
        self.pool_images = pool_images  # uint8 images the pool indices point into (the official train split)
        self.pool = [np.asarray(p) for p in pool]
        self.weights = np.asarray(weights, dtype=float)
        self.rng = rng
        self.queue = [rng.permutation(p) for p in self.pool]
        self.used = [0] * len(self.pool)
        self.n_with_replacement = 0
        self.n_drawn = 0
        self.excluded = np.zeros(0, dtype=np.int64)
        self.drawn_per_class = np.zeros(len(self.pool), dtype=np.int64)

    @classmethod
    def from_seed(cls, original, pool_images, pool, seed, weights=CLASS_WEIGHTS):
        return cls(original, pool_images, pool, stream(seed, REAL_SPAWN_KEY), weights)

    def fresh_indices(self, m):
        """(indices into pool_images, labels) of m fresh draws, shuffled."""
        idx, lab = [], []
        for k, c in enumerate(class_counts(m, self.weights)):
            take = min(c, len(self.queue[k]) - self.used[k])
            idx.append(self.queue[k][self.used[k] : self.used[k] + take])
            self.used[k] += take
            extra = c - take
            if extra:
                if len(self.pool[k]) == 0:
                    raise ValueError(f"class {k} has no images in the fresh pool")
                idx.append(self.pool[k][self.rng.integers(len(self.pool[k]), size=extra)])
                self.n_with_replacement += extra
            lab.append(np.full(c, k))
            self.drawn_per_class[k] += c
        idx, lab = np.concatenate(idx), np.concatenate(lab)
        perm = self.rng.permutation(m)
        self.n_drawn += m
        return idx[perm], lab[perm]

    def exclude(self, indices):
        """Remove these pool images (indices into pool_images) from the per-class pools and queues. The queues keep
        their order, so the draws are those of the same queue without the excluded images. Only before the first
        draw, so that the counts in used stay valid."""
        if self.n_drawn:
            raise RuntimeError("exclude() must be called before the first fresh draw")
        drop = np.asarray(indices, dtype=np.int64)
        self.excluded = np.union1d(self.excluded, drop)
        self.pool = [p[~np.isin(p, drop)] for p in self.pool]
        self.queue = [q[~np.isin(q, drop)] for q in self.queue]

    def get_state(self):
        """Everything that changes when fresh data is drawn (the per-class queues are fixed by the seed), and the
        excluded images."""
        return {
            "rng": self.rng.bit_generator.state,
            "used": list(self.used),
            "n_with_replacement": self.n_with_replacement,
            "n_drawn": self.n_drawn,
            "excluded": self.excluded.copy(),
            "drawn_per_class": self.drawn_per_class.tolist(),
        }

    def set_state(self, state):
        """Restore get_state() output into an FMNISTRealData built with the same seed."""
        excluded = state.get("excluded")
        if excluded is not None and len(excluded):
            self.n_drawn = 0
            self.exclude(excluded)
        self.rng.bit_generator.state = state["rng"]
        self.used = list(state["used"])
        self.n_with_replacement = state["n_with_replacement"]
        self.n_drawn = state["n_drawn"]
        # checkpoints written before drawn_per_class existed: unknown, so start from 0
        self.drawn_per_class = np.asarray(state.get("drawn_per_class", np.zeros(len(self.pool))), dtype=np.int64)

    def fresh_labelled(self, m):
        """(m images as float, their true classes); the same draw as fresh(m)."""
        idx, lab = self.fresh_indices(m)
        return to_float(self.pool_images[idx]), lab

    def fresh(self, m):
        return self.fresh_labelled(m)[0]


def sample_pool(pool_images, pool, m, rng, weights=CLASS_WEIGHTS):
    """m real images with class_counts(m), drawn without replacement from the per-class pool with rng, shuffled.
    Does not consume an FMNISTRealData (used for the fresh-real noise floor)."""
    idx = np.concatenate([rng.choice(pool[k], size=c, replace=False) for k, c in enumerate(class_counts(m, weights))])
    return to_float(pool_images[idx[rng.permutation(m)]])
