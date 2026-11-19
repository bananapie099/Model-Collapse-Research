"""Build the Fashion-MNIST split of a seed: generation-0 training set, fresh real pool and held-out test set.

Usage (from the repository root):
    python3 scripts/make_fmnist_dataset.py --seed 0

Downloads Fashion-MNIST into data/fashion_mnist/ (torchvision) on first use and writes data/fmnist_seed{seed}.npz with
the indices only: gen0 (into the official train split), pool_k (train indices of class k not in gen0), test (into the
official test split), and the class weights. Prints the class counts of the three sets.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fmnist_data import (  # noqa: E402
    CLASS_NAMES,
    N_TRAIN,
    FMNISTConfig,
    FMNISTRealData,
    build_split,
    load_fashion_mnist,
    make_config,
    to_float,
)

_CACHE = {}


def dataset_path(seed):
    """Path of the index file data/fmnist_seed{seed}.npz."""
    return ROOT / "data" / f"fmnist_seed{seed}.npz"


def official_data():
    """(x_train, y_train, x_test, y_test) of the official splits, loaded once per process."""
    if "data" not in _CACHE:
        _CACHE["data"] = load_fashion_mnist()
    return _CACHE["data"]


def generate_dataset(seed, n=N_TRAIN):
    """Build and save the split of a seed; returns its path."""
    _, y_train, _, y_test = official_data()
    config = make_config()
    split = build_split(y_train, y_test, seed, n, config.weights)
    out = dataset_path(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        gen0=split["gen0"],
        test=split["test"],
        seed=seed,
        n_train=n,
        **{f"pool_{k}": p for k, p in enumerate(split["pool"])},
        **config.to_dict(),
    )
    return out


def load_or_make_fmnist(seed, n=N_TRAIN):
    """dict with x_train (float, generation 0), y_train, x_test (float, held-out), y_test, real (FMNISTRealData),
    config, and the indices; the split file is generated first if it does not exist (or has another n)."""
    path = dataset_path(seed)
    if not path.exists() or int(np.load(path)["n_train"]) != n:
        generate_dataset(seed, n)
    d = np.load(path)
    config = FMNISTConfig.from_dict(d)
    xtr, ytr, xte, yte = official_data()
    pool = [d[f"pool_{k}"] for k in range(config.n_components)]
    x_train = to_float(xtr[d["gen0"]])
    return {
        "x_train": x_train,
        "y_train": ytr[d["gen0"]],
        "x_test": to_float(xte[d["test"]]),
        "y_test": yte[d["test"]],
        "real": FMNISTRealData.from_seed(x_train, xtr, pool, seed, config.weights),
        "config": config,
        "gen0": d["gen0"],
        "test": d["test"],
        "pool": pool,
    }


def main():
    """Command line: build and save the Fashion-MNIST split of one seed."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=N_TRAIN, help="generation-0 training-set size")
    args = parser.parse_args()
    path = generate_dataset(args.seed, args.n)
    print(f"Saved {path.relative_to(ROOT)}")
    d = load_or_make_fmnist(args.seed, args.n)
    config = d["config"]
    gen0 = np.bincount(d["y_train"], minlength=10)
    pool = np.array([len(p) for p in d["pool"]])
    test = np.bincount(d["y_test"], minlength=10)
    print(f"\n{'class':>2} {'name':<12} {'type':<8} {'weight':>7} {'gen0':>6} {'pool':>6} {'test':>6}")
    for k in range(10):
        kind = "rare" if k in config.rare_idx else "typical"
        print(f"{k:>2} {CLASS_NAMES[k]:<12} {kind:<8} {config.weights[k]:>7.4f} {gen0[k]:>6} {pool[k]:>6} {test[k]:>6}")
    print(f"{'':>2} {'total':<12} {'':<8} {config.weights.sum():>7.4f} {gen0.sum():>6} {pool.sum():>6} {test.sum():>6}")
    print(
        f"\nseed={args.seed}; gen0 and pool are disjoint parts of the official train split (60,000), "
        f"test is a subset of the official test split (10,000)"
    )


if __name__ == "__main__":
    main()
