"""Generate the generation-0 training set and a held-out test set.

Usage (from the repository root):
    python scripts/make_dataset.py --seed 0
    python scripts/make_dataset.py --seed 0 --rarest-weight 0.005  # rarest cluster at 0.5%
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import DEFAULT_WEIGHTS, make_config, rare_share, sample_real, with_rarest_weight  # noqa: E402


def dataset_path(seed, rarest_weight=None):
    """Path of the saved dataset for a seed (and optional rare-weight variant)."""
    tag = "" if rarest_weight is None else f"_rarest{rarest_weight:g}"
    return ROOT / "data" / f"gmm2d{tag}_seed{seed}.npz"


def generate_dataset(seed, n_train=1_000, n_test=10_000, rarest_weight=None):
    """Sample train and test sets for a seed, save them, and return (path, config, y_train, y_test)."""
    weights = DEFAULT_WEIGHTS if rarest_weight is None else with_rarest_weight(DEFAULT_WEIGHTS, rarest_weight)
    config = make_config(weights)

    # Independent streams for train and test derived from the same seed.
    train_ss, test_ss = np.random.SeedSequence(seed).spawn(2)
    x_train, y_train = sample_real(n_train, np.random.default_rng(train_ss), config)
    x_test, y_test = sample_real(n_test, np.random.default_rng(test_ss), config)

    out = dataset_path(seed, rarest_weight)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test, seed=seed, **config.to_dict())
    return out, config, y_train, y_test


def main():
    """Command line: generate and save the 2D dataset of one seed."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=1_000)
    parser.add_argument("--n-test", type=int, default=10_000)
    parser.add_argument(
        "--rarest-weight",
        type=float,
        default=None,
        help="override the smallest weight (e.g. 0.005) and renormalise the rest",
    )
    args = parser.parse_args()

    out, config, y_train, y_test = generate_dataset(args.seed, args.n_train, args.n_test, args.rarest_weight)
    print(f"Saved {out.relative_to(ROOT)}")

    rare_tr, typ_tr, share_tr, _ = rare_share(y_train, config)
    rare_te, typ_te, share_te, _ = rare_share(y_test, config)
    print(f"\n{'cluster':>7} {'type':>8} {'true':>7} {'train':>7} {'test':>7}")
    for k in range(config.n_components):
        kind = "rare" if k in config.rare_idx else "typical"
        print(f"{k:>7} {kind:>8} {config.weights[k]:>7.4f} {share_tr[k]:>7.4f} {share_te[k]:>7.4f}")
    true_rare = config.weights[list(config.rare_idx)].sum()
    true_typ = config.weights[list(config.typical_idx)].sum()
    print(f"{'typical':>7} {'total':>8} {true_typ:>7.4f} {typ_tr:>7.4f} {typ_te:>7.4f}")
    print(f"{'rare':>7} {'total':>8} {true_rare:>7.4f} {rare_tr:>7.4f} {rare_te:>7.4f}")
    print(f"\nn_train={args.n_train}, n_test={args.n_test}, seed={args.seed}")


if __name__ == "__main__":
    main()
