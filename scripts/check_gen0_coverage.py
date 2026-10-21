"""Check how often the generation-0 GMM gives every true cluster its own component.

For each seed, fit the generation-0 GaussianMixture (settings from src.loop.GMM_KWARGS, with n_init
overridden) on the real training set. A true cluster is covered if some fitted mean lies within
--max-std true standard deviations (Mahalanobis distance) of its mean. A fit covers all clusters if
every true cluster, including the 1% one, is covered.

Usage (from the repository root):
    python scripts/check_gen0_coverage.py                       # seeds 0-19, n_init 1, 10 and 50
    python scripts/check_gen0_coverage.py --fits-per-seed 10    # 10 fits per seed for a less noisy estimate
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_no_prevention import LOOP_SPAWN_KEY, load_or_make_dataset  # noqa: E402
from src.data import MAX_STD, covered_clusters  # noqa: E402
from src.loop import fit_gmm  # noqa: E402


def coverage(seeds, n_init, fits_per_seed, max_std, rarest_weight=None):
    """Return (config, covered) with covered of shape (len(seeds) * fits_per_seed, K)."""
    rows = []
    for seed in seeds:
        x_train, _, config = load_or_make_dataset(seed, rarest_weight)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=LOOP_SPAWN_KEY))
        for _ in range(fits_per_seed):
            gmm = fit_gmm(x_train, config.n_components, rng, n_init=n_init)
            rows.append(covered_clusters(gmm.means_, config, max_std))
    return config, np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--n-init", type=int, nargs="+", default=[1, 10, 50])
    parser.add_argument("--fits-per-seed", type=int, default=1)
    parser.add_argument("--max-std", type=float, default=MAX_STD)
    parser.add_argument("--rarest-weight", type=float, default=None)
    args = parser.parse_args()

    for n_init in args.n_init:
        config, cov = coverage(args.seeds, n_init, args.fits_per_seed, args.max_std, args.rarest_weight)
        n = len(cov)
        per = "  ".join(f"{k}(w={config.weights[k]:g}): {cov[:, k].sum()}/{n}" for k in range(config.n_components))
        print(f"n_init={n_init:>2}: all clusters covered in {cov.all(axis=1).sum()}/{n} fits "
              f"({len(args.seeds)} seeds x {args.fits_per_seed}); per cluster: {per}")


if __name__ == "__main__":
    main()
