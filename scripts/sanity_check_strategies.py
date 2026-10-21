"""Sanity check of the loop with the two bounds: fresh real data vs no prevention.

fresh_real must keep every cluster's share close to its true weight (share / true weight ~ 0.99, because
~1.1% of exact samples lie beyond 3 std and count as off-distribution); no prevention must still lose the
1% cluster. Prints share / true weight per cluster at the last generation and averaged over generations
1..G for each seed. With fresh_real a single generation can still under-count the 1% cluster when that
generation's fit gives it no component (fitting noise that does not accumulate); the average shows this.

Usage (from the repository root):
    python scripts/sanity_check_strategies.py                 # seeds 0-2, G=30
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_no_prevention import LOOP_SPAWN_KEY, load_or_make_dataset  # noqa: E402
from src.loop import run_loop  # noqa: E402
from src.strategies import RealData, fresh_real, no_prevention  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--generations", "-G", type=int, default=30)
    parser.add_argument("--n-samples", "-n", type=int, default=1_000)
    args = parser.parse_args()

    for strategy in (fresh_real, no_prevention):
        print(f"{strategy.__name__}: share / true weight, at generation {args.generations} "
              f"[mean over generations 1-{args.generations}]")
        for seed in args.seeds:
            x_train, x_test, config = load_or_make_dataset(seed)
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=LOOP_SPAWN_KEY))
            real = RealData.from_seed(x_train, config, seed)
            metrics, _, _ = run_loop(x_train, x_test, config, args.generations, args.n_samples, rng,
                                     real=real, build_training_set=strategy)
            last = metrics[-1]
            mean = {k: np.mean([row[f"share_{k}"] for row in metrics[1:]]) for k in range(config.n_components)}
            ratios = "  ".join(f"{k}(w={config.weights[k]:g}): {last[f'share_{k}'] / config.weights[k]:.2f} "
                               f"[{mean[k] / config.weights[k]:.2f}]" for k in range(config.n_components))
            print(f"  seed {seed}: {ratios}  off {last['off_distribution_share']:.3f}  "
                  f"W2 {last['wasserstein2']:.3f}  real used {last['real_samples_used']}")


if __name__ == "__main__":
    main()
