"""Recursive training with REAL DATA INJECTION: each generation's training set (size n) is
(1 - x) * n samples from the previous model plus x * n fresh real samples from the true distribution.

Usage (from the repository root):
    python scripts/run_real_data_injection.py                       # x = 0 0.05 0.10 0.25 1.0, seeds 0-4, G=100, n=1000
    python scripts/run_real_data_injection.py --x 0 --seeds 0       # x = 0 reproduces results/no_prevention/seed0

Writes results/real_data_injection/x{100x}/seed{seed}/metrics.csv and samples.npz (x0, x5, x10, x25, x100).
Fresh real data comes from its own stream, SeedSequence(seed, spawn_key=(3,)), so the loop stream
(spawn key 2, as in run_no_prevention.py) is identical for every x.
"""

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_no_prevention import LOOP_SPAWN_KEY, load_or_make_dataset, save_results  # noqa: E402
from src.loop import run_loop  # noqa: E402
from src.strategies import RealSampler, n_real, real_data_injection  # noqa: E402

# Spawn key 3 of the dataset seed: 0 = train, 1 = test (make_dataset.py), 2 = loop, 3 = fresh real data.
FRESH_SPAWN_KEY = (3,)


def x_dirname(x):
    """Folder name with x as a percentage, e.g. 0.05 -> 'x5', 1.0 -> 'x100'."""
    return f"x{round(100 * x, 6):g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--x", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.25, 1.0],
                        help="fractions of fresh real data per generation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--generations", "-G", type=int, default=100)
    parser.add_argument("--n-samples", "-n", type=int, default=1_000, help="training set size per generation")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "real_data_injection")
    args = parser.parse_args()
    out_root = args.out if args.out.is_absolute() else Path.cwd() / args.out

    t_start = time.time()
    for x in args.x:
        m = n_real(x, args.n_samples)
        for seed in args.seeds:
            t_run = time.time()
            print(f"x={x:g} ({m} real + {args.n_samples - m} synthetic per generation), seed {seed}: "
                  f"G={args.generations}", flush=True)
            x_train, x_test, config = load_or_make_dataset(seed)
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=LOOP_SPAWN_KEY))
            real_sampler = RealSampler(config, np.random.default_rng(np.random.SeedSequence(seed, spawn_key=FRESH_SPAWN_KEY)))

            def progress(row):
                g = row["generation"]
                if g % 10 == 0 or g == args.generations:
                    shares = " ".join(f"{row[f'share_{k}']:.3f}" for k in config.rare_idx)
                    print(f"  gen {g:4d}  rare [{shares}]  typical {row['typical_share']:.3f}  "
                          f"W2 {row['wasserstein2']:.3f}  real used {row['real_samples_used']}  "
                          f"({time.time() - t_run:.0f}s)", flush=True)

            metrics, saved, noise_floors = run_loop(
                x_train, x_test, config, args.generations, args.n_samples, rng,
                strategy=partial(real_data_injection, x=x), real_sampler=real_sampler, progress=progress)
            used = {r["generation"]: r["real_samples_used"] for r in metrics}
            out_dir = out_root / x_dirname(x) / f"seed{seed}"
            save_results(out_dir, metrics, saved, noise_floors, config, seed, args,
                         x=x, n_real_per_gen=m,
                         real_samples_used=np.array([used[g] for g in sorted(saved)]))
            print(f"  saved {out_dir} ({time.time() - t_run:.0f}s)", flush=True)
    print(f"Total runtime: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
