"""Recursive training with a prevention strategy (Experiment 2 and later).

Usage (from the repository root):
    python scripts/run_strategies.py --strategy fresh_real --w2-every 5
    python scripts/run_strategies.py --strategy provenance --detector symmetric --acc 0.95 --w2-every 5
    python scripts/run_strategies.py --strategy provenance --detector trained --w2-every 5
    python scripts/run_strategies.py --strategy real_data_injection --frac 0.95 --w2-every 5
    python scripts/run_strategies.py --strategy quality --scorer self --keep 0.5 --w2-every 5 --quality-every 5
    python scripts/run_strategies.py --strategy retrieval --mode uniform --m 500 --frac 0.25 --s 0.5 --w2-every 5 --quality-every 5

Strategies: no_prevention, fresh_real, real_data_injection (--frac), real_reuse_injection (--frac),
provenance (--detector symmetric | biased | trained, --acc, --r, --n-pool), quality (--scorer self | reference,
--keep, --real-frac), retrieval (--mode uniform | query, --m, --frac, --s, --alpha); see src/strategies.py.
--quality-every k adds the quality metrics of src/quality.py.
Writes results/exp2_provenance/<condition>/seed{seed}/metrics.csv, samples.npz and run_info.json (results/exp4_quality
for quality, results/exp6_retrieval for retrieval; same format as run_no_prevention.py plus the strategy's extra
columns; run_info.json also has the settings and spawn keys) and <condition>/condition.json with the settings.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_no_prevention import LOOP_SPAWN_KEY, load_or_make_dataset, save_results  # noqa: E402
from src import strategies as strategies_module  # noqa: E402
from src.data import assign_true_cluster  # noqa: E402
from src.loop import run_loop  # noqa: E402
from src.strategies import (  # noqa: E402
    RealData,
    fresh_real,
    memory_bank,
    no_prevention,
    provenance_filter,
    quality_filter,
    real_data_injection,
    real_reuse_injection,
    retrieval_anchor,
)

STRATEGIES = ("no_prevention", "fresh_real", "real_data_injection", "real_reuse_injection", "provenance", "quality",
              "retrieval")
EXPERIMENTS = {"quality": "exp4_quality", "retrieval": "exp6_retrieval"}  # default output folder; others: exp2
# Random streams (spawn keys of SeedSequence(seed)), saved in run_info.json.
SPAWN_KEYS = {"train": [0], "test": [1], "loop": list(LOOP_SPAWN_KEY), "fresh_real": list(strategies_module.REAL_SPAWN_KEY),
              "detector": list(strategies_module.DETECTOR_SPAWN_KEY), "filter": list(strategies_module.FILTER_SPAWN_KEY),
              "reference": list(strategies_module.REFERENCE_SPAWN_KEY), "bank": list(strategies_module.BANK_SPAWN_KEY),
              "retrieval": list(strategies_module.RETRIEVAL_SPAWN_KEY)}


def condition_name(args):
    """Condition name (and default output folder) from the command-line arguments."""
    if args.strategy in ("no_prevention", "fresh_real"):
        return args.strategy
    if args.strategy == "real_reuse_injection" and args.reuse_pool == "bank":
        return f"real_reuse_injection{args.frac:g}_bank{args.m}"
    if args.strategy in ("real_data_injection", "real_reuse_injection"):
        return f"{args.strategy}{args.frac:g}"
    if args.strategy == "quality":
        return f"quality_{args.scorer}_keep{args.keep:g}" + (f"_real{args.real_frac:g}" if args.real_frac else "")
    if args.strategy == "retrieval":
        return (f"retrieval_{args.mode}_m{args.m}_frac{args.frac:g}" + (f"_alpha{args.alpha:g}" if args.mode == "query"
                                                                        else "") + f"_s{args.s:g}")
    name = f"provenance_{args.detector}" + ("" if args.detector == "trained" else f"_acc{args.acc:g}")
    if args.r != 0.5:
        name += f"_r{args.r:g}"
    if args.n_pool != 1_500:
        name += f"_pool{args.n_pool}"
    return name


def make_strategy(args, seed, x_train, config):
    """Strategy function for one seed. Built per seed because quality filtering and retrieval anchoring hold
    per-seed state (random streams, reference GMM, memory bank); the other strategies are stateless, so this gives
    the same results as one shared strategy."""
    if args.strategy == "no_prevention":
        return no_prevention
    if args.strategy == "fresh_real":
        return fresh_real
    if args.strategy == "real_data_injection":
        return real_data_injection(args.frac)
    if args.strategy == "real_reuse_injection":
        pool = memory_bank(x_train, args.m, seed) if args.reuse_pool == "bank" else None
        return real_reuse_injection(args.frac, pool=pool)
    if args.strategy == "quality":
        return quality_filter(args.scorer, keep=args.keep, real_frac=args.real_frac, seed=seed, x_train=x_train,
                              config=config)
    if args.strategy == "retrieval":
        return retrieval_anchor(args.mode, m=args.m, frac=args.frac, s=args.s, alpha=args.alpha, seed=seed,
                                x_train=x_train, config=config)
    return provenance_filter(args.detector, acc=args.acc, r=args.r, n_pool=args.n_pool)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--frac", type=float, default=0.5,
                        help="real fraction for the injection strategies, anchored fraction for retrieval")
    parser.add_argument("--detector", choices=("symmetric", "biased", "trained"), default="symmetric")
    parser.add_argument("--acc", type=float, default=0.95, help="accuracy of a simulated detector")
    parser.add_argument("--r", type=float, default=0.5, help="real share of the web pool (provenance)")
    parser.add_argument("--n-pool", type=int, default=1_500, help="web pool = 2 * n_pool points (provenance)")
    parser.add_argument("--scorer", choices=("self", "reference"), default="self",
                        help="quality filter score: current model or a reference GMM fitted on x_train")
    parser.add_argument("--keep", type=float, default=0.5, help="share of candidates the quality filter keeps")
    parser.add_argument("--real-frac", type=float, default=0.0, help="fresh real share added after quality filtering")
    parser.add_argument("--mode", choices=("uniform", "query"), default="uniform", help="retrieval: how bank points are picked")
    parser.add_argument("--m", type=int, default=500, help="retrieval: memory bank size (points of x_train)")
    parser.add_argument("--s", type=float, default=0.5, help="retrieval: noise scale, eps ~ N(0, s^2 Sigma_k)")
    parser.add_argument("--alpha", type=float, default=0.5, help="retrieval (query): weight of the bank point")
    parser.add_argument("--reuse-pool", choices=("all", "bank"), default="all",
                        help="real_reuse_injection: draw from all of x_train, or from the retrieval bank of size --m")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--generations", "-G", type=int, default=100)
    parser.add_argument("--n-samples", "-n", type=int, default=1_000, help="training-set size per generation")
    parser.add_argument("--w2-every", type=int, default=1, help="compute the exact Wasserstein-2 every k generations")
    parser.add_argument("--quality-every", type=int, default=0,
                        help="compute the quality metrics (src/quality.py) every k generations (0 = off)")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: results/exp2_provenance/<condition> (exp4_quality for quality, exp6_retrieval "
                             "for retrieval)")
    args = parser.parse_args()

    condition = condition_name(args)
    experiment = EXPERIMENTS.get(args.strategy, "exp2_provenance")
    out_root = args.out or ROOT / "results" / experiment / condition
    out_root = out_root if out_root.is_absolute() else Path.cwd() / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("seeds", "out")}
    (out_root / "condition.json").write_text(json.dumps({"condition": condition, **settings}, indent=2) + "\n")

    t_start = time.time()
    for seed in args.seeds:
        t_seed = time.time()
        print(f"{condition} seed {seed}: G={args.generations}, n={args.n_samples}")
        x_train, x_test, config = load_or_make_dataset(seed)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=LOOP_SPAWN_KEY))
        real = RealData.from_seed(x_train, config, seed)
        strategy = make_strategy(args, seed, x_train, config)

        def progress(row):
            g = row["generation"]
            if g % 10 == 0 or g == args.generations:
                shares = " ".join(f"{row[f'share_{k}']:.3f}" for k in config.rare_idx)
                extra = f"  real share {row['train_real_share']:.2f}" if "train_real_share" in row else ""
                if "true_loglik" in row and not np.isnan(row["true_loglik"]):
                    extra += f"  loglik {row['true_loglik']:.3f}  density {row['density']:.2f}  coverage {row['coverage']:.2f}"
                print(f"  gen {g:4d}  rare [{shares}]  typical {row['typical_share']:.3f}{extra}  "
                      f"({time.time() - t_seed:.0f}s)", flush=True)

        metrics, saved, noise_floors = run_loop(x_train, x_test, config, args.generations, args.n_samples, rng,
                                               real=real, build_training_set=strategy, w2_every=args.w2_every,
                                               quality_every=args.quality_every, progress=progress)
        info = {"condition": condition, "settings": settings, "spawn_keys": SPAWN_KEYS}
        if hasattr(strategy, "pool"):
            info.update({"reuse_pool_m": len(strategy.pool),
                         "reuse_pool_counts": [int(np.sum(assign_true_cluster(strategy.pool, config) == k))
                                               for k in range(config.n_components)]})
        if hasattr(strategy, "bank_counts"):
            info.update({"bank_m": len(strategy.bank), "bank_counts": strategy.bank_counts})
            print(f"  memory bank: {len(strategy.bank)} points, per true cluster {strategy.bank_counts}")
        save_results(out_root / f"seed{seed}", metrics, saved, noise_floors, config, seed, args, info=info)
        print(f"  saved {out_root / f'seed{seed}'} ({time.time() - t_seed:.0f}s)", flush=True)
    print(f"Total runtime: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
