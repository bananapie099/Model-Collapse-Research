# Experiment 1: fixes after review (17 Oct 2026)

The first run (5 seeds) is kept in `results/no_prevention_v1` and `figures/no_prevention_v1`. The rerun with all
fixes is in `results/no_prevention` and `figures/no_prevention` (20 seeds, G = 100, n = 1,000 per generation).

## Fix 1: fresh real data is now fresh

**What was wrong.** The loop passed the 1,000 original training points to the strategy as its "real pool". Real-data
injection and the "fresh real" upper bound would therefore have reused the same points every generation, which is a
different strategy (closer to accumulating the original data).
**What changed.** Strategies now have the signature `build_training_set(gmm, synthetic, real, rng)` and return the
training set plus the number of real samples in it. `real.fresh(m)` draws m new points from the true mixture on its
own random stream (spawn key 3); `real.original` is the original training set. `src/strategies.py` has
`no_prevention`, `fresh_real`, `real_injection(frac)` and `real_reuse_injection(frac)`, and `metrics.csv` logs the
cumulative `real_samples_used`. No-prevention results do not depend on this fix; the later strategy experiments do.

## Fix 2: the generation-0 fit uses 10 random starts

**What was wrong.** With scikit-learn's default `n_init = 1`, the first model often gave the 1% cluster no component of
its own, so part of its loss happened before any recursion and was wrongly counted as model collapse.
**What changed.** `GMM_KWARGS = {"covariance_type": "full", "n_init": 10}` in every generation.
`scripts/check_gen0_coverage.py` counts fits in which every true cluster has a fitted mean within 3 true std:
**8/20 → 14/20** seeds (10 fits per seed: 69/200 → 163/200). Every miss is the 1% cluster, which has only 6–18
training points. It is a search problem: 50 starts give 19/20 and 200 give 20/20, at about 5× the cost.

## Fix 3: far-away points no longer count as rare data

**What was wrong.** Every generated point was given its most likely true cluster, however far away it was. Late in
the run, most points counted for the 1% cluster were more than 3 std from its centre, so dead clusters looked alive.
**What changed.** A point counts for cluster k only if its Mahalanobis distance to the true mean of k is at most 3;
otherwise it is off-distribution (label -1). Shares are still fractions of all points, and the off-distribution share
is logged separately (about 1.1% for a perfect model, 2.9% on average at generation 100). The old rule is available
with `max_std=None`.

## Fix 4: shares are divided by the true weight

**What was wrong.** Shares and half-lives were divided by the generation-0 model's share, so any loss at generation 0
(e.g. a missed 1% cluster) was hidden.
**What changed.** Shares are divided by the cluster's true weight. Half-life = first generation (from 0) with
share / true weight ≤ 0.5; extinction = first generation with share < 0.001 (fewer than 10 of 10,000 evaluation
samples). Both thresholds are command-line options, runs that never reach them are censored ("> 100"), and the
number of censored seeds is reported.

## Fix 5: rare shares are shown per seed, not as mean ± std

**What was wrong.** Rare-cluster shares behave like a random walk (the 7% cluster grew in some seeds and died in
others), so the mean ± std curve matched no real run.
**What changed.** Figure B shows one thin line per seed and the median in bold, one panel per rare cluster plus the
typical clusters. The new Figure D shows survival curves (fraction of seeds in which each cluster is not yet extinct).
Figure C (Wasserstein) keeps mean ± std with the legend moved out of the way; every title states n and the number of
seeds.

## Fix 6: 20 seeds and the rarer variant

**What was wrong.** With 5 seeds, random-walk behaviour dominated the summaries (the 7% half-life rested on 3 seeds).
**What changed.** The default is seeds 0–19. The main run took 68–134 s per seed (about 31 min for 20 seeds in one
process, 8 min in 4 parallel processes). `--rarest-weight 0.005` runs the 0.5% variant into
`results/no_prevention_rarest0.005`.

## Old vs new results (no prevention)

Old: 5 seeds, `n_init = 1`, every point counted, normalised to generation 0. New: 20 seeds, all fixes.
Old extinction values are computed from the old `metrics.csv` with the new threshold (share < 0.001), so they still
use the old counting rule.

| | 7% cluster | 3% cluster | 1% cluster |
|---|---|---|---|
| Half-life, old: median (mean of non-censored; censored) | 81 (43.7; 2/5) | 24 (25.4; 0/5) | 4 (3.6; 0/5) |
| Half-life, new | 27 (32.9; 2/20) | 27.5 (25.1; 4/20) | 3 (5.5; 0/20) |
| Extinction, old | > 100 (–; 5/5) | 33 (35.5; 1/5) | 2 (2.8; 0/5) |
| Extinction, new | > 100 (69.9; 13/20) | 72 (52.8; 7/20) | 6 (13.8; 0/20) |

Final Wasserstein-2 at generation 100 (mean ± std): old 3.02 ± 1.01, new 2.85 ± 0.96 (fresh noise floor 0.61 / 0.64).

## Rarer variant: rarest cluster 0.5%

20 seeds, `--rarest-weight 0.005` (other weights rescaled), 418 s wall-clock in 4 processes.

| | 7% cluster | 3% cluster | 0.5% cluster |
|---|---|---|---|
| Half-life: median (mean of non-censored; censored) | 43.5 (31.7; 6/20) | 15.5 (12.7; 5/20) | 1 (2.1; 0/20) |
| Extinction | > 100 (73.2; 14/20) | > 100 (26.8; 10/20) | 1 (6.2; 0/20) |

Final Wasserstein-2: 2.85 ± 0.72. Generation-0 coverage: 2/20 seeds with `n_init = 1`, 9/20 with `n_init = 10`, so
the 0.5% cluster is often lost by the first fit (about 5 training points), not by recursion.
