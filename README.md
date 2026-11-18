# ML-Research
Which model-collapse prevention strategies best preserve rare data under recursive training of generative models?

Testbed for studying model collapse: generative models trained recursively on their own outputs.

## Ground truth distribution

A 2D mixture of 6 isotropic Gaussians (covariance 0.5 I) with means on a circle of radius 5, 60° apart.

| cluster | weight | type    |
|--------:|-------:|---------|
| 0       | 0.39   | typical |
| 1       | 0.30   | typical |
| 2       | 0.20   | typical |
| 3       | 0.07   | rare    |
| 4       | 0.03   | rare    |
| 5       | 0.01   | rare    |

Going around the circle, typical and rare clusters alternate (order 0, 3, 1, 4, 2, 5 starting at angle 0),
so no two rare clusters are adjacent. The rarest weight can be changed with `--rarest-weight`, which
rescales the other weights so they still sum to 1 (`with_rarest_weight` in `src/data.py`).

## Folders

| folder     | contents |
|------------|----------|
| `src/`     | `data.py`: mixture config, `sample_real`, `assign_true_cluster`, `rare_share`; `loop.py`: recursive training loop; `strategies.py`: how each generation's training set is built; `quality.py`: sample-quality metrics (Experiment 4); Testbed 2: `fmnist_data.py` (classes, weights, splits, fresh real data), `vae.py`, `classifier.py`, `image_metrics.py`, `image_loop.py` |
| `scripts/` | `make_dataset.py` / `plot_dataset.py` for the dataset; `run_no_prevention.py` / `plot_no_prevention.py` for Experiment 1; `run_strategies.py` / `plot_strategies.py` for Experiment 2; `run_real_data_injection.py` / `plot_real_data_injection.py` for Experiment 3; `run_strategies.py --strategy quality` / `plot_strategies.py --experiment exp4` for Experiment 4; `run_strategies.py --strategy verification` / `plot_strategies.py --experiment exp5` for Experiment 5; `run_strategies.py --strategy retrieval` / `plot_strategies.py --experiment exp6` for Experiment 6; `check_gen0_coverage.py` and `sanity_check_strategies.py` for checks; `write_run_info.py` writes `run_info.json` for older runs; Testbed 2: `make_fmnist_dataset.py`, `train_fmnist_classifier.py`, `check_fmnist_gen0.py` (stage 0), `run_fmnist.py` / `run_fmnist_stage1.sh`, `plot_fmnist.py`; strategies 1 and 3: `run_fmnist_injection.sh` / `plot_fmnist_injection.py`, `run_fmnist_verification.sh` / `plot_fmnist_verification.py` |
| `data/`    | saved datasets (`gmm2d_seed{seed}.npz`; Testbed 2: `fmnist_seed{seed}.npz` with split indices, and the Fashion-MNIST download in `fashion_mnist/`, git-ignored) |
| `results/` | experiment outputs (`results/<experiment>/seed{seed}/metrics.csv`, `samples.npz`, `half_life.csv`); Testbed 2 in `results/fmnist/` (`classifier/`, `stage0/`, `<condition>/seed{seed}/`, `summary.csv`) |
| `figures/` | saved plots (Testbed 2: `figures/fmnist/`) |
| `tests/`   | tests for `src/data.py` and `src/strategies.py`; `test_fmnist_data.py` for the Testbed 2 data, generation 0 and resume |
| `docs/`    | `google_doc_updates.md`: what changed in Experiment 1 and why, with the results (text for the planning doc); `real_data_injection_notes.md`: how Experiment 3 relates to the literature; `verification_notes.md`: references, design choices and hypotheses of Experiment 5; `environment.txt`: package versions of the Experiment 4 runs; `fmnist_real_data_injection_notes.md` and `fmnist_verification_notes.md`: literature and hypotheses of Experiment 7, strategies 1 and 3 |

## Usage

Run everything from the repository root:

```bash
pip install -r requirements.txt

python scripts/make_dataset.py --seed 0     # -> data/gmm2d_seed0.npz
python scripts/plot_dataset.py --seed 0     # -> figures/gmm2d_real_seed0.png, figures/gmm2d_weights_seed0.png

# variant with a different rarest weight, e.g. 0.5%
python scripts/make_dataset.py --seed 0 --rarest-weight 0.005  # -> data/gmm2d_rarest0.005_seed0.npz
python scripts/plot_dataset.py --seed 0 --rarest-weight 0.005

# tests (pytest optional)
python -m pytest tests      # or: python tests/test_data.py
```

Each `.npz` file has `x_train` (1,000 × 2), `y_train`, `x_test` (10,000 × 2), `y_test`, `seed`, and the
config (`means`, `covs`, `weights`, `rare_idx`). Load the config with `GMMConfig.from_dict(np.load(path))`.
Train and test sets use independent random streams spawned from `np.random.SeedSequence(seed)`.

To count rare data in model-generated samples, use the true mixture (no fitted model involved):

```python
from src.data import assign_true_cluster, rare_share
rare, typical, per_cluster, off = rare_share(assign_true_cluster(samples))
```

**Counting rule (`max_std`).** `assign_true_cluster` gives each point its most likely true cluster k, but only
if its Mahalanobis distance to mean k (under the true covariance of k) is at most `max_std = 3`; otherwise the
point is labelled `-1` (off-distribution). `rare_share` ignores `-1` in the per-cluster counts but still divides
by all points, so rare + typical + off = 1, and returns the off-distribution share separately. Even exact samples
from the true mixture lie beyond 3 std with probability exp(-4.5) ≈ 1.1%, so a perfect model has share / true
weight ≈ 0.99. `assign_true_cluster(samples, max_std=None)` gives the old rule (every point gets a cluster).

## Reproducibility

Every run is seeded (one master seed per run, independent streams spawned from it), so it is **bit-for-bit
reproducible only on the same machine with the same library versions**. On another machine or with other versions
(numpy, scipy, scikit-learn, POT, BLAS), last-digit differences in an EM fit or a Wasserstein distance are amplified
by the recursion, and individual seeds drift apart after a few generations. Results then agree in distribution
across seeds, not seed by seed (see the checks under Experiments 3 and 4). The final results were therefore all
rerun on one machine (below). `docs/environment.txt` records the environment of the Experiment 4 runs; its header lists the
package versions actually imported, which differ from the `pip freeze` lines for numpy and matplotlib in that
environment.

**Final rerun (`results_final/`, `figures_final/`).** To have every experiment from one machine and one set of
library versions, all conditions of Experiments 1-6 were rerun with `scripts/run_all.sh` on one computer (Apple M1,
macOS 15.7, native arm64 Python 3.11 in the conda environment `mlr-final`; exact versions in `requirements-final.txt`,
full `pip freeze`, CPU, OS and numpy BLAS configuration in `docs/environment_final.txt`):

```bash
CONDA_SUBDIR=osx-arm64 conda create -n mlr-final python=3.11 && conda activate mlr-final
pip install -r requirements-final.txt
mkdir -p logs/results_final && nohup bash scripts/run_all.sh > logs/results_final/run_all.log 2>&1 &
```

- **Determinism**: every job runs with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=VECLIB_MAXIMUM_THREADS=1`
  and `POT_BACKEND_DISABLE_TENSORFLOW=1`; parallelism only through 4 separate processes (`xargs -P 4`), and the Mac is
  kept awake with `caffeinate -i`. Before the run, no prevention for seeds 0 and 1 (G = 20) was run twice: the
  `metrics.csv` and `run_info.json` files were byte-identical. The script checks that the installed versions match
  `requirements-final.txt` and stops otherwise.
- **Settings** as in the experiment sections below (20 seeds, G = 100, n = 1,000). The baselines used by several
  experiments (no prevention, fresh real data, 10% and 25% fresh real injection) run once in
  `results_final/baselines`, with Wasserstein-2 every generation and the quality metrics every 5 generations (the union
  of the experiments' settings; neither measurement draws random numbers, so the shares do not depend on it). The
  experiment folders link to them (relative symlinks), as do Experiment 3's `x0`, `x10`, `x25` and Experiment 5's
  `quality_self_keep0.5` (-> Experiment 4). Experiment 3's `x5` and `x100` are run with `run_strategies.py`
  (`real_data_injection`, the same strategy and random streams as `run_real_data_injection.py`).
- **Checks**: `results_final/checks` holds runs with trivial settings (quality filtering keep = 1, injection frac = 0,
  retrieval frac = 0; seeds 0 and 1, G = 100); `scripts/final_checks.py` confirms that their `metrics.csv` is
  byte-identical to no prevention (`results_final/checks/check_result.txt`).
- **Figures and tables** are regenerated from `results_final` into `figures_final/<experiment>` and the
  `summary.csv` files in `results_final/<experiment>` (`plot_strategies.py --root results_final --figures-root
  figures_final`). `docs/final_vs_previous.md` compares the main numbers of every condition with the previous runs in
  `results/` (Mann-Whitney test per condition and metric; `scripts/compare_final.py`).
- **Runtime** on the Apple M1 (8 GB), 4 processes: the 159 jobs (786 seed runs) took 2 h 20 min wall time (8,403 s; about 9.3 h of process time), plus a few minutes for the checks, figures and comparison. `docs/final_vs_previous.md`: 3 of 232 old-vs-new Mann-Whitney tests give p < 0.05, fewer than the about 12 expected by chance, so the final rerun agrees statistically with the previous runs.

The earlier runs in `results/` stay as they were: Experiments 1, 2, 4 and 6 on this computer with the Intel Anaconda
Python 3.8 under Rosetta (numpy 1.20.1, scikit-learn 1.3.2; `docs/environment.txt`), Experiments 3 and 5 on another
computer (WSL2; Python 3.12, numpy 2.4.6 and scikit-learn 1.9.0 for Experiment 5). They agree with the final rerun in distribution, not seed by seed.

Each seed folder also has a small `run_info.json` (seed, n per generation, noise floors, mixture config), written by
`save_results`, or by `scripts/write_run_info.py` for older runs. `plot_strategies.py` falls back to it when
`samples.npz` is not committed (Experiment 4); only figures that show the saved training sets need `samples.npz`.

## Training-set strategies

Every generation, the loop builds the next training set with a strategy from `src/strategies.py`:

```python
build_training_set(gmm, synthetic, real, rng) -> (training set, number of real samples in it)
```

- `gmm`: the fitted model of the current generation (for later strategies that use `gmm.score_samples`,
  e.g. quality filtering or verification); `synthetic`: its n samples; `rng`: the loop's Generator.
- `real` is a `RealData`: `real.fresh(m)` returns m **new** points from the true mixture (`sample_real`), drawn
  from their own stream `SeedSequence(seed, spawn_key=(3,))`; `real.original` is the original `x_train`.

| strategy | next training set |
|---|---|
| `no_prevention` | the n synthetic samples (lower bound) |
| `fresh_real` | n new real samples every generation (upper bound) |
| `real_data_injection(frac)` | (1 − frac)·n synthetic + frac·n **new** real samples, shuffled together (frac·n rounded to the nearest integer, halves up) |
| `real_reuse_injection(frac)` | (1 − frac)·n synthetic + frac·n points drawn from the original `x_train` |
| `provenance_filter(...)` | n points a real-vs-AI detector judges real, from a web pool of fresh real and synthetic points (Experiment 2) |
| `quality_filter(scorer, keep, real_frac)` | the n highest-scoring of n / keep model samples, optionally plus real_frac·n fresh real points (Experiment 4) |
| `multi_agent_verification(verifier, k, rule, q, real_frac)` | n model samples accepted by a committee of k GMM verifiers (all, majority or any must accept), optionally (1 − real_frac)·n accepted + real_frac·n fresh real points (Experiment 5) |
| `retrieval_anchor(mode, m, frac, s, alpha)` | (1 − frac)·n synthetic + frac·n points anchored to a fixed memory bank of m original training points (Experiment 6) |

`metrics.csv` logs `real_samples_used`: the real points in the training sets of generations 0..g, cumulative,
including the 1,000 real points of generation 0 (so it stays at 1,000 without prevention).

## Experiment 1: recursive training with no prevention

Each generation fits a new `GaussianMixture` (6 components, taken from the config; `covariance_type="full"`,
`n_init=50`, other settings scikit-learn defaults, identical every generation) and trains the next one only on its
own samples.

- Generation 0 is fit on the 1,000 real training points. Generation g+1 is fit on the n synthetic samples from
  generation g (`no_prevention`). Other strategies are passed to `run_loop` as `build_training_set`.
- **Seeds:** one master seed per run. Spawn keys of `SeedSequence(seed)`: 0 and 1 are the dataset's train and test
  streams, 2 is the loop (every fit and every `sample` call gets a fresh integer seed from it), 3 is fresh real data.
- **`n_init=50`:** with fewer random starts, the generation-0 fit often merged the rarest cluster into a
  neighbour, so part of its loss happened before any recursion. `python scripts/check_gen0_coverage.py` fits the
  generation-0 GMM for seeds 0-19 and counts fits in which every true cluster has a fitted mean within 3 true std
  (all misses are the rarest cluster, which has only 6-18 training points at 1% and about 5 at 0.5%):

  | `n_init` | 1 | 10 | 50 |
  |---|---|---|---|
  | rarest 1% | 8/20 | 14/20 | 19/20 |
  | rarest 0.5% (`--rarest-weight 0.005`) | 2/20 | 9/20 | 15/20 |

  With `n_init=200` the 1% case reaches 20/20, so the misses are a search problem, not a property of the best fit.
- Every generation, 10,000 evaluation samples are drawn from the model and labelled with `assign_true_cluster`
  (3-std rule above). `metrics.csv` stores the share of each cluster, the combined rare and typical shares,
  `off_distribution_share`, the Wasserstein distance and `real_samples_used`.
- **Wasserstein distance:** exact Wasserstein-2 (POT `ot.emd2`, squared Euclidean cost, uniform weights) between
  2,000 evaluation samples and a fixed random subsample of 2,000 test points. Not the sliced approximation.
- **Noise floors** (the distance a perfect model would still get): `noise_floor_train` = the 1,000 real training
  points vs the same 2,000 test points, as originally specified; `noise_floor_fresh` = 2,000 fresh samples from the
  true distribution vs the same test points. Only the fresh floor matches the sample sizes of the model curve,
  so it is the fair baseline; the train floor is higher because it uses fewer points.
- Training sets at generations 0, 10, 50 and 100 (clamped to G) are saved in `samples.npz`.
- **Normalisation:** every share is divided by the cluster's **true weight** (`config.weights[k]`; 1.0 = perfectly
  preserved), not by the generation-0 model, so loss that already happens at generation 0 is visible.
- **Half life:** first generation (from 0) where share / true weight <= 0.5 (`--half-life-threshold`).
  **Extinction:** first generation where a cluster's share < 0.001, i.e. fewer than 10 of the 10,000 evaluation
  samples (`--extinction-threshold`). If a run never gets there it is censored and shown as `> G`. The tables give
  the median over all seeds (censored seeds count as `> G`), the mean over non-censored seeds, and the number of
  censored seeds.

```bash
# main run: seeds 0-19, 100 generations, 1,000 samples per generation (the defaults)
python scripts/run_no_prevention.py
python scripts/plot_no_prevention.py        # -> figures/no_prevention/, results/no_prevention/{half_life,extinction}.csv

# faster: 4 background processes writing to the same folder, then plot once all have finished
mkdir -p logs
nohup python scripts/run_no_prevention.py --seeds 0 1 2 3 4      > logs/main_seeds0-4.log   2>&1 &
nohup python scripts/run_no_prevention.py --seeds 5 6 7 8 9      > logs/main_seeds5-9.log   2>&1 &
nohup python scripts/run_no_prevention.py --seeds 10 11 12 13 14 > logs/main_seeds10-14.log 2>&1 &
nohup python scripts/run_no_prevention.py --seeds 15 16 17 18 19 > logs/main_seeds15-19.log 2>&1 &

# rarer rarest cluster (0.5% instead of 1%) -> results/ and figures/no_prevention_rarest0.005
python scripts/run_no_prevention.py --rarest-weight 0.005
python scripts/plot_no_prevention.py --results results/no_prevention_rarest0.005 --figures figures/no_prevention_rarest0.005

# pilot: one seed, 500 generations
python scripts/run_no_prevention.py --seeds 0 -G 500 --out results/no_prevention_pilot
python scripts/plot_no_prevention.py --results results/no_prevention_pilot --figures figures/no_prevention_pilot

# checks
python scripts/check_gen0_coverage.py       # generation-0 coverage, n_init 1 / 10 / 50 (add --rarest-weight 0.005)
python scripts/sanity_check_strategies.py   # fresh_real keeps every cluster, no prevention loses the 1% cluster
```

Figures: `fig_a_scatter.png` (training data at saved generations, first seed; off-distribution points in grey),
`fig_b_shares.png` (share / true weight, one thin line per seed and the median in bold, one panel per rare cluster
and one for the typical clusters combined), `fig_c_wasserstein.png` (distance to the real test set, mean ± std, with
both noise floors), `fig_d_survival.png` (fraction of seeds in which each cluster is not yet extinct; lines that
never leave 1.0 overlap; the legend names those clusters). Rare shares behave like a random walk, so they are never shown as mean ± std.

**Runtime** (measured on the 20-seed rerun with `n_init=50`, 8-core laptop): 97–135 s per seed for G = 100 (about
1.2 s per generation: the exact Wasserstein distance and the 50 EM restarts), about 39 min for 20 seeds in one
process. Split over 4 parallel processes with 2 BLAS threads each (`OMP_NUM_THREADS=2`), the 20 seeds took 603 s of
wall-clock time (632 s for the 0.5% variant). With `n_init=10` it was 68–134 s per seed.

Older runs are kept for comparison (results compared in `docs/google_doc_updates.md`): `*_v1` is the first run (5 seeds, `n_init=1`, old
counting and normalisation); `results/no_prevention_ninit10` and `results/no_prevention_rarest0.005_ninit10` (and the
same under `figures/`) are the 20-seed runs with all fixes but `n_init=10`.

## Experiment 2: data provenance filtering

Question: does filtering training data by provenance (keeping only data a detector judges to be human-made) preserve
rare data, or does the detector remove rare real data because it looks unusual?

**Mechanism** (`provenance_filter` in `src/strategies.py`), every generation:

1. A web pool of 2 × `n_pool` = 3,000 points: a share `r` = 0.5 of fresh real points (`real.fresh`) and the rest
   synthetic samples from the current model.
2. A detector labels every pool point real or synthetic.
3. The next training set is n = 1,000 points drawn without replacement from the points labelled real (all of them if
   fewer survive; `train_size` logs the size).

**Detectors** (one condition each):

| detector | rule |
|---|---|
| symmetric, `acc` | every point is classified correctly with probability `acc`, wherever it lies; `acc` = 0.5 (no information, i.e. plain web mixing), 0.8, 0.95, 1.0 (perfect provenance) |
| density-biased, `acc` = 0.95 | synthetic points: correct with probability `acc`. Real points in the lowest 10% of the true density (estimated once from 200,000 true samples) are wrongly flagged 3× as often as other real points; the two error rates are set so the overall error on real data is still 1 − `acc` (4.2% and 12.5% for `acc` = 0.95). Almost all of the 1% cluster and much of the 3% cluster are "low density" |
| trained | an `MLPClassifier(hidden_layer_sizes=(32, 32), max_iter=500)` on the 2D coordinates, retrained every generation on 1,000 labelled fresh real points (own stream, spawn key 4, never used for model training; logged as `detector_real_used`) and 1,000 new model samples; real if P(real) > 0.5 |

**Baselines:** no prevention (the Experiment 1 results in `results/no_prevention`: `run_strategies.py --strategy
no_prevention` reproduces them exactly), fresh real data (upper bound), and real-data injection at the real share that
the acc 0.95 detector reaches in its training sets (measured 0.95, so real-data injection with frac = 0.95), to compare
provenance filtering and injection at an equal real-data budget. The saved baseline
`results/exp2_provenance/real_injection0.95` was produced by an earlier `real_injection(0.95)`, since replaced by
`real_data_injection`: same mix of 50 synthetic + 950 fresh real points, but appended rather than shuffled, so a rerun
(which writes to `real_data_injection0.95`) gives slightly different numbers.

**Extra metrics.csv columns** (row g describes how generation g's training set was built; NaN in row 0):
`train_size`, `train_real_share`, `pool_real`, `pool_synthetic`, `det_acc` (all pool points), `det_acc_real` (real
points kept), `det_acc_synthetic` (synthetic points removed), `retain_real_k` (share of the real pool points of true
cluster k kept as real) and, for the trained detector, the cumulative `detector_real_used`. `real_samples_used` counts
the real points that entered training sets. The Wasserstein-2 distance is computed every 5 generations (`--w2-every 5`).

**Note on the trained detector.** A real-vs-synthetic classifier estimates whether the true density is higher than the
model's at each point, so with a hard 0.5 threshold it keeps real points only where the model under-represents the data
and removes all points (real or not) where the model over-represents it. Whole clusters are kept one generation and
removed the next, so rare clusters can drop to zero and come back; `plot_strategies.py` therefore also reports the
share of generations each rare cluster spends below the extinction threshold.

```bash
# one condition (20 seeds by default); output in results/exp2_provenance/<condition>
python scripts/run_strategies.py --strategy provenance --detector symmetric --acc 0.95 --w2-every 5
python scripts/run_strategies.py --strategy provenance --detector biased --acc 0.95 --w2-every 5
python scripts/run_strategies.py --strategy provenance --detector trained --w2-every 5
python scripts/run_strategies.py --strategy fresh_real --w2-every 5
python scripts/run_strategies.py --strategy real_data_injection --frac 0.95 --w2-every 5

# compare all conditions -> figures/exp2_provenance/, results/exp2_provenance/{summary,retention}.csv
python scripts/plot_strategies.py
```

Figures: `fig_a_survival.png` (survival of the 1% and 3% clusters: share of seeds in which the cluster has not yet
gone extinct; suits conditions without real data), `fig_a_presence.png` (share of seeds in which the cluster is present,
share >= 0.001, in that generation; with real data a cluster can disappear and come back), `fig_b_shares.png` (median
share / true weight per rare cluster), `fig_c_wasserstein.png` (mean ± std with the fresh noise floor), `fig_d_retention.png` (share of
real pool points each detector keeps, per true cluster, plus synthetic points removed), `fig_e_real_data.png` (share
/ true weight of the 3% and 1% clusters over generations 51-100 vs total real data used).

**Runtime** (20 seeds, G = 100, 8-core laptop, 4 parallel processes with 2 BLAS threads each): 42–76 s per seed for
the simulated detectors and baselines and 86–145 s for the trained detector; about 2.8 hours of process time in total,
43 min of wall-clock time for all 8 conditions (pilot with 2 seeds and G = 20: 86 s).

## Experiment 3: real data injection (x sweep)

Every generation, the training set has n = 1,000 points: (1 − x)·n samples from the previous model plus x·n
**fresh** real samples, i.e. `real_data_injection(x)` for x = 0, 0.05, 0.10, 0.25 and 1.0. x = 0 is no prevention and
x = 1 trains only on fresh real data. Fresh points come from `real.fresh` (own stream, spawn key 3) and are never
reused, so every x uses the same loop random numbers and generation 0 is identical for every x within a seed. See
`docs/real_data_injection_notes.md` for how this relates to Alemohammad et al. (2024, fresh data loop) and Bertrand
et al. (2024).

**Saved results.** `results/real_data_injection` and `figures/real_data_injection` are the 20-seed run with the
current code (`n_init=50`, 3-std counting rule). The strategy never touches the loop's random stream, so on the same
machine the x = 0 runs equal the no-prevention runs exactly. Across machines they do not: `results/no_prevention` was
made on a different computer, and BLAS rounding differences (last digit of e.g. the Wasserstein distance at generation
0) are amplified by the recursion until individual seeds diverge. Compare x = 0 with Experiment 1 statistically, not
seed by seed. Over 20 seeds they agree for the 3% and 1% clusters (10 vs 10 and 13 vs 16 seeds extinct at generation
100) and the Wasserstein distance (2.87 at generation 100 in both). The 7% cluster ends higher here (median share /
true weight 1.07 vs 0.27; 2 vs 7 seeds extinct), which is within chance for 20 seeds (Fisher p = 0.13), because its
outcome varies hugely between seeds. Comparisons between x values are paired: all x come from the same machine and seeds,
and generation 0 is identical. The first run (5 seeds, `n_init=1`, old counting rule, before
the Experiment 1 fixes were merged) is kept as `results/real_data_injection_v1` and `figures/real_data_injection_v1`;
its x = 0 runs equal `results/no_prevention_v1`.

```bash
# x = 0 0.05 0.10 0.25 1.0, seeds 0-19, G = 100, n = 1000 (the defaults)
python scripts/run_real_data_injection.py
python scripts/plot_real_data_injection.py   # -> figures/real_data_injection/, results/real_data_injection/summary.csv
```

Each x value is independent, so runs can be split across processes (e.g. one `--x` per process). Outputs go to
`results/real_data_injection/x{100x}/seed{seed}/` (`x0`, `x5`, `x10`, `x25`, `x100`); `samples.npz` also stores
`x`, `n_real_per_gen` and `real_samples_used` at the saved generations.

Figures: `fig_a_presence.png` (share of seeds in which each rare cluster is present, share >= 0.001, in that
generation, one line per x; there is no survival figure, because with real data clusters can come back),
`fig_d_shares.png` (share over generations per rare cluster and typical total, one line per x),
`fig_e_equilibrium_vs_x.png` (equilibrium share against x), `fig_f_equilibrium_vs_real.png` (equilibrium share
against total real samples used), `fig_g_wasserstein.png` (distance to the test set with the fresh noise floor)
and `fig_h_scatter_final.png` (final-generation training data, first seed, one panel per x; off-distribution points in grey). The bounds x = 0 and
x = 1 are dashed. **Equilibrium share** = mean share over the last 10 generations, per seed.

Figures D, E and F come in four versions: divided by the generation-0 share (default file names) or by the true
weight (`*_vs_true_weight.png`, 1.0 = as common as in reality, the same normalisation as Experiments 1 and 2), each
summarised across seeds by the **median with the 25-75% range** (main files) or by mean ± std (`*_mean.png`). Rare
shares are heavy-tailed across seeds: at x = 0 a stray model component sometimes counts as a rare cluster at many
times its weight (up to 23× for the 1% cluster), so the mean shows the rare clusters as preserved although most seeds
lost them. Read the median versions; the mean versions are kept for comparison. `summary.csv` gives, for each x and
rare cluster, the equilibrium share / true weight (median [25%, 75%] and mean ± std; the generation-0 reference too),
the number of seeds extinct at the last generation (share < 0.001), the half life (first generation >= 1 with
share <= 0.5 × the generation-0 share; this differs from the Experiment 1 definition) and the total real samples.

## Experiment 4: quality filtering

Question: does keeping only the model's "best" samples (cherry-picking, Alemohammad et al. 2024) preserve sample
quality at the cost of rare data? Hypothesis: rare clusters lie in low-likelihood regions, so the filter removes them
first; rare data disappears faster than with no prevention, and faster the stronger the filter.

**Mechanism** (`quality_filter(scorer, keep, real_frac, seed, x_train, config)` in `src/strategies.py`), every
generation with n = 1,000:

1. Candidates = the n synthetic samples of the loop plus ceil(n / keep) − n extra samples from the current model.
2. Every candidate is scored by its log-likelihood under the **scorer**:
   - `self`: the current model (`gmm.score_samples`),
   - `reference`: a GMM fitted once per seed on the original 1,000 training points (same `GMM_KWARGS`) and never
     refitted, i.e. a fixed quality model trained on real data.
3. The n_syn highest-scoring candidates are kept (n_syn = n − m with m = round(real_frac · n)). With `real_frac` > 0,
   m fresh real points are added and shuffled in, exactly as in `real_data_injection`. The candidate pool is
   ceil(n / keep) also when real_frac > 0, so keep 0.5 + real_frac 0.1 keeps 900 of 2,000 candidates.
4. keep = 1 and real_frac = 0 returns the synthetic samples unchanged (no prevention).

**Random streams.** The extra candidates come from their own stream (`FILTER_SPAWN_KEY = (5,)`) and the reference GMM
is fitted with `REFERENCE_SPAWN_KEY = (6,)`, so the filter never draws from the loop stream (spawn key 2): with
keep = 1 the run equals no prevention, and the generation-0 model is the same in every condition of a seed. The
strategy holds per-seed state, so `run_strategies.py` builds every strategy inside the seed loop (for the stateless
strategies this gives byte-identical results).

**Extra metrics.csv columns** (row g describes how generation g's training set was built; NaN in row 0): `keep`,
`real_frac`, `n_candidates`, `filter_retention_k` (share of the candidates of true cluster k, 3-std rule, that were
kept; NaN if there were none), `filter_retention_off` (the same for off-distribution candidates) and `train_comp_k`
(share of the training set in true cluster k). The scorer is stored in `condition.json`.

**Quality metrics** (`src/quality.py`, `run_loop(..., quality_every=k)`; default 0 = off, which leaves metrics.csv
unchanged). Every k generations and at the last one, from the first 2,000 evaluation samples, which the loop already
draws (no extra random numbers):

| column | meaning |
|---|---|
| `true_loglik` | mean log-density of the samples under the true mixture (higher = samples sit in likelier regions) |
| `density` | Naeem et al. (2020), k = 5, vs the same 2,000 test points as the Wasserstein distance: about 1 for a perfect model, above 1 when samples crowd into dense regions |
| `coverage` | Naeem et al. (2020), k = 5: share of test points with a model sample in their 5-NN ball (diversity) |
| `total_variance` | trace of the sample covariance |

Density and coverage use the `prdc` package. The same four metrics for the 2,000 fresh true samples of the noise
floor are saved in `samples.npz` as `noise_floor_fresh_<metric>`.

**Conditions** (20 seeds, G = 100, n = 1,000, `--w2-every 5 --quality-every 5`): self scorer with keep 0.9, 0.75, 0.5,
0.25; reference scorer with keep 0.75, 0.5; self scorer keep 0.5 + 10% fresh real; and the baselines no prevention,
fresh real and real-data injection 10%, rerun with the quality metrics into `results/exp4_quality`.

```bash
# one condition; output in results/exp4_quality/<condition> (e.g. quality_self_keep0.5, quality_reference_keep0.75,
# quality_self_keep0.5_real0.1)
python scripts/run_strategies.py --strategy quality --scorer self --keep 0.5 --w2-every 5 --quality-every 5
python scripts/run_strategies.py --strategy quality --scorer reference --keep 0.75 --w2-every 5 --quality-every 5
python scripts/run_strategies.py --strategy quality --scorer self --keep 0.5 --real-frac 0.1 --w2-every 5 --quality-every 5
# baselines with the quality metrics
python scripts/run_strategies.py --strategy no_prevention --w2-every 5 --quality-every 5 --out results/exp4_quality/no_prevention
python scripts/run_strategies.py --strategy fresh_real --w2-every 5 --quality-every 5 --out results/exp4_quality/fresh_real
python scripts/run_strategies.py --strategy real_data_injection --frac 0.1 --w2-every 5 --quality-every 5 --out results/exp4_quality/real_data_injection0.1

# -> figures/exp4_quality/, results/exp4_quality/{summary,retention,noise_floor}.csv
python scripts/plot_strategies.py --experiment exp4
```

Figures: `fig_a_survival.png` (survival of the 1% and 3% clusters) and `fig_a_presence.png` (presence per generation,
as in Experiment 2; the six filter-only curves overlap: they fall at generation 1, to 0 or, for keep 0.9 and the 1%
cluster, to 0.05), `fig_b_shares.png` (median share / true weight per rare cluster), `fig_c_filter_retention.png`
(share of candidates kept per true cluster), `fig_d_quality_vs_rare.png` (final true log-likelihood and coverage vs
late share of the 1% and 3% clusters, points shifted horizontally per condition, with the fresh-real-data value),
`fig_e_density_coverage.png` (median coverage and density over generations) and `fig_f_wasserstein.png`. `summary.csv`
adds the **equilibrium share** of Experiment 3 (mean share / true weight over the last 10 generations, mean ± std
across seeds) and the final quality metrics. Only CSVs, `condition.json`, `run_info.json` and figures are committed;
`samples.npz` is ignored for this experiment, and `plot_strategies.py` reads `run_info.json` instead.

**Runtime** (20 seeds, G = 100, 8-core laptop, 4 parallel processes with 2 BLAS threads each): 58–96 s per seed (medians:
63–80 s for the self scorer, 76–96 s for the reference scorer and the baselines), about 4.3 hours of process time and
65–70 min of wall-clock time for all 10 conditions if the laptop stays awake (the saved run took longer because the
laptop slept). Pilot with 2 seeds and G = 20: 108 s wall-clock time, 12–29 s per seed.

**Reproducibility note.** In the environment of this run (numpy 1.20.1, scipy 1.10.1, scikit-learn 1.3.2, POT 0.9.5)
neither this branch nor `main` reproduces the saved `results/no_prevention` bit for bit: the shares first differ at
generation 0–22 depending on the seed, because a last-digit difference in an EM fit changes the next generation's
samples. The code of this branch gives byte-identical metrics to `main` for the existing strategies, and the rerun
baselines in `results/exp4_quality` agree with Experiments 1 and 2 statistically, not exactly.
The same holds for real-data injection 10% against Experiment 3 (`results/real_data_injection/x10`, made on another
computer): no seed is identical (the Wasserstein distance differs in the last digits already at generation 0 in 18 of
20 seeds, the shares first differ at generation 0–14), but across the 20 seeds the two runs agree. 1% cluster: late
share median 0.76 [25–75%: 0.54, 1.03] vs 0.56 [0.40, 0.80], equilibrium share 0.62 [0.31, 0.99] vs 0.81
[0.23, 1.06], time extinct 0.11 [0.07, 0.21] vs 0.15 [0.11, 0.22], extinct at generation 100 in 4 vs 4 seeds. 3%
cluster: late share 0.83 [0.72, 0.97] vs 0.88 [0.82, 1.14], equilibrium share 0.86 [0.71, 1.15] vs 0.79 [0.71, 1.10],
never extinct. Final Wasserstein-2: 1.13 [0.94, 1.26] vs 0.92 [0.78, 1.16]. No difference is significant
(Mann–Whitney p = 0.11–0.78).

## Experiment 5: multi-agent verification

Question: does accepting a model sample only when several verifiers approve it preserve rare data, or does
verification act like quality filtering (Experiment 4) and remove rare data first? References, design choices and
hypotheses are in `docs/verification_notes.md`. Hypotheses in short: H1 verification is selection (rare clusters lie
where likelihood is low and are rejected more often); H2 with fixed verifiers each cluster's share shrinks by its
acceptance relative to the overall acceptance every generation; H3 the stricter the rule (all < majority < any), the
faster rare data is lost; H4 fixed verifiers protect a rare cluster only if their training parts contain it; H5 peer
verifiers collapse the model like repeated quality filtering; H6 likelihood rises while coverage falls; H7 10% fresh
real data does not undo the selection.

"Multi-agent" here means a committee: the verifiers vote independently, with no exchange between them.

**Mechanism** (`multi_agent_verification(verifier, k, rule, q, real_frac, max_factor, verifier_n_init, seed, x_train,
config)` in `src/strategies.py`), every generation with n = 1,000:

1. **Verifiers**: k `GaussianMixture` models with the main model's settings (`fit_gmm`: 6 components, full covariance,
   `n_init=50`; `--verifier-n-init` can lower n_init for the verifiers only; not used in the saved runs).
   - `fixed`: fitted once per seed on k disjoint random parts of the original 1,000 training points (one permutation,
     `np.array_split`: 334/333/333 points for k = 3, 200 each for k = 5) and never changed; no new real data.
   - `peer`: refitted every generation; one pool of n new samples is drawn from the current model and each verifier
     is fitted on its own bootstrap resample (with replacement, size n) of the pool.
2. **Threshold**: verifier j accepts a candidate if its log-likelihood under verifier j is at least tau_j, the q
   quantile of the log-likelihoods of verifier j's own training points (recomputed every generation for peer verifiers).
3. **Rule** (`agreement(votes, rule)`): a candidate is accepted if `all` k verifiers accept it, a `majority` (more
   than k / 2), or `any` (at least one).
4. **Fixed training size**: candidates come in batches of n (first the loop's n synthetic samples, then new model
   samples) until n − m are accepted; the first n − m accepted candidates in the order drawn are kept, with
   m = round(real_frac · n). At most `max_factor` · n = 50,000 candidates are drawn per generation; if the cap is
   reached, the smaller training set is used and logged (`cap_reached`). With real_frac > 0, m fresh real points are
   added and shuffled in, as in `real_data_injection`.

**Random streams.** Verifier parts, peer pools, bootstrap resamples and verifier fits use `VERIFIER_SPAWN_KEY = (7,)`;
the extra candidate batches use `CANDIDATE_SPAWN_KEY = (8,)`. The loop stream (spawn key 2) is never used, so
generation 0 is identical to no prevention for the same seed (tested in `tests/test_strategies.py` and checked in the
pilot).

**Conditions** (`results/exp5_verification/<condition>`, 20 seeds, G = 100, n = 1,000, `--w2-every 5 --quality-every 5`):

| condition | verifiers | k | rule | q | fresh real |
|---|---|---|---|---|---|
| `verification_fixed_k3_all_q0.05` | fixed | 3 | all | 0.05 | – |
| `verification_fixed_k3_majority_q0.05` | fixed | 3 | majority | 0.05 | – |
| `verification_fixed_k3_any_q0.05` | fixed | 3 | any | 0.05 | – |
| `verification_fixed_k5_majority_q0.05` | fixed | 5 | majority | 0.05 | – |
| `verification_peer_k3_all_q0.05` | peer | 3 | all | 0.05 | – |
| `verification_peer_k3_majority_q0.05` | peer | 3 | majority | 0.05 | – |
| `verification_fixed_k3_majority_q0.2` | fixed | 3 | majority | 0.20 | – |
| `verification_fixed_k3_majority_q0.05_real0.1` | fixed | 3 | majority | 0.05 | 10% (900 verified + 100 new real points) |

Baselines, rerun on this machine into `results/exp5_verification`: `no_prevention`, `fresh_real`,
`real_data_injection0.1` (10% fresh real data without verification) and `quality_self_keep0.5` (Experiment 4's self
scorer keeping 50%). A rerun of no prevention (seeds 0 and 1, G = 20) on this machine did not reproduce
`results/exp4_quality/no_prevention` exactly (last-digit differences at generation 0, shares apart from generation 2
in seed 0; the Experiment 4 runs were made on another machine with other library versions, see Reproducibility), so
the Experiment 4 runs are not reused. The rerun `no_prevention` and `real_data_injection0.1` are identical, seed by
seed, to `results/real_data_injection/x0` and `x10` (Experiment 3, made on this machine).
`fig_d_quality_vs_rare.png` also shows the other Experiment 4 quality filters from `results/exp4_quality` (made on
the other machine) for comparison only.

**Real-data accounting.** `real_samples_used` counts only real points in training sets (1,000 at generation 0, plus
100 new points per generation with 10% fresh real data). Fixed verifiers reuse the 1,000 original points; this is
logged as `reused_real_verifiers` (1,000 for fixed, 0 for peer) and reported as `reused_real` in `summary.csv`, next
to `new_real_used`.

**Extra metrics.csv columns** (row g describes how generation g's training set was built; NaN in row 0):
`train_size`, `n_candidates` (candidates drawn), `cap_reached`, `accept_rate` (share of all drawn candidates accepted),
`accept_rate_k` (share of the candidates of true cluster k accepted, 3-std rule; NaN if there were none),
`accept_rate_off` (off-distribution candidates), `verifier_accept_j` (share accepted by verifier j alone),
`train_comp_k`, `real_frac` and `reused_real_verifiers`. For fixed verifiers, `run_info.json` also has
`verifier_counts` (training points per true cluster in each verifier's part, 3-std rule) and `verifier_covers`
(per verifier and true cluster: a fitted mean within 3 true std of the true mean, as in `check_gen0_coverage.py`).

```bash
# one condition (20 seeds by default); output in results/exp5_verification/<condition>
python scripts/run_strategies.py --strategy verification --verifier fixed --k 3 --rule majority --q 0.05 --w2-every 5 --quality-every 5
python scripts/run_strategies.py --strategy verification --verifier peer --k 3 --rule all --q 0.05 --w2-every 5 --quality-every 5
python scripts/run_strategies.py --strategy verification --verifier fixed --k 3 --rule majority --q 0.05 --frac 0.1 --w2-every 5 --quality-every 5
# baselines
python scripts/run_strategies.py --strategy no_prevention --w2-every 5 --quality-every 5 --out results/exp5_verification/no_prevention
python scripts/run_strategies.py --strategy quality --scorer self --keep 0.5 --w2-every 5 --quality-every 5 --out results/exp5_verification/quality_self_keep0.5

# all conditions: 4 processes with 2 BLAS threads each (one job line per condition and group of 5 seeds in logs/exp5_jobs.txt)
OMP_NUM_THREADS=2 nohup sh -c "tr '\n' '\0' < logs/exp5_jobs.txt | xargs -0 -P 4 -n 1 sh -c" > logs/exp5.log 2>&1 &

# -> figures/exp5_verification/, results/exp5_verification/{summary,acceptance,noise_floor}.csv
python scripts/plot_strategies.py --experiment exp5
```

Figures: `fig_a_survival.png` / `fig_a_presence.png` (survival and presence of the 1% and 3% clusters),
`fig_b_shares.png` (median share / true weight per rare cluster; the 1% panel is cut at 2), `fig_c_acceptance.png`
(share of candidates accepted per true cluster, off-distribution and overall; mean over the generations in which
the cluster had candidates, and generation 1 only; median across seeds with 25-75% whiskers),
`fig_d_quality_vs_rare.png` (final true log-likelihood and coverage vs late share of the 1% and 3% clusters, with
the Experiment 4 quality filters), `fig_e_wasserstein.png` (mean ± std, with both noise floors) and
`fig_f_verifier_coverage.png` (fixed verifiers, one point per seed: late share, extinction generation and
generation-1 acceptance of the 1% cluster vs its points in the training set and the number of verifiers covering
it). `summary.csv` has the columns of Experiment 6 (half-life, extinction, time extinct, late share, log deviation,
final quality, new and reused real data), with the equilibrium share as median [25%, 75%]; `acceptance.csv` the
acceptance per true cluster (median across seeds, all generations and generation 1). Only CSVs, `condition.json`,
`run_info.json` and figures are committed (`samples.npz` is ignored, as for Experiments 4 and 6).

**Runtime** (20 seeds, G = 100, WSL2, 16 threads, Python 3.12, numpy 2.4.6, scikit-learn 1.9.0, POT 0.9.7;
4 parallel processes with 2 BLAS threads each): 94–112 s per seed for fixed verifiers (mean per condition; they are
fitted once), 261–314 s for peer verifiers (3 new fits with 50 random starts every generation) and 84–109 s for the
baselines; 8.6 hours of process time and 2 hours 10 minutes of wall-clock time for all 12 conditions. The candidate
cap was never reached (at most 2 batches, 2,000 candidates, per generation). Pilot with 2 seeds and G = 20 for all 8
verification conditions: 197 s wall-clock time, 25–37 s per seed (fixed) and 65–69 s (peer).

## Experiment 6: retrieval anchoring

Question: can a fixed "memory bank" of real points, saved once at the start like the database of a retrieval-augmented
generation (RAG) system, keep rare data alive without collecting new real data? No new real data is used after
generation 0.

Hypotheses. H1: uniform retrieval (every bank point equally likely) preserves rare clusters, because the bank keeps
the true proportions. H2: query retrieval (the bank point nearest to a model sample) does not revive a cluster the model
has forgotten, because the model no longer generates queries near it. H3: anchoring on a reused bank works about as
well as reusing the same real points directly (`real_reuse_injection`) and worse than fresh real injection at the
same fraction, especially for the 1% cluster with a small bank.

**Mechanism** (`retrieval_anchor(mode, m, frac, s, alpha, seed, x_train, config)` in `src/strategies.py`):

- **Bank**: m points of the original 1,000 training points, drawn once per seed without replacement (the first m of
  one permutation, stream `BANK_SPAWN_KEY = (10,)`, so the m = 100 bank is part of the m = 500 bank) and never changed.
- Every generation, n_anchor = round(frac · n) training points are anchored and the other n − n_anchor are the first
  synthetic samples of the loop:
  - `uniform`: n_anchor bank points b drawn uniformly with replacement; anchored = b + eps,
  - `query`: n_anchor new model samples x, r = the bank point nearest to each x (Euclidean);
    anchored = (1 − alpha) · x + alpha · r + eps,
  - eps ~ N(0, s² Σ_k): Gaussian noise shaped like Σ_k, the covariance of the current model's component k, where
    k = `gmm.predict` of the bank point; s = 0 adds no noise (exact bank points).
- The training set (plain + anchored) is shuffled. All retrieval random numbers (bank picks, query samples, noise,
  shuffle) come from `RETRIEVAL_SPAWN_KEY = (11,)`; the loop stream is never used, so frac = 0 is exactly no prevention.

**Real-data accounting.** Retrieval uses no new real data (`n_real = 0`, so `real_samples_used` stays at the 1,000
points of generation 0); the reused bank is logged as `reused_real_bank = m`. `summary.csv` reports `new_real_used`
(real points that were not in the generation-0 training set) and `reused_real` (the bank, or the whole training set for
`real_reuse_injection`, whose `real_samples_used` counts every reused point again). It also has `log_dev_k`: per
seed the median over generations 51–100 of |log(share / true weight)| (share / true weight floored at 1e-3, so an
absent cluster scores log 1000 = 6.91), then the median over seeds. 0 = exact; over- and under-representation count
alike, so a late share above 1 (over-representation) is not mistaken for better preservation.

**Extra metrics.csv columns** (NaN in row 0): `n_anchor`, `n_distinct_bank`, `reused_real_bank`, `anchored_comp_k` and
`retrieved_comp_k` (share of the anchored points and of the retrieved bank points in true cluster k, 3-std rule) and
`train_comp_k`. `run_info.json` has the settings, all spawn keys and the bank composition (`bank_counts`, bank points
per true cluster).

**Conditions** (`results/exp6_retrieval/<condition>`, 20 seeds, G = 100, n = 1,000, `--w2-every 5 --quality-every 5`):

| condition | mode | m | frac | alpha | s |
|---|---|---|---|---|---|
| `retrieval_uniform_m500_frac0.25_s0.5` | uniform | 500 | 0.25 | – | 0.5 |
| `retrieval_uniform_m500_frac0.1_s0.5` | uniform | 500 | 0.10 | – | 0.5 |
| `retrieval_uniform_m100_frac0.25_s0.5` | uniform | 100 | 0.25 | – | 0.5 |
| `retrieval_uniform_m500_frac0.25_s0` | uniform | 500 | 0.25 | – | 0 |
| `retrieval_uniform_m1000_frac0.25_s0` | uniform | 1000 (all of `x_train`) | 0.25 | – | 0 |
| `retrieval_query_m500_frac1_alpha0.5_s0.5` | query | 500 | 1.0 | 0.5 | 0.5 |
| `retrieval_query_m500_frac1_alpha1_s0.5` | query | 500 | 1.0 | 1.0 | 0.5 |
| `retrieval_query_m500_frac0.25_alpha0.5_s0.5` | query | 500 | 0.25 | 0.5 | 0.5 |

Baselines: `real_reuse_injection0.25` (25% points drawn from the original training set each generation),
`real_reuse_injection0.25_bank500` (the same, but drawn only from the 500 bank points of the uniform m = 500 conditions:
`--reuse-pool bank --m 500`, `real_reuse_injection(frac, pool=memory_bank(x_train, 500, seed))`; for a comparison of
anchoring and reuse with the same real points),
`real_data_injection0.25` (25% fresh real), `no_prevention` and `fresh_real`. `no_prevention` and `fresh_real` are
copies of the Experiment 4 runs (same settings): rerunning seeds 0 and 1 for 20 generations gave identical metrics,
which `run_info.json` records (`reused_from`, `reproduction_check`). `real_data_injection0.25` was rerun, because the
Experiment 3 run (`x25`) was made on another computer and does not reproduce exactly.

```bash
# one condition (20 seeds by default); output in results/exp6_retrieval/<condition>
python scripts/run_strategies.py --strategy retrieval --mode uniform --m 500 --frac 0.25 --s 0.5 --w2-every 5 --quality-every 5
python scripts/run_strategies.py --strategy retrieval --mode query --m 500 --frac 1.0 --alpha 0.5 --s 0.5 --w2-every 5 --quality-every 5
python scripts/run_strategies.py --strategy real_reuse_injection --frac 0.25 --w2-every 5 --quality-every 5 --out results/exp6_retrieval/real_reuse_injection0.25
python scripts/run_strategies.py --strategy real_reuse_injection --frac 0.25 --reuse-pool bank --m 500 --w2-every 5 --quality-every 5 --out results/exp6_retrieval/real_reuse_injection0.25_bank500
python scripts/run_strategies.py --strategy real_data_injection --frac 0.25 --w2-every 5 --quality-every 5 --out results/exp6_retrieval/real_data_injection0.25

# all conditions: 4 processes, the Mac kept awake (one job line per condition and group of 5 seeds in jobs.txt)
OMP_NUM_THREADS=2 nohup caffeinate -i sh -c "tr '\n' '\0' < jobs.txt | xargs -0 -P 4 -n 1 sh -c" > logs/exp6.log 2>&1 &

# -> figures/exp6_retrieval/, results/exp6_retrieval/{summary,anchoring,noise_floor}.csv
python scripts/plot_strategies.py --experiment exp6
```

Figures: `fig_a_presence.png` / `fig_a_survival.png` (1% and 3% clusters), `fig_b_shares.png` (median share / true
weight per rare cluster), `fig_c_anchoring.png` (share / true weight of the retrieved bank points and the anchored
points per rare cluster over generations, uniform vs query; both shade share / true weight above 1.5 as
over-representation), `fig_d_quality_vs_rare.png` (final true log-likelihood
and coverage vs late share), `fig_e_extinction.png` (median half-life, seeds never extinct and time extinct per rare
cluster), `fig_f_wasserstein.png` (mean ± std, with the fresh and training-set noise floors) and `fig_g_real_data.png`
(log deviation of the 1% cluster, 0 = exact and lower = better, vs total real points used, with the Experiment 3 and 4
conditions and no prevention as a reference line; `fig_g_real_data_share.png` is the same with the late share).
In `fig_b_shares.png` the 1% panel is cut at 2; lines above it get an arrow and their peak value. `anchoring.csv`: bank
points per rare cluster and late retrieved / anchored shares.

**Runtime** (20 seeds, G = 100, 8-core laptop, 4 parallel processes with 2 BLAS threads each, under `caffeinate -i`):
59–167 s per seed (medians 84–116 s; query retrieval with frac = 1 is the slowest), 4.9 hours of process time and
75 min of wall-clock time for the 9 conditions that were run (no prevention and fresh real are copies); the two
follow-up conditions (`real_reuse_injection0.25_bank500`, `retrieval_uniform_m1000_frac0.25_s0`) took 15 min. Pilot with
2 seeds and G = 20 for all 11 conditions: 169 s wall-clock time, 17–37 s per seed.

## Testbed 2: Fashion-MNIST

The second testbed swaps the 2D mixture for images: Fashion-MNIST (28 × 28 grey images of 10 clothing classes)
with an unconditional convolutional VAE as the generative model. The strategy interface, the metric names, the summary
metrics and the folder layout are the same as in the 2D experiments. The 2D code is unchanged; Testbed 2 lives in new
files next to it. Stage 1 runs the two baselines (no prevention, fresh real data); the strategies follow later.

**Classes and weights** (`CLASS_WEIGHTS` in `src/fmnist_data.py`, set in one place by `RARE_WEIGHTS`):

| class | weight | type |
|---|---:|---|
| Ankle boot (9) | 0.07 | rare |
| Bag (8) | 0.03 | rare |
| Trouser (1) | 0.01 | rare |
| T-shirt/top, Pullover, Dress, Coat, Sandal, Shirt, Sneaker | 0.89 / 7 = 0.127 each | typical |

**Data** (`build_split`, `FMNISTRealData` in `src/fmnist_data.py`; `data/fmnist_seed{seed}.npz` stores only indices
into the official torchvision download in `data/fashion_mnist/`):

- **Generation 0 set**: n = 10,000 images of the official train split with exact proportions (largest-remainder
  counts: 100 trousers, 300 bags, 700 ankle boots, 1,271 or 1,272 per typical class).
- **Fresh pool**: all other official train images (about 50,000), kept per class. `real.fresh(m)` draws m images with
  the true proportions, without replacement until a class runs out, then with replacement from that class; draws made
  with replacement are counted (`fresh_with_replacement`). The typical classes run out at generation 4 of fresh real.
- **Held-out test set**: the largest subset of the official test split with the true proportions (7,866 images:
  1,000 per typical class, 551 ankle boots, 236 bags, 79 trousers).

**Random streams** (spawn keys of `np.random.SeedSequence(seed)`, `SPAWN_KEYS`): 0 generation 0 set, 1 test subset,
2 loop (VAE torch seeds, latents of the next training set), 3 fresh real data, 12 evaluation (evaluation latents, fresh
noise floor). Generation 0 therefore depends only on keys 0 and 2 and is identical in every condition of a seed
(checked for all 5 seeds of stage 1).

**Evaluation classifier** (`src/classifier.py`, `scripts/train_fmnist_classifier.py`): a small CNN (2 conv layers, a
128-unit feature layer, dropout 0.3) trained once on the full balanced train split (15 epochs, seed 0). It is used only
for evaluation. Test accuracy 0.918 (per class 0.73 for Shirt to 0.98 for Trouser and Bag); confusion matrix in
`results/fmnist/classifier/confusion_matrix.csv` and `figures/fmnist/classifier_confusion.png`.

- **Off distribution rule**: an image whose highest class probability is below 0.457 is labelled off distribution.
  The threshold is set so that 1% of real held-out images (weighted to the true proportions) fall below it.
- **Perfect model reference**: the share / true weight the classifier gives real held-out images (Trouser 1.06, Bag
  1.05, Ankle boot 1.04, off share 0.010). It is drawn as a dashed line in the share figures.

**VAE** (`src/vae.py`): convolutional, latent dimension 16, Bernoulli decoder; the images are the decoder means (no
pixel sampling). Retrained from scratch every generation with identical settings (Adam, lr 1e-3, batch 128, 50
epochs); the torch seed of each fit comes from the loop stream. The 50 epochs were chosen in stage 0
(`scripts/check_fmnist_gen0.py`, seeds 0-4, 10 to 80 epochs; `results/fmnist/stage0/`, `figures/fmnist/stage0/`).

**Metrics** (`src/image_metrics.py`, every generation on 10,000 evaluation images):

- `share_k`, `norm_share_k` (share / true weight), `rare_share`, `typical_share`, `off_distribution_share`, and
  `share_rel_gen0_k` (share / the same seed's generation 0 share, because the generation 0 VAE already distorts the
  classes: Ankle boot about 1.8 and Bag about 1.6 of their true weight, Sandal about 0.2).
- `fid`: Fréchet distance between the classifier's 128-d feature layer of the evaluation images and of the test set.
- `density`, `coverage`: prdc with k = 5 and equal sample sizes (7,866).
- `mean_confidence`: mean highest class probability.
- `real_samples_used`, `new_real_used`, `reused_real_used`, `fresh_with_replacement` (cumulative).
- Noise floors in `run_info.json`: the generation 0 training set vs the test set (FID 0.34, coverage 0.97) and 10,000
  fresh real images vs the test set (FID 0.36, coverage 0.97, mean confidence 0.92).

Summary metrics as in the 2D experiments: half life (share / true weight ≤ 0.5), extinction (share < 0.001), never
extinct, time extinct, and the **late share: mean share / true weight over generations 11-20 per seed, median over
seeds**. Rare shares are always medians over seeds.

```bash
pip install -r requirements.txt   # CPU torch: pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python scripts/make_fmnist_dataset.py --seed 0          # downloads Fashion-MNIST, -> data/fmnist_seed0.npz
python scripts/train_fmnist_classifier.py               # -> results/fmnist/classifier/
python scripts/check_fmnist_gen0.py --seed 0 --epochs 10 20 40 50 60 80 --threads 4   # stage 0
python scripts/check_fmnist_gen0.py --full-generation 50 --threads 4                  # timing of one generation

# stage 1: one condition, some seeds -> results/fmnist/<condition>/seed{seed}/
python scripts/run_fmnist.py --strategy no_prevention --seeds 0 1 2 3 4 --epochs 50 --threads 4
# all of stage 1, detached (3 processes x 4 threads); rerun the same line after an interruption to resume
mkdir -p logs/fmnist && nohup setsid bash scripts/run_fmnist_stage1.sh > logs/fmnist/stage1.log 2>&1 &

python scripts/plot_fmnist.py                           # -> figures/fmnist/, results/fmnist/summary.csv
python -m pytest tests/test_fmnist_data.py
```

**Interruptions.** After every generation a seed saves its state (loop results, random generator states, fresh pool
state) to `seed{seed}/checkpoint.pkl`. Rerunning the same command skips finished seeds and continues an interrupted
one after its last finished generation, with identical results as long as `--threads` is the same (results on the CPU
depend on the thread count). The checkpoint is deleted when the seed is saved. Pausing with `kill -STOP` / `kill -CONT`
also works, but the paused time is counted in `train_time_s` and `runtime_s`.

**Outputs per seed**: `metrics.csv`, `run_info.json` (settings, spawn keys, device, threads, versions, noise floors,
config), image grids `samples_gen{g}.png` and `rare_gen{g}_class{k}.png`, and `samples.npz` (training sets, evaluation
images and their labels at generations 0, 5, 10 and 20, uint8; git-ignored because of its size, about 40 MB per seed).

**Figures** (`figures/fmnist/`, 300 dpi): `fig_a_samples.png` (64 evaluation images at generations 0, 5, 10, 20, seed
0), `fig_b_shares.png` (share / true weight of each rare class and of the typical classes, per seed and median, with
the perfect model reference), `fig_c_survival.png` (share of seeds not yet extinct), `fig_d_fid.png` (FID, median and
range, with both noise floors), `fig_e_density_coverage.png`, `fig_f_rare_grids.png` (images assigned to each rare
class at generations 0, 10, 20), `fig_g_shares_rel_gen0.png` (share / generation 0 share) and `fig_h_confidence.png`
(mean confidence with the real-data level). `results/fmnist/summary.csv` holds the summary metrics.

**Runtime** (CPU only: AMD Ryzen 7 7735HS, 8 cores, WSL2, 9 GB RAM, no GPU; torch 2.15.0+cpu): stage 1 ran as 3
processes with 4 threads each. Median 5 min per generation (about 300-320 s; 220 s when one process ran alone),
about 1 h 45 min per seed (21 VAE fits), peak memory 1.9 GB per process. The 10 seed runs took about 7.8 h of wall
time; the logged total (83,771 s) includes a 15.5 h overnight pause. Classifier training: 6 min with 8 threads.

### Strategy: provenance filtering with a trained detector (Experiment 7)

Condition `provenance_trained_r0.5` (`ProvenanceTrained` in `src/image_strategies.py`; notes in
`docs/fmnist_provenance_notes.md`). Each generation: a web pool of 10,000 fresh real images and the loop's 10,000 VAE
images; a new 2-output `FashionCNN` detector (5 epochs, fixed) is trained on 5,000 real images (reserved once per seed
with spawn key 4, removed from the fresh pool, reused every generation) and 5,000 new VAE images; the next training set
is 10,000 images drawn (spawn key 5) from those with P(real) > 0.5, topped up with the highest-P(real) images if fewer
survive. The strategy never draws from the loop stream, so generation 0 is identical to no prevention. Extra metrics:
`train_real_share`, `topped_up`, `topped_up_synthetic`, `det_acc`, `det_acc_real`, `det_acc_synthetic`,
`retain_real_k` (true labels), `removed_synthetic_k` (evaluation classifier labels, reporting only), `fresh_drawn`.

```bash
python scripts/run_fmnist.py --strategy provenance --r 0.5 --seeds 0 1 2 3 4 --epochs 50 --threads 4
# detached, 2 processes x 4 threads (macOS has no setsid: use nohup caffeinate -i instead)
CONDITIONS=provenance_trained_r0.5 TAG=provenance PARALLEL=2 THREADS=4 \
  nohup setsid bash scripts/run_fmnist_stage1.sh > logs/fmnist/provenance.log 2>&1 &
python scripts/plot_fmnist_provenance.py   # -> figures/fmnist/provenance/, detector_summary.csv, summary.csv rows
python -m pytest tests/test_image_strategies.py
```

**Runtime** (Apple M1, 8 cores, 8 GB RAM, macOS, CPU only; torch 2.15.0): 2 processes with 4 threads each. Median
6 min per generation (VAE 358 s, detector training 16 s, rest of the filter 4 s, evaluation 5 s), about 2 h 15 min
per seed (1 h 26 min when one process ran alone), peak memory 1.1-1.4 GB per process; 5.9 h of wall time for 5
seeds. This is a different computer from the stage 1 baselines, so results match them across seeds, not bit for bit.

### Strategy: quality filtering with a classifier confidence score (Experiment 7)

Condition `quality_conf_keep0.5` (`QualityConfidence` in `src/image_strategies.py`; notes in
`docs/fmnist_quality_notes.md`). Each generation: 20,000 VAE candidates (the loop's 10,000 plus 10,000 extra drawn with
spawn key 8); each gets the highest class probability of a scorer `FashionCNN` (same settings and training data as the
evaluation classifier, own seed from spawn key 6, trained once per seed and saved as `seed{seed}/scorer.pt`, loaded on
resume); the next training set is the 10,000 highest-scoring candidates. No real data is added. The strategy never
draws from the loop stream, so generation 0 is identical to no prevention. Extra metrics: `kept_k` and `kept_off`
(classes by the evaluation classifier, reporting only), `cand_share_k`, `train_share_k`, `score_mean_k`,
`score_threshold`, `score_mean_kept`, `score_mean_dropped`, `scorer_eval_corr`, `scorer_eval_spearman`,
`scorer_eval_label_agreement`, `train_size`.

```bash
python scripts/run_fmnist.py --strategy quality --keep 0.5 --seeds 0 1 2 3 4 --epochs 50 --threads 4
# detached on macOS, 2 processes x 4 threads (keep the lid open: caffeinate -i does not stop clamshell sleep)
CONDITIONS=quality_conf_keep0.5 TAG=quality PARALLEL=2 THREADS=4 \
  nohup caffeinate -i bash scripts/run_fmnist_stage1.sh > logs/fmnist/quality.log 2>&1 &
python scripts/plot_fmnist_quality.py   # -> figures/fmnist/quality/, quality_summary.csv, summary.csv rows
python -m pytest tests/test_image_strategies.py
```

**Runtime** (Apple M1, 8 cores, 8 GB RAM, macOS, CPU only; torch 2.15.0): 2 processes with 4 threads each. Median
6 min per generation (VAE 358 s, extra candidates under 1 s, scoring 2 s, evaluation 5 s) plus about 5 min once per
seed for the scorer, about 2 h 10 min per seed (1 h 27 min when one process ran alone), peak memory 1.3-1.4 GB per
process. The 5 seeds took 55 h of wall time only because the Mac slept with the lid closed for about 2 days; awake,
the run needs about 6 h.

### Strategy: retrieval anchoring and its direct-reuse baseline (Experiment 7)

Conditions `retrieval_uniform_m10000_frac0.25_s0.5` (`RetrievalAnchor` in `src/image_strategies.py`) and
`real_reuse_injection0.25` (`RealReuse`); notes in `docs/fmnist_retrieval_notes.md`. The bank is the seed's whole
generation-0 training set (10,000 images), fixed. Anchoring, each generation: the first 7,500 VAE images plus 2,500 bank
images retrieved uniformly with replacement, each encoded by the current VAE, z = mu + s sigma eps with s = 0.5, and
decoded to mean pixels; the 10,000 images are shuffled. Direct reuse: the first 7,500 VAE images plus 2,500 bank images
drawn without replacement within a generation, shuffled. Both draw only from the retrieval stream (spawn key 11; the
2D bank key 10 is not needed because the bank is the whole set), so generation 0 is identical to no prevention, and
both count the 2,500 bank images as reused real images (`reused_real` 2,500, `new_real` 0). Extra metrics:
`retrieved_k` (true labels), `anchored_k`, `anchored_off`, `anchor_fidelity_k` (evaluation classifier),
`train_k`, `train_off`, `n_distinct_bank`, `n_anchor`, `train_size`, `anchor_time_s`; anchoring also saves
`seed{seed}/anchor_pairs.npz` (first 16 retrieved images of each rare class at generations 1, 5, 10, 20).

```bash
python scripts/run_fmnist.py --strategy retrieval --frac 0.25 --s 0.5 --seeds 0 1 2 3 4 --epochs 50 --threads 4
python scripts/run_fmnist.py --strategy real_reuse --frac 0.25 --seeds 0 1 2 3 4 --epochs 50 --threads 4
# detached on macOS, 2 processes x 4 threads, anchoring first (keep the lid open and the charger in)
(CONDITIONS=retrieval_uniform_m10000_frac0.25_s0.5 TAG=retrieval PARALLEL=2 THREADS=4 caffeinate -i bash scripts/run_fmnist_stage1.sh;
 CONDITIONS=real_reuse_injection0.25 TAG=retrieval PARALLEL=2 THREADS=4 caffeinate -i bash scripts/run_fmnist_stage1.sh) \
  > logs/fmnist/retrieval.log 2>&1 &
python scripts/plot_fmnist_retrieval.py   # -> figures/fmnist/retrieval/, retrieval_summary.csv, wilcoxon.csv, summary.csv rows
python -m pytest tests/test_image_strategies.py
```

**Runtime** (Apple M1, 8 cores, 8 GB RAM, macOS, CPU only; torch 2.15.0): 2 processes with 4 threads each. Median
per generation: VAE 370 s (reuse 356 s), encoding and decoding the 2,500 anchored images 1 s, evaluation 6 s. About
2 h 18 min to 2 h 24 min per seed for anchoring and 2 h 9 min to 2 h 18 min for reuse (1 h 23 min for the fifth seed,
which ran alone), peak memory 1.2 to 1.5 GB per process. Both conditions together took 11 h 55 min of wall time.

### Strategy: real data injection (Experiment 7)

Strategy 1 on images, the image version of Experiment 3. Every generation the next VAE trains on n = 10,000 images:
(1 − x)·n images from the current VAE plus x·n **fresh** real images, for x = 0.05, 0.10, 0.25 and 0.50. x = 0 is
no prevention and x = 1 is fresh real data (the stage 1 runs). The strategy is the 2D `real_data_injection(x)` from
`src/strategies.py`, unchanged: m = x·n real images come from `real.fresh(m)` with exact class counts (largest
remainder), are shuffled with the synthetic images by the fresh data stream (spawn key 3) and never touch the loop
stream. Generation 0 is therefore identical for every x within a seed (checked for all 5 seeds), and the x = 0 runs
reproduce no prevention exactly: a rerun of seed 0 for 5 generations matched `results/fmnist/no_prevention/seed0` in
every column except the timing columns, so the stage 1 runs are used as x = 0 and x = 1. Notes on the literature
(Alemohammad et al. 2024, Bertrand et al. 2024, Shumailov et al. 2024) and the hypotheses are in
`docs/fmnist_real_data_injection_notes.md`.

**Real images per generation** (seed 0): x = 0.05 gives 5 trousers, 15 bags, 35 ankle boots and 63 or 64 images of
each typical class; x = 0.10 gives 10, 30, 70 and 127 or 128; x = 0.25 gives 25, 75, 175 and 317 or 318; x = 0.50
gives 50, 150, 350 and 635 or 636. The fresh pool has 4,728 or 4,729 images per typical class, so the typical
classes run out at generation 15 for x = 0.25 and at generation 8 for x = 0.50; later draws repeat pool images (11,400
and 57,600 repeats per seed). x = 0.05 and 0.10 never repeat.

**Extra columns** in `metrics.csv` (all strategies; they do not change the existing columns): `fresh_real_k`
(k = 0..9, fresh real images of class k added to the training set built after the previous generation; 0 in row 0)
and `fresh_repeats` (draws made with replacement in that generation). `fresh_with_replacement` stays cumulative.
`FMNISTRealData.drawn_per_class` counts the fresh draws per class and is saved in the checkpoint.

**Equilibrium share**: per seed, the mean share / true weight over the last 5 generations (16 to 20), reported as the
median [25%, 75%] over seeds. With 20 generations this replaces the last 10 of 100 generations used in 2D.

```bash
# x = 0.05 0.10 0.25 0.50, seeds 0-4, G = 20, n = 10,000; detached, 3 processes x 4 threads; rerun to resume
mkdir -p logs/fmnist && nohup setsid bash scripts/run_fmnist_injection.sh > logs/fmnist/injection.log 2>&1 &
# one x and some seeds by hand -> results/fmnist/real_data_injection/x{100x}/seed{seed}/
python scripts/run_fmnist.py --strategy real_data_injection --frac 0.10 --seeds 0 1 --epochs 50 --threads 4

python scripts/plot_fmnist_injection.py   # -> figures/fmnist/real_data_injection/, results/fmnist/real_data_injection/summary.csv
python -m pytest tests/test_fmnist_injection.py
```

**Summary** (`results/fmnist/real_data_injection/summary.csv`): per x and rare class (and the typical classes
combined) the half life, extinction, seeds never extinct, time extinct, late share (generations 11 to 20), late share
relative to generation 0, log deviation, equilibrium share with its 25% and 75% values, real images used, repeated
draws and the final FID, coverage and density. Main numbers (equilibrium share / true weight, medians over 5 seeds;
FID and coverage at generation 20):

| x | Trouser (1%) | Bag (3%) | Ankle boot (7%) | Typical combined | FID | Coverage | Real images used |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 (no prevention) | 0.00 | 1.47 | 0.11 | 0.40 | 280.15 | 0.005 | 10,000 |
| 0.05 | 0.00 | 1.96 | 1.41 | 0.58 | 194.49 | 0.073 | 20,000 |
| 0.10 | 0.05 | 2.05 | 1.50 | 0.63 | 156.96 | 0.139 | 30,000 |
| 0.25 | 0.38 | 1.55 | 2.03 | 0.71 | 113.43 | 0.264 | 60,000 |
| 0.50 | 0.82 | 1.54 | 2.14 | 0.75 | 90.46 | 0.359 | 110,000 |
| 1 (fresh real data) | 0.74 | 1.66 | 1.90 | 0.80 | 66.39 | 0.512 | 210,000 |

Trouser is extinct (share < 0.001) at some point in every seed for x = 0.05 and 0.10, in 2 of 5 seeds for x = 0.25
and in none for x = 0.50. The Bag shares above 1 at x = 0, 0.05 and 0.10 are not preserved bags: at generation 20 the
images labelled Bag are mostly dark blobs (seed 0), while at x = 0.25 and 0.50 they look like bags.

**Figures** (`figures/fmnist/real_data_injection/`, 300 dpi): `fig_a_shares.png` (share / true weight over
generations per rare class and for the typical classes, one line per x, median with the 25% to 75% band, x = 0 and
x = 1 dashed, the perfect model reference dotted), `fig_b_survival.png` (share of seeds in which each rare class is not
yet extinct), `fig_c_equilibrium_vs_x.png` (equilibrium share against x, bars 25% to 75%),
`fig_d_equilibrium_vs_real.png` (the same against the total real images used), `fig_e_fid_coverage.png` (FID and
coverage over generations with both noise floors) and `fig_f_samples.png` (48 evaluation images at generation 20,
seed 0, one row per x). The x values share one green hue from light (0.05) to dark (0.50).

**Runtime**: same computer and settings as stage 1 (3 processes × 4 threads). Median 4.5 to 5 min per generation
(272 to 301 s including evaluation); an uninterrupted seed took 1 h 25 min to 1 h 50 min. The 20 seed runs were
interrupted twice (the computer was switched off) and resumed from their checkpoints; they finished on 16 Nov 2026.

### Strategy: multi-agent verification (Experiment 7)

Strategy 3 on images, the image version of Experiment 5 (`multi_agent_verification_images` in
`src/image_verification.py`). Every generation the current VAE draws candidate images in batches of 10,000 (the
first batch is the loop's own samples), and a committee of K = 3 verifiers judges every candidate. The next VAE trains
on the first 10,000 accepted candidates in the order drawn (9,000 accepted plus 1,000 fresh real images in the
"+ 10% real" condition). At most 20·n candidates are drawn per generation; in this run every generation needed
exactly 2 batches (20,000 candidates) and the cap was never reached.

- **Verifier**: a CNN with the architecture and training settings of the evaluation classifier (`FashionCNN`), trained
  from its own seed on its own real images. 20% of its images are held out (early stopping and threshold). The
  evaluation classifier is never a verifier; it only labels candidates for the logs.
- **Vote**: a verifier accepts a candidate if its highest class probability is at least tau_k, the q quantile
  (q = 0.05) of its highest class probability on its held-out images, and it names a class.
- **Rules**: all (every verifier accepts and all name the same class), majority (at least 2 of 3 accept and name the
  same class), any (at least one accepts).
- **Fixed verifiers**: trained once per seed on 3 disjoint random parts of the 10,000 generation-0 images (about
  3,333 each, 24 to 42 trousers), with their real labels, and never changed. They reuse the generation-0 images and
  use no new real data. Median held-out accuracy 0.80; median test accuracy on real trousers 0.84 (the evaluation
  classifier: 0.98).
- **Random streams**: verifiers use spawn key 7 and extra candidates key 8, as in 2D, so generation 0 is identical to
  no prevention for the same seed.
- **Peer verifiers** (retrained every generation on the committee's own accepted images) are implemented
  (`--verifier peer`, condition 5 of the launcher) but were not run.

Notes on the literature (Feng et al. 2025, Yi et al. 2026, Alemohammad et al. 2024), the differences from Experiment 5
and the hypotheses V1 to V7 (they refine the planning doc's H3 for this strategy) are in
`docs/fmnist_verification_notes.md`.

**Conditions** (`results/fmnist/verification/<condition>/`, G = 20, n = 10,000, 50 VAE epochs):

| Condition | Verifiers | K | Rule | q | Real data | Seeds |
|---|---|---|---|---|---|---|
| `fixed_k3_majority_q0.05` (main) | fixed | 3 | majority | 0.05 | – | 5 |
| `fixed_k3_all_q0.05` | fixed | 3 | all | 0.05 | – | 3 |
| `fixed_k3_any_q0.05` | fixed | 3 | any | 0.05 | – | 3 |
| `fixed_k3_majority_q0.05_real0.1` | fixed | 3 | majority | 0.05 | 10% fresh | 5 |

Baselines: no prevention and fresh real data (stage 1), 10% real data without verification (strategy 1, x = 0.10)
and quality filtering (`quality_conf_keep0.5`; run on another computer, so compared across seeds only).

**Extra columns** in `metrics.csv` (verification runs only; NaN in row 0): `accept_rate` (overall acceptance),
`accept_rate_k` and `accept_rate_off` (acceptance of candidates the evaluation classifier labels as class k or off
distribution), `n_candidates`, `n_candidates_k`, `n_candidates_off`, `cap_reached`, `real_frac`,
`reused_real_verifiers`, `verifier_accept_j` and `verifier_accept_j_classk` (k = 1, 8, 9; what verifier j alone
accepts), `verifier_tau_j` and `train_comp_k` (share of the accepted VAE images
that the evaluation classifier labels as class k). Per seed,
`verifiers.json` holds each verifier's class counts, held-out and test accuracy per class and tau, and
`verification_examples.npz` up to 64 accepted and rejected candidates per rare class at generations 1 and 10. The
checkpoint also stores the verifiers, so a resumed run is identical.

```bash
# conditions 1-4 (seeds 0-4); detached, 3 processes x 4 threads; rerun to resume. JOBS picks "condition seed" pairs.
mkdir -p logs/fmnist && JOBS="1 0,4 0,2 0,3 0,1 1,4 1,2 1,3 1,1 2,4 2,2 2,3 2,1 3,4 3,1 4,4 4" \
  nohup setsid bash scripts/run_fmnist_verification.sh > logs/fmnist/verification.log 2>&1 &
# one condition by hand -> results/fmnist/verification/fixed_k3_majority_q0.05/seed{seed}/
python scripts/run_fmnist.py --strategy verification --verifier fixed --k 3 --rule majority --q 0.05 --seeds 0 \
  -G 20 -n 10000 --epochs 50 --threads 4

python scripts/plot_fmnist.py --experiment verification   # -> figures/fmnist/verification/, summary.csv, acceptance.csv
python -m pytest tests/test_fmnist_verification.py
```

**Summary** (`results/fmnist/verification/summary.csv`, same columns as strategy 1 plus candidates drawn and cap
reached; `acceptance.csv`: acceptance per class at generation 1 and over all generations). Main numbers (equilibrium
share / true weight over generations 16 to 20, medians over seeds; FID, coverage and mean classifier confidence at
generation 20):

| Condition | Trouser (1%) | Bag (3%) | Ankle boot (7%) | Typical combined | FID | Coverage | Confidence | Acceptance (gen 1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no prevention | 0.00 | 1.47 | 0.11 | 0.40 | 280.15 | 0.005 | 0.44 | |
| verification, majority | 0.00 | 0.16 | 2.62 | 0.38 | 238.04 | 0.011 | 0.61 | 0.79 |
| verification, all | 0.00 | 0.00 | 0.03 | 0.93 | 264.91 | 0.004 | 0.72 | 0.60 |
| verification, any | 0.00 | 5.60 | 1.56 | 0.24 | 247.88 | 0.009 | 0.48 | 0.93 |
| majority + 10% real | 0.05 | 1.62 | 2.59 | 0.65 | 139.01 | 0.163 | 0.70 | 0.79 |
| 10% real, no verification | 0.05 | 2.05 | 1.50 | 0.63 | 156.96 | 0.139 | 0.62 | |
| fresh real data | 0.74 | 1.66 | 1.90 | 0.80 | 66.39 | 0.512 | 0.75 | |

Trouser goes extinct in every seed of every verification condition (median generation 3; with 10% real data 6, and
it comes back now and then). Without real data, verification moves the collapse towards other classes rather than
stopping it: under "all" the model ends mostly as sneakers (median Sneaker share 0.68 at generation 20), under "any"
the Bag excess is grey blobs (seed 0, checked by eye). The Bag equilibrium of the majority rule varies widely between
seeds (0.03 to 4.46).

**Figures** (`figures/fmnist/verification/`, 300 dpi): `fig_a_survival.png` (survival and presence of Trouser and
Bag), `fig_b_shares.png` (share / true weight of each rare class over generations), `fig_c_acceptance.png`
(acceptance per class at generation 1 and over all generations, overall acceptance over generations),
`fig_d_quality_vs_rare.png` (final coverage and confidence against the late share of Trouser and Bag),
`fig_e_fid.png` (FID over generations), `fig_f_verifier_knowledge.png` (per fixed verifier: Trouser acceptance
against its accuracy on real trousers and its number of trousers) and `fig_g_rejected.png` (accepted and rejected
candidates per rare class, main condition, seed 0, generations 1 and 10).

**Runtime**: same computer and settings as stage 1 (3 processes × 4 threads). About 4.5 min per generation including
the verifiers; a seed took 1 h 28 min to 1 h 43 min (56 min for the last one, which ran alone). The 16 seed runs took
10 h 17 min of wall time and finished on 16 Nov 2026.

### All strategies in one table (Experiment 7)

`results/fmnist/summary_all.csv` puts every Experiment 7 condition in one table with the same columns. It is the
input for the cross-strategy figures. `scripts/combine_fmnist_summary.py` builds it from the three summary files
(`results/fmnist/summary.csv`, `results/fmnist/real_data_injection/summary.csv` and
`results/fmnist/verification/summary.csv`), which it does not change, and prints it sorted by the Trouser late share.

```bash
python scripts/combine_fmnist_summary.py
python -m pytest tests/test_fmnist_summary_all.py
```

- **Rows**: one per (condition, class) for Trouser, Bag, Ankle boot and the typical classes combined: 14 conditions,
  56 rows. The conditions are named after their folders (`real_data_injection0.05`, ...,
  `verification_fixed_k3_majority_q0.05_real0.1`, ...). Each condition comes from its own experiment's file only, so
  the copies of the baselines in the injection and verification files are dropped. `results/fmnist/summary.csv` has a
  "typical combined" row per condition (`scripts/plot_fmnist.py`, same definitions as the injection and verification
  summaries; the no prevention and fresh real data rows equal their copies there).
- **Real data in the training sets** (counts over generations 0 to 20, median over seeds):
  - `new_real_used`: real images outside the generation-0 set (injection: `real_images_used` − 10,000).
  - `reused_real_used`: generation-0 images put into a later training set again (retrieval anchoring and direct reuse;
    0 everywhere else).
  - `real_used_total` = 10,000 (generation 0) + `new_real_used`: distinct real images. Reused images are not added
    again, because they are already part of generation 0 (`summary.csv`'s `real_samples_used` counts every reuse:
    60,000 for retrieval, 10,000 here).
- **`real_used_by_judge`**: real images used only to train the judge that decides what enters a training set. The VAE
  never trains on them, so they are counted neither as new nor as reused. Verification: the 10,000 generation-0 images
  the fixed verifiers were trained on. Provenance: the 5,000 real images reserved per seed for the detector. Quality
  filtering: the 60,000 images of the official training split the confidence scorer was trained on. Everything else: 0.
- **`computer`**: `M1` or `WSL`, from `run_info.json` where it is recorded (quality, retrieval, reuse), otherwise from
  the runtime notes (stage 1, injection and verification on WSL2, provenance on the M1).
- **Test**: every condition folder with seed results (pilots excluded) appears exactly once, with all four classes.
  Every late share matches a recomputation from that condition's `metrics.csv` files (median over seeds of the mean
  share / true weight over generations 11 to 20, to 2 decimals). The real-data columns match the runs, and the typical
  rows of the baselines match their copies.

### Cross-strategy figure: real data against the rarest class (Experiment 7, SQ3)

`scripts/plot_fmnist_cross.py` reads only `results/fmnist/summary_all.csv` and writes
`figures/fmnist/cross/fig_sq3_real_vs_rare.png` (300 dpi), with one point per condition (14).

```bash
python scripts/plot_fmnist_cross.py
python -m pytest tests/test_fmnist_cross.py
```

- **Panel A**: Trouser late share (share / true weight, generations 11 to 20, median over seeds) against the real
  images used (`real_used_total`, log scale, 10,000 to 210,000).
- **Panel B**: FID at generation 20 against the same x axis.
- **Encoding**: colour and marker shape by strategy (eight strategies are too many for colour alone on a scatter).
  Every point has a short label. The injection points are joined from no prevention through 5, 10, 25 and 50% to fresh
  real data. Open markers have 3 seeds (verification all and any). Dashed lines mark the fresh real data level
  (Trouser 0.73, FID 66.4) and the no prevention level (0.00, 280.1).
- **Overlaps**: points that would overlap (same x, close y) are spread sideways around their own x. Their x value is
  unchanged: six conditions sit at 10,000 with a Trouser late share of 0.00. Crowded groups are labelled with one block
  that names the markers from left to right.

Caption notes (also printed under the figure): real images used counts draws, including repeats from the fresh pool,
plus the 10,000 images of generation 0. Real images used only by a judge (detector, verifiers, scorer) are not on the
x axis; they are in `real_used_by_judge`.

The test checks that the script runs and that every condition in the CSV is drawn as exactly one point per panel, at
its CSV values.
