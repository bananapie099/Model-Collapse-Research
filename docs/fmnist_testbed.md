# Testbed 2: Fashion-MNIST, Experiment 7 (detailed notes)

Moved here from the README in the pre-submission cleanup, unchanged. Since then, `scripts/check_fmnist_gen0.py`
(stage 0) was removed; it is in git history, and its results stay in `results/fmnist/stage0/`.

## Overview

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
