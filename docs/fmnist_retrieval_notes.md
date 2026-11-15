# Retrieval anchoring on Fashion-MNIST (Experiment 7, conditions retrieval_uniform_m10000_frac0.25_s0.5 and real_reuse_injection0.25)

Code: `RetrievalAnchor` and `RealReuse` in `src/image_strategies.py`, run with
`python scripts/run_fmnist.py --strategy retrieval --frac 0.25 --s 0.5` (condition
`retrieval_uniform_m10000_frac0.25_s0.5`) and `python scripts/run_fmnist.py --strategy real_reuse --frac 0.25`
(condition `real_reuse_injection0.25`).

## What the strategies do

**Bank.** The whole generation-0 real training set of the seed: 10,000 images with the true class proportions (100
Trouser, 300 Bag, 700 Ankle boot, 1,100 of each typical class). It is fixed for the whole run. No new real data is
used after generation 0.

**Retrieval anchoring** (main condition), each generation, after the VAE of generation g has been trained and
evaluated:

1. plain = the first 7,500 of the 10,000 VAE images the loop passes in (the images no prevention would train on).
2. 2,500 bank images are retrieved uniformly with replacement.
3. Each retrieved image is encoded with the current VAE's encoder (mu, sigma = exp(0.5 logvar)), a latent
   z = mu + s * sigma * eps is drawn with s = 0.5 and eps ~ N(0, I), and z is decoded to mean pixel values (as in
   `sample_vae`). These are the anchored images.
4. The training set is plain + anchored (10,000 images), shuffled.

**Direct reuse** (baseline): the first 7,500 VAE images plus 2,500 bank images drawn directly, without replacement
within a generation (a new subset each generation), shuffled. Same real-data budget as anchoring, without the VAE in
between. This is the fair comparison of Experiment 6: does anchoring add anything over feeding the same real images
directly?

**Accounting.** Both count the 2,500 bank images of each generation as reused real images (`reused_real` = 2,500,
`new_real` = 0; cumulative in `reused_real_used`, and they are added to `real_samples_used`). For anchoring these
images enter the training set only after passing through the VAE.

**Random streams.** Spawn key 11 (retrieval): which bank images, the latent noise and the shuffle, in that order. It
matches the 2D layout (11 = retrieval). The 2D bank key 10 is not needed, because the bank is the whole generation-0
set (no bank subset is drawn). The loop stream is never used, so generation 0 and every VAE seed are the same as
with no prevention for the same seed on the same computer. The checkpoints save the retrieval stream, the generation
counter and the anchored image pairs.

## Relation to Experiment 6 (2D)

Experiment 6's `retrieval_anchor` and `real_reuse_injection` in `src/strategies.py` are the 2D versions. Results:
`results_final/exp6_retrieval/summary.csv` (20 seeds, G = 100, 1,000 points per generation).

For the 1% cluster (component 5), the closest 2D settings gave:

- Uniform anchoring with a bank of all 1,000 original points, 25% anchored, s = 0
  (`retrieval_uniform_m1000_frac0.25_s0`): late share 0.93, missing in 6% of the late generations.
- Direct reuse of 25% from all 1,000 points (`real_reuse_injection0.25`): late share 0.91, missing in 3%.
- Main 2D condition, uniform, bank of 500, s = 0.5 (`retrieval_uniform_m500_frac0.25_s0.5`): late share 0.83 (from the
  Experiment 6 section of `docs/google_doc_updates.md`).

The doc reported no difference between anchoring and reuse beyond seed noise when the pool of real points was the
same (paired Wilcoxon test over 20 seeds).

| | Experiment 6 (2D) | Experiment 7 (Fashion-MNIST) | Why |
|---|---|---|---|
| Noise | Gaussian noise in data space, eps ~ N(0, s^2 Sigma_k), Sigma_k the current GMM component covariance | Noise in latent space through the current VAE: encode, z = mu + s sigma eps, decode | The image version of "a real point plus model-shaped noise". The anchored image passes through the current decoder. |
| What an anchored sample is | The real point plus noise: still a real point of the same cluster | A reconstruction by the current VAE: inherits its blur, and if the VAE has lost a class, a real image of that class may decode as another class | Main difference; measured with `anchor_fidelity_k`. |
| Bank | `memory_bank(x_train, m, seed)`: the first m of a permutation of the 1,000 original points (spawn key 10); m = 100, 500 or 1,000 | All 10,000 generation-0 images | The image version of the best 2D setting (the whole original set). No subset, so no bank key. |
| Retrieval | Uniform or query (nearest bank point to a new model sample) | Uniform only | The best 2D mode; query retrieval needs a distance between images. |
| s | 0 or 0.5 (the m = 1,000 condition used s = 0) | 0.5 | As the main 2D condition. |
| Anchored fraction | 10%, 25% or 100% | 25% | As the main 2D condition. |
| Reuse baseline stream | The loop stream (`rng`) | The retrieval stream (key 11) | Image strategies never draw from the loop stream, so generation 0 and every VAE seed stay identical to no prevention. |
| Reuse baseline shuffle | Not shuffled (plain then real) | Shuffled with the retrieval stream | Order does not matter for the VAE beyond its own epoch shuffle; shuffled for uniformity with anchoring. |
| Class of a point | True cluster (3-std rule) | Retrieved images: true labels; anchored and training images: the evaluation classifier's labels (with off distribution) | Generated images have no true class. Reporting only. |
| Run length | 20 seeds, G = 100 | 5 seeds, G = 20 | CPU runtime. |

## Hypothesis: H3 of the planning doc (retrieval anchoring part)

H3 (retrieval anchoring part): uniform retrieval anchoring keeps the rare classes, as in 2D.

Alternative: the decoder degrades, so anchored rare images come out blurred or as another class, and the benefit
shrinks compared with direct reuse.

What would decide it:
- `anchor_fidelity_k` for Trouser, Bag and Ankle boot: the share of retrieved images of true class k whose anchored
  image the evaluation classifier still labels k. High and stable fidelity, and late rare shares close to direct
  reuse, support H3.
- Fidelity falling over generations (especially for Trouser), anchored images labelled as another class or off
  distribution, and rare shares clearly below direct reuse support the alternative.

The two conditions are compared on the late share per rare class (generations 11 to 20) across seeds with a paired
Wilcoxon signed-rank test (paired by seed), as in Experiment 6. With 5 seeds the smallest possible two-sided p value
is 0.0625, so the test cannot reach p < 0.05; it is reported for direction only.

## Extra outputs per generation (metrics.csv; row g describes how generation g's training set was built)

- `retrieved_k`: share of each class among the retrieved bank images (true labels).
- `anchored_k`, `anchored_off`: share of each class among the anchored images (evaluation classifier).
- `anchor_fidelity_k`: for retrieved images of true class k, the share whose anchored image is labelled k.
- `train_k`, `train_off`: classes of the full training set (evaluation classifier).
- `n_distinct_bank`, `n_bank`, `n_anchor`, `reused_real` (2,500), `new_real` (0), `anchor_time_s`, `strategy_time_s`.
- Reuse baseline: `retrieved_k`, `train_k`, `n_distinct_bank` (always 2,500), `reused_real`, `new_real`.
- `seed{seed}/anchor_pairs.npz` (anchoring only): for generations 1, 5, 10 and 20, the first 16 retrieved images of
  each rare class: bank index, anchored image (uint8), its classifier label and the true label.

## Limitation for the evaluation

The class labels of the anchored and training images, the off distribution rule and the fidelity all come from the
evaluation classifier, which is trained on real images and may label blurry reconstructions less reliably. The
fidelity is therefore read together with the pair grids (anchored image next to its bank image).

## References

There is no `papers/` folder in this repository, so none of these could be checked against the text:

- Lewis et al. (2020), "Retrieval-augmented generation for knowledge-intensive NLP tasks": retrieval from a fixed
  memory to condition generation. To check.
- Blattmann et al. (2022), "Retrieval-augmented diffusion models": retrieval of nearby training images for image
  generation. To check.
- Gillman et al. (2024): self-correcting self-consuming loops (correcting generated data towards real data). To check.
