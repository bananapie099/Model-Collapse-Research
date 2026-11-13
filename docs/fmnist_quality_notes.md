# Quality filtering with a classifier confidence score on Fashion-MNIST (Experiment 7, condition quality_conf_keep0.5)

Code: `QualityConfidence` in `src/image_strategies.py`, run with
`python scripts/run_fmnist.py --strategy quality --keep 0.5` (condition name `quality_conf_keep0.5`).

## What the strategy does

Each generation, after the VAE of generation g has been trained and evaluated:

1. **Candidates**: 20,000 VAE images, namely the 10,000 that the loop passes in (the same images no prevention would
   train on) and 10,000 extra images from the same VAE, drawn with the candidate stream.
2. **Score**: a scorer CNN gives each candidate its highest class probability (its confidence).
3. **Next training set**: the 10,000 candidates with the highest score (keep = 0.5), in candidate order.

No real data is added. The only real images are the 10,000 of generation 0.

**Scorer.** It has the architecture and training settings of the evaluation classifier (`FashionCNN` and
`CLASSIFIER_SETTINGS` in `src/classifier.py`: Adam, learning rate 1e-3, batch 128, 15 epochs, dropout 0.3) and is
trained on the same full, balanced official training split (60,000 images), but with its own torch seed from the
scorer stream. It is never the evaluation classifier. It is trained once per seed, before generation 1's training set
is built, and saved as `results/fmnist/quality_conf_keep0.5/seed{seed}/scorer.pt` (with `scorer.json`: seed, test
accuracy, per-class accuracy). A resumed run loads it instead of retraining.

**Random streams.**
- Spawn key 6 (scorer) gives the scorer's torch seed.
- Spawn key 8 (candidates) gives the latents of the 10,000 extra images.

These match the 2D layout (6 = reference scorer, 8 = candidates). The loop stream is never used, so generation 0 and
every VAE seed are the same as with no prevention for the same seed on the same computer. The checkpoints save the
candidate stream.

## Relation to Experiment 4 (2D)

Experiment 4's `quality_filter` in `src/strategies.py` is the same selection on the 2D mixture: the model draws
1,000 / keep candidates, each gets a score, and the next model trains on the 1,000 highest. The results are in
`results_final/exp4_quality/summary.csv` and `retention.csv` (20 seeds, G = 100).

At keep 0.5, both the self scorer (likelihood under the current model) and the reference scorer (likelihood under a
mixture fitted once on the generation 0 real data) removed all three rare clusters (7%, 3%, 1%) at generation 1 in
every seed. The filter kept 0.000 of the candidates in those clusters, and final coverage was 0.002 to 0.003. The
reference scorer pulled the model to the centre of the 39% cluster.

Why: a likelihood score is low wherever the density is low, so rare clusters are low quality by definition.

| | Experiment 4 (2D) | Experiment 7 (Fashion-MNIST) | Why |
|---|---|---|---|
| Score | Log-likelihood under a Gaussian mixture | Highest class probability (confidence) of a CNN classifier | Image quality filters are usually classifiers. A confidence score does not depend on how common a class is, only on how clearly an image belongs to one class. |
| Scorer | "Self" (the current model, refitted every generation) or "reference" (fitted once on the 1,000 generation 0 real points) | Fixed, trained once per seed on all 60,000 real training images, never refitted | Like a quality model trained on real data, closest to the 2D reference scorer. A self scorer does not exist for an unconditional VAE without a likelihood. |
| Scorer data | The generation 0 training set | The full, balanced official training split, the same data as the evaluation classifier | The rare classes are balanced in this data, so the scorer has seen enough of them. The price: scorer and evaluation classifier are close relatives (see below). |
| Keep | 0.9, 0.75, 0.5, 0.25 | 0.5 only | CPU runtime; 0.5 is the setting where every 2D filter removed all rare clusters at generation 1. |
| Real data variant | Keep 0.5 plus 10% fresh real data | None | One condition first; a real data variant can follow. |
| Candidates | 1,000 / keep, extras from the filter stream (key 5) | 20,000, extras from the candidate stream (key 8) | Own stream for the candidates, as in the 2D layout. |
| Retention per class | `filter_retention_k` with the true cluster | `kept_k` with the evaluation classifier's labels, `kept_off` for off distribution | Images have no true class. Reporting only, never for the decision. |
| Run length | 20 seeds, G = 100 | 5 seeds, G = 20 | CPU runtime. |

## Hypothesis: H3 of the planning doc (quality filtering part)

H3 (quality filtering part): quality filtering removes the rare classes first, now with a classifier score instead of a
likelihood.

Alternative: a confidence score does not punish a class for being rare, only for being drawn badly. A distinct class
such as Trouser may then survive, while classes the VAE draws blurrily, and look-alike classes such as Shirt, Pullover
and Coat, are removed first.

What would decide it:
- `kept_k` at generation 1 lower for Trouser, Bag and Ankle boot than for the typical classes, and rare shares falling
  faster than with no prevention, support H3.
- `kept_k` low for the look-alike or blurry classes and high for Trouser support the alternative.

Either way it answers whether the 2D damage came from likelihood scoring or from selection itself.

**How independent is the judge?** The scorer and the evaluation classifier share the architecture, the settings and
the training data; only the seed differs. Each generation logs the correlation of the two confidences on the loop's
10,000 VAE images (`scorer_eval_corr`, Pearson; `scorer_eval_spearman`) and how often their predicted classes agree
(`scorer_eval_label_agreement`). The generation 1 row is measured on the generation 0 VAE images.

**Limitation for the evaluation.** Several evaluation metrics also come from the classifier: the off distribution
rule and mean confidence use its confidence, and FID, density and coverage use its features. Selecting confident
images therefore pushes those metrics up directly. They must be read together with the image grids and the class
shares.

## References

There is no `papers/` folder in this repository, so none of these could be checked against the text:

- Alemohammad et al. (2024), "Self-consuming generative models go MAD": cherry-picking (quality-biased sampling)
  in self-consuming loops keeps quality but loses diversity. To check.
- Ferbach et al. (2024): self-consuming generative models with curated data (curation by a reward model). To check.
- Qiao et al. (2026): to check.
