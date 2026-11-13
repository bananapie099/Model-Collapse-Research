# Provenance filtering with a trained detector on Fashion-MNIST (Experiment 7, condition provenance_trained_r0.5)

Code: `ProvenanceTrained` in `src/image_strategies.py`, run with
`python scripts/run_fmnist.py --strategy provenance --r 0.5` (condition name `provenance_trained_r0.5`).

## What the strategy does

Each generation, after the VAE of generation g has been trained and evaluated:

1. **Web pool** of 20,000 images: 10,000 fresh real images (`real.fresh_labelled`, true class proportions) and the
   10,000 VAE images that the loop passes in (the same images no prevention would train on).
2. **Detector**: a new CNN (the architecture of the evaluation classifier, `FashionCNN` in `src/classifier.py`, with 2
   outputs) is trained from scratch on 5,000 real images (label 1) and 5,000 new VAE images (label 0). Fixed settings
   every generation: Adam, learning rate 1e-3, batch 128, dropout 0.3, 5 epochs (`DETECTOR_SETTINGS`). It labels
   every pool image real if P(real) > 0.5. It is never the evaluation classifier.
3. **Next training set**: 10,000 images drawn without replacement from the pool images labelled real. If fewer than
   10,000 are labelled real, all of them are kept and the set is topped up with the highest-P(real) images among the
   rest; `topped_up` and `topped_up_synthetic` log how many and how many of those are VAE images.

The 5,000 real detector images are **reserved once per seed**: drawn from the fresh pool with the true class
proportions (detector stream), removed from the pool for this condition, and reused in every generation. They never
enter a web pool or a VAE training set.

## Relation to Experiment 2 (2D)

Experiment 2's trained detector (`provenance_filter("trained")` and `trained_detector` in `src/strategies.py`) is the
same idea on the 2D mixture: web pool of 3,000 points (half fresh real), an MLP retrained every generation on 1,000
real and 1,000 model points, P(real) > 0.5, and a training set of 1,000 drawn from the points labelled real. There it
was harmful (`results_final/exp2_provenance/summary.csv`, 20 seeds, G = 100): the 1% cluster went extinct after a
median of 1.5 generations in every seed and spent 28% of the generations below 0.1%, its late share was 1.23 because
it swung between gone and doubled, and the final Wasserstein-2 distance was 4.40 against 3.19 with no prevention. The
detector kept about half of the real points of every cluster (0.50 to 0.53, `retention.csv`) and removed 94.5% of the
model's points.

Why: a real-versus-model classifier estimates whether the true density is higher than the model density at a point.
With a hard 0.5 cut it keeps real data where the model under-produces and removes everything, real data included, where
the model over-produces. Whole regions are kept in one generation and removed in the next.

Differences on Fashion-MNIST:

| | Experiment 2 (2D) | Experiment 7 (Fashion-MNIST) | Why |
|---|---|---|---|
| Detector | `MLPClassifier(32, 32)`, sklearn, on 2D coordinates | CNN with the evaluation classifier's architecture and 2 outputs, PyTorch, on pixels; 5 epochs, fixed | Images need a convolutional model; reusing the architecture avoids a second design choice. It is trained separately and never used for evaluation. |
| Real detector data | 1,000 new real points every generation (own stream, 100,000 over 100 generations) | 5,000 real images reserved once per seed and reused every generation | The 2D mixture has unlimited real data. Fashion-MNIST has a fresh pool of about 50,000 images, and the web pools alone need 200,000 draws over 20 generations; new detector images every generation would overlap with the web pool images. |
| Model data for the detector | 1,000 new model samples (loop stream) | 5,000 new VAE images every generation (detector stream) | Own stream, see below. |
| Pool size | 3,000 (1,500 real, 1,500 synthetic) for n = 1,000 | 20,000 (10,000 real, 10,000 synthetic) for n = 10,000 | The synthetic half is exactly the loop's own samples, so no extra VAE images are needed. |
| Too few images labelled real | Smaller training set (`train_size` < n) | Top-up to exactly 10,000 with the highest-P(real) images | Keeps n fixed, so differences to the baselines are not caused by a smaller training set. |
| Random streams | Detector seed, model samples and subsampling from the loop stream | Detector: spawn key 4 (reserved set, torch seeds, VAE images); filter: key 5 (subsampling, shuffle). The loop stream is never used | Every VAE seed and the VAE images of the pool are the same as with no prevention for the same seed; generation 0 is identical. |
| Fresh pool | Unlimited (fresh draws from the mixture) | Finite; draws continue with replacement once a class runs out (`fresh_with_replacement`) | Same rule as the fresh real baseline. The reserved 5,000 images make the pool slightly smaller than for fresh real data, so this condition repeats images a little earlier. |
| Rare data | 3 rare clusters (7%, 3%, 1%), counted with the true mixture | 3 rare classes (Ankle boot 7%, Bag 3%, Trouser 1%), counted with the evaluation classifier | `retain_real_k` uses the TRUE labels of the real pool images; `removed_synthetic_k` uses the evaluation classifier's labels and is only reported. |
| Run length | 20 seeds, G = 100 | 5 seeds, G = 20 | CPU runtime. |

## Hypothesis H6

In 2D the trained detector made clusters swing between gone and doubled. A real-versus-fake classifier compares the
true and the model densities, so the same swings may appear for whole classes on images. Alternative: VAE images are
blurry and easy to detect, so the detector removes almost all of them, the training sets are almost all real, and the
condition behaves close to fresh real data.

What would decide it: `det_acc_synthetic` and `train_real_share` near 1 and per-class `retain_real_k` near 1 point to
the alternative; class shares that swing from generation to generation, with `retain_real_k` dropping for the classes
the VAE over-produces, point to the 2D behaviour.

## References

There is no `papers/` folder in this repository, so none of these could be checked against the text. They are listed
for the planning doc and marked "to check":

- Kirchenbauer et al. (2023): watermarking of generated content as a provenance signal. To check.
- Drayson et al. (2025): detecting machine-generated data to prevent model collapse. To check.
- Wang et al. (2020): CNN-generated images are easy to detect with a trained classifier. To check.
