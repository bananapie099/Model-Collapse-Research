# Real data injection on Fashion-MNIST: relation to the literature

Our strategy is `real_data_injection(x)` in `src/strategies.py`. It is the same function as in the 2D Experiment 3,
unchanged, run on Testbed 2 as Experiment 7, strategy 1. Generation 0 trains the VAE on n = 10,000 real training
images with the true class proportions. Every later generation trains a new VAE from scratch on a training set of
the same size n, made of two parts:

- (1 − x)·n images sampled from the previous VAE;
- x·n **fresh** real images from the fresh pool. These are the official training images that are not in the
  generation 0 set. They are drawn with the true class proportions, with exact counts per class (largest remainder),
  from their own random stream (spawn key 3).

The fresh images never come from the generation 0 set or the held-out test set. When a class has no unused
images left, its draws continue with replacement and are counted. x = 0 is no prevention, and x = 1 trains only on
fresh real data. Page numbers below are the printed page numbers of the PDFs in `papers/`.

## Alemohammad et al. (2024), *Self-Consuming Generative Models Go MAD* (ICLR 2024)

Our strategy is their **fresh data loop**:

- **Definition.** Section 2 (p. 4) defines it. Each model G^t for t ≥ 2 trains on D^t = (D^t_r, D^t_s): "a fresh
  set of real data D^t_r drawn from P_r, plus synthetic data D^t_s from previous generations' models".
- **Setup.** Appendix A.3 (p. 14) trains G^1 on n_ini real samples. Each later generation uses a fixed n_r fresh
  real and a fixed n_s synthetic samples, drawn only from the previous model G^{t−1}.
- **Our x.** Section 5 (p. 8) describes a corpus in which a fraction p is real, so n^t_r = p·n_t and
  n^t_s = (1 − p)·n_t. Our x is their p, with n_t = 10,000 fixed.
- **Total n.** Appendix I, Experiment 3 (p. 27) uses the same real fraction p but varies the total n. We keep n
  fixed.
- **Main result.** "asymptotic performance converges independently of initial performance, depending only on the
  ratio of real-to-synthetic training data" (Sec. 5, p. 8).
- **Images.** Figure 9 (p. 8) shows their only image example of this loop: an MNIST DDPM with n_r = n_s = 2000,
  i.e. p = 0.5. Its FID converges within about 15 generations, whatever n_ini. Our equilibrium share (the mean over
  the last 5 generations) tests the same claim for each rare class.

Differences:

- **Model.** Their MNIST DDPM is **conditional** (Appendix A.1, p. 13; A.3, p. 14), so the class proportions of its
  samples are set from outside. Our VAE is **unconditional**, so the class proportions can drift. That drift is
  what we measure.
- **Sampling bias.** They sample with a bias λ (Sec. 2.1, p. 4; for DDPMs, λ = 1/(1 + w) with a guidance factor w).
  We sample without bias, i.e. their λ = 1. Our images are the decoder's mean pixel values.
- **FID.** They compute MNIST FID on LeNet features instead of Inception features (footnote 4, p. 4; Appendix A.1,
  p. 13). We do the same kind of thing: FID on the 128 features of our own Fashion-MNIST classifier.
- **Measures.** They report FID, precision and recall per generation. They do not report class shares.

## Bertrand et al. (2024), *On the Stability of Iterative Retraining of Generative Models on their own Data* (ICLR 2024)

Bertrand et al. mix real and synthetic data in each training set, but their real part is **fixed**, not fresh:

- **Algorithm 1 (p. 3).** Every retraining step uses the same D_real (n points) plus ⌊λ·n⌋ samples from the current
  model. λ is the ratio of synthetic to real data, and the training set grows to n + ⌊λ·n⌋.
- **The contrast with fresh data.** They state it directly (p. 6): "stability may be ensured without injecting more
  'fresh data'". A sufficient fraction of "fixed real data" is enough under their assumptions.
- **Our x in their terms.** Our fixed-size set with real fraction x corresponds to λ = (1 − x)/x. Our x = 0.25, 0.10
  and 0.05 are λ = 3, 9 and 19.
- **Theorem 1 (p. 6).** It gives a *sufficient* condition for local stability, λ(1 + Lε/α) < 1/2. That needs at least
  λ < 1/2, i.e. x > 2/3. So the theorem guarantees nothing for our x values, and it does not predict collapse either.
  They note (p. 6) that whether similar conditions are necessary "remains an open question". Only an infinite λ (no
  real data) is shown to lead to collapse, for a multivariate Gaussian.
- **Their image results.** Figure 2 (p. 9): for EDM on FFHQ-64 the retraining is stable only if "the proportion of
  used generated data is small enough (λ < 0.5)". On CIFAR-10 it is stable for every λ from 0 to 1. Our λ values are
  much larger.

Differences:

- **Fine-tuning.** They fine-tune from the previous checkpoint ("In practice, this amounts to finetuning the model
  rather than retraining from scratch", p. 3; p. 9). We train a new VAE from scratch every generation, with
  identical settings.
- **Models and data.** Their models are normalizing flows, diffusion models (EDM) and flow matching, on CIFAR-10 and
  FFHQ-64 (Sec. 5, pp. 8-9). Their datasets are not class-imbalanced, and they report FID, precision and recall, not
  shares of classes.
- **Which λ.** Alemohammad's λ (sampling bias) and Bertrand's λ (synthetic-to-real ratio) are unrelated quantities.

## Shumailov et al. (2024), *AI models collapse when trained on recursively generated data* (Nature 631)

- **Tails go first.** They define model collapse as a process in which "tails of the original content distribution
  disappear" (abstract, p. 755). In early model collapse "the model begins losing information about the tails of the
  distribution" (p. 755). A rare class is such a tail, which is why we count each rare class separately.
- **Mixing data.** Their general sampling step (p. 757) mixes data from the original distribution (fraction γ_i),
  from the previous generation (β_i) and from the new model (α_i). Their theory uses only β_i = γ_i = 0 (no prevention).
  The numerical experiments "are performed on more realistic choices of parameters" (p. 757).
- **What they ran with real data.** Their language-model runs keep "a random 10% of the original data points" every
  generation (p. 758, Fig. 1c), and degradation is then only minor. This reuses the **original** data. It is not fresh
  data, so it is closer to Bertrand et al. than to our strategy.
- **Their VAE.** They name VAEs among the models that collapse (abstract, p. 755). The VAE experiments are on MNIST
  (Data availability, p. 759, ref. 22). The VAE setup and results are only in the Supplementary Materials (p. 757,
  p. 758), which are **not in `papers/`**. So I could not check whether their VAE runs mixed in any real data.
- **No prevention.** The main text shows no experiment with fresh real data. Our x = 0 condition (identical to
  no_prevention) is the setting of their theory.

## Where this differs from the 2D Experiment 3

- **Images instead of points.** 28 × 28 Fashion-MNIST images with three rare classes: Ankle boot 7%, Bag 3% and
  Trouser 1%. The other seven classes share 89%. In 2D the data were points from a 6-component mixture
  (39/30/20/7/3/1%).
- **A VAE instead of a GMM.** An unconditional convolutional VAE (latent dimension 16, 50 epochs) is retrained from
  scratch each generation. Its images are the decoder's mean pixel values. In 2D it was a 6-component GMM fit by EM
  with 50 random starts.
  - The first VAE already distorts the classes (stage 1): Trouser 0.82, Bag 1.57 and Ankle boot 1.83 of their true
    weight, median over seeds.
  - So the share relative to generation 0 is reported next to the share / true weight.
- **A classifier instead of the true mixture.** Classes are counted by a CNN trained once on real data (test accuracy
  91.8%).
  - Images with confidence below 0.457 count as off-distribution.
  - Even real images do not score exactly 1: the perfect model reference is Trouser 1.06, Bag 1.05 and Ankle boot
    1.04.
  - In 2D the true mixture posterior gave exact labels.
- **Fresh real data runs out.** In 2D every fresh point was a new draw from the true mixture. Here the pool is
  finite: about 50,000 images, with 4,728 or 4,729 per typical class, 5,900 trousers, 5,700 bags and 5,300 ankle boots
  for seed 0.
  - At x = 0.25 a typical class needs 318 images per generation, so its unused images run out at generation 15
    (15 × 318 = 4,770 > 4,729). Later draws repeat pool images.
  - At x = 0.10 (127 per generation, 2,540 in 20 generations) and x = 0.05 no class runs out.
  - The rare classes never run out: Trouser needs only 5, 10 or 25 images per generation.
- **Shorter runs, fewer seeds.** G = 20 instead of 100, and 5 seeds instead of 20, limited by the CPU runtime (about
  5 minutes per generation). So the late share uses generations 11 to 20 and the equilibrium share the last 5
  generations (16 to 20). In 2D these were generations 51 to 100 and the last 10.
- **Larger n.** n = 10,000 instead of 1,000. The rarest class gets 5, 10 or 25 real images per generation at x = 0.05,
  0.10 and 0.25. In 2D the 1% cluster got 0.5, 1 and 2.5 points per generation on average.

## Hypotheses

- **I1: injection protects the rare classes, and protection grows with x.** Expected: the late share of each rare
  class rises with x and approaches the perfect model reference at x = 0.25.
- **I2: the rarer the class, the more real data it needs.** In 2D, 5% was enough for the 3% cluster, but the 1%
  cluster needed 10 to 25%. Expected: at x = 0.05 Ankle boot stays near the reference while Trouser falls clearly
  below it.
- **I3: overall quality improves with x.** Expected: FID falls and coverage rises with x, between the no_prevention
  and fresh_real curves.
- **I4: the image results rank the same way as the 2D results** for x = 0.05, 0.10 and 0.25.

I1 to I4 refine the planning doc's Experiment 7 H3 for this strategy (the I prefix keeps them apart from the planning
doc's H1 to H5).

The first VAE does not reproduce the true proportions, and fresh_real stays at its generation 0 level rather than at
the reference (stage 1). So "approaches the reference" is also checked relative to generation 0 and to fresh_real.
