# Real data injection: relation to the literature

Our strategy (`real_data_injection(x)` in `src/strategies.py`, run as Experiment 3): generation 0 is fit on the n = 1,000 real training
points. Every later generation is fit on a training set of the same size n, made of (1 − x)·n samples from the
previous model and x·n **fresh** samples from the true mixture. These are new draws every generation, from a
random stream separate from both the training and the held-out test set. x = 0 is no prevention and
x = 1 trains only on fresh real data. Page numbers below are the printed page numbers of the PDFs in `papers/`.

## Alemohammad et al. (2024), *Self-Consuming Generative Models Go MAD* (ICLR 2024)

Our strategy is their **fresh data loop**. Section 2 (p. 4) defines it: every model G^t for t ≥ 2 trains on
D^t = (D^t_r, D^t_s), where D^t_r is "a fresh set of real data drawn from P_r" and D^t_s is synthetic data from
previous models. Section 5 (pp. 7–9) and Appendix A.3 (p. 14) specify that G^1 is trained on n_ini real samples.
Each later generation uses a fixed n_r fresh real and n_s synthetic samples, all drawn from the immediately preceding model
G^{t−1}. Section 5 (p. 8) also gives the version we use, where a fraction p of each training set of size n_t is real
(n^t_r = p·n_t, n^t_s = (1 − p)·n_t). Appendix I, Experiment 3 (p. 27) simulates this with a fixed total n,
so our x is their p. Their main result for this loop (Fig. 9, p. 8) is that the model converges to a
state that does not depend on the initial model, and that this state depends only on the ratio of real to synthetic data. Our
equilibrium share (Figure E) tests the same claim for rare clusters. Differences: their Gaussian experiment
is a single 100-dimensional Gaussian fit by moments, while ours is a 6-component 2D GMM fit by EM. They sample
with a quality–diversity bias λ, while we sample without bias, which is their λ = 1. Their n_ini can differ
from n_r + n_s, while we keep n_ini = n = 1,000. They report Wasserstein distance, FID and precision/recall,
while we focus on the share of each rare cluster as labelled by the true posterior.

## Bertrand et al. (2024), *On the Stability of Iterative Retraining of Generative Models on their own Data* (ICLR 2024)

Bertrand et al. study each training set mixing real and synthetic data, but their real part is **fixed**, not
fresh. In Algorithm 1 and Eq. 2 (p. 3), every retraining step uses the same D_real (n points) plus ⌊λ·n⌋ samples
from the current model. So λ is the ratio of synthetic to real data and the training set grows to n + ⌊λn⌋.
They state the contrast with Alemohammad et al. directly (p. 6): "stability may be ensured without injecting
more 'fresh data'". Our fixed-size set with real fraction x corresponds to λ = (1 − x)/x, i.e.
x = 1/(1 + λ). Our x = 0.25, 0.10 and 0.05 are λ = 3, 9 and 19. Theorem 1 (p. 6) gives a *sufficient*
condition for local stability, λ(1 + Lε/α) < 1/2, which requires at least λ < 1/2, i.e. x > 2/3. So their
theory guarantees nothing for our intermediate x values, but it does not predict collapse either. On p. 9 they note that only
λ < ∞ is shown to be necessary. Their analysis is also in the infinite-sample limit (Eq. 9, p. 5). There,
fixed and fresh real data give the same objective, which is why their theory still applies to our setting. The
finite-sample Theorem 2 (p. 7) is where reusing the same real points matters. Other differences: they fine-tune from
the previous checkpoint (p. 3), while we refit a new GMM from scratch each generation. Their experiments are
normalizing flows and diffusion models on CIFAR-10 and FFHQ (Sec. 5, p. 8). Note that Alemohammad's λ (sampling
bias) and Bertrand's λ (synthetic-to-real ratio) are unrelated quantities.

## Where our setup differs from both

- **Testbed:** a 2D mixture of 6 isotropic Gaussians with rare clusters at 7%, 3% and 1%, fit by
  scikit-learn `GaussianMixture` (6 components, full covariance), not image models.
- **Fixed training set size:** n = 1,000 every generation, including generation 0. Raising x replaces
  synthetic points with real ones. It never adds data.
- **Retraining from scratch** every generation, with a new random seed for each fit, and no warm start.
- **Synthetic data only from the previous generation**, sampled without bias. Unlike Alemohammad et al.'s
  StyleGAN runs there is no synthetic pool, and unlike Bertrand et al. no data is reused.
- **Metric:** share of each true cluster in 10,000 model samples, labelled with the true mixture posterior,
  plus exact Wasserstein-2 to the held-out test set (same as the no-prevention experiment).

## Related work on keeping old data (not fresh data)

**Gerstgrasser et al. (2024)**, *Is Model Collapse Inevitable?* (`papers/2404.01413v2.pdf`), compares
*replacing* data with *accumulating* it (abstract, p. 1; Fig. 1, p. 2; Sec. 1, p. 3). In the accumulate setting
the original real data and the synthetic data of every past generation are kept, so the training set grows each
iteration. No new real data enters after the start. **This is accumulation of old data, not injection of
fresh real data**, so it is a different strategy from ours. **Kazdan et al. (2025)** (*Collapse or Thrive?*)
is **not in `papers/`**, so I could not check it against the paper here. As far as I know it also studies
accumulating old (real and synthetic) data, including under a fixed compute budget, and not injecting fresh
real data. Two other papers in the folder also mix in the *original* real data rather than fresh data:
Seddik et al. (2024), whose "Partially Synthetic" setting (Sec. 2, pp. 4–5) reuses the same N original samples,
and Shumailov et al. (2024, *Nature*), whose language-model runs keep 10% of the original data.
