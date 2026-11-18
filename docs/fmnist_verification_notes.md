# Multi-agent verification on Fashion-MNIST: relation to the literature

Our strategy is `multi_agent_verification_images` in `src/image_verification.py`, run as Experiment 7, strategy 3. It
is the image version of Experiment 5 (`multi_agent_verification` in `src/strategies.py`, notes in
`docs/verification_notes.md`). Every generation the current VAE generates candidate images, and K = 3 verifiers judge
every candidate:

- **Verifier.** A CNN with the same architecture and training settings as the evaluation classifier (`FashionCNN` in
  `src/classifier.py`), trained from its own seed on its own real images. The evaluation classifier is never a
  verifier. It only labels candidates for the logs.
- **Vote.** A verifier accepts a candidate if its highest class probability is at least tau_k, and it also names a
  class.
- **Threshold.** tau_k is the q quantile (q = 0.05) of the verifier's highest class probability on its **held-out**
  images. These are 20% of its images, never trained on, also used for early stopping. So a verifier rejects about 5%
  of real images like its own.
- **Rules.**
  - **All:** every verifier accepts and all name the same class.
  - **Majority:** more than K/2 verifiers accept and name the same class. For K = 3, at least 2 accept with one class.
  - **Any:** at least one verifier accepts.
- **Fixed size.** Candidates are drawn in batches of 10,000, the first batch being the loop's own samples, until
  n = 10,000 are accepted. At most 20·n candidates are drawn. The next VAE trains on the first 10,000 accepted, in the
  order drawn.
- **Fixed verifiers** (main) are trained once per seed on 3 disjoint random parts of the 10,000 generation-0 images,
  with their real labels, and never change. Each part has about 3,333 images, about 33 of them trousers: about 26 to
  train on and 7 held out.
- **Peer verifiers** (optional) are defined below.

Random numbers: the verifiers use spawn key 7 and the extra candidates key 8, as in the 2D code. The loop's own
random numbers and generation 0 are therefore identical to no_prevention for the same seed.

**Sources.** Page numbers are the printed page numbers of the PDFs in `papers/`. Two of the requested papers are
**not in `papers/`**: Feng et al. and Yi et al. I read them from the arXiv PDFs (versions named below) and give the
PDF's printed page numbers. The other papers cited in `docs/verification_notes.md` were not re-read for this file.

## Feng et al. (2025), *Beyond Model Collapse: Scaling Up with Synthesized Data Requires Verification* (ICLR 2025)

Not in `papers/`; read from arXiv 2406.07515v2.

- **Their setting.** Feng et al. study synthetic **labels**: inputs come from the real distribution, an AI model
  assigns the labels, and a pruner keeps or removes each pair (Sec. 4.1, p. 4).
- **Independent selection.** Assumption 4.1 (p. 5) assumes that each example survives pruning independently of the
  others.
- **Breakdown point.** Theorem 4.2 (p. 6) gives a sharp breakdown point p* = 1/(1 + ψ/φ). φ and ψ are the chances of
  keeping a correctly and a wrongly labelled example. Below p* the model trained on the pruned data reaches 100%
  accuracy in the infinite-sample limit, and above it 0%.
- **Balanced data only.** The theory assumes balanced classes: "we will only consider balanced distributions"
  (p. 4). So it says nothing about rare classes.
- **Selection only.** Sec. 7 (p. 11): "we only considered data selection as a means of data curation".

What it implies for us: what matters is whether a verifier keeps good samples more often than bad ones. A committee
can have a good overall keep-to-reject ratio and still treat one rare class badly, because the theory averages over
balanced classes.

## Yi, Liu, Cheng and Xu (2026), *Escaping Model Collapse via Synthetic Data Verification* (ICLR 2026)

Not in `papers/`; read from arXiv 2510.16657v3. This is the closest experiment to ours: VAEs on MNIST with a verifier.

- **The long run.** Theorem 4.1 (p. 7): verified retraining converges to the verifier's "knowledge center", not to
  the truth.
- **Their MNIST setup** (Sec. 5.2, p. 9):
  - a **conditional** VAE;
  - initialised with only 500 real images;
  - a discriminator verifier (an MLP trained to separate real from generated images, App. C, p. 25);
  - per digit, they keep the top 10% of samples.
- **Why conditional.** They chose it "to leverage class conditioning and avoid verifier-induced imbalance; otherwise,
  easily generated digits would dominate the retained synthetic data" (p. 9).
  - This is their stated reason for the design, **not a result they show**. They never run an unconditional VAE with
    the verifier. Your brief says easy digits "dominate after verification" in their experiment. They only predict
    it.
  - Our experiment is the case they avoid: an unconditional VAE whose class proportions are free to drift.
- **Their limits** (p. 9). They attribute the plateau partly to the verifier "disproportionately rejecting
  harder-to-generate modes". They also note that their verifier "lacks diversity-preserving mechanisms".
- **Their results.** FID improves at first and then plateaus. The best synthetic model reaches FID 21.17 against
  17.56 for a VAE trained on 60,000 real images (p. 9).
- **Verifier strength.** Verifiers trained on less real data cause an early plateau "or even degradation" (Fig. 4b,
  p. 9).

What it implies for us: verification should pull the model towards what the verifiers find easy. "Hard to generate"
on Fashion-MNIST need not mean rare (see V1 below).

## Alemohammad et al. (2024), *Self-Consuming Generative Models Go MAD* (ICLR 2024)

In `papers/`; pages as in `docs/verification_notes.md` and `docs/fmnist_real_data_injection_notes.md`.

- **Sampling bias.** Sec. 2.1 (p. 4) defines sampling bias λ: practitioners favour quality, for example by manual
  curation.
- **Fully synthetic loop.** In a fully synthetic loop, biased sampling keeps quality "at the expense of diversity"
  (Sec. 3, pp. 5-6).
- **Fresh data loop.** With fresh data, stronger bias lowers how much synthetic data can be mixed in (Sec. 5,
  pp. 8-9).

A confidence threshold is such a bias towards images that are easy to recognise.

## Experiment 5 (2D testbed, `docs/verification_notes.md`, outcome 27 Oct 2026)

- **Rare data goes first.** With fixed GMM verifiers the 1% cluster died at a median generation of 1 to 4.5 under
  every rule, against 39 with no prevention.
- **Front-loaded.** The loss came at the start: overall acceptance was above 0.99 from generation 5 on.
- **Rules.** All lost the 3% cluster before majority, and majority before any.
- **Few points per verifier.** A verifier fitted to a few points of a cluster (median 3) learned only a small patch
  of it.
- **Real data does not fix it.** With 10% fresh real data the 1% cluster settled at 0.05 of its true weight, against
  0.81 without verification.

## Where this differs from Experiment 5

- **Classifiers instead of density models.** A 2D verifier was a 6-component GMM that scored **likelihood**, so rare
  clusters were unlikely by construction. An image verifier is a CNN that scores **confidence**: how recognisable an
  image is as one class.
  - On Fashion-MNIST the rare classes are the most recognisable. The evaluation classifier's test accuracy is 98.1%
    for Trouser, 98.4% for Bag and 97.5% for Ankle boot. It is 73.2% for Shirt, 86.2% for Pullover and 88.8% for
    T-shirt/top and Coat (`results/fmnist/classifier/classifier.json`).
  - So this tests whether the 2D damage came from likelihood scoring or from selection itself.
- **Thresholds on held-out images**, not on training data. On training images a CNN is almost always confident.
  - In 2D the threshold was the q quantile of the verifier's own training log-likelihoods.
  - The held-out images keep the true class proportions, so tau_k is set mostly by typical classes.
- **A class vote.** All and majority also require the accepting verifiers to agree on the class. In 2D a vote was
  only "likely enough".
- **More real data per verifier.** Each verifier has about 3,333 images, about 33 of them trousers. In 2D each had
  about 333 points, with 0 to 9 from the 1% cluster.
- **Peer verifiers redefined.** VAE samples carry no labels, so 2D's peer verifiers (refitted on unlabelled model
  samples) have no direct image version. Here:
  - generation 1 uses the fixed verifiers;
  - from generation 2 on, the 3 verifiers are retrained every generation on 3 disjoint parts of the **previous
    generation's accepted training set**;
  - each accepted image is labelled with the class the committee gave it;
  - fresh real images, if any, keep their real labels.

  This committee learns only from what it approved before. It is the image analogue of verifiers that see only the
  model's output.
- **The testbed.**
  - An unconditional VAE, retrained from scratch.
  - 20 generations and 5 seeds instead of 100 and 20.
  - n = 10,000 instead of 1,000.
  - Classes counted by the evaluation classifier, with an off-distribution rule, instead of the true mixture.
- **Rare classes already behave differently without prevention** (stage 1, medians over 5 seeds):
  - Trouser goes extinct at generation 4 (half-life 1).
  - Bag never goes extinct and ends above its true weight (late share 1.63), partly as grey blobs that the classifier
    calls Bag.
  - Ankle boot halves by generation 14 (late share 0.35).

## Hypotheses

Same definitions as stage 1 and strategy 1:
- **Share.** Share / true weight, counted by the evaluation classifier.
- **Late share.** Generations 11 to 20.
- **Equilibrium share.** The last 5 generations.
- **Extinction.** Share below 0.001.
- **Acceptance per class.** The share of candidates of that class that the committee accepts. Candidates are labelled
  by the evaluation classifier.

Rare shares are summarised by medians over seeds.

| | Statement | Based on | Prediction | Metric |
|---|---|---|---|---|
| V1 | **Verification is selection, but on images the selection may follow how recognisable a class is rather than how rare it is.** Two readings compete. (a) Rarity: verifiers trained on few rare images (about 26 trousers each) are unsure of them, so rare classes are rejected most and Trouser is lost faster than with no prevention. (b) Ambiguity: rare classes here are the most distinct, so Shirt, Pullover, T-shirt/top and Coat are rejected most. Rare classes are hit only where the VAE draws them badly. | Feng et al. Sec. 4; Yi et al. p. 9; Alemohammad et al. Sec. 2-3; Experiment 5; classifier accuracy per class | (a): generation-1 acceptance rises with class weight, and Trouser goes extinct before generation 4 (no prevention: 4). (b): acceptance is lowest for Shirt, Pullover, T-shirt/top and Coat, and Trouser and Bag acceptance is at or above the overall acceptance. The spearman correlation between acceptance and class weight across the 10 classes decides between them, together with the correlation with the verifiers' held-out accuracy per class. | acceptance per class at generation 1; Trouser extinction, half-life, time extinct |
| V2 | **The loss is front-loaded.** Most rejection happens in the first one or two verifications. After that the VAE produces what the fixed verifiers accept, and overall acceptance rises close to 1. | Experiment 5; Yi et al. Thm 4.1 | Overall acceptance at generation 1 well below its value from generation 5 on, and above 0.95 from generation 5. Most of the drop of the most rejected classes happens by generation 2. | overall acceptance and acceptance per class over generations |
| V3 | **Stricter rules lose more.** For every candidate the accepted sets are nested (all within majority within any), so acceptance of every class is ordered any ≥ majority ≥ all. This follows from set inclusion. The open question is whether this also orders the rare-class outcomes. | set inclusion; Experiment 5 (held for the 3% and 1% clusters, not the 7% cluster) | Trouser and Bag: late share and extinction ordered any > majority > all. Ankle boot may not follow the order, as the 7% cluster in Experiment 5. | acceptance per class, late share, extinction, time extinct per rule |
| V4 | **What verifiers know.** A verifier's accuracy on real Trouser test images, and the number of trousers in its part, predict how often it accepts generated Trouser images. | Experiment 5 (H4, not supported in 2D); Qiao et al. 2026 via `docs/verification_notes.md` | Positive rank correlation, over 5 seeds × 3 verifiers, between test accuracy on Trouser and generation-1 acceptance of Trouser candidates (verifier_accept per class). Weak if all verifiers are near 100% on real trousers. | figure F: per verifier, Trouser acceptance against Trouser test accuracy and Trouser training count |
| V5 | **Quality goes up, diversity goes down.** The committee keeps images that CNNs find easy, so the evaluation classifier (also a CNN) grows more confident. | Alemohammad et al.; Yi et al. p. 9; Experiment 5 (H6) | Compared with no prevention: higher mean classifier confidence and density, lower off-distribution share, lower coverage and lower late share of the most rejected classes. FID may move either way, because it rewards both quality and spread. | mean confidence, density, coverage, off-distribution share, FID, late share |
| V6 | **Real data does not fix the selection.** With 10% fresh real data (9,000 verified and 1,000 real images), the rare classes stay below 10% real data injection without verification (strategy 1, x = 0.10). | Experiment 5 (H7, supported in 2D); Ferbach et al. Thm 2.4 via `docs/verification_notes.md` | Equilibrium share of every rare class below strategy 1's x = 0.10. For a class the verifiers accept about as often as other classes (reading (b) of V1), the gap may be small. | equilibrium share, late share, log deviation |
| V7 | **Images differ from points.** A visually distinct rare class can survive verification if the VAE draws it clearly, so verification may hurt rare classes less on images than in 2D. It may even help, by removing the blurry images that drift towards other classes. | Experiment 5; stage 1 (Bag kept partly as blobs); Yi et al. p. 9 ("harder-to-generate modes") | Trouser acceptance at generation 1 well above the 0.00 of Experiment 5's 1% cluster. Rejected images are mostly blurry or mixed. Bag's no-prevention excess (late share 1.63) falls towards its generation-0 level, because grey blobs are rejected. | acceptance per class; grids of accepted and rejected candidates per rare class (figure G); late share relative to generation 0 |

V1 to V7 refine the planning doc's Experiment 7 H3 for this strategy (the V prefix keeps them apart from the planning
doc's H1 to H5 and from Experiment 5's H1 to H7).

V1 was split into two readings because the classifier accuracies above make the rarity reading uncertain on this
dataset. The other hypotheses follow your brief. Only the predictions were made concrete.

## References

- Alemohammad, S., Casco-Rodriguez, J., Luzi, L., Humayun, A. I., Babaei, H., LeJeune, D., Siahkoohi, A. and
  Baraniuk, R. G. (2024). Self-Consuming Generative Models Go MAD. ICLR 2024.
  `papers/ICLR-2024-self-consuming-generative-models-go-mad-Paper-Conference.pdf`.
- Feng, Y., Dohmatob, E., Yang, P., Charton, F. and Kempe, J. (2025). Beyond Model Collapse: Scaling Up with
  Synthesized Data Requires Verification. ICLR 2025. arXiv 2406.07515 (v2 read; not in `papers/`).
- Yi, B., Liu, Q., Cheng, Y. and Xu, H. (2026). Escaping Model Collapse via Synthetic Data Verification: Near-term
  Improvements and Long-term Convergence. ICLR 2026. arXiv 2510.16657 (v3 read; not in `papers/`).
- Experiment 5 notes and their references: `docs/verification_notes.md` (Ferbach et al. 2024 and Qiao et al. 2026 are
  cited from there and were not re-read for this file).
