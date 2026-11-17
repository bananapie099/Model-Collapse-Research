### Update 16 Nov 2026, Experiment 7, strategy 3: multi-agent verification on Fashion-MNIST (SQ2, SQ3)

**Status**

Done on 16 Nov 2026: multi-agent verification with 3 fixed CNN verifiers and q = 0.05. The majority rule and majority
plus 10% fresh real data ran with 5 seeds, the all and any rules with 3 seeds. All runs had 20 generations and 10,000
training images per generation. Peer verifiers and the stricter q = 0.20 were not run. The baselines are the stage 1
runs (no prevention, fresh real data) and strategy 1 at x = 0.10 (10% real data, no verification). Everything ran on
the same computer, so the comparison with the baselines is seed by seed. Notes on the literature and the hypotheses
are in `docs/fmnist_verification_notes.md`.

**Goal**

On the 2D testbed (Experiment 5) a committee of verifiers removed rare data at the first verification. The 1% cluster
died at generation 1 under the majority rule, and 10% fresh real data did not bring it back. The 2D verifiers scored
likelihood, and rare clusters are unlikely by construction. Image verifiers score how clearly an image looks like one
class, and on Fashion-MNIST the rare classes are among the clearest. This experiment asks whether verification
still removes rare data when it judges recognisability instead of likelihood.

**Hypotheses**

- H1: verification is selection, but on images it may follow how recognisable a class is rather than how rare it is.
  (a) Rarity: the rare classes are rejected most and Trouser is lost before generation 4 (no prevention: 4).
  (b) Ambiguity: Shirt, Pullover, T-shirt/top and Coat are rejected most, and Trouser and Bag are accepted at least as
  often as the average image.
- H2: the loss is front-loaded. Overall acceptance is well below its later level at generation 1 and above 0.95 from
  generation 5 on.
- H3: stricter rules lose more. Acceptance of every class is ordered any ≥ majority ≥ all; the open question is
  whether the rare-class outcomes follow the same order.
- H4: what verifiers know. A verifier's accuracy on real trousers and the number of trousers it trained on predict
  how often it accepts generated trousers.
- H5: quality goes up and diversity goes down. Compared with no prevention: higher classifier confidence, lower off
  distribution share, lower coverage and fewer images of the most rejected classes.
- H6: real data does not fix the selection. With 10% fresh real data every rare class stays below 10% real data
  without verification.
- H7: images differ from points. Trouser is accepted far more often at generation 1 than the 1% cluster in 2D (0.00),
  rejected images are mostly blurry or mixed, and Bag's excess under no prevention falls towards its generation 0
  level.

These refine the planning doc's Experiment 7 H3 for this strategy ("quality filtering and verification remove [the
rare classes] first, now with scores from a classifier instead of a likelihood").

**New symbols and terms**

- **Verifier**: a CNN classifier with the same design and training settings as the evaluation classifier, trained
  from its own seed on its own real images. It is never the evaluation classifier, which only labels candidates for
  the logs.
- **Fixed verifiers**: 3 verifiers trained once per seed, each on its own third of the 10,000 generation 0 real images
  (about 3,333 images, 24 to 42 of them trousers), and never changed. 20% of each verifier's images are held out.
  They use no new real data.
- **Candidate**: an image from the current VAE that the verifiers have not judged yet.
- **Confidence**: a classifier's highest class probability for an image, that is, how sure it is that the image is one
  class.
- **q and tau (threshold)**: a verifier accepts a candidate if its confidence is at least tau, the q quantile of its
  confidence on its held-out real images. With q = 0.05 each verifier rejects about 5% of real images like its own.
- **Rule**: all (all 3 accept and name the same class), majority (at least 2 accept and name the same class), any (at
  least 1 accepts).
- **Acceptance**: the share of candidates the committee accepts. Acceptance per class counts only candidates that the
  evaluation classifier gives that class.

All other terms (share / true weight, half life, extinction, time extinct, late share, equilibrium share, log
deviation, FID, coverage, density, off distribution) are as in the strategy 1 update.

**How the experiment was run**

- **Each generation**: the current VAE makes candidates in batches of 10,000. The first batch is the 10,000 images no
  prevention would train on. The committee judges every candidate, and the next VAE trains on the first 10,000
  accepted (9,000 accepted plus 1,000 fresh real images in the "+ 10% real" condition). Everything else (VAE, 50
  epochs, evaluation, metrics) is as in stage 1.
- **Candidates**: every generation of every run needed exactly 2 batches (20,000 candidates). The limit of 200,000
  was never reached.
- **The verifiers**: their median accuracy on held-out real images is 0.80. On real test trousers it is 0.70 to 0.92
  (median 0.84), against 0.98 for the evaluation classifier, which trained on 60,000 images. On Shirt it is 0.46.
- **Random streams**: the verifiers and the extra candidates have their own streams, so generation 0 is identical to
  no prevention for the same seed.
- **Real data**: the verifiers reuse the 10,000 generation 0 images. Only the "+ 10% real" condition adds new real
  images (1,000 per generation, 20,000 per seed), as many as strategy 1 at x = 0.10.
- **Runtime**: same computer and settings as stage 1, 3 runs in parallel, about 4.5 minutes per generation. A seed
  took 1 hour 28 minutes to 1 hour 43 minutes. All 16 seed runs took 10 hours 17 minutes.

**Results**

Rare shares are medians over seeds (5 seeds for majority, majority + 10% real and the baselines, 3 for all and any).
"Extinction": first generation with a share below 0.001 (median over seeds); in brackets, the number of seeds in which
it never happened. "Time extinct": share of generations below 0.001. Equilibrium share over generations 16 to 20, with
the 25% and 75% values in brackets.

Acceptance per class at generation 1, the first verification (median over seeds):

| Class | Majority | All | Any |
|---|---|---|---|
| Sneaker | 0.98 | 0.89 | 1.00 |
| Sandal | 0.97 | 0.85 | 1.00 |
| Coat | 0.90 | 0.76 | 0.98 |
| T-shirt/top | 0.89 | 0.70 | 0.98 |
| Ankle boot (7%) | 0.88 | 0.67 | 0.98 |
| Dress | 0.83 | 0.71 | 0.93 |
| Bag (3%) | 0.77 | 0.54 | 0.95 |
| Trouser (1%) | 0.76 | 0.49 | 0.92 |
| Pullover | 0.71 | 0.49 | 0.89 |
| Shirt | 0.60 | 0.35 | 0.86 |
| Off distribution | 0.49 | 0.28 | 0.77 |
| Overall | 0.79 | 0.60 | 0.93 |

The same 10 classes ordered by their test accuracy under the verifiers are: Sandal 0.94, Sneaker and Ankle boot 0.92,
Bag 0.88, Dress 0.87, Trouser 0.84, T-shirt/top 0.83, Coat 0.76, Pullover 0.72, Shirt 0.46 (median over the 15
verifiers). Across the 10 classes, generation 1 acceptance under the majority rule has a rank correlation of 0.71 with
the verifiers' accuracy (median over 5 seeds), 0.29 with the evaluation classifier's accuracy and 0.25 with the class
weight.

Overall acceptance over generations (median over seeds):

| Generation | 1 | 2 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|
| Majority | 0.79 | 0.78 | 0.79 | 0.82 | 0.87 | 0.92 |
| All | 0.60 | 0.64 | 0.70 | 0.84 | 0.93 | 0.95 |
| Any | 0.93 | 0.91 | 0.88 | 0.86 | 0.90 | 0.95 |
| Majority + 10% real | 0.79 | 0.77 | 0.79 | 0.81 | 0.82 | 0.82 |

Under the majority rule Pullover acceptance falls from 0.71 at generation 1 to 0.53 at generation 15.

Trouser (1%):

| Condition | Half life | Extinction (never extinct) | Time extinct | Late share | Late share relative to generation 0 | Equilibrium share | Log deviation |
|---|---|---|---|---|---|---|---|
| No prevention | 1 | 4 (0 of 5) | 0.86 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| Verification, majority | 1 | 3 (0 of 5) | 0.90 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| Verification, all | 1 | 3 (0 of 3) | 0.80 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| Verification, any | 1 | 3 (0 of 3) | 0.87 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| Majority + 10% real | 1 | 6 (0 of 5) | 0.58 | 0.06 | 0.05 | 0.05 [0.01, 0.06] | 3.00 |
| 10% real, no verification | 1 | 10 (0 of 5) | 0.52 | 0.07 | 0.08 | 0.05 [0.04, 0.08] | 2.74 |
| Fresh real data | 5 | > 20 (5 of 5) | 0.00 | 0.73 | 0.84 | 0.74 [0.69, 0.82] | 0.28 |

At generation 1 the first VAE draws few trousers: 82 to 303 of 20,000 candidates (median 157, 0.79 of the true
weight). After one generation Trouser is at 0.38 of its true weight under majority and 0.42 under no prevention.

Bag (3%) and Ankle boot (7%), equilibrium share (seeds never extinct in brackets), and the typical classes combined:

| Condition | Bag | Ankle boot | Typical classes combined |
|---|---|---|---|
| No prevention | 1.47 [1.04, 1.97] (5 of 5) | 0.11 [0.09, 0.31] (4 of 5) | 0.40 |
| Verification, majority | 0.16 [0.07, 1.90] (3 of 5) | 2.62 [1.47, 3.81] (5 of 5) | 0.38 |
| Verification, all | 0.00 [0.00, 0.01] (0 of 3) | 0.03 [0.01, 0.46] (1 of 3) | 0.93 |
| Verification, any | 5.60 [3.92, 6.12] (3 of 3) | 1.56 [1.01, 2.27] (3 of 3) | 0.24 |
| Majority + 10% real | 1.62 [0.93, 2.02] (5 of 5) | 2.59 [2.39, 2.88] (5 of 5) | 0.65 |
| 10% real, no verification | 2.05 [1.35, 2.23] (5 of 5) | 1.50 [1.49, 1.57] (5 of 5) | 0.63 |
| Fresh real data | 1.66 [1.62, 1.66] (5 of 5) | 1.90 [1.85, 1.91] (5 of 5) | 0.80 |

Generation 0, the same for every condition: Trouser 0.82, Bag 1.57, Ankle boot 1.83 of their true weight. Under the
majority rule Bag varies widely between seeds (equilibrium 1.90, 0.03, 0.07, 0.16 and 4.46). Under all, Bag goes
extinct in every seed (median generation 12).

Where the images go: late share / true weight of every class (generations 11 to 20, median over seeds):

| Condition | T-shirt/top | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Ankle boot |
|---|---|---|---|---|---|---|---|---|---|---|
| Generation 0 | 0.87 | 0.82 | 1.20 | 0.95 | 0.70 | 0.22 | 0.73 | 0.90 | 1.57 | 1.83 |
| No prevention | 0.28 | 0.00 | 1.90 | 0.10 | 0.00 | 0.00 | 0.22 | 0.01 | 1.63 | 0.35 |
| Verification, majority | 0.17 | 0.00 | 0.17 | 0.44 | 0.39 | 0.00 | 0.20 | 1.67 | 0.53 | 2.68 |
| Verification, all | 0.03 | 0.00 | 0.02 | 1.88 | 0.06 | 0.00 | 0.02 | 4.18 | 0.01 | 0.38 |
| Verification, any | 0.02 | 0.00 | 0.42 | 0.11 | 0.17 | 0.00 | 0.43 | 0.99 | 5.14 | 1.72 |
| Majority + 10% real | 0.67 | 0.06 | 0.62 | 0.99 | 0.37 | 0.00 | 0.46 | 1.44 | 1.59 | 2.48 |
| 10% real, no verification | 0.87 | 0.07 | 1.22 | 0.83 | 0.17 | 0.00 | 0.79 | 0.59 | 2.10 | 1.57 |
| Fresh real data | 0.89 | 0.73 | 1.23 | 0.91 | 0.62 | 0.22 | 0.74 | 0.95 | 1.59 | 1.89 |

Under the all rule the Sneaker share at generation 20 is 0.68 (median; 0.51 to 0.78 over the 3 seeds).

Generation 20 (medians over seeds):

| Condition | FID | Coverage | Density | Off distribution | Confidence | New real images | Reused real images |
|---|---|---|---|---|---|---|---|
| No prevention | 280.1 | 0.005 | 1.21 | 0.557 | 0.44 | 0 | 0 |
| Verification, majority | 238.0 | 0.011 | 0.39 | 0.264 | 0.61 | 0 | 10,000 |
| Verification, all | 264.9 | 0.004 | 0.31 | 0.115 | 0.72 | 0 | 10,000 |
| Verification, any | 247.9 | 0.009 | 0.80 | 0.507 | 0.48 | 0 | 10,000 |
| Majority + 10% real | 139.0 | 0.163 | 0.87 | 0.164 | 0.70 | 20,000 | 10,000 |
| 10% real, no verification | 157.0 | 0.139 | 1.12 | 0.269 | 0.62 | 20,000 | 0 |
| Fresh real data | 66.4 | 0.512 | 1.32 | 0.095 | 0.75 | 200,000 | 0 |

New real images exclude the 10,000 of generation 0. Reused real images are the generation 0 images the verifiers were
trained on. FID keeps rising until generation 20 in every condition without real data. With 10% real data it levels
off after about generation 10 (majority + 10% real: 121.5 at generation 5, 133.1 at 10, 139.0 at 20).

What the images look like at generation 20 (seed 0, checked by eye): under all, almost every image is a faint sneaker;
under majority, a mix of blurry tops and sneakers; under any, the images labelled Bag are uniform grey blobs. With
10% real data some of the images labelled Bag have bag shapes with handles, but many are dark blobs. At generation 1
the rejected trousers are mostly clear trousers, often darker or wider than the accepted ones; the rejected bags
include several shapes that look like tops.

Comparison with the 2D testbed (Experiment 5, final rerun: 20 seeds, 100 generations; images: medians over 3 or 5
seeds, 20 generations):

| | 2D: 1% cluster | Images: Trouser (1%) |
|---|---|---|
| Extinction, no prevention | 17 | 4 |
| Extinction, majority / all / any | 1 / 1 / 4 | 3 / 3 / 3 |
| Acceptance at generation 1, majority / all / any | 0.00 / 0.00 / 0.51 | 0.76 / 0.49 / 0.92 |
| Overall acceptance at generation 1, majority | 0.94 | 0.79 |
| Overall acceptance later, majority | above 0.99 from generation 5 or 6 | 0.79 at 5, 0.92 at 20 |
| Equilibrium share, majority + 10% real | 0.05 | 0.05 |
| Equilibrium share, 10% real, no verification | 0.99 | 0.05 |

**Main findings**

- **Verification accepts what the verifiers recognise, not what is common, but the 1% class is still lost (H1:
  reading (b) partly supported, reading (a) not needed).** At generation 1 acceptance follows the verifiers' own
  accuracy per class (rank correlation 0.71) far more than class weight (0.25). Shirt (0.60), Pullover (0.71) and off
  distribution images (0.49) are accepted least, and Sneaker and Sandal most. But T-shirt/top and Coat are accepted
  often, and Trouser (0.76) and Bag (0.77) a little less often than the average image (0.79). The verifiers are
  weaker than the evaluation classifier on trousers (0.84 against 0.98), because each saw only about 26. Trouser goes
  extinct at a median generation of 3 under every rule, against 4 without prevention. The difference is small: the
  VAE already loses Trouser without verification.
- **The selection is not front-loaded (H2 not supported).** Under the majority rule overall acceptance is 0.79 at
  generation 1, still 0.79 at generation 5 and 0.92 at generation 20. It never reaches 0.95. In 2D it was above 0.99
  from generation 5 or 6 on. The VAE keeps making images the verifiers reject (blurry and ambiguous ones), so the
  committee removes about a fifth of the candidates every generation for the first 10 generations, and the
  composition keeps shifting.
- **The rules are ordered for acceptance, and for Bag, but not for Trouser or Ankle boot (H3 partly supported).** At
  generation 1 every class is accepted most under any, then majority, then all. Bag follows the same order (equilibrium
  5.60, 0.16, 0.00). Trouser is lost at generation 3 under every rule. Ankle boot does best under majority (2.62),
  then any (1.56) and all (0.03).
- **What a verifier knows does not predict what it accepts (H4 not supported).** Over the 15 fixed verifiers of the
  majority runs, the rank correlation between a verifier's accuracy on real trousers and its acceptance of generated
  trousers at generation 1 is −0.21, and with its number of trousers 0.32 (neither is significant with 15 points).
- **Verification raises confidence and moves the collapse, it does not stop it (H5 partly supported).** Compared with
  no prevention at generation 20: confidence is higher (majority 0.61, all 0.72, against 0.44) and the off distribution
  share lower (0.264 and 0.115, against 0.557). FID is a little better (238 and 265, against 280). Coverage stays near
  zero (0.011 and 0.004, against 0.005), and density is lower (0.39 and 0.31, against 1.21), not higher. Without
  verification the VAE drifts towards Pullover (late share 1.90). Verification drifts it towards the classes the
  verifiers like: shoes under majority (Sneaker 1.67, Ankle boot 2.68), Sneaker under all (4.18; 68% of all images at
  generation 20). The all rule thus heads where quality filtering went (every seed collapsed to one class), but more
  slowly.
- **With 10% real data, verification does not hurt the rare classes and improves quality (H6 not supported).** Against
  10% real data without verification: Trouser equilibrium 0.05 in both (it goes extinct earlier, at 6 against 10, and
  is extinct a little more often, 0.58 against 0.52). Bag 1.62 against 2.05, closer to its fresh real data level (1.66).
  Ankle boot 2.59 against 1.50, above its fresh real data level (1.90). Quality is better: FID 139 against 157,
  coverage 0.163 against 0.139, off distribution 0.164 against 0.269. In 2D the same comparison was 0.05 against 0.99
  for the 1% cluster, but on images 10% real data alone keeps only 0.05 of Trouser, so there is little left for
  verification to remove.
- **Rare images are recognisable, so verification does not wipe them out at once, but it does not save them either
  (H7 partly supported).** Trouser acceptance at generation 1 is 0.76 under majority, against 0.00 for the 1% cluster
  in 2D. The rejected trousers are mostly clear trousers, not blurry ones, so the prediction about rejected images
  holds for Bag but not for Trouser. Bag's late share relative to generation 0 falls from 1.01 (no prevention) to 0.40
  under majority, below its generation 0 level rather than towards it, and the seeds disagree (0.03 to 4.46).

**Answer for SQ2 / SQ3 so far (multi-agent verification on images)**

SQ2: verification by a committee of CNN classifiers does not preserve rare data on Fashion-MNIST. It does not remove
rare classes at once, as in 2D, because the verifiers judge how recognisable an image is, and the rare classes are
recognisable. But it does not stop the VAE from losing Trouser (extinct by generation 3 under every rule), and it
moves the collapse towards the classes the verifiers like best (shoes), so Bag dies under the strict rule and Ankle
boot is kept at more than twice its true weight under the majority rule. With 10% real data it keeps the rare classes
about as well as 10% real data alone, which for Trouser is not much.

SQ3: verification trades diversity for recognisability. Classifier confidence goes up and off distribution images go
down, while coverage stays near zero and the class mix narrows. A confidence or off distribution measure alone would
rate the "all" rule as the best of the verification conditions, while its images are mostly one class. With 10% real
data verification is a gain on every quality measure over real data alone.

**Limitations and next steps**

- 3 seeds for all and any, 5 for the rest, and 20 generations. The Bag results under majority vary widely between
  seeds.
- The verifiers are trained on about 3,333 images each and are much weaker than the evaluation classifier (median
  held-out accuracy 0.80; the evaluation classifier's test accuracy is 0.92). Verifiers trained on more real data would accept differently.
- Classes are counted by the evaluation classifier, which gives the Bag label to grey blobs. The Bag shares under any
  and no prevention are not preserved bags.
- Peer verifiers and the stricter q = 0.20 were not run.
- Next: compare all strategies at an equal real data budget (planning doc Figure 8), once retrieval anchoring is done.

**Figures**

- Figure A: share of seeds in which Trouser and Bag are not yet extinct (top) and present (bottom), one line per
  condition.
- Figure B: share / true weight of each rare class over generations (median), the perfect model reference dotted.
- Figure C: acceptance per class at generation 1 and over all generations, and overall acceptance over generations.
- Figure D: final coverage and confidence against the late share of Trouser and Bag, one point per condition.
- Figure E: FID over generations (median, verification with the 25% to 75% band).
- Figure F: per fixed verifier, Trouser acceptance at generation 1 against its accuracy on real trousers and against
  its number of trousers.
- Figure G: accepted and rejected candidates of each rare class at generations 1 and 10 (majority, seed 0).

**Other changes to the planning doc**

| Section of the doc | Was | Now | Why |
|---|---|---|---|
| Experiment 7, status | Add: real data injection (x = 0.05, 0.10, 0.25, 0.50) done on 16 Nov 2026 (results below); multi-agent verification running. | Add: multi-agent verification (fixed verifiers, all, majority and any, with and without 10% real data) done on 16 Nov 2026 (results below). | Strategy 3 is done. |
| Experiment 7, conditions | multi-agent verification with 3 fixed CNN classifiers trained on disjoint parts of the real data and the majority rule | Add: also the all and any rules (3 seeds) and majority plus 10% fresh real data (5 seeds); q = 0.05. | Experiment 5 showed that the rule and real data matter; the extra conditions test whether this carries over. |
| Strategies table, row 5, settings | the 2D settings only | Add: Fashion-MNIST: 3 fixed CNN verifiers, each trained on a third of the generation 0 images; threshold at the 0.05 quantile of each verifier's confidence on its held-out real images; rule all, majority or any (all and majority also need the same class); candidates in batches of 10,000 until 10,000 are accepted; optional 10% fresh real data. | The Fashion-MNIST settings were not in the table. |
| Strategies table, row 5, description | a majority must predict the same label with confidence > τ | a majority must accept and predict the same label, where each verifier accepts if its confidence is at least its own τ | τ differs per verifier. |
---

### Update 16 Nov 2026, Experiment 7, strategy 1: real data injection on Fashion-MNIST (SQ2, SQ3)

**Status**

Done on 16 Nov 2026: real data injection with x = 0.05, 0.10, 0.25 and 0.50, 5 seeds each, 20 generations, 10,000
training images per generation. x = 0 (no prevention) and x = 1 (fresh real data) are the stage 1 runs. Everything
ran on the same computer as stage 1, so the comparison with the baselines is seed by seed. Notes on the literature and
the hypotheses are in `docs/fmnist_real_data_injection_notes.md`.

**Goal**

Experiment 3 showed on the 2D testbed that a small share of fresh real data in every training set protects rare data,
and that the rarer the data, the more real data it needs. This experiment repeats the x sweep on images, to see how
much fresh real data keeps each rare class of Fashion-MNIST, and whether the 2D answer carries over.

**Hypotheses**

- H1: injection protects the rare classes, and the protection grows with x. Expected: the late share of each rare
  class rises with x and approaches the perfect model reference at x = 0.25.
- H2: the rarer the class, the more real data it needs. Expected: at x = 0.05 Ankle boot (7%) stays near the reference
  while Trouser (1%) falls clearly below it, as the 1% cluster did in 2D.
- H3: overall quality improves with x. Expected: FID falls and coverage rises with x, between no prevention and fresh
  real data.
- H4: the image results rank the same way as the 2D results for x = 0.05, 0.10 and 0.25.

The first VAE does not reproduce the true proportions (stage 1), so "approaches the reference" is also checked against
generation 0 and against fresh real data. These hypotheses refine the planning doc's Experiment 7 H3 for this strategy
("real-data injection keeps the rare classes").

**New symbols and terms**

- **x**: the share of fresh real images in every training set. x = 0.10 means 1,000 real and 9,000 VAE images.
- **Fresh real images**: real training images that have not been used before, drawn from the fresh pool (the about
  50,000 official training images that are not in the generation 0 set) with the true class proportions.
- **Repeats**: when a class of the fresh pool has no unused images left, its images are drawn again. Such draws are
  counted as repeats.
- **Equilibrium share**: for each seed, the mean share / true weight over the last 5 generations (16 to 20); reported
  as the median over seeds, with the 25% and 75% values in brackets. On the 2D testbed it used the last 10 of 100
  generations.
- **Log deviation**: for each seed, the median over generations 11 to 20 of |log(share / true weight)|, then the median
  over seeds. 0 means exactly the true weight; a class that is gone scores 6.91.

All other terms (share / true weight, perfect model reference, half life, extinction, FID, coverage, off distribution)
are as in the Experiment 7 update of 12 Nov 2026.

**How the experiment was run**

- **Each generation**: the next training set has 10,000 images, x·10,000 fresh real images and the rest new images
  from the current VAE, shuffled together. Everything else (VAE, 50 epochs, evaluation on 10,000 images, classifier,
  metrics) is as in stage 1.
- **Real images per generation**, exact class counts: at x = 0.05, 5 trousers, 15 bags, 35 ankle boots and 63 or 64
  images of each typical class; at x = 0.10, 10, 30, 70 and 127 or 128; at x = 0.25, 25, 75, 175 and 317 or 318; at
  x = 0.50, 50, 150, 350 and 635 or 636.
- **Fresh pool**: it has 4,728 or 4,729 images per typical class. At x = 0.25 the typical classes run out at
  generation 15, at x = 0.50 at generation 8, and later draws are repeats (11,400 and 57,600 per seed). At x = 0.05 and
  0.10 nothing is repeated. The rare classes never run out.
- **Random streams**: the real images come from their own stream, so the loop is untouched. Generation 0 is identical
  for every x in all 5 seeds, and a rerun of no prevention through the new code reproduced the stored stage 1 run of
  seed 0 exactly (every column except the timings, generations 0 to 5). The stage 1 runs are therefore used as x = 0
  and x = 1.
- **Runtime**: laptop CPU, 3 runs in parallel, median 4.5 to 5 minutes per generation; an uninterrupted seed took
  1 hour 25 minutes to 1 hour 50 minutes. The runs were stopped twice when the computer was switched off and resumed
  from their checkpoints with identical results.

**Results**

Rare shares are medians over 5 seeds. "Extinction": first generation with a share below 0.001 (median over seeds);
in brackets, the number of seeds in which it never happened. "Time extinct": share of generations below 0.001.

Trouser (1%):

| x | Half life | Extinction (never extinct) | Time extinct | Late share | Late share relative to generation 0 | Equilibrium share | Log deviation |
|---|---|---|---|---|---|---|---|
| 0 (no prevention) | 1 | 4 (0 of 5) | 0.86 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| 0.05 | 2 | 4 (0 of 5) | 0.83 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| 0.10 | 1 | 10 (0 of 5) | 0.52 | 0.07 | 0.08 | 0.05 [0.04, 0.08] | 2.74 |
| 0.25 | 2 | > 20 (3 of 5) | 0.03 | 0.34 | 0.42 | 0.38 [0.35, 0.43] | 1.13 |
| 0.50 | 1 | > 20 (5 of 5) | 0.00 | 0.81 | 1.13 | 0.82 [0.73, 0.83] | 0.25 |
| 1 (fresh real data) | 5 | > 20 (5 of 5) | 0.00 | 0.73 | 0.84 | 0.74 [0.69, 0.82] | 0.28 |

Bag (3%) and Ankle boot (7%), equilibrium share (late share relative to generation 0 in brackets):

| x | Bag | Ankle boot | Typical classes combined |
|---|---|---|---|
| 0 (no prevention) | 1.47 (1.01) | 0.11 (0.23) | 0.40 |
| 0.05 | 1.96 (1.36) | 1.41 (0.79) | 0.58 |
| 0.10 | 2.05 (1.42) | 1.50 (0.81) | 0.63 |
| 0.25 | 1.55 (1.03) | 2.03 (1.05) | 0.71 |
| 0.50 | 1.54 (1.02) | 2.14 (1.11) | 0.75 |
| 1 (fresh real data) | 1.66 (1.01) | 1.90 (1.03) | 0.80 |

Generation 0, the same for every x: Trouser 0.82, Bag 1.57, Ankle boot 1.83 of their true weight. Ankle boot never
goes extinct for any x > 0 (5 of 5 seeds; no prevention 4 of 5) and its half life is above 20 generations for every
x > 0 (no prevention: 14). Bag never goes extinct for any x.

Generation 20 (medians over seeds):

| x | FID | Coverage | Density | Off distribution | Confidence | Real images used | Repeats |
|---|---|---|---|---|---|---|---|
| 0 (no prevention) | 280.1 | 0.005 | 1.21 | 0.557 | 0.44 | 10,000 | 0 |
| 0.05 | 194.5 | 0.073 | 1.17 | 0.349 | 0.56 | 20,000 | 0 |
| 0.10 | 157.0 | 0.139 | 1.12 | 0.269 | 0.62 | 30,000 | 0 |
| 0.25 | 113.4 | 0.264 | 1.10 | 0.172 | 0.69 | 60,000 | 11,400 |
| 0.50 | 90.5 | 0.359 | 1.16 | 0.133 | 0.71 | 110,000 | 57,600 |
| 1 (fresh real data) | 66.4 | 0.512 | 1.32 | 0.095 | 0.75 | 210,000 | 153,900 |

Real images used include the 10,000 images of generation 0.

- Trouser: at x = 0.05 it dies as fast as without prevention (extinct by generation 4 in every seed). At x = 0.10 it
  is extinct in about half of the generations; it comes back now and then because 10 real trousers enter every
  training set, but it stays at about 5% of its true weight. At x = 0.25 it survives in 3 of 5 seeds at about 0.38. Only
  at x = 0.50 does it reach the fresh real data level (0.82 against 0.74).
- Ankle boot: already x = 0.05 stops the decline seen without prevention (1.41 against 0.11). From x = 0.25 on it sits
  at or above its fresh real data level (2.03 against 1.90). Like fresh real data, it stays at about twice its true
  weight, where the first VAE put it (blurry sandals are labelled ankle boots).
- Bag: its share is above its true weight for every x, but at x = 0, 0.05 and 0.10 this is not preservation. At
  generation 20 the images labelled Bag are mostly dark blobs (seed 0, checked by eye), as in no prevention. At
  x = 0.25 and 0.50 they look like bags and the share matches fresh real data (1.55 and 1.54 against 1.66).
- Quality over time: at x = 0.05 and 0.10, FID keeps rising until generation 20 (x = 0.05: 71.6 at generation 0,
  103.6 at 1, 149.6 at 5, 171.8 at 10, 194.5 at 20; x = 0.10: 103.2, 136.1, 144.9, 157.0). At x = 0.25 and 0.50 it
  levels off after about generation 5 to 10 (x = 0.25: 95.8, 111.1, 114.1, 113.4; x = 0.50: 89.6, 90.7, 96.2, 90.5).
  The image grids show the same: at x = 0.05 and 0.10 many images are still grey blobs at generation 20, at x = 0.25
  and 0.50 most are recognisable clothes.

Comparison with the 2D testbed (Experiment 3, final rerun in `results_final/real_data_injection/summary.csv`: 20
seeds, 100 generations, equilibrium share over the last 10 generations, medians):

| x | 2D: 1% cluster | Images: Trouser (1%) | 2D: 3% cluster | Images: Bag (3%) | 2D: 7% cluster | Images: Ankle boot (7%) |
|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.00 | 0.04 | 1.47 | 0.73 | 0.11 |
| 0.05 | 0.18 | 0.00 | 0.91 | 1.96 | 0.83 | 1.41 |
| 0.10 | 0.99 | 0.05 | 1.22 | 2.05 | 0.87 | 1.50 |
| 0.25 | 0.86 | 0.38 | 1.08 | 1.55 | 0.99 | 2.03 |
| 0.50 | (not run) | 0.82 | (not run) | 1.54 | (not run) | 2.14 |
| 1 | 1.00 | 0.74 | 0.99 | 1.66 | 0.98 | 1.90 |

In 2D the fresh real data level is about 1 for every cluster; on images it is where the first VAE puts each class
(0.74, 1.66 and 1.90), so the images are best compared with their own x = 1 row.

**Main findings**

- **Injection protects the rare classes, and more real data protects them more, but x = 0.25 is not enough for the
  1% class (H1 partly supported).** The equilibrium share of Trouser rises with x (0.00, 0.00, 0.05, 0.38, 0.82) and so
  does that of Ankle boot (0.11, 1.41, 1.50, 2.03, 2.14) and of the typical classes (0.40 to 0.75). At x = 0.25
  Ankle boot is at its fresh real data level, but Trouser reaches only about half of it (0.38 against 0.74). Bag
  cannot be judged by its share at low x, because the classifier gives the Bag label to blobs.
- **The rarer the class, the more real data it needs (H2 supported).** At x = 0.05 Ankle boot keeps 0.79 of its
  generation 0 share, while Trouser is extinct by generation 4 in every seed, exactly as without prevention. Ankle
  boot reaches its fresh real data level at x = 0.25, Trouser only at x = 0.50.
- **Quality improves steadily with x (H3 supported).** FID at generation 20 falls from 280 to 194, 157, 113 and 90,
  and coverage rises from 0.005 to 0.073, 0.139, 0.264 and 0.359, always between no prevention and fresh real data
  (66, 0.512). At x = 0.05 and 0.10 the quality is still getting worse at generation 20; only from x = 0.25 on does it
  settle.
- **The order is the same as in 2D, but images need much more real data (H4 partly supported).** In both testbeds the
  rarest class needs the most real data and the protection grows with x. But in 2D x = 0.10 brought the 1% cluster to
  its fresh real data level (0.99), while on images Trouser needs x = 0.50. Quality behaves the same way: in 2D the
  distance to the real data was close to the noise floor from x = 0.10 on (Experiment 3), on images FID at x = 0.10 is
  still more than twice the fresh real data level.
- **A possible reason (not tested): the VAE has to learn a class from its training images.** At x = 0.10 the 10 real
  trousers per generation are 0.1% of the training set, but the VAE then draws only about 0.05% trousers, so the
  synthetic part adds almost nothing. The VAE under-produces Trouser even on fully real data (0.74). Only when real
  trousers are a large enough part of the training set (x = 0.50: 50 per generation) does the VAE draw them at the
  fresh real data level. In 2D a GMM component could follow a handful of points, so less real data was enough.

**Answer for SQ2 / SQ3 so far (real data injection on images)**

Real data injection protects rare data on Fashion-MNIST, and the protection and the quality grow steadily with the
amount of real data. Like provenance filtering, it works through the real images it lets in; quality filtering, which
adds none, lost every rare class but one. The cost is higher
than on the 2D testbed. 5% real data (10,000 extra real images over 20 generations) is enough for the 7% class but
does nothing for the 1% class. Keeping the 1% class at the level of fresh real data needs 50% real data (100,000
extra real images), about half of what fresh real data uses, and at that point the fresh pool already repeats images.
The planned single setting for Experiment 7 (x = 10%) protects Ankle boot but not Trouser.

**Limitations and next steps**

- 5 seeds and 20 generations. At x = 0.05 and 0.10 the quality has not settled by generation 20, so the equilibrium
  shares there may still be falling.
- The shares of Bag and, to a lesser degree, Ankle boot depend on how the classifier labels blurry images; the grids
  are needed to read them. A per-class check of the grids at every x (Figure F shows seed 0 only) is not done.
- At x = 0.25 and 0.50 part of the real data are repeats from the fresh pool (11,400 and 57,600 per seed), so these
  conditions are partly "real data reuse".
- The reason suggested above for the larger need of the 1% class is not tested. A run that injects only real trousers
  (or that reuses the 100 generation 0 trousers) would test it.
- Next: compare with the other strategies at an equal real data budget (planning doc Figure 8), once verification
  and retrieval anchoring are done.

**Figures**

- Figure A: share / true weight over generations for each rare class and the typical classes, one line per x (median,
  25% to 75% band), no prevention and fresh real data dashed, the perfect model reference dotted.
- Figure B: share of seeds in which each rare class is not yet extinct, one line per x.
- Figure C: equilibrium share / true weight against x, one line per rare class, with bars from 25% to 75%.
- Figure D: the same against the total number of real images used.
- Figure E: FID and coverage over generations, one line per x, with the noise floors.
- Figure F: 48 evaluation images at generation 20 (seed 0), one row per x from no prevention to fresh real data.

**Other changes to the planning doc**

| Section of the doc | Was | Now | Why |
|---|---|---|---|
| Experiment 7, status | Stage 2: provenance filtering with a trained detector done on 13 Nov 2026 and quality filtering with a confidence score (keep 50%) on 15 Nov 2026 (results below); the other strategies follow. | Add: real data injection (x = 0.05, 0.10, 0.25, 0.50) done on 16 Nov 2026 (results below); multi-agent verification running. | Strategy 1 is done. |
| Experiment 7, conditions | real-data injection at x = 10% | real-data injection at x = 5, 10, 25 and 50% | One setting could not show how much real data each rare class needs. 50% was added before the run to cover the gap between 25% and fresh real data (100%). |
| Strategies table, row 1, settings | x = 5, 10, 25% | x = 5, 10, 25% (2D); 5, 10, 25, 50% (Fashion-MNIST) | As above. |
| Experiment 7, late window | Late share is averaged over generations 11 to 20 instead of 51 to 100. | Add: the equilibrium share uses the last 5 generations (16 to 20) instead of the last 10 of 100. | 20 generations instead of 100. |
| Experiment 7, fresh real data limit | In stage 1 the typical classes ran out at generation 4, and 153,900 of the 200,000 fresh draws per seed were repeats. | Add: with injection, repeats occur only at x = 25% (11,400 per seed, from generation 15) and 50% (57,600, from generation 8). | Measured. |
---
### Update 12 Nov 2026, Experiment 7: Fashion-MNIST testbed and baselines (SQ1)

**Status**

Stage 0 (pipeline check and choice of the number of VAE training epochs) and stage 1 (two baselines: no prevention
and fresh real data) are done: 5 seeds each, 20 generations, 10,000 training images per generation. The prevention
strategies have not been run on this testbed yet.

**Goal**

Experiments 1 to 6 used a 2D mixture of Gaussians, where rare data can be counted exactly. This experiment builds a
second, more realistic testbed with images and checks whether the main result of Experiment 1 carries over: under
recursive training with no prevention, rare classes are lost first, and fresh real data prevents it. It also sets the
baselines that the strategies will be compared with later.

**Hypotheses**

- H1: rare classes lose share faster than typical classes, and the rarer the class, the faster (Trouser 1% before Bag
  3% before Ankle boot 7%).
- H2: without prevention, FID rises and coverage falls over the generations, while the classifier's confidence may
  stay high.
- H3: with fresh real data every generation, every class stays close to the perfect model reference.

H1 and H2 are H1 and H2 of the planning doc; H3 is its H5. The planning doc's H3 and H4 (strategies) are for stage 2.

**New symbols and terms**

- **Fashion-MNIST**: a public dataset of 70,000 grey images (28 × 28 pixels) of clothing in 10 classes, 6,000 training
  and 1,000 test images per class.
- **Rare classes**: Trouser (1%), Bag (3%) and Ankle boot (7%). The other 7 classes (T-shirt/top, Pullover, Dress,
  Coat, Sandal, Shirt, Sneaker) are typical and share the remaining 89% equally (12.7% each).
- **VAE (variational autoencoder)**: the generative model. It compresses each image into 16 numbers (the latent code)
  and learns to rebuild the image from them. New images are made by drawing 16 random numbers and decoding them. It
  never sees class labels. The images we use are the decoder's mean pixel values, so they are smooth and grey like the
  real data.
- **Epoch**: one pass of training over the whole training set. The VAE trains for 50 epochs every generation.
- **Evaluation classifier**: a small image classifier (a convolutional network) trained once on all 60,000 real
  training images. It only labels generated images so that classes can be counted; it never trains the VAE. It is
  right on 91.8% of real test images.
- **Confidence**: the classifier's highest class probability for an image (1 = completely sure).
- **Off distribution**: an image whose confidence is below 0.457. The threshold is set so that 1% of real test images
  fall below it. Such images are not counted in any class.
- **Share / true weight**: the share of evaluation images labelled as a class, divided by its true weight. 1.0 means
  the class is as common as in the real data.
- **Perfect model reference**: the share / true weight the classifier gives real test images. The classifier makes
  mistakes, so a perfect generator would score 1.06 for Trouser, 1.05 for Bag and 1.04 for Ankle boot, not exactly 1.
- **Share relative to generation 0**: a class's share divided by its share in the same seed's generation 0. It shows
  what the recursion changes, separately from the errors of the first VAE.
- **FID (Fréchet distance)**: how far the generated images are from the real test images, measured on the
  classifier's internal 128-number description of each image. 0 means identical; lower is better.
- **Density and coverage**: two measures based on nearest neighbours in the same 128-number space (k = 5). Coverage
  is the share of real images that have a generated image nearby (higher = more of the real variety is produced).
  Density is about 1 for real data; above 1 means generated images crowd into the densest regions.
- **Noise floor**: the value a metric gets for real images. Here the generation 0 training set and 10,000 fresh real
  images both give FID 0.34 to 0.36, coverage 0.97 and confidence 0.92.
- **Fresh pool**: the about 50,000 real training images that are not in the generation 0 set. Fresh real data is
  drawn from it; when a class runs out, its images are drawn again (with replacement), and these draws are counted.

**How the experiment was run**

- **Data**: for each seed, 10,000 real training images with the exact class proportions form generation 0. The test
  set is the largest part of the official test split with the true proportions (7,866 images, of which 79 trousers,
  236 bags and 551 ankle boots).
- **Each generation**: a new VAE is trained from scratch on the current 10,000 images (identical settings every
  generation). It then makes 10,000 evaluation images, which the classifier labels and the metrics are computed on.
  Finally the next training set is built:
  - no prevention: 10,000 new images from the VAE;
  - fresh real data: 10,000 new real images from the fresh pool, with the true proportions.
- **Stage 0**: the generation 0 VAE was trained for 10 to 80 epochs on all 5 seeds. More epochs gave sharper images and
  lower FID, but the rare-class shares changed little after 40 epochs. 50 epochs was chosen as a balance between
  quality and time.
- **Random streams**: the data, the loop, the fresh real data and the evaluation use separate random streams from
  one seed, so generation 0 is identical in both conditions of a seed (checked for all 5 seeds).
- **Runtime**: on a laptop CPU (8 cores, no GPU), with 3 runs in parallel: a median of about 5 minutes per
  generation and about 1 hour 45 minutes per seed. The 10 runs took about 7.8 hours of wall time.

**Results**

Rare shares are medians over 5 seeds. "Late share": share / true weight averaged over generations 11 to 20 per seed,
then the median over seeds. "Half life": first generation with share / true weight of 0.5 or less. "Extinction":
first generation with a share below 0.001 (fewer than 10 of 10,000 images). "> 20" means it did not happen within 20
generations in most seeds; in brackets, the number of seeds in which it never happened.

Generation 0 (the same for both conditions): Trouser 0.82, Bag 1.57, Ankle boot 1.83 of their true weight; typical
classes combined 0.71; off distribution 0.106; FID 71.6; coverage 0.49; confidence 0.74. The first VAE already
distorts the classes. Blurry sandals are labelled as ankle boots (Sandal 0.22), and Trouser in seed 4 starts at 0.44.

| Condition | Class | Half life | Extinction | Late share | Late share relative to generation 0 |
|---|---|---|---|---|---|
| No prevention | Trouser (1%) | 1 | 4 (never: 0 of 5) | 0.00 | 0.00 |
| No prevention | Bag (3%) | > 20 (4 of 5) | > 20 (5 of 5) | 1.63 | 1.01 |
| No prevention | Ankle boot (7%) | 14 | > 20 (4 of 5) | 0.35 | 0.23 |
| Fresh real data | Trouser (1%) | 5 | > 20 (5 of 5) | 0.73 | 0.84 |
| Fresh real data | Bag (3%) | > 20 (5 of 5) | > 20 (5 of 5) | 1.59 | 1.01 |
| Fresh real data | Ankle boot (7%) | > 20 (5 of 5) | > 20 (5 of 5) | 1.89 | 1.03 |

Generation 20 (medians over seeds):

| Condition | Trouser | Bag | Ankle boot | Typical combined | Off distribution | FID | Coverage | Density | Confidence | New real images |
|---|---|---|---|---|---|---|---|---|---|---|
| No prevention | 0.00 | 1.17 | 0.06 | 0.37 | 0.557 | 280.1 | 0.005 | 1.21 | 0.44 | 0 |
| Fresh real data | 0.84 | 1.64 | 1.96 | 0.72 | 0.095 | 66.4 | 0.512 | 1.32 | 0.75 | 200,000 |
| Real data (reference) | 1.06 | 1.05 | 1.04 | 0.98 | 0.010 | 0.36 | 0.97 | 1.01 | 0.92 | |

- No prevention: Trouser falls to 0.42 after one generation and is extinct by generation 4 in every seed. Ankle boot
  falls slowly (half life 14) and ends below 0.25 in 4 of 5 seeds (0.00 to 0.21; seed 0: 0.77). Bag ends between 0.11
  and 2.37 (above 1 in 4 seeds). Of the typical classes, only Pullover keeps a large share (2.68); all others end at
  0.13 or below. More than half of the images (0.557) are off distribution at generation 20.
- The late Bag and Ankle boot images of no prevention are not bags or boots. The grids (Figure F) show grey blobs of
  roughly the right size that the classifier labels as Bag or Ankle boot.
- FID rises in every generation (71.6, 106.1 at generation 1, 165.1 at generation 5, 216.1 at generation 10, 280.1 at
  generation 20) and coverage falls (0.49, 0.30, 0.11, 0.04, 0.005), with very little spread between seeds.
- Fresh real data: every metric stays at its generation 0 level (FID 66 to 72, coverage 0.48 to 0.51, confidence
  0.74 to 0.75). Trouser fluctuates: it drops to 0.5 or less at least once in every seed (lowest values 0.28 to 0.45)
  but never goes extinct.
- Fresh real data used 200,000 new real images per seed. The typical classes of the pool ran out at generation 4,
  so 153,900 of these draws are repeats of pool images.

**Main findings**

- **The rarest class is lost first and fastest, but the order of the other two rare classes is not by rarity (H1
  partly supported).** Trouser (1%) halves after 1 generation and is extinct by generation 4 in every seed, while
  Ankle boot (7%) halves only after 14 generations. Bag (3%) keeps its share in 4 of 5 seeds, but its late images are
  grey blobs that the classifier calls Bag, so this is not real preservation.
- **Without prevention, image quality and variety fall steadily (H2 supported for FID and coverage), and the
  confidence does not stay high (that part of H2 not supported).** FID rises from 72 to 280 and coverage falls from
  0.49 to 0.005, while confidence falls from 0.74 to 0.44 and more than half of the images become off distribution.
  The collapse here is visible to the classifier.
- **Fresh real data stops the recursion from changing the classes, but not at the perfect model level (H3 supported
  relative to generation 0, not relative to the perfect model reference).** Late shares relative to generation 0 are
  0.84 (Trouser), 1.01 (Bag) and 1.03 (Ankle boot), and FID and coverage stay flat. Relative to the true weights, the
  shares stay where the first VAE put them: Trouser 0.73 (reference 1.06), Ankle boot 1.89 (reference 1.04).

**Answer to SQ1 on images**

Recursive training without prevention loses rare data on images as it does in 2D, and faster: the 1% class
disappears within 1 to 4 generations, quicker than in the 2D testbed. The loss comes together with a general loss of
quality and variety, so on images the rare classes are lost as part of a collapse of the whole distribution. Fresh real
data in every generation keeps every class at its generation 0 level. A second, separate source of rare-data loss is
the generative model itself: the first VAE already under-produces the 1% class (0.82 of its true weight) and
over-produces Ankle boot through confusion with sandals. Strategies can only protect what the first model learns.

**Limitations and next steps**

- 5 seeds and 20 generations, limited by the CPU runtime (about 5 minutes per generation). With 5 seeds the medians
  can move with one seed; the per-seed lines are in Figure B.
- Class shares depend on the evaluation classifier. Its mistakes give the perfect model reference, but on blurry
  generated images it can give confident wrong labels (the late Bag images), so the shares must be read together with
  the image grids, the off distribution share and the confidence.
- The generation 0 VAE distorts the classes (Ankle boot about 1.8 and Bag about 1.6 of their true weight, Sandal
  about 0.2). A larger model or longer training would reduce this but would be slower.
- Fresh real data reuses the fresh pool heavily (153,900 of 200,000 draws per seed are repeats). This baseline is
  therefore partly "real data reuse" after generation 4.
- Next: run the prevention strategies (real data injection, quality filtering, verification, retrieval anchoring) on
  this testbed with the same settings, and compare them with these two baselines.

**Figures**

- Figure A: 64 evaluation images per condition at generations 0, 5, 10 and 20 (seed 0).
- Figure B: share / true weight of each rare class and of the typical classes over generations, one thin line per
  seed and the median in bold, with the perfect model reference.
- Figure C: survival, the share of seeds in which each rare class is not yet extinct.
- Figure D: FID over generations (median and range over seeds), with the noise floors.
- Figure E: density and coverage over generations, with the real-data levels.
- Figure F: evaluation images labelled as each rare class at generations 0, 10 and 20 (seed 0).
- Figure G: share of each rare class relative to its generation 0 share.
- Figure H: mean confidence over generations, with the real-data level.

**Other changes to the planning doc**

| Section of the doc | Was | Now | Why |
|---|---|---|---|
| Testbeds table, Testbed 2, runtime | To be measured in stage 0 (GPU) | About 1 h 45 min per seed on a laptop CPU (no GPU): a median of about 5 min per generation with 3 runs in parallel, peak memory 1.9 GB per run | Measured in stage 1. The computer has no GPU, so everything runs on the CPU. |
| Testbeds table, Testbed 2, model | Unconditional convolutional VAE, latent dim 16, retrained every generation; a CNN classifier labels the samples | Unconditional convolutional VAE, latent dim 16, retrained from scratch every generation for 50 epochs; a CNN classifier (91.8% test accuracy) labels the samples | The number of epochs was chosen in stage 0. |
| Experiment 7, status | Planned on 11 Nov 2026; no results yet. Next step: stage 0 (pipeline check). | Stage 0 and stage 1 (no prevention and fresh real data, 5 seeds, 20 generations, n = 10,000) done on 12 Nov 2026; results in the section above. Next step: stage 2 (the strategies). | The baselines are done. |
| Experiment 7, stages | Choice of VAE epochs among 10, 20 and 40 on seed 0 | Epochs 10, 20, 40, 50, 60 and 80 checked on seeds 0 to 4; 50 chosen | One seed was not enough to decide: at 40 epochs the Trouser share / true weight ranged from 0.39 to 0.93 across seeds. 50 and 60 were added between 40 and 80, which cost more time for only a small further gain. |
| Experiment 7, off-distribution rule | Threshold set so that 1% of real test images fall below it | Threshold 0.457 (highest class probability), set so that 1% of real test images, weighted to the true class proportions, fall below it | States the value and that the 1% is measured with the true proportions. |
| Experiment 7, metrics | Share / true weight per class, half-life, extinction, never extinct, time extinct, late share, real samples used, FID, density, coverage, mean confidence | Added: share relative to generation 0 (share divided by the same seed's generation 0 share) and the confidence of real images as a reference level | The generation 0 VAE already distorts the classes (Ankle boot about 1.8 and Sandal about 0.2 of their true weight), so changes caused by the recursion are shown separately. |
| Experiment 7, fresh real data limit | Fresh draws continue with replacement once a class runs out; the number of repeated draws is logged | The typical classes run out at generation 4; 153,900 of the 200,000 fresh draws per seed are repeats | Measured. |
| Experiment 7, planned figures | fig_a to fig_f | Added fig_g_shares_rel_gen0.png (share relative to generation 0) and fig_h_confidence.png (mean confidence with the real-data level) | For the two added metrics. |

#### Update 13 Nov 2026, Experiment 7: provenance filtering with a trained detector

**What was done**

The first strategy on the Fashion-MNIST testbed is the image version of Experiment 2's trained detector (condition
`provenance_trained_r0.5`). Each generation the model sees a "web" of 20,000 images: 10,000 fresh real images (true
class proportions) and the 10,000 images the current VAE made (the same images no prevention trains on). A detector
labels every image real or AI-made, and the next VAE trains on 10,000 images drawn from those judged real.

- **Detector**: a new image classifier with the same design as the evaluation classifier, but with 2 outputs (real,
  AI-made). It is trained from scratch every generation, always with the same settings (5 epochs, chosen in a pilot
  run), on 5,000 real images and 5,000 new VAE images. An image counts as real if the detector gives it a chance above
  50%. It is never used for evaluation.
- **Detector real images**: 5,000 real images (true proportions) are set aside once per seed, removed from the fresh
  pool and reused in every generation. They never enter the web or a training set.
- **Too few images judged real**: if fewer than 10,000 images are judged real, all of them are kept and the set is
  filled up with the images the detector rated most likely real. The number of such images and how many of them are
  AI-made are logged.
- **Random streams**: the detector and the filter have their own random streams, so every VAE seed is the same as
  with no prevention and generation 0 is identical to no prevention on the same computer (checked for seeds 0 and 1).

5 seeds, 20 generations, 10,000 images per generation, everything else as in the baselines above.

This run was made on a different computer (Apple M1, macOS) than the baselines (AMD Ryzen, WSL2). CPU training is only
reproducible bit for bit on the same computer, so generation 0 differs slightly from the stored baselines (median FID
71.7 here against 71.6, Trouser in seed 0 at 0.53 against 0.67). The comparison with the baselines is therefore across
seeds (medians and ranges), not seed by seed.

**Hypothesis**

- H4: in 2D the trained detector made clusters swing between gone and doubled, and the same may happen for whole
  classes here. Alternative: VAE images are blurry and easy to detect, so the detector removes almost all of them, the
  training sets are almost all real, and the condition behaves like fresh real data.

**Results**

Medians over 5 seeds, same definitions as above. "Log deviation": the median over generations 11 to 20 of how far
the share is from the true weight on a log scale (0 = exactly the true weight), median over seeds.

| Condition | Class | Half life | Extinction | Time extinct | Late share | Late share relative to generation 0 | Log deviation |
|---|---|---|---|---|---|---|---|
| No prevention | Trouser (1%) | 1 | 4 (never: 0 of 5) | 0.86 | 0.00 | 0.00 | 6.91 |
| No prevention | Bag (3%) | > 20 (4 of 5) | > 20 (5 of 5) | 0.00 | 1.63 | 1.01 | 0.76 |
| No prevention | Ankle boot (7%) | 14 | > 20 (4 of 5) | 0.06 | 0.35 | 0.23 | 1.33 |
| Fresh real data | Trouser (1%) | 5 | > 20 (5 of 5) | 0.00 | 0.73 | 0.84 | 0.28 |
| Fresh real data | Bag (3%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 1.59 | 1.01 | 0.44 |
| Fresh real data | Ankle boot (7%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 1.89 | 1.03 | 0.67 |
| Trained detector | Trouser (1%) | 10 | > 20 (5 of 5) | 0.00 | 0.78 | 1.28 | 0.24 |
| Trained detector | Bag (3%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 1.61 | 1.10 | 0.43 |
| Trained detector | Ankle boot (7%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 1.90 | 1.01 | 0.64 |

Generation 20 (medians over seeds):

| Condition | Trouser | Bag | Ankle boot | Typical combined | Off distribution | FID | Coverage | Density | Confidence |
|---|---|---|---|---|---|---|---|---|---|
| No prevention | 0.00 | 1.17 | 0.06 | 0.37 | 0.557 | 280.1 | 0.005 | 1.21 | 0.44 |
| Fresh real data | 0.84 | 1.64 | 1.96 | 0.72 | 0.095 | 66.4 | 0.512 | 1.32 | 0.75 |
| Trained detector | 0.71 | 1.47 | 1.76 | 0.69 | 0.104 | 69.2 | 0.486 | 1.26 | 0.75 |

Real images per seed (medians): the trained detector drew 200,000 fresh images for the web (the same as fresh real
data), of which 158,850 were repeats of pool images (fresh real data: 153,900; the 5,000 detector images make the pool
smaller). 196,974 real images went into training sets, none reused from generation 0. The detector used another 5,000
real images, the same ones in every generation.

**Does the detector remove rare real data? (key hypothesis)**

Over generations 1 to 20 and all seeds (100 detectors), median and lowest value:

| | Median | Lowest |
|---|---|---|
| Real images judged real | 0.990 | 0.893 |
| AI-made images judged AI-made | 0.994 | 0.852 |
| Real share of the next training set | 0.991 | 0.873 |
| Real Trouser images kept | 0.990 | 0.890 |
| Real Bag images kept | 0.960 | 0.837 |
| Real Ankle boot images kept | 0.991 | 0.907 |
| Real typical images kept (per class) | 0.978 to 0.999 | 0.824 |

- The detector keeps nearly all real images of every class. Bag is the class kept least often (0.960), but it is
  still above 0.95 in the median and close to the typical classes (Pullover 0.978).
- The fill-up rule was needed in 55 of 100 generations, for 13,960 images in total (median 42 per generation, at most
  1,070). Only 2,761 of these were AI-made, so it hardly changed the real share.
- The detector removes AI-made images of every class at about the same rate (median 0.980 for images labelled Trouser
  to 0.999 for Shirt and off distribution images). There is no class it lets through.
- There are no swings. The generation-to-generation change of the rare shares is the same size as with fresh real
  data (Trouser: median absolute change on a log scale 0.19 against 0.26), and no rare class went extinct in any
  seed. Trouser drops to 0.5 or less in 1 to 2 generations per seed (fresh real data: 2 to 4), with lowest values of
  0.31 to 0.49 (fresh real data: 0.28 to 0.45).

**Main findings**

- **H4: the alternative is supported, not the 2D swings.** VAE images are easy to tell apart from real images: the
  detector is right on 99% of both, so 99% of every training set is real and the condition behaves like fresh real
  data. Late shares (Trouser 0.78, Bag 1.61, Ankle boot 1.90) and the generation 20 FID (69.2) and coverage (0.486)
  are within the seed range of fresh real data (FID 63.4 to 75.7, coverage 0.478 to 0.526).
- **Unlike in 2D, the trained detector does not hurt.** In 2D a model point and a real point in the same place cannot
  be told apart, so the detector could only compare densities and removed whole regions. Here the model's images look
  different from real images (blurry), so the detector judges each image by how it looks, not by where it is.
- **The value of provenance filtering here is the real data it lets through**, as in Experiment 2 for the accurate
  simulated detectors. It needs 5,000 extra real images per seed and about 20 seconds per generation for the detector.

**Answer for SQ2 so far**

A trained detector protects rare classes on Fashion-MNIST as well as fresh real data does, because the VAE images are
easy to detect. It would not protect them better: like fresh real data, it keeps the classes where the first VAE put
them (Trouser about 0.7 to 0.8 of its true weight), not at the true weights.

**Runtime**

Apple M1 (8 cores, 8 GB RAM, macOS, CPU only), 2 runs in parallel with 4 threads each: a median of 6 minutes per
generation (VAE 358 s, detector 16 s, rest of the filter 4 s, evaluation 5 s), about 2 h 15 min per seed (1 h 26 min
for the seed that ran alone), peak memory 1.1 to 1.4 GB per run. The 5 seeds took 5.9 hours of wall time.

**Limitations and next steps**

- Different computer from the baselines (see above), so seed by seed comparisons are not possible.
- Half of the web is real and the VAE images are blurry, which makes detection easy. The 2D swings may come back with
  a less real web (lower r) or a sharper generative model whose images are harder to detect.
- The detector's 5,000 real images are reused every generation; a detector that sees new real images might differ.
- The planned papers (Kirchenbauer et al. 2023, Drayson et al. 2025, Wang et al. 2020) could not be checked against
  the text and are marked "to check" in `docs/fmnist_provenance_notes.md`.

**Figures** (`figures/fmnist/provenance/`)

- Figure A: share / true weight of each rare class and of the typical classes, trained detector against no prevention
  and fresh real data, with the perfect model reference.
- Figure B: survival, the share of seeds in which each rare class is not yet extinct.
- Figure C: detector accuracy and the share of real images kept per class.
- Figure D: real share of the next training set and the number of fill-up images.
- Figure E: FID and coverage over generations, with the noise floors.
- Figure F: 64 evaluation images at generations 0, 10 and 20 for every seed.
- Figure G: evaluation images labelled as each rare class at generations 0, 10 and 20 (seed 0).

**Other changes to the planning doc**

| Section of the doc | Was | Now | Why |
|---|---|---|---|
| Experiment 7, status | Stage 0 and stage 1 done on 12 Nov 2026. Next step: stage 2 (the strategies). | Provenance filtering with a trained detector done on 13 Nov 2026 (5 seeds, 20 generations); results in this section | First strategy run. |
| Experiment 7, hypotheses | H4 (trained detector: 2D-like swings, or behaves like fresh real data) not yet tested | H4 tested: the second outcome is supported | First strategy run. |
| Experiment 7, random streams | Keys 0, 1, 2, 3, 12 | Added key 4 (detector: its real images, seeds and VAE images) and key 5 (filter) | So the strategy never changes the loop stream and generation 0 stays identical to no prevention. |

#### Update 15 Nov 2026, Experiment 7: quality filtering with a classifier confidence score

**What was done**

The second strategy on the Fashion-MNIST testbed is the image version of Experiment 4's quality filter (condition
`quality_conf_keep0.5`). Each generation the current VAE makes 20,000 candidate images: the 10,000 that no prevention
would train on and 10,000 more. A scorer gives each candidate a quality score, and the next VAE trains on the 10,000
candidates with the highest scores (keep 50%). No real data is added: the only real images are the 10,000 of
generation 0.

- **Score**: the highest class probability of a scorer classifier, that is, how sure it is that the image belongs to
  one class. Unlike the 2D likelihood score, this score does not depend on how common a class is, only on how clearly
  an image looks like one class.
- **Scorer**: a classifier with the same design and settings as the evaluation classifier, trained on the same 60,000
  balanced real training images, but with its own random seed. It is never the evaluation classifier. It is trained
  once per seed before generation 1 and then stays fixed. Test accuracy 0.912 to 0.915 (evaluation classifier: 0.918);
  per class from 0.71 to 0.74 (Shirt) up to 0.97 to 0.99 (Trouser, Sandal, Bag).
- **Random streams**: the scorer and the extra candidates have their own random streams (keys 6 and 8), so every VAE
  seed is the same as with no prevention. Generation 0 is identical to the provenance run on the same computer in all 5
  seeds (for example FID 71.7 in seed 0).

5 seeds, 20 generations, 10,000 images per generation, everything else as in the baselines above. Same computer as the
provenance run (Apple M1), so the comparison with the baselines is again across seeds, not seed by seed.

**Hypothesis**

- H3 of the planning doc (quality filtering part): quality filtering removes the rare classes first, as in 2D, now with
  a classifier score. Alternative: a confidence score does not punish a class for being rare but for being drawn
  badly, so Trouser (a very distinct shape) survives and the look-alike classes Shirt, Pullover and Coat are removed
  first.

**How independent is the scorer from the evaluation?** On the 10,000 generation 0 VAE images of each seed, the
scorer's confidence and the evaluation classifier's confidence correlate at 0.74 to 0.78 (rank correlation 0.79 to
0.82), and the two agree on the class of 80% to 82% of the images. The candidates the scorer kept had a mean
evaluation classifier confidence of 0.88 to 0.90, the dropped ones 0.59 to 0.62. So the two are close relatives, as
expected from the shared design and data.

**Which classes does the filter keep? (generation 1)**

Share of each class's candidates that the filter kept when building generation 1's training set (classes by the
evaluation classifier, median over seeds; 0.5 = no preference):

| Class | Kept | Mean score |
|---|---|---|
| Sneaker | 0.86 | 0.93 |
| Sandal | 0.85 | 0.91 |
| Trouser (rare, 1%) | 0.75 | 0.88 |
| Dress | 0.69 | 0.84 |
| Ankle boot (rare, 7%) | 0.67 | 0.85 |
| T-shirt/top | 0.58 | 0.80 |
| Bag (rare, 3%) | 0.55 | 0.78 |
| Pullover | 0.41 | 0.73 |
| Coat | 0.34 | 0.70 |
| Shirt | 0.18 | 0.64 |
| Off distribution | 0.05 | 0.52 |

- Trouser is among the three most kept classes in 4 of 5 seeds; Shirt is the least kept class in every seed, and
  Coat is second least in 4 of 5. This is the pattern of the alternative hypothesis, not of H3.
- The filter does not remove any class at generation 1, unlike in 2D, where the same keep rate removed all three rare
  clusters at generation 1 (kept 0.000).

**Results**

Medians over 5 seeds, same definitions as above.

| Condition | Class | Half life | Extinction | Time extinct | Late share | Late share relative to generation 0 | Log deviation |
|---|---|---|---|---|---|---|---|
| No prevention | Trouser (1%) | 1 | 4 (never: 0 of 5) | 0.86 | 0.00 | 0.00 | 6.91 |
| No prevention | Bag (3%) | > 20 (4 of 5) | > 20 (5 of 5) | 0.00 | 1.63 | 1.01 | 0.76 |
| No prevention | Ankle boot (7%) | 14 | > 20 (4 of 5) | 0.06 | 0.35 | 0.23 | 1.33 |
| Fresh real data | Trouser (1%) | 5 | > 20 (5 of 5) | 0.00 | 0.73 | 0.84 | 0.28 |
| Fresh real data | Bag (3%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 1.59 | 1.01 | 0.44 |
| Fresh real data | Ankle boot (7%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 1.89 | 1.03 | 0.67 |
| Quality filter | Trouser (1%) | 1 | 3 (never: 0 of 5) | 0.88 | 0.00 | 0.00 | 6.91 |
| Quality filter | Bag (3%) | 6 | 7 (never: 0 of 5) | 0.71 | 0.00 | 0.00 | 6.91 |
| Quality filter | Ankle boot (7%) | > 20 (4 of 5) | > 20 (4 of 5) | 0.14 | 14.29 | 7.90 | 2.66 |

Generation 20 (medians over seeds):

| Condition | Trouser | Bag | Ankle boot | Typical combined | Off distribution | FID | Coverage | Density | Confidence |
|---|---|---|---|---|---|---|---|---|---|
| No prevention | 0.00 | 1.17 | 0.06 | 0.37 | 0.557 | 280.1 | 0.005 | 1.21 | 0.44 |
| Fresh real data | 0.84 | 1.64 | 1.96 | 0.72 | 0.095 | 66.4 | 0.512 | 1.32 | 0.75 |
| Quality filter | 0.00 | 0.00 | 14.29 | 0.00 | 0.000 | 521.4 | 0.001 | 0.46 | 1.00 |

An Ankle boot share of 14.29 times its true weight means that every image is an Ankle boot.

- **Every seed collapses to a single class.** In seeds 0 to 3 the VAE draws only Ankle boots from generation 10 to 12
  on; in seed 4 it draws only Sneakers from generation 7 on (there, Ankle boot went extinct at generation 7). By
  generation 10, 9 of the 10 classes are extinct in 4 of 5 seeds. The sample grids show the same boot (or sneaker)
  repeated, with almost no variation.
- **The rare classes die as fast or faster than with no prevention.** Trouser is extinct at generation 3 (median; no
  prevention: 4). Bag is extinct in every seed by generation 8 (median 7), while it never went extinct with no
  prevention. Ankle boot "survives" in 4 of 5 seeds only because it becomes the whole distribution.
- **Why Trouser dies although the filter favours it**: the VAE makes few Trouser images (0.6% of the generation 0
  candidates), and keeping 75% of them only lifts its training share to 0.8%. That is too small to stop the loss in
  the VAE that also kills Trouser with no prevention. Meanwhile the shoe classes, which get the highest scores, grow
  every generation (Ankle boot share 0.13, 0.18, 0.22, 0.25, 0.30 in generations 0 to 4) and crowd everything else out.
- **The filter runs out of choice.** The score threshold (the 10,000th highest score) rises from 0.79 to 0.84 at
  generation 1 to 0.999 by generation 6 to 9. From then on nearly every candidate gets a score close to 1, kept and
  dropped candidates look the same, and the model stays locked on its one class.
- **Real images used**: 10,000 per seed (generation 0 only), no new real images. The scorer also used the 60,000
  official training images, the same data as the evaluation classifier.

**Limitation: the evaluation also uses classifier confidence and features**

The off distribution share and the mean confidence come from the evaluation classifier's confidence, and FID,
coverage and density from its features. Selecting images a very similar classifier is confident about pushes these
metrics up directly. Here this is plain to see: at generation 20 the mean confidence is 1.00 and the off distribution
share 0.000, both "perfect", while the model draws a single image. Over the first 5 generations confidence rose from
0.75 to 0.90 and the off distribution share fell from 0.106 to 0.031, while FID rose from 71.7 to 165.4, about the same
as with no prevention. FID and coverage still catch the collapse because they compare with the real test set, but the
confidence-based metrics should not be read on their own for this strategy. The image grids (Figures F and G) and the
class shares are the main evidence.

**Main findings**

- **H3 (quality filtering part): not supported in the way it was stated, but the outcome for the rare classes is the
  same or worse.** The confidence filter does not target rare classes: at generation 1 it favours Trouser (kept 0.75)
  and punishes the look-alike classes Shirt (0.18), Coat (0.34) and Pullover (0.41), as in the alternative. But
  repeated selection still removes Trouser and Bag, faster than no prevention, and then every class but one.
- **The 2D damage came partly from the score and partly from selection itself.** With a likelihood score (2D) the rare
  clusters were removed at once, at generation 1. With a confidence score they are not targeted at first, but keeping
  only the most confident half every generation still narrows the model until one class is left, in 7 to 12
  generations.
- **Quality filtering on its own is the worst condition so far on this testbed**: generation 20 FID 521.4 (no
  prevention 280.1) and coverage 0.001 (no prevention 0.005).

**Answer for SQ2 so far**

Quality filtering with a confidence score, without real data, does not protect rare classes on Fashion-MNIST. It does
not remove them on purpose, but it lets the most confidently drawn class take over, so rare classes are lost as fast
as or faster than with no prevention, and the whole distribution collapses to one class. Provenance filtering (which
lets real data in) protects them; quality filtering alone does not.

**Runtime**

Apple M1 (8 cores, 8 GB RAM, macOS, CPU only), 2 runs in parallel with 4 threads each: a median of 6 minutes per
generation (VAE 358 s, extra candidates under 1 s, scoring 2 s, evaluation 5 s) plus 5 minutes once per seed for the
scorer, about 2 h 10 min per seed from the medians (1 h 27 min for the seed that ran alone). Peak memory 1.3 to 1.4 GB
per run. Seeds 2 and 3 took 2 h 58 min; seeds 0 and 1 were paused for about 2 days while the Mac was asleep with the
lid closed, so the total wall time (55 hours) does not reflect the cost.

**Limitations and next steps**

- Different computer from the baselines (see the provenance section), so seed by seed comparisons are not possible.
- The evaluation's confidence-based metrics favour this strategy by construction (see above).
- Only keep 50% was run. A milder filter (keep 90%), a filter that keeps the top images within each predicted class,
  or quality filtering combined with fresh real data (as in Experiment 4) are the obvious next conditions.
- Why Ankle boot wins in 4 seeds and Sneaker in 1, although Sneaker and Sandal got higher scores at generation 1, is
  not explained by these metrics.
- The planned papers (Alemohammad et al. 2024, Ferbach et al. 2024, Qiao et al. 2026) could not be checked against the
  text and are marked "to check" in `docs/fmnist_quality_notes.md`.

**Figures** (`figures/fmnist/quality/`)

- Figure A: share / true weight of each rare class and of the typical classes, quality filter against no prevention and
  fresh real data, with the perfect model reference.
- Figure B: survival, the share of seeds in which each rare class is not yet extinct.
- Figure C: share of each class's candidates kept, at generation 1 and over generations.
- Figure D: mean score of the kept and the dropped candidates and the score threshold.
- Figure E: FID and coverage over generations, with the noise floors.
- Figure F: 64 evaluation images at generations 0, 10 and 20 for every seed.
- Figure G: evaluation images labelled as each rare class at generations 0, 10 and 20 (seed 0).

**Other changes to the planning doc**

| Section of the doc | Was | Now | Why |
|---|---|---|---|
| Experiment 7, status | Provenance filtering done on 13 Nov 2026 | Quality filtering with a confidence score (keep 50%) also done on 15 Nov 2026 (5 seeds, 20 generations); results in this section | Second strategy run. |
| Experiment 7, hypotheses | H3 (quality filtering part) not yet tested on images | H3 tested: rare classes are not targeted first, but they are still lost and the model collapses to one class | Second strategy run. |
| Experiment 7, random streams | Keys 0 to 5 and 12 | Added key 6 (scorer seed) and key 8 (extra candidates), as in the 2D layout | So the strategy never changes the loop stream and generation 0 stays identical to no prevention. |
#### Update 16 Nov 2026, Experiment 7: retrieval anchoring

**What was done**

The third strategy on the Fashion-MNIST testbed is the image version of Experiment 6's retrieval anchoring (condition
`retrieval_uniform_m10000_frac0.25_s0.5`), run together with its fair baseline, direct reuse of the same real images
(condition `real_reuse_injection0.25`).

- **Bank**: the 10,000 real images of generation 0 of each seed, fixed for the whole run. No new real images are used
  after generation 0.
- **Retrieval anchoring**: each generation, the next VAE trains on 7,500 images from the current VAE plus 2,500
  "anchored" images. For an anchored image, a bank image is picked at random (uniformly, with replacement), passed
  through the current VAE's encoder, its latent code is moved by a little noise (s = 0.5 times the encoder's standard
  deviation) and the decoder turns it back into an image. So an anchored image is the current VAE's reconstruction of
  a real image.
- **Direct reuse**: each generation, the next VAE trains on 7,500 images from the current VAE plus 2,500 bank images
  used as they are (a new random subset each generation). Same real images, same share, but without passing through the
  VAE. This answers whether anchoring adds anything over simply reusing the real images.
- **Real images used**: both conditions count the 2,500 bank images of each generation as reused real images, 50,000
  over 20 generations, and no new real images.
- **Random streams**: both conditions draw only from their own retrieval stream (key 11), so every VAE seed is the
  same as with no prevention. Generation 0 is identical to the provenance and quality runs on the same computer in all
  5 seeds (for example FID 71.7 in seed 0). The 2D bank key 10 is not needed because the bank is the whole
  generation 0 set.

5 seeds, 20 generations, 10,000 images per generation, everything else as in the baselines above. Same computer as the
provenance and quality runs (Apple M1).

**What differs from Experiment 6 (2D)**

| | Experiment 6 (2D) | Experiment 7 (Fashion-MNIST) |
|---|---|---|
| Anchored sample | Real point plus Gaussian noise shaped by the current model, still a real point of its cluster | Reconstruction of a real image by the current VAE, with its blur, and possibly of another class |
| Bank | 100, 500 or all 1,000 original points | All 10,000 generation 0 images |
| Noise s | 0 or 0.5 | 0.5 |
| Retrieval | Uniform or query | Uniform only |
| Seeds, generations | 20 seeds, 100 generations | 5 seeds, 20 generations |

In 2D, for the 1% cluster, uniform anchoring from all 1,000 points (s = 0) gave a late share of 0.93 and direct reuse
0.91, with no difference beyond seed noise; the main 2D condition (bank of 500, s = 0.5) gave 0.83.

**Hypothesis**

- H3 of the planning doc (retrieval anchoring part): uniform retrieval anchoring keeps the rare classes, as in 2D.
  Alternative: the decoder degrades, so anchored rare images come out blurred or as another class, and the benefit
  shrinks compared with direct reuse.
- To tell them apart, every generation logs the anchor fidelity: of the retrieved bank images of a rare class, the
  share whose anchored image the evaluation classifier still labels as that class.

**Anchor fidelity: do anchored images keep their class?**

Median over seeds:

| Class | Generation 1 | Generation 5 | Generation 10 | Generation 20 |
|---|---|---|---|---|
| Trouser (1%) | 0.90 | 0.85 | 0.10 | 0.00 |
| Bag (3%) | 0.92 | 0.73 | 0.78 | 0.39 |
| Ankle boot (7%) | 0.98 | 0.99 | 0.98 | 0.97 |

- **Trouser**: the anchored images stop being trousers. Fidelity falls below 0.5 at generation 7 to 9 and is 0.00 in
  every seed by generation 20. Real trousers are still retrieved at their true rate (about 1% of the retrieved images
  in every generation), but the share of anchored images labelled Trouser falls from 0.0088 at generation 1 to 0.0008
  at generation 10 and 0 at generation 20. In the pair grids (Figure G) the anchored trousers turn into blurred dark
  columns without the gap between the legs.
- **Bag**: fidelity drifts down to 0.39 by generation 20, and the anchored bags become dark blurred blocks.
- **Ankle boot**: fidelity stays at 0.97 to 0.99. In addition, the anchored images contain about twice as many images
  labelled Ankle boot as were retrieved (0.12 at generation 1 and 0.16 at generation 20, against 0.07 retrieved):
  other shoes are reconstructed as boots.
- The share of anchored images the classifier marks as off distribution rises from 0.030 at generation 1 to 0.065 at
  generation 20.

**Results**

Medians over 5 seeds, same definitions as above.

| Condition | Class | Half life | Extinction | Time extinct | Late share | Late share relative to generation 0 | Log deviation |
|---|---|---|---|---|---|---|---|
| No prevention | Trouser (1%) | 1 | 4 (never: 0 of 5) | 0.86 | 0.00 | 0.00 | 6.91 |
| No prevention | Bag (3%) | > 20 (4 of 5) | > 20 (5 of 5) | 0.00 | 1.63 | 1.01 | 0.76 |
| No prevention | Ankle boot (7%) | 14 | > 20 (4 of 5) | 0.06 | 0.35 | 0.23 | 1.33 |
| Fresh real data | Trouser (1%) | 5 | > 20 (5 of 5) | 0.00 | 0.73 | 0.84 | 0.28 |
| Fresh real data | Bag (3%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 1.59 | 1.01 | 0.44 |
| Fresh real data | Ankle boot (7%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 1.89 | 1.03 | 0.67 |
| Retrieval anchoring | Trouser (1%) | 2 | 8 (never: 0 of 5) | 0.65 | 0.00 | 0.00 | 6.91 |
| Retrieval anchoring | Bag (3%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 0.97 | 0.59 | 0.27 |
| Retrieval anchoring | Ankle boot (7%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 2.01 | 1.09 | 0.71 |
| Direct reuse | Trouser (1%) | 1 | > 20 (5 of 5) | 0.00 | 0.50 | 0.69 | 0.68 |
| Direct reuse | Bag (3%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 1.56 | 1.13 | 0.49 |
| Direct reuse | Ankle boot (7%) | > 20 (5 of 5) | > 20 (5 of 5) | 0.00 | 2.00 | 1.13 | 0.67 |

Generation 20 (medians over seeds):

| Condition | Trouser | Bag | Ankle boot | Typical combined | Off distribution | FID | Coverage | Density | Confidence |
|---|---|---|---|---|---|---|---|---|---|
| No prevention | 0.00 | 1.17 | 0.06 | 0.37 | 0.557 | 280.1 | 0.005 | 1.21 | 0.44 |
| Fresh real data | 0.84 | 1.64 | 1.96 | 0.72 | 0.095 | 66.4 | 0.512 | 1.32 | 0.75 |
| Retrieval anchoring | 0.00 | 0.81 | 2.09 | 0.62 | 0.212 | 146.1 | 0.091 | 1.01 | 0.65 |
| Direct reuse | 0.43 | 1.64 | 1.87 | 0.64 | 0.177 | 114.0 | 0.257 | 1.13 | 0.68 |

**Anchoring against direct reuse** (late share per seed, generations 11 to 20, paired by seed, Wilcoxon signed-rank
test):

| Class | Anchoring | Direct reuse | Seeds where reuse is higher | p |
|---|---|---|---|---|
| Trouser (1%) | 0.001 | 0.498 | 5 of 5 | 0.0625 |
| Bag (3%) | 0.972 | 1.559 | 4 of 5 | 0.1250 |
| Ankle boot (7%) | 2.006 | 1.999 | 2 of 5 | 1.0000 |

With 5 seeds the smallest possible p value is 0.0625, so the test cannot reach p < 0.05. For Trouser the direction is
as clear as 5 seeds allow: in every seed the late share under anchoring is 0.002 or less and under reuse 0.33 or more.

- **Anchoring delays Trouser's extinction but does not prevent it.** Trouser is extinct at generation 6 to 9 (median 8),
  against 4 with no prevention, and stays extinct to generation 20 in every seed. With direct reuse it never goes
  extinct in any seed, and its share settles at about half its true weight (late share 0.50; fresh real data 0.73).
- **Trouser dies when its anchored images stop being trousers.** The training set's Trouser share under anchoring falls
  from 0.006 at generation 1 to 0.0002 at generation 10 and 0 at generation 20, while under reuse it stays at about
  0.006. The anchored images still come from real trousers; the current VAE simply cannot reconstruct them any more
  once it has nearly lost the class, and then the class cannot come back.
- **Bag survives under both, but lower under anchoring** (late share 0.97 against 1.56), in line with its falling
  fidelity.
- **Ankle boot is the same under both** (about 2 times its true weight, as with fresh real data).
- **Image quality is worse under anchoring**: generation 20 FID 146.1 against 114.0 with reuse, coverage 0.091 against
  0.257. Both are far better than no prevention (FID 280.1, coverage 0.005) and far worse than fresh real data
  (FID 66.4, coverage 0.512). Under anchoring coverage keeps falling to generation 20, while under reuse it levels off
  at about 0.26 from generation 8 on.

**Main findings**

- **H3 (retrieval anchoring part): not supported.** Uniform anchoring does not keep the rarest class: Trouser goes
  extinct in every seed by generation 9. The alternative holds: the anchored images pass through a decoder that is
  itself losing the rare classes, so they lose their class (Trouser fidelity 0.90 at generation 1, 0.00 at
  generation 20), and the benefit shrinks.
- **Anchoring loses to direct reuse.** With the same real images and the same share, reuse keeps Trouser in every seed,
  keeps Bag closer to fresh real data, and gives a better FID and coverage. In 2D the two were the same, because a 2D
  anchored point is still a real point plus noise; on images the anchored image is only as good as the current model's
  reconstruction.
- **Anchoring is still better than no prevention**: Trouser lives about twice as long (extinct at generation 8 against
  4), Ankle boot no longer fades, and FID at generation 20 is about half.

**Answer for SQ2 so far**

On Fashion-MNIST, real data protects rare classes only when it enters the training set as it is. Provenance
filtering (which keeps real images) and direct reuse of generation 0 images both keep all three rare classes; direct
reuse does so with no new real images at all. Retrieval anchoring, which passes the same real images through the
current model before training, and quality filtering, which uses no real data, both lose Trouser. Passing real data
through the model that is collapsing takes away most of its protective effect.

**Runtime**

Apple M1 (8 cores, 8 GB RAM, macOS, CPU only), 2 runs in parallel with 4 threads each. Median per generation: VAE
370 s (reuse 356 s), encoding and decoding the 2,500 anchored images 1 s, evaluation 6 s. About 2 h 18 min to 2 h 24 min
per seed for anchoring and 2 h 9 min to 2 h 18 min for reuse; the fifth seed of each condition ran alone and took
1 h 23 min. Peak memory 1.2 to 1.5 GB per run. Both conditions together took 11 h 55 min of wall time.

**Limitations and next steps**

- 5 seeds give the Wilcoxon test little power (see above); the Trouser result rests on the direction being the same
  in all 5 seeds.
- Fidelity and the class shares of anchored and training images come from the evaluation classifier, which is trained
  on real images and may label blurry reconstructions less reliably. The pair grids (Figure G) agree with it.
- Different computer from the baselines (see the provenance section), so seed by seed comparisons with no prevention
  and fresh real data are not possible; anchoring and reuse ran on the same computer and are compared seed by seed.
- Only one setting was run (uniform, 25%, s = 0.5). s = 0 (the decoded mean, as in the best 2D condition), a larger
  anchored share, or anchoring with a fixed generation 0 VAE instead of the current one would show how much of the loss
  comes from the decoder.
- The planned papers (Lewis et al. 2020, Blattmann et al. 2022, Gillman et al. 2024) could not be checked against the
  text and are marked "to check" in `docs/fmnist_retrieval_notes.md`.

**Figures** (`figures/fmnist/retrieval/`)

- Figure A: share / true weight of each rare class and of the typical classes, anchoring and direct reuse against no
  prevention and fresh real data, with the perfect model reference.
- Figure B: survival, the share of seeds in which each rare class is not yet extinct.
- Figure C: anchor fidelity of each rare class over generations.
- Figure D: rare class shares among the retrieved, the anchored and the training images (anchoring and reuse).
- Figure E: FID and coverage over generations, with the noise floors.
- Figure F: 64 evaluation images at generations 0, 10 and 20 for every seed (anchoring; reuse in a second file).
- Figure G: bank images above their anchored images for each rare class at generations 1, 10 and 20 (seed 0).
- Figure H: evaluation images labelled as each rare class at generations 0, 10 and 20 (seed 0), anchoring and reuse.

**Other changes to the planning doc**

| Section of the doc | Was | Now | Why |
|---|---|---|---|
| Experiment 7, status | Provenance and quality filtering done | Retrieval anchoring and direct reuse also done on 16 Nov 2026 (5 seeds, 20 generations); results in this section | Third strategy run. |
| Experiment 7, hypotheses | H3 (retrieval anchoring part) not yet tested on images | H3 tested: not supported; anchoring delays but does not prevent Trouser's extinction and loses to direct reuse | Third strategy run. |
| Experiment 7, random streams | Keys 0 to 6, 8 and 12 | Added key 11 (retrieval), as in the 2D layout; key 10 (bank) not needed | So the strategy never changes the loop stream and generation 0 stays identical to no prevention. |

---

### Update 22 Oct 2026 — Experiment 6: retrieval anchoring (RAG-style memory bank)

**Status**

Done on the 2D testbed: 8 retrieval conditions and 5 baselines, 20 seeds each, 100 generations. Not yet run on MNIST.
(Experiment 5 was run afterwards, on 27 Oct 2026; its section follows this one.)

**Goal**

Retrieval-augmented generation (RAG) systems keep a database of real documents and pull from it while generating. We
tested the same idea against model collapse: keep a fixed "memory bank" of real points saved once at the start, and
in every generation build part of the training data around points retrieved from the bank. No new real data is
collected after the first generation. Hypotheses:

- H1: picking bank points uniformly at random preserves rare clusters, because the bank has the true proportions.
- H2: retrieving the bank point nearest to a model sample ("query" retrieval) does not bring back a cluster the model
  has already forgotten, because the model no longer produces samples near it.
- H3: anchoring on a reused bank works about as well as reusing the same real points directly, and worse than adding
  fresh real data at the same share, especially for the 1% cluster when the bank is small.

**New symbols and terms**

- **RAG** (retrieval-augmented generation): a model that looks things up in a fixed database while generating. Here
  the "database" is the memory bank.
- **m** (bank size): how many of the original 1,000 real training points are kept in the bank (500 or 100). Needed to
  test whether a small bank still contains the rare clusters.
- **frac** (anchored fraction): the share of each generation's 1,000 training points that is built from bank points
  (10%, 25% or 100%); the rest are ordinary samples from the current model. Needed to compare with real-data injection
  at the same share.
- **s** (noise scale): every anchored point gets random noise added, of size s times the spread of the nearby model
  cluster (s = 0.5, or s = 0 for exact copies of bank points). Needed so the model is not trained on the same few
  points over and over; s = 0 tests whether the noise matters.
- **alpha** (pull towards the bank, query retrieval only): an anchored point lies a share alpha of the way from the
  model sample to its nearest bank point (alpha = 1: the bank point itself; alpha = 0.5: halfway). Needed to separate
  "which bank point is retrieved" from "how strongly the sample is replaced by it".
- **Sigma_k** (covariance of model component k): the shape and size of the current model's cluster k, the one the bank
  point belongs to according to the model. The noise is drawn with this shape, so it follows the cluster's spread.
- **Uniform vs query retrieval**: uniform picks bank points at random, each equally likely; query generates a model
  sample and retrieves the bank point closest to it.
- **Over-representation**: a cluster's share / true weight above 1 means the model produces it *more* often than
  reality does. This is a distortion, not better preservation: the target is 1.0. Figures B and C shade values above
  1.5.
- **Log deviation**: the median, over generations 51–100, of |log(share / true weight)|, then the median over seeds.
  It measures the distance from the true weight in either direction: 0 = exact, 0.69 = half or double the true
  weight, 6.91 = absent (a share of 0 is counted as 1/1000 of the true weight). Needed because the late share alone
  rewards over-representation.

**How the experiment was run**

Same testbed and settings as Experiments 1–4: 6 clusters (39/30/20/7/3/1%, rare = 7/3/1%), a 6-component Gaussian
mixture refitted every generation with 50 random starts, 1,000 training points per generation, 100 generations,
20 seeds, 3-std counting rule. The bank is drawn once per seed from the original training points and never changes;
the m = 100 bank is part of the m = 500 bank. Every random draw of the retrieval (which bank points, query samples,
noise) has its own random stream, so the model's own random numbers are the same as with no prevention.

Conditions: uniform with m = 500, frac 25% and s 0.5 (main condition); the same with frac 10%, with m = 100, and with
s = 0; uniform with m = 1,000 (the whole original training set) and s = 0; query with frac 100% and alpha 0.5 or 1,
and with frac 25% and alpha 0.5. Baselines: reusing the original real points directly (25% of each training set drawn
from the 1,000 original points, or only from the same 500 bank points as the uniform m = 500 conditions), 25% fresh
real data each generation, no prevention and fresh real data only. No prevention and fresh real data are the Experiment 4 runs, which a rerun of
two seeds reproduced exactly; 25% fresh real data was rerun, because the Experiment 3 run was made on another computer.

Real data used counts only new real points (never seen in the first generation). Retrieval and reuse use none; the
reused points are counted separately (the bank, or all 1,000 original points for direct reuse).

**Results**

"Late share": share / true weight averaged over generations 51–100 (1.0 = as common as in reality, above 1 =
over-represented), median over seeds. "Log deviation": see above (0 = exact). "Time extinct": share of generations in
which the cluster is below 0.1% of samples. Fresh real data reaches
log-likelihood −3.53, coverage 0.97, distance 0.64.

| Condition | 1%: late share | 1%: log deviation | 1%: time extinct | 1%: never extinct (of 20) | 3%: late share | 3%: log deviation | New real data | Reused real points | Final Wasserstein-2 | Final log-likelihood | Final coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No prevention | 0.00 | 6.91 | 66% | 3 | 0.01 | 6.91 | 0 | 0 | 3.03 | −3.63 | 0.51 |
| Uniform, m 500, 25%, s 0.5 | 0.83 | 0.50 | 12% | 6 | 0.97 | 0.23 | 0 | 500 | 1.06 | −3.83 | 0.95 |
| Uniform, m 500, 10%, s 0.5 | 0.56 | 0.90 | 23% | 3 | 0.83 | 0.43 | 0 | 500 | 1.10 | −3.91 | 0.93 |
| Uniform, m 100, 25%, s 0.5 | 0.78 | 0.60 | 30% | 8 | 0.84 | 0.41 | 0 | 100 | 1.44 | −3.74 | 0.89 |
| Uniform, m 500, 25%, s 0 | 0.88 | 0.55 | 13% | 8 | 0.94 | 0.25 | 0 | 500 | 1.05 | −3.52 | 0.95 |
| Uniform, m 1,000, 25%, s 0 | 0.92 | 0.40 | 5% | 5 | 0.94 | 0.26 | 0 | 1,000 | 0.99 | −3.53 | 0.95 |
| Query, m 500, 100%, alpha 0.5 | 12.14 (over-represented) | 2.48 | 1% | 15 | 3.54 (over-represented) | 1.25 | 0 | 500 | 3.06 | −6.54 | 0.63 |
| Query, m 500, 100%, alpha 1 | 2.79 (over-represented) | 1.80 | 20% | 6 | 2.11 (over-represented) | 1.06 | 0 | 500 | 2.69 | −4.94 | 0.78 |
| Query, m 500, 25%, alpha 0.5 | 0.76 | 1.09 | 17% | 5 | 0.55 | 0.94 | 0 | 500 | 2.85 | −5.72 | 0.71 |
| Reuse real points 25% (all 1,000) | 1.02 | 0.39 | 4% | 6 | 0.96 | 0.22 | 0 | 1,000 | 0.89 | −3.49 | 0.96 |
| Reuse bank points 25% (the 500 of the bank) | 0.95 | 0.45 | 12% | 9 | 0.87 | 0.26 | 0 | 500 | 1.08 | −3.50 | 0.95 |
| Fresh real 25% | 1.01 | 0.34 | 3% | 2 | 0.98 | 0.20 | 25,000 | 0 | 0.87 | −3.53 | 0.96 |
| Fresh real every generation | 0.98 | 0.22 | 0% | 15 | 0.98 | 0.12 | 100,000 | 0 | 0.81 | −3.52 | 0.97 |

"Never extinct" is a weak measure here: with real data the 1% cluster often drops out for a generation and comes
back, so time extinct is the better comparison.

Fair comparison: anchoring and direct reuse with the same pool of real points (25% of each training set; uniform
anchoring here without noise, s = 0, except the main condition):

| Condition | Pool of real points | 1%: late share | 1%: time extinct | 3%: late share | 3%: time extinct | Final Wasserstein-2 | Final coverage |
|---|---|---|---|---|---|---|---|
| Uniform anchoring, s 0.5 (main condition) | 500 (bank) | 0.83 | 12% | 0.97 | 0% | 1.06 | 0.95 |
| Uniform anchoring, s 0 | 500 (bank) | 0.88 | 13% | 0.94 | 0% | 1.05 | 0.95 |
| Direct reuse | 500 (same bank) | 0.95 | 12% | 0.87 | 0% | 1.08 | 0.95 |
| Uniform anchoring, s 0 | 1,000 (all) | 0.92 | 5% | 0.94 | 0% | 0.99 | 0.95 |
| Direct reuse | 1,000 (all) | 1.02 | 4% | 0.96 | 0% | 0.89 | 0.96 |

With the same pool, anchoring and direct reuse do not differ beyond seed-to-seed noise (paired over the 20 seeds, no
difference in late share, time extinct or log deviation is significant). The pool size matters: going from 500 to
1,000 points lowers the 1% cluster's log deviation for both (0.55 → 0.40 for anchoring, 0.45 → 0.39 for reuse; paired
test p = 0.03 for each). The 3% cluster's late share looks lower for reuse of the 500 bank points (0.87) than for the
main uniform condition (0.97), but seed by seed the difference is small (median −0.01, reuse lower in 12 of 20 seeds)
and not significant (paired Wilcoxon test, p = 0.55).

Points of each rare cluster in the bank (per seed): m = 500: 2–10 points of the 1% cluster (median 4.5), 5–22 of the
3% cluster, 26–39 of the 7% cluster. m = 100: 0–3 points of the 1% cluster (none in 6 of 20 seeds), 0–8 of the 3%
cluster (none in 2 seeds).

What happens after the model loses the 1% cluster (generations in which it had less than 0.1% of the model's samples):

| Condition | Next training set contains a 1% bank point | Cluster back within 5 generations |
|---|---|---|
| Uniform, m 500, 25% | 78% | 86% |
| Uniform, m 500, 10% | 50% | 59% |
| Uniform, m 100, 25% | 4% | 5% |
| Query, m 500, 100%, alpha 1 | 38% | 45% |
| Query, m 500, 25%, alpha 0.5 | 12% | 50% |
| Reuse real points 25% | – | 77% |
| Fresh real 25% | – | 100% |

**Main findings**

- Uniform retrieval preserves rare data (H1 supported, with a caveat). With a bank of 500 and 25% anchoring, the 1%
  cluster keeps 0.83 of its weight (log deviation 0.50) and is absent 12% of the time (no prevention: 0.00 and 66%),
  and the 3% cluster is never lost. All of this without any new real data. At 10% anchoring the 1% cluster is weaker
  (0.56, absent 23%).
- Bank size matters through the bank's contents: with 100 points, 6 of 20 banks contain no 1% point at all. In those
  seeds the 1% cluster is absent 96% of the time and almost never comes back; in the other 14 seeds it is preserved
  (late share 0.96). A bank can only protect rare data that it contains. A bank of all 1,000 points is better than 500
  (1% cluster absent 5% instead of 13%).
- Query retrieval does not reliably revive forgotten clusters (H2 supported for revival): after the model loses the 1%
  cluster, only 12–38% of the next training sets contain a 1% bank point, against 78% with uniform retrieval. With
  100% query retrieval the rare clusters are instead strongly over-represented: the 1% cluster at 2.8–12 times its
  true weight and the 3% cluster at 2.1–3.5 times (log deviation 1.1–2.5, worse than any uniform condition). The reason
  is that isolated rare bank points are the nearest neighbour of many stray model samples. This is a distortion, not
  better preservation, and it comes with poor sample quality (log-likelihood −4.9 to −6.5, coverage 0.63–0.78,
  distance 2.7–3.1, as bad as no prevention).
- Anchoring works as well as reusing the same real points directly (H3, first part, supported once the pool is the
  same). The first comparison (bank of 500 vs reuse of all 1,000 points: 1% cluster 0.83 vs 1.02, absent 12% vs 4%)
  mixed two things; with the same 500 points the two are equal within noise, and with all 1,000 points as well (see
  the fair comparison above). The noise added to anchored points (s = 0.5 vs 0) makes no measurable difference for
  rare data; without noise the log-likelihood equals that of real data (−3.52).
- Fresh real data at 25% is better for the 1% cluster than anchoring on a bank of 500 (late share 1.01, log deviation
  0.34, absent 3%; distance 0.87), but costs 25,000 new real points (H3, second part, supported). Anchoring on all
  1,000 original points comes close (log deviation 0.40, absent 5%, distance 0.99) with no new real data.
- Compared with Experiments 3 and 4: uniform anchoring sits between 10% and 25% fresh real injection in rare-data
  preservation and quality, at the cost of no prevention in new real data. Quality filtering (Experiment 4) inflated
  log-likelihood while collapsing coverage; query retrieval does the opposite (log-likelihood below real data, because
  anchored points are pulled between model samples and bank points), and neither is a good quality trade-off.

**Answer for SQ2 / SQ3 so far**

- SQ2: a fixed bank of real points with uniform retrieval is the best strategy so far that uses no new real data,
  provided the bank contains the rare clusters; it is as good as reusing the same points directly, and a larger bank
  helps the rarest cluster. Query retrieval and quality filtering are not reliable; query retrieval over-represents
  rare clusters instead of preserving them.
- SQ3: uniform anchoring costs some quality relative to fresh real data (distance 0.99–1.06 vs 0.87, coverage 0.95 vs
  0.96) but none of the real-data cost. Query retrieval loses quality and distorts the rare clusters.

**Limitations and next steps**

- The rare-cluster count of the bank depends on chance at m = 100; a stratified bank (a fixed minimum per cluster)
  would separate the effect of bank size from the effect of missing clusters.
- Query retrieval with a distance limit (retrieve only bank points within a few standard deviations of the query)
  would remove the over-representation of isolated rare points.
- Only the 2D testbed. Next: repeat on MNIST, where retrieval would use an embedding space.

**Figures**

- Figure A: presence (share of seeds in which the 1% and 3% clusters are present in each generation) and survival.
- Figure B: median share / true weight of each rare cluster over generations; values above 1.5 (over-representation)
  are shaded. The 1% panel is cut at 2 so the uniform, reuse and fresh-data lines can be compared; the two query
  lines that go above it are marked with an arrow and their peak value (4.6 and 14.0).
- Figure C: share / true weight of the retrieved bank points and the anchored points per rare cluster over
  generations, uniform vs query retrieval; values above 1.5 are shaded.
- Figure D: final log-likelihood and coverage against the late share of the 1% and 3% clusters.
- Figure E: half-life, seeds never extinct and time extinct per rare cluster and condition.
- Figure F: distance to real data (Wasserstein-2) over generations, with the noise floors of fresh real data and of
  the 1,000 training points.
- Figure G: log deviation of the 1% cluster (0 = exact, lower = better; loss and over-representation both count as
  bad) against total real data used, with the Experiment 3 and 4 conditions and no prevention as a reference line.
  The earlier version with the late share is kept as fig_g_real_data_share.

---

### Update 27 Oct 2026, Experiment 5: multi-agent verification on the 2D testbed (SQ2, SQ3)

**Status**

Done on the 2D testbed on 27 Oct 2026: 8 verification conditions and 4 baselines, 20 seeds each, 100 generations,
1,000 training points per generation. Not yet run on MNIST. References and the reasoning behind the hypotheses are in
`docs/verification_notes.md`.

**Goal**

A common proposal against model collapse is to check synthetic data before training on it: a "verifier" approves or
rejects each sample (Feng et al. 2025, Yi et al. 2026). We tested a committee version: several verifiers vote on
every sample produced by the model, and only approved samples are used for training. The question is whether this
preserves rare data, or whether verification acts like quality filtering (Experiment 4) and removes rare data first.

**Hypotheses**

- H1, verification is selection: rare clusters lie where likelihood is low, so they are rejected more often than
  typical clusters, and rare data is lost faster than with no prevention. Based on Feng et al. (2025), Alemohammad et
  al. (2024, sampling bias), Yi et al. (2026, Sec. 5.2), Ferbach et al. (2024) and Experiment 4.
- H2, steady decay with fixed verifiers: each generation shrinks a cluster's share by its acceptance relative to the
  overall acceptance, so clusters die in order 1%, 3%, 7% (predicted for majority: 1% within about 1–3 generations,
  3% within about 6–15, 7% within about 25–60). Based on Yi et al. (2026, Thm 4.1), Qiao et al. (2026, Thm 1) and our
  own derivation.
- H3, strictness of the rule: the stricter the rule, the faster rare data is lost (all before majority before any), and
  no rule preserves the 1% cluster. With 3 verifiers that each reject 5%, the all rule rejects between 5% and 14% of
  real-looking data (14% only if the verifiers were independent). Based on set inclusion and Du et al. (2024).
- H4, what fixed verifiers know: a fixed verifier protects the 1% cluster only if its share of the real data contains
  it; under all, one verifier that does not know the cluster is enough to reject it, under any, one that knows it is
  enough to accept it. 5 verifiers (200 real points each) should do worse than 3 (about 333 each). Based on Qiao et
  al. (2026) and the bank result of Experiment 6.
- H5, peer verifiers collapse the model: verifiers retrained on the model's own samples carry no outside information
  and cut the model's own least likely 5–10% every generation, like Experiment 4's quality filter applied again and
  again. Predicted: progressive collapse (falling spread and coverage, distance above no prevention), worse with all
  than with majority. Based on Qiao et al. (2026, Thm 1–2), Ferbach et al. (2024, Thm 2.1) and Experiment 4.
- H6, quality versus diversity: verification raises the true log-likelihood above real data and lowers coverage, as
  in Experiment 4 but much more mildly with fixed verifiers (predicted coverage 0.85–0.9 and no collapse to a point).
  With the stricter threshold (q 0.20) the 3% and 1% clusters should be gone at generation 1. Based on Alemohammad et
  al. (2024) and Experiment 4.
- H7, real data does not fix the selection: with 10% fresh real data the rare clusters settle far below the level of
  10% fresh real data without verification (predicted share / true weight: 1% about 0.13–0.2, 3% about 0.2–0.35, 7%
  about 0.4–0.6). Based on Ferbach et al. (2024, Thm 2.4) and Experiment 4.

**New symbols and terms**

- **Verifier**: a separate Gaussian mixture model (6 components, same settings as the main model) that judges model
  samples. It approves a sample if the sample is likely enough under it.
- **K**: the number of verifiers (3 or 5).
- **Candidate**: a sample from the current model that the verifiers have not judged yet.
- **q and tau (threshold)**: each verifier approves a candidate if its log-likelihood is at least tau, where tau is
  the q quantile of the log-likelihoods of the verifier's own training points. With q = 0.05 a verifier rejects about
  5% of data that looks like its own training data; q = 0.20 is the stricter setting.
- **Rule**: how the votes are combined. "All": every verifier must approve. "Majority": more than half must approve
  (2 of 3, 3 of 5). "Any": one approval is enough.
- **Fixed verifiers**: trained once at the start, each on its own part of the original 1,000 real training points (3
  parts of about 333 points, or 5 parts of 200), and never changed. They use no new real data.
- **Peer verifiers**: retrained every generation on samples from the current model (each on its own resample of the
  same 1,000 samples), with a new threshold every generation. They know only what the model already produces.
- **Acceptance rate**: the share of candidates approved. "Acceptance per true cluster" is the same, counted only over
  candidates that lie in one true cluster (3-std rule).
- **Covering**: a verifier covers a cluster if one of its fitted components has its centre within 3 true standard
  deviations of the cluster's true centre.
- **Candidate cap**: the model generates candidates in batches of 1,000 until 1,000 are approved, at most 50,000 per
  generation. The cap was never reached.

**How the experiment was run**

Same testbed and settings as Experiments 1–4 and 6: 6 clusters (39/30/20/7/3/1%, rare = 7/3/1%), a 6-component
Gaussian mixture refitted every generation with 50 random starts, 1,000 training points per generation, 100
generations, 20 seeds, 3-std counting rule. Each generation:

- the current model generates candidates in batches of 1,000,
- every verifier votes on every candidate, and the rule turns the votes into one decision,
- the next model trains on the first 1,000 approved candidates (900 when 10% fresh real data is added).

Verifiers use the main model's settings (50 random starts). The verifiers' parts of the real data, their training,
and the extra candidates have their own random streams, so the first model is identical in every condition of a seed
and identical to no prevention.

Conditions: fixed verifiers with K = 3 and the all, majority or any rule (q = 0.05); fixed, K = 5, majority; peer
verifiers with K = 3 and the all or majority rule; fixed, K = 3, majority with the stricter q = 0.20; and fixed, K = 3,
majority plus 10% fresh real data (900 approved samples and 100 new real points). Baselines: no prevention, fresh real
data every generation, 10% fresh real data without verification, and quality filtering with the self scorer keeping
50% (Experiment 4). The baselines were rerun for this experiment because a rerun of two seeds did not reproduce the
Experiment 4 runs, which were made on another computer. The rerun no prevention and 10% fresh real runs are identical,
seed by seed, to Experiment 3's x = 0 and x = 0.10 runs, which were made on this computer.

Real data used counts only new real points (never seen in the first generation). Fixed verifiers reuse the 1,000
original points; they are counted separately as reused.

Runtime: 2 hours 10 minutes on 4 parallel processes (8.6 hours of computing). Per seed: 94–112 s for fixed verifiers,
261–314 s for peer verifiers (they fit 3 new models every generation) and 84–109 s for the baselines.

**Results**

Same metrics as Experiments 4 and 6. "Extinction": first generation in which the cluster is below 0.1% of samples
(median over seeds; in brackets, seeds in which it never happened, out of 20). "Time extinct": share of generations
below 0.1%. "Late share": share / true weight averaged over generations 51–100, median over seeds. "Equilibrium share":
share / true weight averaged over the last 10 generations, median over seeds [25%, 75%]. "Log deviation": see
Experiment 6 (0 = exact, 6.91 = absent). Fresh real data reaches log-likelihood −3.53, density 1.00, coverage 0.97,
total variance 25.0 and distance 0.64.

1% cluster, with final quality per condition:

| Condition | Extinction (never extinct, of 20) | Time extinct | Late share | Equilibrium share | Log deviation | New real data | Reused real points | Final Wasserstein-2 | Final true log-likelihood | Final density | Final coverage | Final total variance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| No prevention | 39 (7) | 49% | 0.00 | 0.00 [0.00, 2.23] | 6.91 | 0 | 0 | 2.87 ± 0.68 | −3.87 | 0.98 | 0.51 | 23.0 |
| Fixed, K 3, all | 1 (0) | 98% | 0.00 | 0.00 [0.00, 0.00] | 6.91 | 0 | 1,000 | 3.08 ± 0.94 | −2.80 | 1.02 | 0.33 | 22.0 |
| Fixed, K 3, majority | 1 (0) | 98% | 0.00 | 0.00 [0.00, 0.00] | 6.91 | 0 | 1,000 | 3.11 ± 1.06 | −2.82 | 1.01 | 0.34 | 21.2 |
| Fixed, K 3, any | 4.5 (0) | 85% | 0.00 | 0.00 [0.00, 0.00] | 6.91 | 0 | 1,000 | 3.16 ± 0.85 | −2.90 | 1.03 | 0.41 | 21.2 |
| Fixed, K 5, majority | 1 (0) | 100% | 0.00 | 0.00 [0.00, 0.00] | 6.91 | 0 | 1,000 | 3.37 ± 0.70 | −2.82 | 1.02 | 0.36 | 21.3 |
| Peer, K 3, all | 1 (0) | 99% | 0.00 | 0.00 [0.00, 0.00] | 6.91 | 0 | 0 | 6.59 ± 0.72 | −2.38 | 1.00 | 0.003 | 2.1 |
| Peer, K 3, majority | 1.5 (0) | 99% | 0.00 | 0.00 [0.00, 0.00] | 6.91 | 0 | 0 | 6.23 ± 1.10 | −2.36 | 1.03 | 0.005 | 5.6 |
| Fixed, K 3, majority, q 0.20 | 1 (0) | 100% | 0.00 | 0.00 [0.00, 0.00] | 6.91 | 0 | 1,000 | 3.41 ± 0.86 | −2.65 | 1.01 | 0.28 | 19.9 |
| Fixed, K 3, majority + 10% real | 1 (0) | 78% | 0.05 | 0.05 [0.02, 0.07] | 6.91 | 10,000 | 1,000 | 1.30 ± 0.39 | −3.14 | 1.02 | 0.92 | 24.2 |
| Quality filter, self, keep 50% | 1 (0) | 100% | 0.00 | 0.00 [0.00, 0.00] | 6.91 | 0 | 0 | 6.80 ± 0.35 | −2.31 | 0.90 | 0.002 | 0.0 |
| 10% real, no verification | 32.5 (1) | 18% | 0.56 | 0.81 [0.23, 1.06] | 0.98 | 10,000 | 0 | 0.98 ± 0.29 | −3.57 | 0.99 | 0.95 | 24.8 |
| Fresh real data | never (15) | 0% | 0.98 | 0.93 [0.87, 1.04] | 0.22 | 100,000 | 0 | 0.82 ± 0.27 | −3.52 | 1.00 | 0.97 | 24.8 |

3% cluster:

| Condition | Extinction (never extinct, of 20) | Half-life | Time extinct | Late share | Equilibrium share | Log deviation |
|---|---|---|---|---|---|---|
| No prevention | 64.5 (8) | 11.5 | 31% | 0.14 | 0.01 [0.00, 1.34] | 5.15 |
| Fixed, K 3, all | 29 (3) | 1 | 60% | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| Fixed, K 3, majority | 41 (5) | 2 | 50% | 0.00 | 0.00 [0.00, 0.04] | 6.91 |
| Fixed, K 3, any | 83 (9) | 11 | 30% | 0.48 | 0.00 [0.00, 1.35] | 4.02 |
| Fixed, K 5, majority | 23.5 (1) | 1 | 64% | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| Peer, K 3, all | 3 (0) | 1.5 | 98% | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| Peer, K 3, majority | 5 (0) | 2 | 91% | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| Fixed, K 3, majority, q 0.20 | 1 (0) | 1 | 98% | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| Fixed, K 3, majority + 10% real | never (10) | 3 | 2% | 0.33 | 0.33 [0.25, 0.43] | 1.15 |
| Quality filter, self, keep 50% | 1 (0) | 1 | 100% | 0.00 | 0.00 [0.00, 0.00] | 6.91 |
| 10% real, no verification | never (20) | 36.5 | 0% | 0.88 | 0.79 [0.71, 1.10] | 0.32 |
| Fresh real data | never (20) | > 100 | 0% | 0.98 | 0.98 [0.95, 1.02] | 0.13 |

The 7% cluster: with fixed verifiers and q = 0.05 its late share is 0.58 (all), 0.46 (majority), 0.29 (any) and 0.42
(K 5), against 1.21 with no prevention; it halves within 11.5–21.5 generations (median; no prevention: 74) and goes
extinct in 8–9 of 20 seeds (no prevention: 2). With q = 0.20 its late share is 0.13 and it goes extinct in 12 of 20
seeds. With peer verifiers it goes extinct in every seed (median generation 10 with all, 18.5 with majority). With 10%
fresh real data it never goes extinct (late share 0.85).

Share of candidates the verifiers accept, per true cluster (median over seeds). Generation 1 shows the first
verification, of samples from the first model; later the model has adapted to the verifiers.

| Condition | Generations | 39% | 30% | 20% | 7% | 3% | 1% | Off | Overall |
|---|---|---|---|---|---|---|---|---|---|
| Fixed, K 3, all | generation 1 | 0.97 | 0.96 | 0.92 | 0.76 | 0.36 | 0.00 | 0.00 | 0.90 |
| Fixed, K 3, majority | generation 1 | 0.99 | 0.98 | 0.96 | 0.85 | 0.61 | 0.00 | 0.00 | 0.94 |
| Fixed, K 3, any | generation 1 | 0.99 | 0.99 | 0.98 | 0.93 | 0.80 | 0.51 | 0.00 | 0.96 |
| Fixed, K 5, majority | generation 1 | 0.98 | 0.96 | 0.94 | 0.81 | 0.49 | 0.00 | 0.00 | 0.92 |
| Peer, K 3, all | generation 1 | 0.98 | 0.97 | 0.94 | 0.82 | 0.51 | 0.04 | 0.00 | 0.92 |
| Peer, K 3, majority | generation 1 | 0.99 | 0.98 | 0.96 | 0.87 | 0.64 | 0.24 | 0.00 | 0.94 |
| Fixed, K 3, majority, q 0.20 | generation 1 | 0.91 | 0.87 | 0.79 | 0.38 | 0.00 | 0.00 | 0.00 | 0.79 |
| Fixed, K 3, majority + 10% real | generation 1 | 0.99 | 0.97 | 0.95 | 0.84 | 0.65 | 0.00 | 0.00 | 0.93 |
| Fixed, K 3, all | all generations | 1.00 | 1.00 | 1.00 | 0.99 | 0.96 | 0.00 | 0.00 | 1.00 |
| Fixed, K 3, majority | all generations | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.00 | 0.00 | 1.00 |
| Fixed, K 3, any | all generations | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.79 | 0.01 | 1.00 |
| Fixed, K 5, majority | all generations | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 | 0.00 | 0.00 | 1.00 |
| Peer, K 3, all | all generations | 0.92 | 0.88 | 0.86 | 0.63 | 0.31 | 0.03 | 0.00 | 0.92 |
| Peer, K 3, majority | all generations | 0.94 | 0.94 | 0.89 | 0.79 | 0.51 | 0.13 | 0.00 | 0.94 |
| Fixed, K 3, majority, q 0.20 | all generations | 1.00 | 1.00 | 1.00 | 0.99 | 0.00 | 0.00 | 0.00 | 1.00 |
| Fixed, K 3, majority + 10% real | all generations | 0.99 | 0.99 | 0.98 | 0.96 | 0.78 | 0.00 | 0.00 | 0.98 |

"All generations" is, per seed, the mean over the generations in which the cluster still had candidates. With fixed
verifiers the overall acceptance rises from 0.90–0.96 in generation 1 to above 0.99 from generation 5 on: once the
model has lost what the verifiers reject, almost nothing more is rejected.

What the fixed verifiers knew about the 1% cluster: the 1,000 real training points contain 5–18 points of it (median
9, 3-std rule), so each of 3 verifiers saw 0–9 of them (median 3) and each of 5 verifiers 0–7 (median 2). With 3
verifiers, all 3 covered the 1% cluster in 11 seeds, 2 in 7 seeds and 1 in 2 seeds. A covering verifier still
describes the cluster badly: its component for the 1% cluster has a median 35% of the true cluster's area [25–75%:
10–75%], because it is fitted to a few points (2–9, median 3). The 3 verifiers together, with majority, accept a median 1% [0%, 19%] of real test points of the 1%
cluster.

**Main findings**

- **Verification is selection, and it removes rare data at once (H1 supported).** In the first verification, acceptance
  falls with cluster weight in every condition (fixed, K 3, majority: 0.99 for the 39% cluster, 0.85 for 7%, 0.61 for
  3%, 0.00 for 1%). With fixed verifiers and q = 0.05 the 1% cluster goes extinct at a median generation of 1 to 4.5
  and is extinct 85–100% of the time (no prevention: generation 39, 49%). The 7% cluster's late share falls to
  0.29–0.58 (no prevention: 1.21).
- **The loss is front-loaded, not steady (H2 not supported).** The first verification removes what the verifiers
  reject (the 1% cluster at generation 1, as predicted, and most of the 3% cluster: half-life 1–2 generations with
  all, majority and K 5). After
  that the model sits inside the verifiers' approved region and acceptance rises above 0.99, so verification removes
  almost nothing more. The 3% cluster then dies slowly by ordinary drift (median extinction 29–41 instead of the
  predicted 6–15), and the 7% cluster survives in 11–12 of 20 seeds (predicted to die within 25–60 generations).
- **A stricter rule loses rare data faster, but no rule preserves the 1% cluster (H3 supported for the 3% and 1%
  clusters, not for the 7% cluster).** In generation 1 the all rule rejects 10% of candidates, between the 5% of one
  verifier and the 14% expected for independent verifiers. 3% cluster acceptance: 0.36 (all), 0.61 (majority), 0.80
  (any); median extinction 29, 41 and 83. Even with any, the 1% cluster is extinct 85% of the time. For the 7%
  cluster the order is reversed (late share 0.58, 0.46, 0.29).
- **What fixed verifiers know does not protect the 1% cluster (H4 not supported as stated; the K = 5 part supported).**
  Even when all 3 verifiers cover the 1% cluster, majority acceptance of it in generation 1 is a median 0.06, and the
  cluster dies at generation 1 whatever the coverage. A verifier fitted to a few points of a cluster (median 3)
  learns only a small patch of it. Under any, seeds with more 1% points in the training data keep the cluster a little longer (rank
  correlation 0.65 between the number of 1% points and the extinction generation), but it still dies by a median
  generation of 4.5. Splitting the real data into 5 parts instead of 3 is worse for the 3% cluster (acceptance 0.49 vs
  0.61, extinction 23.5 vs 41).
- **Peer verifiers collapse the model like repeated quality filtering (H5 supported).** Every generation they reject
  6–8% of the model's own samples, always its least likely ones. All three rare clusters die (7% cluster at a median
  generation of 10 with all, 18.5 with majority), and the model ends almost on a point: total variance 2.1 and 5.6
  (real data 25.0), coverage 0.003 and 0.005, distance 6.6 and 6.2, close to the quality filter (6.8) and more than
  twice no prevention (2.9). The all rule collapses faster than majority.
- **Likelihood goes up while diversity goes down (H6 supported in direction, not in size).** Every verification
  condition ends with a log-likelihood above real data (−2.4 to −3.1 against −3.53). With fixed verifiers there is no
  collapse to a point (total variance 21–22), unlike peer verifiers and quality filtering. But the loss of diversity
  is much larger than predicted: final coverage 0.33–0.41, below no prevention (0.51), and distance 3.1–3.4, slightly
  above no prevention (2.9). The approved region of the fixed verifiers is narrower than the true clusters, and later
  generations drift further without being corrected. With q = 0.20 the 3% and 1% clusters are gone at generation 1 as
  predicted, but the 7% cluster survives longer than predicted (extinct in 12 of 20 seeds, median generation 85.5).
- **Fresh real data does not undo the selection (H7 supported).** With 10% fresh real data, the 1% cluster settles at
  0.05 of its true weight and the 3% cluster at 0.33 (equilibrium share), against 0.81 and 0.79 with the same real
  data and no verification. The verifiers reject almost every 1% sample the model learns from the 100 real points
  (median acceptance 0.00), so the 1% cluster lives only from the real points themselves. Sample quality stays close to real data
  (coverage 0.92, distance 1.30), so the damage is mainly to rare data. Experiment 4's quality filter with the same 10%
  of real data kept the 1% cluster at 0.07 (late share), about the same.

**Answer for SQ2 / SQ3 so far**

- SQ2: verification by a committee of likelihood-based verifiers does not preserve rare data. With fixed verifiers
  trained on real data it removes the 1% cluster at the first verification whatever the rule, and the 3% cluster
  faster than no prevention with the all and majority rules. It is milder than quality filtering only because it rejects a fixed region instead
  of a fixed share, so typical clusters survive. Peer verifiers trained on model output are as harmful as quality
  filtering. Strategies that let a steady stream of real data through, unfiltered, remain the only ones that keep the
  1% cluster.
- SQ3: verification improves likelihood-based quality (log-likelihood and density at or above real data) while
  coverage and distance get worse than with no prevention. As in Experiment 4, a likelihood or density measure alone
  would rate the verified models as better than real data.

**Limitations and next steps**

- The verifiers are density models that score likelihood. Verifiers that judge correctness (classifiers, reward
  models, as in Feng et al. 2025) may behave differently, but any verifier that scores how typical a sample is should
  penalise rare data in the same way.
- The fixed verifiers were trained on small parts of the 1,000 real points (0–9 points of the 1% cluster each,
  median 3).
  Verifiers trained on all 1,000 points, or on a larger real set, would see more of the rare clusters. A threshold
  per component, or per cluster, instead of one threshold per verifier would not punish rare clusters for being rare.
- The rejection is a hard yes/no. A soft version (accept each sample with a probability that grows with its score, as
  in Drayson et al. 2025) is the natural next test.
- The baselines were rerun on this computer; they reproduce Experiment 3 exactly but differ from the Experiment 4 runs
  (made on another computer) in the last digits, which leads to different runs seed by seed. Figure D shows the other
  Experiment 4 quality filters from the other computer for comparison only.
- Only the 2D testbed. Next: repeat on MNIST.

**Figures**

- Figure A: survival (share of seeds in which the 1% and 3% clusters have not yet gone extinct) and presence (share of
  seeds in which the cluster is present in that generation), one line per condition.
- Figure B: median share / true weight of each rare cluster over generations.
- Figure C: share of candidates accepted per true cluster, off-distribution and overall, per condition: mean over all
  generations (top) and generation 1 (bottom).
- Figure D: final log-likelihood and coverage against the late share of the 1% and 3% clusters, with the Experiment 4
  quality filters for comparison.
- Figure E: distance to real data (Wasserstein-2) over generations, with the noise floors of fresh real data and of
  the 1,000 training points.
- Figure F: fixed verifiers, one point per seed: late share, extinction generation and generation-1 acceptance of the
  1% cluster against the number of its points in the training data and the number of verifiers covering it.

**Other changes to the planning doc**

- Strategies table, Strategy 5 (multi-agent verification): settings as run: K = 3 or 5 Gaussian mixture verifiers
  (same settings as the main model), fixed (trained once on disjoint parts of the original real data) or peer
  (retrained every generation on model samples), threshold at the q = 0.05 (or 0.20) quantile of each verifier's own
  training log-likelihoods, rule all, majority or any, candidates drawn until 1,000 are approved, optional 10% fresh
  real data.
- Priority list: multi-agent verification: done (2D testbed, 27 Oct 2026).

---

### Update 22 Oct 2026 — Experiment 4: quality filtering

**Status**

Done on the 2D testbed: 10 conditions, 20 seeds each, 100 generations. Not yet run on MNIST.

**Goal**

Quality filtering ("cherry-picking", Alemohammad et al. 2024) is a common way to clean synthetic training data: the
model generates more samples than needed, each sample gets a quality score, and only the best ones are used for
training. Rare clusters lie in regions where the model gives low scores, so our hypothesis was that the filter removes
rare data first: rare data should disappear faster than with no prevention, and faster the stronger the filter. We
also asked whether a small share of fresh real data cancels the damage, and what happens to sample quality.

**How the experiment was run**

Same testbed and settings as Experiments 1–3: 6 clusters (39/30/20/7/3/1%, rare = 7/3/1%), a 6-component Gaussian
mixture refitted every generation with 50 random starts, 1,000 training points per generation, 100 generations,
20 seeds, and the 3-std counting rule. Each generation:

- the model generates 1,000 / keep candidates (e.g. 2,000 for keep 0.5),
- every candidate gets a score: its likelihood under the current model ("self" scorer), or under a fixed reference
  model fitted once on the original 1,000 real training points ("reference" scorer, like a quality model trained on
  real data),
- the next model trains on the 1,000 highest-scoring candidates.

Conditions: self scorer keeping 90%, 75%, 50% or 25% of the candidates; reference scorer keeping 75% or 50%; self
scorer keeping 50% plus 10% fresh real data (900 filtered model samples + 100 new real points); and three baselines
rerun with the new quality measurements: no prevention, fresh real data every generation, and 10% fresh real data
without a filter (Experiment 3's 10% setting). The extra candidates come from their own random stream, so the first
model is identical in every condition of a seed.

New quality measurements, on 2,000 model samples every 5 generations, compared to real test data:

- **true log-likelihood**: how likely the samples are under the real distribution (higher looks like "better quality"),
- **density** (Naeem et al. 2020): whether samples lie where real data lies; about 1 for a perfect model,
- **coverage** (Naeem et al. 2020): the share of real data that has a model sample nearby (diversity); 0.97 for
  fresh real data,
- **total variance**: how spread out the samples are (25.0 for real data).

Rare-data metrics as before. "Time extinct": share of generations in which the cluster is below 0.1%. "Late share":
share / true weight averaged over generations 51–100 (1.0 = fully preserved), median over seeds. "Equilibrium share"
(Experiment 3): share / true weight averaged over the last 10 generations, mean ± std over seeds.

**Results**

1% cluster, per condition (fresh real data reaches −3.53 log-likelihood, density 1.00, coverage 0.97, distance 0.64):

| Condition | Never extinct (of 20) | Time extinct | Late share | Equilibrium share | Real data used | Final Wasserstein-2 | Final true log-likelihood | Final density | Final coverage |
|---|---|---|---|---|---|---|---|---|---|
| No prevention | 3 | 66% | 0.00 | 0.41 ± 1.14 | 1,000 | 3.03 ± 0.71 | −3.63 | 0.97 | 0.51 |
| Quality, self, keep 90% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.81 ± 0.58 | −2.46 | 1.07 | 0.003 |
| Quality, self, keep 75% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.88 ± 0.40 | −2.49 | 1.14 | 0.003 |
| Quality, self, keep 50% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.77 ± 0.37 | −2.30 | 0.92 | 0.003 |
| Quality, self, keep 25% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.56 ± 0.21 | −2.22 | 1.00 | 0.003 |
| Quality, reference, keep 75% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.61 ± 0.08 | −2.09 | 1.00 | 0.003 |
| Quality, reference, keep 50% | 0 | 100% | 0.00 | 0.00 | 1,000 | 6.61 ± 0.07 | −2.09 | 0.96 | 0.003 |
| Quality, self, keep 50% + 10% real | 0 | 69% | 0.07 | 0.07 ± 0.03 | 11,000 | 6.23 ± 0.20 | −2.35 | 0.95 | 0.34 |
| 10% real, no filter | 0 | 13% | 0.76 | 0.65 ± 0.41 | 11,000 | 1.10 ± 0.28 | −3.56 | 0.99 | 0.95 |
| Fresh real data | 15 | 0% | 0.98 | 0.94 ± 0.10 | 101,000 | 0.81 ± 0.27 | −3.52 | 1.00 | 0.97 |

With every quality filter, the 1% cluster is gone after the first filtered generation in all 20 seeds. The 3% cluster
goes extinct at a median generation of 1–4 for every filter except "self, keep 90%" (38). The 7% cluster lasts longer
only with the mildest filters (median extinction 46 at keep 90%, 17 at keep 75%) or with 10% real data (11 of 20
seeds keep it); with every other filter it is gone by generation 2. Without prevention,
the 1% cluster goes extinct at a median generation of 26.

Share of candidates the filter keeps, per true cluster (averaged over the generations in which the cluster still had
candidates; "off" = points far from every cluster):

| Filter | 39% | 30% | 20% | 7% | 3% | 1% | off |
|---|---|---|---|---|---|---|---|
| Self, keep 90% | 0.86 | 0.88 | 0.84 | 0.85 | 0.74 | 0.05 | 0.00 |
| Self, keep 75% | 0.71 | 0.70 | 0.67 | 0.54 | 0.00 | 0.00 | 0.00 |
| Self, keep 50% | 0.49 | 0.45 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 |
| Self, keep 25% | 0.25 | 0.21 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| Reference, keep 75% | 0.76 | 0.57 | 0.43 | 0.12 | 0.00 | 0.00 | 0.00 |
| Reference, keep 50% | 0.51 | 0.31 | 0.17 | 0.00 | 0.00 | 0.00 | 0.00 |
| Self, keep 50% + 10% real | 0.35 | 0.17 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |

**Main findings**

- Quality filtering destroys rare data almost immediately. Even the mildest filter (dropping the worst 10%) removes
  95% of the 1% cluster's samples, so the cluster dies after one generation instead of a median of 26 generations
  without prevention. The filter removes rare clusters in order of rarity, as predicted.
- A stronger filter removes rarer data at once and then also typical data. It ends in total collapse: the model shrinks
  to almost a single point. Spread (total variance) reaches zero by generation 10 (keep 25%), 20 (keep 50%), 50
  (keep 75%) and 100 (keep 90%), and coverage drops from 0.97 to 0.003. At the end, the model sits on a single cluster:
  a typical one in almost every seed, the 7% cluster in 3 of the 80 self-scorer runs.
- The reference scorer is even faster than the self scorer: it always pulls the model to the most likely point of the
  real distribution (the centre of the 39% cluster, in all 20 seeds), and collapses within about 5–10 generations even
  when keeping 75%. A fixed quality model does not protect rare data; it judges rare data as low quality.
- 10% fresh real data does not cancel the damage. With the filter, rare clusters stay at about 0.07–0.10 of their true
  weight, which is what the 100 real points alone supply: the filter discards the rare samples the model learns from
  them. Coverage settles at 0.34 and the distance to real data at 6.2. The same 10% of real data without a filter keeps
  the 1% cluster at 0.76 and coverage at 0.95.
- Usual quality measures improve while the distribution collapses. True log-likelihood rises from −3.53 to between
  −2.5 and −2.1 (samples sit on cluster centres), and density stays near 1. Only coverage, total variance and the
  Wasserstein distance (6.6–6.9, more than twice no prevention) show the collapse.

**Answer for SQ2 / SQ3 so far**

- SQ2 (which strategy preserves rare data best): quality filtering is the worst strategy tested so far, worse than
  no prevention. Strategies that let a steady stream of real data through (fresh real data, real-data injection,
  provenance filtering) preserve rare data; filtering by likelihood removes it.
- SQ3 (trade-off with quality): quality filtering trades diversity for sample-level "quality". Likelihood and density
  look as good as or better than real data, but the model loses all rare data and almost all diversity. A quality
  measure based on likelihood or density alone would rate the collapsed model as the best one; coverage, spread or a
  distance to real data is needed to see the loss.

**Limitations and next steps**

- The scores are exact log-likelihoods of a Gaussian mixture, a hard cut at a fixed share. Real quality filters
  (classifiers, reward models) are less directly tied to likelihood. Next: a softer filter (keep each sample with a
  probability that grows with its score) and a filter that keeps a fixed share per cluster, to see whether any
  version avoids the collapse.
- Combinations with more real data (25%, 50%) are still to be run, to find how much real data a filter needs to stay
  stable.
- Only the 2D testbed. Next: repeat on MNIST, where a classifier-based quality score is more realistic.
- The no-prevention baseline was rerun for this experiment. It agrees with Experiment 1 statistically (1% cluster
  extinct in 17 vs 18 of 20 seeds, median generation 26 vs 20, final distance 3.03 vs 2.87) but not exactly, because
  results differ in the last digits between computing environments.
- The same holds for 10% real data without a filter, compared with Experiment 3's 10% run (made on another computer). No
  seed gives identical numbers; the runs drift apart from the first generations on. Over the 20 seeds they agree: the
  1% cluster's late share is 0.76 here vs 0.56 in Experiment 3 (medians), its equilibrium share 0.62 vs 0.81, its time
  extinct 11% vs 15%, and it is extinct at the end in 4 seeds in both runs; the 3% cluster's late share is 0.83 vs 0.88
  and it never goes extinct; the final distance is 1.13 vs 0.92. None of these differences is statistically
  significant. Conclusion: results agree between computers in distribution, not seed by seed.

**Figures**

- Figure A: survival of the 1% and 3% clusters (share of seeds in which the cluster has not yet gone extinct), one
  line per condition, and presence (share of seeds in which the cluster is present in that generation; with real data
  a cluster can disappear and come back). The six filter-only curves overlap: they fall at generation 1.
- Figure B: median share / true weight of each rare cluster over generations.
- Figure C: share of candidates the filter keeps, per true cluster.
- Figure D: quality (true log-likelihood; coverage) against rare-data preservation (late share of the 1% and 3%
  clusters), with the value of real data.
- Figure E: coverage and density over generations.
- Figure F: distance to real data (Wasserstein-2) over generations, with the fresh-data floor.

---

### Update 21 Oct 2026 — Experiment 3: real data injection (how much fresh real data is enough?)

**What was done**

We tested Strategy 1, real data injection, on the 2D testbed (6 clusters, 39/30/20/7/3/1%, rare = 7/3/1%). Every
generation the next model trains on 1,000 points: a fraction x of **fresh** real data (newly drawn from the true
mixture, never reused) and the rest samples from the current model. We varied x:

- x = 0: no prevention (lower bound),
- x = 0.05, 0.10, 0.25: 50, 100 and 250 fresh real points per generation,
- x = 1: only fresh real data (upper bound).

20 seeds, 100 generations, 1,000 points per generation. Everything else as in Experiment 1 (50 random starts, 3-std
counting rule, share divided by the true weight). The first model (generation 0) is the same for every x within a
seed, so differences between x come from the injected data only. This is the "fresh data loop" of Alemohammad et al.
(2024); Bertrand et al. (2024) study the same mix but reuse the original real data (notes in
`docs/real_data_injection_notes.md`).

**Results**

Same metrics as Experiment 2. Extinction: median generation (seeds that never went extinct out of 20). "Time
extinct": share of generations in which the cluster was below 0.1%. "Late share": share / true weight averaged over
generations 51–100, median over seeds (1.0 = fully preserved). Real data used: real points in training sets over the
whole run.

| x (fresh real share) | 3% cluster: extinction (never extinct) | 1% cluster: extinction (never extinct) | 1% cluster: time extinct | 3% cluster: late share | 1% cluster: late share | Real data used | Final Wasserstein-2 |
|---|---|---|---|---|---|---|---|
| 0 (no prevention) | 64.5 (8 of 20) | 39 (7 of 20) | 49% | 0.14 | 0.00 | 1,000 | 2.87 ± 0.68 |
| 0.05 | never (19 of 20) | 24.5 (1 of 20) | 30% | 1.06 | 0.35 | 6,000 | 1.45 ± 0.36 |
| 0.10 | never (20 of 20) | 32.5 (1 of 20) | 18% | 0.88 | 0.56 | 11,000 | 0.98 ± 0.29 |
| 0.25 | never (20 of 20) | 41 (3 of 20) | 4% | 1.00 | 0.93 | 26,000 | 0.83 ± 0.27 |
| 1 (fresh real only) | never (20 of 20) | never (14 of 20) | 0% | 0.97 | 1.00 | 101,000 | 0.73 ± 0.22 |

The fresh noise floor is 0.64. The 7% cluster never goes extinct for any x > 0 (late share 0.88–1.02). As in
Experiment 2, with fresh data a cluster can drop to zero for a generation and come back, so for x > 0 "time extinct"
and "late share" are the better comparison than the first extinction.

What the numbers say:
- A small amount of fresh real data is enough for the 7% and 3% clusters: with 5% fresh data (50 points per
  generation) the 3% cluster stays at its true weight (late share 1.06) instead of dying (0.14), and never goes
  extinct in 19 of 20 seeds.
- The 1% cluster needs much more. Its late share rises steadily with x: 0.00, 0.35, 0.56, 0.93, 1.00, and the time it
  spends extinct falls from 49% to 30%, 18%, 4% and 0%. About 25% fresh data per generation keeps it close to its
  true weight. The rarer the data, the more fresh real data is needed to protect it.
- The distance to the real data follows the same pattern: 2.87 without prevention, 1.45 at 5%, then close to the
  noise floor from 10–25% on (0.98, 0.83; floor 0.64).
- This fits Experiment 2: plain web mixing (about 50% real) kept the 1% cluster at 0.95 and 95% real at 0.98, between
  our x = 0.25 (0.93) and x = 1 (1.00). x = 1 matches the fresh-real baseline of Experiment 2 (late share 1.00 vs 0.98,
  never extinct in 14 vs 15 of 20 seeds).
- Real-data cost: protecting the 3% cluster costs about 6,000 real points over 100 generations; protecting the 1%
  cluster costs about 26,000, four times as much.

Notes:
- The x = 0 runs are a second set of no-prevention runs, not a copy of Experiment 1. On one computer x = 0 reproduces
  no prevention exactly, but Experiment 1 was run on a different computer, and tiny rounding differences grow over
  the generations until seeds go different ways. The two runs agree within chance (3% cluster: never extinct in 8 vs
  6 seeds; 1% cluster late share 0.00 vs 0.01; final Wasserstein-2 2.87 in both). The 7% cluster ends higher here
  (late share 1.21), partly because a model component that drifted away from its own cluster gets counted as the 7%
  cluster.
- Rare shares are summarised by the median, following the figure rule from the Experiment 1 update. The mean was
  misleading: at x = 0 a few seeds count a stray component as a rare cluster at up to 23 times its weight, which made
  the mean look like the rare clusters were preserved.
- Code: `real_data_injection(x)` in `src/strategies.py` replaces the earlier `real_injection(frac)` (same mix, but
  real and synthetic points are shuffled together). The Experiment 2 baseline "real injection 95%" was run with the
  old version.

Runtime: 20 seeds × 5 values of x took 43 minutes on 10 parallel processes (about 4.5 minutes per seed with one
thread each).

**Still to do**

- Fill in the gap between x = 0.25 and x = 1 (e.g. x = 0.5) and below 0.05 (e.g. 0.01, 0.02) to find the smallest x
  that keeps each rare cluster.
- Run the same x values with reused instead of fresh real data (`real_reuse_injection`, the Bertrand et al. setting),
  to see whether fresh data is really needed or reusing the original 1,000 points is enough.
- Repeat with the rarer setting (rarest cluster 0.5%) and on MNIST.

---
### Update 17 Oct 2026 — Experiment 2: provenance filtering

**What was done**

We tested data provenance filtering on the 2D testbed (6 clusters, 39/30/20/7/3/1%, rare = 7/3/1%). Each generation
the model sees a "web" of 3,000 points: half fresh real data, half samples from the current model. A detector labels
every point real or AI-made, and the next model trains on 1,000 points drawn from those judged real. We compared:

- simulated detectors that are right with a fixed probability everywhere: 50% (no information, i.e. plain web
  mixing), 80%, 95% and 100% (perfect provenance),
- a biased simulated detector: 95% right overall, but real points in the rarest 10% of the data are wrongly removed
  three times as often (12.5% instead of 4.2%),
- a trained detector: a small neural network retrained every generation on 1,000 extra real points and 1,000 model
  samples, labelling a point real if it thinks the chance is above 50%,
- baselines: no prevention, fresh real data every generation, and mixing in 95% fresh real data (the real share the
  95% detector delivers, so both use the same amount of real data).

20 seeds, 100 generations, 1,000 points per generation. Everything else as in Experiment 1 (50 random starts, 3-std
counting rule, share divided by the true weight). The no-prevention numbers are the Experiment 1 run, which has the
exact same settings.

**Results**

Extinction: median generation (seeds that never went extinct out of 20). "Time extinct": share of generations in
which the cluster was below 0.1%. "Late share": share / true weight averaged over generations 51–100 (1.0 = fully
preserved). Real data used: real points in training sets over the whole run; the trained detector needs another
100,000 real points to train the detector.

| Condition | 3% cluster: extinction (never extinct) | 1% cluster: extinction (never extinct) | 1% cluster: time extinct | 1% cluster: late share | Real data used | Final Wasserstein-2 |
|---|---|---|---|---|---|---|
| No prevention | 59 (6 of 20) | 20 (2 of 20) | 61% | 0.01 | 1,000 | 2.87 ± 1.09 |
| Detector 50% (plain mixing) | never (20 of 20) | never (11 of 20) | 1% | 0.95 | 51,000 | 0.75 ± 0.25 |
| Detector 80% | never (20 of 20) | never (15 of 20) | 0% | 1.00 | 81,000 | 0.76 ± 0.19 |
| Detector 95% | never (20 of 20) | never (15 of 20) | 0% | 0.97 | 96,000 | 0.75 ± 0.22 |
| Detector 100% | never (20 of 20) | never (14 of 20) | 0% | 0.99 | 101,000 | 0.73 ± 0.22 |
| Biased detector 95% | never (20 of 20) | never (11 of 20) | 1% | 0.91 | 96,000 | 0.72 ± 0.22 |
| Trained detector | 2.5 (0 of 20) | 1.5 (0 of 20) | 28% | 1.26 (swings between 0 and about 2) | 76,000 + 100,000 | 4.69 ± 0.58 |
| Real injection 95% | never (20 of 20) | never (10 of 20) | 1% | 0.98 | 96,000 | 0.75 ± 0.26 |
| Fresh real data | never (20 of 20) | never (15 of 20) | 0% | 0.98 | 101,000 | 0.82 ± 0.29 |

The fresh noise floor is 0.64. With fresh real data in every generation, a cluster can drop to zero for a single
generation (one fit misses it) and come back the next. That is why even the upper bound shows "extinctions" of the 1%
cluster in 5 of 20 seeds, and why "time extinct" and "late share" are the better comparison here.

**Does the detector remove rare real data? (key hypothesis)**

Share of real points the detector keeps, by cluster (averaged over all generations and seeds):

| Detector | 39% | 30% | 20% | 7% | 3% | 1% | AI-made points removed |
|---|---|---|---|---|---|---|---|
| 50% | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| 80% | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 |
| 95% | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 |
| 100% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Biased 95% | 0.95 | 0.95 | 0.95 | 0.94 | 0.91 | 0.87 | 0.95 |
| Trained | 0.50 | 0.50 | 0.50 | 0.51 | 0.52 | 0.53 | 0.955 |

- The trained detector does **not** remove rare real data more often. On average it keeps slightly more of it (53% of
  the 1% cluster vs 50% of the typical clusters), because the model under-produces rare clusters, so real points there
  look clearly real.
- But the trained detector is harmful anyway. It keeps a whole region when the model under-produces it and throws the
  whole region away (real data included) when the model over-produces it. Clusters therefore swing between gone and
  doubled from one generation to the next. All rare clusters hit zero within a few generations and spend about a
  quarter of the time there, and the distance to the real data ends worse than with no prevention at all.
- A detector that is biased against rare real data does hurt rare data, even at 95% accuracy: the 1% cluster keeps
  0.91 of its weight instead of 0.97, and never goes extinct in 11 seeds instead of 15.

Main findings:
- Any filter that lets a steady stream of real data through prevents collapse. Even a useless detector (50%, plain
  mixing) keeps the 1% cluster at 0.95 of its true weight, against 0.01 with no prevention.
- At the same amount of real data, a 95% detector, mixing in 95% real data and fresh real data perform the same. In
  this setup the value of provenance filtering is simply the real data it lets through.
- Detector accuracy matters little here because half of the web is real. It matters for rare data when the detector's
  errors fall on rare real points (biased detector).
- A real-vs-AI classifier with a hard yes/no rule makes training unstable and destroys rare data. How a detector
  decides matters more than how accurate it is on average.

Runtime: about 2.8 hours of computing in total, 43 minutes on 4 parallel processes.

**Still to do**

- Repeat with less real data on the web (e.g. 10–20% real), where detector quality should matter much more.
- Try a trained detector that keeps each point with its estimated chance of being real, instead of a hard yes/no cut,
  to see whether the swings disappear.
- Compare with the other strategies (quality filtering, verification) at the same real-data budget, and repeat on MNIST.

---

### Update 17 Oct 2026 — Experiment 1 fixes

**What was updated**

| Section of the doc | Was | Now | Why |
|---|---|---|---|
| Testbed 1, real data | 5 clusters, 40/30/20/7/3% | 6 clusters on a circle (radius 5, variance 0.5), 39/30/20/7/3/1%. Rare and typical clusters alternate around the circle. 1,000 training and 10,000 test points per seed. | The doc was out of date; the code already had an extra 1% cluster. |
| Testbed 1, rare vs typical | 7% and 3% | 7%, 3% and 1% | Same as above. |
| Testbed 1, model | GaussianMixture, K = 5 | GaussianMixture, K = 6, full covariance, n_init = 50, the same in every generation | K must match the number of clusters. With few random starts the first model often missed the rarest cluster, so part of its loss happened before any recursion. The first model finds every cluster in 8, 14 and 19 of 20 seeds with 1, 10 and 50 starts. |
| Testbed 1, seeds | 5 | 20 | Rare shares behave like a random walk. With 5 seeds the 7% half-life rested on 3 seeds. |
| Testbed 1, runtime | Seconds | About 2 min per seed (97–148 s). 20 seeds take about 40 min in one process, or about 10 min split over 4 parallel processes. | Measured on the new runs. Most of the time is the exact Wasserstein distance and the 50 random starts. |
| Extra for SQ1 | 1% instead of 5% | 2D: rarest cluster 1% vs 0.5%. MNIST: rare digit 5% vs 1%. | The old sentence only fitted MNIST. |
| Strategy 1 and ★ | "Fresh real samples", not defined | Fresh real data is newly drawn from the true mixture each generation. Optional variant: reuse the original training data instead. | The code reused the same 1,000 training points, which is a different strategy. |
| Metrics, counting | Not defined | A point counts for a cluster only if it lies within 3 standard deviations of that cluster's true centre. All other points are off-distribution, and their share is reported separately. | Points far from every cluster were counted as rare data, so dead clusters looked alive. Even a perfect model has about 1.1% off-distribution points. |
| Metrics, SQ1 | Normalised to generation 0 | Share divided by the true weight (1.0 = perfectly preserved). Half-life: first generation where share / true weight is 0.5 or less. Extinction: first generation where the share is below 0.001 (fewer than 10 of 10,000 evaluation samples). Runs that never get there are censored ("> 100"), and the number of censored seeds is reported. | Normalising to the generation-0 model hid any loss at generation 0. |
| Metrics, noise floor | Real-train vs real-test | Two floors: train floor (1,000 training points vs test) and fresh floor (2,000 new real points vs test). The fresh floor is the fair baseline. | Only the fresh floor has the same sample sizes as the model curve. |
| Metrics, supporting | Wasserstein distance | Exact Wasserstein-2 distance between 2,000 model samples and a fixed set of 2,000 test points | States exactly what is computed. |
| Figures rule | All line plots mean ± std | Rare shares: one thin line per seed plus the median, and survival curves (fraction of seeds in which each cluster is not yet extinct). Mean ± std only for smooth metrics such as the Wasserstein distance. Every figure states n per generation and the number of seeds. | Averaging random walks gave a curve that matched no real run. |
| SQ3 wording | "uncommon data" | "rare data" | Same term everywhere. |

**New results**

No prevention, n = 1,000 per generation, G = 100. Each cell gives the median over seeds, then the mean over seeds
that reached the threshold, then the number of censored seeds (never reached it). "First run" is the old run with 5
seeds and the old settings; its extinction was recomputed with the new threshold but the old counting rule.
"10 starts" is the 20-seed run with all fixes but n_init = 10. "50 starts" is the current run.

Default setting (rarest cluster 1%):

| | 7% cluster | 3% cluster | 1% cluster |
|---|---|---|---|
| Half-life, first run (5 seeds) | 81 (43.7; 2 of 5) | 24 (25.4; 0 of 5) | 4 (3.6; 0 of 5) |
| Half-life, 10 starts | 27 (32.9; 2 of 20) | 27.5 (25.1; 4 of 20) | 3 (5.5; 0 of 20) |
| Half-life, 50 starts | 62 (34.2; 7 of 20) | 11.5 (12.9; 3 of 20) | 5.5 (12.8; 1 of 20) |
| Extinction, first run (5 seeds) | > 100 (–; 5 of 5) | 33 (35.5; 1 of 5) | 2 (2.8; 0 of 5) |
| Extinction, 10 starts | > 100 (69.9; 13 of 20) | 72 (52.8; 7 of 20) | 6 (13.8; 0 of 20) |
| Extinction, 50 starts | > 100 (72.9; 12 of 20) | 59 (44.2; 6 of 20) | 20 (28.1; 2 of 20) |

Final Wasserstein-2 at generation 100 (mean ± std): first run 3.02 ± 1.01, 10 starts 2.85 ± 0.96, 50 starts
2.87 ± 1.09. Fresh noise floor: 0.64.

Rarer setting (rarest cluster 0.5%, other weights rescaled):

| | 7% cluster | 3% cluster | 0.5% cluster |
|---|---|---|---|
| Half-life, 10 starts | 43.5 (31.7; 6 of 20) | 15.5 (12.7; 5 of 20) | 1 (2.1; 0 of 20) |
| Half-life, 50 starts | 63.5 (34.8; 8 of 20) | 38.5 (29.5; 7 of 20) | 2.5 (4.1; 1 of 20) |
| Extinction, 10 starts | > 100 (73.2; 14 of 20) | > 100 (26.8; 10 of 20) | 1 (6.2; 0 of 20) |
| Extinction, 50 starts | > 100 (56.3; 17 of 20) | 71 (38.8; 9 of 20) | 3 (4.7; 3 of 20) |

Final Wasserstein-2 (mean ± std): 10 starts 2.85 ± 0.72, 50 starts 3.20 ± 0.90.

Generation-0 coverage (the first model has a component within 3 std of every true cluster), seeds 0–19. Every miss
is the rarest cluster.

| Random starts | 1 | 10 | 50 |
|---|---|---|---|
| Rarest cluster 1% | 8 of 20 | 14 of 20 | 19 of 20 |
| Rarest cluster 0.5% | 2 of 20 | 9 of 20 | 15 of 20 |

What the numbers say:
- The rarest cluster is lost first in every setting. With 50 starts the 1% cluster dies in 18 of 20 seeds (median generation 20) and the 0.5% cluster in 17 of 20 (median generation 3).
- More random starts mainly change the rarest cluster: with 10 starts the 1% cluster died by generation 6 (median) and in every seed, partly because the first model had already missed it.
- The 3% cluster dies in 14 of 20 seeds and the 7% cluster in 8 of 20. Their half-lives move a lot between runs (for example 27 vs 62 for the 7% cluster), which shows how noisy these random walks are, even with 20 seeds.
- Typical clusters stay close to their true weight and never die with 50 starts.
- The 0.5% cluster is still missed by the first model in 5 of 20 seeds, so in the rarer setting part of the loss is fitting, not recursion.

**Still to do**

- Run the prevention strategies (fresh real data, real-data injection with new and reused data) with 20 seeds and compare them with no prevention.
- Decide whether 20 seeds are enough for the 7% and 3% clusters, whose half-lives vary a lot between runs, or report survival curves as the main result.
- Repeat the setup on MNIST with the same metrics and figure rules.
