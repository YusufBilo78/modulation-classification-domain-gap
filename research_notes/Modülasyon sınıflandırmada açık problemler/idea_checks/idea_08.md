# Idea 8 check: label-free estimation after a domain change (predict each detector's accuracy, then re-estimate the fusion rule)

Checked 2026-12-10. This was a sceptical search. I assumed the idea had been
done and kept that assumption until the search stopped supporting it.

## The idea as proposed

**Question.** After a move from RML2016.10a to a new domain, two things are
asked:

- Does the classifiers' agreement on unlabelled target frames predict their
  target accuracy (agreement-on-the-line)?
- Can the same unlabelled decisions re-estimate a fusion rule whose operating
  points and correlations have moved?

The idea cites Liang et al. for the prediction that both will overestimate
where a physical cue carries the gap, as under a roll-off change.

**First experiment as proposed.**

- **Day one, no training.**
  - The models: the 15 literature checkpoints (5 architectures × 3 seeds),
    with the softmax restricted to BPSK/QPSK/8PSK/16QAM/64QAM. That gives 30
    same-seed, cross-architecture pairs.
  - In-distribution set: RML2016 labels 0–18.
  - Targets: 20,000 frames each, true SNR 0–18 dB. Generator β 0.35, 0.2 and
    0.7; carrier offset ±0.005; multipath; RML22; MIGOU-MOD if its licence
    allows.
  - Fit the probit accuracy and agreement lines. Give each model's label-free
    predicted accuracy and its signed error.
  - Predictions written down first: within 2 points on the noise and channel
    targets, and an overestimate under the β change.
- **Then the bank (shared with idea 4).**
  - Fifteen ICRNNA runs: raw, augmentation and whitening at 33 bins, 5 seeds
    each. Add a cumulant classifier.
  - Rules estimated on the source: majority, Chair–Varshney, Kam–Zhu–Gray and
    logistic stacking. Apply them to 16QAM vs 64QAM and to all five classes.
  - Compare with label-free re-estimates (the spectral meta-learner and
    Jaffe–Nadler–Kluger) and with an oracle fitted on half the labelled
    target frames.
  - Measure P_D, P_F and the conditional correlations on both domains.

## Verdict: partly done

Neither question has been answered on RF data. Each half, though, is an
established method from another field, and its failure modes are already
documented. Two AMC papers from November 2026 come close to the purpose
without doing either half.

**Done elsewhere: the method of the prediction half, and when it fails.**

- **The method.** Agreement-on-the-line and its ALine-S/ALine-D estimators
  (Baek et al., 2206.13089, NeurIPS 2022) predict out-of-distribution (OOD)
  accuracy from unlabelled agreement.
  - The paper evaluates at least 150 models per shift.
  - It finds the agreement line and the accuracy line hold or break
    together.
  - Its mean absolute error is about 5% on shifts where the line breaks
    (Camelyon17, iWildCam).
- **The failure the idea predicts for "noise" is already known, and it goes
  against the idea's own prediction for its noise targets.**
  - Kim et al. (2310.04941, NeurIPS 2024): accuracy- and agreement-on-the-line
    "break for certain shifts, such as CIFAR10-C Gaussian Noise". R² is 0.39
    for accuracy and 0.18 for agreement. The ALine error is 11.99% before
    test-time adaptation and 2.34% after TENT.
  - They restate Miller et al.'s Gaussian theory (2107.04649). Adding
    isotropic noise to data with anisotropic covariance breaks the linear
    trend, as do shifts that change the direction of the mean or the
    covariance.
- **The "spurious or physical cue" caveat is documented, but not by the paper
  the idea cites.**
  - Liang et al. (2305.02995, ICML 2023) report a nonlinear "moon-shaped"
    relation between majority and minority subpopulations. Its curvature
    grows with spurious correlation in training. The paper says nothing
    about an overestimate under a physical-parameter shift.
  - The nearer support is elsewhere:
    - Sanyal et al. (2406.19049): noise and nuisance features can produce
      "accuracy on the wrong line".
    - Salaudeen et al. (2504.00186, TMLR 2025): benchmarks that show the
      line are ones that do not shift the spurious feature.
    - Salaudeen et al. (2510.24884, NeurIPS 2025): aggregating heterogeneous
      OOD examples hides subsets where the line fails.

**Done elsewhere: the fusion half.**

- **Re-estimating a fusion rule from unlabelled local decisions is a classical
  problem in decision fusion itself.**
  - Mirjalily, Luo, Davidson and Bossé, "Blind adaptive decision fusion for
    distributed detection" (IEEE TAES 39(1), 2003). They estimate each local
    detector's false-alarm and miss probabilities on-line from the joint
    statistics of the decisions alone. The estimates are asymptotically
    unbiased under conditional independence, and the fusion centre adapts
    to them.
  - An M-ary extension by Liu, Jeremic and Wong (ICASSP 2007) was seen only
    in a search listing.
- **The ML counterparts.**
  - The spectral meta-learner (Parisi et al., 1303.3257) and Jaffe, Nadler
    and Kluger (1407.7644) assume conditional independence.
  - Jaffe et al. (1510.05830, AISTATS 2016) detect strongly dependent
    classifiers and model them.
  - RBM and energy-based meta-learners (Shaham et al., 1602.02285; Maymon et
    al., 2601.20556, AISTATS 2026) are meant to capture more complex
    dependence.
  - Platanios et al. (1705.07086) estimate accuracy from agreement plus
    logical constraints.

**The AMC neighbours stop short of both halves.**

- **PhyCal (2611.40779, 30 Nov 2026)** does label-free, classifier-agnostic
  conformal calibration of frozen AMC models under channel shift.
  - Its benchmarks are RML22 (high to low SNR), MIGOU-MOD (real
    over-the-air distance shift) and a 2.4 GHz HackRF multipath set. These
    are two of this idea's targets.
  - Its models include MCLDNN, one of the reader's five architectures.
  - It reports that confidence- and pseudo-label-based unlabelled baselines
    fail under steep SNR drops ("low-SNR overconfidence corrupts score
    quantiles and pseudo-labels").
  - It does not estimate accuracy, use agreement between models, or touch
    fusion. Its shifts are within one dataset; none moves RML2016.10a to
    another domain.
- **FuseAMC (2611.05937, Nov 2026)** stacks a CNN and a cumulant classifier
  with logistic regression on RML2016.10a.
  - Under test-time shifts absent from training, fusion "tracks the two
    streams down under every shift rather than repairing it". Carrier offset
    is the most damaging.
  - Under fading, a fixed posterior average (0.505) beats the source-fitted
    combiner (0.470), "whose weights over-trust the CNN once the channel
    changes".
  - This is the "source rule fails under shift" observation, on the reader's
    own source dataset. It does not measure dependence, re-estimate the rule
    or use unlabelled target decisions.
- **Darabi et al. (2611.40117, 29 Nov 2026)** do label-free performance
  monitoring in wireless, but for a foundation-model channel estimator. They
  estimate MSE from held-out pilots, and add drift detection and estimator
  selection. It is regression with a physical reference signal, not
  classification by agreement.

**Not found anywhere:**

- agreement- or accuracy-on-the-line, ATC, DoC or any other label-free
  accuracy estimator tested on modulation classification, RF fingerprinting
  or any other RF classifier;
- the spectral meta-learner, Jaffe–Nadler–Kluger, Dawid–Skene or blind
  adaptive fusion applied to deep AMC classifiers;
- conditional error correlation between AMC classifiers measured before and
  after a domain change.

The novelty is the RF application plus a physically controlled test of
*when* the line breaks. The methods are not new.

## Searches run

**arXiv, through the helper (77 queries).** Relevant hits are noted after each
query; "0" means the engine returned nothing. The engine ANDs all words, so
long queries often return nothing.

1. `"agreement-on-the-line"` — 31 hits. Relevant: 2206.13089, 2310.04941, 2404.01542, 2311.11096. None is RF.
2. `"agreement on the line" wireless` — 0
3. `"accuracy on the line" "modulation classification"` — 0
4. `"modulation classification" "without labels" accuracy estimation` — 0
5. `"modulation recognition" "unsupervised accuracy estimation"` — 0
6. `"agreement-on-the-line" signal` — 0
7. `agreement line out-of-distribution accuracy prediction radio` — 0
8. `"modulation classification" "accuracy estimation" unlabeled` — 0
9. `"modulation recognition" "performance prediction" "distribution shift"` — 0
10. `"unsupervised accuracy estimation" wireless` — 0
11. `modulation classification out-of-distribution accuracy unlabeled` — 0
12. `modulation recognition accuracy estimation without labels` — 4 hits, none RF
13. `wireless classifier performance estimation distribution shift unlabeled` — 0
14. `RF fingerprinting out-of-distribution performance prediction` — 0
15. `spectral meta-learner` — **1303.3257**. No RF use.
16. `unsupervised ensemble learning dependent classifiers` — **1510.05830**, **2601.20556**, 1810.06376, 1906.09356. None RF.
17. `"unsupervised ensemble" modulation` — 0
18. `"modulation classification" "domain shift" "error correlation"` — 0
19. `"modulation classification" ensemble "distribution shift"` — 0
20. `"decision fusion" "distribution shift" unlabeled` — 0
21. `modulation classification unlabeled target accuracy prediction` — 2012.07297 (source-free adaptation, not RF)
22. `"label-free" "modulation classification"` — 2608.28865. "Label-free" there means features, not label-free evaluation.
23. `"label-free" "modulation recognition"` — the same paper
24. `"automatic modulation" "performance estimation"` — 0
25. `"RF fingerprinting" "without labels" accuracy` — 0
26. `"wireless" "agreement" "out-of-distribution" "accuracy" ensemble` — 0
27. `deep ensemble modulation classification out-of-distribution` — 2503.04142 (deep-ensemble uncertainty for AMC; no accuracy prediction)
28. `disagreement modulation classification domain shift` — 0
29. `RF fingerprinting unsupervised model selection domain shift` — 0
30. `wireless deep learning performance monitoring distribution shift without labels` — 0
31. `modulation classification test-time adaptation` — 83 hits; the top 10 are off-topic
32. `"modulation classification" "uncertainty" "distribution shift"` — 0
33. `"modulation recognition" ensemble agreement` — 0
34. `cooperative spectrum sensing decision fusion unknown local performance expectation maximization` — 0
35. `blind decision fusion unknown sensor reliability` — 0
36. `decision fusion unsupervised estimation of local detector probabilities` — 0
37. `Dawid-Skene spectrum sensing` — 0
38. `decision fusion unknown local detection probabilities` — 3 hits, none relevant
39. `unsupervised decision fusion sensor` — 3 hits, none relevant
40. `fusion rule without knowledge of local sensor performance` — 0
41. `cooperative spectrum sensing unknown sensor reliability` — 0
42. `estimating accuracy from unlabeled data agreement rates` — 0
43. `Platanios estimating accuracy unlabeled` — **1705.07086**
44. `estimating the accuracies of multiple classifiers without labeled data` — **1407.7644**, 1510.05830, 1303.3257
45. `predicting out-of-distribution error disagreement ensemble` — 7 hits, none relevant
46. `"accuracy-on-the-line"` — 69 hits. Relevant: **2504.00186**, **2510.24884**, **2406.19049**, 2310.04941. None RF.
47. `unsupervised ensemble spectrum sensing` — 0
48. `unsupervised ensemble learning wireless` — 0
49. `label-free model evaluation time series distribution shift` — 1 hit, not relevant
50. `unsupervised accuracy estimation domain shift ensemble classifiers dependent` — 0
51. `agreement out-of-distribution performance estimation sensor signals` — 0
52. `"disagreement-on-the-line"` — 2301.13371 (theory, random features)
53. `error correlation ensemble members distribution shift` — 0
54. `unsupervised ensemble learning distribution shift dependent classifiers` — 0
55. `ensemble diversity under distribution shift` — 40 hits; none RF, none measuring correlation
56. `correlated errors models distribution shift` — 105 hits; the top 10 are off-topic
57. `fusion classifiers dependent errors unlabeled` — 0
58. `radar target recognition domain shift accuracy estimation unlabeled` — 2511.04219 (active adaptation, mmWave activity recognition)
59. `unsupervised performance estimation wireless deep learning` — 11 hits, none relevant
60. `label-free performance estimation wireless` — **2611.40117**
61. `out-of-distribution accuracy estimation signal classification` — 11 hits, none relevant
62. `average thresholded confidence wireless` — 2609.20765 (calibrated multi-label RF fingerprinting; not accuracy estimation)
63. `model monitoring automatic modulation classification drift` — 0
64. `cooperative modulation classification decision fusion` — **2611.05937**
65. `distributed modulation classification fusion center` — 2 hits, none relevant
66. `modulation classification multiple receivers fusion unknown reliability` — 0
67. `ensemble modulation classification cross-domain fusion` — 0
68. `"RF fingerprinting" disagreement ensemble` — 0
69. `"zero-label" modulation` — 5 hits, none RF
70. `roll-off factor mismatch modulation classification deep learning` — 0
71. `RML22 dataset modulation` — 2504.08504, 2408.07247 (users of RML22)
72. `MIGOU-MOD` — 0
73. `RML22 realistic dataset generation wireless modulation classification` — 0 (the RML22 paper is not on arXiv)
74. `MIGOU over-the-air modulation dataset` — 0
75. `weak supervision label model distribution shift` — 24 hits; 2604.05002 not read
76. `unsupervised ensemble classifiers covariate shift accuracies` — 0
77. `spectral meta-learner distribution shift` — 0

**Full-text checks ("find").**

- **2611.40779 (PhyCal).**
  - Its 12 unlabelled baselines are all conformal calibrators: WCP, CPCS,
    TransCal, doubly robust, QTC, ECP, OT-CP, PseudoCal and SFCP. None is an
    accuracy estimator.
  - Table III lists its shifts: RML22 at 10–18 dB against −6–0 dB; a
    MIGOU-MOD over-the-air distance shift; a HackRF multipath set.
  - The failure-mode quotation in the verdict comes from Section IV-B.
- **2611.05937 (FuseAMC).** The Table V shift study and the "over-trust"
  quotation.
- **2206.13089 (Baek et al.).** ALine-S and ALine-D (ALine-D needs at least 3
  models); "≥ 150 models for each shift"; the MAE of about 5% where the line
  does not hold.
- **2310.04941 (Kim et al.).** The Gaussian-noise failure, the R² values and
  the 11.99% → 2.34% ALine error; Miller et al.'s isotropic-noise condition.

**Web searches (3 of the 5 allowed).**

1. Agreement- or accuracy-on-the-line with modulation or RF classification.
   Only the general ML papers came back; nothing on RF.
2. Blind adaptive decision fusion (Mirjalily, Luo, Davidson). Found the IEEE
   TAES 2003 paper and the McMaster M-ary follow-up (Liu, Jeremic and Wong,
   ICASSP 2007 and a 2007 MSc thesis).
3. Estimating accuracy without target labels for modulation classification or
   RF fingerprinting. Only adaptation papers came back (source-free,
   test-time and pseudo-label adaptation); no accuracy estimation.

## Closest works

| arXiv / ref | Title, authors, year | What it did | How idea 8 differs |
|---|---|---|---|
| 2206.13089 | Agreement-on-the-Line: Predicting the Performance of Neural Networks under Distribution Shift. Baek, Jiang, Raghunathan, Kolter, 2022 (NeurIPS) | Shows that the ID-vs-OOD agreement line matches the accuracy line whenever the accuracy line holds. ALine-S/ALine-D predict OOD accuracy without labels. Image and text benchmarks, at least 150 models per shift | The method the idea would apply. Never tested on RF; the idea has 15 models with clustered ID accuracy |
| 2310.04941 | Test-Time Adaptation Induces Stronger Accuracy and Agreement-on-the-Line. Kim, Sun, Baek, Raghunathan, Kolter, 2024 (NeurIPS) | Both lines break under CIFAR10-C Gaussian noise (R² 0.39 / 0.18); TENT restores them (ALine error 11.99% → 2.34%) | Already predicts that noise-type shifts break the line, against the idea's "within 2 points on noise targets". The RF analogue of "TTA restores the line" (does a whitening front end?) is open |
| 2107.04649 | Accuracy on the Line. Miller et al., 2021 (ICML) | Strong ID–OOD accuracy correlation across many shifts. A Gaussian theory says shifts that change the covariance or the direction of the mean break it | Gives a physical prediction that RF can test: a change of roll-off changes the frame covariance (spectral envelope) |
| 2305.02995 | Accuracy on the Curve. Liang, Mao, Kwon, Yang, Zou, 2023 (ICML) | Nonlinear "moon-shaped" relation under subpopulation shift; its curvature grows with spurious correlation | Cited by the idea for an "overestimate" prediction it does not make. Better support: 2406.19049, 2504.00186, 2510.24884 |
| 2406.19049 | Accuracy on the wrong line. Sanyal, Hu, Yu, Ma, Wang, Schölkopf, 2024 | Noise and nuisance features can make ID and OOD accuracy negatively correlated | The closest general-ML statement of the "physical nuisance cue" mechanism. No RF |
| 2504.00186, 2510.24884 | Salaudeen et al., 2025 (TMLR; NeurIPS) | The line appears when the benchmark does not shift the spurious feature; aggregation hides subsets where it fails | Reporting needs per-SNR-band results, not only a pooled 0–18 dB number |
| 1303.3257 | Ranking and combining multiple predictors without labeled data. Parisi, Strino, Nadler, Kluger, 2014 (PNAS) | Spectral meta-learner: ranks binary classifiers by balanced accuracy and combines them, assuming conditional independence | Never applied to RF; independence is violated by the measured error correlation near 0.8 |
| 1407.7644 / 1510.05830 | Jaffe, Nadler, Kluger (2014); Jaffe, Fetaya, Nadler, Jiang, Kluger (AISTATS 2016) | Label-free estimation of accuracies via spectral and tensor methods; the 2016 paper detects strongly dependent groups and models them | The candidate re-estimator. Never applied to RF or to a domain change |
| 1602.02285, 2601.20556 | Shaham et al. 2016; Maymon, Buznah, Shaham 2026 (AISTATS) | RBM and deep energy-based unsupervised ensembles for dependent learners | Alternatives for strongly dependent members. Not RF |
| 1705.07086 | Estimating Accuracy from Unlabeled Data: A Probabilistic Logic Approach. Platanios, Poon, Mitchell, Horvitz, 2017 | Accuracy from agreement plus logical constraints, within a few percent | Same goal, ML data only |
| IEEE TAES 39(1):34–52, 2003 (not on arXiv) | Blind adaptive decision fusion for distributed detection. Mirjalily, Luo, Davidson, Bossé | On-line estimation of local P_F and P_M from joint decision statistics alone; adaptive Chair–Varshney-type fusion; asymptotically unbiased under conditional independence | **The decision-fusion literature already re-estimates the fusion rule without labels.** New in idea 8: DNN local detectors with strong, shift-dependent dependence |
| 2611.40779 | PhyCal: Physics-Informed Unlabeled Conformal Calibration for AMC Under Channel Shift. Zhang, Zhou, Zhang, Li, 2026 | Label-free conformal calibration of frozen AMC models (ResNet-18, MCLDNN, CSPMNet). Shifts within RML22, MIGOU-MOD and a HackRF multipath set; 12 unlabelled baselines; reports that confidence and pseudo-label methods fail under SNR drops | Closest AMC work in purpose: it controls coverage, not accuracy, and uses no agreement between models and no fusion. The targets and one architecture overlap |
| 2611.05937 | Deep Meets Classical: FuseAMC. Yin et al., 2026 | CNN plus cumulant classifier with a logistic stacker on RML2016.10a. Under test-time shifts, fusion "tracks the two streams down"; under fading the source-fitted stacker is worse than a fixed average (0.470 against 0.505) | Shows the source rule failing on the reader's source dataset. No dependence measurement, no re-estimation, no unlabelled target decisions |
| 2611.40117 | Label-Free Performance Monitoring of Wireless Foundation Models. Darabi, Jalali, Erol-Kantarci, Tabassum, 2026 | Label-free MSE estimation, drift detection and estimator selection for channel estimation in O-RAN | Wireless label-free monitoring, but regression against pilots, not classification by agreement |

## What remains open

1. **No RF test of agreement-on-the-line or of any label-free accuracy
   estimator.** RF is unusual here because the shift can be dialled one
   physical parameter at a time (β, carrier offset, multipath, SNR). That
   allows a direct test of Miller et al.'s condition: the line should break
   for shifts that change the frame covariance (roll-off) more than for
   others. Image benchmarks can only approximate this.
2. **Does an input front end restore the line?** Kim et al. show that
   test-time adaptation restores it under image noise. Whether a fixed,
   physics-motivated front end does the same is untested. Spectral whitening
   removes the envelope, the nuisance a β change moves.
3. **Blind fusion with deep local detectors.** Blind adaptive fusion (2003)
   and the spectral meta-learner and Jaffe methods are understood under
   independence or a group-dependence model. Not found anywhere:
   - how they behave when the local detectors are networks whose errors
     correlate at about 0.8;
   - whether that correlation itself changes across a domain change.
4. **Source rule against re-estimated rule against fixed rule, on RF.**
   FuseAMC shows the source-fitted stacker losing to a fixed average under
   fading. No one has re-estimated the rule without labels or measured
   P_D, P_F and the conditional correlations on both domains.

## Feasibility for this reader

**Data.**

- RML2016.10a and the reader's own generator are in hand. `SyntheticDomain`
  takes `beta` and `cfo_norm`, and `modem.py` has an exponential-profile
  Rayleigh `multipath`.
- RML22 is regenerable from public code (github.com/venkateshsathya/RML22).
  It has 10 classes and 128 samples, and includes the five shared classes.
- MIGOU-MOD is on Mendeley with 128-sample frames. Its licence and samples
  per symbol are still unverified.

**Compute.**

- Day one is inference only: 15 checkpoints on a few hundred thousand
  frames, minutes on one Colab GPU or the laptop.
- The bank is 15 ICRNNA trainings at 128 samples, about a day of Colab GPU.
  `train_backbone.py` already saves checkpoints; `compare_methods.py` would
  need the same.
- Everything else runs on CPU.

**Code.**

- Already in the repository: `tools/binary_fusion.py` (Chair–Varshney and
  Kam–Zhu–Gray with split estimation) and `tools/vote_analysis.py`.
- To add:
  - ALine-D: a linear regression on probit-transformed agreements. Reference
    code: github.com/kebaek/agreement-on-the-line.
  - The spectral meta-learner: the leading eigenvector of the decision
    covariance, a few lines.
  - The Jaffe et al. 2016 dependent model: more work.
  - Mirjalily et al.'s moment equations: short, and standard in decision fusion
    them.

**Fit with decision fusion.** Good. Blind adaptive fusion is that field's
problem, and P_D, P_F and conditional correlation are his quantities.

**The most likely ways the first experiment would mislead, most likely
first.**

1. **The SNR axis would be the shift.**
   - The in-distribution set is RML2016 labels 0–18. By the reader's own
     measurement, true per-sample SNR there is about 2 × label + 2.4 dB, so
     about 2–38 dB for PSK. QAM16 and QAM64 sit another +9.5 and +15 dB
     higher.
     - *2026-12-21 (`QAM_FLOOR_2016.md` §5): on the file the line is an
       extrapolation above label +4 for the QAMs and +10 for PSK. There the
       measured SNR stops near 20 dB, while the same estimator keeps rising on
       a numpy replica of the published generator; the cause is unknown. If it
       is real noise, those frames sit near 20 dB; if it is out-of-band
       content counted as noise, their true SNR is higher than read.*
   - The targets are drawn at true SNR 0–18 dB.
   - The "noise" target is therefore mainly a large, class-dependent SNR
     drop, and every target inherits it. Agreement-on-the-line would then
     be tested on an SNR shift, not on a domain change.
   - Fix: put source and target frames on one *measured* SNR axis (the
     estimator reads −13…+18 dB), match the distributions, and report per
     band.
     - *2026-12-21 (`QAM_FLOOR_2016.md` §5): the top of this window is in the
       file, not in the estimator. On frames from a numpy replica of the
       published generator the same estimator keeps rising, to 42–58 dB at
       label 18 (QPSK to QAM64, seed 0). The file's measured SNR stops near 20
       dB from label +4 for the QAMs and from +10 for PSK; the cause is
       unknown.*
2. **Too few models, too close together.**
   - Baek et al. fit their lines on at least 150 models. Here there are 15.
     The top four are within about 1.25 points in-distribution, and only 30
     same-seed pairs share ID frames.
   - The slope of the probit line is then barely identified.
   - The "within 2 points" prediction can be met by the null predictor
     (target accuracy = ID accuracy) whenever the shift does not bite. The
     2016 gap was only 0.948 → 0.920 in the method table.
   - Fix:
     - Report the null predictor, ATC and DoC next to ALine-D.
     - Bootstrap over frames and over subsets of the models.
     - Widen the ID range cheaply: data-fraction runs and early-epoch
       checkpoints. The idea already lists these as a fallback; they should
       be in the first run.
3. **The written-down prediction for noise runs against the literature.**
   - Gaussian noise is the textbook case where the line breaks (Kim et al.;
     Miller et al.'s theory). Expect a weak line on noise and multipath
     targets, not a 2-point fit.
   - The β prediction ("overestimate") rests on the 2018 envelope result.
     On 2016, whitening did not close the gap and augmentation did, so the
     envelope may not be the cue there. Write both outcomes down.
4. **The label-free fusion estimators would fail by construction.**
   - The spectral meta-learner, Jaffe 2014 and Mirjalily et al. assume
     conditional independence. Jaffe 2016 assumes a group structure.
   - Five seeds of one front end are near-copies, and the measured error
     correlation is about 0.8. The rank-one structure then collapses, so a
     failure says nothing about the domain change.
   - Fix: measure the conditional correlations on target first, form at
     least three groups with genuinely different inputs (raw network,
     whitened network, cumulant classifier), and report each estimator's
     error against the measured correlation.
5. **Restricting an 11-class softmax to 5 classes changes the decision
   rule.** Mass that went to AM-SSB, WBFM and the other dropped classes is
   redistributed. Check against the five-class ICRNNA from the bank before
   reading anything into the literature checkpoints.
6. **Pooling 0–18 dB hides failures.** Salaudeen et al. show that aggregation
   masks subsets off the line. Report per SNR band and per class pair; the
   QAM pair is where 2016's errors live.

## Rewritten question

**Primary (prediction).** Take a pool of AMC classifiers trained on
RML2016.10a. Move them to generator frames in which exactly one transmitter
or channel parameter changes: RRC roll-off β, carrier offset, multipath or
SNR. Place source and target on one *measured*-SNR axis. Then:

- Does agreement-on-the-line hold?
- Does it break only for the parameter that changes the frame covariance
  (β), as Miller et al.'s Gaussian theory predicts?
- Does a spectral-whitening front end, which removes that envelope, restore
  the line, the way test-time adaptation restores it under image noise
  (Kim et al., 2024)?

**Secondary (fusion, decision fusion).** Take the same pool's 16QAM
against 64QAM decisions on the target.

- How close do *blind* estimates of each local detector's P_D and P_F come
  to the labelled values?
  - The estimators: Mirjalily et al.'s moment method (conditional
    independence) and Jaffe et al.'s 2016 dependent-classifier model.
  - Plot each estimate's error against the measured conditional
    correlation.
- Does a rule re-estimated from those blind estimates beat the
  source-estimated rule and the fixed majority on the target?

**Minimal first run.**

- **Models.** The 15 literature checkpoints plus about 10 cheap
  wide-accuracy runs (data fractions and early epochs). Inference only, plus
  under an hour of training.
- **Data.**
  - Source: RML2016 frames in measured-SNR bands that the target matches.
  - Targets: β ∈ {0.2, 0.35, 0.7}, carrier offset ±0.005, multipath, each at
    the matched measured SNR.
  - 400 frames per class per band.
- **Reported.**
  - R² of the accuracy and agreement lines per target.
  - The ALine-D signed error against the null, ATC and DoC predictors, with
    bootstrap intervals.
  - All of it repeated for the whitened ICRNNA bank once trained.
- **Pre-registered outcomes.**
  - (a) The line holds under carrier offset and SNR and breaks under β; or
  - (b) it breaks under noise as in CIFAR10-C.
  - Either way: whitening restores it, or does not.
  - Every outcome is new for RF. Outcome (b) would replace the idea's
    "within 2 points" prediction.

## Sources (web)

- [Mirjalily, Luo, Davidson, Bossé, "Blind adaptive decision fusion for distributed detection", IEEE TAES 2003 (author PDF)](https://www.ece.mcmaster.ca/~davidson/pubs/Mirjalily_etal_Blind_Adaptive_Decision_Fusion.pdf)
- [McMaster publication page for the same paper](https://www.ece.mcmaster.ca/~davidson/pubs/adapt_decision_fusion.html)
- [Liu, "Optimal Distributed Detection of Multiple Hypotheses Using Blind Algorithms", McMaster MSc thesis 2007 (search listing only, not read)](https://macsphere.mcmaster.ca/items/966e7d19-c9a9-4fee-af18-688cc65fab35)
- [Agreement-on-the-Line, arXiv 2206.13089](https://arxiv.org/abs/2206.13089)
- [Accuracy on the Line, arXiv 2107.04649](https://arxiv.org/pdf/2107.04649)
- [Demystifying Disagreement-on-the-Line, arXiv 2301.13371](https://arxiv.org/pdf/2301.13371)
- RF adaptation papers returned by web search 3, which are adaptation rather than estimation:
  - [arXiv 2512.16648](https://arxiv.org/html/2512.16648v1)
  - [arXiv 2404.08566](https://arxiv.org/abs/2404.08566)
  - [arXiv 2403.04036](https://arxiv.org/pdf/2403.04036)
