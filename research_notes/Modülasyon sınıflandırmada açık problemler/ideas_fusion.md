# Research ideas: decision fusion and detection theory

Written 10 December 2026, from `00_project_context.md`, the twelve digests in
`digests/`, and the full text of `fusion_cooperative_uncertainty.md` (sections
1, 2, 6 and 7, open problems, ideas A–M). A few entries were checked in the
full topic files where a digest was too short: MAMR-IQ in
`wideband_multisignal_nextgen.md`, Hanna et al. in
`robustness_adversarial_lowsnr.md`, Aljarrah and Alsusa in
`openset_fewshot_incremental.md`, and the Bayes-error estimators in
`theory_interpretability_hybrid.md`. The repository's own
`BINARY_FUSION_2016.md` and `VOTE_2016.md` were read so that the ideas start
where that work stopped. No web tools were used.

**Conventions.**
- "Finding N" means the reader's own numbered result in
  `00_project_context.md`. It is not a literature source.
- Sources are cited by arXiv id or venue, as they appear in the notes.
- *Inference* marks a claim that no source makes.

**Scope.** Every first experiment runs on RML2016.10a or on the reader's own
generator (`src/modem.py`, `domains.SyntheticDomain`). Following the
2026-10-06 decision, there is no 2018 work.

**Rules common to all six.**
- Every number carries the count of decisions behind it.
- Fusion rules are estimated on frames they do not score.
- Trainings pass the convergence test `best_epoch + patience <= ceiling`.
- On RML2016.10a the SNR is quoted as a *label*, and two classes are never
  compared at one label as if their SNR were equal (finding 4). On the
  generator the SNR is the true per-sample SNR.

## The six at a glance

| # | the question in one line | data | trains? | GPU | develops notes idea |
|---|---|---|---|---|---|
| 1 | How much of a second receiver's gain do shared symbols remove at 16 symbols? | generator | 3 short runs | hours | A; wideband (c)1 |
| 2 | Does a Wald test on a deep classifier's window log-ratios meet its promised error? | RML2016 checkpoints, then generator | none, then ~10 short runs | a day | H; surveys (c)4 |
| 3 | How many labelled frames does M-ary correlated fusion need, and is sparse dependence enough? | saved 99,000 decisions | no | none | B, D |
| 4 | Does a fusion rule survive a domain change, and can it be re-estimated without labels? | RML2016 → generator (RML22 optional) | 15 runs | a day | E; critiques (c)1 |
| 5 | Is the 0.8 error correlation in the data or in the models? | saved decisions, silence flags, cumulants | CPU classifier only | none | C, M |
| 6 | Do several classifiers' "unknown" flags fail together on an unseen modulation? | RML2016, leave-one-class-out | 24 runs | 1–2 days | L, I; open-set (c)2 |

---

## 1. Shared symbols: what a second receiver can and cannot fix at 16 symbols

**Question.** K receivers see the same 16-symbol QAM16/QAM64 burst, each
through its own noise and fading.

- How much of the K-receiver fusion gain does the shared symbol sequence
  remove, for a deep classifier and for the likelihood classifier?
- Can that gain be predicted from a single receiver, by re-noising its own
  frames?

**Why it is open.**
- **The theory is asymptotic.** Ozdemir, Varshney, Su and Drozd (arXiv
  1211.6631) show:
  - sensor observations are independent "if and only if" their symbol
    windows do not overlap;
  - by their Theorem 5, the product-of-likelihoods rule over overlapping
    windows reaches the independent-sensor optimum as N → ∞.

  The size of the loss at finite N is not given. This is open problem 19 of
  the fusion notes.
- **Per-antenna fusion barely helps, and nobody says why.** MAMR-IQ (arXiv
  2605.00849, body):
  - direct voting and weight averaging across antennas "do not exhibit
    significant improvement" over one antenna;
  - stacking the antennas' IQ into one network gains about 6 dB;
  - no spatial correlation is modelled.
- **Receivers with different views gain a lot.** Rashvand et al. (arXiv
  2510.24722): one receiver 41%, six receivers' data centralised 91%, a
  consensus vote "marginally lower".
- **The literature has no correlation model for this.**
  - The wideband notes found no 2025–2026 work that fuses decisions across
    antennas or receivers with a correlation model.
  - Deep classifiers have been compared with the likelihood bound only in
    AWGN (2205.09916, 2001.01395).
  - The distance from the optimum with unknown nuisances and short frames is
    open (theory digest).

**First experiment.**
- **Data.** The reader's generator.
  - Classes and frames: BPSK, QPSK, 16QAM and 64QAM; 128 samples, which is
    16 symbols at 8 samples per symbol (RRC β = 0.35).
  - SNR: true per-sample SNR from 0 to 20 dB in 2 dB steps.
  - Each receiver applies its own uniform phase (`modem.random_phase`),
    eight-tap multipath (`modem.multipath`) and AWGN.
- **Four conditions:**
  - **S** — the same symbols reach K receivers;
  - **S-ρ** — as S, with the multipath taps correlated across receivers at
    ρ ∈ {0, 0.5, 0.9};
  - **T** — K independent symbol sequences from the same emitter (the time
    diversity that K times the frame length would give);
  - **R** — one receiver's noise-free channel output re-noised K times. This
    is the single-receiver diagnostic.
- **Models.** `model_zoo.backbone(4)`, trained on single-receiver generator
  frames with the same impairments.
  - 3 seeds, under the `train_backbone.py` protocol and convergence check.
  - No model ever sees more than one receiver.
- **Likelihood references (CPU).** A matched filter, then sampling at the
  symbol instants with known timing. Two rules:
  - (a) the centralised likelihood, which couples the receivers through
    their shared symbols: Π_n Σ_s p(s) Π_k f(r_kn | h_k s);
  - (b) Ozdemir's product of per-receiver likelihoods, which assumes
    independence: Π_k Π_n Σ_s p(s) f(r_kn | h_k s).

  The channel is given to the reference (a genie), so these are bounds, and
  are stated as such.
- **Fusion of the network outputs.**
  - Rules: majority, Chair–Varshney, Kam–Zhu–Gray at all orders (the code in
    `tools/binary_fusion.py`), and the sum of isotonically calibrated
    log-ratios.
  - Every rule is estimated on separate bursts.
- **Measured, per SNR and K ∈ {1, 2, 3, 4, 8}:**
  - the error rate on the QAM pair;
  - the conditional error correlation between receivers under each
    hypothesis;
  - Chair–Varshney's predicted against realised error;
  - the ratio of the gain under S to the gain under T;
  - the gap between (a) and (b), which is the finite-N version of Theorem 5.
- **Decisions.** 4,000 bursts per hypothesis per SNR, K and condition, so
  8,000 decisions per plotted point. That resolves a 5% error to about
  ±0.25 points (one s.e.).

**Interesting either way.**
- **Spatial gain collapses at high SNR while temporal gain holds.**
  - The QAM error of finding 5 is set by the symbol draw, and no number of
    receivers replaces observation time.
  - That explains MAMR-IQ's flat voting curve.
  - It gives a design rule: for dense QAM, fuse across time, not space.
- **Spatial gain persists.** The network's errors at 16 symbols are noise- or
  nuisance-driven, not symbol-limited.
  - Finding 5's "symbol count" reading then needs revising.
  - The likelihood references say how far the network sits from the optimum
    at finite N, a number the literature lacks.
- *2026-12-21 (`QAM_FLOOR_2016.md`): both branches assume a network near its
  data limit. At 700 training frames per cell it is not: in a replica of the
  2016 generator the 128-sample QAM pair error above 10 dB falls from 10.00% /
  11.43% to 1.39% / 1.26% (replica channel / AWGN) with 8× the frames. More
  frames also brought 8× the gradient updates, and the two are not yet
  separated. Train at 8,000 frames per cell first, or p(s) measures the
  training shortfall rather than the symbol draw.*
- **Either way, condition R matters.** It runs on one receiver and either
  predicts the K-receiver gain, which makes it a diagnostic before
  deployment, or fails to. A failure measures how much of the dependence
  the channel creates.

**Builds on.**
- Finding 5: the 2,421 / 6,443 / 10,431 errors at 16 / 8 / 4 symbols.
- Finding 8: the correlated-decision rules and their code.
- Finding 4: the generator's SNR is exactly defined, so the axis is not a
  label.

**Main risk.** On a clean generator, the four-class network may be nearly
perfect above about 10 dB, leaving nothing to fuse.
- First find the band where one receiver's error is 5–30%.
- Choose impairments under which 16 symbols are genuinely insufficient.
- The genie likelihood is optimistic.
- The direction of the result may look obvious to a detection theorist. The
  contribution is the measured size at N = 16 and the one-receiver predictor.

**Compute.** Three short trainings at 128 samples plus inference on one
Colab GPU; the likelihoods and the fusion run on CPU. About a week.

**Why it outlasts a bigger model.** Shared symbols bound every classifier,
because the bound is in the observation.

---

## 2. A Wald test on a deep classifier: does it keep its promise?

**Question.** Calibrate a deep classifier's outputs on successive 4-symbol
windows into log-likelihood ratios, and sum them in a sequential probability
ratio test.
- Does the realised error meet the nominal α at the predicted average sample
  number?
- Or does the dependence between windows of one signal break Wald's bounds,
  and by how much?

**Why it is open.**
- **Sequential tests for QAM exist, but for likelihoods.** Lin and Kuo
  (Signal Processing, 1997) classify QAM with an SPRT that controls the error
  rate with a variable number of samples.
- **Deep early exits save computation and guarantee nothing.**
  - Verbruggen, Sallouha and Pollin (arXiv 2405.03222) exit along the frame
    width and cut computation by 26% on average, 60% at high SNR.
  - Their journal version, seen in the notes only through snippets, names the
    joint threshold design as the open problem.
  - BEACON (arXiv 2604.08783): confidence-based exits do not capture
    "whether deeper inference can provide a tangible accuracy gain".
  - Kubaty et al. (arXiv 2508.21495): "calibration alone is not
    sufficient".
- **Averaging window decisions is a naive fixed-sample fusion, and it loses.**
  Hanna, Dick and Cabric (arXiv 2106.10543): training on variable lengths
  beats averaging a short-input network's predictions by up to 15%. Nobody
  tried a sequential test instead.
- **The fusion notes found none.** Open problem 20 is sequential deep AMC
  with an error-rate guarantee. Gap §6: "no paper combining Wald-style
  thresholds with a deep modulation classifier".
- *Inference:* Wald's bounds assume independent increments. Windows of one
  burst share phase, fading and the tails of the shaping pulse.

**First experiment.**
- **Stage A, no training, RML2016.10a.**
  - **Models.** The four-class 32-sample networks: 14 seeds, from the
    checkpoints `train_backbone.py` writes. If one is missing, retraining at
    32 samples takes minutes.
  - **The test.**
    - Run the networks on the four disjoint 32-sample windows of each
      128-sample test frame.
    - Form the QAM64-against-QAM16 log-ratio from the two softmax outputs,
      calibrated isotonically on validation windows.
    - Run a truncated SPRT with at most four looks, using Wald thresholds
      for α ∈ {0.2, 0.1, 0.05}, and force a decision at the last look.
  - **Compared with** the fixed 64- and 128-sample networks. Above 10 dB,
    QAM16 recall is 65.9 / 86.7% and QAM64 74.9 / 91.9%.
  - **Also measured:** the correlation of log-ratios between windows of one
    frame, against windows of different frames.
  - **Decisions.** Above 10 dB, 2,100 frames per class and label pooled over
    14 seeds, so 21,000 sequences for the pair.
- **Stage B, generator, GPU.**
  - **Data.** 1,024-sample bursts (128 symbols) of the four classes, with
    random phase, multipath and AWGN at true SNR.
  - **Models.** A 32-sample backbone, plus fixed-length references at 128,
    256 and 512 samples, 3 seeds each.
  - **The test.** An SPRT without truncation, up to 32 windows.
  - **Plotted:**
    - realised error against nominal α, the test's own calibration plot;
    - the average number of windows used, against error, beside the
      fixed-length curve;
    - the average number of windows per class: PSK should stop after one or
      two, QAM should not.
  - **A dependence correction.** Estimate the within-burst correlation of the
    increments, inflate the thresholds by an effective-sample factor, and
    check whether the realised error returns to nominal.
  - **Decisions.** 5,000 bursts per hypothesis per SNR and α; an error near
    1% is then resolved to about ±0.14 points.

**Interesting either way.**
- **The bounds hold.** An ordinary network plus a calibration map gives a
  variable-length AMC with a controlled error rate. Finding 5 becomes a law
  of average sample number per class.
- **The bounds break.**
  - The size of the violation measures the within-burst dependence and the
    miscalibration in the tails.
  - That restates, in detection-theory terms, the mechanism behind BEACON's
    and Kubaty's observations.
  - The dependence correction is then the contribution.

**Builds on.**
- Finding 5 directly: the 32 / 64 / 128-sample checkpoints and their error
  tables.
- Finding 8: successive looks are correlated local decisions in time.
- Finding 4: calibrating per RML label mixes true SNRs, so Stage B moves to
  the generator.

**Main risk.**
- **Four looks are few.** Stage A may show only the violation, because the
  windows of one 128-sample frame share their fading.
- **The tails.** The calibration map must be right exactly where the
  thresholds sit, which is where isotonic regression has the fewest frames.
- **Stage B stays on the generator.** Its networks do not transfer to
  RML2016, so Stage B is a generator result.

**Compute.** Stage A is hours of inference. Stage B is about ten short
trainings, a day of Colab GPU.

**Why it outlasts a bigger model.** Stopping rules and error guarantees apply
to any detector that outputs a score. A larger model improves the per-window
log-ratio but leaves the question unchanged.

---

## 3. M-ary fusion of correlated classifiers: where the dependence lives, and what it costs to estimate

**Question.** Take the eleven-class decisions of correlated classifiers.
- How many labelled frames does a fusion rule that models their dependence
  need before it beats the rule that assumes independence?
- Does modelling dependence only on the class pairs the confusion matrix
  flags get there with an order of magnitude fewer frames?

**Why it is open.**
- **The classical theory is binary and assumes known statistics.**
  Kam–Zhu–Gray (IEEE TAES 1992) and Drakopoulos–Lee (IEEE TAES 1991) treat
  binary decisions with the joint distribution known.
  - The vine-copula rule (arXiv 1803.09350) is binary too.
  - It shows that Chair–Varshney can fall below chance on highly correlated
    decisions.
- **The only multi-class extension found is an application.** Papadopoulos
  (Remote Sensing 18(3):399, 2026) extends Bahadur–Lazarsfeld to M classes
  by encoding them as binary vectors.
- **The fusion survey barely covers M-ary decisions.** The 2026 survey (arXiv
  2611.26442) has a short M-ary section that proposes the confusion matrix
  as the performance measure, and cites one M-ary fusion paper.
- **No source states a sample complexity.** These are open problems 16 and
  17 of the fusion notes.
- **Dependence has structure.**
  - Bugaud (arXiv 2603.17111): 17 vision-language models act as 2.5–3.6
    independent voters.
  - Voting within model families first recovers 18–26 points on the
    questions where the correlated majority errs.
  - Wood et al. (JMLR 2023, arXiv 2301.03962): under 0/1 loss, the effect of
    diversity depends on the label distribution.
- **The reader's own first data point** (`BINARY_FUSION_2016.md`).
  Kam–Zhu–Gray reached the floor with 375 frames per hypothesis, and lost to
  Chair–Varshney with 75 (265 against 222 errors).

**First experiment (CPU, no training).**
- **Data.** `vote_rml2016_ICRNNA_LSTM2_MCLDNN_frames.npz` and the
  five-model file: 99,000 frames with per-frame 11-class decisions and
  softmax outputs, from 3 seeds.
- **Rules.**
  - plurality vote and softmax average;
  - the M-ary independence rule, Σ_i log P(u_i | class) from each model's
    confusion matrix (the M-ary Chair–Varshney);
  - the full joint table: 11³ = 1,331 cells per class for three models;
  - **sparse dependence**: independence except a joint table on the blocks
    the confusion matrix flags ({QAM16, QAM64}, {AM-DSB, WBFM},
    {QPSK, 8PSK}, and the low-SNR sink class);
  - a second-order Bahadur–Lazarsfeld model on one-against-rest encoding, in
    Papadopoulos' style.
- **Learning curve.**
  - Per seed and per label, draw estimation sets of n = 10, 25, 50, 100
    frames per class from the 150 available, and score the remaining frames.
  - Repeat with 200 draws.
  - Above 10 dB, where the detectors are constant, also pool the five labels
    (750 per class per seed) and take n up to 400.
- **Where.** The −8 to +2 dB labels, where the models disagree most: all
  three differ on 12.7–14.4% of frames at −10…−6 dB.
  - Above 10 dB the vote and the "at least one right" ceiling are only 1.2
    points apart (92.34 against 93.56).
  - That band is reported, but a tie there is expected.
- **Measured.**
  - Fused accuracy against n, with its spread over draws.
  - The n at which each dependence model overtakes the independence rule.
  - The number of empty joint cells.
  - The distance to the "at least one right" ceiling and to the cross-fitted
    joint-table floor.
- **Decisions.** 4,950 per label pooled over seeds (450 per class). At
  n = 100 each draw scores 3 seeds × 50 frames × 11 classes = 1,650
  decisions per label.

**Interesting either way.**
- **Sparse dependence matches the full table at about ten times fewer
  frames.**
  - That is a practical M-ary rule for correlated classifiers.
  - Its structure is read off the confusion matrix in advance.
  - It is the concrete answer to the survey's confusion-matrix suggestion.
- **It does not.** The dependence spreads beyond the confusable pairs, for
  example through a shared low-SNR sink.
  - Then low-rank or copula models are needed.
  - The result is still a negative result with a number attached: the frames
    per class required.
- **Either way, the empty-cell count** says whether optimal M-ary fusion can
  be estimated at RadioML sizes at all.

**Builds on.**
- Finding 8: the vote, the binary study, the same saved data and estimation
  protocol.
- Finding 3: errors stay within families, which predicts block structure.
- Finding 4: at one label, QAM64 sits about 5.7 dB above QAM16, so a
  per-label block mixes SNRs.

**Main risk.** The three networks are so alike (error correlation 0.76–0.82)
that every rule may tie within sampling noise.
- Differences may show only at low SNR, and with the five-model set, where
  VT-CNN2 is the diverse but weak member.
- State the band in advance.

**Compute.** CPU only, a few days.

**Why it outlasts a bigger model.** This is about the cost of estimating
dependence. Bigger members become stronger, not less dependent:
- five architectures land within a point of each other (finding 6);
- CNN errors are consistent across architectures in vision (arXiv
  2006.16736).

---

## 4. A fusion rule across a change of domain, re-estimated without labels

**Question.** A fusion rule is a set of operating points and correlations
estimated on one domain. When the domain changes:
- which of those quantities move?
- does the source-estimated rule still beat its best member?
- can the rule be re-estimated from unlabelled target decisions?

**Why it is open.**
- **The fusion community names it.** Abdelkader et al. (arXiv 2611.26442)
  list robust fusion and calibration under "changing wireless conditions" as
  a future direction.
- **The one AMC fusion study under shift stops short.** FuseAMC (arXiv
  2611.05937) finds that under shift fusion "tracks the two streams down",
  carrier offset worst. It measures no dependence and does not re-estimate
  the rule.
- **Label-free calibration has a proven limit, for single classifiers only.**
  PhyCal (arXiv 2611.40779): distribution-free validity without target
  labels is unachievable, and only approximate control is possible.
- **Label-free tools exist but have never been tried on RF.**
  - Parisi et al.'s spectral meta-learner (PNAS 2014, arXiv 1303.3257) and
    Jaffe et al. (arXiv 1407.7644; AISTATS 2016, arXiv 1510.05830, for
    dependent classifiers) estimate member accuracies without labels.
  - None has been applied to RF (fusion notes, open problem 18).
- **Agreement can stand in for labels, except where a spurious cue exists.**
  - Agreement-on-the-line (arXiv 2206.13089) predicts out-of-domain
    accuracy without labels.
  - Liang et al. (arXiv 2305.02995): that prediction overestimates where a
    spurious cue exists.
- **Unmeasured in AMC.** The domain digest lists error correlation between
  detectors under shift as a gap (inference).

**First experiment.**
- **Local detectors.** ICRNNA via `backbone(5)`.
  - Five shared classes, 128 samples, the 2016 `compare_methods.py`
    protocol: ceiling 100, patience 20.
  - Checkpoints must be saved, which `compare_methods.py` does not do now.
  - Three front ends × 5 seeds = 15 trainings:
    - raw input;
    - standard augmentation;
    - whitening at α = 0.75 smoothed over 33 bins, the best width in the
      smoothing study.
  - A fourth detector: a cumulant plus instantaneous-feature classifier
    (`features.py`, SVM or gradient-boosted trees, CPU).
- **Domains.**
  - **Source:** the RML2016.10a test split, 150 frames per class and label
    per seed.
  - **Target:** the generator's fixed set, 400 frames per class and SNR.
  - **Optional second target:** RML22, which has the same format, if its
    licence and classes check out (domain digest (c)2).
- **Rules, estimated on source.** Majority, Chair–Varshney, Kam–Zhu–Gray and
  logistic stacking. Two problems:
  - 16QAM against 64QAM, where the shift bites: cross-domain 16QAM recall
    above 10 dB is 0.770 raw against 0.918 with augmentation;
  - the five-class problem.
- **Rules re-estimated without labels.** The spectral meta-learner and
  Jaffe–Nadler–Kluger, on unlabelled target decisions.
- **Oracle.** A rule estimated on half the labelled target frames.
- **Measured.**
  - Each detector's P_D, P_F and pairwise conditional correlations, on
    source and on target.
  - The fused target error of every rule.
  - Whether the members' agreement on the target predicts their target
    accuracy.
- **SNR bands.** Bands are formed from one blind per-frame SNR estimate
  computed the same way on both domains, not from RML labels (finding 4).
- **Decisions.** The target QAM pair at ≥ 10 dB is 4,000 per seed, 20,000
  over 5 seeds; the source pair at labels ≥ 10 dB is 1,500 per seed.

**Interesting either way.**
- **The source rule survives.** Fusing different front ends is a cheap
  robustness measure, and the conditional correlations are portable even
  when the accuracies are not.
- **The source rule fails and the label-free re-estimate recovers it.** That
  is the first RF use of unsupervised ensemble estimation, and a practical
  answer to the survey's open direction.
- **Both fail.** The dependence changes under shift in a way that label-free
  methods, which assume a dependence model, cannot see. That is a measured
  limit for fusion, matching PhyCal's impossibility result for calibration.
- **Raw against whitened input.** Whether these detectors decorrelate at all
  is new: they read different representations of the same frame.

**Builds on.**
- Findings 1 and 2: whitening, augmentation, the generator as second domain,
  the 2016 method table.
- Finding 8: the fusion rules and their code.
- Finding 4: SNR axes that differ between domains.

**Main risk.** The 2016-to-generator gap is small: raw input scores 0.948
in-domain and 0.920 cross-domain above 10 dB.
- The rule may survive trivially. The QAM pair and the RML22 target are there
  to make the shift bite.
- The label-free estimators assume either conditional independence or one
  specific dependence model. A correlation near 0.8 violates both, so they
  may fail for that reason alone.

**Compute.** 15 trainings at 128 samples, about a day of Colab GPU.
Everything else runs on CPU.

**Why it outlasts a bigger model.** Whether a rule carries over between
domains does not depend on how large its members are. Larger pretrained
encoders still encode the acquisition (arXiv 2611.15566), so the shift
remains.

---

## 5. Data-shared or model-shared? Conditional independence given what the frame contains

**Question.** Condition on an observable property of the frame:
- silence in the WBFM/AM-DSB source audio;
- or the empirical constellation statistics of the 16 QAM symbols.

Given that property, are the three networks' errors conditionally
independent?
- **If yes,** the 0.8 correlation is in the data, and no new detector that
  reads the same frame can remove it.
- **If no,** a detector that reads something else can.

**Why it is open.**
- **No AMC paper reports error correlation.** This is open problem 15 of the
  fusion notes. Separating data-shared from model-shared error is open
  problem 24 (inference).
- **FuseAMC (arXiv 2611.05937).**
  - CNN and cumulants are complementary by SNR, and fusing them gains
    +3.2 points.
  - The QAM16/QAM64 and WBFM/AM-DSB errors survive the fusion.
  - It measures no correlation, and its CNN is the weaker member at high
    SNR (76.2 against 84.3% at ≥ 6 dB).
- **Consistent errors across architectures are known from vision.** Geirhos
  et al. (arXiv 2006.16736) find them; Klein et al. (arXiv 2507.06645) show
  error consistency needs bootstrap intervals.
- **No AMC dataset has a Bayes-error estimate** (theory digest). Estimators
  exist in arXiv 2202.00395 and arXiv 2505.20761, the second showing that
  isotonic calibration is required.
- **The defects are observed but not counted.** The CSP Blog (2020) says
  WBFM "appears to be a tone" and AM-DSB is "essentially a sine wave".
- **Theory takes the correlation as given.** Kam–Zhu–Gray treats correlation
  as a given number. The fusion notes (§7, inference 4) name its *source* as
  the gap.

**First experiment (CPU, except one script run on Colab).**
1. **Silence flags.** Run `src/wbfm_silence.py`, which is already written
   (Colab task `wbfm_silence_2016`, CPU). It flags each WBFM and AM-DSB
   frame as a bare carrier or as modulated, against its own noise.
2. **QAM statistics.** For QAM16/QAM64 frames, compute model-free per-frame
   statistics with `features.py`: normalised |C42|, |C40|, and an amplitude
   histogram. Bin them into quintiles within each hypothesis.
3. **Correlation within strata.** In each stratum and hypothesis, compute the
   three networks' pairwise error correlation with bootstrap intervals, at
   ≥ 10 dB and at −4…0 dB.
4. **A detector that reads something else.** Train a cumulant plus
   instantaneous-feature classifier (`features.py`, SVM or gradient-boosted
   trees) on the same split and seeds. Add it as a fourth local detector and
   measure its conditional correlation with each network, stratum by
   stratum.
5. **Fuse.** Majority, Chair–Varshney, Kam–Zhu–Gray at all orders, and
   **Chair–Varshney per stratum**. The last needs P_D and P_F per detector
   per stratum: 2 numbers per detector per stratum, against Kam–Zhu–Gray's
   8 cells per hypothesis.

- **Decisions.** 4,500 per pair at ≥ 10 dB (2,250 per hypothesis), and
  2,700 per pair at −4…0 dB. Every stratum is reported with its own count.

**Interesting either way.**
- **The correlation vanishes within strata.**
  - The dependence is a latent-class effect of the data.
  - A Chair–Varshney rule conditioned on a statistic the fusion centre can
    compute itself is near-optimal with few parameters, which sidesteps the
    estimation cost of Kam–Zhu–Gray.
  - The WBFM ceiling becomes "silent fraction × N frames", an error bar on
    the ~92%. Finding 9 moves from preliminary to quantified.
  - It also explains why FuseAMC's two confusable pairs survive fusion.
- **The correlation persists.**
  - The networks share a learned decision beyond what the data forces, which
    is the shortcut reading of finding 1.
  - A detector with a different input should then decorrelate, and step 4
    measures whether it does.
  - The fusion gain becomes predictable from the measured conditional
    correlation before any rule is fitted.

**Builds on.**
- Finding 8 directly.
- Finding 9: the silence test.
- Finding 5: the QAM symbol statistics.
- Finding 6: five architectures within a point is what data-shared error
  predicts.

**Main risk.** The frame statistic may be a weak proxy, leaving the
correlation partly explained and the result ambiguous.
- For QAM, stratifying by C42 is itself a detector, so "explained by C42" is
  not the same as "irreducible". Irreducibility needs the likelihood, which
  is idea 1's generator reference.
- Frames put in the wrong stratum leak correlation. The silence thresholds
  are taken from the other class's 99th percentile.

**Compute.** CPU. The feature classifier takes minutes; `wbfm_silence.py`
needs the pickle on Colab.

**Why it outlasts a bigger model.** This is a property of the data. A larger
model trained on these frames meets the same silent carriers.

**Suggested order.** Run this one first. It is the cheapest, it is the step
`BINARY_FUSION_2016.md` itself names next, and its answer changes how ideas
1, 3 and 6 should be read.

---

## 6. Correlated "unknown" flags: can several classifiers detect a modulation none has seen?

**Question.** A modulation none of the classifiers was trained on arrives.
- Are their "unknown" flags conditionally independent given that it is
  unknown?
- Or does the shared family sink make them all accept it with confidence, on
  the same frames?
- Does disagreement between the classifiers detect what each one's own
  uncertainty misses?

**Why it is open.**
- **Routing and detectability are different things.** OSCAL (arXiv
  2611.40870), one seed and one model:
  - unseen 8PSK goes 98.8% to QPSK, with a per-class AUC of 46.99;
  - once QPSK is held out as well, the same class scores 89.63.
- **Uncertainty misses some held-out classes entirely.** PRISM-AMC (arXiv
  2611.06066), MC-dropout leave-one-class-out on over-the-air MIGOU:
  - the average AUROC is 0.696;
  - WBFM, GFSK, QAM16, AM-SSB and AM-DSB score 0.48–0.54;
  - the authors call for combining uncertainty with feature-space novelty.
- **One fusion of out-of-distribution detectors exists, without
  dependence.** Aljarrah and Alsusa (arXiv 2611.25304) fuse two GMM detectors
  sequentially inside one network and do not analyse their dependence.
- **Open-set cooperative classification is named as open.** Zheng et al.
  (arXiv 1909.06031).
- **The detection theory exists.** Censoring sensors (Rago, Willett and
  Bar-Shalom) and fusion of censored dependent data (He and Varshney, arXiv
  1503.07826) model detectors that report only when they have something to
  say.
- **The open-set notes found nothing.** "Fusion of correlated
  unknown-detectors has not been analysed with detection theory"
  (inference). Vaze et al. (arXiv 2110.06207) predict near-tied open-set
  behaviour for closed-set ties.

**First experiment.**
- **Data and protocol.** RML2016.10a under the `train_backbone.py` protocol.
- **Models.** ICRNNA, LSTM2 and MCLDNN (`literature_models.py`), 2 seeds,
  each trained with one class held out.
- **Held-out classes, fixed in advance** from finding 3's family map:

  | held out | expected sink |
  |---|---|
  | 8PSK | QPSK |
  | QAM64 | QAM16 |
  | WBFM | AM-DSB |
  | GFSK | CPFSK |

  AM-SSB is excluded because it is noise only. That is 4 × 3 × 2 = 24
  trainings.
- **Each network's local unknown-detector.** Maximum softmax and energy
  score, thresholded at a 5% false-alarm rate on known validation frames.
- **A fourth detector.** Disagreement: the three networks give different
  known labels.
- **Measured, per held-out class and SNR band.**
  - P_D, P_F, and the conditional correlations under H0 (known) and H1
    (unknown).
  - Fused P_D at 5% P_F for OR, majority, Chair–Varshney, Kam–Zhu–Gray and
    disagreement.
  - AUROC with bootstrap intervals.
  - Where the unknown frames are routed.
- **Decisions.**
  - At labels ≥ 10 dB, all 5,000 frames of the held-out class are unknowns,
    since no network trained on it.
  - Known test frames: 7,500 per seed (10 classes × 5 labels × 150).
  - At −4…+2 dB: 4,000 unknowns per class.

**Interesting either way.**
- **The flags are highly correlated under H1.** All networks route the same
  frames to the sink, confidently.
  - Adding networks cannot detect novelty; an unknown-detector must read
    something else.
  - The routing of finding 3 is the reason, which gives a detection-theory
    explanation of OSCAL's split between routing and detectability.
- **The flags decorrelate.** Disagreement is a free novelty detector, and a
  Chair–Varshney rule over three networks beats any single one. Open-set
  robustness from ensembles then has a measured basis.
- **Either way, WBFM is a check of the physical reading.** Its bare-carrier
  frames are identical to AM-DSB (finding 9), so no rule should detect them.

**Builds on.**
- Finding 3: the family sink and the five-architecture control.
- Finding 8: correlated decisions and the fusion code.
- Finding 9: WBFM.
- Finding 6: architectures within a point predict near-identical open-set
  behaviour.

**Main risk.**
- **Compute and selection.** 24 trainings, each to be checked for
  convergence. The held-out classes were chosen knowing the sinks, so the
  choice must be pre-registered.
- **SNR.** At one label the classes differ in true SNR (finding 4), so AUROC
  across classes at one label is not at equal SNR.
- **Detector quality.** Maximum softmax may be weak for all three networks,
  putting everything near chance. Then the result is that no flag carries
  information, which is still reportable.
- **Comparison.** OSCAL used RML22, not 10a, so comparing with it across
  datasets is loose.

**Compute.** 24 trainings on 2016 frames (11-class runs converged near 23k
updates), one to two days of Colab GPU; the analysis runs on CPU.

**Why it outlasts a bigger model.** OSCAL's absorbing model is a frozen
language model, so nearest-family routing is already shown for large models.
The question applies to them directly.

---

## How the six fit together

**Three dependencies between them.**
- **Idea 5 sets how to read the rest.**
  - If the correlation is in the data, ideas 3 and 6 are bounded by it.
  - Idea 1 then says whether more receivers can lift that bound.
- **Ideas 1 and 2 share a generator setup and a reference.** Both use
  four-class bursts with phase, multipath and AWGN, and the likelihood
  reference, so building one makes the other cheaper.
- **Idea 4 is the bridge to the project's stated question.** It asks why
  accuracy is lost across domains, in fusion terms.

**Order for a semester.**
- Ideas 5 and 3 first: CPU, saved data, weeks 1–4.
- Then 1 and 2 on the generator.
- Then 4 or 6, depending on whether the thesis leans towards domain shift or
  open-set recognition.

**Considered and left out.**
- **Fusing conformal prediction sets** (notes ideas F and G). The tools exist
  (arXiv 2401.09379, 2507.07150) and it fits findings 4 and 9. Kept as a
  follow-up to ideas 3 and 5, because its first result depends on what idea 5
  finds.
- **Federated clients that differ in pulse shape** (notes idea K). This is
  weight fusion rather than decision fusion, further from decision-fusion
  theory.
- **Randomized smoothing as correlated fusion** (robustness digest (c)2).
  Its core, decisions on re-noised copies of one frame, is condition R of
  idea 1.
