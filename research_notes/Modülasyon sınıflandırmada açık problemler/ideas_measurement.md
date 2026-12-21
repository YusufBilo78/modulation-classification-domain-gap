# Research ideas: measurement and data

*Angle: what limits accuracy, and how do we know. Written 2026-12-10 from the
twelve digests in `digests/`. Where a digest was not enough, the full topic
files were opened: `datasets_benchmarks_reproducibility.md`,
`critiques_negative_results.md`, `theory_interpretability_hybrid.md`,
`domain_shift_generalization.md` and `cross_field_ideas.md`. "Finding n" means
the numbered list in `00_project_context.md`. "Not found in the notes" means
that the second-pass searches recorded in those files found nothing. That is
an inference from absence, not a proof. [UNVERIFIED] marks a claim the notes
themselves could not confirm.*

Ground rules:

- No idea is a new architecture.
- No idea needs RadioML 2018. That work has been parked since 2026-10-06.
- Every first experiment fits on one Colab GPU in about two weeks.
- Every first experiment uses public data or data the project already has.
- Every number comes with the decisions behind it.

## Overview

| # | The question in one line | Part of the angle | Training needed in the first experiment |
|---|---|---|---|
| 1 | Is the QAM16/QAM64 floor at 16 symbols a Bayes floor? | symbol count; irreducible error | 48 small two-class runs |
| 2 | Is the 91.5% high-SNR ceiling of 11-class RML2016.10a irreducible? | irreducible error of a dataset | none for steps A–C; 3 runs for D |
| 3 | Does the SNR label tell the network the class? | what an SNR label means | none for step A; about 20 runs for B |
| 4 | How many points of an RML2016.10a headline come from the protocol? | seeds, budget, reproducibility | 45 runs |
| 5 | Is a domain gap the sum of its causes? | attributing a gap by intervention | 10 source runs; the interventions are test-only |
| 6 | Is low-SNR accuracy mostly a detection problem? | what an honest benchmark reports | 5–10 runs |

Ideas 2 and 3A need no training, so they can start the same week. "How the six
fit together" at the end shows how they make one honest benchmark.

---

## 1. The likelihood ladder: is the QAM floor at 16 symbols a Bayes floor or a learning floor?

*Result (2026-12-21, `QAM_FLOOR_2016.md`): at 128 samples, a learning floor. A
replica of the generator reproduces it at 700 training frames per cell, with
or without its version of the 2016 channel and with text or random payload
(9.97–11.43% QAM pair error above 10 dB, 7,500 decisions per configuration).
With 8× the frames it falls to 1.39% / 1.26% (replica channel / AWGN, 36,000
decisions each); frames and gradient updates are not yet separated. The
replica's multipath kernel is not GNU Radio 3.7.10's, so its channel is not
exactly L3; that does not touch these in-domain numbers. No likelihood
reference was built.*

**Question.** On the four-class task (BPSK, QPSK, QAM16, QAM64), the errors
above 10 dB are almost all QAM16 ↔ QAM64. Their number falls with symbol
count, not with SNR: 2,421 / 6,443 / 10,431 errors in 42,000 decisions at
16 / 8 / 4 symbols (finding 5).

- Is that the lowest error any classifier can reach with so few symbols in
  the RML2016.10a channel?
- If it is not, which unknown opens the gap between the network and the
  optimum? The candidates are phase and gain, symbol timing, and the
  multipath and offset walks.

**Why it is open.**

- **Compared only in AWGN.** Deep networks have been checked against the
  likelihood classifier only in AWGN and at one frame length.
  - A CNN on 100-symbol sequences at one sample per symbol "has a small gap
    from the upper bound of ALRT" (arXiv 2205.09916).
  - A polar-feature CNN is "very close to the upper bound under high SNR" on
    QPSK/8PSK/16QAM/64QAM (arXiv 2001.01395).
  - The theory notes found no comparison since 2023 on a realistic channel
    or on RadioML.
- **Only the limit is proven.** Ozdemir, Varshney et al. (arXiv 1211.6631)
  prove that the ML error vanishes as symbols are added, at any SNR. The
  proof covers coherent ML and HLRT; the ALRT case is not proven. The
  finite-N error appears only in simulation (BPSK vs QPSK, N = 4).
- **Listed as open.**
  - The theory digest lists "the distance from the optimum with unknown
    nuisance parameters and short frames" as an open problem.
  - The robustness digest says the distance from the bound "for single
    signals on RadioML's own channel" has not been measured.
  - Ge et al. (Sensors 2021) put a feature DNN within about 2% of ML at
    N = 128 [UNVERIFIED], under AWGN and flat fading only.
- **The literature disagrees on the cause.**
  - RFShape (arXiv 2611.03947) blames adaptation, not data, for "family but
    not order". The foundation digest marks this as a possible tension with
    finding 5.
  - C42 fails beyond 16-QAM at any length, while a raw-IQ model separates up
    to 1024-QAM from 2,000 symbols (arXiv 2612.12921).

**First experiment.**

- **Data.**
  - The project's own generator (`modem.py`, RRC roll-off 0.35, 8 samples
    per symbol) for the four classes.
  - For the last rung, the RML2016 channel rebuilt in GNU Radio 3.10
    (`tools/rml2016_channel_snr.py`), with the generator's own
    dynamic-channel arguments.
  - As the anchor, the 14-seed four-class result on the pickle.
- **The ladder.** Each rung adds one unknown.
  - **L0:** AWGN; gain, phase and timing known.
  - **L1:** carrier phase and gain unknown (flat Rician fading with K = 4,
    as in the 2016 channel).
  - **L2:** symbol timing unknown as well.
  - **L3:** the 2016 channel's three-tap multipath added (delays
    [0, 0.9, 1.7] samples, gains [1, 0.8, 0.3]), with its carrier and clock
    walks.
- **References.**
  - **L0:** exact ML, the product over symbols of a sum over constellation
    points.
  - **L1–L2:** ALRT by numerical integration over a grid of phase × gain
    (× timing), run on the GPU. This is exact Bayes under the model up to
    grid error, which is checked by refining the grid.
  - **L3:** no tractable likelihood, so the error is bracketed from both
    sides. A genie that knows the channel gives a lower bound on the Bayes
    error. An HLRT that estimates the channel blind gives an error that can
    actually be achieved.
  - The four-class ALRT also checks the 4-symbol loss of QPSK to BPSK
    (809 frames). Counting predicts at most 2/16 for it.
- **Network.** ICRNNA trained on every rung at 4 / 8 / 16 / 32 symbols,
  3 seeds, under the project protocol. Converged means
  `best_epoch + patience <= ceiling`.
- **SNR grid.** Measured per-sample SNR of 10 / 15 / 20 / 25 dB. From
  label +2 up, QAM frames sit at 17 dB or more (finding 4).
- **Decisions.** 10,000 test frames per class, so 20,000 decisions per
  (rung, length, SNR) point for the QAM pair. At a 5% error rate the
  binomial s.e. is 0.15 points.
- **Acceptance check before L3 is read.**
  - Train ICRNNA on L3 replica frames and test it on the pickle's
    QAM16/QAM64 at labels ≥ +2, then the other way round.
  - Both errors must fall inside the 14-seed spread.
  - Otherwise the replica is missing something. Finding 4 already showed
    that the pickle's constellations behave as if never scaled.
- **Report.**
  - Errors per 20,000 decisions on every rung, for the network and for the
    reference.
  - The gap in "equivalent symbols": the length at which the reference
    reaches the network's error.

**Interesting either way.**

- **Network ≈ reference on L1–L3.** The 2,421 errors are then the Bayes
  error of 16 symbols in this channel.
  - Finding 5 becomes a bound.
  - Any claim of separating QAM16 from QAM64 better than that at high SNR on
    RML2016.10a is suspect.
  - No larger model can help.
- **Reference far below the network.** Today's networks then waste much of
  what 16 symbols contain.
  - The rung where the gap opens names what they fail to average over.
  - That corrects the "frame-length ceiling" reading of finding 5.
    - *2026-12-21: withdrawn at 128 samples, without a reference. With 8× the
      training frames the floor falls from 10.00% / 11.43% to 1.39% / 1.26%
      (replica channel / AWGN) at the same frame length (gradient updates not
      yet separated); `QAM_FLOOR_2016.md`.*
  - It also gives next year's larger model a target it can be measured
    against.
- **Durability.** A Bayes reference does not go out of date when models
  improve.

**Builds on.**

- **Finding 5.** The 128 / 64 / 32-sample table is the curve to compare
  against.
- **Finding 4.** The measured per-class SNR sets the grid, because the label
  cannot.
- **Finding 7 and the convergence test.** A network's floor counts only if
  the network converged.
- **Finding 8.** The QAM-pair errors fall on different frames for different
  networks. A bound would either explain that or not.

**Main risk.** The bracket on L3 may come out wide enough to contain the
network.

- At L3 the exact likelihood cannot be computed. The bracket (genie below,
  HLRT above) may then contain the network.
- The ladder would still say which rung opens the gap, but not the final
  distance.
- Second risk: the replica fails the acceptance check. The result then holds
  for the project's generator, not for RML2016.10a.

**Compute.**

- The likelihoods take minutes per grid on a GPU: 20,000 frames × 64 phases
  × 16 gains × 16 symbols × 64 points ≈ 2 × 10¹⁰ operations.
- Training is 48 two-class runs of a few minutes each.
- GNU Radio runs on the CPU.

---

## 2. An error bar on the 11-class ceiling

**Question.** Above 10 dB, every good model on 11-class RML2016.10a stops near
91.5% (finding 6). With three seeds pooled, the remaining error has three
parts:

- WBFM read as AM-DSB, 1,357 times out of 2,250;
- the QAM pair, 143 + 176 times;
- AM-SSB missed 10.5% of the time.

Is that error the Bayes error of the file, or can some of it be removed?

**Why it is open.**

- **No AMC dataset has a published Bayes-error estimate.** Theory digest
  (a)10 and (b); cross-field digest (a)7.
  - Estimators that work from soft labels exist (Ishida et al., arXiv
    2202.00395).
  - Ushio, Ishida and Sugiyama (arXiv 2505.20761) show that they need
    isotonic calibration to be consistent.
  - Neither has been applied to RF.
- **The literature reads the plateau both ways.**
  - Jafarigol et al. (arXiv 2502.05315) treat it as an architecture problem.
  - Three sources describe it as data, without a number:
    - the CSP Blog: WBFM is "little more than a sine-wave in noise", and
      AM-SSB has no "signal component";
    - Zhang et al. (arXiv 2207.09647): the speech source has "some
      interludes and off-time";
    - FuseAMC (arXiv 2611.05937): the +18 dB pairs survive fusion.
  - One result conflicts with a ceiling near 92%: MCANet's unexplained peak
    of 97.57%, on one random split (arXiv 2510.18336; architectures digest).
- **Unquantified.** The datasets digest lists the effect of empty and
  degenerate classes on accuracy as unquantified.

**First experiment.** Mostly no training.

- **A. Physical floor (CPU).**
  - Run the project's bare-carrier test (`src/wbfm_silence.py`) on all 5,000
    WBFM and all 5,000 AM-DSB frames above 10 dB. The test compares how far
    phase and envelope wander with what the frame's own noise would cause.
  - Suppose bare carriers look the same in both classes. The best any
    classifier can then do is send them all to the class that has more of
    them, so the floor is the smaller of the two counts.
  - Compare that floor with the 1,357 WBFM errors out of 2,250 and with the
    binary-fusion floor of 29.6% (finding 8).
  - Check frame by frame whether the networks' WBFM errors are the
    bare-carrier frames.
  - Report the floor as a curve over the detection threshold, not at one
    threshold.
- **B. Statistical estimate (CPU).**
  - Take the saved test outputs of ICRNNA, LSTM2 and MCLDNN: three seeds,
    2,250 decisions per class above 10 dB.
  - Calibrate the ensemble's pairwise posterior p(WBFM | x) with isotonic
    regression on one half of the frames.
  - Apply the soft-label estimator, mean(min(c, 1 − c)), on the other half,
    then swap the halves. Bootstrap the confidence interval.
- **C. Two-sample test (minutes of GPU).**
  - Train a small classifier on bare-carrier WBFM against bare-carrier
    AM-DSB only.
  - Cross-fit over five folds, so that every frame is a held-out decision.
  - With about 2,000 flagged frames per class, that is 4,000 decisions, and
    the 95% interval around 50% is about ±1.5 points.
  - Repeat with a few named features, so that a positive result can be
    explained: spectral peak position, residual phase slope, envelope
    kurtosis.
- **D. Removal (3 runs).**
  - Retrain ICRNNA with the flagged bare-carrier frames of both classes
    merged into one "carrier" class.
  - Report the 11-class accuracy above 10 dB that remains: 8,250 decisions
    per seed.
- **The AM-SSB part.**
  - Its 10.5% at high labels may be the price of mixing labels: a pure-noise
    frame looks like any class at −20 dB, and the network is not told the
    label.
  - Count, from the stored confusion matrices by SNR (3 × 20 × 11 × 11), how
    often frames of other classes at −20…−14 dB are called AM-SSB, and the
    reverse.
- **The QAM part** is idea 1.

**Interesting either way.**

- **A, B and C agree, with C at chance.**
  - The 91.5% ceiling is then a measured property of the file, with an error
    bar.
  - An 11-class claim above it at high SNR is a warning sign.
  - Finding 9 stops being preliminary.
- **C clearly above chance.** Silent WBFM and silent AM-DSB then differ.
  - The difference would be an artefact of the generator (resampler,
    pre-emphasis, carrier level) that a larger model could learn.
  - The ceiling is then partly a learning limit, and the "data ceiling"
    account must be corrected.
  - The cue itself is a shortcut worth reporting.
- **B well below A.** The networks' posteriors are then over-confident on
  this pair. That is itself a finding about calibration.
- **Durability.** The irreducible error belongs to the data, not to the
  model.

**Builds on.**

- **Finding 9.** The bare-carrier observation is now being measured by
  `wbfm_silence.py`.
- **Finding 8.** Above 10 dB, 1,508 frames get the same wrong answer from
  all three networks, and 1,331 of them are WBFM called AM-DSB. The
  binary-fusion floor is 29.6%.
- **Finding 6.** The top four models plateau near 91%.

**Main risk.** "Silent" is a threshold applied to 128 samples.

- FM with a small modulation index may be present but undetectable in 128
  samples, so the physical count can overstate the floor.
- Report the count against the threshold, and let step C decide whether the
  flagged frames really cannot be told apart.
- Second risk: C can only see cues worth more than about 1.5 points. A weaker
  cue stays invisible.

**Compute.** A and B run on the CPU in hours, C in minutes, and D is three
ICRNNA runs.

---

## 3. Does the SNR label tell the network the class?

**Question.** At the same RML2016.10a label, the classes do not carry the
same SNR (finding 4). Relative to PSK:

- QAM16 carries about 9.5 dB more;
- QAM64 about 15.2 dB more;
- PAM4 about 6.6 dB more.

A network that is given the label can read the frame's own noise floor and
infer the class group from the difference.

- How much of the gain that SNR-conditioned models report on RML2016.10a is
  this leak?
- Do the newer datasets in the 2016 format inherit it?

**Why it is open.**

- **BR-FiLM is worth five points with the label, under one without it**
  (arXiv 2608.18395, MILCOM 2026).
  - Given the true SNR label, it raises MCLDNN from 61.79% to 67.74%, and
    from 37.12 to 46.44% at ≤ 0 dB.
  - Given an estimated SNR, it reaches only 62.68%.
  - Its authors call blind SNR estimation "the main bottleneck". They do not
    ask why the label is worth five points more than an estimate.
  - The architectures digest notes that no paper examines how the label is
    defined.
- **The CSP Blog flagged the label, without a slope.**
  - On using the parameter as an SNR: it "makes the machine-learning
    algorithm results look much much better than they really are".
  - It measured the per-class offsets on 2016.10b at one label, label 0:
    +5 / +9 / +14 dB in-band for PAM4 / QAM16 / QAM64 against BPSK.
  - Its QAM16 slope on 10a, about 1.3 dB per dB ("Epistemic Bubbles"),
    disagrees with the project's 1.87–1.89 for PSK. The disagreement is
    unresolved (critiques digest).
- **Open, and possibly in use.**
  - The robustness digest lists "SNR is undefined or used as an oracle" as
    open.
  - GAMC's 66.1% (arXiv 2604.10317) routes frames to five SNR experts. The
    notes do not say whether the routing uses the label.
- **Possibly inherited.**
  - The RML2025 Series is built on the RadioML 2016 generator code (DKDNet,
    arXiv 2607.08031). RML22 rebuilds the RML16 generator.
  - Whether either carries the class offsets has not been measured. The
    domain digest proposes measuring RML22's SNR; nobody has done it.

**First experiment.**

- **A. The leak without a network (CPU, a day).**
  - Take the six digital classes, 1,000 frames per class and label.
  - Measure the SNR of every frame with the project's out-of-band estimator
    (`tools/measure_rml2016_snr.py`).
  - Fit a classifier that sees only the label and the measured SNR, with no
    modulation information. It predicts the class group: PSK, PAM4, QAM16
    or QAM64.
  - Cross-fit over five folds: 6,000 held-out decisions per label.
  - Compare it, label by label, with ICRNNA's accuracy on the same classes.
  - If it separates the groups well above chance at labels where ICRNNA is
    near chance, the leak is shown without any deep model.
- **A′. Do the newer datasets inherit it (CPU).** Run the same estimator and
  the same leak classifier on RML22 (generated from its public code) and on
  the AWGN subset of the RML2025 Series.
- **B. The leak inside a network (GPU, about a week).**
  - ICRNNA with a FiLM conditioning block, used as a probe and not as a new
    model; 11 classes, 5 seeds.
  - Four conditions:
    1. no side input;
    2. the label;
    3. the measured SNR of each frame;
    4. the label, on an SNR-equalised copy of the data.
  - To equalise, add white noise to the PAM4, QAM16 and QAM64 frames until
    their measured SNR matches PSK at the same label.
  - This covers labels −10…+4, the window the estimator can read. Adding
    noise can only lower an SNR, and lowering is the direction needed.
- **Measured.**
  - The gain from conditioning, per label and class.
  - The leak: the gain with the label minus the gain with the measured SNR,
    on the original and on the equalised copy.
- **Decisions.** 1,650 per label per seed (150 per class), 8,250 per label
  over five seeds.

**Interesting either way.**

- **The gain vanishes on the equalised copy.**
  - Part of what SNR-conditioned and SNR-routed results on RML2016.10a
    report is then the label leaking the class.
  - They must be re-scored with an estimated SNR.
  - Per-class curves of accuracy against label cannot be compared across
    classes: QAM64's early rise from −16 dB is the offset.
- **The gain survives.**
  - Conditioning on the true SNR then genuinely helps, so a blind per-frame
    SNR estimator is worth building.
  - The project's estimator, checked to 0.5 dB on frames of known SNR, is
    the obvious starting point.
- **A′ finds the offsets.** The defect has then reached the 2025–2026
  datasets, and a short data note would matter well beyond this project.
- **Durability.** The leak is in the labels, so every model fed them
  inherits it.

**Builds on.**

- **Finding 4,** directly: the slope and the per-class offsets become a
  mechanism with a measurable effect on published numbers.
- **Finding 6:** feeding the network the SNR is one of the few things that
  moves an RML2016.10a number by more than a point.

**Main risk.** The measurement window and the re-implementation limit what
can be shown.

- The estimator reads only −13…+18 dB per-sample SNR on this file, so the
  equalised copy covers labels −10…+4 only.
  - *2026-12-21 (`QAM_FLOOR_2016.md` §5): the top of this window is in the
    file, not in the estimator. On frames from a numpy replica of the
    published generator the same estimator keeps rising, to 42–58 dB at label
    18 (QPSK to QAM64, seed 0). The file's measured SNR stops near 20 dB from
    label +4 for the QAMs and from +10 for PSK; the cause is unknown.*
- BR-FiLM's code may not be public. A re-implementation may then not
  reproduce its +5.95 points, and the leak would be measured on the
  project's own conditioning rather than on the published one.
- From 128 samples, the per-frame SNR estimate is noisy at low SNR. That
  limits how much the measured-SNR condition can gain. It is part of the
  measurement, but it must be reported.

**Compute.** Step A takes a day on the CPU. Step B is 20 runs of 11-class
ICRNNA plus about 10 six-class runs on the equalised copy.

---

## 4. The noise floor of a benchmark number

**Question.** How many points does each protocol choice move a headline
accuracy on RML2016.10a? The choices are:

- the split;
- the initialisation seed;
- the epoch budget;
- the stopping and selection rule;
- the range of SNRs averaged over;
- the class set.

And what is the smallest difference between two models that a given number
of seeds can support? Which published differences on RML2016.10a survive
that floor?

**Why it is open.**

- **The same baseline moves 2–3 points between papers.** MCLDNN on 2016.10a
  ranges from 59.82 to 62.08 across nine papers (architectures digest). The
  whole range of confirmed claims is 60.4–66.1%.
- **Protocol choices are known to move numbers a lot.**
  - The one ten-model replication (arXiv 2502.05315) spreads over
    12.8 points, with single runs and three models stopped at the 100-epoch
    ceiling.
  - The hyperparameter selection rule alone turns a 2.46-point gap into
    22.94 points (arXiv 2605.27673).
  - Keeping only −6…18 dB gives 85.05% (arXiv 2508.09996), against about
    60% over all labels.
- **Fixed budgets are common.**
  - The third-party ICRNNA reproduction trains for a fixed 50 epochs
    (60.24% on 2016.10b; arXiv 2605.25099).
  - Foundation-model fine-tuning uses a fixed 25 epochs (arXiv 2608.05793).
- **Nobody has measured it.**
  - The datasets notes found no AMC source that criticises test-set early
    stopping, missing seeds or an unreported budget.
  - The critiques notes found no AMC study of seed variance across
    architectures.
  - arXiv 2608.15160 calls its own ranking "protocol-matched … rather than a
    protocol-independent ranking".
  - The rule of arXiv 2608.30835, not to report a difference below twice the
    seed s.d., is stated there as "not calibrated".

**First experiment.**

- **Data.** 11-class RML2016.10a, the project's split machinery, 150 test
  frames per class and label per run: 33,000 decisions per run.
- **Models.** All three run under `train_backbone.py --arch`:
  - VT-CNN2: cheap and clearly weaker, so it is a positive control the
    method must detect;
  - LSTM2;
  - ICRNNA.
- **Design.**
  - 5 split seeds × 3 initialisation seeds = 15 runs per model, 45 in all.
  - Ceiling 150, patience 20, convergence recorded.
  - Every run also logs its test predictions at every epoch, for analysis
    only and never for selection.
  - Every run saves its outputs at epochs 25, 50 and 100 and at the
    best-validation epoch.
- **From these 45 runs, with no extra training:**
  - the variance components, split against initialisation;
  - the cost of a fixed budget: 25, 50 or 100 epochs against converged;
  - the inflation from selecting on the test set: best test epoch against
    best validation epoch;
  - the effect of the SNR range averaged over: all labels, −6…18, or ≥ 0;
  - the effect of the class set: with and without AM-SSB.
- **Statistics.**
  - Paired comparisons on identical test frames: McNemar per run, paired
    bootstrap over seeds.
  - These give the smallest detectable difference at 3, 5 and 10 seeds.
- **Output.** One protocol table giving the points moved by each choice,
  placed beside the published spread.

**Interesting either way.**

- **Protocol effects larger than the spread between architectures.** This is
  likely for budget and SNR range, given 85.05% against 60%.
  - Leaderboards on RML2016.10a are then not rankings.
  - The table says exactly which reporting choices make two numbers
    comparable.
- **Protocol effects small.** Say split and initialisation move a converged
  run by less than 0.3 points.
  - Published numbers are then more comparable than feared.
  - The 12.8-point spread of arXiv 2502.05315 must come from somewhere else,
    such as budget or implementation, and the same logs can test that.
- **Durability.** Every future model's claim is judged against this floor.

**Builds on.**

- **Finding 7.** The 1.49-point reproduction deficit was the epoch budget.
  The authors' code gives 62.56 ± 0.11 against the paper's single-run 63.24.
- **Finding 6.** The top four models are within 1.25 points on three seeds.
  The table says whether that ranking can be claimed.
- **Finding 8.** Paired decisions on the same frames are already saved for
  the vote study.
- **The project's convergence note.** Convergence is set by gradient
  updates, about 23k here, not by epochs.

**Main risk.** A reviewer may call it obvious.

- The defence is the numbers, which the field does not have for AMC, and the
  re-scoring of published claims.
- But most papers do not state their protocol in full, so only a handful of
  claims may be re-scorable.
- Second risk: 45 runs are the largest compute in this list, and ICRNNA
  dominates it.

**Compute.** Roughly 20–25 GPU-hours on a T4. That is an estimate: VT-CNN2
takes minutes per run and ICRNNA about an hour. The runs spread over
sessions with the project's checkpoint-and-resume.

---

## 5. Is a domain gap the sum of its causes?

**Question.** Finding 1 traced one gap to one cause by intervention. Take a
gap on 128-sample frames with several known channel differences:

- the carrier-offset walk;
- the clock offset;
- the multipath profile;
- Doppler.

Two outcomes are possible:

- **Additive.** The single-factor interventions add up to the full gap. A
  "gap budget" measured once would then predict accuracy on a new target.
- **Interacting.** The factors interact so strongly that "the cause of the
  gap" is not a well-posed question.

Which is it?

**Why it is open.**

- **The surveys ask for exactly this.** Survey L (arXiv 2609.04707) wants
  evaluations to "separate the effects of dataset shift, signal-condition
  shift, task shift, and adaptation strategy".
- **Nobody has done it.**
  - No source in the notes measures the cause of a gap by intervention
    (surveys digest (b)).
  - The wideband digest finds nobody who attributes the synthetic-to-OTA gap
    by intervention.
  - CorteXforge (arXiv 2610.26999) reports the collapse onto a few classes
    without explaining it.
  - Snoap et al. find it "much less clear why" IQ networks fail (arXiv
    2211.00232).
- **Shifts are compared only in pairs.**
  - Frequency offset transfers about symmetrically, while SNR transfers
    worse (arXiv 2210.01158).
  - No decomposition of one gap into factors and their interactions was
    found.
  - DKDNet (arXiv 2607.08031) finds that "a richer representation does not
    necessarily lead to better cross-domain generalization". It reports
    23.9% source-only accuracy from RML22-AWGN to full RML22, without saying
    which impairment costs what.
- **Listed as missing.** The critiques digest lists "no intervention-based
  shortcut test" as missing (an inference).

**First experiment.**

- **Data.**
  - The RML2025 Series, which is public and in RML2016.10a format: 128
    samples, 8 samples per symbol, 1,000 frames per class and label, and
    subsets AWGN, Ri1–3 and Ray1–3.
  - Replica frames from the project's GNU Radio rebuild of the 2016 chain.
    Its dynamic channel model takes each factor as a separate argument.
- **Classes.** The six linear digital classes: BPSK, QPSK, 8PSK, PAM4,
  QAM16, QAM64. The rebuild already has their constellations and pulse
  shaping.
- **Source models.**
  - ICRNNA and LSTM2, trained on replica AWGN frames, 5 seeds each.
  - Acceptance check: their accuracy on the public RML2025 AWGN subset must
    fall within the spread of their in-domain accuracy.
- **Interventions (test only).**
  - Replica test sets for all 16 subsets of the four factors: each factor
    alone, every pair, every triple and all four, at the RML2025 level-3
    settings read from its public generator scripts.
  - This splits the gap into main effects and interactions, with Shapley
    values over the factors.
- **External check.** Fit the additive model on the replica conditions,
  predict the accuracy on the public Ri1–Ray3 subsets, and report the
  prediction error with its interval.
- **Step 2, if time allows.** Augment one factor at a time (train with
  factor i randomised). Does each recover its own share, and do the
  recoveries add?
- **Decisions.** Labels 0…18 only: 6 classes × 10 labels × 1,000 frames =
  60,000 decisions per condition per seed.

**Interesting either way.**

- **Additive within the interval.** The result is a cheap method:
  - measure each factor's cost once;
  - predict any target's accuracy from its measured properties;
  - choose augmentation by cost.

  This turns the method of finding 1 into a tool.
- **Strong interactions.**
  - Attribution to a single cause, finding 1's included, is then a special
    case.
  - A gap must be reported factorially.
  - Augmentation must cover the factors jointly.
- **Either way,** the ranking of channel factors for 128-sample frames is not
  in the notes.
- **Durability.** The decomposition describes the data's shift; the network
  is only the probe.

**Builds on.**

- **Finding 1:** attribution by intervention, with four explanations refuted
  and the envelope isolated.
- **Finding 2:** on 2016, the standard augmentation closed the gap. Which
  factors did it cover?
- **Finding 4:** labels in the RML family follow `noise_amp`. Source and
  target must therefore be compared on the same SNR definition. Snoap et al.
  (CCNC 2022) found an offset of about 8 dB between how RadioML and CSPB
  define SNR.

**Main risk.** The replica may not match the RML2025 generator.

- If RML2025's parameters or GNU Radio version differ from the replica, the
  single-factor copies will not add up to the public subsets, for reasons
  that have nothing to do with interaction.
- So keep the additivity test inside the replica, and use the public subsets
  only as the external check.
- A specific trap the project has already found: in GNU Radio 3.10 one seed
  drives every part of the channel and repeats from run to run
  (`tools/rml2016_channel_audit.py`). Replica frames must be generated with
  varied seeds, or every frame will share one fading realisation.

**Compute.** 10 source runs plus up to 12 augmentation runs (4 factors ×
3 seeds) of six-class models. The interventions are test-only. GNU Radio
generation runs on the CPU.

---

## 6. Detect before you classify

**Question.** Below about 0 dB, the classifiers fall into a sink:

- AM-SSB takes 87% of all 11-class decisions at −20 dB;
- on the four-class task, BPSK and QPSK together take 98.8%.

How much of low-SNR accuracy measures classification, and how much measures
whether a signal can be detected in 128 samples at all? With an explicit
noise hypothesis and a classical Neyman–Pearson reference:

- at what measured SNR does each class become detectable?
- does the network detect earlier than an energy detector?

**Why it is open.**

- **Proposed in 2020, never followed up.**
  - The CSP Blog proposed an AWGN class in 2020, because a classifier
    trained on 2016.10a "learns to recognize noise as AM-SSB".
  - No follow-up is in the notes.
  - The datasets digest lists the effect of empty and degenerate classes on
    low-SNR sinks as unquantified.
- **Low SNR is where models differ, and nobody separates detection there.**
  - Architecture changes move accuracy only below 0 dB: by 4.07 points
    below, 0.010 above (arXiv 2608.15160). That is exactly where detection,
    not classification, may be the bottleneck.
  - The robustness digest notes gains "averaged over bands at chance" (an
    inference).
  - Liang et al. (ICML 2025) name ambiguity at low SNR.
  - Survey I says the gain from fusion "is limited at low SNRs".
- **Done elsewhere, not on RadioML.**
  - Neyman–Pearson selective classification under covariate shift is called
    "relatively underexplored" (Heng & Soh, arXiv 2505.15008, vision and
    language only).
  - At least one modulation task outside RadioML has a noise class
    (RFShape's EDGX set, arXiv 2611.03947).

**First experiment.**

- **Data.** RML2016.10a's six digital classes plus a seventh "noise" class.
  - Two noise sources:
    - synthetic complex white Gaussian noise;
    - the pickle's own AM-SSB frames, which are noise at every label
      according to the CSP Blog.
  - Check the two sources against each other first. A two-sample classifier
    between them decides which to use, because the project's estimator found
    that the pickle's noise is not exactly white below −13 dB.
- **Model.** ICRNNA, 5 seeds, with the usual per-frame normalisation. That
  normalisation removes total power, so detection has to use spectral shape.
- **Classical reference.**
  - The ratio of in-band to out-of-band power. The signal occupies
    |f| < 0.084 of the band.
  - This is the project's SNR estimator used as a test statistic,
    thresholded for a stated false-alarm rate.
- **Measured, per label and per measured-SNR bin:**
  - the miss rate, P(noise | signal);
  - the false-alarm rate, P(signal | noise);
  - the network's detection ROC, with 1 − p(noise) as the score, against the
    reference ROC;
  - accuracy split into P(detect) × P(correct class | detected);
  - where the −20 dB decisions go once "noise" is an option.
- **Decisions.**
  - Signal frames: 900 decisions per label per seed (150 per class), 4,500
    over 5 seeds.
  - Noise frames: 3,000 per seed, so a 1% false-alarm rate is estimated to
    about ±0.2 points.

**Interesting either way.**

- **The network's ROC matches the energy-type reference.**
  - The low-SNR "classification" differences between models are then
    detection differences.
  - An honest benchmark should report a detection curve and accuracy given
    detection, not averages over frames in which no signal can be detected.
- **The network detects earlier.**
  - It then uses structure beyond in-band energy, such as pulse shape or
    cyclostationarity.
  - That is a measurable statement about what it learned, and a reference
    that a larger model must beat.
- **The sink moves into "noise".**
  - The sink was then the dataset's missing hypothesis, not a property of
    the model.
  - That changes how the low-SNR confusion matrices in every paper should be
    read.
- **For decision fusion.** The binary signal-or-noise decision is the
  home ground of detection theory. It is also the decision that fuses most
  naturally across receivers later.
- **Durability.** How much SNR a 128-sample frame needs before a signal can
  be detected is a property of the frame, not of the model.

**Builds on.**

- **Finding 4.** The detection curve is read on the measured axis. QAM64
  should become detectable about 15 dB "earlier" in label, but at the same
  measured SNR as PSK.
- **The project's sink measurements.**
  - On 11 classes, AM-SSB takes 87% of the decisions at −20 dB.
  - On four classes, BPSK and QPSK take 98.8%, and QPSK precision is 25%.
- **Finding 3:** sinks as structured behaviour.
- **Finding 8:** fusion pays only at −4…−2 dB. Whether that is where
  detection switches on is a hint to test, not a claim.

**Main risk.** The setup can blur what is being measured.

- The task changes: seven classes, one of them noise. The numbers are
  therefore not comparable with published 11-class results. The deliverable
  is the split into detection and classification, not a score.
- The reference is energy-type, not the optimum. A cyclostationary detector
  could beat both, so "network = reference" would not mean "network =
  optimal".
- If the pickle's noise is not white, the network could learn to spot
  synthetic noise rather than the absence of a signal. That is why the
  two-sample check comes first.

**Compute.** 5–10 runs, about 5–10 GPU-hours (an estimate). The reference
detector runs on the CPU.

---

## How the six fit together

Together the six ideas outline an honest benchmark for RML2016.10a:

| Part of the benchmark | Idea |
|---|---|
| A fixed split, stated seeds and checked convergence | 4 |
| An SNR axis that is measured and does not leak the class | 3 |
| A noise hypothesis and a detection curve for the low-SNR half | 6 |
| A Bayes reference for each of the two error cells that remain at high SNR | 1, 2 |
| A factorial shift test instead of one cross-domain number | 5 |

Every number in it would say how many decisions stand behind it. None of the
answers depends on which model is best this year. That is the reason for
choosing these six over ideas that would improve a score.

**Suggested order.**

1. **First week:** steps 2A–2C and 3A. No training; the saved outputs and
   the SNR estimator already exist.
2. **Next two weeks:** idea 1, the likelihood code, running on CPU while the
   GPU trains.
3. **On spare GPU time:** the 45 runs of idea 4.
4. **Later:** ideas 5 and 6, once the replica is validated in idea 1.
