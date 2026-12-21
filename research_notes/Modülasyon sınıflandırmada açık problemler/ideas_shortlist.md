# Research ideas: the shortlist of ten

Written 10 December 2026. The input is the 18 proposals in `ideas_fusion.md`,
`ideas_measurement.md` and `ideas_transfer.md` (six per angle). They were
judged against `00_project_context.md` and the twelve digests in `digests/`.
Two repository facts were checked in the code:
- `train_backbone.py` saves a checkpoint per seed, so the 14-seed 32-sample
  four-class models exist;
- `compare_methods.py` saves none, so any idea that needs the five-class
  method-table models must retrain them.

No web tools were used.

**Conventions**, as in the three ideas files:
- "Finding N" is the reader's own numbered result in `00_project_context.md`,
  not a literature source.
- Sources are cited by arXiv id or venue as they appear in the notes.
- *Inference* marks a claim that no source makes.
- "Fusion 3", "measurement 5" and "transfer 6" refer to an idea's number in
  `ideas_fusion.md`, `ideas_measurement.md` and `ideas_transfer.md`.

**Rules every idea inherits.**
- Every plotted point states the number of decisions behind it.
- Trainings pass `best_epoch + patience <= ceiling` and use three-way splits.
- On RML2016.10a the SNR is quoted as a *label*, and two classes are never
  compared at one label as if their SNR were equal (finding 4). On the
  generator, SNR means the true per-sample SNR.
- No RadioML 2018 work (decision of 2026-10-06).

**Treat "open" as provisional.** It means the notes' second-pass searches
found nothing, which is an inference from absence. The search phrases under
each idea are the queries a sceptic should run before work starts.

---

## How the ten were chosen

**Criteria**, in the order given:
1. how clearly the notes show the question is open;
2. fit to one Colab GPU, public data and one to two semesters, and to a
   decision-fusion setting that wants simple, sharply defined experiments;
3. how different the ten are from one another;
4. at least two ideas from each angle.

**Four merges.** Each pair below asks one question from two sides, or shares
its data, tool and intervention.

| merged pair | what they share |
|---|---|
| fusion 5 + measurement 2 | Same frames, same bare-carrier flags (`src/wbfm_silence.py`), same three networks. One asks whether the shared error is in the data; the other asks whether the ceiling is irreducible. |
| measurement 3 + transfer 3 | Same mechanism (class-dependent SNR as a class cue), same estimator (`tools/measure_rml2016_snr.py`), same intervention (an SNR-equalised RML2016 copy). |
| transfer 6 + fusion 6 | Same leave-one-out trainings and held-out classes. Transfer 6 is the single-detector bound that fusion 6's fused unknown flags need. |
| transfer 1 + fusion 4 | Both use the members' agreement on unlabelled target frames in place of labels, with the same checkpoint bank and shift suite. Fusion 4 already listed agreement-on-the-line as a side check. |

That leaves 14 candidates, and ten were kept.

**The four left out:**

| proposal | why it was left out | what survives |
|---|---|---|
| Measurement 4: protocol variance (45 runs) | The largest compute in the set. Its likely reviewer reply is "obvious". It has no link to fusion. Finding 7 already shows its main effect (the epoch budget) once. | **First reserve.** Its cheapest parts are free if every training in ideas 4, 6, 7 and 8 logs per-epoch test predictions, for analysis only: the cost of a fixed budget, and the inflation from selecting on the test set. |
| Transfer 5: nuisance decodability of frozen pretrained encoders | Weights and input formats are unverified: EMind takes 128–4,096 samples, and SpectrumFM's input length is not in the notes. A sampling-rate mismatch confounds the result. Gui et al. (2611.15566) already show that dataset identity is more decodable than modulation. No link to fusion. | **Second reserve.** It is the only foundation-model idea, and that line grows fastest (surveys digest (a)6). Take it up if topic breadth matters more than the decision-fusion fit. |
| Transfer 4: conformal coverage calibrated on measured SNR | PhyCal (2611.40779, 30 Nov 2026) already does label-free conformal calibration under channel shift. The new part, grouping by measured SNR, depends on idea 4's estimator. | A follow-up to ideas 4 and 8, on the same checkpoints. The fusion angle had also deferred fusing prediction sets. |
| Transfer 2: test-time adaptation with single-emitter batches | zDNA already adapts BatchNorm with an entropy loss under SNR change. The 2016 gap is small (0.948 against 0.920), so there is little to recover. TENT's settings can be tuned to any answer. | The batch-composition point (one emitter means one class per batch) is a caveat for idea 8. |

**Angle balance.** Every fusion proposal is in the ten, two of them merged
into transfer-led ideas. Five of the six measurement proposals are in, and
three of the six transfer proposals. Ideas led by each angle:
- fusion: 1, 3, 5 and 9;
- measurement: 2, 4, 6 and 10;
- transfer: 7 and 8, with a share of 4.

## The ten at a glance

| # | title | angle | merges | new trainings | GPU |
|---|---|---|---|---|---|
| 1 | Data or model: the shared errors and the 91.5% ceiling | fusion + measurement | fusion 5, measurement 2 | none (3 optional) | none |
| 2 | The likelihood ladder: Bayes floor or learning floor at 16 symbols | measurement | measurement 1 | 48 short QAM-pair runs | hours |
| 3 | Shared symbols: what a second receiver can and cannot fix | fusion | fusion 1 | 3 short | hours |
| 4 | The class-dependent SNR of RML2016.10a as a class cue | measurement + transfer | measurement 3, transfer 3 | about 27 | 1–2 days |
| 5 | A Wald test on a deep classifier | fusion | fusion 2 | none, then about 12 short | a day |
| 6 | Detect before you classify | measurement | measurement 6 | 5–10 | 5–10 h |
| 7 | Unseen modulations: routing, detectability, fused unknown flags | transfer + fusion | transfer 6, fusion 6 | 26 short | 1–2 days |
| 8 | Label-free estimation after a domain change | transfer + fusion | transfer 1, fusion 4 | none, then 15 | about a day |
| 9 | M-ary fusion of correlated classifiers: the cost of dependence | fusion | fusion 3 | none | none |
| 10 | Is a domain gap the sum of its causes? | measurement | measurement 5 | 10 | about a day |

---

## 1. Data or model: are the shared errors and the 91.5% ceiling properties of the frames?

**Angle:** fusion + measurement. **Merges** fusion 5 and measurement 2.
Also covers theory digest ideas (c)2 and (c)3 and cross-field idea (c)5.

**Question.** Above 10 dB the top three networks make the same mistakes
(error correlation about 0.8) and all stop near 91.5%. Given what the frame
contains (a bare carrier in WBFM/AM-DSB, or the constellation statistics of
the 16 QAM symbols), are their errors conditionally independent? And is
what remains the Bayes error of the file? If so, no network that reads the
same frame can lift the ceiling or decorrelate; if not, a detector that reads
something else can.

**Why kept.**
- *Open:*
  - No AMC paper reports error correlation between models (fusion digest
    (b)).
  - No AMC dataset has a Bayes-error estimate. The soft-label estimators
    (2202.00395, made consistent by isotonic calibration in 2505.20761) have
    never been applied to RF (theory digest (a)10; cross-field digest (a)7).
  - The ~92% plateau is read as an architecture limit by 2502.05315, and as
    a property of the data, without a number, by the CSP Blog, 2207.09647 and
    FuseAMC (architectures digest (b)).
  - FuseAMC (2611.05937) gains 3.2 points by fusing a CNN with cumulants,
    but the WBFM/AM-DSB and QAM pairs survive and it measures no
    correlation.
- *Fit:*
  - CPU only. It uses the 99,000 saved decisions and the existing silence
    script (`src/wbfm_silence.py`).
  - It is the step `BINARY_FUSION_2016.md` names next: a detector that looks
    at something else.
  - Conditional independence given a statistic the fusion centre can
    compute is exactly Chair–Varshney's assumption, so one can
    read every number.
- *Distinct:* the only idea about the high-SNR ceiling. It moves finding 9
  from preliminary to measured.

**First experiment.** CPU, except one script on Colab.
1. Run `src/wbfm_silence.py` (Colab task `wbfm_silence_2016`) on every WBFM
   and AM-DSB test frame at labels ≥ 10. Report the bare-carrier count as a
   curve over the detection threshold. Check frame by frame whether the
   1,331 WBFM → AM-DSB frames that all three networks get wrong are the bare
   carriers.
2. For QAM16/QAM64, compute model-free statistics (normalised |C42| and
   |C40|, amplitude histogram; `features.py`) and bin them into quintiles per
   hypothesis.
3. In each stratum, measure the pairwise conditional error correlation of
   ICRNNA, LSTM2 and MCLDNN with bootstrap intervals, at labels ≥ 10 and at
   −4…0.
4. **Two-sample test.** Train a small classifier on bare-carrier WBFM against
   bare-carrier AM-DSB only, cross-fitted over five folds. About 4,000
   held-out decisions give a 95% interval of ±1.5 points around 50%.
5. **Bayes-error estimate.** Calibrate the ensemble's pairwise posterior
   p(WBFM | x) isotonically on half of the 2,250 decisions per class. Apply
   mean(min(c, 1 − c)) on the other half, swap the halves, and bootstrap.
6. **Fourth detector.** Add a cumulant plus instantaneous-feature classifier
   and measure its conditional correlation with each network. Then fuse with
   majority, Chair–Varshney, Kam–Zhu–Gray, and Chair–Varshney per stratum.
   The last needs two numbers per detector per stratum, against
   Kam–Zhu–Gray's eight cells per hypothesis.

Decisions: 4,500 per pair at labels ≥ 10 (2,250 per hypothesis) and 2,700 at
−4…0, with each stratum's count reported.

Readings fixed in advance:
- If the correlation vanishes within strata and step 4 sits at chance, the
  dependence and the ceiling belong to the file.
- If the correlation persists, the networks share a learned decision, and
  step 6 measures whether a different input decorrelates it.

Optional: three ICRNNA runs with the bare carriers of both classes merged
into one class, to see what remains of the 11-class error above 10 dB.

**Main risk.** "Bare" is a threshold on 128 samples, so FM with a small
index may be miscounted; step 4 decides. For QAM, a C42 stratum is itself a
detector, so "explained by C42" is not "irreducible"; idea 2 supplies that
reference.

**Search phrases.**
- error correlation between deep learning modulation classifiers
- Bayes error estimation RadioML dataset
- WBFM AM-DSB confusion silence RadioML 2016.10a
- irreducible error automatic modulation classification high SNR ceiling
- conditional independence of classifier errors latent class fusion
- cumulant CNN fusion modulation classification error correlation

---

## 2. The likelihood ladder: is the QAM16/QAM64 floor at 16 symbols a Bayes floor or a learning floor?

**Angle:** measurement. **Merges** measurement 1. It was also proposed
independently by the theory, robustness and cross-field digests (ideas (c)1,
(c)1 and (c)3).

**Question.** Above 10 dB the four-class box makes 2,421 / 6,443 / 10,431
errors in 42,000 decisions at 16 / 8 / 4 symbols, almost all QAM16 ↔ QAM64.
Is that the lowest error any classifier can reach from so few symbols? If
not, which unknown opens the gap between the network and the optimum: phase
and gain, symbol timing, or multipath and offset walks?

**Why kept.**
- *Open:*
  - Deep networks have been compared with the likelihood classifier only in
    AWGN, at one length: 2205.09916 (100 symbols) and 2001.01395. Nothing
    since 2023 on a realistic channel or RadioML (theory digest (a)4, (b)).
  - Ozdemir, Varshney et al. (1211.6631) prove that the error vanishes as
    symbols are added for coherent ML and HLRT, not for ALRT. The finite-N
    error appears only in simulation.
  - The distance from the bound on RadioML's own channel is unmeasured
    (robustness digest (b)).
- *Fit:*
  - Generator (`modem.py`) data, likelihood grids that take minutes on a
    GPU, and 48 short two-class runs.
  - Likelihood-ratio tests are the language of detection theory.
  - A Bayes reference does not go out of date when models improve.
- *Distinct:* the only idea that turns finding 5 into a bound. It builds the
  likelihood code that ideas 3, 5 (stage B) and 7 reuse, so it comes first
  in that group.
  - *2026-12-21: at 128 samples finding 5 is not a bound. In a replica of the
    generator the floor falls from 10.00% / 11.43% to 1.39% / 1.26% (replica
    channel / AWGN) with 8× the training frames (gradient updates not yet
    separated); a reference for what remains is still open
    (`QAM_FLOOR_2016.md`).*

**First experiment.**
- **Data.** The generator: RRC roll-off 0.35, 8 samples per symbol, BPSK,
  QPSK, 16QAM and 64QAM.
- **The ladder adds one unknown per rung:**
  - L0: AWGN with gain, phase and timing known;
  - L1: unknown phase and gain (Rician K = 4);
  - L2: unknown symbol timing as well;
  - L3: the 2016 channel (taps [0, 0.9, 1.7] with gains [1, 0.8, 0.3], plus
    the carrier and clock walks), rebuilt in GNU Radio 3.10
    (`tools/rml2016_channel_snr.py`).
- **References:**
  - exact ML at L0;
  - the ALRT by numerical integration over phase × gain (× timing) grids at
    L1–L2;
  - at L3, a bracket between a genie that knows the channel and an HLRT with
    a blind channel estimate.
- **Network.** ICRNNA on the QAM pair: 4 rungs × 4 lengths (4/8/16/32
  symbols) × 3 seeds = 48 runs, each passing the convergence test.
- **SNR.** True per-sample SNR of 10/15/20/25 dB. In the pickle, QAM sits at
  17 dB or more from label +2 up.
- **Decisions.** 10,000 test frames per class, so 20,000 per (rung, length,
  SNR) point, with a standard error of 0.15 points at 5% error.
- **Acceptance check for L3.** Train on the replica and test on the pickle's
  QAM pair at labels ≥ +2, and the other way round. The result must fall
  inside the 14-seed spread.
- **Report** the gap in "equivalent symbols". The four-class ALRT also checks
  the 809 QPSK frames lost to BPSK at 4 symbols.

Run L0–L2 first. L3 is the risky rung.

**Main risk.** At L3 the bracket may be wide enough to contain the network,
or the replica may fail the acceptance check. The result then holds for the
generator, not for RML2016.10a.

**Search phrases.**
- deep learning modulation classification comparison with likelihood ratio test short observation
- average likelihood ratio test QAM16 QAM64 number of symbols error probability
- modulation classification performance upper bound unknown phase timing offset
- hybrid likelihood ratio test modulation classification multipath fading
- Bayes optimal modulation classification finite sample deep network gap
- likelihood-based classifier benchmark RadioML

---

## 3. Shared symbols: what a second receiver can and cannot fix at 16 symbols

**Angle:** fusion. **Merges** fusion 1. It also covers fusion digest idea
(c)1, wideband (c)1, theory (c)4, surveys (c)3, and the core of robustness
(c)2 (condition R below).

**Question.** K receivers see the same 16-symbol QAM16/QAM64 burst through
independent noise and fading. How much of the K-receiver fusion gain does
the shared symbol sequence remove, for the deep classifier and for the
likelihood classifier? And can that gain be predicted from one receiver by
re-noising its own frames?

**Why kept.**
- *Open:*
  - Ozdemir, Varshney, Su and Drozd (1211.6631) show that observations are
    independent only if their symbol windows do not overlap. Their Theorem 5
    is asymptotic, and the loss at finite N is not given (fusion notes, open
    problem 19).
  - MAMR-IQ (2605.00849) finds that antenna voting "does not exhibit
    significant improvement", and models no spatial correlation.
  - Correlation-aware fusion across antennas is untested (wideband digest
    (b), inference).
- *Fit:*
  - The decision-fusion literature: correlated sensors in distributed
    detection.
  - Generator data, three short trainings, likelihoods and fusion on CPU
    with `tools/binary_fusion.py`; about a week.
- *Distinct:* the only multi-receiver idea. It is the parallel-fusion
  counterpart of idea 5's sequential test.

**First experiment.**
- **Data.** Generator BPSK/QPSK/16QAM/64QAM, 128 samples (16 symbols), true
  SNR 0–20 dB in 2-dB steps. Each receiver applies its own random phase,
  8-tap multipath and AWGN.
- **Four conditions:**
  - S: the same symbols reach K receivers;
  - S-ρ: as S, with the taps correlated across receivers at ρ ∈ {0, 0.5,
    0.9};
  - T: K independent symbol sequences (time diversity);
  - R: one receiver's frame re-noised K times.
- **Model.** `backbone(4)` trained on single-receiver frames, 3 seeds.
- **Genie references on CPU** (the channel is given):
  - (a) the centralised likelihood, which couples the receivers through the
    shared symbols;
  - (b) the product of per-receiver likelihoods, which assumes independence.
- **Fusion of network outputs.** Majority, Chair–Varshney, Kam–Zhu–Gray at
  all orders, and the sum of calibrated log-ratios, each estimated on
  separate bursts.
- **Measured per SNR and K ∈ {1, 2, 3, 4, 8}:**
  - error on the QAM pair;
  - conditional error correlation between receivers;
  - Chair–Varshney's predicted error against its realised error;
  - gain under S divided by gain under T;
  - the gap between (a) and (b).
- **Decisions.** 4,000 bursts per hypothesis, so 8,000 per point (±0.25
  points at 5% error).

First find the SNR band where one receiver errs 5–30%.

**Main risk.** On a clean generator one receiver may be nearly perfect above
10 dB, leaving nothing to fuse. The impairments must be chosen so that 16
symbols are genuinely insufficient.

**Search phrases.**
- cooperative modulation classification multiple receivers correlated decisions
- distributed modulation classification overlapping observations sensor network
- multi-antenna modulation recognition decision fusion spatial correlation
- decision fusion deep learning modulation classifiers receiver diversity gain
- distributed hypothesis testing modulation classification Varshney
- centralized versus decentralized modulation classification likelihood fusion

---

## 4. The class-dependent SNR of RML2016.10a as a class cue: label leakage and the 2016 gap

**Angle:** measurement + transfer. **Merges** measurement 3 and transfer 3.
It also covers architectures digest idea (c)1, robustness (c)4, domain (c)5
and wideband (c)4.

**Question.** At one RML2016.10a label, QAM16, QAM64 and PAM4 carry about
9.5, 15.2 and 6.6 dB more SNR than PSK (finding 4). Does that offset leak the
class to SNR-conditioned models through the label, and to plain models
through the frame's own noise floor? And how much of the 2016 cross-domain
gap comes from that cue, or simply from scoring the two domains on different
SNR axes?

**Why kept.**
- *Open, the leakage half:*
  - BR-FiLM (2608.18395) lifts MCLDNN from 61.79 to 67.74% with the label,
    but only to 62.68% with an estimated SNR. It calls blind estimation "the
    main bottleneck" without asking why the label is worth five points more.
  - No paper examines how the label is defined (architectures digest (d)).
  - "SNR is undefined or used as an oracle" (robustness digest (b)).
  - The RML2025 Series is built on the 2016 generator code (2607.08031) and
    is unchecked for the offsets.
- *Open, the gap half:*
  - `compare_methods.py` scores RML frames at **labels** 10–18, which is
    about 22 dB and up for PSK. It scores generator frames at a **true**
    10–18 dB.
  - So the in-domain column is at least 10 dB cleaner than the cross-domain
    column. The README does not discuss this (`ideas_transfer.md`, found in
    the code). The README itself leaves the 2016 cause as "something else".
  - No intervention-based shortcut test exists in AMC (critiques digest (b),
    inference).
- *Fit:*
  - Step 0 is a day on the CPU with `tools/measure_rml2016_snr.py`.
  - One SNR-equalised copy of the training data serves both halves.
- *Distinct:* the only idea that checks a published mechanism and the
  reader's own method table at once. If the gap is an artefact, finding 2
  has to be restated.
- *Why merged:* one mechanism (class-dependent SNR as a class cue), one
  estimator, one intervention.

**First experiment.**

*Step 0, CPU, no training:*
- **Leak classifier.** Measure the SNR of every frame of the six digital
  classes (1,000 per class and label). Fit a classifier that sees only the
  label and the measured SNR and predicts the group {PSK, PAM4, QAM16,
  QAM64}, cross-fitted over five folds: 6,000 held-out decisions per label.
  Compare it with ICRNNA label by label.
- **One SNR axis.** Apply the same estimator to generator frames, so both
  domains sit on one measured-SNR axis per class. Recompute in-domain and
  cross-domain accuracy in 2-dB bins inside the readable window (about
  −13…+18 dB). Report the gap per class × bin and in the worst bin.
  - *2026-12-21 (`QAM_FLOOR_2016.md` §5): the top of this window is in the
    file, not in the estimator. On frames from a numpy replica of the
    published generator the same estimator keeps rising, to 42–58 dB at label
    18 (QPSK to QAM64, seed 0). The file's measured SNR stops near 20 dB from
    label +4 for the QAMs and from +10 for PSK; the cause is unknown.*
- The second item needs per-frame predictions. Make `compare_methods.py`
  save checkpoints, and rerun the raw and augmented cells: 2 × 5 seeds.
  These are the bank idea 8 also uses.

*Step 1, GPU:*
- **Build the equalised copy.** Add white noise to the PAM4/QAM16/QAM64
  frames until their measured SNR matches PSK at the same label. This is
  exact for labels −10…+4. Above that window it extrapolates the 1.9 dB per
  dB slope, and is flagged.
- **(i) Shortcut test.** Five-class raw ICRNNA trained on the equalised
  copy, 5 seeds. Measure cross-domain accuracy and 16QAM recall at matched
  measured SNR.
- **(ii) Leak test.** 11-class ICRNNA with a FiLM block, under four
  conditions: no side input; the label; the measured SNR; the label on the
  equalised copy. 3 seeds each, 12 runs. Leak = the gain with the label
  minus the gain with the measured SNR, on the original and on the
  equalised copy.

Decisions:
- leak classifier: 6,000 per label;
- FiLM runs: 1,650 per label per seed;
- generator: 400 per class and SNR per seed;
- RML test: 150 per class and label per seed.

The cross-domain s.d. is 0.011 over 14 seeds, so effects under about 1.5
points need all 14.

Readings fixed in advance:
- **No gap at matched SNR:** an artefact.
- **The cue-free copy closes the gap:** a shortcut.
- **Neither:** a genuine shift. Next, split the augmentation into rotation,
  flip and noise (transfer 3, step 1).

**Main risk.** The estimator reads only about −13…+18 dB, and QAM64 at labels
0 and above is already past that ceiling. BR-FiLM's code may not be public,
so the leak would be measured on the project's own conditioning.

*2026-12-21 (`QAM_FLOOR_2016.md` §5): the top of this window is in the file,
not in the estimator. On frames from a numpy replica of the published
generator the same estimator keeps rising, to 42–58 dB at label 18 (QPSK to
QAM64, seed 0). The file's measured SNR stops near 20 dB from label +4 for the
QAMs and from +10 for PSK; the cause is unknown.*

**Search phrases.**
- RadioML 2016.10a SNR label per-class offset
- SNR-conditioned modulation classification true versus estimated SNR
- SNR side information leakage modulation classification
- shortcut learning noise level modulation classification
- cross-dataset modulation classification SNR definition mismatch
- RadioML SNR label calibration in-band SNR

---

## 5. A Wald test on a deep classifier: does it keep its promise?

**Angle:** fusion. **Merges** fusion 2. It also covers surveys digest idea
(c)4 and fusion digest (c)5.

**Question.** Suppose a classifier's outputs on successive 4-symbol windows
are calibrated into log-likelihood ratios and summed in a sequential
probability ratio test. Does the realised error meet the nominal α at the
predicted average number of windows? Or does the dependence between windows
of one burst break Wald's bounds, and by how much?

**Why kept.**
- *Open:*
  - No paper combines Wald thresholds with a deep modulation classifier
    (fusion notes, open problem 20 and the section 6 gap). QAM sequential
    tests exist only from likelihoods (Lin and Kuo, Signal Processing, 1997).
  - Deep early-exit methods save computation but guarantee no error rate:
    2405.03222; BEACON (2604.08783); "calibration alone is not sufficient"
    (2508.21495).
  - Variable-length training beats averaging a short network's outputs
    (2106.10543), but nobody has tried a sequential test.
- *Fit:*
  - Stage A needs no training: `train_backbone.py` saved the 14-seed
    32-sample checkpoints.
  - Stage B is about twelve short generator runs, a day of GPU.
  - Sequential detection sits next to decision fusion.
- *Distinct:* the only idea that fuses decisions in time. It would turn
  finding 5 into a per-class law for the number of samples needed.

**First experiment.**

*Stage A, no training, RML2016.10a:*
- Run the 14 four-class 32-sample networks on the four disjoint 32-sample
  windows of each 128-sample test frame.
- Form the QAM64/QAM16 log-ratio, calibrated isotonically on validation
  windows.
- Run a truncated SPRT with at most four looks, for α ∈ {0.2, 0.1, 0.05}.
- Compare with the fixed 64- and 128-sample networks. Above 10 dB their
  recalls are QAM16 65.9 / 86.7% and QAM64 74.9 / 91.9%.
- Measure the log-ratio correlation between windows of one frame, against
  windows of different frames.
- Decisions: 21,000 sequences on the pair above 10 dB (2,100 per class per
  label).

*Stage B, generator:*
- Data: 1,024-sample bursts (128 symbols) with random phase, multipath and
  AWGN.
- Models: a 32-sample backbone, plus fixed-length references at 128, 256 and
  512 samples, 3 seeds each.
- Run an SPRT without truncation, up to 32 windows. Plot the realised error
  against the nominal α, and the average number of windows (overall and per
  class) against the error.
- Then inflate the thresholds by an effective-sample factor estimated from
  the within-burst correlation, and check whether the error returns to
  nominal.
- Decisions: 5,000 bursts per hypothesis per SNR and α.

**Main risk.** With four looks, and windows that share their fading, stage A
may show only the violation. The isotonic map is least reliable in the tails,
where the thresholds sit.

**Search phrases.**
- sequential probability ratio test modulation classification deep learning
- sequential modulation classification variable observation length neural network
- SPRT QAM classification Lin Kuo
- early exit modulation classification error rate guarantee
- calibrated neural network log-likelihood ratio sequential test dependent observations
- anytime modulation recognition sequential decision

---

## 6. Detect before you classify: a noise class and a Neyman–Pearson reference for low-SNR accuracy

**Angle:** measurement. **Merges** measurement 6. It also covers datasets
digest idea (c)2.

**Question.** Below about 0 dB the classifiers fall into a sink. AM-SSB takes
87% of all 11-class decisions at −20 dB, and BPSK plus QPSK take 98.8% in the
four-class box. With an explicit noise hypothesis:
- How much of low-SNR accuracy is detection rather than classification?
- At what measured SNR does each class become detectable in 128 samples?
- Does the network detect earlier than an energy-type detector at the same
  false-alarm rate?

**Why kept.**
- *Open:*
  - The CSP Blog proposed an AWGN class in 2020, because a classifier
    "learns to recognize noise as AM-SSB". The notes found no follow-up.
  - The effect of empty and degenerate classes on low-SNR sinks is
    unquantified (datasets digest (b)).
  - Architecture changes move accuracy only below 0 dB: 4.07 points below
    against 0.010 above (2608.15160). That is exactly where detection may be
    the bottleneck.
- *Fit:*
  - 5–10 seven-class ICRNNA runs.
  - The reference is the reader's own out-of-band SNR estimator, used as a
    test statistic on the CPU.
  - A signal-or-noise decision at a fixed false-alarm rate is the
    home ground of detection theory. It is also the decision that fuses most
    naturally across receivers.
- *Distinct:* the only idea about the low-SNR half. It complements idea 1,
  which covers the high-SNR ceiling.

**First experiment.**
- **Data.** RML2016.10a's six digital classes plus a seventh "noise" class.
  First run a two-sample check between synthetic complex white Gaussian
  noise and the pickle's AM-SSB frames, because the pickle's noise is not
  exactly white below −13 dB.
- **Model.** ICRNNA, 5 seeds, with per-frame normalisation, so that
  detection must use spectral shape.
- **Reference.** The ratio of in-band (|f| < 0.084) to out-of-band power, at
  a stated false-alarm rate.
- **Measured per label and per measured-SNR bin:**
  - miss and false-alarm rates;
  - the network's detection ROC (score 1 − p(noise)) against the reference's;
  - accuracy split as P(detect) × P(correct | detected);
  - where the −20 dB decisions go once "noise" is an option.
- **Decisions.** 900 signal decisions per label per seed (4,500 over 5
  seeds). 3,000 noise frames per seed, which gives a 1% false-alarm rate to
  about ±0.2 points.

**Main risk.** Seven classes with a noise class are not comparable with
published 11-class numbers; the deliverable is the decomposition, not a
score. The reference is energy-type, not optimal.

**Search phrases.**
- noise class modulation classification RadioML AM-SSB
- joint signal detection and modulation classification deep learning low SNR
- Neyman-Pearson detection modulation classifier ROC
- energy detector versus deep learning detection 128 samples
- low SNR modulation classification detection versus classification decomposition
- signal presence detection before modulation recognition

---

## 7. Unseen modulations: where they land, whether the frame allows flagging them, and whether three classifiers flag them better than one

**Angle:** transfer + fusion. **Merges** transfer 6 and fusion 6. It also
covers open-set digest ideas (c)2 and (c)4.

**Question.** When a modulation no network was trained on arrives, does each
network send it where the likelihood rule restricted to the known classes
would? Can a likelihood novelty test flag it from the same 16 symbols when
the network cannot? And are three networks' "unknown" flags conditionally
independent given an unknown, or does the shared family sink make them miss
the same frames?

**Why kept.**
- *Open:*
  - OSCAL (2611.40870) shows that routing does not predict detectability.
    Unseen 8PSK goes 98.8% to QPSK at a per-class AUC of 46.99, and scores
    89.63 once QPSK is also held out. It calls "semantic grounding versus
    rejection margin" open. It states "routing follows modulation physics"
    without measuring it, from one seed.
  - PRISM-AMC (2611.06066) leaves five held-out classes at AUROC 0.48–0.54
    and calls for feature-space novelty.
  - Correlated unknown-detectors have not been analysed with detection
    theory (open-set digest (b), inference):
    - 2611.25304 fuses two such detectors without modelling dependence;
    - Zheng et al. (1909.06031) name open-set cooperative classification
      as open.
- *Fit:*
  - On the generator, with linear classes in AWGN and a random phase, the
    likelihood is exact and the SNR axis is true (finding 4 does not
    apply).
  - Trainings are short.
  - Censoring sensors and fusion of censored dependent data (He and
    Varshney, 1503.07826) are decision-fusion theory.
- *Distinct:* the only open-set idea. It takes finding 3 from "where unseen
  classes land" to "why, and whether that can be detected".
- *Why merged:* transfer 6 is the single-detector bound that fusion 6 needs,
  and both are leave-one-out trainings on the same held-out classes.

**First experiment.**
- **Data.** Generator BPSK, QPSK, 8PSK, PAM4, 16QAM and 64QAM, all also in
  RML2016.10a: 128 samples (16 symbols, RRC 0.35), random phase, AWGN at
  true SNR −4…+20 dB, known timing, no multipath.
- **Networks:**
  - ICRNNA `backbone(5)`, leaving one class out: 6 classes × 3 seeds = 18
    runs;
  - for the fusion stage, LSTM2 and MCLDNN (`literature_models.py`) with
    8PSK and 64QAM held out (fixed in advance), 2 seeds each: 8 runs.
- **Likelihood** (the SNR is given, so this is a genie bound; the phase is
  marginalised on a 64-point grid):
  - routing: the argmax over the known classes;
  - novelty: −max over known k of log p(r | k);
  - oracle: log p(r | held-out) − max over known k of log p(r | k).
- **Network scores.** Maximum softmax, maximum logit, energy, and Mahalanobis
  distance on the penultimate layer. Each local flag is set at 5% false
  alarm on known validation frames. Disagreement between the three networks
  is a fourth flag.
- **Measured per held-out class and SNR:**
  - the routing distribution, and frame-by-frame agreement with the
    likelihood;
  - AUROC with bootstrap intervals, and P_D at 5% P_F;
  - the flags' conditional correlation under known and under unknown;
  - fused P_D at 5% P_F for OR, majority, Chair–Varshney, Kam–Zhu–Gray and
    disagreement.
- **Decisions.** 2,000 unseen and 10,000 known frames per class, SNR and
  seed; the standard error of a routing share is at most 1.1 points.
- **Checks:**
  - At 4 symbols, 1/8 of 8PSK frames lie entirely on one QPSK subset
    (2 × (1/2)^4) and cannot be flagged. The bound must show that floor.
  - The routing predictions are read from the likelihood before training.
- **Second stage.** The RML2016.10a run of fusion 6, with WBFM and GFSK
  held out.

**Main risk.** Exactness costs realism: no timing error, no multipath. The
held-out classes were chosen knowing finding 3's sinks, so they must be
pre-registered.

**Search phrases.**
- open-set modulation classification likelihood ratio unknown modulation
- unknown modulation detection ensemble disagreement
- out-of-distribution detection modulation classification leave-one-class-out
- fusion of correlated out-of-distribution detectors
- censoring sensors decision fusion unknown hypothesis
- unseen modulation absorbed nearest known class open set recognition

---

## 8. Label-free estimation after a domain change: predict each detector's accuracy, then re-estimate the fusion rule

**Angle:** transfer + fusion. **Merges** transfer 1 and fusion 4. It also
covers cross-field digest idea (c)1, fusion (c)4, domain (c)3 and critiques
(c)1.

**Question.** After a move from RML2016.10a to a new domain, does the
agreement between classifiers on unlabelled target frames predict their
target accuracy (agreement-on-the-line)? Can the same unlabelled decisions
re-estimate a fusion rule whose operating points and correlations have
moved? Liang et al. predict both will overestimate where a physical cue
carries the gap, as under a roll-off change.

**Why kept.**
- *Open, the prediction half:*
  - Agreement- and accuracy-on-the-line (2206.13089, 2107.04649) have never
    been tested on RF (cross-field digest (b), first item).
  - RF performance prediction (LEEP/LogME, 2206.08329) needs labels.
  - Liang et al. (2305.02995) predict an overestimate under spurious cues.
- *Open, the fusion half:*
  - Robust fusion under changing conditions is named open (2611.26442).
  - Under shift, FuseAMC fusion "tracks the two streams down" (2611.05937),
    without re-estimating the rule.
  - Label-free estimation of member accuracy (Parisi et al., 1303.3257;
    Jaffe et al., 1407.7644 and 1510.05830) has never been applied to RF.
  - Error correlation under shift is unmeasured (domain digest (b)).
  - WhiteNet's models tied in-distribution split 22.0 against 73.6% out of
    it, and finding 6's tie is untested across domains.
- *Fit:*
  - Day one needs no training.
  - The rules come from decision-fusion theory.
  - About a day of Colab GPU for the bank.
- *Distinct:* the only idea that predicts accuracy under shift without
  labels.
- *Why merged:* both use agreement on unlabelled frames in place of labels,
  with the same checkpoints and targets.

**First experiment.**

*Day one, no training:*
- The 15 literature checkpoints (ICRNNA, LSTM2, MCLDNN, PET-CGDNN and VT-CNN2
  × 3 seeds), with the softmax restricted to the five shared classes (BPSK,
  QPSK, 8PSK, 16QAM, 64QAM). Same-seed models share test frames: 30
  cross-architecture pairs.
- In-distribution set: RML2016 test frames at labels 0–18, 7,500 per seed.
- Targets, 400 frames per class and true SNR over 0–18 dB (20,000 per
  target):
  - generator default (β 0.35);
  - β 0.2 and 0.7;
  - carrier offset ±0.005;
  - multipath;
  - RML22;
  - MIGOU-MOD if its licence allows.
- Fit the probit accuracy line and agreement line, and give each model's
  label-free predicted accuracy with its signed error in points.
- Predictions written down first: within 2 points on the noise and channel
  targets; an overestimate under the β change for raw-input models.

*Then the bank (shared with idea 4):*
- Five-class ICRNNA under the 2016 `compare_methods` protocol, checkpoints
  saved: raw, standard augmentation and whitening at 33 bins, 5 seeds each
  (15 runs). Add a cumulant classifier (`features.py`).
- Rules estimated on the source: majority, Chair–Varshney, Kam–Zhu–Gray and
  logistic stacking. Apply them to 16QAM against 64QAM and to the five-class
  problem.
- Compare with label-free re-estimates on target decisions (spectral
  meta-learner; Jaffe–Nadler–Kluger) and with an oracle fitted on half the
  labelled target frames.
- Measure P_D, P_F and the conditional correlations on both domains.
- Take SNR bands from idea 4's blind estimator, not from RML labels.
- Decisions: the target QAM pair above 10 dB, 4,000 per seed (20,000 in all);
  source 1,500 per seed.

If the in-distribution accuracies cluster too tightly for a line, add
transfer 1's 20 trainings: 5 architectures × raw/augmented × 1,000 or 250
frames per cell, with early-epoch checkpoints.

**Main risk.** The default 2016 gap is small (0.948 against 0.920), so the
β, carrier-offset and RML22 targets must make the shift bite. The label-free
estimators assume independence or one dependence model, which an error
correlation near 0.8 violates.

**Search phrases.**
- agreement on the line wireless signal classification
- predicting out-of-distribution accuracy without labels modulation classification
- spectral meta-learner unsupervised ensemble decision fusion
- decision fusion rule under distribution shift unlabeled target
- label-free accuracy estimation radio frequency classifiers
- error correlation between classifiers under domain shift fusion

---

## 9. M-ary fusion of correlated classifiers: where the dependence lives, and what it costs to estimate

**Angle:** fusion. **Merges** fusion 3. It also covers fusion digest idea
(c)2.

**Question.** For eleven-class decisions from correlated classifiers, how
many labelled frames does a rule that models dependence need before it beats
the rule that assumes independence? Does modelling dependence only on the
class pairs the confusion matrix flags get there with about ten times fewer
frames?

**Why kept.**
- *Open:*
  - The correlated-decision rules are binary and assume a known joint
    distribution: Kam–Zhu–Gray (IEEE TAES 1992), Drakopoulos–Lee (1991),
    vine copulas (1803.09350).
  - The only multi-class Bahadur–Lazarsfeld extension found is an
    application (Papadopoulos, Remote Sensing 2026).
  - The 2026 fusion survey (2611.26442) has only a short M-ary section.
  - No source gives a sample complexity (fusion notes, open problems 16 and
    17).
  - The dependence has structure: 17 models act as 2.5–3.6 independent
    voters (2603.17111).
- *Fit:*
  - CPU only, a few days, on the saved decisions.
  - It extends the reader's binary result, where Kam–Zhu–Gray reached the
    floor with 375 frames per hypothesis but lost to Chair–Varshney with 75.
- *Distinct:*
  - Idea 1 asks where the dependence comes from; this asks what it costs to
    estimate.
  - It shares data with idea 1 and runs after it, because idea 1's strata
    may give a cheaper dependence model.

**First experiment.**
- **Data.** The saved vote frame files, with three and with five models:
  99,000 frames over 3 seeds.
- **Rules:**
  - plurality vote and softmax average;
  - the M-ary independence rule (the sum of log P(u_i | class) from each
    confusion matrix);
  - the full joint table (1,331 cells per class);
  - sparse dependence: joint tables only on the blocks the confusion matrix
    names ({QAM16, QAM64}, {AM-DSB, WBFM}, {QPSK, 8PSK}, and the low-SNR
    sink class);
  - second-order Bahadur–Lazarsfeld on one-against-rest encoding.
- **Learning curve.** Per seed and label, estimate on n = 10, 25, 50 and 100
  frames per class (of 150) and score the rest, over 200 draws. Above
  10 dB, also pool the five labels (750 per class per seed), with n up to
  400.
- **Band fixed in advance: −8…+2 dB**, where the three models disagree on up
  to 14% of frames. Above 10 dB a tie is expected: the vote is at 92.34%
  against a ceiling of 93.56%.
- **Measured:**
  - fused accuracy against n, with its spread;
  - the n at which each dependence model overtakes the independence rule;
  - the number of empty joint cells;
  - the distance to the ceiling and to the cross-fitted floor.
- **Decisions.** 4,950 per label; at n = 100, 1,650 scored per draw per
  label.

**Main risk.** The networks are so alike (error correlation 0.76–0.82) that
every rule may tie within sampling noise. Differences may appear only with
the five-model set, whose diverse member (VT-CNN2) is weak.

**Search phrases.**
- multiclass decision fusion correlated classifiers Bahadur Lazarsfeld
- M-ary distributed detection correlated local decisions
- behaviour knowledge space combination dependent classifiers sample size
- copula-based multiclass decision fusion
- learning fusion rules from limited training data correlated sensors
- ensemble fusion rule modulation classification dependence

---

## 10. Is a domain gap the sum of its causes? Single-factor interventions on 2016-format data

**Angle:** measurement. **Merges** measurement 5. It also covers critiques
digest idea (c)2 and surveys (c)5.

**Question.** Take a 128-sample gap with several known channel differences:
the carrier-offset walk, clock offset, multipath profile and Doppler. Do the
single-factor interventions add up to the full gap, so that a gap budget
measured once predicts accuracy on a new target? Or do the factors interact
so strongly that "the cause of the gap" is not a well-posed question?

**Why kept.**
- *Open:*
  - Survey L (2609.04707) asks evaluations to "separate the effects of
    dataset shift, signal-condition shift, task shift, and adaptation
    strategy". No source measures the cause of a gap by intervention
    (surveys digest (b)).
  - CorteXforge (2610.26999) does not explain its collapse, and Snoap et al.
    find it "much less clear why" IQ networks fail.
  - DKDNet (2607.08031) reports 23.9% source-only accuracy from RML22-AWGN
    to RML22, with no split by impairment.
  - Shifts have been compared only in pairs (2210.01158).
- *Fit:*
  - Public data in the 2016 format (the RML2025 Series).
  - The GNU Radio rebuild of the 2016 chain already exists.
  - The interventions are test-only; the source models need 10 runs.
- *Distinct:* it turns the project's own method (finding 1, attribution by
  intervention) into a tool. It is the only factorial idea.

**First experiment.**
- **Data.** The RML2025 Series: RML2016.10a format, 128 samples, 8 samples
  per symbol, 1,000 frames per class and label, subsets AWGN, Ri1–3 and
  Ray1–3. Replica frames from the GNU Radio rebuild, in which each factor is
  a separate argument.
- **Classes.** BPSK, QPSK, 8PSK, PAM4, QAM16 and QAM64.
- **Source models.** ICRNNA and LSTM2 on replica AWGN frames, 5 seeds each.
  Acceptance check: their accuracy on the public RML2025 AWGN subset must
  fall within the in-domain spread.
- **Interventions, test only.** Replica test sets for all 16 subsets of the
  four factors, at the RML2025 level-3 settings read from its public
  generator scripts. They give main effects, interactions and Shapley
  values.
- **External check.** Fit the additive model on the replica, then predict
  accuracy on the public Ri1–Ray3 subsets, with an interval on the
  prediction error.
- **Decisions.** Labels 0…18 only: 60,000 per condition per seed.
- **Step 2, if time allows.** Augment one factor at a time and test whether
  the recoveries add.

**Main risk.** The replica may not match RML2025's parameters or GNU Radio
version, so keep the additivity test inside the replica. In GNU Radio 3.10
one seed drives the whole channel and repeats run to run
(`tools/rml2016_channel_audit.py`), so replica frames need varied seeds.

**Search phrases.**
- attribution of domain gap modulation classification channel impairments
- factorial ablation channel impairments deep learning modulation recognition
- carrier frequency offset multipath Doppler impairment sensitivity modulation classification
- RML22 impairment ablation cross-domain modulation classification
- Shapley value attribution of distribution shift factors
- synthetic to real gap modulation classification which impairment matters

---

## Shared machinery and an order for a semester

**What the ideas share.**
- **The saved 99,000 decisions:** ideas 1 and 9 (CPU).
- **The measured-SNR estimator:** idea 4 builds the shared axis; ideas 6
  and 8 read SNR bands from it.
- **Generator likelihood code** (ALRT over phase × gain grids): built in
  idea 2, reused by ideas 3 and 7. The generator bursts of idea 3 also serve
  idea 5's stage B.
- **The five-class checkpoint bank** (after the one change to
  `compare_methods.py`): ideas 4 and 8.

**Order.**
1. **Weeks 1–3, CPU and existing checkpoints:** idea 1, idea 4's step 0, and
   idea 5's stage A. No new training is needed beyond the bank.
2. **Weeks 3–8:** idea 2 (the likelihood code and 48 short runs), then idea 3
   on the same code. Idea 9 runs on the CPU while the GPU is busy.
3. **The rest of the semester, by thesis direction:**
   - domain shift: idea 4, then 8, then 10;
   - open set: idea 7;
   - low SNR: idea 6.

Idea 5's stage B fits wherever the generator bursts of idea 3 exist.
