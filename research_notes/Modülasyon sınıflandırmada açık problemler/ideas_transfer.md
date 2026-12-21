# Research ideas: borrowed methods and the unknown

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the
project's finding 5 as frame length or symbol count setting the high-SNR
QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy
replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700
training frames per (class, label) and 1.39% at 5,600, at the same 128
samples. More frames also brought 8× the gradient updates, and the two are not
yet separated. The 64- and 32-sample counts were measured at 700 training
frames per cell; whether shorter frames would also fall with more data is
untested. The 32-sample QPSK → BPSK counting argument (at most 2/16) is
unaffected. The notes below are left as written.*

Written 10 December 2026 from `00_project_context.md`, the twelve digests in
`digests/`, and the full text of `cross_field_ideas.md`. Where a digest was
too short, entries were checked in the full topic files:
- `openset_fewshot_incremental.md`: the OSCAL and PRISM-AMC protocols, and
  MIGOU's recording conditions;
- `foundation_models_selfsupervised.md`: which encoders are released, and
  "Observations Drift";
- `fusion_cooperative_uncertainty.md`: PhyCal and its code, and ideas E–G;
- `datasets_benchmarks_reproducibility.md`: MIGOU-MOD and RML22.

Repository facts come from `src/` (`compare_methods.py`, `domains.py`,
`modem.py`, `model_zoo.py`, `literature_models.py`, `augment.py`),
`tools/measure_rml2016_snr.py`, `README.md` and `NOISE_2016.md`, so that each
experiment starts where the code is. `ideas_fusion.md` was read so that the
two sets of ideas do not overlap. No web tools were used.

**Conventions.**
- "Finding N" is the reader's own numbered result in `00_project_context.md`.
  It is not a literature source.
- Sources are cited by arXiv id or venue, as they appear in the notes.
- *Inference* marks a claim that no source makes.
- **Scope.** RML2016.10a; the reader's generator (`domains.SyntheticDomain`,
  `src/modem.py`); and public data in the 2016 format: RML22 (synthetic,
  10 classes, 128 samples) and MIGOU-MOD (over the air, 128 samples,
  RML2016.10a's eleven class names). Following the 2026-10-06 decision, there
  is no 2018 work.

**Rules common to all six.**
- Every number carries the count of decisions behind it.
- Trainings pass `best_epoch + patience <= ceiling`, use three-way splits, and
  write new output files.
- On RML2016.10a the SNR is quoted as a *label*. A comparison between domains
  uses one measured-SNR axis, from the same estimator applied to both domains.
  The out-of-band estimator in `tools/measure_rml2016_snr.py` assumes
  root-raised-cosine (RRC) pulses with roll-off 0.35 at 8 samples per symbol,
  which fits both RML2016's digital classes and the default generator.
- **Checkpoints must be saved.** `compare_methods.py` does not save them now.
  Ideas 1–4 share one bank of saved five-class checkpoints (see "How the six
  fit together"), so this is one change, made once.

**A fact found while preparing these ideas.** It matters for ideas 1–4.

In the 2016 method table, "≥ 10 dB" means two different things.
- `compare_methods.py` scores RML2016.10a test frames at **labels** 10–18.
- It scores generator frames at a **true per-sample SNR** of 10–18 dB
  (`modem.awgn`).
- By `NOISE_2016.md`, label 10 is about 22 dB per-sample SNR for PSK
  (2 × label + 2.4, from the rebuilt chain; the file itself is unreadable
  above 18–22 dB). QAM16 and QAM64 carry a further +9.5 and +15.2 dB.
  - *2026-12-21 (`QAM_FLOOR_2016.md` §5): the 18–22 dB top is in the file, not
    in the estimator, which keeps rising on a numpy replica of the published
    generator (42–58 dB at label 18, seed 0). The file's measured SNR stops
    near 20 dB from label +4 for the QAMs and +10 for PSK; the cause is
    unknown. If it is real noise, the file's frames at labels ≥ 10 sit near 20
    dB rather than on the line; if it is out-of-band content counted as noise,
    their true SNR is higher than read.*

So the in-domain column is scored at least 10 dB cleaner than the
cross-domain column. The README's method-table section does not discuss this
(*inference*, from the code and `NOISE_2016.md`). How much of the 0.028 gap,
and of 16QAM's 0.770 cross-domain recall, it explains is unmeasured. Idea 3
measures it first.

## The six at a glance

| # | the question in one line | borrowed from | data | new trainings | GPU |
|---|---|---|---|---|---|
| 1 | Can accuracy on a new domain be predicted without labels, and does the prediction fail where a physical cue carries the gap? | agreement-on-the-line | RML2016 → generator variants, RML22, MIGOU | 20 (+15 existing) | ~2 days |
| 2 | Does test-time adaptation still help when the receiver hears one emitter at a time? | TENT, BN adaptation | same targets | shared bank (15) | hours beyond the bank |
| 3 | Is the 2016 gap a domain shift, an SNR-axis artefact, or a shortcut? | shortcut / group robustness, DFR | RML2016 → generator | 25 | 1–2 days |
| 4 | Which variable should conformal sets be calibrated on so that coverage survives a domain change? | Mondrian / weighted conformal, PhyCal | same targets | none beyond the bank | none |
| 5 | Which nuisance does a frozen pretrained IQ encoder encode, and does that predict what shifts it survives? | linear probing, "Observations Drift" | factorial generator set + RML2016 | 0–1 | hours |
| 6 | Do unseen modulations land where the likelihood rule restricted to the known classes sends them, and can that rule detect them? | open-set recognition vs a Bayes reference | generator (6 linear classes) | 18 (+12) | ~1–2 days |

---

## 1. Predicting cross-domain accuracy without labels: where agreement-on-the-line holds and where it breaks

**Question.** Take many checkpoints trained on RML2016.10a.
- Does their accuracy on a new domain fall on a line with their in-domain
  accuracy (accuracy-on-the-line)?
- Does their pairwise agreement, which needs no labels, fall on the same line
  (agreement-on-the-line)? If so, the accuracy of a new model on unlabelled
  target frames can be predicted.
- Which shifts break the prediction? Candidates are a noise or channel change
  and a change in the transmitter's spectral envelope. For the second, Liang
  et al. predict an overestimate.
- The five architectures tie in-distribution (finding 6). Do they still tie
  out of it?

**Why it is open.**
- **Untested in RF.**
  - Agreement-on-the-line: Baek et al., NeurIPS 2022, arXiv 2206.13089.
  - Accuracy-on-the-line: Miller et al., arXiv 2107.04649.
  - Neither has been tested on RF data. Second-pass searches found no RF
    application (`cross_field_ideas.md` Q1, open problem 1).
- **RF performance prediction still needs labels.** LEEP and LogME (Wong et
  al., arXiv 2206.08329) need "a labelled target raw In-phase/Quadrature
  dataset".
- **The method has a known failure mode.**
  - Liang et al. (ICML 2023, arXiv 2305.02995): with spurious correlation,
    agreement "would systematically overestimate performance".
  - Miller et al.: Camelyon17-WILDS shows no line at all.
- **There is an RF counterexample to the line on a neighbouring task.**
  - WhiteNet (arXiv 2608.06581), on 802.11 identification: models tied
    in-distribution (81.5 vs 81.6%) split 22.0 vs 73.6% out of it.
  - The domain digest marks the reader's five-architecture tie as untested
    across domains.
- **Scope of the method.**
  - It holds only for neural networks (Baek et al.).
  - For fine-tuned foundation models, only random head initialisation induces
    it (Saxena et al., arXiv 2404.01542).

**First experiment.**
- **Source and ID set.** RML2016.10a, the five shared classes (BPSK, QPSK,
  8PSK, 16QAM, 64QAM), labels 0…18.
  - Agreement is computed only between models that share a split (the same
    seed). ID agreement is therefore always measured on common held-out
    frames: 5 × 10 × 150 = 7,500 per seed.
- **Checkpoints, about 100, chosen to spread ID accuracy.**
  - **Day one, no training.** The 15 existing literature-comparison
    checkpoints (ICRNNA, LSTM2, MCLDNN, PET-CGDNN, VT-CNN2 × 3 seeds), with the
    softmax restricted to the five shared classes. Same-seed models share
    their test frames, so this gives 30 cross-architecture pairs.
  - **New.** Five-class runs with `train_backbone.py --arch … --classes`:
    5 architectures × 2 front ends (raw, standard augmentation) × 2 training
    sizes (1,000 and 250 frames per cell). Ceiling 100, patience 20,
    checkpoints at epochs 2, 4, 8, 16 and best. That is 20 trainings and about
    100 checkpoints.
  - `train_backbone.py` has no augmentation option. Adding one that reuses
    `augment.py`'s literature set, as `compare_methods.py` does, is the one
    code change this needs.
  - **Model-side control.** ICRNNA on whitened input (33 bins, the best width
    at 128 samples), 2 seeds. It cannot read the envelope.
- **Targets.** All are labelled, so the label-free prediction can be graded.
  Each has 400 frames per class and true SNR over 0…18 dB, which is 20,000
  frames per target.
  - **Envelope.** The generator as used in the method table (β = 0.35,
    8 samples per symbol), and generator variants with β = 0.2 and 0.7. These
    dose the envelope cue.
  - **Channel.** Generator variants with a carrier offset of ±0.005
    cycles/sample, and with `modem.multipath`.
  - **Other data.** RML22, sub-sampled to 400 per class and SNR. MIGOU-MOD,
    over the air, 2,000 per class and distance, if its licence allows.
    Optionally, the seven channel conditions of the RML2025 Series (2016
    format, `domain_shift_generalization.md`).
- **Measured, per target.**
  - The probit-scale line of ID against OOD accuracy over models: slope,
    intercept, R².
  - The same line for ID against OOD agreement over cross-architecture pairs.
  - The predicted OOD accuracy of every model. The agreement line is fitted
    on unlabelled frames and applied to that model's ID accuracy. Report the
    mean signed error and the mean absolute error against the true OOD
    accuracy, in points.
  - Whether the five architectures, tied in-distribution, split on any target.
- **Decisions.**
  - ID: each accuracy or agreement is over 7,500 frames (standard error
    about 0.4 points at 85%).
  - OOD: each is over 20,000 frames.
  - Each target's prediction error is averaged over about 100 models.
- **Predictions, written down before the run.**
  - For the noise and channel targets, the lines hold and the label-free
    estimate is within 2 points.
  - Under the β change, the estimate for raw-input models overestimates
    (Liang et al.), while the estimate for whitened models does not.

**Interesting either way.**
- **The lines hold and the estimate is good.** This is the first label-free
  estimate of cross-domain AMC accuracy, a number a deployer can compute
  before collecting a single label.
- **It overestimates only under the envelope change.**
  - Liang et al.'s mechanism is then shown in RF, and the size of the
    overestimate measures how much the shortcut is worth.
  - Raw and whitened models giving different label-free estimates on the same
    target would be a label-free hint of a shortcut (*inference*).
- **There is no line, as on Camelyon17.**
  - In-domain model selection then says nothing about deployment.
  - That is a measured argument for the reader's interventional method, and
    an answer to the surveys' call for attribution (survey L, arXiv
    2609.04707).
- **Either way, the tie.** It answers whether the five-architecture tie
  (finding 6) survives a domain change, which WhiteNet suggests it may not.

**Builds on.**
- Finding 6: the tie, tested out of distribution.
- Finding 8: an error correlation of 0.76–0.82 is the high-agreement regime
  the method needs.
- Findings 1 and 2: the envelope as a cue, and whitening and augmentation as
  model families.
- Finding 4: targets indexed by true SNR.

**Main risk.**
- **Spread.** The tied architectures cluster in ID accuracy. The line then
  rests on early-epoch and small-data checkpoints, whose OOD behaviour may
  differ from converged ones.
- **Probit instability.** Agreement near 1 at high SNR makes the probit
  unstable, so the band starts at 0 dB.
- **Effect size.** The default 2016 gap is small. Errors of 1–2 points may be
  at the resolution of the method; the β, carrier-offset and RML22 targets are
  there to make the shift bite.
- **Overlap.** `ideas_fusion.md` idea 4 uses agreement as a side check on
  fusion members. Share the checkpoints and do not report the same number
  twice.

**Compute.** 20 trainings at 128 samples, about two GPU-days. Then inference of
about 100 checkpoints on 6–8 targets, and CPU analysis.

**Why it outlasts a bigger model.** The estimator is model-agnostic. It has
already been shown for fine-tuned foundation models (Saxena et al.). What
this measures is which RF shifts break it, which is a property of the shift,
not of the model.

---

## 2. Test-time adaptation when the receiver hears one emitter at a time

**Question.** Label-free test-time adaptation (TTA) comes in two common forms:
re-estimating BatchNorm statistics, and TENT's entropy minimisation. Both
assume a test batch that mixes classes. A receiver listening to one emitter
sees one modulation, at roughly one SNR, for many frames.
- Which physical shifts can TTA undo on ICRNNA?
- Does it still help when the batch is one class at one SNR, or does it hurt?
- At low SNR, does entropy minimisation drive frames further into the sink?

**Why it is open.**
- **TTA in AMC is one method.**
  - zDNA (NSF PAR 10485777; venue and numbers not retrievable) adapts BN
    statistics and affine parameters with an entropy loss, on RadioML
    2018.01A under changing SNR.
  - RFF-TTA (AAAI-26) does TTA for RF fingerprinting, not AMC.
- **No TTA under a generator or pulse-shape shift.** Second-pass searches
  found none (`cross_field_ideas.md` Q2, open problem 2). The zDNA group's
  arXiv TTA paper, DARDA (arXiv 2409.09753), is vision only.
- **The source method.** TENT (arXiv 2006.10726).
- **Entropy-based objectives meet known RF trouble.**
  - PhyCal (arXiv 2611.40779): "low-SNR overconfidence corrupts score
    quantiles and pseudo-labels".
  - Lehmann et al. (arXiv 2608.16614): confidence-based methods "cannot defer
    around confidently wrong predictions".
  - At −20 dB the reader's four-class box sends 98.8% of its decisions to
    BPSK and QPSK (`SNR_2016.md`). That minimising entropy there would
    reinforce the confident wrong answers is *inference*.
- **Adapting without "overwriting" pretrained structure** is open (RFPrompt
  authors, arXiv 2605.03279).
- **The single-emitter batch.** No note discusses how an RF test batch is
  composed. This framing is *inference*.

**First experiment.**
- **Models.** ICRNNA (`backbone(5)`), the five shared classes, the 2016
  `compare_methods` protocol, 5 seeds, checkpoints saved.
  - Three front ends: raw, standard augmentation, and whitening at 33 bins.
    These 15 trainings are the bank shared with ideas 1, 3 and 4.
  - ICRNNA has four BatchNorm layers (after conv1, after conv2, after the
    BiLSTM stack, and in the classifier). The four literature models have
    none, so the study is on ICRNNA only, and says so.
- **Targets.** The suite of idea 1: generator default, β = 0.2 and 0.7,
  carrier offset, multipath, RML22, MIGOU-MOD.
- **TTA variants.**
  - (a) None.
  - (b) BN statistics re-estimated on target frames, with no gradient.
  - (c) As (b), with source and target statistics mixed at weight 0.5.
  - (d) TENT: entropy minimisation on the BN affine parameters, one Adam step
    per batch, online. Hyperparameters are fixed on the default generator
    target before the other targets are run.
- **Batch regimes,** batch size 128:
  - **A** — independent draws, mixed classes and SNRs (the textbook setting);
  - **B** — one SNR, mixed classes;
  - **C** — one class at one SNR (one emitter);
  - **D** — a stream made of runs of 512 frames of one class, switching class
    between runs.
- **Measured.**
  - Accuracy per target × regime × SNR, and per-class recall.
  - **Sink mass**: the share of decisions taken by the most-predicted class.
  - In regime D, accuracy against position in the stream (does TENT drift?).
- **Decisions.**
  - Per target and seed: 20,000 frames over 0…18 dB, which is 400 per class
    and SNR per seed and 2,000 over 5 seeds.
  - The sink check at −20…−10 dB: 400 per class and SNR per seed.
- **Predictions, written down before the run.**
  - In regime A, BN re-estimation recovers part of the β and multipath losses
    but not the carrier-offset loss. A rescaling of activations can absorb a
    first-order change; it cannot absorb a frequency offset.
  - In regime C, both BN re-estimation and TENT score below no adaptation.
  - At or below −10 dB, TENT raises the sink mass.

**Interesting either way.**
- **TTA works in A and fails in C.** The batch is then the problem, not the
  method.
  - That gives a design rule: adapt on statistics pooled over emitters, or do
    not adapt.
  - A zDNA-style deployment claim would need a statement of batch
    composition.
- **TTA works even in C.** The shift then lives in class-independent
  statistics (noise level, envelope). Adaptation becomes a free, label-free
  counterpart of whitening that needs no retraining.
- **TENT raises the sink.** This would be the first RF demonstration that
  entropy minimisation amplifies a known failure mode. It ties finding 3's
  sink to the TTA literature.
- **Either way,** it says whether a step taken at inference time can match
  what augmentation buys at training time (0.968 cross-domain).

**Builds on.**
- Findings 1 and 2: whitening and augmentation as the training-time
  counterparts.
- Finding 3 and `SNR_2016.md`: the low-SNR sink.
- Finding 4: targets on a true-SNR axis.

**Main risk.**
- **Little to recover.** The default 2016 gap is small (0.948 against
  0.920). The β, carrier-offset, multipath and RML22 targets are there to make
  the shift bite.
- **One layer may dominate.** BN-only adaptation on ICRNNA may be dominated by
  the BatchNorm after the LSTM stack.
- **Tuning.** TENT's learning rate and number of steps can be tuned to any
  answer. Hence they are fixed on one target first.

**Compute.** No trainings beyond the shared bank (about a GPU-day). TTA itself
is inference plus a few gradient steps: hours.

**Why it outlasts a bigger model.** Any normalisation-based adaptation of a
model of any size needs a batch. That one receiver hears one emitter at a
time is a property of deployment, not of the model.

---

## 3. The 2016 gap: domain shift, SNR-axis artefact, or shortcut?

**Question.** Compare RML2016.10a and the generator at the same measured SNR,
per class.
- Is there still a gap left for augmentation to close?
- If there is, does it come from RML2016.10a's class-dependent SNR acting as a
  shortcut?
- Is the noise component of the augmentation what removes it?

**Why it is open.**
- **The repository leaves the cause open.** README: "On 2016 the gap is small
  and something else, and augmentation is what closes it."
- **No intervention-based shortcut test exists in AMC** (critiques digest,
  *inference*). Maroto et al. (arXiv 2103.14977) find that AMC networks use
  "spurious correlations", but by adversarial analysis, not by intervention.
- **The shortcut toolkit has never been applied to RF** (`cross_field_ideas.md`
  Q3, gaps; searches for shortcut, worst-group and last-layer retraining in RF
  returned nothing).
  - Hermann et al. (ICLR 2024, arXiv 2310.16228): a feature is used according
    to how predictive it is and how easily it can be extracted.
  - Tsoy and Konstantinov (arXiv 2510.26560): the "hardness of designing
    general methods" of mitigation.
  - Kirichenko et al., last-layer retraining (DFR, ICLR 2023, arXiv
    2204.02937): networks that rely on spurious features "still often learn
    core features".
- **Definitional SNR mismatch is a known confound between datasets.** Snoap
  et al. (arXiv 2307.02450) put RadioML 2018 and CSPB about 8 dB apart. The
  domain digest lists "SNR-definition mismatch as a confound" as an open
  inference.
- **The SNR label carries class information.** BR-FiLM (arXiv 2608.18395)
  gains 5.95 points over MCLDNN when given the RML2016.10a label as its SNR,
  and 0.89 when given an estimate.
- **The axis mismatch in the method table** (see the note at the top).

**First experiment.**
- **Step 0: re-index, no new training beyond the bank (a day).**
  - Apply the out-of-band estimator to generator frames as well as RML
    frames, pooled per class and label (or SNR) as in `NOISE_2016.md`.
  - Put both domains on one measured-SNR axis per class. Recompute in-domain
    and cross-domain accuracy per class in 2-dB bins inside the readable
    window (about −13…+18 dB measured).
    - *2026-12-21 (`QAM_FLOOR_2016.md` §5): the top of this window is in the
      file, not in the estimator. On frames from a numpy replica of the
      published generator the same estimator keeps rising, to 42–58 dB at
      label 18 (QPSK to QAM64, seed 0). The file's measured SNR stops near 20
      dB from label +4 for the QAMs and from +10 for PSK; the cause is
      unknown.*
  - Groups are class × measured-SNR bin. Report the gap per group and in the
    worst group.
  - Models: the raw and augmentation checkpoints of the bank, 5 seeds each.
- **Step 1: take the augmentation apart.** Rotation only, conjugate flip only,
  and noise only (`augment.add_noise`, 5–40 dB). 3 × 5 seeds = 15 trainings.
- **Step 2: an RML training set with the SNR cue removed.**
  - Add white noise to the 16QAM and 64QAM training frames so that at every
    label their measured SNR equals PSK's. The offsets are +9.5 and +15.2 dB
    (`NOISE_2016.md`).
  - Above the readable window, use the 1.9 dB-per-dB slope and flag it.
  - Train on raw input, 5 seeds.
- **Step 3: last-layer retraining (DFR).** Retrain only the last layer of the
  raw-input models on a validation subset balanced over class × measured-SNR
  bin. Report worst-group accuracy before and after.
- **Measured.**
  - Cross-domain accuracy and 16QAM recall at matched measured SNR.
  - Worst-group accuracy.
  - Where the generator's 16QAM frames go.
- **Decisions.**
  - Generator: 400 per class and SNR per seed, 2,000 over 5 seeds. 16QAM at
    generator SNR ≥ 10 dB is 2,000 per seed.
  - RML test: 150 per class and label per seed, 750 over 5 seeds.
  - The method table's cross-domain s.d. was 0.011 over 14 seeds. Effects
    under about 1.5 points need the 14-seed protocol before they are claimed.
- **How each outcome will be read, fixed before the run.**
  - Gap near zero at matched SNR: an artefact.
  - Noise-only augmentation matches the full set, and the cue-free training
    set matches augmentation: a shortcut through the class-dependent SNR.
  - Rotation or flip carries the gain: neither; the cause is phase or
    geometry.

**Interesting either way.**
- **An artefact.**
  - The 2016 method table then measured robustness to noise, not transfer
    between domains, and finding 2 has to be restated.
  - Every cross-dataset AMC comparison indexed by nominal SNR would need the
    same re-indexing. That is a general methodological result.
- **A shortcut.**
  - This would be the first intervention-based shortcut demonstration in
    AMC, with a mechanism traced to how the file was generated (finding 4).
  - DFR then says whether the network learned the core features anyway
    (Kirichenko et al.).
- **Rotation or flip.** The gap is geometric. A phase-equivariant front end
  (SurReal, arXiv 1910.11334; LDCVNN, Sensors 2025) becomes the right
  follow-up test.

**Builds on.**
- Findings 2 and 4 directly.
- The README's open "something else".
- Finding 1's method: attribution by intervention.

**Main risk.**
- **The estimator's range.** It reads only about −13…+18 dB, so matching
  above that rests on extrapolation, and QAM64 at labels ≥ 0 is already above
  the ceiling.
  - *2026-12-21 (`QAM_FLOOR_2016.md` §5): the top of this window is in the
    file, not in the estimator. On frames from a numpy replica of the
    published generator the same estimator keeps rising, to 42–58 dB at label
    18 (QPSK to QAM64, seed 0). The file's measured SNR stops near 20 dB from
    label +4 for the QAMs and from +10 for PSK; the cause is unknown.*
- **Small effects.** The gap is 0.028, so many seeds are needed.
- **The estimator's assumption.** It assumes RRC β = 0.35 at 8 samples per
  symbol. That holds for both domains here but not for the β-shifted targets
  of ideas 1 and 2.

**Compute.** 25 new trainings (15 + 5 + 5) at 128 samples on five classes,
one to two GPU-days. The rest is CPU.

**Why it outlasts a bigger model.**
- The class-dependent SNR is in the file, so every model trained on
  RML2016.10a inherits it, however large.
- Radio-FM, SpectrumFM and EMind are all reported on RML2016 "per SNR"
  (foundation notes, open problem 16, *inference*).

---

## 4. Conformal coverage across a domain change: which variable to calibrate on

**Question.** Split-conformal sets calibrated on RML2016.10a reach 90%
coverage on average. On a new domain:
- does coverage fail first for particular classes at particular true SNRs?
- does calibrating per measured SNR keep coverage per class? Any receiver can
  compute a measured SNR. Calibrating per RML label cannot even be defined on
  another domain.

**Why it is open.**
- **Label-free conformal calibration exists in AMC, but only under channel
  shifts.**
  - PhyCal (arXiv 2611.40779, 30 November 2026, code on GitHub
    `ZhangYezhuo/PhyCal`) covers RML22, MIGOU-MOD distance shifts and a real
    2.4 GHz multipath set. It reaches 0.84 points of mean coverage error.
  - Under steep SNR drops, weighted conformal's effective sample size
    collapses from 1,024 to about 81.
  - Its authors show that distribution-free validity without target labels
    "is shown to be unachievable".
  - A generator or pulse-shape shift is not covered (fusion notes, relation to
    finding 1). The dataset-to-generator shift is unreported
    (`cross_field_ideas.md` open problem 6).
- **Calibrating per label on RML2016.10a mixes classes whose true SNRs differ
  by up to 15 dB.** "I found no paper that notes this" (fusion notes,
  relation to finding 4, *inference*).
- **Pooled calibration hides groups.**
  - Pooled federated conformal control violated coverage at 40% of 20
    hospitals (arXiv 2606.20115).
  - Coverage for a given label "may exceed or fall short" of the target
    (Walls et al., arXiv 2603.20000).
- **Confidence breaks under shift.** AMC confidences "often become
  unreliable" (PhyCal); geospatial models stay overconfident under severe
  shift (arXiv 2608.16614).
- **Division of labour.** Fusion-notes idea F covers in-domain sets per label
  and class. This idea is the shift.

**First experiment.**
- **Models.** The bank's five-class ICRNNA, raw and augmentation, 5 seeds.
- **Calibration data.** The RML2016 validation split: 150 frames per class
  and label per seed.
- **Scores.** LAC (1 − p of the true class) and APS, at 90% target coverage.
- **Calibration variants.**
  - Marginal.
  - Mondrian per RML label.
  - Mondrian per measured-SNR bin, using a per-frame version of the
    out-of-band estimator. Its per-frame error is first measured on generator
    frames of known SNR.
  - Class-conditional.
  - Weighted conformal with a domain classifier.
  - PhyCal, from its released code.
  - A target-labelled oracle as the reference.
- **Targets.** The generator (default and β = 0.7), RML22 (the five shared
  classes), MIGOU-MOD (the five classes at both distances).
- **Measured, per variant and target.** Coverage per class × measured-SNR bin,
  worst-group coverage, and mean set size per group.
- **Decisions.**
  - Generator: 400 per class and SNR bin per seed. The standard error of a
    coverage near 90% is 1.5 points per seed and 0.7 pooled over 5 seeds.
  - MIGOU: 2,000 per class and distance.

**Interesting either way.**
- **Measured-SNR Mondrian keeps per-class coverage on every target.** That is
  a simple, label-free calibration rule for AMC whose grouping variable is
  physical, and a better practice than calibrating on RML labels.
- **It holds under the channel shifts but not under the pulse-shape shift.**
  The reader's envelope mechanism (finding 1) then shows up as a calibration
  failure that PhyCal's channel descriptors do not cover.
- **PhyCal itself fails on the generator.** That is a measured limit for
  physics-informed calibration outside channel shifts, in line with its
  authors' impossibility result.
- **Either way, set size against SNR.** Set size per measured-SNR bin, with
  frame counts, is a "how many decisions" plot. The QAM pair should keep
  two-label sets at high SNR (finding 5).

**Builds on.**
- Finding 4: the label is the wrong grouping variable.
- Findings 1 and 2: the kinds of shift.
- Finding 5: two-label sets for the QAM pair at 16 symbols.
- Finding 9, through the 11-class extension: {WBFM, AM-DSB} sets for bare
  carriers.

**Main risk.**
- **The grouping variable may itself shift.** A per-frame SNR estimate on 128
  samples is noisy, and its bias may change across domains with β and
  multipath.
- **Data.** MIGOU's licence and storage format are unverified. RML22's SNR
  definition is unchecked, so measure it with the same estimator first.

**Compute.** No training beyond the bank. CPU, plus PhyCal's own runtime.

**Why it outlasts a bigger model.** Without target labels, distribution-free
validity is impossible whatever the model (PhyCal). Which grouping keeps
coverage is a property of the shift and the data.

---

## 5. A nuisance-decodability profile for frozen pretrained IQ encoders

**Question.** Take the embedding of a released pretrained IQ encoder.
- Which physical nuisance is more linearly decodable than the modulation:
  pulse-shape roll-off, carrier offset, SNR, or the source dataset?
- Does that ranking predict which domain shifts a frozen-encoder modulation
  probe survives?
- Does the reader's whitening intervention remove both the decodability and
  the loss?

**Why it is open.**
- **Acquisition beats modulation, but only two nuisances were measured.**
  "Observations Drift" (Gui et al., NeurIPS 2026, arXiv 2611.15566) finds:
  - EMind and SpectrumFM embeddings cluster by dataset and sampling rate;
  - dataset identity is more decodable than modulation;
  - a single-rate encoder loses 35–45 points at unseen rates.

  Roll-off, carrier offset and SNR were not separated, and decodability was
  not tied to transfer loss.
- **No one has intervened on a pretrained encoder.** "An intervention like the
  reader's (whiten, then re-test) has not been run on a pretrained encoder in
  anything retrieved" (foundation notes, *inference*).
- **Frozen features give the family, not the order.** RFShape (arXiv
  2611.03947): 96.4% for the family against 45.4% for the exact class.
- **The field asks for this attribution.** "Strong OOD evidence remains
  limited". Evaluations should "separate the effects of dataset shift,
  signal-condition shift, task shift, and adaptation strategy" (Pacheco
  Huachaca et al., arXiv 2609.04707).
- **Two absences.**
  - General time-series foundation models have never been tried on IQ
    (`cross_field_ideas.md` open problem 8; foundation notes open problem 24).
  - There is no probing or CKA study of AMC networks (theory digest, finding
    11; `cross_field_ideas.md` Q5). CKA can be manipulated without changing
    behaviour (Davari et al., arXiv 2210.16156).

**First experiment.**
- **Encoders, frozen.**
  - EMind (GitHub `GabrielleTse/EMind`) and SpectrumFM (GitHub
    `ChunyuLiu188/SpectrumFM`), the two that Gui et al. probed. Check on day
    one that weights load.
  - Fallbacks:
    - a general time-series foundation model (MOMENT or Chronos, with I and Q
      as channels; public checkpoints were not verified in the notes);
    - a small contrastive encoder pretrained here on unlabelled RML2016
      (foundation notes, idea 6).
  - Controls:
    - ICRNNA's penultimate layer (supervised, 3 seeds);
    - a randomly initialised ICRNNA, which shows what a probe gets from
      random features.
- **Data.** A factorial generator set: 128 samples, 8 samples per symbol,
  uniform random carrier phase.
  - Factors: the 5 shared classes × roll-off β ∈ {0.2, 0.35, 0.5, 0.7} ×
    carrier offset ∈ {0, 0.005, 0.01} cycles/sample × 3 true-SNR bands (0–6,
    8–12, 14–20 dB).
  - 500 frames per cell, 90,000 frames in all; half train the probes, half
    test them.
  - Plus 5,000 RML2016 frames of the same classes at matched measured SNR,
    for a dataset-identity probe (RML against generator).
- **Measured.**
  - Linear-probe accuracy for modulation, β, carrier-offset bin, SNR band and
    dataset identity, each against chance and against the random-feature
    control.
  - **Transfer.** A modulation probe trained at β = 0.35 and zero offset,
    tested at every other β and offset. The loss is in points.
  - The same with the input whitened (33-bin smoothing, the best width at 128
    samples; `whitening_smoothing_rml2016_e100.npz`).
  - Optional: linear CKA between each encoder and ICRNNA's layers, reported
    with Davari et al.'s caveat.
- **Decisions.** Each probe's test set holds at least 9,000 frames per
  nuisance value. Each transfer accuracy at one (β, offset) is over 7,500
  frames (5 classes × 3 bands × 500).
- **The predictive test.** Across encoders × nuisances (about 6 × 3 = 18
  points), the rank correlation between how decodable a nuisance is and how
  much the probe loses along it.

**Interesting either way.**
- **Pretrained encoders encode β more strongly than modulation, and their
  probes fail when β changes.**
  - Large-scale pretraining then reproduces finding 1's spectral-envelope
    shortcut, and front ends like whitening are needed whatever the encoder.
  - If whitening repairs it, the reader's intervention becomes a general
    recipe.
- **They do not.** Pretraining then avoids the envelope shortcut that
  supervised training learns. That is a measured argument for foundation
  models in the reader's own gap.
- **Decodability predicts transfer.** The profile becomes a cheap diagnostic
  for any later encoder: run it, and predict the shifts it will fail.
- **Either way, the generic time-series baseline.** A generic model with a
  decent modulation probe means wireless-native pretraining needs a
  justification (foundation notes, idea 10). A poor one is a clean negative
  result.

**Builds on.**
- Findings 1 and 2: the envelope cue and whitening.
- Finding 6: supervised architectures tie; does pretraining change what is
  encoded?
- Finding 5, optionally: repeat the modulation probe at 64 and 32 samples, to
  test whether family-not-order is a symbol-count law (foundation notes,
  idea 1).

**Main risk.**
- **Weights or input formats may not fit.**
  - EMind takes 128–4,096 samples. SpectrumFM's input length is not recorded
    in the notes.
  - A sampling rate outside the pretraining range is exactly the drift Gui et
    al. measured, and it would confound the result. Report the encoder's
    pretraining rates next to every number.
- **Probe and nuisance definitions.** Linear decodability depends on probe
  capacity, and roll-off is defined only for the linear modulations.
- **Power.** With few encoders, the rank correlation has little power, so
  state it as descriptive.

**Compute.** Embedding about 95,000 frames per encoder takes minutes to hours
on one GPU. Probes run on CPU. The optional contrastive pretraining takes a
few GPU-hours.

**Why it outlasts a bigger model.** The profile is a protocol for next year's
encoder: it says what to test before trusting one on a new receiver.

---

## 6. Where unseen modulations land, against the likelihood rule restricted to the known classes

**Question.** A modulation the network never saw arrives.
- Is the class it lands in the class the likelihood rule, restricted to the
  known classes, would choose?
- OSCAL's 8PSK lands inside QPSK with a per-class AUC of 47. Where a network
  cannot flag the unseen class like this, can a likelihood-based novelty test
  flag it from the same 16 symbols? Or is the miss intrinsic to the frame
  length?

**Why it is open.**
- **Routing is not detectability.** OSCAL (arXiv 2611.40870):
  - 8PSK goes 98.8% to QPSK, with a per-class AUC of 46.99;
  - the same class scores 89.63 once QPSK is held out too;
  - one seed, RML22, labels pooled over 0–20 dB;
  - "semantic grounding versus rejection margin" remains "an open research
    problem";
  - "routing absorption follows modulation physics" is stated, not measured.
- **Uncertainty misses some held-out classes entirely.** PRISM-AMC (arXiv
  2611.06066), over-the-air MIGOU:
  - five held-out classes score an AUROC of 0.48–0.54;
  - the authors call for a feature-space novelty measure.
- **Semantic closeness matters more than openness** (Vaze et al., arXiv
  2110.06207).
- **Deep networks have been compared with the likelihood only closed-set, in
  AWGN** (arXiv 2205.09916, 2001.01395), none since 2023 (theory digest).
  Maroto et al. (arXiv 2211.00748) use maximum-likelihood posteriors as a
  teacher, not as a reference.
- **The open-set notes found no full leave-one-out routing map** with a
  family map and a chance level. SNR labels and frame length are uncontrolled
  in open-set evaluation (*inference*).
- **A feature-space detector may also fail inside a family.** Frozen features
  give the family, not the order (RFShape, arXiv 2611.03947).

**First experiment.**
- **Data.** The generator with 6 linear classes (BPSK, QPSK, 8PSK, PAM4,
  16QAM, 64QAM, all present in RML2016.10a too).
  - 128 samples (16 symbols at 8 samples per symbol, RRC β = 0.35), uniform
    random carrier phase, AWGN at true SNR −4…+20 dB in 2-dB steps.
  - Symbol timing is known. No multipath or carrier offset, so the
    likelihood is exact.
- **Networks.** ICRNNA (`backbone(5)`), leave one class out: 6 × 3 seeds = 18
  trainings, 1,000 frames per class and SNR, with the convergence test.
- **Likelihood reference** (numpy or torch, CPU or GPU).
  - Matched filter, then samples at the symbol instants (interior symbols
    only, to avoid filter edges).
  - log p(r | k) for each class k, with the phase marginalised over a 64-point
    grid and the SNR given. This is a genie bound and is stated as one.
  - Routing reference: the argmax over the five known classes.
  - Novelty score: the generalised likelihood ratio, −max over known k of
    log p(r | k).
  - Oracle bound: log p(r | held-out class) − max over known k of
    log p(r | k).
- **Network novelty scores.** Maximum softmax, maximum logit, energy, and the
  Mahalanobis distance on the penultimate layer (class means and a shared
  covariance from training frames).
- **Measured, per held-out class and SNR.**
  - Routing distributions of the network and of the likelihood.
  - Per-frame agreement between the network's choice and the likelihood's
    among the known classes.
  - AUROC with bootstrap intervals for every score.
  - P_D at a 5% false-alarm rate.
- **Second stage, in the same two weeks if time allows.** Frames of 64 and 32
  samples (8 and 4 symbols), to put the limit of novelty detection on finding
  5's axis. This includes a check of the method:
  - at 4 symbols, all of an 8PSK frame's symbols fall on one of the two QPSK
    subsets with probability 2 × (1/2)^4 = 1/8;
  - those frames are more likely under QPSK than under 8PSK, so no detector
    can flag them at any SNR;
  - the likelihood bound must show that floor. The repository's 32-sample run
    makes the same argument for QPSK → BPSK (at most 2/16 of frames).
- **Decisions.** Per held-out class, SNR and seed: 2,000 unseen frames and
  2,000 per known class (10,000). The standard error of a routing share is at
  most 1.1 points. Each AUROC compares 2,000 frames against 10,000.
- **Optional third stage.** The same leave-one-out on RML2016.10a (6 classes,
  2 seeds), to see whether the generator's likelihood routing predicts
  RML2016's routing at matched measured SNR.
- **Fixed before training.** The routing predictions are read from the
  likelihood before any network is trained.

**Interesting either way.**
- **The network's routing equals the likelihood's, frame by frame.**
  - The family sink is then the Bayes rule applied outside its support, and
    "routing follows physics" becomes a measurement.
  - A larger model cannot route differently without being worse
    in-distribution. The open-set problem is then purely one of rejection.
- **They differ.** The network uses cues the likelihood does not (a shortcut,
  as in Maroto et al.), and where they differ says which.
- **The likelihood detects 8PSK inside QPSK at 16 symbols while networks score
  near 0.5.** The information is in the frame and the networks discard it,
  consistent with family-not-order features. A detector built on the
  likelihood or on feature-space distance is then the fix, which answers
  OSCAL's and PRISM-AMC's open problem.
- **The likelihood fails too.** The limit is intrinsic, and the result
  becomes the number of symbols at which detection becomes possible.

**Builds on.**
- Finding 3: the sink and the five-architecture control. `sink_vs_geometry.py`
  used a geometric distance; this replaces it with the likelihood at a given
  SNR and symbol count.
- Finding 5: the symbol count. The repository's 32-sample run already bounds
  QPSK → BPSK at four symbols (at most 2/16).
- Finding 4: true SNR on the generator avoids the label problem.
- Its detection-theory companion is `ideas_fusion.md` idea 6, which fuses
  several classifiers' unknown flags. This idea gives the single-detector
  bound those flags are measured against.

**Main risk.**
- **Exactness costs realism.** The likelihood needs known timing and SNR and
  no multipath. It cannot be computed on RML2016, so the bridge to real-format
  data is the optional third stage. Neural ratio estimation is the extension
  once offsets or fading are added.
- **Choice of held-out classes.** The six were chosen knowing finding 3's
  sinks. Writing the likelihood's routing predictions down before training is
  the guard.

**Compute.**
- About a GPU-day for 18 trainings at 128 samples, plus 12 at 64 and 32
  samples.
- Likelihoods for about 2 × 10^5 frames: minutes to an hour, vectorised.

**Why it outlasts a bigger model.** The likelihood rule is the reference that
no model can beat, so any future model's routing and detectability are
measured against it. OSCAL shows family routing in a frozen language model,
so large models do route this way.

---

## How the six fit together

**Shared infrastructure.**
- **A checkpoint bank.** Five-class ICRNNA on RML2016.10a, under the 2016
  `compare_methods` protocol with checkpoints saved: raw, standard
  augmentation and whitening at 33 bins, 5 seeds each. Ideas 1–4 use it.
- **A shift suite of labelled targets.** Generator default, β = 0.2 and 0.7,
  carrier offset, multipath, RML22, MIGOU-MOD. Ideas 1, 2 and 4 score on the
  same frames. Idea 5 uses the factorial version of the generator set.

**Order for a semester.**
- **Idea 3 first.** It decides on which SNR axis ideas 1, 2 and 4 compare
  domains, and whether the 2016 gap is a shift at all. Its step 0 needs only
  the bank.
- **Idea 6 next.** It stands alone on the generator and is closest to
  detection theory.
- **Then ideas 1 and 2 together** (same suite, same checkpoints), then idea 4,
  which needs no training.
- **Idea 5 whenever the weights are confirmed.** It is independent of the
  rest.

**Links to decision fusion.**
- Idea 6's likelihood novelty test is a detection-theory reference for one
  local detector.
- Ideas 1 and 4 estimate accuracy and coverage without labels, which is what
  `ideas_fusion.md` idea 4 needs to re-estimate a fusion rule on a new domain.
- Idea 2's single-emitter batch is the same "one emitter, many frames" setting
  as the sequential test of `ideas_fusion.md` idea 2.

**Considered and left out.**
- **A neural ratio estimator as a reference detector** (`cross_field_ideas.md`
  idea 4). Idea 6 uses an exact likelihood, which is possible because only
  linear modulations in AWGN with a random phase are used. The ratio estimator
  is the extension once offsets or multipath are added.
- **The Bayes error of RML2016.10a from soft labels** (arXiv 2202.00395,
  2505.20761). It is a measurement of the dataset that belongs to the line of
  work on the data ceiling (finding 9); proposed in the theory digest (c)2.
- **Error consistency with bootstrap intervals** (arXiv 2507.06645) on its own.
  It belongs with `ideas_fusion.md` idea 5; idea 1 measures agreement anyway.
- **A phase-equivariant front end** (SurReal, LDCVNN). It is an architecture
  change, and a follow-up only if idea 3 finds that rotation carries the 2016
  gap.
- **Dataset cartography, LLM abstention (OSCAL), attacks on TTA.** None gave a
  two-week experiment on the reader's data that ties to a numbered finding.
