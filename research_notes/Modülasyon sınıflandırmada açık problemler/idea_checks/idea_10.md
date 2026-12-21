# Idea 10 check: is a domain gap the sum of its causes?

Checked 2026-12-10. This was a sceptical search. I assumed the idea had been
done and kept that assumption until the search stopped supporting it.

## The idea as proposed

**Question.** Take a 128-sample domain gap with several known channel
differences:

- the carrier-offset walk;
- clock offset;
- the multipath profile;
- Doppler.

Do the single-factor interventions add up to the full gap? If they do, a gap
budget measured once would predict accuracy on a new target. Or do the
factors interact so strongly that "the cause of the gap" is not well posed?

**First experiment as proposed.**

- **Data.**
  - The public RML2025 Series. It uses the RML2016.10a format: 128 samples,
    8 samples per symbol, 1,000 frames per class and label, and subsets AWGN,
    Ri1–3 and Ray1–3.
  - Replica frames from the project's GNU Radio rebuild of the 2016 chain.
    Each factor is a separate argument, and seeds are varied.
- **Classes.** BPSK, QPSK, 8PSK, PAM4, QAM16, QAM64.
- **Source models.** ICRNNA and LSTM2, trained on replica AWGN frames, 5
  seeds each. Acceptance check: accuracy on the public AWGN subset must fall
  within the in-domain spread.
- **Interventions, test only.** Replica test sets for all 16 subsets of the
  four factors at the RML2025 level-3 settings. These give main effects,
  interactions and Shapley values.
- **External check.** Fit the additive model on the replica, then predict
  accuracy on the public Ri1–Ray3 subsets, with an interval on the
  prediction error.
- **Decisions.** Labels 0…18 only: 60,000 per condition per seed.
- **Step 2, if time allows.** Augment one factor at a time and test whether
  the recoveries add.

## Verdict: partly done

The parts of the idea exist separately. The combination does not.

**Done: the method.** Outside RF, the method is established.

- Attributing a performance drop to the mechanisms of a distribution shift
  with Shapley values is an ICML 2023 problem statement: Zhang, Singh,
  Ghassemi and Joshi, arXiv 2210.10769. It was extended to medical imaging
  in 2025 (arXiv 2512.09094).
  - The 2025 paper names "complex mechanism interactions" as one of the
    challenges.
- A second decomposition of performance drops exists: DISDE (arXiv
  2303.02011).
- Combined corruptions are known to interact in a non-additive way in
  vision:
  - Mason et al. 2023 (arXiv 2306.09005) is about compositions of
    corruptions.
  - TESTNAV 2026 (arXiv 2608.19882) says compositional testing "reveals
    these interaction effects".
  - SCD-15 2026 (arXiv 2611.23889) covers "all 15 nonempty combinations of
    four degradation factors". It argues that the factors induce
    "non-additive interactions that factor-wise paradigms fail to capture".
    That is the idea's 2^4 design, for image degradations.

So the method, the factorial design and the suspicion of non-additivity are
not new as such.

**Done: single-factor impairment studies in AMC.** Single-factor and
cumulative studies are old.

- O'Shea, Roy and Clancy 2018 (arXiv 1712.04578):
  - They train and test a ResNet under each impairment model in turn: AWGN,
    two LO-offset levels, and fading with delay spread τ = 0.5 to 4.
  - They find that "ResNet performance improves under LO offset rather than
    degrading".
  - Training and testing conditions are matched, so this is not a gap
    study.
- AugMod (Courtat and du Mas des Bourboux, arXiv 2003.12260) isolates
  relative frequency offset "to better study its individual impact".
- Scholl 2022 (arXiv 2206.12967) is the nearest AMC precedent for
  attributing a gap to impairments:
  - He builds eleven synthetic training sets. "From the top down, each
    dataset adds an additional signal impairment."
  - He measures each set on real HF recordings and averages five networks
    per set.
  - The additions are cumulative and in one fixed order. So the
    contribution of each impairment is a sequential increment, and that
    increment depends on the order. Nothing is tested for additivity or
    interaction.
- Clark et al. 2021 (arXiv 2010.00178) augment frequency offset, sample-rate
  mismatch and SNR. Their question is how much synthetic, augmented and
  captured data are worth.
- Wong et al. 2022 (arXiv 2210.01158) vary SNR and frequency offset, one
  pair of domains at a time.
- Perenda, Bovet, Zheleva and Pollin (IEEE TCCN 2024; not on arXiv; seen
  only through search snippets) augment against channel and hardware
  impairments. Their test is on unseen fading.

The idea's Step 2 is therefore close to Scholl and Perenda. The difference
is the additivity test.

**Done: the target data.**

- The RML2025 Series (DKDNet, Wang et al., arXiv 2607.08031) has graded
  subsets:
  - Ri1/Ray1 have multipath and Doppler;
  - Ri2/Ray2 add CFO and SRO together;
  - Ri3/Ray3 change the multipath profile and Doppler together.
- DKDNet reports source-only and adapted accuracy for each subset. It never
  splits a gap by factor, and its level design confounds factors in pairs.

**Not found.** I looked for each of the following and found none:

- a full factorial of channel impairments, with a test of whether their
  effects on an AMC model's accuracy add;
- a Shapley or ANOVA decomposition of an AMC or RF-fingerprinting gap by
  impairment;
- a gap budget fitted on one generator and used to predict accuracy on an
  independently generated target.

Two web searches for "design of experiments" or ANOVA with modulation
recognition and impairments found nothing either. The Survey L call
(arXiv 2609.04707: evaluations "should therefore separate the effects of
dataset shift, signal-condition shift, task shift, and adaptation strategy")
is still unanswered.

**So "partly done".**

- The tools exist (Shapley attribution of shift, compositional corruption
  tests).
- The AMC sensitivity studies exist (single factor, cumulative).
- The AMC additivity test and the external prediction do not.

Novelty is moderate, not high. The idea is the known method applied to a new
domain, and it needs one sharpening to say something RF-specific (see the
rewritten question).

## Searches run

arXiv helper: 44 searches, newest first. One line per search; "none" means
nothing relevant.

**Impairments × modulation classification**

1. `"modulation classification" impairments ablation`: none.
2. `"modulation classification" "channel impairments"`: 2106.10543,
   2009.02023, 1911.04970. These are architecture papers, not attribution.
3. `"modulation recognition" "channel impairments"`: none.
4. `"modulation classification" "frequency offset" robustness`: 2510.04927,
   2006.00729. Not relevant.
5. `"modulation classification" Doppler multipath "frequency offset"`: none.
6. `"modulation classification" "domain shift" impairment`: none.
7. `"radio frequency" "sim-to-real" gap classification`: none.
8. `"modulation recognition" "sampling rate offset"`: none.
9. `modulation classification impairments generalization`: 2610.26999
   (CorteXforge), 2605.03279 (RFPrompt), 2510.00589, 2510.19985.
10. `modulation recognition channel impairment sensitivity`: 2606.10031, a
    survey, not relevant.
11. `synthetic training data real-world performance signal classification
    impairments`: **2206.12967 (Scholl)**, 2207.09918 (Sig53).
12. `modulation classification carrier frequency offset Doppler`: none.
13. `modulation classification domain gap attribution`: none relevant.

**Attribution of distribution shift (cross-field)**

14. `Shapley attribution distribution shift performance change`:
    **2210.10769**, **2512.09094**.
15. `"attributing model performance changes to distribution shifts"`:
    2210.10769.
16. `explaining performance drop distribution shift decomposition`:
    **2303.02011 (DISDE)**.
17. `diagnosing model performance under distribution shift`: nothing beyond
    DISDE.

**Combined corruptions and interactions (cross-field)**

18. `combined corruptions robustness interaction additive`: none.
19. `compositional distribution shift multiple corruptions benchmark`:
    2206.01737, not relevant.
20. `factorial design robustness neural network interactions corruptions`:
    none.
21. `robustness to combinations of corruptions`: noise.
22. `multiple simultaneous corruptions image classification robustness`:
    2207.11643, noise–blur pair only.
23. `interaction effects between distribution shifts`: noise.
24. `additivity of distribution shifts performance`: noise.
25. `"compositional robustness" corruptions`: **2306.09005**, 2608.19882.
26. `compositions of corruptions benchmark`: **2611.23889 (SCD-15)**,
    **2608.19882 (TESTNAV)**.

**RF-specific follow-ups**

27. `RML22 modulation classification`: 2408.07247, 2610.08592. Architecture
    papers.
28. `RF fingerprinting impairment factors ablation channel`: none.
29. `wireless signal classification sim2real gap impairments`: none.
30. `modulation classification robustness test-time impairments trained
    AWGN`: none.
31. `modulation classification Doppler generalization`: none relevant.
32. `RFML frequency offset`: 2210.01158.
33. `modulation classification "frequency offset"`: 2608.02063, 2510.04927,
    2303.10691, 2210.01158, 2110.00252, 2108.07339, 2006.00729.
34. `"RF machine learning" "domain shift"`: **2610.24930 (TrustAgent-RFF)**,
    2403.04036. Reliability, not attribution.
35. `cross-domain modulation classification channel`: 2510.00589.
36. `automatic modulation classification distribution shift channel`:
    **2611.40779 (PhyCal)**, 2508.06829, 2508.01719.
37. `domain generalization modulation classification` and
    `modulation classification unseen channel conditions`: none relevant.
38. `Hauser Headley Michaels` and `Clark Michaels RFML`: 2010.00178,
    2010.00432.
39. `Shapley modulation classification` and `modulation classification
    "Shapley value"`: 2509.15766, 2410.11608. Per-input XAI attributions,
    not shift attribution.
40. `Shapley "radio frequency" classification`,
    `Shapley wireless signal classification` and
    `Shapley "RF fingerprinting"`: none.
41. `TorchSig impairments ablation`, `TorchSig 2.0` and `CSRD2025 dataset`:
    2508.19552 only (a dataset paper).
42. `RadioML channel model` and `RadioML generator`: 2612.14748, an
    evaluation-cost paper, not attribution.
43. `"modulation recognition" robustness benchmark`: **2606.23702
    (UAMR-ShiftBench)**.
44. Short searches with no relevant hits:
    - `modulation "clock offset"`;
    - `modulation classification "time-varying channel"`;
    - `modulation classification "phase noise"`;
    - `sim-to-real gap factors analysis`;
    - `domain gap factors synthetic data analysis`;
    - `"Exposing the Fingerprint"`;
    - `Perenda modulation`.

**Full text checked with `find`:**

- 2206.12967: the cumulative design.
- 1712.04578: per-impairment, matched train and test.
- 2003.12260: isolated frequency offset.
- 2010.00178: the augmented factors.
- 2607.08031: RML2025 settings, subset levels, GitHub link; no GNU Radio
  version given.
- 2611.40779: the synthetic channel suite and mixture model.
- 2610.26999: no attribution of the collapse.
- 2609.04707: the "separate the effects" quotation.

**WebSearch: 3 of the 5 allowed.**

1. RML22 per-impairment ablation. None found. Search results point to
   AugMod 2003.12260 as the nearest per-impairment study.
2. Factorial / interaction design with CFO, multipath and Doppler in DL
   AMC. None found. It surfaced Perenda et al., TCCN 2024.
3. Design of experiments or ANOVA with DL modulation recognition and
   impairments. None found.

## Closest works

| arXiv id | Title, authors, year | What it did | How the idea differs |
|---|---|---|---|
| 2206.12967 | *RF Signal Classification with Synthetic Training Data and its Real-World Performance*, S. Scholl, 2022 | Eleven synthetic training sets, each adding one impairment (frequency, phase and sample-rate offsets, noise types, channel models, receiver filter). Each scored on real HF recordings; 5 nets per set; 20 classes; up to 95% | Training-side, cumulative, one fixed order: the increments are order-dependent and no interaction is estimated. The idea is test-side, full factorial, with an additivity test and an external prediction |
| 2607.08031 | *DKDNet: Dual Knowledge and Data-Driven Network for Cross-Domain AMC*, Wang, Wang, Xing, Mo, Han, Jiao, 2026 | Builds and releases the RML2025 Series. 11 classes, 128 samples, AWGN plus Ri1–3 and Ray1–3. Level 2 adds CFO and SRO, level 3 harsher multipath and larger Doppler. Reports source-only and UDA accuracy per subset | Levels confound two factors each, and no per-factor split is reported. The idea uses these subsets as the external target |
| 1712.04578 | *Over the Air Deep Learning Based Radio Signal Classification*, O'Shea, Roy, Clancy, 2018 | ResNet and a moment-feature baseline under AWGN, LO offset and fading delay spreads. LO offset *raises* ResNet accuracy (a regularising effect) | Train and test are matched per impairment; no gap and no combinations |
| 2003.12260 | *A light neural network for modulation detection under impairments*, Courtat, du Mas des Bourboux, 2021 | AugMod dataset; a variant with relative frequency offset added "to better study its individual impact"; train with and without it | One factor only |
| 2010.00178 | *Training Data Augmentation for Deep Learning RF Systems*, Clark, Hauser, Headley, Michaels, 2021 | Augments frequency offset, sample-rate mismatch and SNR; trades off synthetic, augmented and captured data | Asks about data value, not about decomposing a gap |
| 2210.01158 | *An Analysis of RF Transfer Learning Behavior Using Synthetic Data*, Wong, McPherson, Michaels, 2022 | Domain pairs varying SNR and frequency offset. Transfer across SNR is harder than across FO, and FO transfer is roughly symmetric | Pairs of domains, one factor at a time; no joint design |
| 2210.10769 | *"Why did the Model Fail?": Attributing Model Performance Changes to Distribution Shifts*, Zhang, Singh, Ghassemi, Joshi, ICML 2023 | Performance change as a cooperative game over the causal mechanisms that shift. Shapley values via importance weighting, without regenerating data | The method itself. The idea regenerates data per cell (true interventions) rather than reweighting, and in RF |
| 2512.09094 | *Causal Attribution of Model Performance Gaps in Medical Imaging Under Distribution Shifts*, Gordaliza et al., 2025 | Shapley attribution of segmentation drops to acquisition vs annotation mechanisms; "complex mechanism interactions" named | Same method; two mechanisms; medical imaging |
| 2303.02011 | *Diagnosing Model Performance Under Distribution Shift (DISDE)*, Cai, Namkoong, Yadlowsky, 2023 | Splits a drop into harder-but-seen examples, a Y\|X change, and unseen examples | Decomposition by shift type, not by physical factor |
| 2611.23889 | *Beyond Additive Composition … Composite Image Restoration (PROBE, SCD-15)*, Tang et al., 2026 | Benchmark of all 15 non-empty combinations of four degradations at three severities; argues the degradations interact non-additively | The idea's 2^4 design and its hypothesis, for image restoration rather than a classifier's domain gap |
| 2608.19882 | *TESTNAV: Pareto-Guided Search for Compositional Robustness Testing*, Arif et al., 2026 | Searches compositional perturbation spaces (4 dimensions × 6 levels); compositional testing reveals interaction effects | Search for failures, not decomposition; vision, language and code |
| 2306.09005 | *Modularity Trumps Invariance for Compositional Robustness*, Mason et al., 2023 | Trains on elemental corruptions and tests on compositions | Training for compositional generalisation, not measuring a gap budget |
| 2611.40779 | *PhyCal*, Zhang, Zhou, Zhang, Li, 2026 | Models an AMC target as a convex mixture of eight synthetic channel views (clean, AWGN, two Rician + CFO) to transport conformal calibration | Uses simulated channel factors to predict target behaviour, but as a mixture for calibration, not an additive accuracy budget |
| 2606.23702 | *UAMR-ShiftBench / SCP-TriCA*, Qian et al., 2026 | Underwater acoustic modulation recognition. Separate tests for low SNR, unseen environment, unseen communication parameters and sea trials | Separates shift types but tests them one at a time; no combinations |
| — (TCCN 2024, not on arXiv) | *Channel and Hardware Impairment Data Augmentation for Robust Modulation Classification*, Perenda, Bovet, Zheleva, Pollin | Model-based augmentation from a few seed samples; up to 17.2% gain on unseen fading from AWGN seeds (search snippet, not read) | Close to the idea's Step 2; no additivity test |

## What remains open

1. **Whether the costs of channel factors add, on which scale, at which
   SNR.** No AMC paper tests this. Whether they add is scale-dependent:
   - Accuracy is bounded.
   - On this project's data, PSK sits near 99% and the QAM pair is capped
     near 87–92% by frame length above +2 dB (`SNR_2016.md`, finding 5).
     - *2026-12-21: at 128 samples the cap is not set by frame length. It
       comes with about 700 training frames per cell: with 8× the frames a
       replica of the generator brings the QAM pair error above 10 dB from
       10.00% / 11.43% to 1.39% / 1.26% (replica channel / AWGN). More frames
       also brought 8× the gradient updates, and the two are not yet separated
       (`QAM_FLOOR_2016.md`). The scale argument below still holds for models
       trained at 700 frames per cell.*
   - So, measured in accuracy, any two harmful factors will look
     sub-additive near the ceiling, whatever the physics.

   The open question is therefore not "do they add?" but "is there a scale
   (log-odds of a correct decision per class, or error rate) on which they
   add, and where does that fail?".
2. **Whether a budget fitted on one generator predicts an independently
   generated target.** The external check as proposed mixes two errors:
   - *additivity error*, i.e. predicting a combination from cells that do
     not contain it;
   - *replica fidelity error*, i.e. how far the replica's cell is from the
     public subset that has the same nominal settings.

   Once the replica can simulate the target's full combination, its
   all-factor cell *is* the prediction, and additivity no longer enters. The
   budget is only useful for combinations or levels that were not simulated.
   No paper separates these two errors.
3. **Generator knobs versus mechanisms.** A factor named by a generator
   argument can act through the same frame-level mechanism as another
   (see risk 1 below). Whether additivity holds for mechanisms when it fails
   for knobs is the RF-specific content. The cross-field Shapley papers
   cannot supply it.

## Feasibility for this reader

**Data.**

- *Public.* The RML2025 Series is released on GitHub (FireTracer/
  RML2025-Series; the link is in arXiv 2607.08031). I could not open the
  repository from here. So its file format, licence and generator scripts
  are unchecked. If the files are HDF5, read them on Colab, because `h5py`
  is blocked on the laptop.
- *Replica.* The GNU Radio rebuild exists: `tools/rml2016_channel_snr.py`
  and `tools/rml2016_channel_audit.py`. They use the same
  `dynamic_channel_model` block. GNU Radio 3.10 installs on Colab's Ubuntu
  (apt) or under radioconda.

**Compute.** Fits one Colab GPU easily.

- Training: 10 source models on about 60,000 replica AWGN frames of 6
  classes. Minutes each.
- Testing: 16 (or 32) cells × 60,000 decisions × 10 models. Inference only.
- Generation is the slow part, and it is CPU-bound:
  - The 2016 generator builds a fresh flowgraph for every run and cuts
    several frames from each run of up to about 80,000 samples.
  - So 60,000 frames per cell is a few thousand runs per cell.
  - Expect hours per seed for 16 cells, not days.

**Fit with decision fusion.** Good.

- It is a designed experiment with counts in every cell.
- The noise and each factor are defined by generator arguments.
- The answer is a table of main effects and interactions.

It does not touch decision fusion.

**The most likely ways the first experiment would mislead, most likely
first.**

1. **At the RML2025 level-3 settings, two of the four factors may be
   near-null within a frame, and the other two may act through the same
   mechanism.** This is inference from the generator semantics and the
   project's own audit. It needs Step 0 below to confirm.

   *CFO.*
   - DKDNet describes the CFO as "a nominal offset of 50 Hz and a random
     perturbation of standard deviation 0.01 Hz".
   - In GNU Radio's `dynamic_channel_model`, those two numbers are the
     clip and the per-sample step of a *random walk*. The 2016 chain uses
     std 0.01 Hz with a clip of 500 Hz.
   - The project's audit measured that walk reaching only about 4 Hz in a
     run. A 128-sample frame (0.64 ms at 200 kHz) then rotates by about
     1° (360° × 4 Hz × 0.64 ms). Even at the full 50 Hz it would rotate
     11.5°.

   *Clock.*
   - The 50 Hz clip relative to 200 kHz is 250 ppm. Even at the clip, a
     frame drifts by 0.03 samples.

   *Doppler.*
   - At 30 Hz, the fading phase moves about 7° within a frame. The
     coherence time (several ms) is far longer than 0.64 ms.
   - So within a frame, the channel is static at every RML2025 level.

   *What does act.*
   - The CFO walk accumulates "several radians" of carrier phase over a
     run (audit), so its real effect is a **random absolute phase from
     frame to frame**.
   - Rayleigh fading delivers the same thing, and Rician K = 4 fading
     delivers part of it.

   *Consequence.* Two knobs, one mechanism. A strong negative (redundant)
   CFO × fading interaction is predicted, and it would be read as "the
   factors interact" when the frame sees one cause.
   - This fits the project's 2016 result: rotation and flip augmentation
     closes the 2016 gap (0.969 / 0.968).
   - Fix: add **random absolute phase** as an explicit factor (2^5 = 32
     cells, test-only, cheap). Then check whether the CFO main effect and
     the CFO × multipath interaction vanish once phase is in the model.
2. **Doppler may measure the generator's seeding, not mobility.**
   - In GNU Radio 3.7, the fading has its own seeded generator and repeats
     identically in every run. In 3.10, everything repeats unless seeds are
     varied (`NOISE_2016.md` §3).
   - Frames are cut at random offsets along one run. So the set of channel
     states a subset contains is set by how far the fading moves in one run:
     - about 0.4 Doppler cycles at 1 Hz over 0.4 s;
     - about 12 cycles at 30 Hz.
   - A "Doppler effect" on accuracy may then be a change in how *many
     distinct* channel states the test set samples, i.e. a variance and
     coverage effect, not a within-frame one.
   - DKDNet does not say which GNU Radio version or seed made RML2025. If its
     fading repeats run to run, the public subsets hold a handful of channel
     snapshots, and the replica with varied seeds will not match them for
     reasons unrelated to additivity.
3. **The decisions are not independent, so the intervals will be too
   narrow.**
   - All frames cut from one run share its fading and its phase walk.
   - "60,000 decisions per cell" may be a few thousand independent channel
     draws in the replica, and possibly far fewer in the public subsets.
   - Binomial intervals on main effects and interactions would then be
     overconfident.
   - Fix:
     - Tag every replica frame with its run id.
     - Use a cluster bootstrap over runs and model seeds.
     - Report the number of runs behind each cell next to the number of
       decisions.
4. **The ceiling at labels 0…18 manufactures sub-additivity.**
   - Above +2 dB the four-class box is flat, with errors set by frame length
     (finding 5).
     - *2026-12-21: flat with the label, but the errors are not set by frame
       length at 128 samples; see the note under "What remains open"
       (`QAM_FLOOR_2016.md`).*
   - So, measured in accuracy, two factors that each cost 5 points cannot
     cost 10 for PSK if PSK starts at 99.5%.
   - Fix: pre-register two scales, accuracy and per-class log-odds of a
     correct decision. Test additivity on both, per label.
5. **The AWGN acceptance check can pass or fail for the wrong reason.**
   - Finding 4 shows that RML2016.10a's classes do not share an SNR per
     label: QAM16 sits 9.5 dB and QAM64 15.2 dB above PSK.
   - RML2025 is built on the same code and is unchecked for this. The
     replica may not reproduce it.
   - DKDNet also says RML2025 applies energy normalisation; the project
     rescales to unit power anyway.
   - Fix: measure per-class SNR in the RML2025 AWGN subset with
     `tools/measure_rml2016_snr.py` before training anything, and match the
     replica to it.

**Verdict on feasibility.** Data and compute are within reach. The design
needs a Step 0 (about a day on CPU) before the factorial can be trusted:

- read the RML2025 generator arguments;
- measure per-class SNR;
- test whether its fading or phase repeats across frames (adapt
  `tools/rml2016_noise_reuse.py`).

If Step 0 shows that CFO and clock are null within a frame, the honest
four-factor design collapses to two factors, plus phase.

## Rewritten question

**On 128-sample, RML2016-format frames, do the accuracy costs of channel
impairments add once the factors are defined by what they do to a frame,
rather than by which generator argument sets them? And can an additive
budget, fitted on replica cells that exclude a target's combination, predict
an AWGN-trained model's accuracy on the public RML2025 subsets, with the
additivity error and the replica-fidelity error reported separately?**

The question is new given the search:

- No AMC paper tests whether the effects add (Scholl's design is
  cumulative; DKDNet's levels confound factors in pairs).
- No paper separates additivity error from simulator-fidelity error.
- The cross-field Shapley work has no mechanism-versus-knob distinction.

**First experiment.**

- **Step 0 (CPU, about a day).**
  - Read the RML2025 generator arguments. Record the CFO and clock walk
    parameters, Doppler, taps, GNU Radio version and seed.
  - Measure per-class SNR in its AWGN subset.
  - Test whether fading gain and phase repeat across frames.

  The outcome decides which factors are real.
- **Factors, replica, test only.**
  - Knob level, at the RML2025 level-3 values:
    - CFO walk;
    - clock walk;
    - multipath profile (static taps, a fresh draw per run);
    - Doppler.
  - Mechanism level:
    - random absolute phase per frame.
  - Total: 2^5 = 32 cells.
  - Plus one calibration sweep: CFO set as a fixed offset (50 and 500 Hz),
    so that within-frame rotation is a measurable factor and not a null one.
- **Source models.** ICRNNA and LSTM2, 5 seeds each, trained on replica
  AWGN frames matched to RML2025 AWGN in per-class SNR and phase handling.
  Acceptance: RML2025 AWGN accuracy inside the seed spread, *per class*.
- **Classes and decisions.**
  - BPSK, QPSK, 8PSK, PAM4, QAM16, QAM64.
  - Labels 0…18.
  - 60,000 decisions per cell per seed, with frames tagged by generation
    run. Report decisions *and* runs behind every number.
- **Analysis.**
  - Main effects and all interactions, on accuracy and on per-class
    log-odds, per label, with cluster-bootstrap intervals over runs and
    seeds.
  - The share of the full gap that main effects leave unexplained.
  - Shapley values, reported only alongside that share.
  - Prediction: the phase factor absorbs the CFO main effect and the
    CFO × fading interaction.
- **External check, two errors.**
  - *Additivity error.* For each RML2025 target combination, fit main
    effects (and, separately, main effects plus pairs) on the replica cells
    that do *not* contain that combination. Compare with the replica's own
    cell for it.
  - *Fidelity error.* Compare the replica's cell with the public subset.
  - Baselines: the worst single factor, and "gap = 0".
  - There are six targets × two architectures × ten labels. That is a small
    number of external points, so report every one, not an average.
- **Step 2, optional.** Augment one mechanism at a time (phase, then
  multipath). Test whether the recoveries add on the scale that passed in
  Step 1. Scholl's cumulative design is the precedent to beat, because it
  cannot separate order from interaction.

## Scores

- Novelty: 3 of 5. The method is established cross-field, and single-factor
  AMC studies exist. The additivity test, the knob-versus-mechanism split
  and the two-error external check were not found.
- Feasibility: 4 of 5. The data are public, the compute is small and the
  replica exists. Step 0 may shrink the design, and the RML2025 repository
  was not opened.

## Sources (web)

- [Perenda et al., TCCN 2024, author PDF](https://www.cs.albany.edu/~mariya/lab/papers/channel_hw_augmentation_tccn24.pdf)
  (seen through a search snippet only)
- [Perenda et al., catalogue record](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi.dedup.....5e8c26c9557587564cf00a19c48eca41)
- [Perenda et al., Authorea preprint](https://www.authorea.com/users/680186/articles/680965-channel-and-hardware-impairment-data-augmentation-for-robust-modulation-classification)
- [AugMod, arXiv 2003.12260](https://arxiv.org/abs/2003.12260)
- [O'Shea, Roy, Clancy, arXiv 1712.04578](https://arxiv.org/abs/1712.04578)
- [Scholl, arXiv 2206.12967](https://arxiv.org/abs/2206.12967)
- [DKDNet / RML2025 Series, arXiv 2607.08031](https://arxiv.org/abs/2607.08031)
