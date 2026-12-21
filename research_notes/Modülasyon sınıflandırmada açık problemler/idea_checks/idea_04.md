# Idea 4 check: class-dependent SNR in RML2016.10a as a class cue

Checked 2026-12-10. Sceptical search: I assumed the idea had already been done
and kept that assumption until the search failed to support it.

## The idea as proposed

**Question.** At one RML2016.10a label, QAM16, QAM64 and PAM4 carry about 9.5,
15.2 and 6.6 dB more SNR than PSK (finding 4). Two sub-questions follow:

- Does that offset leak the class to SNR-conditioned models through the label?
  Does it leak to plain models through the frame's own noise floor?
- How much of the 2016 cross-domain gap comes from that cue? How much comes
  simply from scoring the two domains on different SNR axes? RML frames are
  scored at labels 10–18, generator frames at a true 10–18 dB.

**First experiment as proposed.**

- **Step 0 (CPU):**
  - (a) A leak classifier. It sees only the label and the measured SNR, and
    predicts {PSK, PAM4, QAM16, QAM64}. It is cross-fitted over five folds,
    giving 6,000 held-out decisions per label, and compared with ICRNNA.
  - (b) Generator and RML frames placed on one measured-SNR axis per class.
    In-domain and cross-domain accuracy are recomputed in 2-dB bins inside
    −13…+18 dB. This needs saved checkpoints, so the raw and augmented cells
    are rerun at 5 seeds each.
    - *2026-12-21 (`QAM_FLOOR_2016.md` §5): the top of this window is in the
      file, not in the estimator. On frames from a numpy replica of the
      published generator the same estimator keeps rising, to 42–58 dB at
      label 18 (QPSK to QAM64, seed 0). The file's measured SNR stops near 20
      dB from label +4 for the QAMs and from +10 for PSK; the cause is
      unknown.*
- **Step 1 (GPU):**
  - Build an SNR-equalised RML copy: add white noise to PAM4/QAM16/QAM64
    until they sit on the PSK line.
  - (i) Shortcut test: five-class ICRNNA on the copy, 5 seeds.
  - (ii) Leak test: 11-class ICRNNA with FiLM under four conditions (none;
    label; measured SNR; label on the copy), 3 seeds each.
    Leak = gain with the label − gain with the measured SNR.

## Verdict: partly done

Each ingredient has been seen before, but not the question:

- **The phenomenon is known qualitatively, and half of it quantitatively.**
  - Spooner's CSP Blog (2020) measured RML2016.10b at SNR parameter 0. The
    signal power is the same for every class, "but … the noise floor varies
    from signal type to signal type even for the same SNR parameter". In-band
    SNR is 24 dB for QAM16 and 29 dB for QAM64 at parameter 0 (verified on
    the page).
  - The RML22 work (Sathyanarayanan, Gerstoft, El Gamal, IEEE TWC 2023, and
    the UCSD dissertation) found the label-scale bug. RML16 used
    10^(−SNR/10), so a range meant to be −20…20 dB came out as about
    −40…40 dB. That is the 2-dB-per-dB slope of finding 4.
  - **[UNVERIFIED]** Whether RML22 also identified the per-class offset
    (unnormalised QAM/PAM constellations). Its section "RML16 error analysis
    and correction" could not be read. If it did, the measurement half of
    finding 4 is prior art, and the leakage and gap questions are not.
- **SNR-conditioned AMC on RML2016.10a exists and is unexamined for leakage.**
  - BR-FiLM (2608.18395) feeds the label as an "oracle" and lifts MCLDNN from
    61.79 to 67.74%, and from 37.12 to 46.44% at labels ≤ 0 dB.
  - Its blind variant reaches only 62.68%. It uses an I/Q estimator
    "pre-trained using training-set SNR labels", and the paper calls
    estimation "the main bottleneck".
  - Nobody asks whether the oracle's extra ~5 points are class information
    carried by the label.
- **The shortcut methodology exists, but in speech, not RF.**
  - Schu, Janbakhshi, Kodrasi (2211.08833) show that dysarthria classifiers
    do as well or better on the **non-speech (noise-only) segments** of
    UA-Speech/TORGO.
  - Amiri & Kodrasi (2409.01209) and Amiri et al. (2610.03381) remove class-
    dependent noise by **cross-class noise augmentation**, and find that
    enhancement as preprocessing makes it worse.
  - This is the same logic as the idea's leak classifier and equalised copy.
    Nothing equivalent was found for AMC.
- **SNR-axis mismatch across datasets is noticed, not studied as a gap
  cause.**
  - Snoap, Popescu, Spooner (2307.02450) convert in-band to total SNR (about
    8 dB) before a cross-dataset test.
  - 2510.00589 runs "SNR-matched cross-domain" UDA, but labels its OTA frames
    with the SNR set on the added AWGN.
  - Neither re-scores a gap on a calibrated axis.

**What remains open:**

1. Whether the label leaks class information to SNR-conditioned models on
   RML2016.10a, and how much of a published oracle gain that is.
2. Whether plain models use the class-SNR association. The cleanest
   observable is the low-SNR sink.
3. How much of a RadioML-to-generator gap is an SNR-axis artefact.

Nothing found answers any of the three on comparable data.

The search has limits:

- The arXiv helper ranks poorly and returns nothing for most multi-word
  phrases (see the list).
- RML22 is not on arXiv.
- IEEE-only AMC papers that condition on the label could exist. One extended
  web search found none beyond BR-FiLM.

## Searches run

**arXiv, through the helper (65 queries).** The relevant hits are noted after
each query. Most phrase queries return 0 because the engine handles long
phrases badly.

1. `"RadioML" "SNR label"` — 0
2. `RadioML SNR label` — 2604.17770 (LLM augmentation; not relevant)
3. `SNR-aware modulation classification` — 12 hits; none conditions on the label (2611.06066, 2604.10317, 2604.10054, 2601.13157, 2510.04927, 2508.01719, 2312.13023)
4. `"modulation classification" "SNR estimation" conditioning` — 0
5. `"modulation recognition" "SNR-aware"` — 0
6. `"modulation classification" "signal-to-noise ratio" side information` — 0
7. `modulation classification SNR estimation` — 2608.00796, 2503.04142, 2008.04874, 1409.8370, 1303.0775; none relevant
8. `"modulation classification" FiLM` — 0
9. `modulation recognition SNR conditioning` — **2608.18395 (BR-FiLM)**
10. `"modulation classification" "SNR estimation"` — 2008.04874
11. `RML22 realistic dataset modulation classification` — 2408.07247
12. `RadioML dataset flaws` — 0
13. `RadioML dataset generation errors noise` — 0
14. `RML22` — 2610.08592, 2504.08504, 2408.07247 (users of RML22, not the RML22 paper)
15. `realistic dataset generation wireless modulation classification` — 2510.19985, 2510.00589, 2405.00736, 1809.06176
16. `Sathyanarayanan Gerstoft modulation` — 0
17. `shortcut learning radio frequency` — nothing in RF
18. `shortcut learning wireless signal classification` — 0
19. `"spurious correlation" modulation classification` — nothing in RF
20. `"shortcut" "modulation classification"` — 0
21. `"shortcut" "RF fingerprinting"` — 0
22. `modulation classification noise floor` — nothing relevant
23. `modulation classification power normalization` — 2503.19952 (Snoap dissertation)
24. `modulation classification SNR mismatch` — 2510.00589
25. `modulation classification "in-band SNR"` — 0
26. `cross-dataset modulation classification` — 2611.40779 (PhyCal); the rest off-topic
27. `joint SNR estimation modulation classification` — 0
28. `SNR estimation deep learning RadioML` — 0
29. `modulation SNR estimation multi-task` — nothing relevant
30. `"SNR estimation" modulation recognition` — 0
31. `SNR-guided modulation recognition` — nothing relevant
32. `SNR-adaptive modulation classification` — none conditions on the label
33. `mixture of experts modulation classification SNR` — 2312.02298 (MoE-AMC), 2601.08780
34. `data leakage modulation classification` — nothing relevant
35. `dataset bias radio machine learning` — nothing relevant
36. `RML2016.10a noise` — 2504.08504, 2204.03737; not relevant
37. `RF fingerprinting what the network learns channel` — 2208.14964
38. `radio fingerprinting impact of wireless channel` — 2305.05285, 2303.12811, 2107.02867 (channel robustness, not SNR leakage)
39. `RF fingerprinting spurious features` — 0
40. `Sathyanarayanan` — off-topic
41. `"oracle SNR"` — 0 (one connection reset, retried)
42. `modulation classification "true SNR"` — 0
43. `Sathyanarayanan modulation classification` — 0
44. `Gerstoft modulation classification` — 2403.19292 (OFDM; not relevant)
45. `modulation recognition noise level embedding` — nothing relevant
46. `modulation classification SNR grouping classifier` — 0
47. `modulation classification SNR-specific models` — 2505.03112, 2411.02428, 2504.08011; not relevant
48. `cross-SNR generalization modulation classification` — 2510.00589
49. `sim-to-real modulation classification` — nothing relevant
50. `modulation classification RadioML HisarMod transfer` — 0
51. `"SNR definition" modulation` — nothing relevant
52. `"class-dependent noise"` — **2610.03381** (speech, noise disparity)
53. `RadioML SNR calibration` — 0
54. `"noise disparity"` — **2610.03381, 2409.01209**
55. `UA-Speech TORGO databases validate dysarthric speech classification` — **2211.08833**
56. `what do deep modulation classifiers learn` — nothing relevant
57. `explainable modulation classification attribution` — nothing in RF
58. `"SNR label"` — 2611.15609 (GLCR; routes without SNR labels)
59. `noise-aware modulation recognition` — 2608.28865
60. `"conditional batch normalization" modulation` — nothing relevant
61. `SNR estimation RadioML` — 0
62. `blind SNR estimation deep learning modulation` — 2106.10543
63. `signal-to-noise ratio estimation convolutional neural network modulated signals` — 2604.08783 (BEACON, on RML22)
64. `privileged information modulation classification` — 0
65. `SNR curriculum modulation classification` — 0

**Opened by id.** Abstract, plus full text with `find` where the abstract did
not settle it: 2608.18395 (two `find` passes), 2307.02450, 2610.03381,
2607.08031, 2312.02298, 2408.07247, 2604.08783, 2502.05315, 2509.15718,
2507.12011, 2409.01209, 2211.08833, 2503.19952, 2510.00589, 2608.00796,
2503.04142, 2607.24669, 2604.17770, 2505.03112, 2411.02428, 2504.08011,
2611.15609, 2608.28865, 2003.12260, 2011.08295.

**Page read:** CSP Blog, "More on DeepSig's RML Datasets" (17 Aug 2020). Quotes
and Table 1 verified.

**WebSearch (5 of 5 allowed).**

1. RML22 and the RML2016 errors (extended). The UCSD dissertation says RML16
   aimed at −20…20 dB but a bug gave about −40…40 dB, tied to how the noise
   standard deviation is passed to the noise block.
2. RML2016.10a noise floor by class, and a classifier exploiting a power cue.
   Nothing found.
3. RML22 and RML16 normalisation. The RML22 paper has a section "RML16 error
   analysis and correction"; the code is at `venkateshsathya/RML22`. No
   detail came back.
4. The RML16 error analysis, `noise_amp` and QAM power (extended).
   - The thesis locates the SNR error in `generate_RML2016.10a.py`, lines
     45–46.
   - It also says the analog source is essentially noise, from a near-silent
     part of the audio.
   - On QAM average-power normalisation: nothing found. **[UNVERIFIED]**
5. The SNR label as an auxiliary input, true vs estimated SNR (extended).
   Nothing beyond BR-FiLM.

## Closest works

| arXiv / ref | Title, authors, year | What it did | How the idea differs |
|---|---|---|---|
| 2608.18395 | *BR-FiLM: Bounded Residual Channel-Quality Conditioning for AMR*, T. Z. Tahi, S. S. Alam, H. Tang, Y. Zhao, J. Huang, M. Song, 2026 (MILCOM 2026) | FiLM-style conditioning of MCLDNN on RML2016.10a. "True SNR is used as an oracle conditioning variable": 61.79 → 67.74% overall, 37.12 → 46.44% at ≤ 0 dB. Blind variant 62.68% / 37.94%, with an estimator pre-trained on the training-set SNR labels. Estimation is called "the main bottleneck". Split 600/200/200 per cell | It treats the label as true SNR. The idea asks how much of the oracle gain is class information carried by the label (the label → true-SNR map differs by class). The blind estimator, trained to predict the label, faces the same confound. *(Inference)* The gain is largest at ≤ 0 dB and "in the low-to-mid SNR transition region" across digital classes, which is where a leak would act. Consistent with a leak; not evidence of one |
| (not arXiv) | V. Sathyanarayanan, P. Gerstoft, A. El Gamal, *RML22: Realistic dataset generation for wireless modulation classification*, IEEE TWC 22(11):7663–7675, 2023; and the UCSD dissertation | Lists RML16 errors and builds RML22 with corrections. The dissertation: the SNR formula uses 10^(−SNR/10), so the intended −20…20 dB became about −40…40 dB. The analog source is near-silent audio | Prior art for the slope half of finding 4 and for finding 9. Whether it reports the per-class offset is **[UNVERIFIED]**. No leakage or gap analysis |
| CSP Blog (not arXiv) | C. Spooner, "More on DeepSig's RML Datasets", 2020; "All BPSK Signals", 2020 | RML2016.10b at parameter 0: "the noise floor varies from signal type to signal type even for the same SNR parameter". In-band SNR 24 dB (QAM16) and 29 dB (QAM64). Bifurcated noise-only traces at −2 dB | The phenomenon, by PSD inspection, on 10b at two parameters. No slope, no 10a offsets, no test of whether models use it |
| 2307.02450 | *On Deep Learning Classification of Digitally Modulated Signals Using Raw I/Q Data*, J. A. Snoap, D. C. Popescu, C. M. Spooner, 2022 (CCNC) | RadioML 2018 → CSP-Blog data: near chance (about 0.2). Notes total vs in-band SNR, "about 8 dB" apart, and converts for side-by-side plots | Corrects a known definitional offset. It does not ask how much of a gap the SNR axis itself produces, nor about class-dependent offsets |
| 2510.00589 | *Signal Classification Recovery Across Domains Using UDA*, M. Ali, F. Li, J. Zhang, 2025 | Cross-SNR, SNR-matched cross-domain and stepwise adaptation, simulated → emulated OTA | "SNR-matched" on nominal settings: OTA frames carry the SNR set on the added AWGN. No calibration of either axis |
| 2211.08833 | *On using the UA-Speech and TORGO databases to validate automatic dysarthric speech classification approaches*, G. Schu, P. Janbakhshi, I. Kodrasi, 2022 | Most state-of-the-art classifiers do as well or better on **non-speech (noise-only)** segments: they learn the recording setup | The methodological template for the leak classifier, in speech. Here the "noise-only" cue is the SNR offset itself |
| 2409.01209, 2610.03381 | M. Amiri, I. Kodrasi, *Suppressing Noise Disparity …*, 2024; M. Amiri, S. Biswas, M. Hou, P. Frossard, I. Kodrasi, *Multiclass Speech Classification Under Noise Disparity*, 2026 | Class-dependent noise makes models learn "noise-discriminant cues". Cross-class noise augmentation removes the association. Speech enhancement as preprocessing "has a detrimental effect" | The template for the equalised copy and its test (train on the cue-free set, test on clean and noisy). Not RF; their noise is a different type per class, not one white-noise level per class |
| 2607.08031 | *DKDNet* … and the RML2025 Series, Wang et al., 2026 | Seven cross-domain subsets "built upon the widely adopted RadioML codebase", 11 classes, −20…18 dB, 128 samples, energy-normalised | Inherits the generator. Energy normalisation removes power but not the per-class SNR offset. Unchecked: a possible second test bed |
| 2312.02298 | *MoE-AMC*, J. Gao, Q. Cao, Y. Chen, 2023 | An MLP gate routes frames to high- and low-SNR experts on RML2018. It explicitly avoids SNR labels | SNR-aware without the label. Not a leak channel |
| 2611.15609 | *GLCR …*, F. Lu et al., 2026 | Routing "requires neither SNR labels nor noise estimation at inference" | Same remark |

Seen and judged not relevant: 2408.07247 (RML22 user; QAM16/QAM64 have the
lowest AP), 2604.08783, 2608.28865, 2608.00796, 2503.04142, 2503.19952,
2505.03112, 2411.02428, 2504.08011, 2607.24669, 2604.17770, 2502.05315,
2509.15718, 2507.12011, 2003.12260, 2011.08295. RF-fingerprinting
channel-robustness papers (2305.05285, 2303.12811, 2107.02867) concern channel
and day, not SNR.

## What remains open

1. **The leak.** No paper tests whether an SNR label carries class
   information to a conditioned model. BR-FiLM's 5.95-point oracle gain is
   reported as channel-quality adaptation.
2. **A cue that plain models use.** No AMC paper tests by intervention
   whether a plain model uses the class-SNR association.
   - The cleanest observable is the low-SNR sink. In the four-class box 98.8%
     of −20 dB decisions go to BPSK+QPSK (`SNR_2016.md`). In the 11-class run
     the sink is AM-SSB, which is noise at every label.
   - Both are what a classifier should do if "pure noise" is most often seen
     under those classes.
   - `NOISE_2016.md` already says this. Nobody has tested it causally.
3. **The gap as an artefact.** No cross-domain AMC result has been re-scored
   on a calibrated, shared SNR axis.
4. **RML2025.** The RML2025 Series inherits the generator and has not been
   checked for the offset.

## Feasibility for this reader

**Data.** All of it is available:

- The RML2016.10a pickle (DeepSig calls it "historical" but it is still
  distributed).
- The generator (`src/modem.py`, `domains.SyntheticDomain(n_samples=128)`).
- The GNU Radio 3.10 rebuild (`tools/rml2016_channel_snr.py`).
- The calibration (`rml2016_measured_snr.json`).

BR-FiLM's code was not seen. The leak test would use a FiLM block on ICRNNA,
which is fine because the question is about the label, not about BR-FiLM.

**Compute.**

- Step 0 is minutes on a CPU.
- Ten five-class ICRNNA reruns (100k frames, ceiling 100) take a few Colab
  hours.
- Twelve 11-class FiLM runs take about a Colab day.

This fits one GPU and the semester. All three runs report the convergence
test (`best_epoch + patience <= ceiling`).

**How the first experiment is most likely to mislead.** In order of
likelihood:

1. **The tool does not give per-frame SNR, and per-frame SNR is not what
   the tool's window says.**
   - `tools/measure_rml2016_snr.py` returns one **pooled** SNR per
     (class, label): it sums signal and noise over 1,000 frames before taking
     the log.
   - A per-frame version estimates the noise level from about 88
     out-of-band bins, about ±0.5 dB at best. Signal power is "total minus
     noise", which goes negative at low SNR.
   - Per-frame scatter is therefore several dB at the labels where the leak
     would matter. The leak classifier will measure the estimator's noise as
     much as the leak.
   - The pooled readings also saturate. In the json, PSK flattens at about
     17–21 dB from label 8, QAM16 from label 2 and QAM64 from label 0. The
     bottom sits near −15…−18 dB.
     - *2026-12-21 (`QAM_FLOOR_2016.md` §5): the top saturation is in the
       file, not in the estimator, which keeps rising on a numpy replica of
       the published generator (42–58 dB at label 18, seed 0). The cause is
       unknown, so extrapolating the line above the window assumes the extra
       content is not real noise.*
   - Fix: put frames on the axis with the **calibration line**, which is
     deterministic in (label, class): about 2 × label + 2.4 dB plus
     0 / +6.6 / +9.5 / +15.2 dB, measured inside the window and extrapolated
     outside it, flagged. Use per-frame estimates only to show how much of
     the cue a single 128-sample frame carries.
2. **The matched comparison misses the regime the method table reports.**
   - The table's in-domain column is at labels ≥ 10, which is true SNR
     ≥ 22 dB for PSK, ≥ 32 dB for QAM16 and ≥ 38 dB for QAM64. The generator
     tops out at 18 dB.
     - *2026-12-21 (`QAM_FLOOR_2016.md` §5): on the file the line is an
       extrapolation above label +4 for the QAMs and +10 for PSK. There the
       measured SNR stops near 20 dB, while the same estimator keeps rising on
       a numpy replica of the published generator; the cause is unknown. If it
       is real noise, those frames sit near 20 dB; if it is out-of-band
       content counted as noise, their true SNR is higher than read.*
   - Inside −13…+18 dB, RML QAM64 frames come only from labels about −14…−2,
     and QAM16 frames from −10…+2.
   - So the 2-dB-bin gap says nothing about the headline numbers for QAM.
   - Fix (cheap, test-time only): generate cross-domain **test** frames at
     true 20–40 dB from the generator, so both columns can be read at the
     same SNR up to the in-domain range. Report the overlap per class
     explicitly.
   - Prediction *(inference)*: on the matched axis, RML QAM16 in-domain comes
     from labels −2…+2. Its recall there is probably close to the generator's
     0.770, so much of the 16QAM gap may be the axis.
3. **The equalised copy confounds removing the cue with adding noise.**
   - Adding noise to QAM/PAM frames is a form of the noise augmentation
     that already closes the 2016 gap (0.969 / 0.968).
   - So "the copy closes the gap" cannot be read as "shortcut".
   - Two controls separate them:
     - (a) a **noise-matched control**: the same noise increments drawn at
       random across classes, so the total added noise is the same and the
       offset survives in expectation;
     - (b) a **noise-free equalisation**: resample or weight the training
       frames so that every class has the same true-SNR distribution on the
       calibration line.
4. **The leak classifier compared with ICRNNA proves nothing about use.**
   - ICRNNA never sees the label. A classifier that knows the label will beat
     it at labels about −10…−4 by construction.
   - The comparison that matters is between conditioned models:
     leak = gain(label, original) − gain(label, equalised copy), each gain
     relative to its own unconditioned baseline.
   - Giving FiLM the frame's own measured SNR adds no information, only
     computation, so it is a sanity check, not the control.
   - The "label on the copy" condition is clean only where the equalisation
     is not extrapolated: the measured window, labels about −10…+4.
5. **Seeds.** The cross-domain s.d. is 0.011 over 14 seeds.
   - Per class × 2-dB bin there are about 2,000 generator decisions and
     about 750 RML decisions at 5 seeds, so a binomial s.e. of about 1.5
     points on the RML side.
   - Bin-level differences under about 3 points are not readable.
   - Pool bins, or run 14 seeds for the final table.

**Feasibility, in short.** The idea is cheap and fits easily. Items 1–3 are
not resource problems. They are design faults that would produce a
confident wrong reading. Fix them before running.

## Rewritten question

> In RML2016.10a the label maps to true per-sample SNR through a line that
> depends on the class: about 2 × label + 2.4 dB, plus 6.6 / 9.5 / 15.2 dB
> for PAM4 / QAM16 / QAM64. On that calibrated axis, three questions:
>
> 1. **Leak.** How much of the accuracy an SNR-conditioned classifier gains
>    from the label vanishes when the same label is given on a copy in which
>    every class sits on the PSK line? Report it per label.
> 2. **Sink.** Does the −20 dB sink leave BPSK/QPSK on that copy, as the
>    "noise goes where noise was most often seen" argument predicts?
> 3. **Gap.** How much of the 2016 in-domain/cross-domain gap (0.948 / 0.920;
>    16QAM 0.770) remains when both domains are scored at the same true SNR,
>    up to the in-domain range? Does any change survive a control that adds
>    the same noise but keeps the offset?

*2026-12-21 (`QAM_FLOOR_2016.md` §5): on the file this line is an
extrapolation above label +4 for the QAMs and +10 for PSK, where the measured
SNR stops near 20 dB for a reason not yet known; see the notes under 1 and 2
above.*

**First experiment, simplified.**

1. **Axis (CPU, a day).**
   - Fit the calibration line per class from the pooled measurements inside
     the readable window, and flag the extrapolation.
   - Write a per-frame estimator, and report its scatter per (class, label)
     against the line. This is the single-frame version of the leak
     classifier.
2. **Checkpoints and test frames (Colab, hours).**
   - Rerun the 2016 `none` and standard-augmentation cells with saved
     checkpoints, 5 seeds.
   - Score them on generator test frames at true −20…40 dB, 400 per class
     and SNR.
   - Report in- vs cross-domain recall per class on the calibrated axis,
     with decision counts. Pre-registered expectation: the 16QAM gap shrinks
     when RML QAM16 is read at labels −2…+2.
3. **Copies (Colab, about a day).**
   - Three training sets:
     - (E) equalised by added noise;
     - (C) a noise-matched control, with the same increments shuffled across
       classes;
     - (R) equalised by resampling, with no noise added.
   - Five-class raw ICRNNA on each, 5 seeds.
   - Readings fixed in advance:
     - the gap closes under E and R but not under C: the cue was a shortcut;
     - it closes under E and C: noise augmentation;
     - it was already gone on the calibrated axis: an artefact.
4. **Leak (Colab, about a day).**
   - 11-class ICRNNA with FiLM: no input vs label, on the original and on
     copy E. 3 seeds each, 1,650 decisions per label per seed.
   - Leak = gain on the original − gain on E, per label, reported for labels
     −10…+4 where E is exact.
   - Prediction: the leak is concentrated at about −12…−2, where SNR is
     readable but class is not.
   - Count where the −20 dB decisions go in every run.

## Sources (web)

- [UCSD dissertation containing the RML22 work, "RML16 error analysis and correction" (eScholarship)](https://www.escholarship.org/content/qt8zz5x206/qt8zz5x206.pdf)
- [RML22 generation code (GitHub, venkateshsathya/RML22)](https://github.com/venkateshsathya/RML22)
- [C. Spooner, "More on DeepSig's RML Datasets", CSP Blog, 17 Aug 2020](https://cyclostationary.blog/2020/08/17/more-on-deepsigs-rml-data-sets/)
- [BR-FiLM (arXiv 2608.18395)](https://arxiv.org/abs/2608.18395)
- [Snoap, Popescu, Spooner, CCNC 2022 (arXiv 2307.02450)](https://arxiv.org/abs/2307.02450)
- [Schu, Janbakhshi, Kodrasi (arXiv 2211.08833)](https://arxiv.org/abs/2211.08833)
- [Amiri, Kodrasi (arXiv 2409.01209)](https://arxiv.org/abs/2409.01209); [Amiri et al. (arXiv 2610.03381)](https://arxiv.org/abs/2610.03381)
- [DKDNet / RML2025 Series (arXiv 2607.08031)](https://arxiv.org/abs/2607.08031)
- [Ali, Li, Zhang, UDA across domains (arXiv 2510.00589)](https://arxiv.org/abs/2510.00589)
