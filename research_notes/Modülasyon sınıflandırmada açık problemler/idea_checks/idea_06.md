# Idea 6 check: detect before you classify (a noise class and a Neyman–Pearson reference)

Checked 2026-12-10. This was a sceptical search: I assumed the idea had been
done and kept that assumption until the search stopped supporting it.

## The idea as proposed

**Question.** Below about 0 dB the classifiers fall into a sink. AM-SSB takes
87% of 11-class decisions at −20 dB. In the four-class box, BPSK plus QPSK
take 98.8%. With an explicit noise hypothesis:

- How much of low-SNR accuracy is detection rather than classification?
- At what measured SNR does each class become detectable in 128 samples?
- Does the network detect earlier than an energy-type detector at the same
  false-alarm rate?

**First experiment as proposed.**

- **Data.** RML2016.10a's six linear digital classes plus a seventh "noise"
  class. First, a two-sample check between synthetic CSCG noise and the
  pickle's AM-SSB frames.
- **Model.** ICRNNA, 5 seeds, per-frame normalisation, convergence test.
- **Reference.** The in-band (|f| < 0.084) to out-of-band power ratio, at a
  stated false-alarm rate.
- **Measured, per label and per measured-SNR bin:**
  - miss and false-alarm rates;
  - ROC of 1 − p(noise) against the reference's ROC;
  - accuracy split as P(detect) × P(correct | detected);
  - where the −20 dB decisions go.
- **Counts.** 900 signal decisions per label per seed. 3,000 noise frames per
  seed.

## Verdict: partly done

The binary half of the question has been asked and answered on comparable
signals. The multi-class half has not.

**Done: a network against an energy detector, per modulation, at 128
samples, on RML2016.10a-type signals with per-frame normalisation.**

- **Gao et al., "Deep Learning for Spectrum Sensing" (arXiv 1909.02730,
  IEEE WCL 2019).**
  - Setup:
    - Positives are eight digital classes "generated … as per
      RadioML2016.10a", at 8 samples per symbol. Negatives are CSCG noise.
    - Sample lengths are 64–1024.
    - Frames are energy-normalised before training. The paper says this is
      so that "the modulation structure of the signals can be better
      exposed".
    - Pf and Pd are reported per SNR.
  - Results:
    - At 128 samples, Pd vs SNR is given per modulation: FSK (especially
      GFSK) is easiest, and BPSK/QPSK/8PSK hardly differ.
    - Table III (verified in the body) gives the SNR-walls for energy
      detection against DetectNet: −5.57 against −11.00 dB at 128 samples,
      and about 5 dB better "regardless of the sample length".
  - **This answers sub-questions 2 and 3 in their binary form,** on
    regenerated data with a true SNR axis.
  - **Its weakness is the reference.**
    - The energy detector is full-band, evaluated by a Gaussian formula
      (their Eq. 3).
    - At 8 samples per symbol the signal fills about 17% of the band. A
      detector that integrates only the signal band gains back much of that
      "5 dB". My estimate is about 4 dB, from deflection
      ∝ SNR_in·√N_in against SNR·√N. This is an inference, not a measured
      number.
    - The paper never compares against a band-limited, scale-invariant
      statistic, which is the reader's proposed reference.
- **Anders, Kothari, Buehrer, "On the Ability of Deep Learning to Detect
  Signals with Unknown Parameters" (arXiv 2512.13542, Dec 2025).**
  - Setup:
    - PFA is fixed at 0.01 ± 0.001, with 500 samples and max-normalised
      I/Q.
    - InceptionTime and MiniRocket are compared with the energy detector,
      FFT thresholding and the matched-filter bound.
  - Results:
    - Sine wave: Inception is about 3 dB better than FFT thresholding.
    - QPSK: Inception "only barely beat out the ED".
    - OFDM: "neither classifier was able to outperform the ED".
  - This is the same-PFA comparison the idea proposes, on non-RadioML
    signals. **Its answer is that a network barely beats energy detection
    on a QPSK-like signal.**

**Done: a noise or idle class inside a modulation classifier.**

- **Shi et al., "Deep Learning for RF Signal Classification in Unknown and
  Dynamic Spectrum Environments" (arXiv 1909.11800, 2019).**
  - Uses "the dataset in [1]": RadioML 2016 frames of 128 samples, ten
    classes including AM-SSB.
  - Groups them into **idle ("no signal")**, in-network, out-network and
    jammer classes, and reports accuracy at 0–18 dB.
  - It treats the idle class as an operational category. There is no
    low-SNR analysis, no ROC and no reference. AM-SSB is filed as an
    "out-network signal".
- **Zheng et al., "Spectrum Sensing Based on Deep Learning Classification"
  (arXiv 1909.06020, 2019).**
  - A signal-vs-noise classifier.
  - Received power is normalised "to overcome the effects of noise power
    uncertainty".
  - It is trained on eight modulations at 512 samples and thresholded on the
    noise-class confidence for a required Pf.
  - It is compared with eigenvalue and spectral-entropy detectors, not with
    a band-limited energy ratio.
- **The EDGX modulation set, used by RFShape (arXiv 2611.03947).** It has 37
  modulations "alongside a noise class" (verified in the body). That makes a
  noise class standard outside RadioML.

**Proposed, not followed up: an AWGN class for RML2016.10a.**

- In "All BPSK Signals" (CSP Blog, 29 Apr 2020), Spooner shows that AM-SSB in
  10a has "no signal component for any SNR parameter", and that "this
  particular machine learns to recognize noise as AM-SSB". He concludes:
  "This unfortunate behavior for AM-SSB could have been detected by the
  researchers if they also included a twelfth labeled input: AWGN" (all
  quotes verified on the page).
- The same post notes that the QAM and PSK classes have "some weird outlier
  PSDs where there doesn't seem to be a signal component".
- No paper adds that twelfth class and reports what changes, as far as the
  search reached.

**Not found anywhere:**

1. Multi-class accuracy decomposed into P(detect) × P(correct | detected),
   on RadioML or any AMC benchmark.
2. Whether the architecture differences that appear only below 0 dB are
   detection differences.
3. A detection curve on the file's own measured-SNR axis, where QAM64
   should become detectable about 15 dB "earlier" in label than PSK.
4. A network against a band-aware, scale-invariant reference that has the
   same information as a per-frame-normalised input.

**A point the proposal missed: the 11-class problem already contains a
noise class.**

- If AM-SSB in 10a is signal-free (CSP Blog), then the reader's 11-class
  confusion at −20 dB already answers "where do the decisions go once noise
  is an option": 87% go to the noise class.
- The 11-class softmax outputs of five architectures are already saved:
  `vote_fusion.py` writes `softmax` into `*_frames.npz`, which is on Drive.
- So the detection ROC (score 1 − p(AM-SSB)) can be computed **without
  training anything.** H0 is the 150 AM-SSB test frames per label per seed,
  3,000 per seed. That is the count the proposal asked for.

**Limits of the search.**

- The arXiv helper ANDs every word and returns nothing for most multi-word
  phrases.
- IEEE-only spectrum-sensing papers are numerous, and only a few were
  reached through web search. Examples are the CNN-LSTM sensing letters and
  the Sensors 2019 "blind spectrum sensing" paper.
- I found none that reports multi-class accuracy alongside detection. I
  cannot rule out one in Chinese-language journals.

## Searches run

**arXiv, through the helper (about 55 queries).** The relevant hits are noted
after each query. "0" means the engine returned nothing.

1. `"noise class" "modulation classification"` — 0
2. `noise class modulation classification RadioML` — 2611.05937 (FuseAMC), 2010.10717; neither has a noise class
3. `"joint signal detection" modulation classification` — 2405.00736 (JDM: wideband, multi-signal, SNR 12–30 dB)
4. `signal detection modulation classification deep learning low SNR` — 2608.00796, 2604.13568, **2108.07339** (watchdog for unknown waveforms), 2010.15556
5. `"spectrum sensing" "modulation classification" deep learning joint` — 0
6. `"noise only" modulation recognition deep learning` — 0
7. `Neyman-Pearson modulation classification` — 0
8. `spectrum sensing modulation classification joint deep learning` — 2408.06545 (YOLO on spectrograms), 2312.13931
9. `energy detector deep learning spectrum sensing` — 2401.16530 (RL architecture search for CNN sensing), **1909.02730 (DetectNet)**
10. `spectrum sensing deep learning RadioML` — 2611.05937
11. `signal presence detection modulation recognition` — 2402.17450, 2211.10335; nothing on low-SNR AMC
12. `noise class modulation recognition` — 43 hits, almost all off-topic; 2608.00796, 2603.24268
13. `deep learning spectrum sensing energy detector comparison` — 0
14. `spectrum sensing CNN likelihood ratio test optimal` — 0
15. `deep learning signal detection Neyman-Pearson` — **2512.13542 (Anders, Kothari, Buehrer)**, 2107.07049
16. `spectrum sensing convolutional neural network modulated signals` — 2505.06256 (SpectrumFM), 2302.09854, 1803.01319
17. `DetectNet spectrum sensing` — 0
18. `multi-task spectrum sensing modulation recognition` — 2606.31352 (Dualformer), 2505.06256, 2405.15705
19. `spectrum sensing modulation recognition` — 19 hits; 2005.04149 (LinksIQ), 2412.08251; none relevant
20. `spectrum occupancy modulation classification noise` — 0
21. `cognitive radio signal detection and modulation classification neural network` — 2608.00796, 2009.02023, 1910.05765
22. `AWGN class modulation classifier` — 0
23. `idle channel modulation classification` — 1910.13315 (DeepWiFi), 2607.01921
24. `RF signal classification unknown dynamic spectrum environments` — **1909.11800 (Shi et al., idle class on RadioML 2016 frames)**
25. `Classification of radio signals HF transmission modes deep learning` — 1906.04459 (Panoradio HF; AWGN is an impairment, not a class)
26. `signal classification noise label deep learning radio dataset` — 2603.25304
27. `modulation classification hierarchical detection low SNR` — 2601.05920 (not relevant)
28. `two-stage signal detection modulation recognition` — 1712.03987
29. `AM-SSB noise RadioML` — 0
30. `AM-SSB low SNR misclassification` — 0
31. `RML2016.10a low SNR confusion noise` — 0
32. `modulation classification abstain low SNR reject option` — 0
33. `selective classification modulation recognition SNR` — 0
34. `AM-SSB noise` — 0
35. `modulation recognition rejection low SNR` — 0
36. `modulation classification signal detection` — 190 hits, newest 20 off-topic; 2610.14208 (PSK change-point detection)
37. `modulation recognition noise-only samples` — 2608.00796, 2005.04149
38. `modulation classification "no signal"` — 834 hits; nothing on a noise hypothesis in the first 20; 2611.40779 (PhyCal), 2611.06066
39. `abstention modulation classification` — nothing in RF
40. `spectrum sensing deep learning` — 179 hits; 2602.09615 (collaborative sensing survey); none with AMC
41. `"spectrum sensing" "energy detector" CNN` — 0
42. `"signal detection" "energy detector" "deep learning"` — 1909.02730
43. `background class modulation classification` — nothing in RF
44. `null hypothesis class modulation classifier` — 0
45. `modulation classification detection probability false alarm` — 2610.14208
46. `blind signal detection deep learning modulated signals SNR wall` — 1909.02730
47. `presence detection classification cascade RF signals` — 0
48. `"joint detection and classification" Neyman-Pearson` — 0
49. `"joint detection and estimation" optimum tests` — **1101.5084 (Moustakides et al.)**, 1411.1440, 1302.6058
50. `"joint detection and classification"` — 2408.06545, 2406.00582 (YOLO on spectrograms), 2108.08996
51. `neural network detector CFAR likelihood ratio` — 2208.02474 (CFARnet, radar)
52. `deep learning detection energy detector` — nothing in RF in the first 25
53. `spectrum sensing neural network energy detection` — 2204.03027, 1911.00500; not relevant
54. `conformal prediction modulation classification` — nothing in RF
55. `open-set modulation recognition noise rejection SNR` — 2605.22857 (radar jamming; not relevant)

**Full-text checks with `find`:**

- 1909.02730: dataset, normalisation, Table III and per-modulation results.
- 2512.13542: PFA, signals and the results paragraph.
- 1909.11800: the idle class and the dataset.
- 1909.06020: power normalisation, noise class and signals.
- 2611.03947: the EDGX noise class.
- 2505.06256: the SS task (not RML-based; not relevant).
- 2405.00736: SNR range 12–30 dB.
- 1707.08908: no noise class.

**Web.**

- 3 WebSearch calls:
  1. a noise class on RadioML 2016.10a: none found;
  2. joint spectrum sensing and AMC with multi-task learning: JDM, Jagannath
     MTL (2203.00517) and a patent, US11997728B1, none with a noise class
     at low SNR;
  3. DL spectrum sensing on RadioML-type signals against an energy
     detector: DetectNet, Peng et al. 1908.00658 and Sensors 2019.
- One CSP Blog page was read through the helper, "All BPSK Signals". Its
  quotes are verified.

## Closest works

| arXiv | title, authors, year | what it did | how the idea differs |
|---|---|---|---|
| 1909.02730 | Deep Learning for Spectrum Sensing — Gao, Yi, Zhong, Chen, Zhang, 2019 (IEEE WCL) | Binary CNN-LSTM detector. Eight RML2016.10a-style digital classes regenerated at 8 sps; CSCG noise as H0; per-frame energy normalisation. Pd/Pf against SNR per modulation at 128 samples. "SNR-wall" 5.4 dB better than a full-band energy detector at 128 samples | It used regenerated data on a true SNR axis, not the pickle. Its reference is full-band, not band-limited and scale-invariant. Binary only: no multi-class decomposition, no sink |
| 2512.13542 | On the Ability of Deep Learning to Detect Signals with Unknown Parameters — Anders, Kothari, Buehrer, 2025 | InceptionTime/MiniRocket against an energy detector, FFT thresholding and a matched filter at PFA = 0.01, 500 samples, max-normalised I/Q. The DNN barely beats the energy detector on QPSK and does not beat it on OFDM | Own signals, not RadioML. No classification. It predicts the likely answer to sub-question 3: network ≈ energy-type reference |
| 1909.11800 | Deep Learning for RF Signal Classification in Unknown and Dynamic Spectrum Environments — Shi, Davaslioglu, Sagduyu et al., 2019 | CNN on RadioML 2016 128-sample frames with an **idle ("no signal")** class, grouped into idle/in-net/out-net/jammer; SNR 0–18 dB only | Operational, not analytic: no low-SNR range, no ROC, no reference, no decomposition. AM-SSB is filed as a signal |
| 1909.06020 | Spectrum Sensing Based on Deep Learning Classification for Cognitive Radios — Zheng, Chen, Qi, Zhou, Yang, 2019 | Signal-vs-noise CNN with power normalisation, thresholded on noise-class confidence for a target Pf. Eight modulations, 512 samples. Beats eigenvalue and spectral-entropy detectors | Binary; own data; no band-limited energy reference; no classification |
| CSP Blog (not arXiv) | "All BPSK Signals" — Spooner, 29 Apr 2020 | AM-SSB in 10a is noise at every label. A classifier "learns to recognize noise as AM-SSB". Proposes a twelfth AWGN class. Notes outlier PSK/QAM frames with no signal component | A proposal with no experiment. The idea is the experiment, and in its AM-SSB-as-null form the data already exist |
| 2611.03947 | RFShape (EDGX modulation set) — 2026 | A 37-modulation task with a noise class | Shows a noise class is ordinary outside RadioML; no detection analysis |
| 1101.5084 | Joint Detection and Estimation: Optimum Tests and Applications — Moustakides, Jajamovich, Tajer, Wang, 2011 | Optimum one- and two-step tests that trade detection power against estimation quality under a detection constraint | The theory behind "detect, then classify". It gives the reader a formal frame for the P(detect) × P(correct \| detected) split |

## What remains open

1. **The decomposition.** How much of each class's accuracy at each label is
   P(detect) and how much is P(correct | detected), at a stated
   false-alarm rate, on RML2016.10a itself.
2. **Whether the low-SNR differences between architectures are detection
   differences.** The reader has five architectures' softmax outputs on
   identical test frames. Re-scoring accuracy on the frames that a common
   reference detects answers this directly. Nobody has done it.
3. **A fair reference.** The detector to beat is a band-limited,
   scale-invariant ratio. With per-frame normalisation it has the same
   information as the network. The published "DL beats ED by 5 dB" result
   used a full-band detector. Whether the gap survives a band-aware
   reference is open. The one fair comparison found (2512.13542) says it
   mostly does not.
4. **Detection on the measured axis.** The idea that QAM64 becomes
   detectable about 15 dB earlier in label, but at the same measured SNR as
   PSK, follows from finding 4. It has not been tested.
5. **Empty H1 frames.**
   - Frames the reference cannot tell from AM-SSB at high labels are
     candidates for the CSP Blog's "no signal component" outliers.
   - The count is a dataset-audit result in its own right and links to
     finding 9.
   - It also caps Pd below 1, which a miss-rate plot must not hide.

## Feasibility for this reader

- **Data.** Public: the RML2016.10a pickle. The reader already uses it.
- **Compute.**
  - The cheapest first step needs **no GPU**.
    - The 11-class softmax outputs of ICRNNA, LSTM2, MCLDNN, PET-CGDNN and
      VT-CNN2 (3 seeds, 99,000 test frames each) are saved in the
      `vote_rml2016_*_frames.npz` files on Drive.
    - The reference statistic is a 128-point FFT per frame.
  - A seven-class retrain (six digital classes plus noise, about 120,000 +
    noise frames, 5 seeds) is a few Colab GPU-hours with the existing
    `train_backbone.py` protocol and convergence test.
  - Everything fits one GPU.
- **Counts.**
  - Signal frames: 150 per class per label per seed. A Pd near 50% is then
    known to about ±8 points per seed, or ±3.6 points over 5 seeds
    (binomial 95%).
  - Noise frames: 3,000 per seed give Pfa = 1% to ±0.18 points at 1 s.d.,
    or ±0.36 at 95%. The proposal's "±0.2" is one standard deviation and
    should be stated as such.

**The most likely ways the first experiment would mislead, most serious
first:**

1. **Noise mismatch makes the network look like a better detector.**
   - If H0 is synthetic CSCG noise and the H1 frames carry the pickle's own
     noise, the network can tell them apart by noise texture rather than by
     signal presence. Near-zero false alarms and "early detection" would
     then be artefacts.
   - The pickle's noise is not standard CSCG:
     - it comes from GNU Radio 3.7's pool of 8,192 values (NOISE_2016.md);
     - the project's estimator finds it no longer exactly white below
       about −13 dB.
   - A classifier two-sample test on a few thousand frames has little power
     against subtle differences.
   - **The safer null is the file's own AM-SSB frames.** Failing that, the
     network trained on synthetic noise must also be scored on AM-SSB
     frames as H0. If the two false-alarm rates differ, the mismatch is
     real.
2. **P(correct | detected) is a selected quantity.**
   - RML2016.10a frames are faded, so within one label the detected frames
     are those with favourable fading.
   - The product is an identity, not a causal split: P(correct | detected)
     rises with the threshold even if the classifier does not change.
   - Report it at two or three fixed false-alarm rates. Compare it with
     accuracy on frames that the *reference* detects, so the network does
     not choose its own easy subset.
3. **The measured-SNR axis fails exactly where detection switches on.**
   - My rough estimate puts the band-limited reference at Pd = 50%,
     Pfa = 1%, 128 samples at about −10 to −11 dB per-sample SNR for PSK.
     This is an inference from about 22 in-band bins, not a measurement.
   - The estimator reads only −13 … +18 dB, and only as an average over
     1,000 frames. Per-frame estimates at 128 samples are far noisier.
     - *2026-12-21 (`QAM_FLOOR_2016.md` §5): the top of this window is in the
       file, not in the estimator. On frames from a numpy replica of the
       published generator the same estimator keeps rising, to 42–58 dB at
       label 18 (QPSK to QAM64, seed 0). The file's measured SNR stops near 20
       dB from label +4 for the QAMs and from +10 for PSK; the cause is
       unknown.*
   - So "per measured-SNR bin" can only be class-level: label mapped to
     measured SNR through `rml2016_measured_snr.json`, with labels below
     the window extrapolated along the 1.9 dB/dB slope and marked as such.
     It cannot be a per-frame binning.
4. **The reference is stronger than "energy-type" suggests.**
   - At low SNR the locally optimal detector for a zero-mean random signal
     in white Gaussian noise is quadratic. A band-limited, scale-invariant
     energy ratio is close to it for a flat in-band PSD.
   - Expect network ≈ reference. A clear network advantage should first be
     checked for artefacts (point 1; out-of-band content).
   - It is not evidence of learned cyclostationarity until a cyclic-feature
     detector has been tried as well.
5. **Empty frames in H1** inflate miss rates at every label and must be
   counted separately (see open point 5).
6. **Seven classes are not comparable with 11-class tables.** The proposal
   already says this. The AM-SSB-as-null version avoids it, because it
   re-scores the standard 11-class models.

## Rewritten question

**On RML2016.10a, is the low-SNR part of 11-class accuracy, and the
difference between architectures there, a detection result? Use the
file's own signal-free class as the null and a band-aware reference with
the same information as the network.**

- **Step 0 (CPU only, no training).**
  - Take the saved 11-class softmax outputs of five architectures × 3
    seeds.
  - Null H0: the AM-SSB test frames (3,000 per seed). First confirm they
    are signal-free: the reference statistic must not depend on label, and
    the CSP Blog's PSD check must hold.
  - For each linear digital class and label, compare:
    - the network's detection ROC, with score 1 − p(AM-SSB);
    - the ROC of the in-band/out-of-band power ratio (|f| < 0.084) on the
      same frames.
  - Report Pd at Pfa = 1% and 10%. For each class, give the label and the
    class-level measured SNR at which Pd crosses 50%.
  - Re-score each architecture's accuracy on **the frames the reference
    detects** at Pfa = 1%. Say how much of the below-0 dB spread between
    architectures (VT-CNN2 against the top four) survives.
  - Count the H1 frames above label +6 that the reference cannot tell from
    the null. These are candidate empty frames.
- **Step 1 (GPU, only if Step 0 leaves it open).**
  - Train ICRNNA on 6 classes plus noise, 5 seeds, convergence test.
  - H0 is synthetic CSCG noise, scored for false alarms on *both* synthetic
    noise and AM-SSB frames.
  - Ask whether the 98.8% four-class sink and the 87% AM-SSB sink move into
    "noise", and whether the 7-class detector matches the 11-class network's
    implicit one.

**Interesting either way.**

- **Network ROC ≈ reference.** The low-SNR accuracy differences in published
  tables are detection plus selection, and a benchmark should report
  "accuracy given detection at a stated Pfa".
- **The network beats the band-aware reference.** That is a measured
  statement that it uses structure beyond in-band energy. This is exactly
  what DetectNet claimed against a weaker baseline.

**The link to decision fusion is direct.**

- Each network is a local binary detector at a fixed Pfa, and their
  decisions are correlated (finding 8).
- So k-out-of-n fusion of signal-present decisions across the five models is
  the natural follow-on.
- It reuses `tools/binary_fusion.py` on the same saved outputs.

## Sources (web)

- [Deep Learning for Spectrum Sensing (arXiv 1909.02730)](https://arxiv.org/abs/1909.02730)
- [On the Ability of Deep Learning to Detect Signals with Unknown Parameters (arXiv 2512.13542)](https://arxiv.org/abs/2512.13542)
- [Deep Learning for RF Signal Classification in Unknown and Dynamic Spectrum Environments (arXiv 1909.11800)](https://arxiv.org/abs/1909.11800)
- [Spectrum Sensing Based on Deep Learning Classification for Cognitive Radios (arXiv 1909.06020)](https://arxiv.org/abs/1909.06020)
- [Joint Detection and Estimation: Optimum Tests and Applications (arXiv 1101.5084)](https://arxiv.org/abs/1101.5084)
- [Joint Signal Detection and Automatic Modulation Classification via Deep Learning (arXiv 2405.00736)](https://arxiv.org/abs/2405.00736)
- [Robust Deep Sensing Through Transfer Learning in Cognitive Radio (arXiv 1908.00658)](https://arxiv.org/abs/1908.00658)
- [Multi-task Learning Approach for Modulation and Wireless Signal Classification (arXiv 2203.00517)](https://arxiv.org/abs/2203.00517)
- [US11997728B1, Multi-task learning neural network framework for RF spectrum sensing and classification](https://patents.google.com/patent/US11997728)
- [A Blind Spectrum Sensing Method Based on Deep Learning (Sensors 2019, PMC6567377)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6567377/)
- [CSP Blog, "All BPSK Signals" (29 Apr 2020)](https://cyclostationary.blog/2020/04/29/all-bpsk-signals/)
