# Digest: theoretical limits, classical vs deep, interpretability, hybrids

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the project's finding 5 as frame length or symbol count setting the high-SNR QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700 training frames per (class, label) and 1.39% at 5,600, at the same 128 samples. More frames also brought 8× the gradient updates, and the two are not yet separated. The 64- and 32-sample counts were measured at 700 training frames per cell; whether shorter frames would also fall with more data is untested. The notes below are left as written.*

Second pass, 2026-12-10. Confirmed claims only; evidence in `../theory_interpretability_hybrid.md`.

## (a) Most important findings

1. **IQ networks collapse under a disjoint carrier-offset shift.** An IQ capsule network falls from 97.5% to 23.7% (CSPB.ML.2018 → 2022) and from 97.7% to 25.7% in reverse. A cyclic-cumulant capsule network holds 91.6–93.1% in all four cells; the training-free CSP baseline scores 82.0% (arXiv 2211.00232, MILCOM 2022; 2503.19952).
2. **The authors reject offset-covering augmentation as a test.** They call it "apparent generalization ability" and say it is "much less clear why" IQ networks fail (2211.00232). Training on both datasets reaches 94.5% on a mixed test set (2503.19952).
3. **Removing the nuisance up front costs in-domain accuracy.** Frequency centring before an IQ capsule network gives 62.5–68.0% cross-dataset but only 67.7–72.1% in-distribution (2308.06886, MILCOM 2023).
4. **Deep vs likelihood has been compared only in AWGN.**
   - A CNN on 100-symbol sequences shows "a small gap from the upper bound of ALRT" (2205.09916).
   - A polar-feature CNN is "very close to the upper bound under high SNR" on QPSK/8PSK/16QAM/64QAM (2001.01395).
   - None since 2023 on realistic channels or RadioML.
5. **The ML error vanishes as symbols are added, at any SNR.** This is proven for coherent ML and HLRT, not for ALRT; the paper also analyses multi-sensor fusion (1211.6631, Ozdemir, Varshney et al.).
6. **Networks do not decide on the Bayes-optimal statistics.** They use "spurious correlations" (2103.14977). ML posteriors used as training labels help (2211.00748, ICASSP 2023).
7. **SNR-conditioning gains on RadioML 2016.10a need the true SNR.** BR-FiLM scores 67.74% when given it and 62.68% when it is estimated; MCLDNN scores 61.79% (2608.18395, MILCOM 2026).
8. **A CNN and a cumulant classifier are complementary by SNR.** Fusing them gains 3.2 points, but the QAM16/QAM64 and WBFM/AM-DSB errors survive (2611.05937).
9. **RadioML 2016 defects are documented.**
   - AM-SSB in 10a is noise (CSP Blog, August 2020).
   - The 10b SNR label is not the in-band SNR: at label 18 the peak is ~40 dB above the floor (same post).
   - WBFM and AM-DSB come from speech "with some interludes and off-time" (2207.09647).
10. **Bayes-error estimators exist but have never been applied to an AMC dataset.**
    - An estimator from soft labels, the mean of min(c, 1−c), is unbiased (2202.00395, ICLR 2023).
    - Calibration alone can mislead it; isotonic calibration makes it consistent (2505.20761, ICLR 2026).
11. **Interpretability is mostly post-hoc.** The 2016 authors called their first-layer filters "edge and gradient detectors" (1602.04105); concept bottlenecks explain by construction (2101.01239); no probing or CKA study of AMC networks was found.

## (b) Open problems

- Why IQ networks fail to generalise (Snoap et al., 2022).
- The distance from the optimum with unknown nuisance parameters and short frames. Xu and Lin (2022) say mixed signals are "far from the upper limit"; for single signals this is inference.
- No benchmark has a Bayes-error estimate (inference).
- Blind SNR estimation is "the main bottleneck" (BR-FiLM authors).
- Uncertainty quantification (Yang and Sahay, 2025) and calibration under shift (PhyCal, 2026).
- Explanations unchecked against a ground truth (inference).
- Ambiguity at low SNR (Liang et al., ICML 2025).
- Real hardware (Safak et al., 2026). Models generalise only when training covers the hardware's variety (de Vrieze et al., 2018).
- Why architectures share errors (inference).

## (c) Research ideas that fit

1. **Likelihood bound beside the four-class box.** Compute ALRT/HLRT for BPSK/QPSK/16QAM/64QAM at 4–32 symbols on the reader's own generator and plot it against the backbone's error, with the number of decisions per point. The finite-N curve for the QAM pair is unpublished.
2. **Error bar on the RadioML 2016 ceiling.** Split WBFM and AM-DSB frames into silent and modulated with the envelope statistic R and the variance of instantaneous frequency. Then estimate the Bayes error from the saved softmax outputs, isotonically calibrated. No training is needed.
3. **Fusion with detectors that differ by construction.** Measure the cumulant classifier's conditional error correlation with the networks on the QAM pair, then compare Chair–Varshney with the correlated-decision rule. FuseAMC reports neither.
4. **Distributed AMC with independent receivers.** Networks serve as local binary detectors, compared against a centralised likelihood. Position this against Ozdemir and Varshney (1211.6631, 1303.0775, 1409.8370); it fits decision fusion.
5. **Whitening and augmentation on CSPB.ML.2018R2 → 2022**, with one augmentation cell not covering the target offset range.

## (d) Findings 1–9 against the literature

- **Finding 1 — extended.** Invariant inputs cure the offset shift (Snoap et al.) and multipath (2310.08021). Nobody has tested a pulse-shape shift.
- **Finding 2 — confirmed in structure.** Covering the shift in training works (2503.19952; de Vrieze 2018); removing the offset up front costs in-domain accuracy (2308.06886). Framing contradicted: Snoap et al. call such success "apparent".
- **Finding 3 — extended.** Concept bottlenecks show zero-shot potential. Hierarchical losses assume families; none tests a held-out class.
- **Finding 4 — partly anticipated.** The label/SNR mismatch is documented for 10b. The 1.9 dB-per-dB slope and the per-class offsets are not.
- **Finding 5 — consistent with the asymptotic theory** (1211.6631). No finite-N bound has been published.
- **Finding 6 — confirmed.** BR-FiLM gains under one point when the SNR is not given. Green AMC's 66.14% (2604.10317, split unstated) is a possible contradiction.
- **Finding 8 — extended.** The independence assumption is harmless only as frames lengthen (1211.6631). Different inputs help, but not on the ceiling pairs (2611.05937).
- **Finding 9 — confirmed in words, not quantified** (2207.09647, 2611.05937).
