# Digest: critiques and negative results in ML for AMC and RF

Source: `../critiques_negative_results.md` (second pass, Dec 2026). Part (a) uses checked claims only.

## (a) Most important findings

1. **RadioML SNR labels are not SNRs, and the offset is class-dependent.** RML2016.10b at label 0: in-band 15 / 20 / 24 / 29 dB for BPSK / PAM4 / QAM16 / QAM64. 10a QAM16 at label 0: about 27 dB. (CSP Blog 2020, 2022)
2. **RML2016 is narrower than claimed.** One symbol rate and one roll-off. AM-SSB is noise only in 10a and 04C and absent from 10b. WBFM and AM-DSB look like tones. 04C does not differ from 10a/10b. DeepSig admits unlisted "known errata". (CSP Blog 2020, 2021; deepsig.ai)
3. **RML2018 is no better on these points.** The roll-off was apparently not varied, the symbol rate and carrier offset barely change, and `classes.txt` is misordered. (CSP Blog 2020)
4. **RadioML 2018 does not transfer.** ResNet and CNN trained on it score about 0.2 at every SNR on CSP Blog data. (IEEE CCNC 2022, arXiv 2307.02450)
5. **Under a carrier-offset shift, I/Q networks collapse and cyclic cumulants hold.** CSPB.ML.2018 → 2022: I/Q capsule network 97.5 → 23.7%, I/Q CNN 85.8 → 41.6%, cumulant capsule network 92.3 → 93.1%; a training-free CSP classifier scores 82.0% on both. (MILCOM 2022, arXiv 2211.00232; arXiv 2503.19952)
6. **Synthetic to over-the-air:** a CNN at 61.4% on RadioML2018 scores 23.2% on ModForge, with no SNR trend. (arXiv 2610.26999)
7. **CNN and cumulants are complementary by SNR, but fusion does not repair shift.** On 10a: CNN 33.6 vs 24.1% at ≤ 0 dB; cumulants 84.3 vs 76.2% at ≥ 6 dB. Fusion gains 3.2 points, soft rules differ by ≤ 0.4, and under shift fusion "tracks the two streams down", carrier offset worst. (FuseAMC, arXiv 2611.05937)
8. **Fingerprinting's cross-day drop has non-channel causes.** Power cycling halves accuracy (arXiv 2305.05285). Warm-up testing gives under 37% (arXiv 2308.00156). WiSig keeps a small drop after equalization (arXiv 2112.15363).
9. **Raw-signal fingerprinting entangles the environment.** Under shift a device is consistently confused with one specific other device (MILCOM 2025, arXiv 2507.14109). Identity is inseparable from capture-session effects (arXiv 2611.14835).
10. **Published AMC models plateau near 90%** on 10a under one protocol, and size does not predict accuracy. (arXiv 2502.05315)
11. **AMC confidences become unreliable under channel shift.** (arXiv 2611.40779)
12. **The critics' datasets had flaws too.** CSPB.ML.2018/2022 duplicated signal parameters (random-number-generator flaw, corrected 2023), and all CSPB.ML sets are channel-free. (CSP Blog 2023, 2024)

## (b) Open problems

- **Generalization across independent generators is unsolved and usually ignored.** Spooner (CSP Blog 2022); Snoap et al. The Generalized Challenge stands: entries scored 0.125 (chance) and 0.37.
- **A sim-to-real gap remains at matched classes.** CorteXforge; Huang et al. (arXiv 2607.23014); Safak et al. (arXiv 2609.07726).
- **Fingerprinting is not robust across receivers and days.** DRIFT (69–81% on unseen receivers); arXiv 2607.02567 ("temporal shift is not eliminated"); IEEE TIFS 2026 (target-receiver data rarely available).
- **Fair comparison is hard.** arXiv 2607.23014 (unified implementations "often unavailable"); AIMC-Spec for radar.
- **Fusion and calibration under shift.** FuseAMC; PhyCal. Failure of source-estimated fusion rules on the target is inference.
- **No shift benchmarks with propagation channels.** Spooner.
- **Inference only:** no AMC seed-variance study; no intervention-based shortcut test; SNR curves compare classes at different true SNRs.

## (c) Ideas that fit the reader's situation

1. **Fusion under shift.** Use ICRNNA and the cumulant SVM as local detectors, measure their error correlation in-domain and on the generator, and compare Chair–Varshney, Kam–Zhu–Gray, a logistic combiner and a fixed average, all estimated on the source. The decision fusion.
2. **Shortcut audit by intervention.** Perturb power, roll-off, resampling and carrier offset one at a time on the 2018 ICRNNA's test frames. Inference only.
3. **A citable 10a label audit.** Package the per-class SNR slope and offsets, the WBFM bare carriers and an AM-SSB noise check, against the blog's numbers. No training.
4. **Generalized Challenge with whitening.** Train on CSPB.ML.2018R2 with and without whitening, and submit labels for 2022R2/2023G1 to be scored. Public bars: 0.82 (CSP) and 0.37.
5. **Seed threshold.** Ten seeds and paired-bootstrap CIs for the five-architecture comparison.

## (d) Relation to the reader's numbered findings

- **1: confirmed and extended.** The RadioML 2018 failure is replicated (about 0.2). Nearly fixed rate, offset and roll-off in RML2018 support the spectral-envelope mechanism. Intervention overturned fingerprinting's channel-only explanation.
- **2: method supported.** 04C is no valid second domain; an independent generator is.
- **3: extended** by structured wrong-class behaviour under shift (arXiv 2507.14109) and family-level identity signal (arXiv 2611.14835).
- **4: independently confirmed.** The blog's 10b offsets relative to BPSK (+5 / +9 / +14 dB) match the reader's +6.6 / +9.5 / +15.2. Tension: the blog's rough QAM16 slope of about 1.3 dB per dB against the reader's 1.9 for PSK.
- **5: consistent.** Spooner: 128 samples are too short to verify. FuseAMC names QAM16/QAM64 an intrinsic pair.
- **6: confirmed.** Plateau near 90% (arXiv 2502.05315); a 27k-parameter model at 61.20% (arXiv 2507.04586).
- **7: extended.** Kulin et al. failed to reproduce O'Shea et al. Report no difference below twice the seed s.d. (arXiv 2608.30835).
- **8: extended.** FuseAMC: complementary errors with cumulants, little spread between rules. ICARUS: I/Q + CSP fusion best in-domain. PhyCal: confidences shift.
- **9: confirmed.** The blog calls 10a's WBFM "little more than a sine-wave in noise" and AM-DSB "essentially a sine wave". FuseAMC: WBFM/AM-DSB "hard to separate during low-modulation segments".
