# Digest: surveys and trends in deep-learning AMC (second pass, 9 December 2026)

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the project's finding 5 as frame length or symbol count setting the high-SNR QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700 training frames per (class, label) and 1.39% at 5,600, at the same 128 samples. More frames also brought 8× the gradient updates, and the two are not yet separated. The 64- and 32-sample counts were measured at 700 training frames per cell; whether shorter frames would also fall with more data is untested. The notes below are left as written.*

Source: `../surveys_and_trends.md`; (a) uses confirmed claims only.

## (a) Most important findings

1. **Generalisation under domain shift is the consensus open problem**, named in the full texts of surveys A (arXiv 2207.09647), F (2503.08091), I (2607.23014), K (2608.14694) and L (2609.04707).
2. **The synthetic-to-real gap is now measured.** A model at 61.4% on RadioML 2018 falls to 23.2% on the over-the-air ModForge set, same 24 classes (CorteXforge, 2610.26999).
3. **Architectures cluster on RML2016.10a.** Eight of nine replicated models score 0.542-0.598 overall (E, 2502.05315); A's best is 92.05% (MCLDNN, 10 dB); I says that at high SNR models "tend to achieve similar recognition performance"; Sig53 found EfficientNet-B0 and B4 comparable on RadioML 2018 (2207.09918).
4. **RML2016.10a's defects are published and acknowledged.** CSP Blog (April 2020): AM-SSB has no signal, WBFM "appears to be a tone", AM-DSB "is essentially a sine wave", the SNR label behaves inconsistently. ArXiv 2103.14977 confirms AM-SSB is noise. DeepSig admits "several known errata"; RML22 (IEEE TWC 2023) rebuilt the dataset.
5. **Deep and classical classifiers fail differently.** In FuseAMC (2611.05937, RML2016.10a, 5 seeds), the CNN is better below about 0 dB and the cumulant classifier above it. Fusion gains up to about 2 points at 0-2 dB. The residual +18 dB errors (QAM16/QAM64, WBFM/AM-DSB) survive fusion.
6. **Wireless foundation models are the fastest-growing line.** Survey L counts 6 (2024), 23 (2025) and 20 (2026) physical-layer models; 12 of 49 do signal recognition; strong OOD evidence is "limited".
7. **Foundation models barely beat supervised baselines out of distribution on RML2016.10a.** IQFM: 50.00% against 49.30% supervised (LoRA, 500 per class; 2506.06718); WirelessJEPA: 74.8% against IQFM's 65.9% (500-shot linear probe; 2601.20190).
8. **The surveys ask for attribution, not aggregate scores.** L wants evaluations to "separate the effects of dataset shift, signal-condition shift, task shift, and adaptation strategy". K calls current domain-shift remedies "reactive" and proposes "proactive domain generalization".
9. **Protocol choices move published numbers.** A 2025 paper reports 85.05% on RML2016.10a after keeping only -6 to 18 dB (2508.09996), against about 0.60 over all SNRs in E.
10. **Standards bodies have no place for AMC.** Four 3GPP overviews of Releases 18-21 (e.g. 2308.05315, 2610.05694) contain no signal-classification item; demand sits in O-RAN dApps (LibIQ, 2505.10537) and ISAC (I).

## (b) Open problems

- Generalisation across channels, hardware and sim-to-real: A, F, I, K, L; shown by CorteXforge.
- Which property of the data causes a given gap: L asks for it; no source measures it by intervention (inference).
- Dataset realism and comparability: A, I, K, L, Sig53.
- Defects inside the benchmark files: CSP Blog, DeepSig, RML22. No survey names this (inference: under-explored).
- Few labels: A, F, I, K, L. Open-set recognition: F, FSOS-AMC.
- Low SNR: F, I. I also says multimodal fusion "gain is limited at low SNRs".
- Lightweight, low-latency models: A, F, I, K, L.
- New waveforms (OTFS, AFDM) and ISAC identifiability: I.
- Rigorous out-of-distribution evaluation of foundation models: K, L.
- Fusion when members' errors are correlated: inference. FuseAMC shows complementarity but measures no correlation.
- Observation length as the limit for dense QAM: inference (2103.14977 notes 128 samples are short).
- Training budget and protocol as hidden variables: inference.
- Cooperative classification with several receivers: inference. No survey read names it.

## (c) Research ideas that best fit the reader

1. **Defect map and error floor for RML2016.10a.** Count bare-carrier WBFM and noise-only AM-SSB frames, add measured SNR per class, retrain without them. The observations are published; the count and floor are not.
2. **Fusion of unlike detectors with correlation-aware rules.** FuseAMC leaves open a strong backbone, error correlation per SNR, and Chair-Varshney against Kam-Zhu-Gray. This is squarely decision fusion.
3. **Distributed AMC with switchable independence.** K receivers with independent noise, then a shared impairment; watch the independence rule over-promise. Inference only.
4. **Sequential classification over sub-frames.** Fuse 32-sample decisions in time with an SPRT. This ties the frame-length result to decision fusion.
5. **A diagnostic that predicts which remedy a domain gap needs.** Plot spectral-envelope distance against the whitening gain. This answers L's request with the reader's existing domain pairs.

## (d) The reader's findings against the literature

- **1 (gap = spectral envelope): extends.** CorteXforge measures a gap and L asks for causes; no source attributes one by intervention.
- **2 (remedy depends on source dataset): neither confirmed nor contradicted**; qualifies A's and K's generic advice.
- **3 (unknowns land in their family): extends.** The open-set papers (F, FSOS-AMC) aim to reject unknowns. None asks where unrejected ones land.
- **4 (label is not SNR): confirmed qualitatively** (CSP Blog, 10a and 10b), **extended quantitatively** by the slope and class offsets.
- **5 (frame length caps QAM16/QAM64): consistent** with 2103.14977 and FuseAMC; nobody quantifies the cap, so it extends.
- **6 (architectures within a point): confirmed** by E, A, I and Sig53.
- **7 (epoch budget changes results): extends**; no survey treats budget or protocol as an open problem (cf. 2508.09996).
- **8 (shared errors; fusion pays only at low SNR): confirmed and extended** by FuseAMC (gain near the crossover, shared high-SNR confusions). No contradiction found.
- **9 (WBFM frames are bare carriers): confirmed as an observation, so not new** (CSP Blog 2020; FuseAMC's "low-modulation segments"; SpectrumFM's WBFM/AM-DSB overlap). The reader adds the measurement and the link to silent AM-DSB frames.
