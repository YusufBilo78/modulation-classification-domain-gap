# Digest: ideas from neighbouring ML fields not yet applied to AMC

Second pass, 2026-12-10. Confirmed claims only; evidence in `../cross_field_ideas.md`.

## (a) Most important findings

1. **Agreement can stand in for labels.** Accuracy-on-the-line holds across architectures, hyperparameters and training length, but not on Camelyon17-WILDS (2107.04649). When it holds, ID-vs-OOD *agreement* lies on the same line, so OOD accuracy can be predicted from unlabelled data. This appears to hold only for neural networks (2206.13089, NeurIPS 2022).
2. **Spurious correlation breaks the prediction.** Agreement-based estimates "would systematically overestimate" OOD accuracy (2305.02995, ICML 2023).
3. **The RF analogue needs labels.** LEEP/LogME predict post-transfer AMC accuracy but need a labelled target set (2206.08329). RF transfer depends on source–target similarity (2210.01158).
4. **AMC networks use spurious cues.** Adversarial analysis shows they "do not base their decisions on signal statistics that are important for the Bayes-optimal" recogniser (2103.14977). Maximum-likelihood posteriors used as training labels improve accuracy and robustness (2211.00748).
5. **TTA in RF is thin.**
   - zDNA adapts BatchNorm statistics and affine parameters with an entropy loss, tested on RadioML 2018.01A under changing SNR (NSF PAR record; venue unknown).
   - RFF-TTA does this for RF fingerprinting (AAAI-26).
6. **Conformal calibration under channel shift now exists in AMC.** PhyCal reaches 0.84 pp coverage MAE, against 2.79 pp for the best unlabelled baseline and 0.93 pp with 1,024 labelled target frames. Weighted conformal prediction (CP) loses effective sample size under steep SNR drops, from 1,024 to ~81 (2611.40779, 30 Nov 2026).
7. **Bayes-error estimation is mature outside RF.**
   - Soft-label estimator (2202.00395, ICLR 2023).
   - Exact BER of flow models (2106.03357).
   - Seven estimators on six datasets (2108.13034).
   - None has been applied to an AMC dataset.
8. **Networks share errors in vision too.** CNNs are "remarkably consistent with one another" irrespective of architecture (2006.16736, NeurIPS 2020). Error consistency needs bootstrap intervals, and many reported model differences are insignificant (2507.06645). CKA can be manipulated without changing what the network does (2210.16156).
9. **CNN plus cumulants: a fusion data point.** FuseAMC reaches 55.8% on RadioML 2016.10a, 3.2 points over its CNN. At +18 dB its residual errors are still QAM16/QAM64 and WBFM/AM-DSB (2611.05937, AIAHPC 2026).
10. **Equivariant AMC exists, untested across domains.**
    - SurReal, equivariant to scaling and rotation, runs on RadioML 2016 with 20K parameters. It beats a 2.8M-parameter CNN at positive SNR and loses at −15…−5 dB (1910.11334).
    - A Doppler-invariant CNN holds its accuracy under unseen Doppler without augmentation (2511.14640).
 11. **IQ foundation models transfer weakly to RML2016a.** IQFM scores 50.00% against 49.30% supervised, with 500 samples per class and LoRA (2506.06718). No general time-series foundation model (Chronos, MOMENT) has been tried on IQ.

## (b) Open problems

- **Label-free prediction of cross-domain AMC accuracy.** Inference; only labelled RF prediction exists (Wong et al.).
- **Adapting wireless foundation models out of distribution "without overwriting" pretraining.** RFPrompt authors (2605.03279).
- **AMC confidence "often become[s] unreliable" under channel change.** PhyCal authors. Confidence-based deferral "cannot defer around confidently wrong predictions": Lehmann et al. (2608.16614, geospatial).
- **Shortcut mitigation does not generalise.** "Hardness of designing general methods": Tsoy & Konstantinov (2510.26560). Mitigation assumptions "incomplete": Le et al. (2504.15664).
- **TTA under generator-to-dataset shift; the Bayes error of RadioML; neural ratio estimation as a reference detector.** Inference.
- **Equivariant networks across domains; time-series foundation models on IQ.** Inference.

## (c) Research ideas that fit

1. **Agreement-on-the-line on both domain pairs.** Use 30–60 checkpoints (architectures × seeds × epochs). Fit probit lines and predict generator-domain accuracy without labels. Liang et al. predict an overestimate where a spurious cue exists. The 2018 pair has the envelope cue and the 2016 pair does not, so either outcome is informative.
2. **BatchNorm-statistics TTA against whitening.** Recompute BN statistics on unlabelled generator frames, then add TENT entropy minimisation; compare with 0.805 / 0.989 over 5 seeds.
3. **Monte-Carlo Bayes error for QAM16 vs QAM64.** Run at 4/8/16 symbols, beside the 10,431 / 6,443 / 2,421 errors. This shows whether the four-class box is at its floor.
4. **A neural ratio estimator trained on the generator, as a reference detector.** Its calibrated log-ratios become local decisions for Chair–Varshney vs Kam–Zhu–Gray fusion, which is decision fusion.
5. **Error consistency with confidence intervals, by SNR.** Compare ICRNNA, LSTM2, MCLDNN and a cumulant classifier, and test whether the cumulant detector's errors decorrelate on the two ceiling pairs. FuseAMC suggests they do not.

## (d) The reader's findings against the literature

- **Finding 1 — extended.** Maroto et al. independently report that AMC networks rely on spurious cues. Liang et al. imply that agreement-based prediction will overestimate where such a cue exists. The DomainBed lesson that "carefully implemented ERM" is state of the art (2007.01434) is contradicted on the 2018 pair. That last point is inference.
- **Finding 2 — consistent.** Transfer depends on domain similarity (2210.01158). Invariance-by-construction offers an untested alternative to augmentation (2511.14640, SurReal).
- **Finding 4 — extended.** PhyCal calibrates without ground-truth SNR, implicitly acknowledging unreliable SNR information.
- **Findings 5 and 9 — consistent in words.** FuseAMC's +18 dB residual errors are the same two pairs. No Bayes-error estimate exists to quantify them.
- **Finding 6 — not contradicted.** FuseAMC (55.8%) and IQFM (50.00%) score lower than 61–62%, but under different protocols.
- **Finding 8 — confirmed in another domain and extended.** Architecture-independent error consistency (Geirhos et al.); intervals required (Klein et al.); diversity as a bias–variance–diversity trade-off (2301.03962).
- **Findings 3 and 7 —** not addressed.
