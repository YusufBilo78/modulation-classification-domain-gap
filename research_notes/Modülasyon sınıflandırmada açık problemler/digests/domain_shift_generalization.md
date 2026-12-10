# Digest: distribution shift and generalization in AMC

Source notes: `../domain_shift_generalization.md` (second pass, 9 Dec 2026). Part (a) uses only claims checked against the source.

## (a) Most important findings

1. **I/Q networks collapse on a sister generator; cyclic cumulants do not.** A capsule network trained on CSPB.ML.2018 scores 97.5% there and 23.7% on CSPB.ML.2022. Fed cyclic cumulants, it scores 92.3% and 93.1%. The datasets differ in CFO (disjoint ranges) and partly in symbol rate. (MILCOM 2022, arXiv 2211.00232; arXiv 2503.19952)
2. **RadioML 2018 does not transfer to an independent generator.** ResNet and CNN trained on RadioML 2018.01A score about 20% on CSPB.ML.2018 at every SNR; the reverse reaches 50-60%. The two define SNR differently (total vs in-band), about 8 dB apart. (IEEE CCNC 2022, arXiv 2307.02450)
3. **Nor to real hardware.** A CNN at 61.4% on RadioML2018 scores 23.2% on ModForge, a 24-class over-the-air set; synthetic pretraining still helps fine-tuning. (arXiv 2610.26999)
4. **Generic adaptation is weak on a real target.** From simulation to two USRPs, DANN equals no adaptation (56.6 vs 55.9% at 14 dB) while STAR reaches 91.7% and JAN 80.2%. At 2-10 dB nothing helps. (arXiv 2510.00589)
5. **Spectral whitening closes a channel gap on a neighbouring task.** For 802.11 identification on a held-out real session it gives +26 points and costs 6 in-distribution. Models tied in-distribution (81.5 vs 81.6%) split 22.0 vs 73.6% out of it. (WhiteNet, arXiv 2608.06581)
6. **Power normalisation matters across datasets.** Under unit total-power normalisation the QAM orders fail to generalize. A variant normalised to signal power, with its own layers, raises 77.1% to 88.3%. (arXiv 2308.06886; arXiv 2503.19952)
7. **A channel-only shift is already severe.** From RML22-AWGN to full RML22, source-only accuracy is 23.9% and UDA reaches 42.1%. "A richer representation does not necessarily lead to better cross-domain generalization." Its RML2025 Series is in RML2016.10a format (11 classes, 128 samples, seven channel conditions). (DKDNet, arXiv 2607.08031)
8. **Transfer works when the generator fits the target.** O'Shea et al.: 94% synthetic, about 87% over the air, 95.6% trained on OTA data (JSTSP 2018, arXiv 1712.04578). Scholl: up to 95% on real HF signals from synthetic training only (arXiv 2206.12967).
9. **Not all shifts are equal.** Transfer across frequency offset is about symmetric; SNR changes are harder, and transferring from harder to easier domains works better. (arXiv 2210.01158)
10. **Hardware hurts at low SNR, and retraining does not travel.** A simulation-trained model matches simulation at 14-20 dB over the air and degrades at 8 dB (quantisation, IQ imbalance). Retraining on one capture does not guarantee other radios. (arXiv 2106.10543)

## (b) Open problems

- **No shared benchmark.** DKDNet calls RadioML insufficient for cross-domain evaluation, and CorteXforge built its own set. "None exists" is inference.
- **A sim-to-real gap remains after frequency-offset and SNR augmentation.** Trudeau et al., PIMRC 2025.
- **Adversarial adaptation fails under severe or real shift.** Shahriar (arXiv 2508.06829); Ali, Li, Zhang (arXiv 2510.00589).
- **Which representation is robust is unsettled.** DKDNet; Snoap et al.
- **Synthetic validation does not validate deployment.** Scholl. Models do not move between radios: de Vrieze et al. (DySPAN 2018); Hanna et al.
- **In-distribution accuracy does not predict out-of-distribution accuracy.** WhiteNet; for AMC architectures, inference.
- **Inference only:** spectral envelope as an isolated cause and whitening for AMC (not found in either pass); SNR-definition mismatch as a confound; test-time adaptation beyond SNR shift; error correlation between detectors under shift.

## (c) Ideas that fit the reader's situation

1. **Attribution on CSPB.** Train on CSPB.ML.2018R2, test on 2022R2 with raw input, CFO removal, whitening, resampling, and CFO removal plus whitening. This decomposes a published 74-point gap with public data and no radio.
2. **A 2016-format cross-generator matrix.** RML2016.10a, RML22, the RML2025 Series and the reader's generator, five shared classes, decision counts per cell. No RadioML 2018 needed.
3. **Decision fusion under shift.** Use a raw-input network, a whitened-input network and a cumulant SVM as local detectors. Measure error correlation in-domain and across domains, then apply Chair-Varshney and Kam-Zhu-Gray estimated on the source only. PhyCal (arXiv 2611.40779) can re-estimate reliabilities from unlabelled target data.
4. **Whitening's cost: estimation noise or cue removal?** Measure per-class recall change on 11-class RML2016.10a with 33-bin smoothing, to test the reader's account against WhiteNet's.
5. **The SNR axis.** Measure true SNR in RML22 and compare accuracy at matched label against matched measured SNR.

## (d) Relation to the reader's findings

- **1: confirmed and extended.** I/Q collapse is reported three times (CSPB, RadioML to CSPB, ModForge). Isolating the spectral envelope, and whitening for AMC, were not found: apparently new.
- **2: sharpened.** WhiteNet also pays about 6 points but attributes the cost to cue removal, which competes with the reader's estimation-noise account.
- **3:** only an unverified family-level OTA result supports it.
- **4: partial counterpart.** Snoap's 8 dB definitional offset; arXiv 2510.00589 labels OTA SNR by its noise setting. Nobody measures true SNR per class.
- **5: compatible.** The QAM orders carry the residual OTA errors in an OFDM study and fail under total-power normalisation.
- **6: challenged in scope.** In-distribution ties can hide large out-of-distribution differences; the five-model tie is untested across domains.
- **8: extended.** FuseAMC (arXiv 2611.05937): a CNN and a cumulant classifier are complementary by SNR, and fusion gains 3.2 points.
- **7 and 9:** no confirmed counterpart.
