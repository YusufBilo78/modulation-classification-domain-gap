# Digest: robustness, adversarial attacks, low SNR, short frames

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the project's finding 5 as frame length or symbol count setting the high-SNR QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700 training frames per (class, label) and 1.39% at 5,600, at the same 128 samples. More frames also brought 8× the gradient updates, and the two are not yet separated. The 64- and 32-sample counts were measured at 700 training frames per cell; whether shorter frames would also fall with more data is untested. The notes below are left as written.*

Source notes: `../robustness_adversarial_lowsnr.md` (second pass, 10 Dec 2026). Part (a) uses only claims checked against the source.

## (a) Most important findings

1. **Tiny perturbations break RML2016 classifiers, far more than noise does.** On RML2016.10a, a universal perturbation at PSR −10 dB halves VT-CNN2's accuracy. A white-box perturbation as strong as the noise causes 100% misclassification. Equal-power Gaussian jamming is much weaker. (arXiv 1808.07713)
2. **It works over the air and barely affects decoding.** An over-the-air perturbation 14 dB below the signal fools the classifier, while Gaussian noise of the same magnitude does not. A channel-aware perturbation fools only the receiver whose channel it was designed for. (arXiv 2202.11197; 2005.05321)
3. **Adversarial training does not generalise to unseen attacks.** A flow-matching denoiser beats PGD adversarial training by at least 20.58% (relative) in robust accuracy and 39.72% on unseen attacks, at a twelfth of the training cost; tested only on RML2018 at 10 dB, ℓ∞ ε = 0.1–0.2. (arXiv 2610.35084; 2501.01620)
4. **Minimum-power attacks defeat adversarial training.** On RML2018 at 10 dB, Golden Ratio Search drops LResNet to 24.07%, and adversarially trained MCNet to 27.7–36.0%. (arXiv 2409.11454)
5. **Certification must respect RF structure.** Clean spectra are localised and FGSM/PGD perturbations spread in frequency; training on filtered signals gives about 20% higher accuracy under attack, and filtered smoothing keeps a certified radius. (MILCOM 2024, arXiv 2410.06339; 2005.05321)
6. **The ML classifier's error vanishes with the number of symbols, at any SNR.** This holds for amplitude-phase modulations with known parameters; the paper also analyses fusion of likelihood classifiers across sensors. (arXiv 1211.6631)
7. **Accuracy falls with frame length.** On RML2018, degradation starts at 256 samples and is clear at 128. A diffusion-pretrained model scores 45.83% at 64 samples and 90.10% at 512. Variable-length training beats chunk-and-average by up to 15%. (arXiv 2301.11773; 2508.01719; 2106.10543)
8. **SNR-conditioned gains use the label as an oracle.** On RML2016.10a, BR-FiLM lifts MCLDNN from 61.79% to 67.74%, and from 37.12% to 46.44% at ≤ 0 dB, using the true SNR label as an oracle. (MILCOM 2026, arXiv 2608.18395)
9. **A detector with different inputs fuses usefully.** On RML2016.10a, a CNN plus a cumulant classifier reaches 55.8%, 3.2 points above the CNN alone. Their accuracy curves cross near 0 dB. At +18 dB the remaining errors are QAM16/QAM64 and WBFM/AM-DSB. (arXiv 2611.05937)

## (b) Open problems

- **Defences that survive unseen attacks and domain shift together.** Bamdad, Owfi, Afghah (2501.01620, 2511.01172); Liu et al. (2610.35084).
- **Certification fitted to RF.** Kim et al. (2005.05321); Zhang, Zhong, Tandon, Krunz (2410.06339).
- **Mixed signals are far from the bound.** Xu & Lin (2205.09916). The distance from the bound for single signals on RadioML's own channel is unmeasured (inference).
- **Long and variable lengths are seldom validated.** MAMCA authors (2405.11263).
- **Budgets come in incomparable units.** ℓ∞ ε in 2024–2026 papers, PSR/PNR in dB earlier (inference).
- **SNR is undefined or used as an oracle.** Gains are averaged over bands at chance (inference, from the reader's Finding 4 and BR-FiLM).
- **No shared impairment and interference benchmark** (inference).
- **Smoothing votes are correlated decisions,** untreated by fusion theory (inference).
- **Extraordinary low-SNR claims are unreproduced:** RF-DDPM's 67% at −20 dB could not be located (inference).

## (c) Ideas that fit the reader's situation

1. **A Bayes bound for the four-class box.** A Monte-Carlo ML/ALRT classifier at 4/8/16 symbols and measured per-class SNR, with known and unknown phase/amplitude, against the 2,421 / 6,443 / 10,431-error tables. CPU only.
2. **Randomized smoothing as correlated decision fusion.** Measure the error correlation among the noisy-copy decisions. Compare Cohen's majority vote with a Kam–Zhu–Gray rule on certified radius and accuracy.
3. **Adversarial budget in measured noise units.** Find the PGD power that halves ICRNNA's accuracy on RML2016.10a, in dB relative to the measured per-class noise. Compare with Sadeghi & Larsson's −10 dB and with equal-power Gaussian noise.
4. **Label against measured SNR as conditioning.** Add a FiLM block to ICRNNA conditioned on the label, then on a measured SNR. A drop with the measured SNR would show that part of the label-conditioned gain is a class cue.
5. **Receiver diversity against attack.** K simulated fading receivers, a perturbation designed for one channel, and fusion of the K decisions (Chair–Varshney against a correlated-decision rule).

## (d) Relation to the reader's findings

- **1: extended (inference).** In-band attacks target the envelope that whitening normalises, and FRS shows spectral filtering defends; whitening as a defence is untested.
- **2: connected.** The noise augmentation that closes the 2016 gap is the training step of randomized smoothing (2005.05321).
- **4: extended.** No paper measures per-class SNR. BR-FiLM feeds the RML2016 label to the network as if it were the true SNR.
- **5: confirmed in shape and grounded in theory.** Length sweeps degrade below about 256 samples, the high-SNR residual on RML2016 is the QAM pair (2611.05937), and theory makes symbol count the resource (1211.6631). Nobody isolates QAM16/QAM64 at fixed true SNR.
- **6: confirmed.** An independent MCLDNN on RML2016.10a scores 61.79%, against the reader's 61.41%.
- **8: extended.** A different-input detector fuses for 3.2 points (from a weaker CNN), against 0.67 for three similar networks.
- **9: corroborated.** WBFM/AM-DSB is a residual pair at +18 dB in an independent study; ML-posterior labels (arXiv 2211.00748) can flag Bayes-incorrect frames.
- **3 and 7:** no counterpart in this literature.
