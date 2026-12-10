# Idea 7 check: unseen modulations, routing against the likelihood, and fused "unknown" flags

Checked 2026-12-10. The check was sceptical: the idea was assumed to be already done until the search failed to show it.

**Verdict: partly done.**

What is published:
- **Where an unseen modulation lands, per held-out class.**
  - OSCAL (arXiv 2611.40870, Nov 2026) tabulates, for 14 held-out cases in nested RML22 splits, which known class absorbs the unseen frames.
    - Unseen 8PSK goes 98.8% to QPSK, per-class AUC 46.99.
    - With QPSK also held out, the same class goes to BPSK, AUC 89.63.
  - The project's own 24-class leave-one-out did the same on 2018.
  - Neither compares the routing with a likelihood rule.
- **How detectable each held-out modulation is, with standard scores.**
  - OSCAL scores MSP, max logit, energy and OpenMax on one backbone, one seed, 0–20 dB pooled.
  - PRISM-AMC (2611.06066, Appendix A) runs MC-dropout leave-one-class-out on over-the-air MIGOU: average AUROC 0.696, strongly class-dependent.
- **Deep ensembles for uncertainty in AMC** (Yang and Sahay, 2503.04142, IEEE IoT-J). Their "OOD" samples are adversarial perturbations, not unseen modulations.
- **Combining several OOD scores with a correction for their correlation.** Dadalto et al. (2406.16045, TMLR 2024) map each score to a p-value and combine them with Fisher's method. They state that "the p-values for the same input sample are not independent" and correct with Brown's scaled χ². The scores are several from one image network, not several networks, and the combination is not radio.
- **Ensembles and OOD in general ML.**
  - Abe et al. (2202.06985) find that ensemble diversity "does not meaningfully contribute" to OOD uncertainty, and that ensemble OOD performance is set by in-distribution performance.
  - Vyas et al. (1809.03576) build an OOD detector from an ensemble of leave-out classifiers.
  - COOkeD (2507.22576) ensembles heterogeneous classifiers.
- **Fusing two OOD detectors inside one RF network** (Aljarrah and Alsusa, 2611.25304): a GMM on the embeddings and one on the logits, with no analysis of their dependence.
- **Detectors with different inputs** detect unknown wireless standards almost perfectly (Shebert et al., 2302.03749). These classes differ far more than modulations do.
- **Likelihood background.**
  - The GLRT is biased on nested constellations (survey 2503.08091, attributed to Panagiotou et al.).
  - Asymptotics of likelihood classifiers and of independence-assuming fusion are worked out for the closed set (Ozdemir, Varshney, Su, Drozd, 1211.6631).
  - OOD detection is provably not learnable where the in-distribution and OOD supports overlap (Fang et al., 2210.14707). The 4-symbol 8PSK check is an instance of that.

Not found anywhere:
- the routing of an unseen modulation compared with the Bayes rule restricted to the known classes, frame by frame;
- a network's unknown-detection AUROC set against the exact Neyman–Pearson test from the same frame, per held-out class and Es/N0;
- the conditional correlation of different architectures' unknown flags, under known and under unknown inputs, in any RF work;
- decision-fusion rules (Chair–Varshney, Kam–Zhu–Gray) applied to unknown flags.

**A sanity calculation changes the plan** (my own quick Monte Carlo, not a literature result; details under Feasibility). It is symbol-level: ISI-free, uniform phase on a 64-point grid, AWGN, 1,000 frames per cell.

- **The proposed SNR range is mostly where the bound is saturated.** The planned "true SNR −4…+20 dB" is per-sample SNR in `modem.awgn`, which at 8 samples per symbol is **Es/N0 +5…+29 dB**.
  - Above Es/N0 = 15 dB the oracle AUROC for unseen 8PSK and 64QAM at 16 symbols is 0.999–1.000.
  - The informative range is roughly Es/N0 0–12 dB.
- **The likelihood restricted to the known classes does not send unseen 8PSK to QPSK at high SNR. It sends it to 16QAM.**
  - 16QAM's middle ring has eight points at unit radius, which match 8PSK far better than QPSK does.
  - Shares in my simulation: QPSK 46–55% at Es/N0 0–5 dB; 16QAM 67 / 92 / 100% at 10 / 15 / 20 dB.
  - With unit-power frames and unknown gain: 16QAM 76% at 10 dB and 100% at 20 dB.
  - Networks route 8PSK to QPSK (OSCAL, 98.8%) or within PSK (the project's 24-class run: 32PSK, 99.8%). The routing comparison therefore has a predicted, pre-registrable answer, and that answer is "no".
- **The proposed "likelihood novelty test" is not a bound.** −max_k log p(r|k) reaches only AUROC 0.68–0.75 for unseen 8PSK at Es/N0 10–20 dB, where the oracle is at 0.99–1.00. For 64QAM it tracks the oracle.

## The idea as submitted

**Idea 7: Unseen modulations: where they land, whether the frame allows flagging them, and whether three classifiers flag them better than one.**

**Question.**
- When a modulation no network was trained on arrives, does each network send it where the likelihood rule restricted to the known classes would?
- Can a likelihood novelty test flag it from the same 16 symbols when the network cannot?
- Are three networks' "unknown" flags conditionally independent given an unknown, or does the shared family sink make them miss the same frames?

**First experiment.**
- **Data.** Generator BPSK, QPSK, 8PSK, PAM4, 16QAM, 64QAM; 128 samples (16 symbols, RRC 0.35); random phase; AWGN at true SNR −4…+20 dB; known timing; no multipath. The claim is that this makes the likelihood exact.
- **Networks:**
  - ICRNNA `backbone(5)`, leaving one class out: 6 classes × 3 seeds = 18 runs;
  - LSTM2 and MCLDNN with 8PSK and 64QAM held out (pre-registered), 2 seeds each: 8 runs.
- **Likelihood** (genie SNR, phase on a 64-point grid):
  - routing = argmax over the known classes;
  - novelty = −max_k log p(r|k);
  - oracle = log p(r|held-out) − max_k log p(r|k).
- **Network scores.** Max softmax, max logit, energy and Mahalanobis.
  - Each flag is set at 5% false alarm on known validation frames.
  - Disagreement between the networks is a fourth flag.
- **Measured per held-out class and SNR:**
  - routing, and frame-by-frame agreement with the likelihood;
  - AUROC with bootstrap intervals, and P_D at 5% P_F;
  - flag correlation under known and under unknown inputs;
  - fused P_D for OR, majority, Chair–Varshney, Kam–Zhu–Gray and disagreement.
- **Decisions.** 2,000 unseen and 10,000 known frames per class, SNR and seed.
- **Check.** At 4 symbols, 1/8 of 8PSK frames cannot be flagged.
- **Second stage.** RML2016.10a with WBFM and GFSK held out.

## Searches run

**arXiv: 58 query strings** through the helper (all-fields search; unquoted terms are ANDed). An empty result is weak evidence, so the closest papers were opened, and checked in full text where the abstract did not settle the question.

Suggested phrases and their variants:
1. `"open-set" "modulation" likelihood unknown`: 2611.40870 (OSCAL) only
2. `"unknown modulation" detection`: nothing relevant (blind receivers, astronomy)
3. `"open set" "modulation classification"`: 2410.10265 (FSOS-AMC)
4. `"open-set" "modulation recognition"`: 2612.12921, 2312.13023, 2002.12037
5. `unseen modulation open set recognition`: OSCAL plus non-RF work
6. `"out-of-distribution" "modulation classification"`: 2605.03279, 2510.00316, 2506.06718, 2503.04142, 2411.02428
7. `"out-of-distribution" "modulation recognition"`: 0
8. `"out-of-distribution" "radio frequency" detection signal classification`: 2611.25304, 2601.18326
9. `"open-set" "radio frequency" "unknown" classes`: 2608.04881, 2603.24268, 2501.15391 (all RF fingerprinting or UAVs)
10. `likelihood modulation classification unknown modulation reject outlier`: 0
11. `"modulation classification" "goodness-of-fit"`: 1102.5593 (closed-set K–S classifier)
12. `"modulation classification" Dirichlet process nonparametric`: 0
13. `"modulation classification" mismatch "likelihood" deep learning comparison unknown`: 0
14. `"modulation classification" likelihood "deep learning" optimal benchmark`: 0
15. `"modulation classification" "maximum likelihood" neural network gap`: 0
16. `unknown signal detection ensemble disagreement`: 0
17. `"ensemble" "out-of-distribution" disagreement detection leave-out classifiers`: 0
18. `"leave-out classifiers" out-of-distribution`: 1809.03576
19. `ensemble disagreement out-of-distribution detection`: 2409.16797, 2607.23856, 2202.04414 and others, none RF
20. `"modulation classification" "maximum likelihood" "deep learning"`: 0
21. `"modulation classification" likelihood "neural network" optimal`: 0
22. `"multiple testing" out-of-distribution detection`: 2206.09522, 2403.10803
23. `combining out-of-distribution detectors meta-analysis`: 2406.16045
24. `fusion out-of-distribution detectors correlated`: 2610.09993 (wafer maps, not relevant)
25. `Bayes optimal out-of-distribution detection synthetic likelihood oracle`: 0
26. `"deep ensembles work" necessary`: 2202.06985
27. `out-of-distribution detectors fail same samples complementary`: 0
28. `"ensemble" "open set recognition" diversity correlated`: 0
29. `"novelty detection" modulation signals deep`: 0
30. `"anomaly detection" "modulation classification"`: 2505.06256, 2210.02899 (not relevant)
31. `rogue signal detection deep learning radio unknown transmitter`: 0
32. `"cooperative" "open-set" classification sensors`: 0
33. `open set wireless signal classification expert features`: 2302.03749
34. `censoring sensors decision fusion`: 1906.06408, 1809.08468, 1712.01531, 1506.01210 (none open-set)
35. `"distributed detection" "out-of-distribution"`: generic OOD papers only
36. `open-set classification multiple classifiers fusion unknown class`: 0
37. `breaking down out-of-distribution detection core quantities Bayes optimal`: 0
38. `provable guarantees understanding out-of-distribution detection`: 2112.00787, 2405.18635
39. `"is out-of-distribution detection learnable"`: 2210.14707, 2404.04865
40. `out-of-distribution detection near-OOD semantic similarity unseen class absorbed nearest class`: 0
41. `OpenMax modulation`: 2609.02007, 2112.02536 (RF fingerprinting)
42. `"unknown" "automatic modulation classification" rejection`: 0
43. `Mahalanobis "radio frequency" out-of-distribution`: 0
44. `"open-set" "RF fingerprinting" out-of-distribution detectors`: 2606.12718
45. `"nested" constellations "modulation classification"`: 0
46. `"modulation classification" "likelihood ratio test" unknown phase`: 0
47. `"modulation classification" "short observation" symbols likelihood`: 0
48. `modulation classification likelihood ratio`: 1211.6631, 1303.0775, 1409.8370, 2610.14208, 2008.04874 and others
49. `modulation classification deep learning likelihood comparison`: nothing relevant
50. `modulation classification hypothesis testing deep learning`: 2611.40779 (PhyCal; channel shift, not unknown classes)
51. `unknown waveform detection`: nothing relevant
52. `"leave-one-class-out" out-of-distribution`: 2603.13324 (EEG BCI), 2501.12204
53. `"held-out" modulation unknown classifier softmax`: 0
54. `zero-shot modulation recognition unseen`: nothing RF
55. `semantic shift covariate shift RF fingerprinting open-set`: 0
56. `ensemble diversity out-of-distribution detection architectures`: generic ML only
57. `heterogeneous ensemble out-of-distribution detection`: 2507.22576 (COOkeD)
58. `decision fusion unknown hypothesis open set distributed detection`: 0

**Abstracts opened:** 2612.12921, 2503.04142, 2611.06066, 2611.40870, 2611.25304, 2406.16045, 2206.09522, 1809.03576, 2008.04874, 1211.6631, 2302.03749, 2606.12718, 2110.00252, 2004.04892, 1909.06031, 2108.01656, 2205.09916, 2001.01395, 2603.13324, 2507.22576, 2202.06985, 2210.14707, 2409.16797.

**Full-text checks:**
- 2406.16045: Section 4.4, "Correcting for Correlated P-Values", Brown's method.
- 2503.04142: Section III-E, where the OOD samples are adversarial examples.
- 2611.40870: baselines, seed-42 split, Table 8.
- 2611.06066: Appendix A, Table XVIII, average AUROC 0.696.
- 1211.6631 and 2503.08091: the nested-constellation passages.

**Web search: 4 of the 5 allowed calls.**
1. Ensembles or multiple-classifier fusion for open-set modulation recognition. Nothing found. The closest is per-class isolation forests on one network's features (2110.00252).
2. Likelihood-based unknown-modulation detection benchmarked against deep open-set methods. Nothing found: in the open-set papers, likelihood methods appear only as closed-set background.
3. Deep-ensemble disagreement against MSP, energy and Mahalanobis under leave-one-class-out in RF. Nothing found.
4. Panagiotou et al. and the GLRT on nested constellations. Confirmed only through secondary sources (2503.08091, 1211.6631); the MILCOM 2000 original was not reached.

**Repository check.** `src/modem.py` was read to pin down what "true SNR" and "exact likelihood" mean on the generator; see Feasibility.

## Closest works

| arXiv / source | Title, authors, year | What it did | How the idea differs |
|---|---|---|---|
| 2611.40870 | *Teaching Pretrained Language Models to Abstain on Unseen Radio Signals via Complementary Candidate Lists* (OSCAL), R. Zhang, Z. Zhou, Y. Zhang, X. Li, Nov 2026 | Four nested open-set splits on RML22 (0–20 dB pooled, seed 42, 400 test frames per class and SNR). **Table 5: dominant absorber and per-class AUC for every unseen class.** 18 baselines include MSP, MLS, Energy and OpenMax on the same frozen-LM backbone. Concludes that "routing absorption follows modulation physics, yet only a true near-duplicate collapses score ranking" (checked in the earlier notes). | **The routing half is done empirically, for one model, one seed and pooled SNR.** There is no likelihood reference: "modulation physics" is argued, not computed. There is no bound on what the frame allows, no per-SNR detectability, and no multiple architectures or fusion. |
| 2611.06066 | *PRISM-AMC: Replay-Free Continual Learning for Automatic Modulation Classification*, U. Akram, M. Graham, H. Vikalo, Nov 2026 | Appendix A: MC-dropout epistemic uncertainty in leave-one-class-out runs on over-the-air MIGOU, 11 runs, AUROC per held-out class, average 0.696; "detection performance is strongly class-dependent" (checked). | One score and one model. There is no routing, no bound, and the SNR is not resolved. Being over the air, it has no exact likelihood to compare against. |
| 2503.04142 | *An Uncertainty Quantification Framework for Deep Learning-Based Automatic Modulation Classification*, H. Yang, R. Sahay, 2025 (IEEE IoT-J) | A deep ensemble of CNNs on RML2016.10a and 2018.01A; NLL, Brier score, ECE and KL; "OOD" means **adversarial perturbations** (Sec. III-E, checked). | It is an ensemble of one architecture, the OOD is adversarial rather than unseen modulations, and no flag correlation or fusion rule is studied. |
| 2611.25304 | *Conditional-Hierarchical Open-Set Deep Learning for Robust Radio Signals Intelligence*, M. Aljarrah, E. Alsusa, Nov 2026 | Fuses two OOD detectors, GMMs on the embeddings and on the logits of one network; USRP and AIR-T proof of concept. | Two detectors from one network, fused without modelling their dependence. Not modulations held out one at a time. |
| 2302.03749 | *Open Set Wireless Signal Classification: Augmenting Deep Learning with Expert Feature Classifiers*, S. Shebert, B. Kirk, R. M. Buehrer, 2023 | A hybrid of a deep network and expert-feature classifiers; detects unknown classes "at nearly 100% accuracy" (abstract). | Its classes are wireless standards, which are far apart. There is no likelihood and no correlation analysis. It does show that a detector on *different inputs* behaves differently. |
| 2108.01656 and 2110.00252 | *Open Set Wireless Standard Classification Using CNNs* (Shebert, Martone, Buehrer, 2021); *Open-set Classification of Common Waveforms Using a Deep Feed-forward Network and Binary Isolation Forest Models* (Fredieu, Martone, Buehrer, 2021) | A thresholded sigmoid detects 95.5% of unknown signals above 0 dB. Per-class isolation forests on a 32-dimensional dense layer reach 98% known/unknown accuracy. | Waveform and standard classes, not unseen modulations within a family. One model each. |
| 2312.13023 / 2410.10265 | CIR (Z. Zhang et al., 2023–24); FSOS-AMC (H. Zhang, F. Zhou, Q. Wu, C. Yuen, 2024–25) | Reconstruction and prototype open-set AMC. CIR notes that held-out radar waveforms are confused with their nearest known one. FSOS-AMC states that the unknowns' "specific classifications are not the primary focus" (checked in the earlier notes). | A method for each, with no routing study, likelihood or fusion. |
| 2606.12718 | *Out-of-Distribution (OOD) Detectors for Open-Set RF Fingerprinting*, S. Mondal, G. Sundaramoorthi, Jun 2026 | Post-hoc OOD detectors (including feature-shaping) in an information-theoretic frame on POWDER, **tuned without OOD data**. | Emitters, not modulations, and one network. Relevant here because the fusion rules of this idea need P_D under the unknown, which is exactly the OOD data that is not available. |
| 2406.16045 | *Combine and Conquer: A Meta-Analysis on Data Shift and Out-of-Distribution Detection*, E. Dadalto, F. Alberge, P. Duhamel, P. Piantanida, TMLR 2024 | Quantile-normalises many OOD scores into p-values and combines them with Fisher's method (and six other rules). **Corrects for the scores' correlation with Brown's scaled χ²** (Sec. 4.4, checked). ImageNet and CIFAR. | **The fusion half is done for one image network's several scores**, under H0 only. Not across architectures, not radio, and it measures neither the conditional correlation under the unknown nor Chair–Varshney or Kam–Zhu–Gray rules. Fisher–Brown is the baseline the idea should beat. |
| 2206.09522 | *Multiple Testing Framework for Out-of-Distribution Detection*, A. Magesh, V. V. Veeravalli, A. Roy, S. Jha, 2022–23 | Combines several statistics through conformal p-values with a guarantee on the in-distribution false alarm. | The same H0-only combination, for one model and on images. |
| 1809.03576 | *Out-of-Distribution Detection Using an Ensemble of Self Supervised Leave-out Classifiers*, A. Vyas et al., 2018 | Each ensemble member leaves out a random subset of classes as pseudo-OOD; the member outputs are combined into an OOD score. | The leave-out ensemble idea in general ML. One architecture, images, no conditional-correlation analysis. |
| 2202.06985 | *Deep Ensembles Work, But Are They Necessary?*, T. Abe, E. K. Buchanan, G. Pleiss, R. Zemel, J. Cunningham, 2022 | Ensemble diversity "does not meaningfully contribute" to OOD uncertainty; ensemble OOD performance is determined by in-distribution performance. | **A general-ML prediction for this idea's fusion question: expect little.** It is not radio, not leave-one-class-out, and has no decision-fusion rules. |
| 2507.22576 | *COOkeD: Ensemble-based OOD detection in the era of zero-shot CLIP*, G. Humblot-Renaux et al., 2025 | A heterogeneous ensemble (closed-set network, zero-shot CLIP, linear probe) improves OOD detection. | Its members differ in input representation, which is the opposite of three networks on the same IQ. It supports the "different inputs" branch. |
| 2210.14707 | *Is Out-of-Distribution Detection Learnable?*, Z. Fang et al., NeurIPS 2022 | PAC theory of OOD detection; impossibility theorems when in-distribution and OOD supports overlap. | General theory. The 8PSK frames that lie on a QPSK subset are a concrete, computable instance of the overlap case. |
| 1211.6631 | *Asymptotic Properties of Likelihood Based Linear Modulation Classification Systems*, O. Ozdemir, P. K. Varshney, W. Su, A. Drozd, 2012 | HLRT and ALRT asymptotics; soft decision fusion over sensors, including the rule that assumes independent sensor decisions. | Closed set. Decision-fusion theory, with no unknown hypothesis. |
| 2503.08091 (survey) | *Revolution of Wireless Signal Recognition for 6G*, 2025 | States that unknown classes "are often misclassified as one of the KKCs with high probability", and that the GLRT is biased on nested constellations (checked). | Background for "the likelihood routes the unknown somewhere"; nothing measured. |
| Project result (not literature) | `sink_class_24_partial_e60.json` | 24-class leave-one-out on 2018: 8PSK → 32PSK 99.8%, 64QAM → 256QAM 84.5%. | The network side of the routing question. Nobody has put the likelihood beside it. |

## What is done and what remains

**Done:**
- Unseen modulations are absorbed by a structurally near known class: OSCAL per class, the project per class over 24 classes, CIR incidentally.
- Detectability of held-out modulations is strongly class-dependent with standard scores (OSCAL, PRISM-AMC).
- Combining OOD scores with a correlation correction under H0 (Dadalto et al.; Magesh et al.).
- The general-ML finding that ensembles add little OOD ability beyond their in-distribution accuracy (Abe et al.).

**Open:**
1. **Routing against the Bayes rule restricted to the known classes**, frame by frame. The sanity calculation shows this is not a formality: the likelihood and the networks are predicted to disagree for 8PSK at high SNR (16QAM against QPSK).
2. **A per-class, per-Es/N0 ceiling on detectability from the same frame:** the oracle Neyman–Pearson AUROC beside each network score. That separates "the frame does not allow it" from "the network does not do it", which is the distinction OSCAL's "only a true near-duplicate collapses score ranking" asks for and does not quantify.
3. **Conditional correlation of unknown flags across architectures** under H0 and H1, and fusion rules applied to them, in RF. The only RF fusion of OOD detectors (2611.25304) is within one network and ignores dependence. The general-ML combinations are H0-calibrated p-value rules on one model's scores.

## Feasibility for this reader

**Data and compute.**
- The generator is the reader's own (`src/modem.py`); RML2016.10a is public.
- 26 short trainings of 5-class, 128-sample networks fit one Colab GPU. Earlier runs converged near 23k updates, so a few days of GPU in total.
- **The likelihood is cheap.**
  - Every frame needs all six class likelihoods once, shared across held-out classes and seeds.
  - At 13 SNRs × 6 classes × 12,000 frames ≈ 0.94 M frames, that is about 4 × 10^11 complex distance evaluations (64 phases × 16 symbols × up to 64 points × 6 classes per frame).
  - That takes minutes in PyTorch on the GPU, or hours in NumPy.
  - A gain grid multiplies this. A closed-form or coarse grid keeps it manageable.
- **The analysis is CPU work** and reuses `tools/binary_fusion.py`.

**The most likely ways the first experiment would mislead, most serious first.** Numbers marked "sim" come from my own symbol-level Monte Carlo: ISI-free matched-filter outputs, uniform phase averaged on 64 points, known amplitude unless stated, AWGN at Es/N0, 1,000 frames per cell, known frames split equally over the five known classes. The scripts are `/tmp/claude-0/s/208851607785/scratchpad/idea07/oracle_auc.py` and `oracle_norm.py`. They are a sanity calculation, not a result.

1. **The SNR range sits almost entirely where the bound is 1.**
   - `modem.awgn` sets per-sample SNR, with noise power = the frame's signal power / SNR. With a unit-energy RRC at 8 samples per symbol, Es/N0 = SNR + 9.03 dB, so "−4…+20 dB" is **Es/N0 +5…+29 dB**.
   - Sim, oracle AUROC at 16 symbols:

     | Es/N0 (dB) | unseen 8PSK | unseen 64QAM |
     |---|---|---|
     | 0 | 0.66 | 0.67 |
     | 5 | 0.85 | 0.83 |
     | 10 | 0.993 | 0.93 |
     | 15 | 1.000 | 0.999 |
     | 20 | 1.000 | 1.000 |

   - So 10 or more of the 13 planned SNR cells would read "network below a bound of 1.000", which says nothing about the frame.
   - **The transition is at Es/N0 ≈ 0–12 dB, i.e. per-sample −9…+3 dB.**
2. **The likelihood is not exact on `modem.py` frames, and the genie knows more than the network.**
   - **Edge effects.** `linear_digital` draws 36 symbols, shapes them with an 81-tap RRC (span 10, so ±5 symbols) and keeps samples 80–207. The first in-window symbol peaks at sample 0, so half its pulse is cut. About 26 symbols leak into the 128 samples, so matched-filter outputs at the frame edges carry ISI from symbols outside the frame.
   - **Noise depends on the frame.** `awgn` scales the noise to that frame's own measured power, which depends on which symbols were drawn (strongly so for 64QAM at 16 symbols).
   - **Frames are rescaled.** `generate` rescales every frame to unit power after the noise.
   - A "genie SNR, known amplitude" likelihood is therefore both mismatched at the edges and given side information the network never sees.
   - **Fix.** Make tail-biting frames for this experiment: circular convolution of 16 symbols over 128 samples. The 16 circular matched-filter outputs are then ISI-free and a sufficient statistic, and the noise at symbol spacing is white. Set the noise from nominal Es, not measured frame power. Keep the unit-power scaling but marginalise the gain in the likelihood.
   - Sim with unit-power frames and a 41-point gain grid: the oracle barely moves (8PSK 0.84 / 0.99 / 1.00 at 5 / 10 / 20 dB; 64QAM 0.83 / 0.92 at 5 / 10). Matching the network's information costs little here, but it must be matched for the comparison to mean anything.
3. **The routing reference predicts the opposite of the family sink for 8PSK, and a reader not expecting it would misread it.**
   - 16QAM at unit average power has a middle ring of eight points at radius exactly 1, at 18.4°, 71.6°, 108.4°, …. After a rotation, four of them coincide with 8PSK points and the other four lie within 8.1°. QPSK leaves half of an 8PSK frame's symbols 45° off.
   - Sim routing of unseen 8PSK under the restricted likelihood:

     | Es/N0 (dB) | known gain | unit-power frames, unknown gain |
     |---|---|---|
     | 0–5 | QPSK 46–55% | QPSK 53% at 5 |
     | 10 | 16QAM 67% | 16QAM 76% |
     | 15 | 16QAM 92% | not run |
     | 20 | 16QAM 100% | 16QAM 100% |

   - Unseen 64QAM goes to 16QAM (94% at 10 dB, known gain). That agrees with the family reading.
   - So "network routing ≠ likelihood routing" for 8PSK at high SNR is the expected outcome. It means the network routes on a feature such as the constant envelope, not on likelihood. Write the likelihood routing table down before training.
4. **"Novelty = −max_k log p(r|k)" is a weak test, not a bound.**
   - Sim: for unseen 8PSK at 16 symbols it reaches AUROC 0.68 / 0.71 / 0.75 at Es/N0 10 / 15 / 20 dB, against an oracle of 0.99–1.00. 8PSK frames fit 16QAM's middle ring well, so their best known-class likelihood is not low. For 64QAM it tracks the oracle (0.92 against 0.93 at 10 dB).
   - A network that beats this statistic is not thereby near optimal.
   - Report the oracle (alternative known) as the ceiling. If an alternative-agnostic reference is wanted, use a GLRT against a stated library of constellations, and say that it depends on the library.
5. **Chair–Varshney and Kam–Zhu–Gray need P_D under the unknown, which cannot be estimated before the unknown arrives.**
   - Fitted on the held-out class they are scored on, they are oracle-tuned. The project's own binary-fusion study already found Kam–Zhu–Gray worse than Chair–Varshney when estimated from 75 frames per hypothesis.
   - Either fit on one held-out class and score on the other (8PSK ↔ 64QAM), or restrict to rules calibrated on known data alone: OR, majority and Fisher–Brown at a fixed P_F. Fisher–Brown is the published H0-only baseline.
6. **Thresholds pooled over SNR fire on low-SNR known frames.** A 5% P_F set on validation pooled over Es/N0 mostly flags the noisiest known frames, which produces an SNR-dependent P_F and a spurious flag correlation (all three networks flag the same low-SNR frames). Set thresholds per Es/N0 (the generator knows it), and report the pooled version only as a secondary.
7. **The fusion branch is a priori unlikely to pay, and the plan should say so.**
   - The three architectures' errors already correlate at 0.76–0.82 on known classes (the vote study).
   - Abe et al. find that ensemble OOD ability tracks in-distribution accuracy.
   - A null result ("flags correlated under H1, fusion ≤ best single") is the likely outcome and is still reportable. It explains OSCAL's routing/detectability split in detection terms only if the per-class oracle shows the frame allowed detection.
8. **The 4-symbol check is right in kind but not in number.**
   - The fraction of 8PSK frames with all four symbols on one QPSK subset is 2 × (1/2)^4 = 1/8. Such a frame is a QPSK frame rotated 45°, which the uniform phase absorbs.
   - Those frames tie with known QPSK frames, though: the oracle ratio is exactly 1/8 for both. A test at 5% P_F can still flag the fraction P_F / π_QPSK of the tied group, where QPSK is π_QPSK = 1/5 of the known frames.
   - **The miss floor is therefore 1/8 × (1 − 0.05/0.2) ≈ 0.094**, not 0.125. Sim at Es/N0 20 dB, 4 symbols: miss 0.097.
   - At 16 symbols the event has probability 2^−15 ≈ 3 × 10^−5, so the check applies only to a 4-symbol crop.
9. **Selection.** The held-out classes were chosen knowing finding 3's sinks. Pre-register them, as the idea says, and add one far control class (PAM4 or BPSK) so that "detectable" has a reference.

**Second stage (RML2016.10a).** There is no likelihood there: analog classes, a non-linear channel, and labels that are not SNRs (finding 4). It can only repeat the network-side half (routing, AUROC, flag correlation). WBFM is a useful negative control, because its bare-carrier frames are AM-DSB frames (finding 9).

## Rewritten question

**On 16-symbol frames in AWGN with uniform phase, where the Neyman–Pearson test between a held-out modulation and the known set can be computed exactly, is a network's failure to flag the unseen modulation set by the frame or by the network? Specifically: does the network's AUROC fall short of the oracle's per class and Es/N0, and does it route by family where the likelihood routes by constellation geometry (unseen 8PSK predicted to go to QPSK below about 5 dB and to 16QAM's middle ring above about 10 dB)? And when three architectures each flag at a false-alarm rate set on known frames only, are their flags so correlated under the unknown that no fusion rule calibrated without the unknown (OR, majority, Fisher–Brown) beats the best single score?**

**First experiment (revised).**
- **Data.** Generator BPSK, QPSK, 8PSK, PAM4, 16QAM, 64QAM.
  - **Tail-biting** RRC frames: 16 symbols × 8 samples per symbol, β = 0.35.
  - Uniform phase, known timing, no multipath.
  - AWGN at **Es/N0 −2…+16 dB in 2 dB steps** (per-sample −11…+7 dB), noise from nominal Es, frames scaled to unit power.
- **Before any training** (CPU), write down:
  - the likelihood routing table;
  - the oracle AUROC and P_D at 5% P_F per held-out class and Es/N0, with the gain marginalised on the unit-power frames;
  - the 4-symbol miss floor (≈ 0.094 at 5% P_F for this class mix).
- **Networks.**
  - ICRNNA `backbone(5)`, leave one class out: 6 × 3 seeds = 18 runs.
  - LSTM2 and MCLDNN with 8PSK and 64QAM held out, plus one pre-registered far control (PAM4), 2 seeds each: 12 runs.
  - Every run checked against `best_epoch + patience ≤ ceiling`.
- **Scores.** MSP, max logit, energy, and Mahalanobis on the penultimate layer (class-conditional means, shared covariance). Thresholds at 5% P_F per Es/N0 on known validation frames.
- **Measured per held-out class and Es/N0:**
  - routing share and frame-level agreement with the likelihood;
  - AUROC (bootstrap) beside the oracle AUROC;
  - P_D at 5% P_F;
  - the correlation of flags, and of raw scores, across architectures under H0 and under H1;
  - fused P_D at 5% P_F for OR, majority and Fisher–Brown, all H0-calibrated. Chair–Varshney and Kam–Zhu–Gray only with parameters fitted on the *other* held-out class.
- **Decisions.** 2,000 unseen and 10,000 known frames per class, Es/N0 and seed. The bootstrap standard error of an AUROC near 0.8 is about 0.005.

**Why this is new given the search.**
- Nobody has put the restricted likelihood beside a network's routing of an unseen modulation, or the exact Neyman–Pearson AUROC beside its unknown score.
- Nobody has measured cross-architecture flag correlation under H1 in RF, or applied decision-fusion rules to unknown flags.
- The 8PSK → 16QAM prediction makes the routing comparison falsifiable rather than descriptive.

**What would make it a negative result worth keeping.**
- If the networks' AUROC reaches the oracle wherever the oracle is below 1, then the routing/detectability split in OSCAL is a property of the frames, not of the networks.
- If the networks sit far below an oracle of 1.000 at Es/N0 ≥ 10 dB for 8PSK, the failure is the network's. With correlated flags, it is shared by all three architectures, which is a detection-theory statement that more networks of the same kind cannot fix.

## Sources from the web searches

- [FSOS-AMC (arXiv 2410.10265)](https://arxiv.org/html/2410.10265v2)
- [Open-set Classification of Common Waveforms … Isolation Forest (arXiv 2110.00252)](https://arxiv.org/pdf/2110.00252)
- [Class Information Guided Reconstruction (arXiv 2312.13023)](https://arxiv.org/pdf/2312.13023)
- [INL/OSTI report on unknown waveform detection](https://www.osti.gov/servlets/purl/3024107) (not opened; snippet only, [UNVERIFIED])
- [SOAMC, Electronics 13(21):4196](https://www.mdpi.com/2079-9292/13/21/4196/xml)
- [Open Set Wireless Standard Classification Using CNNs (arXiv 2108.01656)](https://arxiv.org/pdf/2108.01656v1.pdf)
- [An Uncertainty Quantification Framework for DL-Based AMC (arXiv 2503.04142)](https://arxiv.org/html/2503.04142v2)
- [Conditional-Hierarchical Open-Set Deep Learning (arXiv 2611.25304)](https://arxiv.org/pdf/2611.25304)
- [Revolution of Wireless Signal Recognition for 6G (arXiv 2503.08091)](https://arxiv.org/pdf/2503.08091)
- [Asymptotic Properties of Likelihood Based Linear Modulation Classification Systems (arXiv 1211.6631)](https://arxiv.org/pdf/1211.6631)
- [Asynchronous Linear Modulation Classification with Multiple Sensors (arXiv 1409.8370)](https://arxiv.org/pdf/1409.8370v2.pdf)
- [Abdi et al. conference paper, ALRT/GLRT/HLRT](https://web.njit.edu/~abdi/conf%20papers%20before%202007/1137.pdf)
- [Likelihood Ratio Approaches to Automatic Modulation Classification (Xu, Su, Zhou)](https://www.academia.edu/9934895/Likelihood_Ratio_Approaches_to_Automatic_Modulation_Classification)
