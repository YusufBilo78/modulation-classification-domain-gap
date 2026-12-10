# Digest: open-set, zero-shot, few-shot and class-incremental AMC

Source notes: `../openset_fewshot_incremental.md` (second pass, 10 Dec 2026). Part (a) uses checked claims only.

## (a) Most important findings

1. **Unseen classes go to their nearest known class.** On four nested RML22 splits, 8PSK goes 98.8% to QPSK, then to BPSK once QPSK is removed; AM-DSB goes 99.9% to WBFM. With no QAM known, QAM16/QAM64 go to QPSK, 8PSK or PAM4, and in one split to CPFSK. (OSCAL, arXiv 2611.40870)
2. **Routing does not predict detectability.** 8PSK absorbed by QPSK has per-class AUC 46.99; the same class scores 89.63 once QPSK is held out. AM-DSB, 99.9% routed, keeps AUC 82.36. One seed, 4,400 test frames per unseen class. (arXiv 2611.40870)
3. **Uncertainty detects some held-out classes and not others.** MC-dropout leave-one-class-out on over-the-air MIGOU (RML2016.10a's eleven class names) averages AUROC 0.696. BPSK, PAM4, 8PSK and QAM64 score above 0.91; WBFM, GFSK, QAM16, AM-SSB and AM-DSB score 0.48-0.54. (PRISM-AMC, arXiv 2611.06066)
4. **Semantic closeness matters more than openness.** Hard splits built from semantically similar classes cost 5-6% AUROC on ImageNet; ten times more open classes cost about 0.6%. Open-set ability tracks closed-set accuracy. (Vaze et al., arXiv 2110.06207)
5. **Representations encode family before order.** A frozen probe gets the modulation family at 96.4% but the exact class at 45.4%, over 37 schemes where the classes in a family differ only by order. (RFShape, arXiv 2611.03947)
6. **Zero-shot fails where known classes overlap.** Compositional zero-shot exceeds 93%, but with QPSK-LFM held out, 88.8% of QPSK goes to 8PSK. (arXiv 2607.13463)
7. **Expert features detect unknowns well, on easier classes.** A deep plus expert-feature hybrid detects unknown wireless *standards* at nearly 100%. (arXiv 2302.03749)
8. **Enough symbols separate high-order QAM; C42 does not.** C42 fails beyond 16-QAM whatever the observation time. A one-class autoencoder on raw IQ reaches AUC ≥ 0.993 over 4- to 1024-QAM from 8 ms (2,000 symbols). (arXiv 2612.12921)
9. **Few-shot numbers on RML2016.10a are low.** IQFM's 99.67% one-shot is on its own 7-class testbed; on RML2016.10a it reaches 38.1% with 50 labels per class. DyCo-CL reaches 43.84% with one label per class and SNR. (arXiv 2506.06718; 2605.26600)
10. **Class-incremental protocols are not shared.** Replay-free gradient projection beats the strongest baseline by 18-26 points in four 11-class orders and reports per-class accuracy; on MIGOU, AM-DSB (52%) and WBFM (63%) are weak even under joint training. (arXiv 2611.06066)
11. **Domain shift and open-set interact.** Receiver shift can push unseen transmitters into high-confidence known regions. (arXiv 2607.02567, RF fingerprinting)
12. **Threshold rejection can be attacked.** After an attack, unknowns get confidence near 1. (arXiv 2405.05022)

## (b) Open problems

- **Semantic grounding versus rejection margin** "remains an open research problem". OSCAL authors (arXiv 2611.40870).
- **Near-duplicate collapse** is observed (OSCAL), but "near-duplicate" has no definition. The missing definition is inference.
- **Uncertainty alone is not enough;** it should be combined with a feature-space novelty measure. PRISM-AMC authors.
- **Unknowns are absorbed by known classes "with high probability".** Zhang et al., 6G survey (arXiv 2503.08091).
- **No shared AMC open-set benchmark,** and no same-family against other-family split. Inference: none found in 22 searches.
- **No full leave-one-out routing map** with a family map and a chance level. Inference.
- **Covariate versus semantic shift in AMC** is untested. Inference.
- **SNR-label confound and frame length** in open-set evaluation are uncontrolled. Inference.
- **Fusion of correlated unknown-detectors** has not been analysed with detection theory. Inference.

## (c) Ideas that fit the reader's situation

1. **Routing map plus detectability on RML2016.10a.** Eleven leave-one-out trainings. Report the routing distribution, same-family count against chance, and per-class AUROC for four post-hoc scores, with decision counts. Then remove whole families, as OSCAL does.
2. **Decision fusion for the known/unknown bit.** Use three architectures (or network plus cumulant detector) as local detectors at a fixed false-alarm rate. Measure decision correlation under H0 and H1, then compare Chair-Varshney and Kam-Zhu-Gray using the existing code. Note that C42 alone cannot separate high-order QAM.
3. **SNR-label confound.** Hold out QAM64 and compute AUROC at the same label and at matched measured SNR.
4. **Detectability against frame length.** Four-class box with QAM64 held out, at 128/64/32 samples and 14 seeds.
5. **New modulation or new channel?** Two AUROCs: domain-shifted known classes against known, and a new class against known. Run each with and without the augmentation that closes the 2016 gap.

## (d) Relation to the reader's findings

- **3: confirmed in direction, extended.** Same-family absorption appears in OSCAL (8PSK → QPSK/BPSK), in compositional zero-shot (QPSK → 8PSK) and in radar waveforms (CIR, T1/T3). Two extensions: what happens when the whole family is removed, and routing set against detectability. AM-DSB → WBFM is same-family only under an "analog" family. No full leave-one-out counterpart with a chance level exists.
- **5: extended.** QAM order becomes separable one-class with enough symbols (arXiv 2612.12921).
- **8: extended.** There is a sequential fusion of two GMM unknown-detectors (arXiv 2611.25304), and CNN plus cumulant fusion gains 3.2 points on RML2016.10a (arXiv 2611.05937). Nobody fuses correlated unknown decisions.
- **9: consistent.** AM-DSB/WBFM is OSCAL's u5 destination pair, and both are among the weakest classes on over-the-air MIGOU. The mechanism is untested.
- **1, 2: extended only for RF fingerprinting** (arXiv 2607.02567).
- **4: not addressed.** OSCAL pools labels 0-20 dB.
- **6: inference.** Vaze et al. predict near-tied open-set results for closed-set ties; untested.
- **7: no counterpart.**
