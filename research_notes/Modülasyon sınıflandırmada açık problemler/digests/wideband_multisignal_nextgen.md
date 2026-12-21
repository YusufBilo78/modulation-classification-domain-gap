# Digest: wideband detection, mixtures, multi-antenna, 5G/6G, applications

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the project's finding 5 as frame length or symbol count setting the high-SNR QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700 training frames per (class, label) and 1.39% at 5,600, at the same 128 samples. More frames also brought 8× the gradient updates, and the two are not yet separated. The 64- and 32-sample counts were measured at 700 training frames per cell; whether shorter frames would also fall with more data is untested. The notes below are left as written.*

Second-pass checked, 10 December 2026; part (a) uses confirmed claims only.

## (a) Most important findings

1. **The synthetic-to-real gap, measured.** A RadioML2018-trained CNN scores 61.4% in-domain and 23.2% zero-shot over the air on the same 24 classes, yet "still correctly recognizes a limited number of modulation families" (CorteXforge, arXiv 2610.26999, 2026).
2. **Interference is a domain variable.** On 250,000 real transmissions, an SVM trained without interference scores 39.8 / 70.1 / 80.7 / 94.1% at SIR 5 / 10 / 15 / 20 dB (BPSK interferer); trained with it, above 95%, residual errors 16-QAM against 64-QAM (arXiv 1809.06176, DySPAN 2018).
3. **Separators fail the same way.** One trained for another interference often leaves the signal worse than no processing; one trained on all pairs matches the best specialist on unseen interference (arXiv 2611.17950, 2026).
4. **Voting across antennas barely helps.** Voting and weight averaging "do not exhibit significant improvement" over one antenna at four times the cost; one CNN on all antennas' IQ gains about 6 dB, 0.7297 → 0.8707 from 2 to 16 antennas. No spatial correlation is modelled (MAMR-IQ, arXiv 2605.00849, 2026).
5. **Joint detection and recognition works on synthetic scenes.** HIFI-YOLO reaches mAP50:95 of 68.9% on 14 classes with 3–5 overlapping signals (arXiv 2511.23258). ZoomSpec reports 78.1 mAP on the real-world SpaceNet data (arXiv 2604.13568).
6. **Counting signals is easy; fine labels are not.** RF-GPT, scored zero unless the signal count is right, reaches 82.4 / 74.2 / 47.8% on Easy / Medium / Hard; count and order errors are at most 5%, class confusion dominates (arXiv 2602.14833, 2026).
7. **The front end matters.** STFT window size costs 10–30% when it is 4–8 times off the optimum, and overlap makes a 10-point gap (arXiv 2408.06545). A higher spectrogram resolution adds 8–10 points (RF-GPT).
8. **Lab over-the-air declines.** 93.48% on the test split, about 86% recorded, about 80% live, with persistent 16/64-QAM confusion (arXiv 2511.21040). Curriculum fine-tuning keeps 91.8–93.7%, but the main error is QPSK called 4-QAM, one constellation under two labels (arXiv 2609.07726, IDAP 2026).
9. **Multi-task estimation is small-scale.** Modulation plus SINR, five seeds: +14.86 / +8.61 points and −1.60 / −1.61 dB SINR error on simulated targets (arXiv 2608.28865).
10. **Foundation models reach 5G NR grids.** Linear probes classify PUSCH modulation at 0.85 from 16 labels per class and 0.94 from 10,000 (LWM-TF, arXiv 2610.21013, IEEE JSTSP).
11. **Datasets scale up but stay synthetic.** CSRD2025: 100 modulation types, over 25M frames, SISO/MISO/MIMO (arXiv 2508.19552). TorchSig 2.0 unifies narrowband and wideband data (GRCon 2025).
12. **Deployment is in spectrum sensing.** DeepSig's NTIA grant (January 2025) builds OmniSIG sensing into Open RAN radios (vendor source).

## (b) Open problems

- **The synthetic-to-OTA gap.** Most AMC results are synthetic or cabled (Safak et al., 2609.07726); CorteXforge measures it (2610.26999); nobody attributes it by intervention (*inference*).
- **Interference coverage in training.** Modulated interference is "arguably the most challenging" impairment (de Vrieze et al., 1809.06176). A SIR × interferer-order sweep for modern networks is missing (*inference*).
- **Evaluation standards for RF drone detection** (RFUAV, 2503.09033). Controller-only false confirmation should be reported separately (2609.25294).
- **Cross-scenario mismatch for satellite receivers** (Düe et al., 2611.37286).
- **Correlation-aware fusion across antennas** is untested (*inference*, from MAMR-IQ).
- **A joint detection-classification metric with decision counts per point** (*inference*; RF-GPT's count-matching score is partial).
- **One model for modulation, symbol rate, CFO, SNR and bandwidth, with checked SNR targets** (*inference*).
- **256-QAM and above** (*inference*). Realistic multi-emitter benchmarks are called for by a 2026 review whose wording is unverified.

## (c) Research ideas that fit the reader

1. **Fusion across antennas with controlled correlation.** M = 4, ρ ∈ {0, 0.5, 0.9}, QAM16/QAM64: majority vote, Chair–Varshney, Kam–Zhu–Gray and IQ stacking, error against ρ with decision counts. ρ = 0 isolates the shared-symbol dependence MAMR-IQ hints at.
2. **SIR sweep, trained with and without the interferer.** Four interferer orders × 7 SIRs × 3 seeds on the four-class box at measured SNR; confusion matrices test for a "sink".
3. **The symbol-count law for 16/64/256-QAM.** Frames of 16–512 symbols, built in the independent generator or from the 1,000-symbol MATLAB set (arXiv 2510.19985).
4. **SNR heads against measured SNR.** Train on label SNR and on measured SNR, then score MAE on a generator with known SNR.
5. **A minimal wideband box.** 2–3 RML signals per 1024-sample capture (cf. CRML23, arXiv 2405.00736); detection, false alarms, classification and a joint score with counts, at three STFT overlaps.

## (d) The reader's findings against the literature

- **Finding 1: confirmed in kind, extended.** Large synthetic-to-real gaps (2610.26999, 2511.21040); interference type acts as a domain (1809.06176, 2611.17950); no paper names a mechanism.
- **Finding 2: extended.** STFT and resolution choices move accuracy by 8–30 points (2408.06545, 2602.14833).
- **Finding 3: extended.** Families survive the OTA shift (2610.26999); errors fall between near-identical variants (2602.14833); duplicate labels set a floor (2609.07726).
- **Finding 4: extended.** SINR heads train on self-simulated targets (2608.28865); none checks public labels (*inference*).
- **Finding 5: consistent.** Residual 16/64-QAM confusion (1809.06176, 2511.21040); no symbol-count law for high orders found.
- **Finding 6: no evidence either way** (the first pass's support was withdrawn).
- **Finding 8: extended.** Antenna voting and averaging barely beat one antenna (2605.00849).
- **Finding 9: not addressed.**
- **Contradictions:** none confirmed. A Frontiers 2025 paper's 92.30% on RadioML2016.10a has unverified SNR and class subset; check it before comparing with findings 6 and 9.
