# Digest: architectures, SOTA claims on RadioML, saturation and lightweight AMC (second pass, 10 December 2026)

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the project's finding 5 as frame length or symbol count setting the high-SNR QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700 training frames per (class, label) and 1.39% at 5,600, at the same 128 samples. More frames also brought 8× the gradient updates, and the two are not yet separated. The 64- and 32-sample counts were measured at 700 training frames per cell; whether shorter frames would also fall with more data is untested. The notes below are left as written.*

Source: `../architectures_sota_efficiency.md`; (a) uses confirmed claims only.

## (a) Most important findings

1. **Claims cluster tightly.** Confirmed overall accuracies on RML2016.10a run from 60.4% (PET-CGDNN, 2110.04980) to 66.1% (MCANet 2510.18336; GAMC 2604.10317), e.g. TLDNN 62.83 (2401.01056), STF-GCN 64.35 (2504.08504).
2. **Size barely matters.** ULCNN reaches 62.47% with 9,751 parameters (2208.04659), ALWNN 62.14% with 9.9k (2503.18375); MCLDNN gets about 62% with 406k.
3. **The same baseline moves 2-3 points between papers.** MCLDNN on 2016.10a: 59.82-62.08 across nine papers; on 2018.01A 60.76-63.18; LSTM2 on 2018.01A 62.52 (2401.01056) and 65.49 (2110.04980); PET-CGDNN on 2016.10b 63.82 (own) and 60.84 re-run (2605.25099). This spread is as large as most claimed gains.
4. **Independent one-protocol re-runs agree.** Jafarigol et al. (2502.05315): nine models at 0.470-0.598. Zhang et al. (2207.09647): 14 models, best 92.05% at 10 dB on 2016.10a. CSPMNet (2605.25099, IEEE WCL 2026): nine of ten within 60.24-63.26% on 2016.10B, one seed.
5. **A third party reproduced ICRNNA** at 60.24% on 2016.10B with 0.795M parameters (2605.25099). It is the only third-party reproduction found, trained at a fixed 50-epoch budget.
6. **Architecture changes move low-SNR accuracy only.** In 2608.15160 one ablation changes accuracy by 4.07 points below 0 dB and 0.010 at SNR ≥ 0. All variants stay within 93.19-93.48% at SNR ≥ 0. Its 67.28 ± 0.14% (three seeds) on 2016.10b is called protocol-matched, "rather than a protocol-independent ranking".
7. **Feeding the SNR label inflates results.** BR-FiLMNet (2608.18395, MILCOM 2026) raises MCLDNN from 61.79% to 67.74% with the true SNR as input. With an estimated SNR it reaches only 62.68%.
8. **Non-neural pipelines compete.** GAMC uses features, XGBoost and five SNR-routed experts. It reports 66.1% with 178K weights and 2.94 MFLOPs (2604.10317). In FuseAMC (2611.05937) the cumulant classifier beats the CNN at ≥ 6 dB (84.3 vs 76.2) and loses below 0 dB (24.1 vs 33.6). Fusion gains +3.2 points over the CNN (5 seeds, bootstrap CI).
9. **Residual high-SNR errors are named consistently:** AM-DSB/WBFM and 16-QAM/64-QAM (2609.22139), "persistent errors ... such as WBFM" (2608.18395), "sample similarity and sample noise" (2408.05151).
10. **Edge work is broad but thin on embedded GPUs.** Raspberry Pi at 0.775 ms/sample (ULCNN), an FPGA SNN at 23.5 MS/s (2601.02613), a neuromorphic chip at up to 5x lower power than a Jetson Orin NX (2606.24075).
11. **The first pass's headline 2026 claim is withdrawn.** MoEformer (2606.09085: 63.74 / 66.24 / 64.22%) was withdrawn in September 2026 and has been removed from the notes.

## (b) Open problems

- Seed and protocol reporting: 2608.15160; baseline spread: inference from (a)3.
- Architecture or data limit for the ~92% high-SNR plateau: 2502.05315 assumes architecture; untested (inference).
- Persistent WBFM errors: 2608.18395, 2609.22139.
- SNR estimation as "the main bottleneck": 2608.18395.
- Full-scale deep + classical fusion: 2611.05937.
- Compression of long inputs: 2110.04980. SNN throughput at low power: 2601.02613. Label noise: 2408.05151.
- No embedded-GPU latency or microcontroller numbers; tables mix copied and re-run baselines (inference).

## (c) Research ideas that best fit the reader

1. **SNR-label leakage test.** Train ICRNNA on 2016.10a, 3 seeds, with no SNR input, with the label, or with a measured SNR. If the label gain is class-dependent, BR-FiLM's +5.95 points (against +0.89 blind) is partly label information. This needs one GPU for a few days.
2. **Ceiling test across architectures.** Run MAMCA's public code and a KAN-headed ICRNNA on the reader's split. Compare their ≥ 10 dB confusion matrices with ICRNNA's. If all of them lose the same WBFM frames, the ceiling is in the data.
3. **Decorrelated fusion with a classical branch.** Add a cumulant or graph-feature tree classifier as a fourth local detector. Measure its per-SNR error correlation with ICRNNA, then test whether Kam-Zhu-Gray beats the 0.67-point vote. This is decision fusion, and the classical branch needs only a CPU.
4. **Accuracy against parameters at one protocol.** Train ULCNN (9.8k), DP-DRSN (27k), PET-CGDNN (72k) and ICRNNA (786k) with 3 seeds each. Report the halves above and below 0 dB separately; (a)6 predicts that they differ only below 0 dB.
5. **Published-baseline audit.** The reader's converged numbers beside the cross-paper table; no training needed.

## (d) The reader's findings against the literature

- **Finding 4 (label is not an SNR): extended.** BR-FiLM shows that conditioning on the label is worth 5 points more than conditioning on an estimate, but it does not ask why. No paper examines the label definition.
- **Finding 5 (frame length caps QAM16/QAM64): consistent.** HFEMCNet names the confusion but does not quantify it.
- **Finding 6 (published models within about a point): confirmed and extended.** Three independent re-runs (2502.05315, 2207.09647, 2605.25099) agree. The reader's MCLDNN 61.41, LSTM2 61.44 and PET-CGDNN 60.98 lie inside the published ranges. Those ranges are themselves 1.6-3 points wide.
- **Finding 7 (reproduction, budget): extended.** The only third-party ICRNNA re-run (60.24% on 10B, 50 epochs) sits well below the paper's 10b figure, which is unverified. Published seed s.d. (0.14, 0.27) matches the reader's 0.11.
- **Finding 8 (shared errors, fusion pays at low SNR): extended.** FuseAMC and GAMC show classical detectors fail in other SNR regimes; neither measures error correlation.
- **Finding 9 (WBFM ceiling in the data): confirmed as an observation, contradicted as an interpretation.** Three papers name the WBFM/AM-DSB confusion; Jafarigol et al. blame the architectures. Only MCANet's unexplained 97.57% peak (one random split) conflicts with a ~92% ceiling.
- **Findings 1-3:** not addressed here.
