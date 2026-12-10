# Neural architectures for AMC 2023-2026: SOTA claims on RadioML, saturation, and lightweight / edge deployment

**Status after the second pass (10 December 2026).** Every arXiv work cited below was opened (abstract page, and the full text searched for each number); what is not tagged was confirmed there. Works not on arXiv were checked with a small number of web searches; those that could not be confirmed keep an inline **[UNVERIFIED]** tag. One withdrawn preprint and one off-topic citation were removed. Counts, corrections and evidence are in the "Verification log (second pass)" at the end.

Method note. The first pass saw only search-result snippets. The second pass read arXiv abstract pages and searched arXiv full texts (HTML, else PDF) with regular expressions; it could not open IEEE Xplore, ScienceDirect, MDPI, PMC, JEIT or ResearchGate pages. "Overall accuracy" means the mean over all SNR labels (-20..18 dB for 2016.10a/b, -20..30 dB for 2018.01A) unless noted. Numbers are as published: almost all are from one training run, on a split that differs from paper to paper (6:2:2, 7:2:1, 8:2, 8:1:1, random or stratified), so they are not directly comparable.

## Q1. Which architectures were proposed in 2023-2026, and what do they claim?

### Takeaway
Transformers, state-space (Mamba-type) models, KAN heads, graph networks, complex-valued nets, spiking nets, mixture-of-experts and CNN-LSTM-attention hybrids all have 2023-2026 AMC papers. Confirmed overall-accuracy claims on RML2016.10a run from 60.4% to 66.1% (67.7% only when the true SNR is given to the model as an input), on 2016.10b from 63.3% to 67.3%, and on 2018.01A from 62.1% to 65.6%, with one outlier at 71.8%. Parameter counts from 9.7k to 2.5M sit in the same band. The headline gains of new models over their strongest baseline are typically 0.5-3 points, mostly from one run.

### Cited Findings

**Table A. Claims confirmed in the paper itself (arXiv abstract or body).** Overall accuracy in %; "-" = not reported or not read.

| Model (family) | Source | 2016.10a | 2016.10b | 2018.01A | Params | Protocol / where |
|---|---|---|---|---|---|---|
| TLDNN (transformer + LSTM) | arXiv 2401.01056, Qu et al., Jan 2024 (submitted to IEEE TVT) | 62.83 | - | 63.32 | 243.34K (10a), 276.66K (2018) | Table II; 6:2:2; max 150 epochs; with segment-substitution augmentation 63.35 / 63.42 |
| PET-CGDNN (phase estimation + CNN-GRU) | arXiv 2110.04980, F. Zhang, Luo, Xu, Y. Luo, Oct 2021 | 60.44 | 63.82 | 63.01 | 71,871 / 71,742 / 75,340 | Table I |
| DP-DRSN (CNN-LSTM with shrinkage denoising) | arXiv 2507.04586, Suman and Qu, Jul 2025 | 61.20 | 63.78 | 62.13 | 26,638 (2016), 27,072 (2018) | abstract and Tables 4, 6; peaks 91.23 / 93.64 / 97.94 |
| ULCNN (complex-valued, separable conv) | arXiv 2208.04659, Guo et al., v1 Aug 2022, v2 Apr 2023 | 62.47 | - | - | 9,751 | abstract |
| ALWNN (adaptive wavelet + separable conv) | arXiv 2503.18375, Quan et al., Mar 2025 | 62.14 | 63.93 | not read | 9.899K / 9.7K | Table I; 6:2:2 stratified; in the same table MCLDNN 62.03 (380K), AMC-Net 62.51 (470K) |
| MAMCA (Mamba / selective SSM) | arXiv 2405.11263, Y. Zhang et al., May 2024 | 60.79 | 64.05 | - | only reported at length 4096 | Table II; 8:2 split; in its own table MCLDNN scores 61.42 on 10a, above MAMCA |
| STF-GCN (graph conv, time-space-frequency) | arXiv 2504.08504, Shao et al., Apr 2025; IEEE TCCN 2025 | 64.35 | 66.04 | - (RML22: 70.95) | not read | abstract; low-SNR (-14..0 dB) gain over SOTA 1.20 / 1.95 / 1.83 points |
| MCANet (wavelet branch + constellation and eye-diagram images) | arXiv 2510.18336, Jiang et al., Oct 2025 | 66.12 | 66.53 | - (HisarMod2019.1: 76.58) | not read | Table II; random 7:2:1 split; peak 97.57 on 10a; needs 15-20 more epochs than the baselines |
| HFEMCNet (CNN-LSTM + FFT magnitude) | arXiv 2609.22139, Ijaz and Aafaq, Aug 2026 | 62.61 | 64.65 | 64.42 | 339,463 | Table IV; peaks 94.14 / 94.05 / 98.89 |
| Unified backbone-expert (convolutional state-space backbone) | arXiv 2608.15160, Deng, Li, Cui, Aug 2026 | - | **67.28 ± 0.14** (3 seeds) | - (HisarMod2019: 87.19 ± 0.77) | in its Table 10, not read | 6:2:2; one of the few claims with a seed s.d. |
| TransIQ (transformer, IoT) | arXiv 2403.15417, Rashvand et al., Mar 2024 | - | 65.75 | - (CSPB.ML.2018+: 65.80) | variants 17.2K-420K | abstract says "RML2016"; the body evaluates RadioML2016.10b |
| EMRFormer (spiking transformer) | arXiv 2606.24075, X. Li et al., v1 Jun, v2 Oct 2026 | 62.50 | 64.84 | 62.85 | not read | body; deployed on a KA200 neuromorphic chip |
| GAMC (green learning: statistical + graph features, XGBoost, five SNR-routed experts; **no neural network**) | arXiv 2604.10317, Yu, Chen, Kuo, Apr 2026 | 66.1 | - | - | 178K weights, 2.94 MFLOPs | Table VI; 61.29 without SNR routing |
| BR-FiLMNet (MCLDNN + SNR-conditioned feature modulation) | arXiv 2608.18395, Tahi et al., Aug 2026, IEEE MILCOM 2026 | 67.74 with the **true SNR as an input**; 62.68 blind | - | - | not read | baseline MCLDNN 61.79 on the same 44,000-frame test set |
| MoE-AMC (transformer + ResNet experts, SNR gate) | arXiv 2312.02298, Gao, Cao, Chen, Dec 2023 | - | - | **71.76** | not read | random 70/10/20 split, 500 epochs (patience 30); its ResNet expert alone 66.05; no venue; outlier |
| CSPMNet (learnable complex subband filters) | arXiv 2605.25099; IEEE WCL 15 (2026) 5125-5129 | - | 63.26 | - (RML22: 71.09) | 0.241M | seed 42, 50 epochs, 6:2:2; all baselines re-run (see Q3) |
| FuseAMC (CNN + cumulant gradient-boosted trees, logistic-regression stacker) | arXiv 2611.05937, Yin et al., Nov 2026, AIAHPC 2026 | 55.8 on a reduced stratified split (about 22k train, 11k validation, 44k test), 5 seeds | - | left to future work | ~198k CNN, ~3 MFLOPs/frame | abstract and body |

**Table B. Values relayed by a third paper (confirmed in that paper's body; the original not read).**

- CV-TRN, complex-valued transformer (W. Li, W. Deng, K. Wang, L. You, Z. Huang, IEEE Internet of Things J. 11(12):22197-22207, Jun. 2024): 63.74% on 2016.10a with 44,790 parameters; 64.13% on 2018.01A at 44.79K, taken from CV-TRN's own table — [arXiv 2507.04586](https://arxiv.org/abs/2507.04586), Sec. II and Table 6.
- MAMR, I/Q + fractional-Fourier transformer (Ning et al., Research Square rs-4946667, 2024): 61.55% on 2016.10a "with 100k model parameters" in the text of 2507.04586, but 61.50% at 110k listed under 2016.10b in its Table 1; the two disagree — [arXiv 2507.04586](https://arxiv.org/abs/2507.04586).
- TDRNN: 63.5% on 2016.10a at 41k parameters ([arXiv 2507.04586](https://arxiv.org/abs/2507.04586)) / 41.82K ([arXiv 2604.10317](https://arxiv.org/abs/2604.10317), Table VI).
- On 2016.10a, from [arXiv 2604.10317](https://arxiv.org/abs/2604.10317) Table VI: MobileRaT-B 65.9 (268K), KADNet 64.7 (345K), LENet-M 64.6 (55.86K), AbFTNet 64.6 (175.69K), GIGNet 63.8 (2,550K), MobileAmcT 62.9 (575.06K), AvgNet 62.9 (1,830K).
- On 2016.10b, from [arXiv 2608.15160](https://arxiv.org/abs/2608.15160) Table 2, each with its split: BioLAMR 67.43 ± 0.27 (8:1:1), MCANet 66.53 (7:2:1), CPPCNet 66.38 (8:2), STF-GCN 66.04 (6:2:2), IQFormer 65.65 (6:2:2), WACN 64.70 (not stated).

**Table C. Works not on arXiv.**

| Model | Venue | 2016.10a | 2016.10b | 2018.01A | Params | Status |
|---|---|---|---|---|---|---|
| KA-CNN (hybrid Kolmogorov-Arnold CNN) | J. Electronics & Information Technology 47(8):2584-2597, 2025, Zheng Qinghe et al., DOI 10.11999/JEIT250161 | 65.14 | - | 65.56 | not seen | abstract-level, confirmed by a web search; also 78.40 on CSPB.ML.2023 and above 90% at 16 dB; "gains largest at low SNR" [UNVERIFIED] |
| ICRNNA (CNN-BiLSTM, additive attention) | Results in Engineering 26:104783, June 2025, El-Haryqy, Kharbouche, Ouamna, Madini, Zouine, DOI 10.1016/j.rineng.2025.104783 | 63.24 [UNVERIFIED] | 65.39 [UNVERIFIED] | - | - | bibliographic record confirmed (web search; reference [10] of arXiv 2605.25099); numbers not seen in any readable source |
| SMTrans (scale-aware modulation transformer) | Physical Communication 2025 (S1874490725003696) [UNVERIFIED] | 63.27 [UNVERIFIED] | 65.17 [UNVERIFIED] | - | "reduced" | a targeted web search did not find it |
| Adaptive topological network with parallel KAN branches | PMC13568026 [UNVERIFIED] | 65.93 [UNVERIFIED] | - | - | - | a targeted web search did not find the title or the number |
| H-Mamba (hyperbolic state-space model) | Acta Electronica Sinica 54(2):517-531, 2026, Wang Guanchun, Liu Chun, Zhang Xiangrong et al. (Xidian), DOI 10.12263/DZXB.20251225 | +4.09 over best baseline [UNVERIFIED] | +1.58 [UNVERIFIED] | +1.21 [UNVERIFIED] | - | record and method (hyperbolic SNR-aware modulation, hyperbolic curriculum) confirmed by web search; margins not seen |
| TCN-Mamba denoising fusion (lightweight) | MDPI Electronics 15(1):188 | - | - | - | - | exists (search hit); a search summary mentions up to 3.8 dB gain in the SNR needed for 90% [UNVERIFIED] |
| Lightweight dual-branch complex-valued NN | PMC12031408 [UNVERIFIED] | "highest average without augmentation" [UNVERIFIED] | - | - | 9.0k [UNVERIFIED] | snippet only; claims -99.33% params vs CDSN |
| CVCNN-LSTM / complex hybrid with SE | Alexandria Eng. J. (S1110016824005945); EURASIP JASP 2025 [UNVERIFIED] | 61.50 / 62.92, dataset unclear [UNVERIFIED] | | | - | snippet, unreliable |
| CTGNet (CNN-Transformer graph NN) | Sensors 23(16):7281, 2023 | 62.07 [UNVERIFIED] | - | - | 4.62 MB [UNVERIFIED] | title confirmed by a search hit (PMC10459892) |
| LiteSGNet (lightweight graph) | unknown [UNVERIFIED] | 63.55 [UNVERIFIED] | 66.11 [UNVERIFIED] | - | 9.62k, 0.401 MFLOPs [UNVERIFIED] | a targeted web search found no such paper |
| HCTC | ResearchGate listing [UNVERIFIED] | "92.5% average", almost certainly a high-SNR figure | - | - | - | not comparable |
| CCTL-Net | relayed [UNVERIFIED] | 62.97 mean, 93.5 peak | - | - | - | snippet |
| Lightweight CNN for 2018.01A | Research Square rs-10574000 [UNVERIFIED] | - | - | 58.80 | 66,952 | abstract snippet |
| PDARTS-AMC (progressive differentiable NAS) | IEEE doc 10224342, 2023 [UNVERIFIED] | - | architecture transferred to 2016.10b | - | "very lightweight" | searched on a MATLAB-simulated set |

Further claims:
- CNN-KAN layers replacing the MLP head for low-SNR multimodal AMR on 2016.10a/10b — [JEIT250594](https://jeit.ac.cn/article/doi/10.11999/JEIT250594?pageType=en) (exists, search hit; content [UNVERIFIED])
- ViT with cross-layer fusion and a KAN classifier — [ResearchGate listing](https://www.researchgate.net/publication/392268905) [UNVERIFIED]
- DWMTN, a dynamic Mamba-Transformer network with parallel branches fused by per-input weights: W. Ma, C. Wang, E. Zhang, IEEE Signal Processing Letters 32 (2025) 4069-4073, DOI 10.1109/LSP.2025.3622526 — reference [27] of [arXiv 2608.15160](https://arxiv.org/abs/2608.15160) (record confirmed there; paper not read)
- Mamba with adaptive wavelet transform for OFDM AMC — [AWMN, MDPI AI 2025](https://www.mdpi.com/2673-2688/6/12/323) [UNVERIFIED]
- Dualformer / DualNN: one set of weights shared across the I and Q channels, transformer over patch tokens, evaluated on AMR (including RML2018.01A), signal-scheme recognition and structure parsing; said to reduce generalisation error relative to complex- and real-valued nets — [arXiv 2606.31352](https://arxiv.org/abs/2606.31352), Zhao et al., June 2026
- MCANet's 97.57% peak on 2016.10a is about five points above the ~92% maximum other papers report on the same file (TLDNN 92.9, HFEMCNet 94.14, MCLDNN 92.05 in arXiv 2207.09647); it comes from one random 7:2:1 split with no seed information — [arXiv 2510.18336](https://arxiv.org/abs/2510.18336)

Relation to the reader's findings: ICRNNA's own 63.24 cannot be confirmed from a readable source here, but the confirmed claims around it (TLDNN 62.83, HFEMCNet 62.61, ULCNN 62.47, ALWNN 62.14, EMRFormer 62.50) put it inside the 62-64% band; the reader's reproduction (finding 7) is consistent with that band. A third-party reproduction of ICRNNA exists (CSPMNet, Q3).

### Inferences
- Inference: confirmed 2016.10a claims rose from about 60.4-62.1% (PET-CGDNN / MCLDNN, 2021) to 64-66% (STF-GCN, MCANet, GAMC, KA-CNN) by 2025-2026; the highest confirmed neural claim (MCANet 66.12) is a single random split, and the highest overall claim (GAMC 66.1) is not a neural network.
- Inference: peak or high-SNR numbers (HCTC "92.5% average", CCTL-Net 93.5) are routinely printed next to overall means; any table that does not state the SNR range is not usable.
- Inference: BR-FiLMNet's 67.74 uses the ground-truth SNR as an input, MoE-AMC routes by an SNR gate trained on the label set, and GAMC routes by an estimated SNR band. Results that use the SNR label, even indirectly, are a separate category from blind classification.

### Gaps
- Parameter counts for STF-GCN, MCANet, KA-CNN, H-Mamba and EMRFormer were not read.
- No 2025-2026 Mamba paper with an absolute 2016.10a overall accuracy was confirmed; MAMCA (2024) reports 60.79.

## Q2. How far apart are the best claims and the classical baselines, and is the spread larger than seed / split / budget noise?

### Takeaway
New models claim 0.5-3 points over their strongest baseline on 2016.10a. But the same baseline is reported 2-3 points apart in different papers: MCLDNN on 2016.10a from 59.82 to 62.08, on 2018.01A from 60.76 to 63.18; LSTM2 on 2018.01A 62.52 and 65.49; PET-CGDNN on 2016.10b 60.84 and 63.82. The paper-to-paper spread of a fixed model is as large as the claimed gains. A few 2026 papers now report seed s.d. or paired tests; most do not.

### Cited Findings

**The same baseline in different papers (overall accuracy, %; all read in the papers' bodies):**

| Baseline | Dataset | Values reported | Spread |
|---|---|---|---|
| MCLDNN | 2016.10a | 62.08 (2110.04980), 62.03 (2503.18375), 62.1 (2604.10317), 61.82 (2510.18336), 61.79 (2608.18395), 61.78 (2609.22139), 61.52 (2401.01056), 61.42 (2405.11263), 59.82 (2502.05315, replication) | 2.26 points |
| MCLDNN | 2018.01A | 63.18 (2609.22139), 62.59 (2110.04980), 61.92 (2401.01056), 60.76 (2507.04586 Table 6, from CV-TRN's table) | 2.42 points |
| LSTM2 | 2018.01A | 65.49 (2110.04980), 62.52 (2401.01056) | 2.97 points |
| PET-CGDNN | 2016.10a | 61.7 (2604.10317), 60.58 (2405.11263), 60.44 (own, 2110.04980), 60.38 (2609.22139), 60.12 (2510.18336) | 1.58 points |
| PET-CGDNN | 2016.10b | 63.82 (own, 2110.04980; repeated verbatim in 2609.22139), 60.84 (re-run, 2605.25099) | 2.98 points |

- In the PET-CGDNN paper's own table, LSTM2 reaches 65.49% on 2018.01A, above every confirmed 2024-2026 neural claim on that dataset (TLDNN 63.32, HFEMCNet 64.42, EMRFormer 62.85) except KA-CNN's abstract-level 65.56; only MoE-AMC (December 2023, 71.76) is far above it — [arXiv 2110.04980](https://arxiv.org/abs/2110.04980), Table I.
- TLDNN beats MCLDNN by 1.31 points on 2016.10a in its own table (62.83 vs 61.52) — [arXiv 2401.01056](https://arxiv.org/abs/2401.01056), Table II. Its text says "+2.1%", which is the relative gain (1.31 / 61.52); on 2018.01A "+1.3%" is likewise 0.80 points over LSTM2's 62.52.
- The unified backbone-expert paper reports 67.28 ± 0.14 over three seeds and states its comparison "indicate[s] competitive state-of-the-art performance under protocol-matched settings, rather than a protocol-independent ranking across all published results"; its Table 2 lists each baseline's split (6:2:2, 8:1:1, 7:2:1, 8:2, "not stated") — [arXiv 2608.15160](https://arxiv.org/abs/2608.15160)
- In the same paper's ablation, removing the relation branch costs 2.03 points overall and 4.07 points below 0 dB, while accuracy at SNR ≥ 0 changes by 0.010 points; every variant sits at 93.19-93.48% for SNR ≥ 0 on 2016.10b — [arXiv 2608.15160](https://arxiv.org/abs/2608.15160), Table 3
- FuseAMC reports paired-bootstrap 95% confidence intervals over 5 seeds (+5.1 points over the best cumulant baseline, CI [+5.0, +5.2]; +3.2 over the CNN) — [arXiv 2611.05937](https://arxiv.org/abs/2611.05937)
- BR-FiLMNet reports a McNemar test on one 44,000-frame test set: +5.95 points over MCLDNN, 95% CI [5.62, 6.28], with the true SNR as input — [arXiv 2608.18395](https://arxiv.org/abs/2608.18395)
- Lightweight models report 61-64% on 2016.10a at about 10-75k parameters: ULCNN 62.47 at 9,751; ALWNN 62.14 at 9.899K; DP-DRSN 61.20 at 26,638; PET-CGDNN 60.44 at 71,871; LENet-M 64.6 at 55.86K (relayed) — [2208.04659](https://arxiv.org/abs/2208.04659), [2503.18375](https://arxiv.org/abs/2503.18375), [2507.04586](https://arxiv.org/abs/2507.04586), [2110.04980](https://arxiv.org/abs/2110.04980), [2604.10317](https://arxiv.org/abs/2604.10317)

Relation to the reader's findings: **finding 6 confirmed and extended.** The reader's one-protocol values (MCLDNN 61.41, LSTM2 61.44, PET-CGDNN 60.98 on 2016.10a) sit inside the published ranges above; the cross-paper spread of a single model (1.6-3.0 points) is larger than the reader's 1.25-point spread across four models. **Finding 7 extended:** the literature has seed s.d. of 0.14 (2608.15160) and 0.27 (BioLAMR, relayed), the same order as the reader's 0.11, while budget and split differences are of the order of points.

### Inferences
- Inference: a margin under about 2 points on 2016.10a, without multi-seed means, a stated split and a stated epoch budget, cannot be told apart from the paper-to-paper variation of a fixed baseline.
- Inference: some comparison tables copy published numbers and others re-run them, usually without saying which (HFEMCNet repeats PET-CGDNN's own 63.82 / 63.01 on 10b / 2018 but gives 60.38 instead of 60.44 on 10a).
- Inference: accuracy on 2016.10a is nearly flat from 10k to 2.5M parameters (ULCNN 62.47 at 9.8k, MCLDNN about 62 at 406k, GIGNet 63.8 at 2.55M).

### Gaps
- No paper gives seed variance for a new model against seed variance for its baselines under the same protocol.

## Q3. Do independent benchmarks or reproductions confirm the claims?

### Takeaway
Three studies re-ran many published models under one protocol: Jafarigol et al. 2025 (nine models, 2016.10a), Zhang et al. 2022 (14 models, four datasets), and CSPMNet 2026 (nine baselines, RML22 and 2016.10b, one seed). All three find the models clustered within a few points, and where a re-run can be compared with the original paper's own figure it is lower (PET-CGDNN on 2016.10b: 60.84 against 63.82). No study re-runs the 2024-2026 transformer, KAN or Mamba claims.

### Cited Findings
- Jafarigol, Alaghband, Gilanpour, Hosseinipoor, Mirmozafari re-implemented nine models on RadioML-2016A with the original authors' hyperparameters, 6:2:2 split, up to 100 epochs with early stopping on validation loss, on Colab. Overall test accuracy: MCLDNN 0.5982 (405,887 params, stopped at epoch 39), IC-AMCNet 0.5870, CNN2 0.5725, CLDNN 0.5650, LSTM 0.5615, GRU 0.5526, MCNet 0.5453, CNN1 0.5423, CGDNet 0.4700. Adding BiLSTM/GRU layers raised MCLDNN to 0.6580, IC-AMCNet to 0.6237 and CLDNN to 0.6158 (Table 3) — [arXiv 2502.05315](https://arxiv.org/abs/2502.05315), v1 7 Feb, v2 18 Feb 2025
- Zhang, Luo, Xu, Luo, Zheng compared 14 models "under a unified platform with the same parameter settings"; the highest accuracies were 92.05% on 2016.10a (MCLDNN at 10 dB), 94% on 2016.10b (LSTM at 18 dB), 98.39% on 2018.01a (LSTM at 22 dB) and 100% on HisarMod2019.1 — [arXiv 2207.09647](https://arxiv.org/abs/2207.09647)
- CSPMNet re-ran nine baselines under one split (seed 42, 50 epochs). On 2016.10B: CSPMNet 63.26, IQCM-Net 63.19, MILAFormer 63.15, IQFormer 62.48, MCDformer 62.37, AWN 61.97, DRSN18 61.18, PET-CGDNN 60.84, **ICRNNA 60.24 (0.795M params)**, AMCNet 57.88. On RadioML2022.01A all nine baselines lie within 68.36-70.07 and CSPMNet reaches 71.09. The authors write that the 2016.10B results support efficiency "rather than implying uniform dominance across all SNR regimes" — [arXiv 2605.25099](https://arxiv.org/abs/2605.25099), Table II
- A 2026 review says most papers report accuracy-vs-SNR and confusion matrices on RadioML-style data, while cross-SNR generalisation, cross-dataset transfer, calibration and OOD detection are "critical, but less common", and that benchmarks ignoring low-SNR or detection failures "may overestimate real-world performance" — [Preprints.org 202604.0446](https://www.preprints.org/manuscript/202604.0446) / [MDPI Electronics 15(10):2163](https://www.mdpi.com/2079-9292/15/10/2163) (quotations [UNVERIFIED]; full text not reachable)
- FuseAMC (November 2026): no independent replication found in this pass.

Relation to the reader's findings: **finding 6 confirmed** by three independent one-protocol studies. **Finding 7 extended:** CSPMNet's re-run of ICRNNA on 2016.10B (60.24%, 50 epochs, one seed) is the only third-party reproduction of ICRNNA found; it is well below the paper's own 2016.10b figure (65.39 [UNVERIFIED]) and was trained at a fixed 50-epoch budget, the kind of budget the reader found can cost about 1.5 points.

### Inferences
- Inference: the reader's one-protocol table, with the authors'-code reproduction and a convergence check, is more controlled than any of the three benchmarks above, none of which reports seeds or convergence.

### Gaps
- The AMR-Benchmark repository and Papers-with-Code leaderboards were not reached.

## Q4. Input representations

### Takeaway
Raw IQ remains the default. Recent work adds amplitude/phase (TLDNN), FFT magnitude (HFEMCNet), wavelets (ALWNN, MCANet, AWMN), constellation and eye-diagram images (MCANet), graph constructions (STF-GCN, GAMC), learnable complex subband filters (CSPMNet) and hand-crafted cumulants (FuseAMC, GAMC). No representation was shown best under a common protocol.

### Cited Findings
- TLDNN uses amplitude/phase input; its baselines LSTM2 and LSTM-DAE also do, while ResNet, MCLDNN and MCformer use raw I/Q — [arXiv 2401.01056](https://arxiv.org/abs/2401.01056)
- MCANet: db4 two-level wavelet decomposition for the time-series branch, constellation and eye diagrams for an image branch — [arXiv 2510.18336](https://arxiv.org/abs/2510.18336)
- STF-GCN: time-anchored graph with spatial and frequency (STFT) node features — [arXiv 2504.08504](https://arxiv.org/abs/2504.08504)
- GAMC: graph features alone raise overall accuracy from 53.67% (statistical features) to 59.76%; graph spectral features dominate the low-SNR band — [arXiv 2604.10317](https://arxiv.org/abs/2604.10317)
- FuseAMC: at SNR ≤ 0 dB the CNN reaches 33.6% against 24.1% for the best cumulant classifier; at ≥ 6 dB the order reverses (84.3% cumulant SVM against 76.2% CNN); the fused model tracks the better stream in each regime (33.7% low, 83.5% high) — [arXiv 2611.05937](https://arxiv.org/abs/2611.05937)
- Learnable lifting wavelet + Mamba for OFDM — [AWMN, MDPI AI 2025](https://www.mdpi.com/2673-2688/6/12/323) [UNVERIFIED]
- Adaptive wavelet enhancement with dynamic graph construction — [MDPI Algorithms 19(9):714](https://www.mdpi.com/1999-4893/19/9/714) [UNVERIFIED]
- Constellation images for MobileViT in ISAC — [NAS-AMR, ResearchGate](https://www.researchgate.net/publication/360208824) [UNVERIFIED]
- Multi-domain fusion for AMR — [PMC10317997](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10317997/) [UNVERIFIED]

Relation to the reader's findings: **finding 8 extended.** FuseAMC and GAMC show that detectors with different inputs (cumulants, graph statistics) fail in different SNR regimes, which is the decorrelation the reader's correlated-fusion results lack. FuseAMC's CNN is weak (76.2% at ≥ 6 dB), so whether a cumulant branch still adds anything next to a ~91%-at-high-SNR network like ICRNNA is untested.

### Inferences
- Inference: the hand-crafted branch helps where the network is weak (FuseAMC: high SNR) and the network helps where hand-crafted statistics collapse (low SNR); with a stronger network the complementary region may shrink to the band around the crossover.

### Gaps
- No controlled representation ablation across 2024-2026 models.

## Q5. Lightweight and edge models, compression, spiking

### Takeaway
There is active work at 9k-250k parameters on Raspberry Pi, USRP, FPGA, neuromorphic chips and single CPU cores; pruning, quantisation and distillation papers exist for 2016.10a and 2018.01A. Small models stay at 60-64% overall on 2016.10a, close to the large ones. One paper compares power against an NVIDIA Jetson Orin NX; no Jetson latency table and no microcontroller deployment with numbers were found.

### Cited Findings
- ULCNN: 62.47% on 2016.10a with 9,751 parameters; about 0.775 ms per sample on a Raspberry Pi — [arXiv 2208.04659](https://arxiv.org/abs/2208.04659)
- ALWNN: parameters and computation reduced by one to two orders of magnitude; tested on USRP and Raspberry Pi 4B; 9.899K parameters, 0.53M MACs, 62.14% on 2016.10a — [arXiv 2503.18375](https://arxiv.org/abs/2503.18375)
- DP-DRSN: 26,638-27,072 parameters; inference 0.14-1.04 ms per sample and 3.31-31.49 mJ per sample depending on the dataset (hardware not checked) — [arXiv 2507.04586](https://arxiv.org/abs/2507.04586)
- FuseAMC: about 0.2M parameters, about 3 MFLOPs per frame, trains and runs on one CPU core — [arXiv 2611.05937](https://arxiv.org/abs/2611.05937)
- GAMC: 178K weights and 2.94 MFLOPs for 66.1% on 2016.10a, about 31 times fewer FLOPs than MobileRaT-B (92.31M); "some deep learning models marginally exceed our performance in perfectly clean, high-SNR conditions" — [arXiv 2604.10317](https://arxiv.org/abs/2604.10317)
- Rotated binary ResNet (RBLResNet): 93.39% at 10 dB over the 24 classes of 2018.01A with an ensemble, 4.75 times lower memory and 1,214 times lower computation than comparable SOTA — [arXiv 2110.14357](https://arxiv.org/abs/2110.14357)
- Pruning: FCOS, channel pruning plus layer-collapse diagnosis, on RML2016.10a, Sig2019-12 and RML2018.01a with CNN1D, ResNet50 and SigNet50 (the introduction says ResNet50; the abstract and Table IV say ResNet56); 95.51% FLOPs and 95.31% parameter reduction with a 0.46% accuracy drop on Sig2019-12 — [arXiv 2505.21571](https://arxiv.org/abs/2505.21571); a generic layer-pruning method evaluated on five datasets — [arXiv 2406.07929](https://arxiv.org/abs/2406.07929)
- PET-CGDNN pruned to sparsity 0.8 (under 15K non-zero parameters) keeps accuracy stable on 2016.10a/b; on 2018.01A it "decreases slightly, which indicates more connections are needed to fully extract information from the data with an input length of 1024" — [arXiv 2110.04980](https://arxiv.org/abs/2110.04980), Sec. IV-B
- Spiking: sparsity-aware streaming SNN accelerator on FPGA, 23.5 MS/s on RadioML 2016, about double the baseline throughput, lower dynamic power, comparable accuracy — [arXiv 2601.02613](https://arxiv.org/abs/2601.02613), Yang, Zhang, Eltawil, Salama, Jan 2026
- Distillation: MLD-Net multi-level knowledge distillation — [PMC12694331](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12694331/) [UNVERIFIED]
- FPGA dataflow with FINN and quantisation-aware training — [Linköping thesis 2025](https://www.diva-portal.org/smash/get/diva2:2016901/FULLTEXT01.pdf) [UNVERIFIED]; hardware acceleration thesis — [Universidade de Aveiro](https://ria.ua.pt/handle/10773/48191) [UNVERIFIED]
- Streaming multi-rate SNN, F1 > 0.9 at high SNR on a ten-family task — [Strathprints 97087](https://strathprints.strath.ac.uk/97087/) [UNVERIFIED]; SNN-based transformer for AMC in non-terrestrial networks — [Semantic Scholar](https://www.semanticscholar.org/paper/5d7295b15184921594cbf26eea6bc70f127274fb) [UNVERIFIED]

### Inferences
- Inference: because 10k-parameter models reach within 1-2 points of 200-400k-parameter ones on 2016.10a, the useful edge question is latency or energy per decision at a fixed accuracy, not accuracy.

### Gaps
- No embedded-GPU latency table and no microcontroller deployment with numbers was confirmed (see EMRFormer under Additions for a power comparison with a Jetson Orin NX).

## Q6. What do authors call open, and is anyone arguing architecture search on RadioML is exhausted?

### Takeaway
No source read says in so many words that RadioML accuracy has saturated. Several say something close: Jafarigol et al. see a plateau around 90% at high SNR but read it as a limitation of the architectures; the 2026 backbone-expert paper finds that its architectural changes move accuracy below 0 dB by up to 4 points while accuracy above 0 dB stays within 0.3 points; CSPMNet and GAMC disclaim "uniform dominance" and high-SNR superiority. Residual high-SNR errors on 2016.10a are named as WBFM/AM-DSB and QAM16/QAM64 by several papers.

### Cited Findings
- "Not only do these models perform poorly in noisy environments, but they also fail to achieve 100% accuracy even with clean data. The plateau observed around 90% efficiency in the plots underscores this limitation. These shortcomings demonstrate the need for significantly improved architectures" — [arXiv 2502.05315](https://arxiv.org/abs/2502.05315), Sec. IV-B
- Removing the relation branch changes accuracy below 0 dB by 4.07 points and at SNR ≥ 0 by 0.010 points; across all short-configuration ablations SNR ≥ 0 accuracy stays within 93.19-93.48% — [arXiv 2608.15160](https://arxiv.org/abs/2608.15160), Table 3
- At 4 dB on 2016.10a, "confusion occurs primarily between the analog modulation schemes AM-DSB and WBFM, likely due to their similar spectral characteristics", with QAM16/QAM64 confusion also notable; the pattern is "nearly identical" on 2016.10b — [arXiv 2609.22139](https://arxiv.org/abs/2609.22139)
- Future work on "persistent errors in challenging modulation classes such as WBFM" — [arXiv 2608.18395](https://arxiv.org/abs/2608.18395)
- Label noise on RadioML2016.10A (symmetric, 5 repeats): the teacher-student TSHN gains 37.24 points over CNN2 at a 0.9 noise rate; after label correction "the remaining misclassification cases are mainly caused by sample similarity and sample noise" (confusion matrices on non-negative SNRs) — [arXiv 2408.05151](https://arxiv.org/abs/2408.05151), Hao, Feng, Peng, Yang, Aug 2024
- Maximum-likelihood soft labels teach the model to be uncertain in hard conditions, which raises accuracy and, with adversarial training, robustness; the authors contrast this with "directly removing label noise" — [arXiv 2211.00748](https://arxiv.org/abs/2211.00748), Maroto, Bovet, Frossard, Nov 2022
- FuseAMC leaves full-scale validation and RML2018.01A to future work — [arXiv 2611.05937](https://arxiv.org/abs/2611.05937)
- Review: cross-SNR generalisation, cross-dataset transfer, calibration and OOD detection rarely reported — [Preprints.org 202604.0446](https://www.preprints.org/manuscript/202604.0446) [UNVERIFIED]
- Adversarial robustness of ViT-based AMR as a practical concern — [Li et al. 2025, Clemson](https://cecas.clemson.edu/~linkeg/Publication/Li2025SP.pdf) [UNVERIFIED]

Relation to the reader's findings: **finding 9 confirmed as an observation, contradicted as an interpretation.** HFEMCNet, BR-FiLMNet and MCANet all name WBFM/AM-DSB as the persistent confusion; Jafarigol et al. attribute the ~90% plateau to the architectures, whereas the reader's preliminary evidence attributes it to the data. MCANet's 97.57% peak (one random split) is the only claim found that is inconsistent with a data ceiling near 92%, and it is unexplained. **Finding 4 extended** by BR-FiLMNet (see Additions). No source examined how the 2016.10a SNR label is defined.

### Inferences
- Inference: the field behaves as if 2016.10a is saturated above 0 dB (architecture changes move low-SNR accuracy only) without saying so; claimed gains come from the low-SNR half of the label range.

### Gaps
- No paper explicitly analyses an irreducible error floor on RML2016.10a.

## Unconfirmed leads
- [UNVERIFIED] MicroSSM, a lightweight state-space AMC model on Raspberry Pi 4B with sub-millisecond latency over a real 433.92 MHz link — [MDPI Algorithms 19(10):902](https://www.mdpi.com/1999-4893/19/10/902); a targeted web search in the second pass did not find it.
- [UNVERIFIED] DeepAMR teacher-student framework, INT8 student ~231 KB — hosted on Scribd only, origin unknown.
- CAIC-Net: "Robust Radio Modulation Classification via Unified Dynamic Cross-Attention and Cross-Signal-to-Noise Ratio Contrastive Learning", Sensors 2026, DOI 10.3390/s26030756, Beijing Institute of Technology (record confirmed by web search; ConvLSTM2D + transformer streams with dynamic cross-attention, cross-SNR InfoNCE auxiliary loss). Its "66.14% overall on 2016.10a" [UNVERIFIED]; note that GAMC (arXiv 2604.10317) reports exactly 66.14% for its 5-expert model, so the first-pass attribution may be a mix-up.

## Open problems and under-explored questions
- Cross-dataset transfer, calibration, OOD detection and cross-SNR generalisation rarely evaluated — the 2026 review (Preprints.org 202604.0446) [UNVERIFIED wording].
- Full-scale validation of hybrid deep + classical fusion, and RML2018.01A — Yin et al., FuseAMC (arXiv 2611.05937).
- Accurate channel-quality (SNR) estimation as "the main bottleneck" for SNR-conditioned models — Tahi et al., BR-FiLM (arXiv 2608.18395).
- Persistent WBFM errors — BR-FiLM (arXiv 2608.18395); WBFM/AM-DSB and QAM16/QAM64 confusions — HFEMCNet (arXiv 2609.22139).
- Label noise and residual "sample similarity" errors on RML2016.10A — arXiv 2408.05151.
- Compression costs more on 1024-sample inputs — PET-CGDNN (arXiv 2110.04980).
- High throughput and low power together on constrained hardware for SNNs — arXiv 2601.02613.
- Rankings are protocol-matched, not protocol-independent — Deng et al. (arXiv 2608.15160); protocol-annotated comparison tables are rare — inference.
- No seed-variance reporting for most architecture margins on RadioML — inference (exceptions: 2608.15160, FuseAMC).
- The same baseline differs by 2-3 points between papers — inference from the table in Q2.
- Whether the high-SNR ceiling on 2016.10a is an architecture limit or a data limit — Jafarigol et al. assume architecture; nobody tests it — inference.

## Research ideas this suggests
1. **SNR-label leakage test.** BR-FiLMNet gains 5.95 points with the true SNR label as input and 0.89 points with an estimated SNR. Finding 4 says the label-to-real-SNR offset differs by class (QAM64 about 15 dB above PSK at the same label), so a model given the label and able to measure the real SNR can read class information from the mismatch. First experiment: ICRNNA on 11-class 2016.10a, 3 seeds, three inputs: no SNR, the label, and the measured SNR; report the gain per class and per SNR. One Colab GPU, a day or two.
2. **Seed-noise audit of a recent claim.** Re-implement STF-GCN or a KAN head on ICRNNA under the reader's protocol (5 seeds, convergence check) and report mean ± s.d. and the paired difference against the Q2 baseline spread. First experiment: ICRNNA with its dense head replaced by a KAN layer, 5 seeds.
3. **Accuracy against parameters at a fixed protocol.** ULCNN (9,751 params, code released per its abstract), DP-DRSN (27k), PET-CGDNN (72k), ICRNNA (786k), 3 seeds each, with high-SNR and low-SNR halves reported separately; Q6 predicts the curves differ only below 0 dB.
4. **Decorrelated fusion with a classical branch.** Cumulants or GAMC-style graph statistics with gradient-boosted trees as a fourth local detector; measure its error correlation with ICRNNA per SNR and test whether Kam-Zhu-Gray now beats the 0.67-point majority vote of finding 8. CPU only for the classical branch.
5. **Ceiling test across architectures.** Train MAMCA's public code and a KAN-headed model on 2016.10a under the reader's split and compare their ≥ 10 dB confusion matrices with ICRNNA's; if all lose the same WBFM frames to AM-DSB, the ceiling is in the data (finding 9).
6. **Per-decision latency and energy on CPU.** ms/frame and accuracy at ≥ 10 dB for ICRNNA, LSTM2, ULCNN and INT8-quantised versions on a laptop CPU, 3 seeds.

## Additions from the second pass

Each was opened with the arXiv abstract page; numbers were checked in the full text.

- **arXiv 2605.25099** — "CSPMNet: Pareto-Efficient Automatic Modulation Classification With Learnable Complex Subband Phase Motion", R. Zhang, Z. Zhou, Y. Zhang, G. Li, X. Li (Southeast University), 24 May 2026; IEEE Wireless Communications Letters 15 (2026) 5125-5129. Body: nine published baselines re-run under one split (seed 42, 50 epochs, 6:2:2), parameters counted from the local implementations. On RadioML2016.10B the ten models span 57.88-63.26% and nine of the ten lie within 60.24-63.26; ICRNNA (0.795M parameters) scores 60.24. On RadioML2022.01A the baselines span 68.36-70.07 and CSPMNet reaches 71.09 with 0.241M parameters. **Confirms finding 6; extends finding 7** (the only third-party ICRNNA reproduction found, below the paper's figure, at a fixed 50-epoch budget).
- **arXiv 2608.18395** — "BR-FiLM: Bounded Residual Channel-Quality Conditioning for Automatic Modulation Recognition", T. Z. Tahi, S. S. Alam, H. Tang, Y. Zhao, J. Huang, M. Song, 18 Aug 2026, accepted to IEEE MILCOM 2026. Abstract: MCLDNN with SNR-conditioned feature modulation improves mean accuracy on 2016.10a from 61.79% to 67.74% and SNR ≤ 0 dB accuracy from 37.12% to 46.44%. Body: "true SNR is used as an oracle conditioning variable"; a blind variant with an estimated SNR reaches 62.68% overall and 37.94% at low SNR; channel-quality estimation is "the main bottleneck". **Extends finding 4**: a gain of 5.95 points from the label against 0.89 from an estimate is what a label carrying class-dependent information would produce; the paper does not test this.
- **arXiv 2504.08504** — "STF-GCN: A Multi-Domain Graph Convolution Network Method for Automatic Modulation Recognition via Adaptive Correlation", M. Shao et al., 11 Apr 2025; IEEE Transactions on Cognitive Communications and Networking, 2025, DOI 10.1109/TCCN.2025.3598243. Abstract: 64.35%, 66.04% and 70.95% overall on RML2016.10a, 2016.10b and RML22; low-SNR (-14 to 0 dB) gains over SOTA of 1.20, 1.95 and 1.83 points. Consistent with Q6: the gain is claimed at low SNR.
- **arXiv 2609.22139** — "HFEMCNet: A Compact Hybrid Frequency Enriched Multi Channel Network for Automatic Modulation Classification", Q. Ijaz, N. Aafaq, 25 Aug 2026. Body: 62.61 / 64.65 / 64.42% overall and 94.14 / 94.05 / 98.89% peak on 2016.10a / 10b / 2018.01a, 339,463 parameters against MCLDNN's 405,175; at 4 dB the residual confusions are AM-DSB/WBFM and 16-QAM/64-QAM. **Confirms findings 5 and 9 qualitatively** (it names the confusions, does not quantify them).
- **arXiv 2312.02298** — "MoE-AMC: Enhancing Automatic Modulation Classification Performance Using Mixture-of-Experts", J. Gao, Q. Cao, Y. Chen, 4 Dec 2023, no venue. Abstract: 71.76% average accuracy on RML2018.01a, "surpassing ... previous SOTA models by nearly 10%". Body: random 70/10/20 split, 500 epochs with patience 30, an MLP gate routes frames to a transformer (low SNR) or a ResNet (high SNR) expert; the ResNet expert alone scores 66.05%. An outlier 6-9 points above every other 2018.01A claim found; unreplicated.
- **arXiv 2606.24075** — "End-to-End Radar and Communication Modulation Recognition with Neuromorphic Computing" (EMRFormer), X. Li, C. Qu, C. Lin, C. Dou, W. Hua, v1 23 Jun, v2 19 Oct 2026. Body: spike-driven transformer; 62.50 / 64.84 / 62.85% on 2016.10A / 10B / 2018.01a; theoretical energy cut by over 90%; on a KA200 neuromorphic chip up to five times lower power than an NVIDIA RTX 3090 or Jetson Orin NX. Partly fills the Q5 Jetson gap (power, not latency).
- **arXiv 2403.15417** — "Enhancing Automatic Modulation Recognition for IoT Applications Using Transformers", N. Rashvand et al., v1 8 Mar, v2 5 Apr 2024. Four tokenisation schemes; TransIQ reaches 65.75% on RadioML2016.10b (abstract: "RML2016") and 65.80% on CSPB.ML.2018+; model sizes 17.2K-420K across token sizes.
- **arXiv 2604.06402** — "G-AMC: A Green Automatic Modulation Classification Method", C.-A. Yu, Y.-K. Chen, C.-C. J. Kuo, 7 Apr 2026. Sparse coding, statistical features, tree-structured classification; 41% fewer parameters than lightweight deep models. Companion of GAMC (2604.10317); both are non-neural, relevant to idea 4.
- **arXiv 2604.08783** — "BEACON: Benefit-Aware Early-Exit for Automatic Modulation Classification via Recoverability Prediction", Z. Liu, H. Abou-Zeid, H. Wu, v1 9 Apr, v2 14 Aug 2026, DOI 10.1109/JIOT.2026.3710690 (comment: under review at IEEE IoT J). Confidence-based early exit selects samples that are already right; BEACON predicts which early errors the deeper branch would fix. ResNet-18 backbones.
- **arXiv 2404.15343** — "Edge-Efficient Deep Learning Models for Automatic Modulation Classification: A Performance Analysis", N. M. Baishya, B. R. Manoj, P. K. Bora, 11 Apr 2024, IEEE WCNC 2024. Pruning, quantisation and knowledge distillation, alone and combined, on CNNs for AMC; reports accuracy kept or improved at much lower complexity.
- **arXiv 2607.24568** — "Bit-Accurate FPGA Evaluation of Learned Feature Gating in a Fixed-Point Fourier-Feature Automatic Modulation Classifier", G. Senthilvelan, L. Abeykoon, 27 Jul 2026. 32 DFT-energy and statistical features, a 32-128-11 MLP, PTQ and QAT, two seeds, Intel Cyclone V, 352,000 board classifications. A learned input gate lowers accuracy by 0.78 (PTQ) and 0.62 (QAT) points and adds 1,318 ALMs and 3,140 cycles; "the effect of QAT changes direction between the two training seeds". A small example of the seed-dependence of an architectural conclusion (finding 7).
- **arXiv 2312.17446** — "ClST: A Convolutional Transformer Framework for Automatic Modulation Recognition by Knowledge Distillation", D. Hou, L. Li, W. Lin, J. Liang, Z. Han, 29 Dec 2023, DOI 10.1109/TWC.2023.3347537. Convolution-linked signal transformer plus a signal knowledge distillation method that trains KD-CNN and KD-MobileNet students; numbers not read.

## Verification log (second pass)

Second check, 10 December 2026. Method: arXiv abstract pages for metadata and withdrawal flags; regular-expression searches of arXiv full texts (HTML, else PDF) for every number and quotation; for works not on arXiv, targeted web searches. Nine web searches were spent (MoEformer, KA-CNN, the adaptive topological KAN network, SMTrans, ICRNNA, LiteSGNet, CAIC-Net, MicroSSM, H-Mamba), one more than this pass's allowance of eight. About 18 arXiv searches were run. Pages on ScienceDirect, MDPI, PMC, JEIT, IEEE Xplore and ResearchGate could not be opened.

**Counts:** confirmed 27; corrected 12; still unverified 31; removed 2; added 12.

**Confirmed (main items):** TLDNN 62.83 / 63.32, 58.3% at -6 dB and 97.4% at 28 dB, ~243k parameters on 2016.10a (2401.01056 Table II); DP-DRSN 61.20 / 63.78 / 62.13 and its arXiv record; CV-TRN 63.74 at 44,790 (2507.04586); MAMR 61.55 at ~100k (2507.04586 text); MAMCA record, selective-SSM backbone for long sequences, code release; FuseAMC record, date, AIAHPC 2026, ~198k parameters, ~3 MFLOPs, one CPU core, separate validation split, reduced stratified split, the "matches, rather than strictly beats" quotation, RML2018.01A as future work; 2608.15160 record; Jafarigol et al. replication statement; 2207.09647 accuracy-and-complexity comparison; MCANet record; ULCNN 62.47 at 9,751 and 0.775 ms on Raspberry Pi; ALWNN 1-2 orders of magnitude, USRP and Raspberry Pi; RBLResNet record; FCOS datasets and models; 2406.07929; PET-CGDNN compression statement on 1024-sample inputs; SNN accelerator 23.5 MS/s, about double throughput, comparable accuracy; GAMC record; label-noise paper (+37.24 at noise 0.9 on RadioML2016.10A, "sample similarity and sample noise"); Dualformer record; DWMTN bibliographic record (reference list of 2608.15160); KA-CNN 65.14 / 65.56 / 78.40 at abstract level (web search); existence of H-Mamba, CAIC-Net, the ICRNNA paper, the TCN-Mamba paper and CTGNet.

**Corrections (before -> after, with evidence):**
1. TLDNN: "63.32% on RML2018.01A, 97.4% peak, 58.3% at -6 dB (abstract)" and "62.83 (as relayed by a third paper)", "~243k (relayed)" -> the abstract contains no numbers; all of these are in TLDNN's own Table II and Sec. IV-B, which give 62.83 on 2016.10a, 243.34K parameters on 2016.10a and 276.66K on 2018.01A. Evidence: arXiv 2401.01056 abstract page and full text.
2. Q2 bullet "TLDNN's value on 2016.10a is quoted as 62.83 in one third-party table — arXiv 2507.04586" -> the number does not occur in 2507.04586; it is TLDNN's own. Evidence: full-text search of 2507.04586 for "62.83|TLDNN" returns nothing.
3. Table row "Complex-valued model (same search), 2025, 62.47, 9,751" -> this is ULCNN, Guo et al., arXiv 2208.04659 (v1 August 2022, v2 April 2023). Evidence: ULCNN abstract.
4. CV-TRN "attribution uncertain" -> W. Li, W. Deng, K. Wang, L. You, Z. Huang, "A complex-valued transformer for automatic modulation recognition", IEEE IoT J. 11(12):22197-22207, June 2024; also 64.13% on 2018.01A. Evidence: arXiv 2507.04586 Sec. II, Table 6 and reference [13].
5. MAMR "61.55, ~100k" -> correct in the text of 2507.04586 (RML2016.10a, 100k), but its Table 1 gives 61.50% at 110k under RML2016.10b; source is Ning et al., Research Square rs-4946667 (2024). Evidence: arXiv 2507.04586 text, Table 1, reference [20].
6. Q4 inference "the hand-crafted (cumulant) branch in FuseAMC helps most at low SNR and only matches at high SNR" -> reversed: the cumulant classifier is the stronger stream at high SNR (84.3% vs 76.2% at ≥ 6 dB) and the CNN at low SNR (33.6% vs 24.1%); the fused model matches the classical model at high SNR. Evidence: arXiv 2611.05937 Sec. IV.
7. arXiv 2211.00748 "robustness improves markedly when label noise is removed" -> the paper generates maximum-likelihood soft labels that teach uncertainty and contrasts this with "directly removing label noise". Evidence: abstract.
8. H-Mamba "2025/26, Acta Electronica Sinica" -> Acta Electronica Sinica 54(2):517-531, 2026, Wang Guanchun et al., Xidian University. Evidence: web search of the journal page.
9. Unified backbone-expert framework (2608.15160) "listing only, numbers not seen" -> 67.28 ± 0.14% on RML2016.10b and 87.19 ± 0.77% on HisarMod2019 over three seeds; with FuseAMC's 5-seed bootstrap CIs this also corrects the gap statements "No paper seen reports seed variance" (Q2) and "No paper ... reported mean ± s.d. over seeds for a new architecture" (Q2 gaps). Evidence: abstract and Tables 2-3 of 2608.15160; 2611.05937 abstract.
10. "Search summaries ... note that figures for the same baseline differ across papers because of split, SNR averaging and hyperparameters — arXiv 2401.01056" -> no such statement in 2401.01056; replaced by the measured cross-paper spread (Q2 table), each value read in the cited paper's body.
11. Q3 "its per-model table was not seen" and "No dedicated fair-comparison benchmark of 2024-2026 architectures was found" -> Jafarigol et al.'s Table 1 and Table 3 read (0.470-0.598, MCLDNN 0.5982; modified MCLDNN 0.6580); CSPMNet (2026) re-runs nine baselines including ICRNNA under one split. Evidence: arXiv 2502.05315 body; arXiv 2605.25099 Table II.
12. FCOS "ResNet50" -> the introduction says ResNet50, while the abstract ("close to the original ResNet56") and Table IV say ResNet56; both names kept. Evidence: arXiv 2505.21571 full text.

**Removed:**
- MoEformer, arXiv 2606.09085 (Wang, Xie, Mu, Liu, Zhao, Zhang): withdrawn by the authors in v2 of 10 September 2026 ("The manuscript needs major revision and will be resubmitted later"). A web search found no journal version; the PMC13766445 link from the first pass could not be confirmed. For the record, v1 claimed 63.74 / 66.24 / 64.22% on 2016.10a / 10b / 2018.01A with 187.73K parameters (237.27K on 2018), a 0.74-point margin over TLDNN, 6:2:2 split, 100 epochs, patience 15, one run. The rows, bullets and the first idea that relied on it were removed or rewritten.
- arXiv 2509.21345, cited as "neuromorphic deployment of SNNs" for AMC: the paper is about cognitive-load classification from EEG and eye tracking in air-traffic control (An et al., ICONS 2025), not AMC. Evidence: abstract page.

**Still unverified (31 items, tagged in place):** SMTrans; DP-DRSN's MDPI AI 6(8):195 venue; the adaptive topological KAN network; H-Mamba's margins; TCN-Mamba's content; AWMN; the dual-branch complex-valued 9.0k network; the CVCNN-LSTM rows; CTGNet's numbers; LiteSGNet; ICRNNA's 63.24 and 65.39; HCTC; CCTL-Net; Research Square rs-10574000; PDARTS-AMC; NAS-AMR; the ViT+KAN listing; JEIT250594 content; MDPI Algorithms 19(9):714; PMC10317997; the 2026 review's quotations; the Linköping and Aveiro theses; MLD-Net; the Strathprints SNN; the Semantic Scholar SNN transformer; the Clemson paper; MicroSSM; DeepAMR; CAIC-Net's 66.14%; KA-CNN's "gains largest at low SNR".
