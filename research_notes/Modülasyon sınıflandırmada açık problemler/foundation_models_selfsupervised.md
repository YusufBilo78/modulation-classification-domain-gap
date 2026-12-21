# Foundation models, self-supervised pretraining and large language models for RF signals and modulation classification (2023-2026)

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the project's finding 5 as frame length or symbol count setting the high-SNR QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700 training frames per (class, label) and 1.39% at 5,600, at the same 128 samples. More frames also brought 8× the gradient updates, and the two are not yet separated. The 64- and 32-sample counts were measured at 700 training frames per cell; whether shorter frames would also fall with more data is untested. The notes below are left as written.*

> **How these notes were made, and how far to trust the numbers.**
> First pass (9 December 2026): only the web search tool worked, so the
> first draft was built from search-result excerpts and no full text was
> opened.
> Second pass (10 December 2026): arXiv abstracts, version histories and full
> text were read through an arXiv helper (HTML version, else PDF). Every arXiv
> work cited below was opened with its abstract page, and numbers marked
> "(body)" were found in the full text. Four web searches covered the works
> that are not on arXiv (AMR-LLM, BioLAMR, MAC, the IET study).
> - "Abstract" / "body" tags say where a statement was found.
> - **[UNVERIFIED]** still marks what neither pass could confirm. Do not quote
>   it without checking.
> - arXiv identifiers beginning 26xx are 2026 preprints. Almost none of the
>   2026 items is peer reviewed. Exceptions are named: SpectrumFM (JSAC),
>   "Observations Drift" (NeurIPS 2026), AMR-LLM (IJCAI 2026), Zhu et al.
>   (Sci. China Inf. Sci.).

---

## Which RF or wireless foundation models were published in 2023-2026? For each: input, architecture and size, pretraining objective and data, downstream tasks, whether weights and code are released.

### Takeaway
From mid-2025 the field moved from channel-state and spectrogram models to **IQ-native** foundation models (IQFM, SpectrumFM, EMind, Radio-FM, RFShape, WirelessJEPA). Nearly all of them use masked reconstruction, contrastive learning or latent (JEPA) prediction on a Transformer or light CNN encoder. Nearly all list modulation classification as one downstream task among several.

Sizes span almost three orders of magnitude, from IQFM at about 341k parameters to Radio-FM-XLarge at 115M. Public release is the exception. Confirmed release locations exist only for LWM-Spectro (Hugging Face), EMind (GitHub) and SpectrumFM (GitHub `ChunyuLiu188/SpectrumFM`). IQFM weights are said by a search summary to be linked from the WAVES lab site [UNVERIFIED].

The two "SpectrumFM" preprints come from the same group (Chunyu Liu, Fuhui Zhou et al.) and share the encoder and the objectives. They are two versions of one model: a GLOBECOM 2025 paper and a JSAC paper.

### Cited Findings

**Inventory (IQ or spectrogram input, modulation classification among the tasks)**

| Model | Input | Architecture / size | Pretraining objective | Pretraining data | Downstream tasks | Release |
|---|---|---|---|---|---|---|
| IQFM | raw multi-antenna IQ, frames of 4 channels × 256 samples | ShuffleNetV2 (0.5×) encoder, **about 341k trainable parameters** (body) | contrastive SSL with task-aware augmentations | over-the-air testbed: one USRP X300 transmitter, two synchronized X300 receivers, 5.88 GHz; 5 digital modulations (BPSK, QPSK, PAM4, 16-QAM, 64-QAM) + sine and CW; **1,115,378 samples** (body) | modulation classification, angle of arrival (225 classes), RF fingerprinting, beam prediction | not found |
| SpectrumFM (Zhou et al., JSAC) | IQ | CNN + multi-head self-attention | masked reconstruction + next-slot signal prediction | large-scale IQ data, including RML2018.01A and TechRec according to EMind's related-work section | AMC, wireless technology classification, spectrum sensing, anomaly detection | code on GitHub `ChunyuLiu188/SpectrumFM` |
| SpectrumFM ("Redefining Spectrum Cognition", GLOBECOM 2025; same group, earlier conference version) | IQ | CNN + multi-head self-attention encoder | masked reconstruction + next-slot signal prediction | not retrieved | spectrum sensing, anomaly detection, wireless technology classification (no AMC in the abstract) | not found |
| EMind | IQ, lengths 128-4,096 | Transformer encoder-decoder (body); parameter count not retrieved | masked autoencoding, **75% masking ratio** (body) | **81 million samples from 14 sources**, four scenario types: communication, radar, radio frequency, interference (body, Table II and text) | modulation classification, interference identification, denoising, parameter estimation and others | GitHub `GabrielleTse/EMind` |
| Radio-FM | raw IQ, patch size 8 | Transformer encoder with light decoder; I and Q processed separately with lightweight cross-channel attention; five variants, **Tiny 2.38M to XLarge 114.64M parameters** (body, Table III) | channel-independent masked reconstruction, 60% mask ratio; token-budgeted dynamic batching | 15 datasets (body, Table I), among them the **whole of RML2018.01a (2,555,904 frames)**, HisarMod2019.1, Sig2019-12, HKDD_AMC12/36, DeepRadar2022, WiSig, POWDER, SubGHz, TechRec and TorchSig-generated sets | AMR, radio waveform classification, specific emitter identification, wireless technology recognition, interference identification (15 benchmarks) | not found |
| RFShape | IQ and channel impulse response through one univariate encoder | **7.4M-parameter** encoder (dim 256, 4 layers, 1,024-code codebook) | shape tokenizer with a shape-matching term among its objectives (body; full objective list not extracted) | **synthetic IQ only**, generated in MATLAB: NB-IoT uplink, 5G NTN uplink, 5G terrestrial downlink, all through a 3GPP NTN TDL channel | ten tasks on nine downstream datasets; the modulation task (EDGX dataset) has 37 classes in six families plus a noise class (body) | not found |
| LWM-Spectro | IQ converted to 128 × 128 spectrograms | Transformer, mixture of protocol-specialised experts (three: LTE, WiFi, 5G), lightweight router; 4.8M parameters in total (per RFPrompt) | masked spectrogram modelling + contrastive | 9.2 million IQ spectrograms, WiFi / LTE / 5G, several SNRs and mobility regimes (synthetic) | modulation classification (five schemes: BPSK, QPSK, 16/64/256-QAM, from a "Phoenix" scenario not used in pretraining, 2-256 labelled samples per class) (body); joint SNR / mobility recognition | Hugging Face `wi-lab/lwm-spectro`; README still has a placeholder GitHub link [UNVERIFIED] |
| Multimodal Wireless Foundation Models | raw IQ **and** image-like (spectrogram, CSI) | ViT masked autoencoder, shared encoder, modality-specific embeddings | "masked wireless modelling" | spectrogram set in sub-6 GHz bands + IQ set from a 4-antenna MIMO setup (secondary summary) [UNVERIFIED] | human activity sensing, RF signal classification, 5G NR positioning (image-based); RF device fingerprinting, interference detection / classification (IQ-based) (abstract) | not found |
| LatentWave | spectrograms and CSI | per-channel patch embeddings, stochastic channel sampling | JEPA (prediction of masked regions in latent space) | diverse spectrograms and CSI | RF signal classification, 5G NR positioning, beam prediction, LoS/NLoS classification | not found |

Sources and details for each row:

- **IQFM**: "IQFM: A Wireless Foundational Model for I/Q Streams in AI-Native 6G", Omar Mashaal and Hatem Abou-Zeid (University of Calgary). arXiv v1 7 June 2025, v2 20 June 2025. The arXiv HTML carries the title "Multi-Task Self-Supervised Learning for Generalizable IQ Representations: Toward Foundation Models for AI-Native 6G". The abstract calls it "the first I/Q signal foundational model for wireless communications". It uses a shared encoder, contrastive SSL and four downstream tasks. — [arXiv 2506.06718](https://arxiv.org/abs/2506.06718)
- IQFM's pretraining set is "a multi-channel (MIMO), multi-task raw IQ dataset collected over-the-air using a custom testbed". It holds 1,115,378 labelled samples of shape (4, 2, 256), captured at 1 and 10 MS/s in three outdoor sessions (body). — [arXiv 2506.06718](https://arxiv.org/html/2506.06718v1)
- IQFM's encoder is ShuffleNetV2 (0.5×), "approximately 341k trainable parameters" (body). — [arXiv 2506.06718](https://arxiv.org/html/2506.06718v2)
- **SpectrumFM (1)**: "SpectrumFM: A Foundation Model for Intelligent Spectrum Management", Fuhui Zhou, Chunyu Liu, Hao Zhang, Wei Wu, Qihui Wu, Tony Q. S. Quek, Chan-Byoung Chae. arXiv v1 2 May 2025, v2 15 December 2025, accepted by the **IEEE Journal on Selected Areas in Communications**. It uses a CNN + multi-head self-attention encoder, masked reconstruction plus next-slot prediction, and parameter-efficient fine-tuning. The abstract argues that small-scale models "suffer from notable limitations in recognition accuracy, convergence speed, and generalization". It claims AMC accuracy "up to 12.1%" higher, WTC +9.3%, a spectrum-sensing AUC of 0.97 at −4 dB and anomaly detection better by over 10%. — [arXiv 2505.06256](https://arxiv.org/abs/2505.06256)
- **SpectrumFM (2)**: "SpectrumFM: Redefining Spectrum Cognition via Foundation Modeling", Chunyu Liu, Hao Zhang, Wei Wu, Fuhui Zhou, Qihui Wu, Derrick Wing Kwan Ng, Chan-Byoung Chae. arXiv v1 2 August 2025, v2 10 August 2025; accepted at **IEEE GLOBECOM 2025**. It uses the CNN + MHSA encoder, masked reconstruction and next-slot prediction, and LoRA fine-tuning "adjusting only 2% of the total parameters". The abstract claims +30% detection probability at −4 dB (spectrum sensing), >10% AUC (anomaly detection) and **+9.6%** accuracy (technology classification). It gives no AMC number. — [arXiv 2508.02742](https://arxiv.org/abs/2508.02742)
- **EMind**: "EMind: A Foundation Model for Multi-task Electromagnetic Signals Understanding", Luqing Luo and 13 co-authors (Gui, Liu, Zhang, Zhang, Wang, Guo, Ma, Liu, He, Li, Qiu, Xie, Sun), arXiv 26 August 2025. It is also on OpenReview [UNVERIFIED]. The body describes "a Transformer encoder–decoder architecture" with "an aggressive masking ratio of 75%". Its comparison table lists 14 data sources, lengths 128~4,096 and 81 million samples; the text names four scenarios. The dataset name "EMdata-81M" used in the first draft does **not** appear in the paper and has been dropped. — [arXiv 2508.18785](https://arxiv.org/abs/2508.18785); [OpenReview](https://openreview.net/forum?id=v6byS5Dypp)
- EMind code repository. — [GitHub GabrielleTse/EMind](https://github.com/GabrielleTse/EMind)
- **Radio-FM**: "Radio-FM: A Foundation Model for Radio Signal Representation Learning and Its Applications", Jinchao Zhou, Wupeng Xie, Zhuangzhi Chen, Yao Lu, Qi Xuan, Yun Lin, Guan Gui, arXiv 6 August 2026. It processes the two I/Q channels separately with lightweight attention between them. It is pretrained on 15 datasets and evaluated on 15 downstream benchmarks, among them RML2016.10a, RML2016.10b, RML2022 and RML2018.01a. Pretraining runs 10 epochs at global batch 4,096 and learning rate 2 × 10⁻⁴ (body). Fine-tuning runs a **fixed 25 epochs** at batch 512 and learning rate 1 × 10⁻⁴ (body). The paper compares full fine-tuning and 10/50/100-shot fine-tuning against SpectrumFM and EMind (Tables IV and V); a "from scratch" row was not seen. — [arXiv 2608.05793](https://arxiv.org/abs/2608.05793)
- **RFShape**: "RFShape: An IQ-Pretrained Wireless Foundation Model for Heterogeneous IQ & CIR Representations", Mohammad Cheraghinia, Sebbe Van Der Smissen, Jaron Fontaine, Delia Rico, Eli De Poorter, Adnan Shahid, arXiv 2 November 2026. It decouples the pretrained encoder from the input representation. The 7.4M-parameter encoder is pretrained exclusively on synthetic IQ: NB-IoT uplink, 5G NTN uplink, and 5G terrestrial downlink through an NTN channel. It is evaluated on ten tasks across nine downstream datasets and adapted by IQ linear probe, BitFit, LoRA or tokenizer fine-tuning (body). The abstract reports that representation choice alone moves 23-class radar recognition from 23.0% to 69.5%. — [arXiv 2611.03947](https://arxiv.org/abs/2611.03947)
- **LWM-Spectro**: "LWM-Spectro: A Foundation Model for Wireless Baseband Signal Spectrograms", Namhyun Kim, Sadjad Alikhani and Ahmed Alkhateeb (Arizona State University), arXiv 13 January 2026. It combines masked spectrogram modelling, contrastive learning and a mixture of experts. The abstract says it transfers to modulation classification and joint SNR / mobility recognition and beats deep-learning baselines "in both few-shot and data-rich regimes". The modulation task is five OFDM-subcarrier constellations from an unseen scenario, not RadioML (body). — [arXiv 2601.08780](https://arxiv.org/abs/2601.08780)
- LWM-Spectro was pretrained on 9.2 million I/Q spectrograms covering WiFi, LTE and 5G; a lightweight router selects one expert at inference. — [project site](https://lwm-wireless.net/models/LWM-Spectro/overview); confirmed by RFPrompt's description ([arXiv 2605.03279](https://arxiv.org/abs/2605.03279))
- LWM-Spectro weights are hosted on Hugging Face. — [wi-lab/lwm-spectro](https://huggingface.co/wi-lab/lwm-spectro)
- **Multimodal Wireless Foundation Models**: same title, Ahmed Aboulfotouh and Hatem Abou-Zeid (University of Calgary), arXiv v1 19 November 2025, v2 19 February 2026. It is a ViT-based design with modality-specific embeddings and masked wireless modelling. IQ tokens get learned per-antenna embeddings and 1-D sinusoidal positional embeddings; image-like inputs get 2-D positional embeddings (body). The abstract lists five tasks, three image-based and two IQ-based. — [arXiv 2511.15162](https://arxiv.org/abs/2511.15162)
- **LatentWave**: "LatentWave: JEPA Pretraining for Wireless Foundation Models", Ahmed Mohamed, Ahmed Aboulfotouh, Hatem Abou-Zeid, arXiv v1 4 June 2026, v2 3 October 2026. It has four downstream tasks: RF signal classification, 5G NR positioning, beam prediction and LoS/NLoS classification. The abstract argues that masked input reconstruction "can bias representations toward low-level signal details" and compares against WavesFM pretrained on the same data. It also finds that "frequency masking strongly favors channel-related tasks ... while region masking better preserves discriminability for signal classification". — [arXiv 2606.06373](https://arxiv.org/abs/2606.06373)
- **RFPrompt** (an adaptation study, not a new model): "RFPrompt: Prompt-Based Expert Adaptation of the Large Wireless Model for Modulation Classification", Md Raihan Uddin, Tolunay Seyfi and Fatemeh Afghah (Clemson University), arXiv 5 May 2026. An author's page lists it as accepted at IEEE GLOBECOM 2026 [UNVERIFIED]. It adds learnable deep prompt tokens to the frozen mixture-of-experts LWM backbone, which matches LWM-Spectro's description: 9.2 million spectrograms, three protocol experts, 4.8M parameters. It trains about 255k parameters (0.34%) and "closes over 79% of the frozen-to-PFT gap" (body). — [arXiv 2605.03279](https://arxiv.org/abs/2605.03279); [author page](https://mohammadraihanuddin.github.io/)

**Surveys that map the field**

- "Wireless Foundation Models: State-of-the-Art and Open Challenges", Alonso M. Pacheco Huachaca, Juan J. Rodriguez Rodriguez, Ahmed Aboulfotouh, Nelson L. S. da Fonseca, Carlos A. Astudillo, Hatem Abou-Zeid, arXiv 4 September 2026. It is a systematic review of physical-layer models that sorts the field into five task families: signal recognition and demodulation, channel representation learning, RF sensing and localization, beam management, and spectrum sensing and monitoring.
  - It covers **49 models**: 6 papers in 2024, 23 in 2025 and 20 so far in 2026. Only 12 of the 49 (24.5%) address signal recognition (body).
  - Masked reconstruction is the leading objective in several families. The "7 of 16 models" figure quoted in the first draft is for the **beam-management** family only; for RF sensing it is 15 of 30 (body).
  - The first draft's two counts (16 vs 49) are now reconciled.
  - [arXiv 2609.04707](https://arxiv.org/abs/2609.04707)
- "A Comprehensive Survey of Wireless Foundation Models for AI-Native 6G Networks", Naveed Khan, Besan Al Sbeihi, Maryam Alshehhi, Nasir Saeed, arXiv 9 August 2026, submitted to IEEE Communications Surveys and Tutorials. It organizes the field by architecture, pretraining paradigm and application. Its dataset table describes RadioML as a "Widely adopted benchmark for wireless signal classification" (body). — [arXiv 2608.14694](https://arxiv.org/abs/2608.14694)
- "Foundation Models for Wireless Communications: From PHY Intelligence to Network Autonomy", Le Liang, Jiajia Guo, Jun Zhang, Chan-Byoung Chae, Lu Lu, Shugong Xu, Octavia A. Dobre, Shi Jin, Geoffrey Ye Li, arXiv v1 4 June 2026 (v3 21 October 2026). It organizes the field into adapted pretrained, wireless-native and agentic models. — [arXiv 2606.06239](https://arxiv.org/abs/2606.06239)
- "Wireless Physical-Layer Foundation Models: Architectures, Learning Paradigms, Applications, and Deployment", Mohammad Cheraghinia and eight co-authors, arXiv 20 August 2026. It maps model size to hardware constraints for deployment. — [arXiv 2608.20486](https://arxiv.org/abs/2608.20486)
- "Large Wireless Foundation Models: Stronger over Bigger", Xiang Cheng, Boxun Liu, Xuanyu Liu, Xuesong Cai, arXiv 16 January 2026. It introduces the term LWFM and two routes: reuse general-purpose foundation models, or build wireless-native ones. — [arXiv 2601.10963](https://arxiv.org/abs/2601.10963)
- "Wireless Large AI Model: Shaping the AI-Native Future of 6G and Beyond" (later versions retitled "...Shaping the AI-Empowered Future of 6G and Beyond"), Fenghao Zhu, Xinquan Wang and 23 co-authors (corresponding group at Zhejiang University). Review article, **Science China Information Sciences 2026, 69(11): 211301**; arXiv v1 20 April 2025, v6 9 May 2026. — [arXiv 2504.14653](https://arxiv.org/abs/2504.14653)

### Inferences
- The dominant recipe is "Transformer (or small CNN) + masked reconstruction or contrastive loss + linear probe / LoRA". Architectural novelty is small; the papers differ mainly in **data mix** and **evaluation protocol**. The systematic review says exactly this is what makes them hard to compare (see the generalization question below).
- Sizes span from about 341k parameters (IQFM) through 7.4M (RFShape) and 115M (Radio-FM-XLarge) to the 0.6-8B language or vision-language models of the next-but-one question, all claiming modulation recognition. Only Radio-FM compares several of them on one benchmark (Radio-FM, SpectrumFM and EMind; see the second-pass additions).
- **Relation to the reader's finding 6** (five supervised architectures within about one point on RadioML 2016.10a): Radio-FM's own table puts SpectrumFM, EMind and three Radio-FM sizes on full-label RML2016.10a at 60.95-63.75%. That is the same band as the reader's supervised 62.2% and the 63.24% paper figure. See the additions: this **confirms and extends** finding 6.
- **Relation to finding 7** (a published model reproduced to within 0.03 points only after matching the training budget): release locations are known only for LWM-Spectro, EMind and SpectrumFM, so the reproduction exercise is possible only for these. Radio-FM fine-tunes every model for a fixed 25 epochs, and IQFM trains every adaptation for a fixed 100 epochs. Neither recorded stopping rule was seen, which is the situation finding 7 warns about.

### Gaps
- Parameter counts for EMind, SpectrumFM and the multimodal model were not retrieved.
- Code / weight status for IQFM, Radio-FM, RFShape, LatentWave and the multimodal model could not be determined. "Not found" above means not found, **not** "not released".
- No 2023 IQ-native foundation model was found. The earliest IQ-native entry is IQFM (7 June 2025); self-supervised IQ encoders that are not called foundation models exist from 2022 (SemiAMC; see also the additions).

---

## Which self-supervised or contrastive methods target AMC with few labels, and what label-efficiency numbers do they report?

### Takeaway
Reported few-label numbers are real but modest and not comparable with each other.
- **RadioML 2016.10a.** The best contrastive linear-probe result retrieved is 57.33% with N = 5 labelled samples **per class per SNR**, i.e. 100 labelled frames per class across the 20 SNR labels.
- **RadioML 2018.01A.** A reconstruction-pretrained ViT reaches 68-74% with 10-20% of the labels on a 16-class subset.
- **Foundation-model headlines are in-distribution.** They quote far more dramatic one-shot figures, but on their own testbed data. IQFM's transfer to RML2016 is 38.1% at 50 samples per class, and at 500 samples per class the pretrained encoder with LoRA is level with a supervised network (50.0% vs 49.3%).

### Cited Findings
- **SemiAMC** (context, 2022): "Self-Contrastive Learning based Semi-Supervised Radio Modulation Classification", Dongxin Liu, Peng Wang, Tianshi Wang, Tarek Abdelzaher, arXiv 29 March 2022. An IEEE Xplore version (document 9652914) is listed [UNVERIFIED: venue not checked].
  - **Method.** SimCLR-style pretraining on unlabelled RadioML2016.10a, then a classifier on the frozen encoder.
  - **Label budgets.** It defines the budgets most later papers copy: n = 1, 2, 5 ("1%"), 10, 20, 30, 40, 50 ("10%") labelled samples **per modulation type per SNR**, from 500 training / 250 validation / 250 test frames per type per SNR (body).
  - **Where the gain comes from.** The authors state that "the performance gain of SemiAMC compared with the supervised approach mainly comes from the signals with high SNR" (body).
  - Accuracy values are in figures only.
  - [arXiv 2203.15932](https://arxiv.org/abs/2203.15932); [IEEE Xplore](https://ieeexplore.ieee.org/document/9652914/)
- **Mod-CL**: "Modulation Consistency-based Contrastive Learning for Self-Supervised Automatic Modulation Classification", Chenxu Wang, Shuang Wang, Lirong Han, Xinyu Hu, Hanlin Mo, Hantong Xing, Licheng Jiao, arXiv 12 May 2026. It is evaluated on RadioML 2016.10A and 2016.10B, with five seeds and paired t-tests. Its repository `github.com/FireTracer/Mod-CL` says the code is "under preparation". Positive pairs are different temporal segments of the same signal. N is labelled samples **per class per SNR** (body).
  - **Linear probing on RML2016.10A:** Mod-CL **51.76 ± 0.93% at N = 2 and 57.33 ± 0.48% at N = 5**, against SimCLR 45.52% and 47.95% (body, Table I).
  - **Fine-tuning protocol, N = 2:** Mod-CL 55.91%, SimCLR 49.25%, from scratch 35.75%, i.e. Mod-CL is **6.66 points** above SimCLR (body, Table II). The first draft had put these three fine-tuning figures under linear probing.
  - [arXiv 2605.11875](https://arxiv.org/abs/2605.11875)
- **Reconstruction-driven ViT**: "Enhancing Automatic Modulation Recognition With a Reconstruction-Driven Vision Transformer Under Limited Labels", Hossein Ahmadi, Banafsheh Saffari, Sajjad Emdadi Mahdimahalleh, Mohammad Esmaeil Safari, Aria Ahmadi, arXiv v1 27 August 2025, v2 11 September 2025.
  - **Model.** ViT encoder + light decoder + linear classifier; pretraining reconstructs augmented signals back to the original I/Q.
  - **Data and protocol.** RML2018.01A filtered to 16 modulation classes and SNR −2 to +21 dB, 1,000 frames per class per SNR (220,000 frames), split 70/10/20, five repeats (body).
  - **Results.** Reconstruction-only pretraining reaches **68.21 ± 2% at 10% labels and 73.66 ± 2% at 20% labels** (body, Table 4). The abstract says it "approaches ResNet-level accuracy with only 15-20% labeled data".
  - [arXiv 2508.20193](https://arxiv.org/abs/2508.20193)
- **MAC**: "Multi-representation domain attentive contrastive learning based unsupervised automatic modulation recognition", Yu Li, Xiaoran Shi, Haoyue Tan, Zhenxi Zhang, Xinyao Yang, Feng Zhou, 1 July 2025, Nature Communications 16. It uses inter-domain and intra-domain contrastive learning across several signal representations, with a feature-level domain-attention module.
  - The paper is said to state that "the pretrained representations need a certain number of labeled samples to be activated" in few-shot fine-tuning [UNVERIFIED].
  - A search excerpt attributes to MAC about 79.24% accuracy above 12 dB with 2.44% labelled samples on RML2018.01A. A second-pass web search did not find it, and the figure is not in MCLRL (arXiv 2502.19071), the closest related preprint [UNVERIFIED].
  - [Nature Communications](https://www.nature.com/articles/s41467-025-60921-z); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12218581/)
- **DyCo-CL**: "Geometry-Aware Contrastive Learning for Few-Shot Automatic Modulation Recognition", Guanqun Zhao, Yitong Liu, Jiaxuan Fang, Yufei Mao, Hongwen Yang, arXiv 26 May 2026. It uses virtual adversarial augmentation, a semantic-consistency loss and a Swin backbone, and is evaluated on RML2016.10a and RML2018.01a.
  - Abstract: a **6.27% gain at 1-shot** over prior methods, which is 43.84% at N = 1 on RML2016.10a (body).
  - Body: +7.7% at 10 dB (N = 1) on RML2016.10a, and "a **7.54%** margin for SNR > 6 dB" on RML2018.01a at 10-shot.
  - [arXiv 2605.26600](https://arxiv.org/abs/2605.26600)
- **IET contrastive study**: "Contrastive Self-Supervised Learning Enables Robust and Data-Efficient Automatic Modulation Classification", authors not shown, IET Communications (DOI 10.1049/cmu2.70191) [UNVERIFIED: a second-pass web search did not find this title]. Described as InfoNCE pretraining with signal-specific augmentations and then a lightweight classifier on limited labels; no numbers. — [IET Digital Library](https://digital-library.theiet.org/doi/full/10.1049/cmu2.70191)
- **IQFM, one-shot** (in-distribution testbed data, one labelled sample per class):
  - **Headline.** Modulation accuracy goes from 14.27% to **99.67%** ("∼7×") and angle of arrival from 0.45% to **65.45%** ("∼145×") (abstract and body).
  - **Which encoder.** The 99.67% is the **task-specific** SSL encoder trained with modulation-oriented augmentations. The joint-task IQFM encoder reaches **60.48%** at one label and 95.71% at ten (body, Table III).
  - **The 99.81% figure** is the task-specific encoder at **10** labels per class, not another version of the paper.
  - **The baseline catches up.** The supervised baseline reaches 95.66% at 100 labels and 99.75% at 500.
  - [arXiv 2506.06718](https://arxiv.org/abs/2506.06718)
- **IQFM, out-of-distribution** (v1 abstract and body):
  - 66.9% at one sample per class on RF fingerprinting (2.5× supervised), 52.6% at 50 samples per class on beam prediction (1.2×), and **38.1% at 50 samples per class on RML2016 modulation classification (1.5× supervised)**.
  - On RML2016 at one sample per class: LoRA 17.8%, linear probe 15.6%, supervised 8.8%.
  - RF fingerprinting at one sample per class: LoRA 62.8%, linear probe 66.9%, supervised 26.3%.
  - **The v2 abstract quotes a different operating point.** At **500 samples per class with LoRA: 50.00% on RML2016a against 49.30% supervised**, 94.15% vs 89.53% on beam prediction, and 96.05% vs 96.64% on RF fingerprinting (abstract v2; body: linear probe 40.6% on RML2016 at 500).
  - [arXiv 2506.06718](https://arxiv.org/abs/2506.06718)
- **Radio-FM, few-shot**:
  - The authors claim it "outperforms baselines by over 20% in few-shot regimes", and the XLarge variant dominates "9 of the 15 datasets in the 10-shot regime" (body).
  - **On RML2016.10a SpectrumFM is best at every budget**: 51.01 / 55.14 / 61.23% at 10 / 50 / 100 shots, against Radio-FM-XLarge 47.22 / 53.53 / 56.53% and EMind 42.52 / 47.78 / 51.03% (body, Table V). The authors themselves note that SpectrumFM "perform[s] well on standard modulation sets (e.g., the RML series) at 10-shot".
  - [arXiv 2608.05793](https://arxiv.org/abs/2608.05793)

### Inferences
- **Few labels with SSL vs all labels on RML2016.10a.**
  - The linear-probe numbers (about 52-57% at N = 2-5 per class per SNR, i.e. 40-100 labelled frames per class) and Radio-FM's 100-shot fine-tuning numbers (51-61%) sit only a few points below the fully supervised all-label figures. Those are 56-62% in the reader's finding 6, and 61-64% for full fine-tuning of the foundation models.
  - **Inference:** on this dataset the room between "few labels with SSL" and "all labels" is small.
  - SemiAMC itself says its gain sits at high SNR. Finding 4 shows the label is not an SNR and classes do not share an SNR at one label, so an average over labels mixes classes at very different true SNRs. None of the retrieved SSL papers addresses this.
- **What IQFM's headline measures.** Its headline (99.67% with one label) comes from a task-specific encoder on in-distribution testbed data with five digital modulations; its RML2016 transfer is 38.1% with 50 labels per class. **Inference:** the headline measures separability of the pretraining distribution, not label efficiency on an independent dataset. At 500 labels per class pretraining and supervised training are level (50.0 vs 49.3), so on RML2016 the pretraining advantage vanishes well before the full label set.
- **Weak baselines.** The supervised baselines in the one-shot comparisons are networks trained from scratch on one example per class (14.27% for IQFM; 8.8% on RML2016). **Inference:** that is a weak baseline; a cumulant + SVM or nearest-centroid classifier on hand features at the same label budget is not reported in any retrieved paper and would be the fairer comparison.
- **Relation to finding 9** (the roughly 92% high-SNR ceiling on RML2016.10a is a property of the data): no retrieved SSL or foundation-model result exceeds about 64% overall on RML2016.10a, which is consistent with a data ceiling; no retrieved source states one.

### Gaps
- No retrieved paper gives a clean table of accuracy at exactly 1% and 10% labels on RML2016.10a; SemiAMC defines those budgets but plots them only.
- Seeds and variance are reported by Mod-CL (five seeds), the ViT paper (five repeats) and RFShape (± values); the number of test decisions behind each point is not stated in any of them.
- Whether any SSL-for-AMC paper trains to convergence under a recorded stopping rule (the issue behind finding 7): IQFM uses a fixed 100 epochs, DyCo-CL 50 pretraining epochs, Radio-FM 25 fine-tuning epochs; none states a stopping criterion in what was read.

---

## How are large language models and multimodal models used for modulation classification? What accuracy, and what are the criticisms?

### Takeaway
Four usage patterns exist:
1. **Training-free prompting**, with higher-order statistics written as text.
2. **Reprogramming / fine-tuning** a language model over signal tokens or features.
3. **Vision-language models** fed spectrogram, waveform or constellation images.
4. **Instruction tuning for abstention** on unseen classes.

Accuracies are 70-83% on small synthetic 10-class sets for the prompting line. Fine-tuned VLMs reach about 90% only when picking among **10 candidate labels**; on the full 57-class task the same model reaches 56%, against 53.8% for a CNN trained from scratch.

The criticisms are:
- token cost;
- collapse at very low SNR;
- synthetic-only evaluation;
- the LLM is often a costly classifier head over features a small model could use. The best supervised baseline in the strongest LLM paper is 0.6 points behind.

### Cited Findings
- **Plug-and-Play AMC**: "Plug-and-Play AMC: Context Is King in Training-Free, Open-Set Modulation with LLMs", Mohammad Rostami, Atik Faysal, Reihaneh Gh. Roshan, Huaxia Wang, Nikhil Muralidhar, Yu-Dong Yao. arXiv 6 May 2025; **2025 IEEE 34th WOCC, pp. 345-350** (DOI 10.1109/WOCC63563.2025.11082201).
  - Higher-order statistics and cumulant estimates go into a natural-language prompt with labelled exemplars; there is no training.
  - The data are synthetic: a test set of **2,000 signals**, 10 modulation schemes, noiseless and SNR −10 to +10 dB, with 20 context exemplars (body).
  - The best model, o3-mini (described by the authors as 200B parameters), reaches **69.92% overall and 72.4% "cleaned" under noise**. "Cleaned" means after removing answers that named no modulation (body).
  - 4ASK / 4PAM and CPFSK / OOK are frequently confused.
  - The authors themselves note that the model's scale "raises memory and latency challenges for edge or real-time deployment" (body).
  - Code: `github.com/RU-SIT/context-is-king`.
  - [arXiv 2505.03112](https://arxiv.org/abs/2505.03112)
- **DiSC-AMC**: "Large Language Models Can Perform Automatic Modulation Classification via Discretized Self-supervised Candidate Retrieval" (v1 title "DiSC-AMC: Token- and Parameter-Efficient Discretized Statistics In-Context Automatic Modulation Classification"), same six authors as Plug-and-Play (first author Mohammad Rostami), arXiv v1 30 September 2025, v2 27 March 2026.
  - **Method.** Statistics are discretized into coarse symbolic tokens, and the k most similar labelled exemplars are retrieved with a DINOv2 encoder.
  - **Abstract claims.** A **QLoRA fine-tuned 7B LLM (DeepSeek-R1-Distill-Qwen-7B) reaches 83.0% in-distribution (−10 to +10 dB) and 82.50% out-of-distribution (−11 to −15 dB)** on a 10-class synthetic benchmark, "outperforming supervised baselines". A training-free 7B LLM reaches 71% with a 0.5K-token prompt, against a 200B-parameter baseline needing 2.9K tokens.
  - **The margin is small.** The best supervised baseline is DenoMAE2.0 (86M parameters) at **82.40%**, so the margin is 0.6 points (body, Table I).
  - Code: `github.com/RU-SIT/DiSC-AMC`.
  - [arXiv 2510.00316](https://arxiv.org/abs/2510.00316); [GitHub](https://github.com/RU-SIT/DiSC-AMC)
- **DiSC-AMC's stated limits.**
  - Raw floating-point statistics overwhelm LLMs and consume the token budget; the Plug-and-Play prompt exceeds 2,853 tokens (body).
  - **At −30 dB all configurations "collapse to near-random levels (∼5–10%)"** because the DINOv2 embeddings of featureless constellation diagrams lose structure (body).
  - **Model dependence.** The 7B DeepSeek-R1-Distill-Qwen model under the **Plug-and-Play prompt** scores 5.20%. Gemini-2.5-Flash scores **45.5% with the DiSC-AMC prompt** (1.3K tokens), against 32.5-47.8% for the 32B DeepSeek model under the Plug-and-Play prompt (body, v1 Table I and v2 §VI). The first draft had listed the 45.5% as a baseline; it is DiSC-AMC's own training-free configuration.
  - [arXiv 2510.00316](https://arxiv.org/html/2510.00316v2)
- **RadioLLM**: "RadioLLM: Introducing Large Language Model into Cognitive Radio via Hybrid Prompt and Token Reprogrammings", Shuai Chen, Yong Zu, Zhixi Feng, Shuyuan Yang, Mengchang Li. arXiv v1 28 January 2025, v3 13 May 2025; submitted to IEEE JSAC.
  - It combines Hybrid Prompt and Token Reprogramming (hard prompts carrying expert knowledge + soft prompts) with a Frequency-Attuned Fusion module.
  - The abstract claims better results than baselines "in the majority of testing scenarios". No numbers were extracted.
  - [arXiv 2501.17888](https://arxiv.org/abs/2501.17888)
- **AMR-LLM**: "AMR-LLM: Knowledge-Enhanced Multi-Modal Automatic Modulation Recognition via Large Language Models", Shen Hu, Yuhua Qian, Xinyan Liang, Zikun Jin, Jiaqian Zhang, Jiangfeng Zhang. **IJCAI-26 Main Track, pp. 4367-4375, DOI 10.24963/ijcai.2026/486** (proceedings page, via web search).
  - **Criticism of prior work** (abstract): existing multi-modal AMR methods "struggle to model high-level human prior knowledge", and LLM-based methods mainly use the LLM as a feature extractor.
  - **Claimed results** (abstract): about **5% higher accuracy than state-of-the-art on multiple benchmark datasets**, and state-of-the-art performance with **30% of the data**.
  - Which datasets these are was not seen.
  - The three-module description (physical perception modelling, knowledge enhancement, fusion) and the prompt features (kurtosis, a fourth-order cumulant, PAPR) come from first-pass excerpts [UNVERIFIED].
  - [IJCAI 2026 proceedings](https://ijcai.org/proceedings/2026/486)
- **BioLAMR**: "BioLAMR: A Biomimetically Inspired Large Language Model Adaptation Framework for Automatic Modulation Recognition", authors not shown, 2026, Biomimetics (MDPI) [UNVERIFIED: a second-pass web search found no record of this title]. Said to use GPT-2 Small as the backbone. — [DOI 10.3390/biomimetics11040288](https://doi.org/10.3390/biomimetics11040288)
- **Seeing Radio**: "Seeing Radio: From Zero RF Priors to Explainable Modulation Recognition with Vision Language Models", Hang Zou, Bohao Wang, Yu Tian, Lina Bariah, Chongwen Huang, Samson Lasaulce, Mérouane Debbah. arXiv v1 19 January 2026, v2 15 February 2026.
  - **Benchmark.** IQ streams are rendered as time-series, spectrogram and joint images, giving a **57-class** visual-question-answering benchmark (abstract).
  - **Fine-tuning.** QLoRA (r = 32) on Qwen2.5-VL-7B-Instruct and InternVL3-8B, using 40K samples (about 700 per class) on two A6000 GPUs (body).
  - **The "about 10% to nearly 90%" (abstract) is 10-way multiple choice.** The model picks from 10 candidate labels; the base benchmark is built from noiseless signals, and a separate noise test fine-tunes and tests at 10-50 dB (body).
  - **On all 57 classes:** "a fine-tuned VLM reaches 56% accuracy after only 3 epochs, whereas a CNN baseline trained from scratch requires 30 epochs to reach 53.8%" (body).
  - Per-family accuracies, zero- and few-shot prompts, and out-of-vocabulary tests holding out 4, 8 or 16 classes are reported.
  - [arXiv 2601.13157](https://arxiv.org/abs/2601.13157)
- **RF-Analyzer**: "RF-Analyzer: Can Vision-Language Models Learn RF Understanding from Synthetic Data?", Anis Bara, Lina Bariah, Hang Zou, Brahim Mefgouda, Merouane Debbah, arXiv 6 May 2026.
  - **Setup.** An SDR-to-AI platform (USRP B210, Abu Dhabi) tests RF-GPT, a Qwen2.5-VL model instruction-tuned on synthetic spectrograms, on **live captures** against untuned VLMs.
  - **Scale.** Six scenarios, each captured three times (body). The task is spectrum and technology description, not modulation classification.
  - **Finding** (abstract): synthetic training transfers physical attributes (occupancy, temporal behaviour, SNR) but "does not provide reliable semantic grounding without contextual priors", and breaks in low-SNR regimes.
  - **Authors' recommendations** (body): "RF-GPT's protocol label should be interpreted as a hypothesis rather than a validated classification" in the absence of band context, and "adding low-SNR, narrow-band, and through-material examples to the synthetic dataset" is the path to robustness.
  - [arXiv 2605.04676](https://arxiv.org/abs/2605.04676)
- **OSCAL**: "Teaching Pretrained Language Models to Abstain on Unseen Radio Signals via Complementary Candidate Lists", Ruixiang Zhang, Zinan Zhou, Yezhuo Zhang, Xuanpeng Li, arXiv 30 November 2026. The identifier is valid.
  - **Method.** A frozen pretrained language model (**Qwen3-0.6B-Base**) is adapted to raw waveforms through 40 RF tokens (32 IQ + 8 PSD tokens) initialized by masked reconstruction, plus LoRA. That is 10.4M trainable parameters, 1.7% of 606.7M (body).
  - **Instruction tuning.** It is tuned on candidate lists that either contain the true class or omit it, so the model answers UNKNOWN when the class is absent.
  - **Data and protocols.** **RML22** (Sathyanarayanan et al., 2023; 11 classes, 128-sample frames, 0-20 dB subset), four nested open-set protocols holding out 2-5 classes, 18 baselines, including Plug-and-Play and DiSC-AMC (abstract and body).
  - **Claim** (abstract): language pretraining "converts partial-list abstention from a shortcut into unseen-class transfer".
  - **Modulation proximity governs rejection:** "routing absorption follows modulation physics". On the u3 protocol **98.8% of unseen 8PSK waveforms are absorbed by QPSK**, and their per-class AUROC falls to 46.99 (body).
  - [arXiv 2611.40870](https://arxiv.org/abs/2611.40870v1)

### Inferences
- **Information bound in the prompting line.** The language model sees only hand-computed statistics (cumulants, kurtosis, PAPR). **Inference:** its information is bounded by those features, so the right baseline is a small classifier (SVM, k-NN) on the same discretized features. Neither Plug-and-Play nor DiSC-AMC reports such a baseline in what was read. DiSC-AMC's supervised baselines are Transformer autoencoders (DenoMAE, DenoMAE2.0, NMformer), and DiSC-AMC beats the best of them by 0.6 points.
- **Not comparable with RadioML.** The prompting papers use 10 synthetic classes and SNR down to −10 or −15 dB; 70-83% there is not comparable to RadioML numbers. No retrieved paper reports these methods on RadioML 2016.10a. DiSC-AMC reports RML2018.01a only as an out-of-distribution test (see the additions).
- **Relation to finding 3** (unseen modulations land in their own family): OSCAL **confirms** it from the LLM side. Unseen classes are absorbed by their nearest known neighbour in modulation space (8PSK → QPSK at 98.8%), on an RML2016-style dataset (RML22). Seeing Radio scores family-level accuracy separately. Neither reports a leave-one-class-out family count that could be compared directly with 16 of 24.
- **Relation to finding 8** (networks share errors, fusion gains little): the statistics-to-LLM and spectrogram-to-VLM pipelines use different inputs from an IQ network. **Inference:** they are candidates for a local detector whose errors are less correlated with the IQ networks'. The one retrieved direct comparison, VLM vs CNN on spectrum heatmaps (2604.03774, see the additions), finds task-dependent complementarity; no paper measures error correlation between an LLM- or VLM-based classifier and a conventional one on modulation.
- **Name collision.** "LLM4AMC" (Xinyu Pan, Boxun Liu, Xiang Cheng, Chen Chen, arXiv 24 November 2025) is about adaptive modulation and coding, not modulation classification. — [arXiv 2511.18690](https://arxiv.org/abs/2511.18690)

### Gaps
- Accuracy tables for RadioLLM, AMR-LLM and BioLAMR were not read.
- No peer-reviewed critical evaluation ("do LLMs add anything over the features?") was found for AMC specifically; the criticisms above come from competing method papers and from RF-Analyzer.
- Agent-style systems (an LLM calling signal-processing tools) for modulation classification: nothing retrieved. The agentic line in 2606.06239 concerns resource allocation, not recognition.

---

## Is there evidence that pretrained or foundation models generalize across datasets, sampling rates, channels or hardware better than supervised models? Evidence against?

### Takeaway
The evidence is still thin, but the second pass found the first **direct** measurements, and they mostly cut against the claim.
- **"Observations Drift" (NeurIPS 2026).** Two published IQ foundation models (EMind, SpectrumFM) have embeddings that **cluster by dataset and sampling rate rather than by modulation**. Dataset identity is more linearly decodable from them than modulation. A standard encoder loses 35-45 points when tested at a sampling rate it was not trained on.
- **Radio-FM's own table.** Three foundation models fine-tuned on full RML2016.10a land at 61-64%, the same band as supervised networks.
- **IQFM.** On RML2016 its advantage over a supervised network vanishes at 500 labels per class.
- **Evidence in favour** is mostly authors' few-shot and in-distribution claims.

### Cited Findings

**Evidence offered in favour**
- RFPrompt reports that prompt-based adaptation of the frozen LWM "consistently improves robustness under distribution shift and limited supervision, particularly on real-world over-the-air IQ data" (abstract).
  - Datasets: an IEEE Dataport SDR capture of LTE / 5G NR / WiFi (five classes, low shift), and a "Real-World IQ" over-the-air set with seven modulation and traffic classes (body).
  - RFPrompt "consistently outperforms conventional baselines trained from scratch across all shot budgets" (body).
  - A WizWand listing shows about 74 / 83.3 / 82 on three IQ sets with unreadable column labels [UNVERIFIED].
  - [arXiv 2605.03279](https://arxiv.org/abs/2605.03279)
- IQFM's frozen encoder beats a supervised model trained on the same few labels on three datasets it was not pretrained on (2.5×, 1.2×, 1.5× at the budgets given above). — [arXiv 2506.06718](https://arxiv.org/abs/2506.06718)
- Radio-FM reports state of the art on 13 of 15 benchmarks (abstract); its contributions list says 12 tasks (body), an internal inconsistency. It claims "clear scaling behavior from Tiny to XLarge" (body). — [arXiv 2608.05793](https://arxiv.org/abs/2608.05793)
- LWM-Spectro reports gains over deep-learning baselines in few-shot and data-rich settings (abstract); its modulation test scenario is not used in pretraining (body). — [arXiv 2601.08780](https://arxiv.org/abs/2601.08780)
- "Observations Drift, Structures Remain: Structural Pretraining with Time Alignment for Electromagnetic Signals", Wenjin Gui, Junyu Shen, Haibo Xu, Yuchuang Sun, Luqing Luo, Wupeng Xie, Qian Huang, Fengxiang Wang, Yangang Sun, Maosong Sun, arXiv 11 November 2026, **accepted at NeurIPS 2026**.
  - **Method.** It maps token positions to sampling-rate-normalized physical time (RoPE-fs) and predicts masked discrete "structural units" instead of waveform values.
  - **Claim.** The goal is that "same-structure signals should remain close across datasets or sampling rates". It improves full-supervision and few-shot adaptation over existing pretraining baselines (abstract), and recovers part of the sampling-rate loss (numbers under the additions).
  - [arXiv 2611.15566](https://arxiv.org/abs/2611.15566)

**Evidence against, or qualifying**
- **The systematic review** (Pacheco Huachaca et al.):
  - Current wireless foundation models "provide increasing evidence of reusable wireless representations, but this evidence varies considerably across task families and evaluation settings" (abstract).
  - "Differences in datasets, modalities, architectures, pretraining objectives, adaptation protocols, and distribution shifts make it difficult to determine which design choices drive transfer" (abstract).
  - "task count alone is a weak signal of foundation-model generality" (body).
  - "strong OOD evidence remains limited: many works show useful transfer on familiar data sources or partial shifts" (body).
  - Progress needs "controlled and comparable evaluation protocols, and clearer attribution of gains to the learned representation itself" (body).
  - [arXiv 2609.04707](https://arxiv.org/html/2609.04707v1)
- IQFM on RML2016: 38.1% at 50 labelled samples per class, and **50.0% against 49.3% for supervised training at 500 per class**: the pretraining gain is gone by 500 labels. — [arXiv 2506.06718](https://arxiv.org/abs/2506.06718)
- RFShape: a frozen linear probe on the tokenizer embedding reaches **96.4 ± 0.2% on the modulation family but 45.4 ± 0.8% on the exact class** (37 classes in 6 families + noise).
  - **Unfreezing the tokenizer raises the exact class only to 50.0 ± 0.9%**, with the family at 96.9 ± 0.2%.
  - The authors conclude that frozen features solve the family "but determining the specific modulation order requires further model adaptation".
  - Among families, QAM and PAM have the lowest per-family F1 (body).
  - [arXiv 2611.03947](https://arxiv.org/abs/2611.03947)
- "Observations Drift" diagnoses the standard recipe. Reconstruction over mixed observations makes "observation-specific appearances and sampling coordinates easier to reconstruct than stable signal structures, inducing observational shortcuts"; the authors call this "observation-biased pretraining" (abstract). Measured on EMind and SpectrumFM:
  - embeddings "cluster predominantly by observation conditions rather than modulation structures";
  - same-structure / different-observation cosine similarity is **lower** than different-structure / same-observation similarity;
  - "dataset identity is highly separable in the pretrained representations, with higher prediction accuracy than modulation identity" (body, §3.2).
  - [arXiv 2611.15566](https://arxiv.org/abs/2611.15566)
- LatentWave makes the same diagnosis for spectrograms: masked input reconstruction "can bias representations toward low-level signal details". — [arXiv 2606.06373](https://arxiv.org/abs/2606.06373)
- RF-Analyzer: a VLM trained on synthetic spectrograms transfers physical measurements to live SDR captures, but not semantic interpretation, and it breaks at low SNR (six scenarios, three captures each). — [arXiv 2605.04676](https://arxiv.org/abs/2605.04676)
- "Scaling of Wireless Foundation Models via Representation Diversity and Multi-Branch Architectures", Ahmed Mohamed, Ahmed Aboulfotouh and Hatem Abou-Zeid, arXiv 3 October 2026.
  - Gains from scaling model capacity are "less consistent in wireless self-supervised learning when pretraining data are limited".
  - Fusing frozen encoders trained with reconstructive, predictive and contrastive objectives "outperforms the evaluated single-objective encoders on all six tasks while using roughly one-third of their parameters".
  - A multi-branch encoder "retains much of the fusion benefit within a single-encoder parameter budget".
  - Much of the added benefit lies "in components orthogonal to the reconstruction representation subspace" (abstract).
  - The data are spectrogram and CSI, not IQ modulation.
  - [arXiv 2610.04289](https://arxiv.org/abs/2610.04289)
- The Khan et al. survey on distribution shift: "Although large-scale pre-training improves representation learning, it cannot completely eliminate the performance degradation caused by distribution shifts between the pre-training and deployment environments" (body). It calls non-stationarity "an even more fundamental challenge" (body). Wireless lacks "standardized datasets of comparable scale and diversity" (body). The two quotations given in the first draft ("simply increasing dataset size is insufficient..." and "may not capture real-world complexity") were **not found** in the paper and have been replaced. — [arXiv 2608.14694](https://arxiv.org/html/2608.14694v1)

### Inferences
- **Confirms and extends finding 1** (the 2018-to-generator gap was traced by intervention to the spectral envelope, i.e. pulse shape and oversampling).
  - "Observation-biased pretraining" is the same idea stated for self-supervised models, and it is now **measured**: two released IQ foundation models encode the source dataset and sampling rate more strongly than the modulation, and a single-rate encoder loses 35-45 points at an unseen rate.
  - The paper's cure (resampling to physical time) is a cousin of whitening: both remove an observation-dependent nuisance before the model sees it.
  - **Inference:** masked-reconstruction pretraining learns the envelope / rate shortcut at least as strongly as supervised training. An intervention like the reader's (whiten, then re-test) has not been run on a pretrained encoder in anything retrieved.
- **Relation to finding 2** (on RadioML 2016.10a the gap is small and ordinary augmentation closes it).
  - No retrieved foundation-model paper reports a "no method / augmentation / pretrained" comparison on one pair of domains.
  - "Observations Drift" shows multi-rate **augmentation** recovering only part of the sampling-rate loss (23.6 → 31.0% on RML16A against 58.5% at the seen rate), with physical-time alignment recovering more (37.9%).
  - That is a shift the reader's augmentation set (rotation, flip, noise) does not include. **Inference:** augmentation closes a gap only when it spans the nuisance that causes it.
- **Confirms and extends finding 3.** RFShape's 96.4% family vs 45.4% class, and OSCAL's 98.8% absorption of unseen 8PSK into QPSK, are the same structure seen from the representation side: family is linearly available, order is not.
- **Possible tension with finding 5** (QAM16 vs QAM64 errors at high SNR are set by symbols per frame; more SNR does not help).
  - RFShape attributes the order failure to insufficient adaptation, but its own tokenizer fine-tuning gains only 4.6 points (45.4 → 50.0).
  - Finding 5 suggests part of it is an information limit of the frame length that no adaptation removes. The frame length of the EDGX dataset was not extracted, so the two explanations cannot be separated from the literature alone. *(inference)*
- **Relation to finding 6.** Radio-FM's full-fine-tuning table on RML2016.10a (Base 63.50, Large 63.24, XLarge 63.32%; 17M to 115M parameters) shows no scaling on this dataset. It also places all three pretrained families within about 3 points of each other and of supervised models; the details are under the additions. This agrees with Mohamed et al. that capacity scaling is inconsistent when data are limited, and with the reader's finding that architecture moves RadioML 2016.10a accuracy by about a point.
- **Sampling rate as an explicit test axis.** "Observations Drift" is now the one retrieved study that varies it for a pretrained encoder (resampling factors on RML16A/B/C and RML18A).

### Gaps
- RFPrompt's over-the-air numbers, and whether a supervised-from-scratch model with the same labels does worse at each budget, were not extracted as numbers.
- No head-to-head "foundation model vs well-trained supervised model, train on dataset A, test on dataset B without target labels" table for modulation classification was found. Radio-FM and IQFM always fine-tune on the target dataset.
- Hardware (receiver-to-receiver) generalization for modulation classification with pretrained models: nothing retrieved. RFShape evaluates cross-receiver splits for WiSig fingerprinting only.
- **General-purpose time-series foundation models (MOMENT, Chronos) on IQ: no RF study found.** The first pass ran one query and the second pass ran two arXiv searches. The only related items were non-RF benchmarks:
  - one reports that fine-tuned MOMENT adapts better to complex multivariate data "but requiring exponentially higher computational cost" [UNVERIFIED] ([multivariate TSC evaluation](https://www.researchgate.net/publication/392760978_An_Empirical_Evaluation_of_Foundation_Models_for_Multivariate_Time_Series_Classification));
  - another, on motor-fault diagnosis, reports that MOMENT "still fails to surpass feature-engineered pipelines" [UNVERIFIED] ([IEEE Xplore 11506370](https://ieeexplore.ieee.org/document/11506370/)).
  - Neither is evidence about radio signals.

---

## What compute do these need, and what is feasible with a single GPU?

### Takeaway
GPU-hours are still almost never reported, but the second pass found the hardware and sizes for several models:
- RFShape is evaluated on one RTX 5080.
- RIS-MAE is trained on one A100.
- Seeing Radio fine-tunes 7-8B VLMs on two A6000s.
- OSCAL trains 10.4M LoRA parameters on a 0.6B language model.
- Radio-FM ranges from 2.4M to 115M parameters.
- IQFM's encoder has about 341k parameters.

The IQ-native encoders and every adaptation method used (linear probe, LoRA, BitFit, prompt tokens) fit on one GPU; only pretraining at EMind or Radio-FM-XLarge scale does not.

### Cited Findings
- **RFShape:** 7.4M-parameter encoder (dim 256, four layers); all experiments on "one NVIDIA RTX 5080 graphics processing unit (GPU) and a 24-thread central processing unit (CPU)"; adapted by linear probe, LoRA, BitFit or tokenizer fine-tuning (body). — [arXiv 2611.03947](https://arxiv.org/abs/2611.03947)
- **IQFM:** about 341k trainable parameters; adaptation by linear probing and rank-1 LoRA, 100 epochs (body). — [arXiv 2506.06718](https://arxiv.org/abs/2506.06718)
- **SpectrumFM (2508.02742):** LoRA fine-tuning updates "only 2% of the total parameters". — [arXiv 2508.02742](https://arxiv.org/abs/2508.02742)
- **RFPrompt:** frozen 4.8M-parameter LWM; about 255k trainable parameters (0.34%) including router and head (body). — [arXiv 2605.03279](https://arxiv.org/abs/2605.03279)
- **Radio-FM:** variants of 2.38M, 6.79M, 17.39M, 51.71M and 114.64M parameters (0.49-26.26 GFLOPs at length 1,024). Pretraining: 10 epochs, global batch 4,096. Fine-tuning: 25 epochs, batch 512, learning rate 1 × 10⁻⁴ (body). — [arXiv 2608.05793](https://arxiv.org/abs/2608.05793)
- **Data scale at the large end:** EMind 81 million samples (body); Radio-FM at least 19.9 million pretraining frames (sum of the 13 Table I entries read, two not extracted; WiSig alone is 9.98M; arithmetic); LWM-Spectro 9.2 million spectrograms. — [arXiv 2508.18785](https://arxiv.org/abs/2508.18785); [arXiv 2608.05793](https://arxiv.org/abs/2608.05793); [LWM-Spectro site](https://lwm-wireless.net/models/LWM-Spectro/overview)
- **Language-model line:**
  - DiSC-AMC QLoRA-fine-tunes a 7B model.
  - Seeing Radio QLoRA-fine-tunes Qwen2.5-VL-7B and InternVL3-8B on two A6000 GPUs (body).
  - OSCAL keeps Qwen3-0.6B-Base frozen and trains 10.4M parameters in BF16 (body).
  - The training-free variants need only inference, but 0.5K-2.9K tokens per decision.
  - [arXiv 2510.00316](https://arxiv.org/abs/2510.00316); [arXiv 2601.13157](https://arxiv.org/abs/2601.13157); [arXiv 2611.40870](https://arxiv.org/abs/2611.40870)
- **Deployment cost is named as an open obstacle:**
  - "efficient edge deployment" (Khan et al., abstract);
  - "real-time deployment" (Liang et al., contributions list in the body);
  - the systematic review asks that future evaluations report "latency, memory usage, trainable parameters, and adaptation time" (body).
  - [arXiv 2608.14694](https://arxiv.org/abs/2608.14694); [arXiv 2606.06239](https://arxiv.org/abs/2606.06239); [arXiv 2609.04707](https://arxiv.org/abs/2609.04707)

### Inferences
- **Feasible on one GPU (8 GB laptop or Colab):**
  - linear probing and LoRA on any encoder up to a few tens of millions of parameters;
  - contrastive or masked pretraining of a sub-10M-parameter encoder on RadioML-scale data (10^5-10^6 frames of 128-1024 samples);
  - pretraining on self-generated synthetic IQ at RFShape's scale. RFShape (one consumer GPU) and IQFM (341k parameters) are existence proofs that a useful encoder can be this small.
- **Feasible on one A100 with care:**
  - LoRA / QLoRA fine-tuning or quantized inference of a 7B language or vision-language model; Seeing Radio used two 48 GB cards;
  - a 0.6B frozen language model as in OSCAL fits easily;
  - training-free prompting needs no training but costs one long prompt per decision, which limits the number of decisions that can be put behind each plotted point.
- **Not feasible:** reproducing EMind-scale (81M samples) or Radio-FM-XLarge pretraining.
- **The decision count is the main cost.** A test set of 42,000 decisions (the reader's four-class setting) through a 7B model at 0.5K tokens per decision is about 21 million prompt tokens: possible, but it is the experiment's main cost. Plug-and-Play's whole test set was 2,000 decisions. *(inference, arithmetic only)*

### Gaps
- GPU-hours, wall-clock and energy for pretraining: not reported in anything read.
- Parameter counts for EMind and SpectrumFM: not retrieved.
- Whether any paper reports the cost of the supervised baseline it compares against: only Seeing Radio compares training epochs (3 vs 30).

---

## What open problems do the authors name: tokenization of IQ, sample-rate and bandwidth invariance, evaluation standards, data scale, synthetic versus real pretraining data?

### Takeaway
The surveys agree on three problems: no standard benchmark or protocol, too little evidence under distribution shift, and dependence on synthetic or non-public data. The method papers add two more specific ones: reconstruction objectives learn observation-specific detail (now measured as dataset / sampling-rate clustering), and tokenization of IQ is unsettled. Sample-rate invariance is named, and now measured, by one paper.

### Cited Findings
- **Evaluation standards / attribution.** Progress requires "controlled and comparable evaluation protocols, and clearer attribution of gains to the learned representation itself". Benchmarks should "systematically test reuse across meaningfully different" conditions, and "task count alone is a weak signal of foundation-model generality". Of the multi-task PHY models: "none of the surveyed works report ablations that separate gains due to the shared representation from gains due to task-specific conditioning or context injection." — Pacheco Huachaca et al., [arXiv 2609.04707](https://arxiv.org/html/2609.04707v1)
- **Evaluation under distribution shift is limited.** "Strong OOD evidence remains limited"; OOD evaluation "should separate downstream data from pretraining data along a major wireless factor". — Pacheco Huachaca et al., [arXiv 2609.04707](https://arxiv.org/html/2609.04707v1)
- **Dataset reuse and access.** Of 66 dataset entries, 30 (45.5%) are used for both pretraining and fine-tuning / evaluation, and only 22 (33.3%) are explicitly public; synthetic and real are nearly balanced (33 vs 31). — Pacheco Huachaca et al., [arXiv 2609.04707](https://arxiv.org/html/2609.04707v1)
- **No standardized datasets.** Wireless communications "lack standardized datasets of comparable scale and diversity". — Khan et al., [arXiv 2608.14694](https://arxiv.org/html/2608.14694v1)
- **Distribution shift is not removed by scale.** Large-scale pretraining "cannot completely eliminate the performance degradation caused by distribution shifts". — Khan et al., [arXiv 2608.14694](https://arxiv.org/html/2608.14694v1)
- **Scale vs objective diversity.** How the benefit of combining objectives changes with larger pretraining corpora is left open. — Mohamed et al., [arXiv 2610.04289](https://arxiv.org/abs/2610.04289)
- **Tokenization.** [UNVERIFIED] Physics-informed tokenization and complex-valued embeddings are proposed to close the gap between signals and language-style models. The second pass did not find this wording in 2606.06239. — [arXiv 2606.06239](https://arxiv.org/abs/2606.06239)
- **Tokenization and masking over size.** Physics-aware tokenization and masking "may matter more than raw model size" (exact wording [UNVERIFIED]; not found in a second-pass search of the full text). — [arXiv 2608.20486](https://arxiv.org/abs/2608.20486)
- **Tokenization for LLMs.** Floating-point statistics overwhelm language models and consume the token budget; discretization is the proposed fix (DiSC-AMC). Dense signal encoding makes token cost "grow with observation length", while fixed-resolution compression "may discard short-duration or localized signal evidence" (BATok). — [arXiv 2510.00316](https://arxiv.org/abs/2510.00316); [arXiv 2610.12142](https://arxiv.org/abs/2610.12142)
- **Pretraining objective.** Masked reconstruction biases representations toward low-level signal detail (LatentWave) and observation-specific predictability (Observations Drift); masking geometry itself is a task-dependent inductive bias (LatentWave). — [arXiv 2606.06373](https://arxiv.org/abs/2606.06373); [arXiv 2611.15566](https://arxiv.org/abs/2611.15566)
- **Sampling-rate consistency.** Same-structure signals should stay close across datasets or sampling rates; positions should be aligned to physical time. — [arXiv 2611.15566](https://arxiv.org/abs/2611.15566)
- **Fine-grained classes.** Modulation order is not recoverable from frozen features and "requires further model adaptation". — RFShape, [arXiv 2611.03947](https://arxiv.org/abs/2611.03947)
- **Open challenges listed by Liang et al.:** "wireless-native pre-training, real-time deployment, dataset and benchmark construction, trustworthy agentic reasoning, and cross-layer foundation-model design". — [arXiv 2606.06239](https://arxiv.org/abs/2606.06239)
- **Efficient adaptation and real-world deployment; edge deployment.** — [arXiv 2609.04707](https://arxiv.org/abs/2609.04707); [arXiv 2608.14694](https://arxiv.org/abs/2608.14694)
- **Non-stationarity of the wireless environment.** — [arXiv 2608.14694](https://arxiv.org/html/2608.14694v1)
- **Synthetic-to-real for language models.** Synthetic-trained VLMs lack semantic grounding on live captures; protocol labels are "a hypothesis rather than a validated classification" without band context; add low-SNR, narrow-band examples. — RF-Analyzer, [arXiv 2605.04676](https://arxiv.org/abs/2605.04676)
- **Role of the LLM.** Prior methods use the LLM as a feature extractor and do not model human prior knowledge. — AMR-LLM, [IJCAI 2026](https://ijcai.org/proceedings/2026/486)

### Inferences
- The surveys' "no comparable protocol" complaint is the foundation-model version of what the reader already found for supervised models: under one protocol, five published architectures collapse to within about a point (finding 6), and an under-trained run reports a floor (finding 7).
- **Samples-per-symbol invariance.** Bandwidth and samples-per-symbol invariance had been treated as a tokenization or resampling detail; "Observations Drift" now measures it as an axis. Given finding 1, it deserves to be an explicit test on the reader's domains.
- **Label validity and data ceilings.** None of the retrieved open-problem lists mentions the **validity of benchmark labels** (finding 4) or **dataset-inherent ceilings** (finding 9). RML2016.10a and RML2018.01a are used as downstream benchmarks by Radio-FM, IQFM, EMind, DyCo-CL, Mod-CL and the SSL papers.
- **Train-test overlap.** The review's 30-of-66 reuse statistic has a concrete instance: Radio-FM pretrains on all 2,555,904 frames of RML2018.01a and then reports RML2018.01a as a downstream benchmark. Its RML2018.01a gains are therefore not transfer results. *(inference)*

### Gaps
- What the JSAC / TCCN / TWC special issues on large AI models say: not retrieved.
- Whether any author quantifies the synthetic-versus-real pretraining trade-off for modulation classification (RFShape is synthetic-only, IQFM is over-the-air-only): no direct comparison retrieved.

---

## Unconfirmed leads

**(a) Title and URL appeared in search results; the second pass confirmed title, authors and date with the abstract page.** Content is summarized only where it is used elsewhere in these notes.

- "6G WavesFM: A Foundation Model for Sensing, Communication, and Localization", Aboulfotouh, Mohammed, Abou-Zeid, 18 April 2025. Used as the baseline in LatentWave. — [arXiv 2504.14100](https://arxiv.org/abs/2504.14100)
- "Building 6G Radio Foundation Models with Transformer Architectures", Aboulfotouh, Eshaghbeigi, Abou-Zeid, 15 November 2024. — [arXiv 2411.09996](https://arxiv.org/abs/2411.09996)
- "A Unified Foundation Model for Wireless Technology Recognition and Localization", Cheraghinia, De Poorter, Fontaine, Debbah, Shahid, v1 26 May 2025, v2 19 September 2025. — [arXiv 2505.19390](https://arxiv.org/abs/2505.19390)
- "Fast Wireless Foundation Models with Early-Exits", Omar Mashaal and Hatem Abou-Zeid, 28 June 2026. — [arXiv 2606.29640](https://arxiv.org/abs/2606.29640)
- "Physics Equivariance for Robust Generalization in Wireless Foundation Model", Haoyu Wang, Xigang Gao, Zhi Sun, Zhaocheng Wang, 27 June 2026. CSI tasks. The abstract says "simply scaling model parameters and CSI samples does not necessarily yield robust and generalizable models" and that a vanilla WFM "fails to reliably acquire such equivariance even with a large number of model parameters and training samples". — [arXiv 2606.28847](https://arxiv.org/abs/2606.28847)
- "WiFo-D: Wireless Foundation Model Based on Discrete Representations", Xinyu Pan, Boxun Liu, Chen Chen, Xiang Cheng, 19 November 2026 (CSI). — [arXiv 2611.25378](https://arxiv.org/abs/2611.25378)
- "Beyond Channel Data: Configuration-Enriched Radio Foundation Models", Vasudevan et al., 23 October 2026, submitted to ICC 2027. — [arXiv 2610.32542](https://arxiv.org/abs/2610.32542)
- "LEMMO: A Large Electromagnetic Model leveraging Pretrained LLMs for Million-Sample Signal Understanding", Mingkai Li et al., 6 November 2026. See the additions. — [arXiv 2611.09476](https://arxiv.org/abs/2611.09476)
- "PReD: An LLM-based Foundation Multimodal Model for Electromagnetic Perception, Recognition, and Decision", Zehua Han et al. (16 authors), v1 30 March 2026. See the additions. — [arXiv 2603.28183](https://arxiv.org/abs/2603.28183)
- "Instruction-Conditioned Electromagnetic Spectrum Understanding via Budget-Adaptive Signal Tokenization", Lei Zhai, Zhihao Chang, Shuyuan Yang, Zhixi Feng, 8 October 2026. See the additions. — [arXiv 2610.12142](https://arxiv.org/abs/2610.12142)
- "When Does Multimodal AI Help? Diagnostic Complementarity of Vision-Language Models and CNNs for Spectrum Management in Satellite-Terrestrial Networks", Yuanhang Li, 4 April 2026. See the additions. — [arXiv 2604.03774](https://arxiv.org/abs/2604.03774)
- "LLM-AUG: Robust Wireless Data Augmentation with In-Context Learning in Large Language Models", Pranshav Gajjar, Manan Tiwari, Sayanta Seth, Vijay K. Shah, 20 April 2026. See the additions. — [arXiv 2604.17770](https://arxiv.org/abs/2604.17770)
- "Federated Self-Supervised Modulation Classification under Non-IID and Imbalanced Data" (title corrected), Usman Akram, Yiyue Chen, Haris Vikalo, v1 6 October 2025, v2 15 August 2026. Triplet-loss self-supervision of a dilated CNN encoder across clients, local SVMs on few labels; synthetic and over-the-air data. — [arXiv 2510.04927](https://arxiv.org/abs/2510.04927)
- "ModFus-DM: Explore the Representation in Modulated Signal Diffusion Generated Models", Haoyue Tan, Yu Li, Zhenxi Zhang, Xiaoran Shi, Feng Zhou, 3 August 2025. — [arXiv 2508.01719](https://arxiv.org/abs/2508.01719)
- [UNVERIFIED] "Towards cross-domain few-shot modulation classification: a feature transformation graph neural network approach". — [PMC12979580](https://pmc.ncbi.nlm.nih.gov/articles/PMC12979580/)
- [UNVERIFIED] "A Transformer-Based Contrastive Semi-Supervised Learning Framework for Automatic Modulation Recognition". — [ResearchGate](https://www.researchgate.net/publication/369837158_A_Transformer-based_Contrastive_Semi-Supervised_Learning_Framework_for_Automatic_Modulation_Recognition)
- "AI/ML-Based Automatic Modulation Recognition: Recent Trends and Future Possibilities", Elaheh Jafarigol et al., v1 7 February 2025, v2 18 February 2025. — [arXiv 2502.05315](https://arxiv.org/abs/2502.05315)
- "Towards channel foundation models (CFMs): Motivations, methodologies and opportunities", Jun Jiang, Yuan Gao, Xinyi Wu, Shugong Xu, v1 18 July 2025, v5 14 October 2026. — [arXiv 2507.13637](https://arxiv.org/abs/2507.13637)

*Removed in the second pass:* "Mixture-of-Experts Transformer for Automatic Modulation Recognition" (arXiv 2606.09085) is **withdrawn**: "This preprint is withdrawn by the authors. The manuscript needs major revision and will be resubmitted later" (arXiv comment on v2, 10 September 2026).

**(b) Believed to exist in the first pass; status after the second pass.**

- **Found:** the original "Large Wireless Model (LWM): A Foundation Model for Wireless Channels", Sadjad Alikhani, Gouranga Charan, Ahmed Alkhateeb, v1 13 November 2024, v2 7 April 2025. — [arXiv 2411.08872](https://arxiv.org/abs/2411.08872)
- **Found:** the standalone RF-GPT paper (see the additions). — [arXiv 2602.14833](https://arxiv.org/abs/2602.14833)
- **Found:** per-model full-fine-tuning numbers on RML2016.10a for SpectrumFM, EMind and Radio-FM, in Radio-FM's Table IV (see the additions). The first draft's "62.14 for EMind" excerpt from 2611.15566 was not checked and is superseded.
- [UNVERIFIED] Public WavesFM weights (Hugging Face or GitHub).
- [UNVERIFIED] An evaluation of MOMENT, Chronos or another general time-series foundation model on IQ modulation data. Three targeted queries across both passes returned no such study.

---

## Open problems and under-explored questions

Stated by authors:

1. **Transfer gains are not attributed.** Differences in data, modality, architecture, objective, adaptation protocol and shift make it impossible to say which design choice produces transfer; among the multi-task PHY models, no surveyed work separates representation gains from task-conditioning gains. — Pacheco Huachaca et al. ([arXiv 2609.04707](https://arxiv.org/abs/2609.04707))
2. **Evaluation under distribution shift is limited; task count is a weak signal of generality.** — Pacheco Huachaca et al. ([arXiv 2609.04707](https://arxiv.org/abs/2609.04707))
3. **No standardized datasets or benchmark suite.** — Khan et al. ([arXiv 2608.14694](https://arxiv.org/abs/2608.14694)); Liang et al. ([arXiv 2606.06239](https://arxiv.org/abs/2606.06239))
4. **Pretraining cannot remove degradation under distribution shift; datasets lack scale and diversity.** — Khan et al. ([arXiv 2608.14694](https://arxiv.org/abs/2608.14694))
5. **Synthetic-trained language models do not ground semantics on live signals.** — Bara et al., RF-Analyzer ([arXiv 2605.04676](https://arxiv.org/abs/2605.04676))
6. **Masked reconstruction learns low-level, observation-specific detail.** — LatentWave ([arXiv 2606.06373](https://arxiv.org/abs/2606.06373)); Observations Drift ([arXiv 2611.15566](https://arxiv.org/abs/2611.15566))
7. **Consistency across sampling rates and datasets.** — Observations Drift ([arXiv 2611.15566](https://arxiv.org/abs/2611.15566))
8. **Tokenization of IQ for language-style models:** discretized statistics (DiSC-AMC), budget-adaptive signal tokens (BATok); "physics-informed tokens" and "tokenization may matter more than size" remain unconfirmed wordings. — [arXiv 2510.00316](https://arxiv.org/abs/2510.00316); [arXiv 2610.12142](https://arxiv.org/abs/2610.12142); [arXiv 2606.06239](https://arxiv.org/abs/2606.06239); [arXiv 2608.20486](https://arxiv.org/abs/2608.20486)
9. **Capacity scaling is unreliable when pretraining data are limited; interaction with data scale is open.** — Mohamed et al. ([arXiv 2610.04289](https://arxiv.org/abs/2610.04289))
10. **Modulation order is not available from frozen features.** — RFShape ([arXiv 2611.03947](https://arxiv.org/abs/2611.03947))
11. **Pretrained representations need a minimum number of labels to "activate".** — Li et al., MAC ([Nature Communications](https://www.nature.com/articles/s41467-025-60921-z)) [UNVERIFIED: quotation not seen in either pass]
12. **LLM pipelines: token cost of numeric features, collapse at very low SNR.** — DiSC-AMC ([arXiv 2510.00316](https://arxiv.org/abs/2510.00316))
13. **LLMs are used as feature extractors and do not carry expert knowledge.** — AMR-LLM ([IJCAI 2026](https://ijcai.org/proceedings/2026/486))
14. **Open-set behaviour: abstaining on unseen modulations instead of forcing a known label.** — Zhang et al., OSCAL ([arXiv 2611.40870](https://arxiv.org/abs/2611.40870v1))
15. **Efficient adaptation, edge deployment, real-time operation; report latency, memory, trainable parameters and adaptation time.** — [arXiv 2609.04707](https://arxiv.org/abs/2609.04707); [arXiv 2608.14694](https://arxiv.org/abs/2608.14694); [arXiv 2606.06239](https://arxiv.org/abs/2606.06239)

Inferred from the retrieved material (each is **inference**):

16. **Benchmark-label validity is not audited.** Pretrained models are scored on RadioML 2016.10a "per SNR" although the label is not an SNR (finding 4); no retrieved paper mentions this. OSCAL and Radio-FM also use RML22, whose relation to the 2016 label problem was not checked here. *(inference)*
17. **Dataset-inherent ceilings are not separated from model limits.** A "state of the art" on RML2016.10a cannot exceed a ceiling set by indistinguishable frames (finding 9). No retrieved paper reports an upper bound, and no retrieved model exceeds about 64% overall. *(inference)*
18. **Few-shot baselines are weak.** The comparison is a network trained from scratch on one or a few labels; feature-based classifiers at the same budget are not shown. *(inference)*
19. **Is the family-versus-order gap an adaptation problem or a symbols-per-frame limit?** RFShape says adaptation, but its own fine-tuning moves the exact class by 4.6 points; finding 5 suggests an information limit. Untested. *(inference)*
20. **Error correlation between pretrained, LLM-based and supervised classifiers is unmeasured.** Without it, nobody knows whether these models add information to an ensemble or repeat the same mistakes (finding 8). *(inference)*
21. **Samples-per-symbol / occupied bandwidth as an explicit test axis for pretrained encoders** now has one study (2611.15566, resampling factors). None of the RadioML results of the other foundation models reports it. *(inference)*
22. **Convergence and seed variance of the baselines.** Fixed epoch budgets (25 for Radio-FM fine-tuning, 100 for IQFM, 3 vs 30 in Seeing Radio) and no stopping rules in what was read. "Pretrained beats scratch" may partly be "pretrained was trained longer in total" (finding 7's lesson). *(inference)*
23. **Name reuse hampers reproduction.** Two preprints with different titles are both called SpectrumFM; they are the GLOBECOM 2025 and JSAC versions from one group. *(inference from the two records)*
24. **General time-series foundation models have not been tested on IQ** (three queries, no result). *(inference from absence)*

Added in the second pass, stated by authors:

25. **Pretrained IQ representations cluster by dataset and sampling rate, not by modulation**; dataset identity is more linearly decodable than modulation (EMind, SpectrumFM). — Observations Drift ([arXiv 2611.15566](https://arxiv.org/abs/2611.15566))
26. **Pretraining and evaluation data overlap**: 30 of 66 dataset entries in the surveyed literature are used for both. — Pacheco Huachaca et al. ([arXiv 2609.04707](https://arxiv.org/abs/2609.04707))
27. **Shortcut abstention.** Without language pretraining, partial-list abstention is learned as a shortcut, and split-dependent collapses occur in open-set recognition. — OSCAL ([arXiv 2611.40870](https://arxiv.org/abs/2611.40870))

---

## Research ideas this suggests

All experiments are on RadioML 2016.10a and the independent synthetic generator (128-sample frames), in line with the current 2016-only focus; each first experiment fits on one GPU.

1. **Is "frozen features get the family, not the order" a frame-length law?**
   - **Why.** RFShape reports 96.4% family vs 45.4% class, rising only to 50.0% with tokenizer fine-tuning, and blames adaptation. Finding 5 says order errors are set by symbols per frame.
   - **First experiment.** Take one encoder: a small contrastive encoder pretrained here on unlabelled RML2016.10a, or the released EMind or SpectrumFM weights (LWM-Spectro expects OFDM spectrograms). Freeze it and train a linear probe on BPSK / QPSK / QAM16 / QAM64 above 10 dB at 128, 64 and 32 samples. Put its error counts next to the supervised 2,421 / 6,443 / 10,431 of 42,000.
   - **Then fine-tune fully and repeat.** If the fine-tuned errors land on the supervised curve and no lower, the limit is information, not adaptation. Report decisions per point.
2. **Does a different training objective decorrelate errors more than a different architecture does?**
   - **Why.** Finding 8 found error correlation of about 0.8 between architectures and almost no fusion gain. Mohamed et al. find that representations from different self-supervised objectives are complementary, partly "orthogonal to the reconstruction representation subspace". Nobody has measured error correlation between objectives (open problem 20).
   - **First experiment.** Pretrain the current backbone with SimCLR-style contrastive learning (segment-pair positives as in Mod-CL) on unlabelled RML2016.10a and fine-tune on all labels. On the same 99,000 test frames, compute (a) error correlation with the supervised model and (b) the Chair-Varshney predicted vs realised gain and the Kam-Zhu-Gray result for the QAM16 / QAM64 and AM-DSB / WBFM pairs. Three seeds, a few GPU-hours.
3. **A statistics-plus-language-model detector as a local sensor with different inputs.**
   - **Why.** The next planned step after the fusion study is a detector with different inputs. The Plug-and-Play / DiSC-AMC pipeline is exactly cumulants → decision, and its authors publish code. DiSC-AMC's best supervised comparison is only 0.6 points behind it.
   - **First experiment, in two parts, so the LLM has to earn its place.** (i) k-NN and SVM on discretized cumulants for the QAM16 / QAM64 pair; measure conditional error correlation with the networks. (ii) The same features through an open 7B model with retrieved exemplars (inference only, quantized, one A100) on a few thousand frames.
   - **Questions.** Is the correlation with the IQ networks well below 0.8, and does the LLM beat the k-NN it is fed by? Either answer is publishable.
4. **Honest few-shot baselines for foundation-model claims.**
   - **Why.** Open problem 18. IQFM's "7×" is against a from-scratch network at one label per class, and on RML2016 its gain over supervised training is gone at 500 labels per class (50.0 vs 49.3).
   - **First experiment.** On 11-class RML2016.10a at 1, 5, 50 and 500 labelled frames per class, compare:
     - cumulants + SVM;
     - nearest centroid on spectral features;
     - a supervised network with heavy augmentation trained to convergence;
     - a contrastive-pretrained encoder with a linear probe.
   - Report IQFM's published 17.8% (1 per class), 38.1% (50) and 50.0% (500) alongside. Hours on a laptop GPU.
5. **Label efficiency on a true-SNR axis.**
   - **Why.** Every few-shot AMC paper averages over RML2016.10a labels. Finding 4 shows the label is not an SNR and classes differ by up to 15 dB at one label, and SemiAMC says its gain lives at high SNR.
   - **First experiment.** Reproduce the SemiAMC budget grid (n = 1, 2, 5, 10, 50 per class per label) with one contrastive encoder. Then re-plot accuracy against measured SNR per class, with the number of decisions behind each point. This shows where the pretraining gain actually lives and whether it survives re-indexing.
6. **Does self-supervised pretraining learn the spectral-envelope shortcut?**
   - **Why.** Findings 1-2 and the measured "observation-biased pretraining" of EMind and SpectrumFM (open problems 6 and 25).
   - **First experiment.** On the RML2016 → synthetic-generator protocol (5 shared classes), pretrain three encoders on unlabelled source frames only:
     - masked reconstruction;
     - contrastive with rotation / flip / noise;
     - contrastive with resampling as an extra augmentation.
   - Linear-probe on source labels and test cross-domain. Compare with the supervised 0.920 (no method) and 0.968 (augmentation), and add the smoothed-whitening input as a fourth arm.
   - **Diagnostic from 2611.15566.** Report whether a linear probe recovers "which domain" more easily than "which modulation". Five-class, 70k frames: minutes per epoch.
7. **Samples-per-symbol as a measured axis.**
   - **Why.** Open problems 7 and 21. 2611.15566 shows a single-rate encoder falling from 58.5% to 23.6% on RML16A at unseen resampling factors.
   - **First experiment.** With the synthetic generator, make the four-class set at 4, 6, 8, 12 and 16 samples per symbol in 128-sample frames. Train (supervised and contrastive) at 8 and test at all five. Then repeat with frames resampled to a fixed number of samples per symbol ("physical-time alignment" in the sense of 2611.15566).
   - This separates the loss due to rate mismatch from the loss due to fewer symbols per frame, which finding 5 says must be controlled.
8. **Abstention versus the sink, as a censoring-sensor fusion problem.**
   - **Why.** OSCAL teaches a model to answer UNKNOWN, and finds unseen 8PSK absorbed by QPSK 98.8% of the time. Finding 3 shows unseen classes sink into their family and, at low SNR, a sink class absorbs most decisions. In distributed detection, a sensor that may stay silent is a censoring sensor.
   - **First experiment.** Leave-one-class-out on RML2016.10a with a plain abstention rule (maximum softmax or energy threshold, set on validation data). Measure, at each label, whether abstention fires for "unseen class" or merely for "low SNR".
   - Then fuse three models' ternary outputs (class A / class B / abstain) on one binary pair, and compare with fusing forced binary decisions. *(the fusion formulation is inference; no retrieved paper does this)*
9. **Many receptions of one emitter versus many models on one reception.**
   - **Why.** Finding 8 says the models err on the same frames. A pretrained encoder shared by several receivers, each seeing independent noise and fading, is the setting where independence-based fusion rules should work. The foundation-model literature motivates one shared frozen encoder at every node.
   - **First experiment.** Synthetic generator, four classes, K = 1, 3, 5 receptions of the same symbol stream with independent noise, and one frozen model at each sensor. Compare the Chair-Varshney prediction with the realised error, against K different models on one reception. *(inference; not taken from a retrieved paper)*
10. **A zero-RF-prior baseline from general time-series models.**
    - **Why.** Open problem 24. If a general time-series foundation model's frozen embeddings already separate the four classes, "wireless-native pretraining" needs a stronger justification; if they do not, that is a clean negative result.
    - **First experiment.** Frozen embeddings from one openly downloadable time-series foundation model on the four-class RML2016.10a set above 10 dB, with a linear probe. Compare with the cumulant + SVM baseline and the supervised network. Inference only. *(inference; existence of a suitable public checkpoint was not verified in this task)*

---

## Additions from the second pass

Every work below was opened with its arXiv abstract page; numbers marked "(body)" were found in the full text. The findings are grouped by question. Relations to the reader's numbered findings are stated at the end of each item and collected in the table at the end of this section.

### A. Language and vision-language models (the section the first pass could not check)

- **arXiv 2602.14833 — "RF-GPT: Teaching AI to See the Wireless World"**, Hang Zou, Yu Tian, Bohao Wang, Lina Bariah, Samson Lasaulce, Chongwen Huang, Mérouane Debbah; v1 16 February 2026, v2 17 October 2026.
  - **Method.** IQ is mapped to spectrograms, passed through the visual encoder of a multimodal LLM, and injected as RF tokens into a decoder-only LLM.
  - **Training data.** Instruction fine-tuning on a **fully synthetic** corpus: standards-compliant generators for six wireless technologies, about **120,000 RF scenes and 0.625 million instruction examples**, with no manual labelling.
  - **Benchmarks** include **wideband modulation classification**; "general-purpose VLMs with no RF grounding largely fail" (abstract).
  - This is the model RF-Analyzer tests on live captures. It resolves first-pass lead (b).
  - Relation: extends the LLM section; no RadioML numbers.
- **arXiv 2603.28183 — "PReD: An LLM-based Foundation Multimodal Model for Electromagnetic Perception, Recognition, and Decision"**, Zehua Han and 15 co-authors; v1 30 March 2026, v2 1 April 2026.
  - **Data.** A multitask EM dataset, PReD-1.3M, holding raw waveforms, spectrograms and constellation diagrams. Tasks include signal detection, **modulation recognition**, parameter estimation, protocol recognition, RF fingerprinting and anti-jamming decisions.
  - **Result.** It claims state of the art on its own PReD-Bench, built from open-source and self-collected data (abstract).
  - Relation: another self-benchmarked LLM; no cross-dataset test.
- **arXiv 2610.12142 — "Instruction-Conditioned Electromagnetic Spectrum Understanding via Budget-Adaptive Signal Tokenization" (BATok)**, Lei Zhai, Zhihao Chang, Shuyuan Yang, Zhixi Feng; 8 October 2026.
  - **Problem.** Feeding raw I/Q to VLMs needs tokenization under a strict budget: "dense encoding causes token costs to grow with observation length, whereas fixed-resolution compression may discard short-duration or localized signal evidence".
  - **Method.** BATok adapts token count to input length and allocates it by signal content. It is trained on the EMSpec-Instruct dataset, whose tasks include modulation recognition (abstract).
  - Relation: adds a concrete method to open problem 8.
- **arXiv 2611.09476 — "LEMMO: A Large Electromagnetic Model leveraging Pretrained LLMs for Million-Sample Signal Understanding"**, Mingkai Li and 8 co-authors; 6 November 2026.
  - **Model.** A linear-attention EM encoder with anti-aliased temporal resampling processes "up to eight million complex samples".
  - **Data and results.** It releases a 1.38-TB real + synthetic corpus, improves mean EM-Bench perception accuracy by 15.77% over MERLIN-LoRA, and preserves the language backbone's MMLU score (abstract).
  - Relation: the long-recording end of the LLM line; not modulation-specific.
- **arXiv 2604.03774 — "When Does Multimodal AI Help? Diagnostic Complementarity of Vision-Language Models and CNNs for Spectrum Management in Satellite-Terrestrial Networks"**, Yuanhang Li; 4 April 2026.
  - **Setup.** A frozen Qwen2-VL-7B against a trained ResNet-18 on SpectrumQA, 108K question-answer pairs about spectrum heatmaps.
  - **Results.** The CNN wins at classification (72.9%) and localization (IoU 0.552). The VLM alone handles semantic reasoning (F1 0.576 with three in-context examples). A deterministic router that sends each task type to the better model scores 39.1% above the CNN alone. VLM representations degrade less in 5 of 6 cross-scenario transfers (abstract).
  - Not modulation classification, but it is the only retrieved direct VLM-versus-CNN complementarity study.
  - Relation to **finding 8**: **extends** it. Complementarity between a VLM and a CNN appears **across task types**, and the gain comes from routing, not from fusing correlated decisions on the same task. *(the reading for finding 8 is inference)*
- **arXiv 2604.17770 — "LLM-AUG: Robust Wireless Data Augmentation with In-Context Learning in Large Language Models"**, Pranshav Gajjar, Manan Tiwari, Sayanta Seth, Vijay K. Shah; 20 April 2026.
  - **Method.** An LLM generates synthetic training samples in a learned embedding space by in-context learning.
  - **Results on RadioML 2016.10A modulation classification.** It "reaches near oracle performance using only 15% labeled data", with a 29.4% relative gain over diffusion-based augmentation at a lower SNR and a 67.6% relative gain over the diffusion baseline on RadioML (abstract).
  - Relation to **finding 2**: **extends** it (another augmentation route on RML2016.10a). It does not test a cross-domain gap.
- **New evidence from works already cited** (details in the LLM section above):
  - DiSC-AMC's margin over its best supervised baseline is 0.6 points.
  - Seeing Radio's "about 90%" is 10-way multiple choice, and on 57 classes it is 56% vs 53.8% for a CNN.
  - OSCAL runs on RML22 with a 0.6B language model and finds unseen 8PSK absorbed by QPSK 98.8% of the time.
  - Plug-and-Play's whole test set is 2,000 decisions.

### B. RF / IQ foundation models (2025-2026) not in the first pass

- **arXiv 2601.20190 — "WirelessJEPA: A Multi-Antenna Foundation Model using Spatio-temporal Wireless Latent Predictions"**, Viet Chu, Omar Mashaal, Hatem Abou-Zeid; 28 January 2026.
  - **Method.** JEPA pretraining on **real-world multi-antenna IQ**: multi-antenna streams are reshaped into 2-D antenna × time grids with spatio-temporal mask geometries. It avoids "carefully engineered contrastive augmentations".
  - **Evaluation.** Six downstream tasks (abstract). RFShape's comparison table lists it as real-IQ-pretrained.
  - Relation: the IQ counterpart of LatentWave; it is IQFM's group moving from contrastive to latent prediction.
- **arXiv 2411.08872 — "Large Wireless Model (LWM): A Foundation Model for Wireless Channels"**, Sadjad Alikhani, Gouranga Charan, Ahmed Alkhateeb; v1 13 November 2024, v2 7 April 2025.
  - It is the channel-domain predecessor that LWM-Spectro and RFPrompt build on: a Transformer pretrained self-supervised on large-scale channel data. Gains over raw channels are largest for complex tasks with little training data (abstract).
  - It resolves first-pass lead (b).
- **arXiv 2508.00274 — "RIS-MAE: A Self-Supervised Modulation Classification Method Based on Raw IQ Signals and Masked Autoencoder"**, Yunfei Liu and 8 co-authors; 1 August 2025.
  - **Pretraining.** A masked autoencoder on raw IQ, pretrained on RML2018.01a, HisarMod2019.1 and a self-built CommData set, **using only frames with SNR ≥ 6 dB**.
  - **Held-out dataset.** Panoradio (172,800 samples, 18 classes) is excluded from pretraining and used only for fine-tuning. The authors report the best accuracy on it and claim better "few-shot and cross-domain" performance (abstract and body).
  - The per-dataset numbers were not extracted (PDF layout). Trained on one A100 (body).
  - Relation: one of the few **held-out-dataset** tests for an AMC-specific pretrained encoder. It still fine-tunes on the target, so it does not test zero-label transfer.
- **arXiv 2509.03077 — "Self-supervised Radio Representation Learning: Can we Learn Multiple Tasks?"**, Ogechukwu Kanu, Ashkan Eshaghbeigi, Hatem Abou-Zeid; 3 September 2025; IEEE ICC 2025.
  - **Method.** Momentum contrast on a large real-world dataset, evaluated on AoA estimation and AMC.
  - **Results.** Representations are effective with frozen weights, and fine-tuning surpasses supervised baselines (abstract).
- **arXiv 2511.14895 — "Lightweight Foundation Model for Wireless Time Series Downstream Tasks on Edge Devices"**, Mohammad Cheraghinia, Eli De Poorter, Jaron Fontaine, Kwang Soon Kim, Merouane Debbah, Adnan Shahid; 18 November 2025; IEEE GLOBECOM 2025 workshop.
  - **Model.** An MLP-patch foundation model with **21K trainable parameters**, 0.33 ms inference on edge devices.
  - **Tasks.** Four task types, including **modulation recognition**, from IQ and CIR at different sampling rates.
  - **Results.** Over 97% fine-tuning accuracy on unseen classes. "Unlike Transformers, which can exhibit performance drops as downstream tasks are added", the MLP model keeps its generalization (abstract).
  - Relation: the small end of the size range; supports "stronger over bigger".
- **arXiv 2605.07266 — "How Big Should a Wireless Foundation Model Be?"**, Wei-Lun Cheng and Wanjiun Liao; 8 May 2026.
  - **Argument.** Channel intrinsic dimension (5-35 across measured and 3GPP channels) caps useful model size. For NTN channels, gains diminish beyond about 30M parameters, and 96M → 150M yields 0.52 dB.
  - **Result.** A 12M model with pilot-aided test-time training beats a static 96M model by 9.9 dB NMSE (abstract).
  - Channel estimation, not AMC. Relation: supports the "no scaling on RML2016.10a" reading below *(inference)*.
- **arXiv 2611.15609 — "GLCR: Global-Local Collaborative Routing for Multi-Task Electromagnetic Signal Processing"**, Fang Lu, Yao Lu, Zhuangzhi Chen, Sicheng Zhang, Shanqing Yu, Yun Lin, Qi Xuan, Guan Gui; 11 November 2026.
  - **Idea.** Instead of one foundation model, route each unknown signal to a matched expert from a heterogeneous pool.
  - **Benchmark.** HeteroSignal-7: 140,000 samples, seven datasets, six task types.
  - **Results.** A 1-D CNN dispatcher plus a gradient-boosted-tree specialist on four physical statistics, applied to automatically identified confusion pairs, reaches 96.16% routing accuracy, 1.43 ms per sample and 5.9× fewer FLOPs than running all experts. Code is public (abstract).
  - Relation to **finding 8** and the fusion interest: **extends** them. Selecting one expert per input is a fusion alternative that does not need independent errors, and a second-stage specialist on a known confusion pair is the same move as the reader's binary-pair fusion. *(inference)*
- **arXiv 2605.02009 — "Benchmarking Wireless Representations: High-Dimensional vs. Compressed Embeddings for Efficiency and Robustness"**, Murilo Batista and 5 co-authors; 3 May 2026; submitted to GLOBECOM 2026.
  - **Comparison.** High-dimensional foundation-model channel embeddings against compact autoencoder representations.
  - **Results.** The former can help in few-shot regimes "for certain tasks" but incur substantial latency and parameter overhead. The latter show "improved noise robustness and more stable performance across tasks" (abstract).
  - Channel tasks only. Relation: evidence against assuming foundation embeddings are more robust.

### C. Cross-dataset and cross-rate generalization of pretrained models: the new evidence

1. **Sampling-rate extrapolation** ("Observations Drift", arXiv 2611.15566, NeurIPS 2026; body, Table 3(b)).
   - Signals are resampled to "seen" and "unseen" rate factors. Accuracy at seen → unseen rates for a single-rate encoder with absolute positions:

     | Dataset | Seen rates | Unseen rates |
     |---|---|---|
     | RML16C | 62.67 | **24.43** |
     | RML16A | 58.47 | **23.58** |
     | RML16B | 64.34 | **23.55** |
     | RML18A | 61.57 | **16.19** |

   - Multi-rate resampling as augmentation lifts the unseen-rate figures to 33.68 / 31.01 / 33.31 / 23.12. Physical-time RoPE (RoPE-fs) with multi-rate training lifts them to 40.26 / 37.86 / 39.30 / 33.64.
   - The authors: "standard encoders do not naturally generalize across sampling-rate shifts" and "augmentation and index-based relative positions are insufficient".
   - Relation to **finding 1**: **confirms and extends** it. A rate (samples-per-symbol) mismatch costs a pretrained encoder 35-45 points on the reader's own datasets, and augmentation recovers only part of it, as rotation / flip / noise augmentation did not close the 2018 gap while whitening did.
2. **Observation clustering** (same paper, §3.2). Embeddings of EMind and SpectrumFM "cluster predominantly by observation conditions rather than modulation structures". Dataset identity is predicted by a linear probe more accurately than modulation identity (numbers in their Appendix A, not extracted).
   - Relation to **finding 1**: **confirms** the mechanism (the representation encodes the acquisition chain).
3. **Full-label RML2016.10a for three foundation-model families** (Radio-FM, arXiv 2608.05793, body Table IV; accuracy / precision / F1):

   | Model | Parameters | RML2016.10a accuracy | RML2018.01a accuracy |
   |---|---|---|---|
   | SpectrumFM | not reported | 63.75 | 63.55 |
   | EMind | not reported | 60.95 | 56.57 |
   | Radio-FM-Base | 17.39M | 63.50 | 64.32 |
   | Radio-FM-Large | 51.71M | 63.24 | 64.22 |
   | Radio-FM-XLarge | 114.64M | 63.32 | 64.70 |

   - Fixed 25-epoch fine-tuning. Radio-FM's pretraining includes all 2,555,904 RML2018.01a frames, so its RML2018.01a column is not a transfer result.
   - Relation to **finding 6**: **confirms and extends** it. The foundation models, from 17M to 115M parameters, fall in the same 61-64% band as the reader's five supervised architectures (56.1-62.2%), the faithful ICRNNA build (63.21%) and the authors' own code (62.56 ± 0.11%). There is no scaling from Base to XLarge on RML2016.10a.
   - Relation to **finding 7**: the fixed epoch budget makes these floors, not measurements, by the reader's own rule *(inference)*.
   - Relation to **finding 9**: no foundation model exceeds about 64% overall on RML2016.10a, consistent with a data ceiling *(inference)*.
4. **Few-shot on RML2016.10a** (same paper, Table V): SpectrumFM is best at 10, 50 and 100 shots (51.01 / 55.14 / 61.23%). Radio-FM-XLarge reaches 47.22 / 53.53 / 56.53% and EMind 42.52 / 47.78 / 51.03%. The model that leads overall does not lead on the reader's dataset.
5. **IQFM at 500 labels per class** (arXiv 2506.06718 v2, abstract): LoRA on the pretrained encoder 50.00% vs 49.30% supervised on RML2016a, and linear probe 40.6% (body).
   - Relation to **finding 2**: **consistent**. Where labels are plentiful, pretraining adds nothing measurable on RML2016.
6. **DiSC-AMC on RML2018.01a as an out-of-distribution test** (arXiv 2510.00316 v2, body).
   - Encoders fine-tuned on the authors' synthetic 10-class data and then given a supervised head reach "just 9.58%" at +20 dB on RML2018.01a's 24 classes. Standalone encoders "plateau below 15% across all SNR levels".
   - Putting the same encoder inside the retrieval + LLM pipeline gives 76.25% at +20 dB (fine-tuned DINOv2) or 45.42% (frozen).
   - How the head is trained on RML2018 classes absent from the synthetic set was not established, so read the 9.58% with care.
   - Relation to **finding 1**: **consistent**. Synthetic-to-RadioML transfer of a conventionally trained encoder fails badly. Retrieval over labelled target exemplars is what recovers it *(inference)*.
7. **The systematic review** (arXiv 2609.04707, body): 30 of 66 dataset entries are used for both pretraining and evaluation, and only 22 are explicitly public. In SSRadio "the tuned FM still falls slightly below the from-scratch baseline in forecasting", one of the few reported negative transfers.
8. **General time-series foundation models on IQ:** two further arXiv searches ('"time series foundation model" radio OR wireless OR "I/Q"', '"modulation" "time series foundation"') found no RF study. Absence remains absence.

### D. The reader's numbered findings against the literature

| Finding | Verdict | Evidence |
|---|---|---|
| 1. Gap traced to spectral envelope / oversampling | **Confirmed and extended** | Pretrained IQ encoders encode dataset and sampling rate more than modulation; unseen sampling rates cost 35-45 points on RML16A/B/C and RML18A; augmentation recovers only part (2611.15566). Synthetic-trained encoders transfer to RML2018 at <15% (2510.00316) |
| 2. On 2016 the gap is small and augmentation closes it | **Consistent; no direct test** | IQFM's pretraining gain on RML2016 is gone at 500 labels per class (2506.06718). LLM-AUG is another augmentation route on RML2016.10A (2604.17770). No paper compares pretraining with augmentation on one domain pair |
| 3. Unseen modulations land in their family | **Confirmed** | OSCAL: unseen 8PSK absorbed by QPSK 98.8%, "routing absorption follows modulation physics" (2611.40870). RFShape: family 96.4% vs exact class 45.4% from frozen features (2611.03947) |
| 4. RML2016.10a SNR label is not an SNR | **Not addressed** | No paper audits it. SemiAMC says the SSL gain lives at high SNR (2203.15932), so the per-label averaging matters |
| 5. Frame length sets the QAM16/QAM64 ceiling | **Possible tension, unresolved** | RFShape blames adaptation, but its own fine-tuning moves the exact class only 45.4 → 50.0, and QAM/PAM have the lowest per-family F1 (2611.03947) |
| 6. Architectures within about a point on RML2016.10a | **Confirmed and extended to foundation models** | SpectrumFM, EMind and three Radio-FM sizes at 60.95-63.75% on full RML2016.10a, no Base → XLarge scaling (2608.05793). **Possible contradiction to check:** AMR-LLM claims about 5% over state of the art on "multiple benchmark datasets" (IJCAI 2026); if RML2016.10a is among them, that would be about 67-68%, outside the band |
| 7. Under-training reports a floor | **Relevant risk in the literature** | Radio-FM fine-tunes for a fixed 25 epochs, IQFM for a fixed 100, and Seeing Radio compares a VLM at 3 epochs with a CNN at 30; no stopping rule seen |
| 8. Models share errors; fusion gains little | **Extended, not tested** | VLM vs CNN complementarity is across task types, exploited by routing (2604.03774). Routing to experts with a confusion-pair specialist (2611.15609). Objective-diverse representations are complementary (2610.04289). No paper measures error correlation for modulation |
| 9. ~92% high-SNR ceiling is a data property | **Consistent** | No pretrained or LLM model exceeds about 64% overall on RML2016.10a (2608.05793 and the SSL papers); nobody reports an upper bound |

---

## Verification log (second pass)

Second check on 10 December 2026, using arXiv abstract pages, version histories and full text through the helper, about 15 arXiv searches and 4 web searches.

**Counts**
- **Confirmed: 67.** These are claims or entries that the first draft had tagged, or had not checked, and whose substance stood. They are counted one per item in this list, so a group of numbers from one sentence counts once:
  - IQFM: v2 date, 99.67 / 65.45 / 14.27 / 0.45, 38.1 / 66.9 / 52.6 and the 2.5× / 1.2× / 1.5× ratios, 62.8 / 26.3;
  - EMind: encoder-decoder, 75% masking, 81 million, 14 sources, four scenarios;
  - RFShape: 96.4 / 45.4, 37 classes in 6 families, adaptation methods;
  - Radio-FM: "12 tasks", 9 of 15 at 10-shot, ">20%", the scaling quote, the comparison against SpectrumFM / EMind;
  - multimodal model: five tasks;
  - SpectrumFM (1): small-model limitation sentence;
  - ViT: 68.21 / 73.66;
  - Mod-CL: 49.25 / 35.75 / 6.66;
  - DyCo-CL: 7.54% and title;
  - SemiAMC: title and budgets;
  - Plug-and-Play: existence, venue, 69.92 / 72.4, 10 classes, −10..10 dB;
  - DiSC-AMC: 83.0 / 82.5 / 71 / 0.5K / 2.9K / −30 dB collapse / 2,853 tokens;
  - RadioLLM: first author;
  - AMR-LLM: existence, venue and criticism of prior work;
  - Seeing Radio: existence, the two VLMs, 57 classes, family-level and zero/few-shot evaluation;
  - RF-Analyzer: existence and main finding;
  - OSCAL: existence and id, 4 protocols, 18 baselines, modulation proximity;
  - LLM4AMC: is about adaptive modulation and coding;
  - Observations Drift: existence and the "observation-biased pretraining" diagnosis;
  - systematic review: four quotations and the 49 models;
  - Mohamed et al.: authors and claims;
  - Khan et al.: "widely adopted benchmark" and the non-stationarity sentence;
  - Liang et al.: open-challenge list;
  - nine "leads (a)" entries;
  - three "leads (b)" items found.
- **Corrected: 27** (listed below).
- **Still unverified: 20** distinct claims. Each is tagged [UNVERIFIED] in the text:
  1. the IQFM weights link;
  2. EMind on OpenReview;
  3. the LWM-Spectro README placeholder;
  4. the multimodal model's data;
  5. RFPrompt's GLOBECOM 2026 acceptance;
  6. the RFPrompt WizWand numbers;
  7. SemiAMC's IEEE Xplore venue;
  8. MAC's "activated" quotation (tagged twice: few-label section and open problem 11);
  9. MAC's 79.24%;
  10. the IET study;
  11. the AMR-LLM module and prompt details;
  12. BioLAMR;
  13. the 2606.06239 tokenization wording;
  14. the 2608.20486 "raw model size" wording;
  15. the MOMENT multivariate-classification item;
  16. the MOMENT motor-fault item;
  17. lead PMC12979580;
  18. the ResearchGate contrastive semi-supervised lead;
  19. public WavesFM weights;
  20. a time-series foundation model on IQ (absence).
- **Removed: 1.** arXiv 2606.09085 ("Mixture-of-Experts Transformer for Automatic Modulation Recognition") was withdrawn by its authors on 10 September 2026.
- **Added: 15** works newly described with content in "Additions from the second pass":
  - 9 new to the notes: RF-GPT, WirelessJEPA, LWM, RIS-MAE, Kanu et al., Cheraghinia et al. 2511.14895, Cheng & Liao, GLCR, Batista et al.;
  - 6 former title-only leads now summarized: PReD, BATok, LEMMO, 2604.03774, LLM-AUG, FedSSL-AMC.

**Corrections (before → after; evidence)**
1. IQFM size and data: "parameter count not retrieved", "size not retrieved" → about 341k trainable parameters; 1,115,378 over-the-air samples, USRP X300 testbed, 5.88 GHz. Evidence: arXiv 2506.06718 v1/v2 body (§IV-E, §V-A).
2. IQFM headline: "99.67% … one label" attributed to IQFM → it is the task-specific SSL encoder; the joint IQFM encoder gives 60.48% at one label; 99.81% is the task-specific encoder at 10 labels, not another version. Evidence: 2506.06718 Table III.
3. IQFM out-of-distribution: only v1's 50-per-class figures → v2's abstract gives 500-per-class LoRA figures, 50.00% vs 49.30% on RML2016a. Evidence: 2506.06718 v2 abstract; v1 body.
4. SpectrumFM (1): author list included Derrick Wing Kwan Ng → Ng is on SpectrumFM (2) only; accepted by IEEE JSAC; abstract figures (AMC up to +12.1%) added. Evidence: arXiv 2505.06256 metadata and abstract.
5. SpectrumFM (2): "+6.8% accuracy (technology classification)" → +9.6%; accepted at GLOBECOM 2025. Evidence: arXiv 2508.02742 abstract and comment.
6. EMind: dataset name "EMdata-81M" and the "80M" doubt → the name does not appear in the paper; 81 million samples from 14 sources in four scenarios confirmed. Evidence: arXiv 2508.18785 body (Table II, §V-B).
7. Radio-FM: "batch size 512, learning rate 1e-4" presented as pretraining settings → these are fine-tuning settings (25 epochs); pretraining is batch 4,096, lr 2 × 10⁻⁴, 10 epochs, 60% mask; parameter counts 2.38M-114.64M added. Evidence: 2608.05793 §IV-A, Table III.
8. Radio-FM: "From Scratch / Few-shot FT / Full Finetune" comparison → full fine-tuning and 10/50/100-shot against SpectrumFM and EMind are confirmed; no from-scratch row seen. Evidence: 2608.05793 Tables IV-V.
9. RFPrompt: backbone identity "not confirmed" → LWM mixture-of-experts matching LWM-Spectro's description, 4.8M parameters, about 255k trained (0.34%), closes over 79% of the frozen-to-partial-fine-tuning gap; datasets named. Evidence: 2605.03279 body §II-B, §IV-F, §V-A.
10. Systematic review: "7 of 16 models" as the overall leading-objective count → beam-management family only; 49 models in total (12 on signal recognition); author list completed (Juan J. Rodriguez Rodriguez); "clearly attributed" → "clearer attribution of gains to the learned representation itself". Evidence: 2609.04707 body (literature-trend analysis, §VII, §VIII, §XI-A, conclusion).
11. Khan et al.: quotations "simply increasing dataset size is insufficient…" and "may not capture real-world complexity" → not in the paper; replaced by the sentences found ("cannot completely eliminate the performance degradation…", "lack standardized datasets of comparable scale and diversity"); submission to IEEE COMST added. Evidence: 2608.14694 body and comment.
12. 2606.06239: "authors not shown" → Le Liang … Geoffrey Ye Li; open-challenge list quoted from the paper. Evidence: arXiv metadata and body.
13. 2504.14653: "Science China Information Sciences, 2025" → 2026, 69(11): 211301; v6 9 May 2026. Evidence: arXiv journal reference.
14. SemiAMC: "first author not shown; title not seen" → Dongxin Liu, Peng Wang, Tianshi Wang, Tarek Abdelzaher, 29 March 2022; split sizes and "gain mainly at high SNR" added. Evidence: 2203.15932 metadata and body §IV-D.
15. Mod-CL: "first author not shown"; "SimCLR 49.25% at N = 2" and "from scratch 35.75%" assumed to be linear-probe figures → authors named; these are fine-tuning-protocol figures (Mod-CL FT 55.91%); SimCLR linear probe is 45.52% at N = 2; N is per class per SNR; five seeds. Evidence: 2605.11875 Tables I-II.
16. Reconstruction-driven ViT: "Hossein Ahmadi and Banafsheh Saffari" → five authors (adds Mahdimahalleh, Safari, Aria Ahmadi). Evidence: arXiv 2508.20193 metadata.
17. DyCo-CL: "first author not shown; 7.54% margin" as the headline → Guanqun Zhao et al.; the abstract headline is 6.27% at 1-shot (43.84% at N = 1 on RML2016.10a); 7.54% is RML2018.01a, 10-shot, SNR > 6 dB. Evidence: 2605.26600 abstract and §6.
18. Plug-and-Play: "Rostami et al.", cost criticism attributed to a third-party summary → full author list; WOCC 2025 pp. 345-350; 2,000-signal test set; the memory and latency criticism is the authors' own. Evidence: 2505.03112 metadata and body.
19. DiSC-AMC: "first author not shown"; "Gemini-2.5-Flash at 45.5%" listed as a baseline → first author Mohammad Rostami; 45.5% is Gemini-2.5-Flash with the DiSC-AMC prompt, and 5.2% is the 7B model under the Plug-and-Play prompt; the best supervised baseline is DenoMAE2.0 at 82.40%, so the margin is 0.6 points. Evidence: 2510.00316 v1 Table I, v2 §V-§VI.
20. AMR-LLM: "authors not shown, not checked" → Shen Hu, Yuhua Qian, Xinyan Liang, Zikun Jin, Jiaqian Zhang, Jiangfeng Zhang; IJCAI-26 pp. 4367-4375, DOI 10.24963/ijcai.2026/486; about 5% over state of the art, state of the art with 30% of the data. Evidence: web search of the IJCAI proceedings page.
21. Seeing Radio: "about 90% against about 10%" as the classification accuracy → 10-way multiple-choice accuracy on a noiseless benchmark (noise tested separately at 10-50 dB); on all 57 classes 56% vs 53.8% for a CNN; trained on two A6000s; full author list. Evidence: 2601.13157 §III-B, Table III.
22. RF-Analyzer: recommendation quoted as "treat protocol labels as hypotheses unless independently verified" and "band-allocation priors" → the paper's wording is "should be interpreted as a hypothesis rather than a validated classification" and "adding low-SNR, narrow-band, and through-material examples"; scale (six scenarios × three captures) and task type (spectrum description, not modulation classification) added; authors named. Evidence: 2605.04676 §III, §III-E.
23. OSCAL: "identifier looks implausible" → the id is valid (30 November 2026); RML22 dataset, Qwen3-0.6B backbone, 10.4M trainable parameters, 98.8% 8PSK → QPSK absorption added. Evidence: 2611.40870 metadata and §4.
24. Lead 2510.04927: title "Federated Self-Supervised Learning for Automatic Modulation Classification under Non-IID and Class-Imbalanced Data" → "Federated Self-Supervised Modulation Classification under Non-IID and Imbalanced Data". Evidence: arXiv metadata.
25. Mohamed et al. (2610.04289): "under a matched parameter budget, combining several self-supervised objectives beats widening the model" → fused frozen encoders beat single-objective encoders on all six tasks with about one-third of their parameters, and the multi-branch model keeps much of that gain at single-encoder size. Evidence: abstract.
26. Unconfirmed lead (b), "per-model numbers on RML2016.10a for Radio-FM, EMind and SpectrumFM": not found → found in Radio-FM Table IV (60.95-63.75%); the unchecked "62.14 for EMind" excerpt is superseded. Evidence: 2608.05793 Table IV.
27. LWM-Spectro modulation task: unspecified → five OFDM-subcarrier constellations (BPSK, QPSK, 16/64/256-QAM) from a scenario not used in pretraining, 2-256 labelled samples per class; parameter total 4.8M (per RFPrompt). Evidence: 2601.08780 §V-A; 2605.03279 §IV-F.

**Removed:** arXiv 2606.09085, withdrawn by its authors (arXiv comment on v2, 10 September 2026: "This preprint is withdrawn by the authors. The manuscript needs major revision and will be resubmitted later").
