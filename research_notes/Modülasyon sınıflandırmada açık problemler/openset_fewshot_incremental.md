# Open-set recognition, unknown-signal / OOD detection, zero-shot, few-shot and class-incremental learning for modulation classification (2023-2026)

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the
project's finding 5 as frame length or symbol count setting the high-SNR
QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy
replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700
training frames per (class, label) and 1.39% at 5,600, at the same 128
samples. More frames also brought 8× the gradient updates, and the two are not
yet separated. The 64- and 32-sample counts were measured at 700 training
frames per cell; whether shorter frames would also fall with more data is
untested. The notes below are left as written.*

**Access note (first pass), read before using any number below.** Research date: 9 December 2026.
Only the web *search* tool worked in that session. Page fetching was blocked
(`arxiv.org` and `pmc.ncbi.nlm.nih.gov` were outside the session's allowed network
domains), and the shared search budget ran out after 38 successful queries (a
further 7 were refused). Consequences for the first pass:

- No paper was read in full. Numbers came from search-result excerpts and were
  marked **(abstract)**, **(body excerpt)** or **(search summary, location in
  paper not confirmed)**.
- Several results tables could not be retrieved; they are listed under Gaps,
  not filled from memory.
- arXiv identifiers of the form 2611.xxxxx are November 2026 submissions; they
  are preprints, not peer-reviewed.

**Second pass, 10 December 2026.** The abstract page and the full text (HTML, else
PDF) of every arXiv work cited here were read on arxiv.org. Claims checked
against the paper's body are marked **(body, checked)**; claims checked against
the arXiv abstract are marked **(abstract, checked)**. Seven web searches were
spent on journal-only works. Whatever still carries **[UNVERIFIED]** could not
be checked. The final section lists every correction with its evidence.

References to "project finding N" point to the numbered list in the reader's own
project context; that file is background only and is not cited as a source.

---

## Q1. Which open-set recognition and OOD detection methods are applied to AMC, with what protocols and results?

### Takeaway
Open-set AMC in 2023-2026 is a set of method families (reconstruction,
prototype/boundary learning, EVT/OpenMax, few-shot prototypes, post-hoc density
scores, and since 2026 language-model abstention), each evaluated on the authors'
own choice of held-out classes; the metrics are AUROC, OSCR or accuracy-based
known/unknown rates, but the splits, SNR ranges and datasets differ from paper
to paper, so the numbers are not comparable. The most informative 2026 result is
not a headline number but a per-class one: detection of an unseen class
collapses when a near-duplicate known class exists (8PSK with QPSK known:
per-class AUC 46.99), and the same paper tabulates which known class absorbs
every held-out class.

### Cited Findings

**Method families and what each paper reports**

- *Reconstruction with class-conditional vectors.* "Class Information Guided
  Reconstruction for Automatic Modulation Open-Set Recognition" (Ziwei Zhang,
  Mengtao Zhu, Jiabin Liu, Yunjie Li, Shafei Wang; IEEE Trans. Cognitive
  Communications and Networking 11(2):1103-1118, 2025, DOI
  10.1109/TCCN.2024.3460769; arXiv 2312.13023, v2 14 Apr 2024). An autoencoder
  whose latent code must match a Class Conditional Vector, plus a mutual
  information loss and a denoising module (Restormer); unknowns are those with
  large reconstruction loss. The paper states the closed-set risk directly:
  unknown samples are "forcibly misclassified into known classes" (abstract,
  checked). **What the arXiv v2 body evaluates (body, checked):** *radar*
  waveforms, not communication modulations — 11 types (LFM, Costas, Frank,
  P1-P4, T1-T4) as 80 × 80 time-frequency images, 500 samples per type and SNR;
  dataset D1 with 7 known and 4 unknown types, D2 with openness varied, D3 five
  subsets of measured signals. The metrics are AKS (known-class accuracy), AUS
  (unknown rejection accuracy), a weighted "normalized accuracy", F-measure
  against openness and ROC curves, not AUROC/OSCR tables. The arXiv abstract
  claims the largest gains "in scenarios with a higher proportion of unknown
  classes" and at low SNR, validated on "simulated and measured signals"; the
  journal record reportedly says "simulated, public and real-world datasets"
  (web-search summary), so the journal version may add a public communication
  dataset. That version was not read. —
  [arXiv 2312.13023](https://arxiv.org/html/2312.13023v2);
  [journal record](https://pure.bit.edu.cn/en/publications/class-information-guided-reconstruction-for-automatic-modulation--2/)
- *Adversarial prototype learning.* "APL: Integrated Discriminative Features and
  Robust Boundary for Modulation Open-Set Recognition" (first author not
  retrieved, bibcode ends in "Z"; IEEE Trans. Vehicular Technology vol. 74,
  p. 5724, 2025). Jointly optimises features and decision boundaries by
  iterative refinement for compact clusters (abstract, via search summary). No
  numbers retrieved; not on arXiv. —
  [ADS record](https://ui.adsabs.harvard.edu/abs/2025ITVT...74.5724Z/abstract) [UNVERIFIED]
- *Prototype + diffusion.* "Open-Set Automatic Modulation Recognition Based on
  Circular Prototype Learning and Denoising Diffusion Model" (CPLDiff; authors
  not retrieved; Electronics 14(3):430, 2025). Unknown score = similarity score
  from circular prototype learning combined with a denoising score from a
  diffusion model (abstract). No numbers retrieved; not on arXiv. —
  [MDPI](https://www.mdpi.com/2079-9292/14/3/430) [UNVERIFIED]
- *EVT / OpenMax.* "M-OpenMax" (code repository; described as a VTC2025-Spring
  paper): centre loss combined with OpenMax, an extreme-value-theory
  calibration, to flag unknown modulations (search summary of the repository). —
  [GitHub](https://github.com/CamelliaCode/M-OpenMax) [UNVERIFIED]
- *Boundary-aware pyramid network.* "Boundary-Aware Learning for Robust
  Automatic Modulation Recognition Based on Adaptive Pyramid Network" (Li et al.,
  IET Radar, Sonar & Navigation, 2025): open-set recognition of modulations
  unseen in training, evaluated on simulated and measured data (search summary).
  — [Wiley](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/rsn2.70097) [UNVERIFIED]
- *Semi-supervised open-set.* "SOAMC: A Semi-Supervised Open-Set Recognition
  Algorithm for Automatic Modulation Classification" (Chengliang Di, Jinwei Ji,
  Chao Sun, Linlin Liang; Electronics 13(21):4196, 26 Oct 2024; preprint
  202409.2099 on preprints.org). Label propagation over unlabelled samples;
  newly emerging categories are treated as incremental categories; with 5, 10
  and 20 labelled samples per category and SNR it beats FreeMatch by 2, 4 and 3
  points (web-search summary of the abstract). The claim that it reports WBFM
  often labelled AM-DSB and 16QAM often labelled 64QAM [UNVERIFIED] (first-pass
  body excerpt; not re-surfaced, and the dataset was not confirmed). —
  [doi](https://doi.org/10.3390/electronics13214196)
- *Few-shot open-set.* "FSOS-AMC: Few-Shot Open-Set Learning for Automatic
  Modulation Classification Over Multipath Fading Channels" (Hao Zhang, Fuhui
  Zhou, Qihui Wu, Chau Yuen; IEEE Internet of Things Journal 12(12):18718-18731,
  2025, DOI 10.1109/JIOT.2025.3557973; arXiv 2410.10265). Multi-sequence
  multi-scale attention network, meta-prototype training, modular open-set
  classifier; claims better accuracy and AUROC than prior work, especially at low
  SNR (abstract, checked). Two protocols (body, checked): on **RadioML 2016.10a**
  the methods are trained on 5 known classes in a 5-way 10-shot manner and tested
  on all 11 (openness 15.98%); on HisarMod2019.1 (26 classes, multipath fading)
  on 13 known classes, tested on 26. Closed-set accuracy of the extractor,
  pooled over SNR: 82.81% on RML2016.10a, 76.72% on HisarMod2019.1. In the
  confusion-matrix discussion (a passage that names 8PAM, so the HisarMod set),
  accuracy on unknown modulations is "over 70%", "0.7 vs 0.64" for the
  MSANet-IQ baseline (body, checked). Which five RML2016.10a classes are known
  was not extracted. —
  [arXiv 2410.10265](https://arxiv.org/html/2410.10265v2);
  [NTU record](https://dr.ntu.edu.sg/entities/publication/606c5ea1-a651-45e0-998c-4d58146d2aad)
- *Deep learning + expert features.* "Open Set Wireless Signal Classification:
  Augmenting Deep Learning with Expert Feature Classifiers" (Samuel R. Shebert,
  Benjamin H. Kirk, R. Michael Buehrer; arXiv preprint 2302.03749, 7 Feb 2023).
  The classes are wireless *standards* in shared spectrum, not modulations. A
  hybrid of a deep classifier and expert-feature classifiers "manages to detect
  unknown classes at nearly 100% accuracy", reaches 95% known-class accuracy at
  15 dB SNR, and is 2 to 7 times less complex than expert-feature classifiers
  alone (abstract, checked). The same group's earlier CNN-only paper (Shebert,
  Martone, Buehrer; arXiv 2108.01656, Aug 2021) trained on 4G LTE, 5G NR,
  802.11ax, BLE 5.0 and NB-IoT and tested on unseen OFDM, SC-FDMA, SC, AM and
  FM signals: the closed-set classifier reaches 94.5% on known signals above
  0 dB, the open-set one retains 86% on known signals and detects **95.5%** of
  unknowns above 0 dB (abstract, checked). —
  [arXiv 2302.03749](https://arxiv.org/abs/2302.03749);
  [arXiv 2108.01656](https://arxiv.org/abs/2108.01656)
- *Hierarchy + post-hoc density score.* "Conditional-Hierarchical Open-Set Deep
  Learning for Robust Radio Signals Intelligence" (Mohammad Aljarrah, Emad
  Alsusa; arXiv preprint 2611.25304, v1 18 Nov, v2 30 Nov 2026). STFT images,
  three-level hierarchy over seven UAV types in two flight modes and eight
  terrestrial classes (five communication waveforms — B-FM, GFSK, CPFSK, DSB-AM,
  SSB-AM — and three radar), 1,024-sample frames, SNR −10 to 20 dB. Two
  Gaussian mixture models, fitted post hoc to embeddings and to logits, are
  combined by **adaptive sequential fusion**: the embedding detector decides
  when its score lies in a certainty region, otherwise the logit detector
  decides (body, checked). Embedding-GMM AUROC ≈ 1.0000 (accuracy 97.75%),
  logit-GMM 0.9645 (95.63%); both flag all 1,200 OOD samples, with 54 against
  105 false positives (body, checked). The confusions DSB-AM → SSB-AM 30.9% and
  MP2-HO → AIR-HO 25.0% are **closed-set confusions among known classes** in the
  baseline CNN's level-3 matrix (body, checked), not routing of unknowns. Which
  signals serve as OOD was not found in the passages read. "Extensive
  simulations and experimental proof-of-concept" (USRP-B210 transmitter,
  Deepwave AIR-T receiver). — [arXiv 2611.25304](https://arxiv.org/abs/2611.25304)
- *Language-model abstention.* "Teaching Pretrained Language Models to Abstain
  on Unseen Radio Signals via Complementary Candidate Lists" (Ruixiang Zhang,
  Zinan Zhou, Yezhuo Zhang, Xuanpeng Li; arXiv preprint 2611.40870, 30 Nov
  2026). Method OSCAL: a frozen pretrained language model is adapted to
  waveforms by candidate-conditioned instruction tuning; every training prompt
  lists candidate modulations plus an "UNKNOWN" option, with the true label
  sometimes absent from the list. Protocol (body, checked): **four nested RML22
  open-set splits u2-u5 over 0-20 dB (11 SNRs), one stratified 60/20/20 split,
  training seed 42**; 13,200 training frames per known class; every test fold
  holds 400 frames per class and SNR, so 4,400 frames per unseen class. u2
  holds out QAM16 and QAM64, u3 adds 8PSK, u4 adds QPSK, u5 adds AM-DSB. Against
  18 baselines run on the identical splits (including post-hoc MLS and Energy
  scores on the same backbone), OSCAL lifts mean OSCR by 6.67 points (83.39
  against 76.72 for MLFDL) and worst-case OSCR by 7.86 points (73.49 against
  65.63 for LGFSCN); on u5 it has the highest AUROC (81.95) "despite lower Acc
  and higher FPR95" (body, checked). —
  [arXiv 2611.40870](https://arxiv.org/html/2611.40870v1)
- *Predictive uncertainty.* In "PRISM-AMC: Replay-Free Continual Learning for
  Automatic Modulation Classification" (Usman Akram, Matthew Graham, Haris
  Vikalo; arXiv preprint 2611.06066, 4 Nov 2026), Appendix A, an MC-dropout
  epistemic-uncertainty score (M = 50 passes) gives an **average AUROC of 0.696
  across eleven leave-one-class-out experiments on the MIGOU dataset**; with
  BPSK, PAM4, 8PSK and QAM64 held out the AUROC is 0.971, 0.967, 0.935 and
  0.916, while held-out WBFM, GFSK, QAM16, AM-SSB and AM-DSB score 0.484-0.540,
  and "the mean uncertainty of the held-out class is not clearly separated from
  that of the known classes" (body, checked). MIGOU is **over-the-air** data
  (USRP B210, recorded at 1 m and 6 m, average SNR 37 and 22 dB), 128-sample
  frames, the same eleven class names as RadioML 2016.10a (body, checked). The
  authors conclude that this class dependence "motivates combining epistemic
  uncertainty with an additional feature-space novelty measure, such as the
  distance or cosine similarity ... to the known-class prototypes" (body,
  checked). — [arXiv 2611.06066](https://arxiv.org/abs/2611.06066)
- *Training-free LLM prompting.* "Plug-and-Play AMC: Context Is King in
  Training-Free, Open-Set Modulation with LLMs" (Mohammad Rostami, Atik Faysal,
  Reihaneh Gh. Roshan, Huaxia Wang, Nikhil Muralidhar, Yu-Dong Yao; arXiv
  2505.03112; WOCC 2025, pp. 345-350). Cumulant features are written into a
  text prompt with labelled exemplars. With DeepSeek-R1-Distill-Qwen-7B the
  exemplar context raises **"cleaned" accuracy** from 14.35% to 54.52%
  (noiseless) and from 13.66% to 27.81% (noisy, −10 to 10 dB); the raw
  accuracies in the same table are 12.6 → 19.3% and 11.8 → 5.2%. o3-mini reaches
  69.92% overall (72.4% cleaned) at −10 to 10 dB (body, checked; synthetic data;
  how "cleaned" differs from raw was not extracted). No number for *unseen*
  modulation classes was found despite "open-set" in the title. —
  [arXiv 2505.03112](https://arxiv.org/html/2505.03112v1)
- The follow-up "DiSC-AMC: Token- and Parameter-Efficient Discretized Statistics
  In-Context Automatic Modulation Classification" (same six authors; arXiv
  2510.00316 v1, 30 Sep 2025; v2 of 27 Mar 2026 is retitled "Large Language
  Models Can Perform Automatic Modulation Classification via Discretized
  Self-supervised Candidate Retrieval") states in the v1 body that "Open-set
  recognition can be enabled by simply incorporating an 'unknown' class into the
  prompt's options" (body, checked); no measurement of that claim. The v2
  abstract's "OOD accuracy" (82.50%) is an SNR shift (−11 to −15 dB), not
  unseen classes (abstract, checked). —
  [arXiv 2510.00316v1](https://arxiv.org/html/2510.00316v1)
- *Wideband and overlapping signals.* An Edinburgh code/data release (2025)
  combines a single-shot detector with open-set recognition to detect and
  classify wideband signals including unseen schemes; a Heriot-Watt paper,
  "Open-Set Multi-Label Automatic Modulation Classification for Overlapping
  Radio Frequency Digital Communications", treats overlapping transmissions as
  multi-label classification with explicit unknown rejection (search summaries;
  no numbers; not found on arXiv). — [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/9102);
  [Heriot-Watt portal](https://researchportal.hw.ac.uk/en/publications/open-set-multi-label-automatic-modulation-classification-for-over/) [UNVERIFIED]
- *Security.* "Adversarial Threats to Automatic Modulation Open Set Recognition
  in Wireless Networks" (Yandie Yang, Sicheng Zhang, Kuixian Li, Qiao Tian, Yun
  Lin; arXiv preprint 2405.05022, May 2024). Attacks OSFGSM and OSPGD against
  OpenMax, CenterLoss, CGDL and a GAN-based detector: after the attack the
  predicted probability of open-set signals "migrates to high probability
  regions, and overlaps significantly with the distribution of closed set
  signals, which increases the difficulty of threshold-based classification";
  CenterLoss and CGDL give probabilities close to 1 for most open-set signals
  (body, checked). — [arXiv 2405.05022](https://arxiv.org/html/2405.05022v1)

**Neighbouring RF tasks where the same methods are used**

- "Out-of-Distribution (OOD) Detectors for Open-Set RF Fingerprinting" (Sudeepta
  Mondal, Ganesh Sundaramoorthi; arXiv preprint 2606.12718, June 2026) brings
  post-hoc OOD detectors, with a focus on feature-shaping methods (ReAct, ASH),
  to open-set RF fingerprinting in an information-theoretic framework, and tunes
  them without OOD data; on the POWDER dataset detectors tuned without OOD data
  are "comparable to baselines with access to true OOD tuning data" (abstract
  and body, checked; no numbers extracted). —
  [arXiv 2606.12718](https://arxiv.org/abs/2606.12718)
- "Calibrated Open-Set Prototypes for Cross-Domain Radio-Frequency Emitter
  Recognition" (Electronics 15(14):3077, 2026): on its main POWDER protocol
  69.47% open-set macro-F1, 58.99% unknown-F1, 86.73% AUROC; on the harder
  Hovering-UAV protocol unknown-F1 falls to 38.67% (search summary of the
  paper's results). A second-pass web search for the exact title found nothing.
  — [doi](https://doi.org/10.3390/electronics15143077) [UNVERIFIED]
- "Cognitive Fusion of ZC Sequences and Time-Frequency Images for
  Out-of-Distribution Detection of Drone Signals" (Jie Li, Jing Li, Lu Lv,
  Zhanyu Ju, Fengkui Gong; arXiv preprint 2601.18326, Jan 2026): Zadoff-Chu
  features derived from DJI protocols fused with time-frequency images;
  improvements of 1.7% and 7.5% in the identification and OOD-detection metrics
  over existing algorithms (abstract, checked). —
  [arXiv 2601.18326](https://arxiv.org/abs/2601.18326)
- Open-set specific-emitter identification in 2025: complex-valued CNN with
  incremental learning at the classifier (Sun et al., IET Communications 2025);
  adversarial reciprocal point learning for radar emitters, with AUROC as the
  main metric (Signal Processing, 2025); a multi-binary network with feature
  disentanglement (Signal Processing, 2025) (search summaries; no numbers
  retrieved). — [IET Communications](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/cmu2.12726);
  [ARPL radar](https://www.sciencedirect.com/science/article/abs/pii/S0165168425002518);
  [multi-binary](https://www.sciencedirect.com/science/article/abs/pii/S0165168425004608) [UNVERIFIED]

### Inferences
- The field's default evaluation is "pick a few classes, hold them out, report
  AUROC/OSCR pooled over classes and over an SNR range". The pooled number hides
  exactly the effect that OSCAL's per-class table exposes (8PSK at AUC 47 in u3,
  at 90 in u4). (inference)
- Two independent 2026 results put a ceiling on score-based detection.
  PRISM-AMC's 0.696 average over eleven leave-one-out runs on over-the-air data
  is four classes above 0.91, five at 0.484-0.540 (chance), and two (QPSK,
  CPFSK) not given in the passage read; OSCAL's 8PSK result shows the mechanism.
  This **extends project finding 3**: if unseen classes land confidently in a
  family member, confidence- or uncertainty-based detectors have little to work
  with. (inference)
- Shebert et al.'s near-100% unknown detection from expert features, against
  the weak uncertainty-based numbers, suggests that detectors built on
  *different inputs* behave differently on unknowns. The caveat is that their
  classes are wireless standards, which differ far more than modulations do.
  This is the open-set version of the next step named after **project finding
  8** (the networks share their errors; a detector with different inputs is the
  untested option). (inference)
- OSCAL pools label range 0-20 dB on RML22 with a single seed, although its test
  counts are large (4,400 frames per unseen class). The reader's practice (many
  seeds, decisions counted per point, measured SNR instead of labels, **project
  finding 4**) is stricter than what the open-set literature reports.
  (inference)

### Gaps
- AUROC/OSCR tables of APL, CPLDiff and M-OpenMax were not retrievable; CIR's
  arXiv version reports known/unknown accuracies rather than AUROC; FSOS-AMC's
  AUROC values and its RML2016.10a known/unknown class lists were not extracted.
- A search excerpt stated that one open-set paper holds out "GMSK, 32APSK,
  OQPSK, 8ASK, BPSK" on RadioML 2018.01A and that openness is varied by the
  number of unknown types. It is **not** CIR's arXiv version (which uses radar
  waveforms); remaining candidates are CIR's journal version and Chen, Xu, Qin
  (IEEE Communications Letters 2023, see Unconfirmed leads). Not usable until
  attributed.
- Standard post-hoc OOD scores side by side on a fixed AMC protocol: OSCAL's 18
  baselines include post-hoc MLS and Energy on its own backbone, but no AMC paper
  found compares MSP, max-logit, energy, Mahalanobis, kNN and ReAct as such; the
  RF-fingerprinting preprint above does this for emitters.
- Whether any AMC paper separates covariate shift (new channel, new generator)
  from semantic shift (new modulation) in open-set evaluation: none found. A
  2026 RF-fingerprinting preprint shows the two interact (see Additions,
  arXiv 2607.02567).

---

## Q2. When a classifier meets an unseen modulation, which known class does it assign it to? Has anyone studied whether it lands in the same family?

### Takeaway
Partly. The Nov 2026 OSCAL preprint tabulates, for every held-out class in four
nested RML22 splits (14 class-split cases), which known class absorbs it before
thresholding, and summarises that "routing absorption follows modulation
physics": unseen 8PSK goes to QPSK (98.8%) when QPSK is known and to BPSK when it
is not, and unseen AM-DSB to WBFM (99.9%). When no member of the unseen class's
family is known, the frames still go to a structurally near class (QAM16/QAM64 to
8PSK, QPSK or PAM4) — and in one split to CPFSK. Smaller, incidental evidence
points the same way in radar waveforms (CIR) and composite modulations (QPSK to
8PSK, 88.8%). I found no study that does what the reader did — a full
leave-one-class-out over all classes, scored against a pre-registered family map
with a stated chance level and repeated across architectures. Project finding 3
(16 of 24, chance 3.5) is confirmed in direction and has no direct counterpart.

### Cited Findings
- OSCAL, Table 5, "Per-class unseen absorption and threshold-free separation"
  (body, checked; pooled 0-20 dB labels, seed 42, 4,400 test frames per unseen
  class). Dominant known absorber (share of the unseen class's frames) and
  per-class AUC:
  - u2 (QAM16, QAM64 unseen): QAM16 → 8PSK 57.4%, PAM4 25.7%, AUC 90.02;
    QAM64 → 8PSK 51.5%, PAM4 31.6%, AUC 91.06.
  - u3 (+8PSK): 8PSK → QPSK 98.8%, AUC 46.99; QAM16 → QPSK 93.3%, AUC 86.40;
    QAM64 → QPSK 90.9%, AUC 89.40.
  - u4 (+QPSK): 8PSK → BPSK 86.7%, AUC 89.63; QAM16 → PAM4 83.9%, AUC 95.18;
    QAM64 → PAM4 87.2%, AUC 94.23; QPSK → BPSK 87.1%, AUC 87.41.
  - u5 (+AM-DSB): AM-DSB → WBFM 99.9%, AUC 82.36; 8PSK → BPSK 95.9%, AUC 84.25;
    QPSK → BPSK 94.1%, AUC 83.11; QAM16 → CPFSK 61.6%, AUC 80.11; QAM64 →
    CPFSK 65.8%, AUC 79.89.
  The authors: "98.8% of unseen 8PSK waveforms are absorbed by their closest
  phase-modulation neighbor QPSK, collapsing per-class AUC to 46.99 ... and
  explaining why u3 is the hardest split"; "routing absorption follows
  modulation physics, yet only a true near-duplicate collapses score ranking"
  (body, checked). The CPFSK destination in u5 is not explained in the passages
  read. — [arXiv 2611.40870](https://arxiv.org/html/2611.40870v1)
- Uncertainty-based detection over eleven leave-one-class-out runs averages
  AUROC 0.696 on over-the-air MIGOU data, with only BPSK, PAM4, 8PSK and QAM64
  above 0.91 (body, checked; PRISM-AMC Appendix A, see Q1). The paper reports
  detectability, not which known class receives the held-out frames. —
  [arXiv 2611.06066](https://arxiv.org/abs/2611.06066)
- A frozen linear probe on the tokenizer embedding of the RFShape foundation
  model identifies the **modulation family at 96.4 ± 0.2%** but the **exact
  class at only 45.4 ± 0.8%**; unfreezing the tokenizer gives 96.9 ± 0.2 and
  50.0 ± 0.9 (body, checked). The dataset is EDGX's 37 modulation schemes in six
  families (OOK, ASK, PAM, PSK, QAM, OFDM) plus a noise class, where classes in
  a family "differ only by their modulation order" (body, checked). ("RFShape:
  An IQ-Pretrained Wireless Foundation Model for Heterogeneous IQ & CIR
  Representations", Mohammad Cheraghinia, Sebbe Van Der Smissen, Jaron
  Fontaine, Delia Rico, Eli De Poorter, Adnan Shahid; arXiv 2611.03947, 2 Nov
  2026.) — [arXiv 2611.03947](https://arxiv.org/html/2611.03947)
- In compositional zero-shot recognition of composite modulations, "the
  zero-shot accuracy is expected to vary depending on which CM type is held out
  as unseen" (body, checked). The failure cases follow known-class overlap: with
  QPSK-LFM held out, "88.8% of QPSK samples are misclassified as 8PSK" by the
  inner-layer branch, an overlap already present between known 8PSK and QPSK
  during training; with 32QAM-MSK held out, 66.9% of MSK samples go to the
  outer-layer class NONE (body, checked). ("Compositional Zero-Shot Recognition
  based on Tangent Space Disentanglement for Composite Modulation Signals",
  Yurui Zhao, Xiang Wang, Zhitao Huang, Baoguo Li; arXiv 2607.13463, 15 Jul
  2026.) — [arXiv 2607.13463](https://arxiv.org/html/2607.13463)
- CIR (radar waveforms, arXiv version): when T1 is introduced as unknown, "the
  high similarity between the T1 and T3 modulations means that they can easily
  be confused and misclassified as each other, leading to the sudden drop of UCI
  performance"; likewise T2 against T4 and LFM (body, checked). CIR's motivation
  is the forced misclassification of unknowns into known classes (abstract,
  checked). — [arXiv 2312.13023](https://arxiv.org/html/2312.13023v2)
- FSOS-AMC states the field's default in so many words: "the unknowns may belong
  to various classes, and their specific classifications are not the primary
  focus of the open-set recognition" (body, checked). —
  [arXiv 2410.10265](https://arxiv.org/html/2410.10265v2)
- The 6G wireless-signal-recognition survey: unknown classes "are often
  misclassified as one of the KKCs [known classes] with high probability" (body,
  checked; arXiv 2503.08091, Section VII-B). —
  [arXiv 2503.08091](https://arxiv.org/html/2503.08091v1)
- Closed-set confusions on known classes follow the same pairs: SOAMC reports
  WBFM labelled AM-DSB and 16QAM labelled 64QAM. —
  [doi](https://doi.org/10.3390/electronics13214196) [UNVERIFIED]
- The conditional-hierarchical open-set preprint uses a hierarchy (UAV versus
  terrestrial, then type, then class) as an architectural prior and claims that
  "no existing work has integrated conditional hierarchical classification and
  open-set recognition into a unified framework for RF signal intelligence"
  (body, checked). It builds the hierarchy in; it does not test whether a flat
  classifier discovers it. — [arXiv 2611.25304](https://arxiv.org/abs/2611.25304)

### Inferences
- **Confirms project finding 3, with a qualification.** Wherever a same-family
  neighbour is known, OSCAL's unseen digital classes go to it (8PSK → QPSK, and
  8PSK or QPSK → BPSK once QPSK is removed), on a different dataset (RML22) and a
  very different model class (a language-model backbone), which adds a sixth
  architecture family to the reader's five. AM-DSB → WBFM is same-family only if
  the family is "analog"; under a map that separates AM from FM it is a
  cross-family assignment. (inference)
- **Extends project finding 3.** OSCAL's nested design measures what the
  reader's leave-one-out does not: where frames go when the *whole* family is
  removed (QAM with no QAM known goes to 8PSK/QPSK/PAM4, and once to CPFSK). It
  also separates *where* the unknown is routed (argmax) from *whether a score
  still separates it* (AUC): AM-DSB is routed 99.9% into WBFM and keeps AUC 82;
  8PSK is routed 98.8% into QPSK and has AUC 47. Routing concentration alone
  does not predict detectability; "near-duplicate" needs a quantitative
  definition. Nobody appears to have supplied one. (inference)
- **Touches project finding 9**: the AM-DSB/WBFM pair is the destination pair in
  OSCAL's u5 as well, and on over-the-air MIGOU, with RML2016.10a's class names,
  WBFM and AM-DSB are among the weakest classes even under joint training
  (63.0% and 52.4%, PRISM-AMC Table IX, see Q5). Whether the bare-carrier
  artefact drives either result is not addressed by either paper. (inference;
  open)
- RFShape's 96.4% family / 45.4% fine probe result says the same thing from the
  representation side: family is what a self-supervised IQ model encodes first,
  and the order within a family is what it lacks. (inference)
- 8PSK at AUROC 0.935 under MC-dropout (MIGOU, QPSK known) versus per-class AUC
  46.99 in OSCAL's u3 (RML22, QPSK known) looks like a contradiction. Datasets
  (over-the-air versus synthetic), scores and models all differ, so it cannot be
  resolved from the papers; it is a concrete thing to test. (inference)

### Gaps
- No paper found reports a full routing matrix from leave-one-class-out over all
  classes of RadioML 2016.10a, RML22 or RadioML 2018.01A, nor a chance-corrected
  family score. OSCAL's Table 5 is the closest (14 rows, nested splits, one
  seed). The reader's result appears to be new in that form.
- No paper found relates the routing destination to a model-free signal distance
  (cumulants, constellation geometry, spectrum). OSCAL argues from "physical
  proximity" qualitatively.

---

## Q3. Zero-shot recognition from attributes or semantic descriptions, and discovery / clustering of unknown signal types: what exists?

### Takeaway
Zero-shot AMC exists in three forms: hand-designed constellation attributes
(2020-2025), vision-language or language models matched to textual prototypes
or answering multiple-choice questions (2025-2026), and compositional zero-shot
for composite modulations (2026). Discovery of new classes is younger:
novel/generalized category discovery for radio signals appears in 2024-2026,
mostly on emitter or UAV data, with almost no reported numbers on standard AMC
sets in what I could retrieve.

### Cited Findings

**Zero-shot**

- "Zero-Shot Modulation Recognition via Knowledge-Informed Waveform Description"
  (Ying Chen, Xiang Wang, Zhitao Huang; IEEE Signal Processing Letters 32:21-25,
  2025, DOI 10.1109/LSP.2024.3491013). Defines a constellation-based semantic
  attribute set for amplitude-phase modulations, aligns waveform and attribute
  representations, and can "reason the labels of unseen waveform types with the
  guidance of the attribute description" rather than only flagging them;
  evaluated on few-shot and zero-shot tasks (abstract via web-search summary and
  dblp). No accuracy retrieved; not on arXiv. —
  [dblp](https://dblp.dagstuhl.de/rec/journals/spl/ChenWH25.html);
  [IEEE](https://ieeexplore.ieee.org/iel8/97/10802935/10742404.pdf)
- "Zero-Shot Automatic Modulation Recognition Using a Large Vision-Language
  Model" (IEEE Trans. Communications, published 18 Sept 2025, DOI
  10.1109/TCOMM.2025.3611710; existence, date and DOI confirmed via the
  OpenAlex record). Method as described by the first pass: a pretrained
  vision-language model describes several views of the signal under preset
  prompts, and the prediction matches those descriptions to manually defined
  semantic prototypes [UNVERIFIED: method and authors not checked]. No
  accuracy retrieved. —
  [IEEE](https://ieeexplore.ieee.org/iel8/26/11314911/11172351.pdf)
- "Seeing Radio: From Zero RF Priors to Explainable Modulation Recognition with
  Vision Language Models" (Hang Zou, Bohao Wang, Yu Tian, Lina Bariah, Chongwen
  Huang, Samson Lasaulce, Mérouane Debbah; arXiv preprint 2601.13157, v1 19 Jan,
  v2 15 Feb 2026). A 57-class RF visual-question-answering benchmark; parameter-
  efficient fine-tuning lifts a general VLM "from around 10% to nearly 90%" (v2
  abstract, checked; v1 worded it as 90% against 10% for the base models). The
  primary evaluation is 10-way multiple choice. **Out-of-vocabulary test (body,
  checked):** 4, 8 or 16 of the 57 classes are excluded from training while the
  full label space is kept at evaluation; with the joint time-series +
  spectrogram image, accuracy falls from 89.55% (no excluded classes) to 78.90%
  (16 excluded); spectrogram-only from 76.10% to 68.15%. Whether these figures
  are accuracy on the excluded classes alone is not stated in the passage read.
  — [arXiv 2601.13157](https://arxiv.org/abs/2601.13157)
- "Compositional Zero-Shot Recognition based on Tangent Space Disentanglement
  for Composite Modulation Signals" (Yurui Zhao, Xiang Wang, Zhitao Huang,
  Baoguo Li; arXiv preprint 2607.13463, 15 Jul 2026). A disentangled semantic
  space (logarithmic projection plus a learnable geometric transformation) in
  which layer-wise representations generalise to unseen *combinations*; "over
  93% zero-shot recognition accuracy", robust under combined fading and
  hardware imperfections down to 4 dB SNR (abstract, checked). Accuracy varies
  with which combination is held out; within the paper's lightweight
  convolutional backbone the spread narrows as depth grows from one to four
  layers, but deeper off-the-shelf architectures with comparable known-class
  accuracy have "markedly lower" zero-shot accuracy (body, checked). —
  [arXiv 2607.13463](https://arxiv.org/html/2607.13463)
- Context, pre-2023: "Towards scalable zero-shot modulation recognition"
  (ModRec-0, VTC 2020) builds attributes by hand from theoretical
  constellations; MODELESS (SECON 2021) argues that "attribute-based zero-shot
  learning requires expert input in the attribute design phase, which is
  prohibitive in the modulation recognition context" and uses constellation
  similarity instead (body excerpts; not on arXiv). —
  [ModRec-0](https://www.cs.albany.edu/~petko/lab/papers/zbz2020vtc.pdf);
  [MODELESS](https://www.cs.albany.edu/~mariya/lab/papers/modeless_secon21.pdf) [UNVERIFIED]
- Language-model systems for which no unseen-class evaluation was retrieved
  (existence, authors and dates checked): RadioLLM (Shuai Chen et al., arXiv
  2501.17888, submitted to IEEE JSAC), RF-GPT (Hang Zou et al., arXiv
  2602.14833), PReD (Zehua Han et al., arXiv 2603.28183, Mar 2026), LEMMO
  (Mingkai Li et al., arXiv 2611.09476, Nov 2026), and AMR-LLM, "Knowledge-
  Enhanced Multi-Modal Automatic Modulation Recognition via Large Language
  Models" (IJCAI 2026, title confirmed by web search). —
  [RadioLLM](https://arxiv.org/abs/2501.17888);
  [RF-GPT](https://arxiv.org/abs/2602.14833);
  [PReD](https://arxiv.org/abs/2603.28183);
  [LEMMO](https://arxiv.org/abs/2611.09476);
  [AMR-LLM](https://www.ijcai.org/proceedings/2026/486)

**Discovery and clustering of unknowns**

- "Class-aware contrastive learning for radio signal generalized category
  discovery" (first author Jie Chen; Engineering Applications of Artificial
  Intelligence vol. 176, article 114742, 2026). A contrastive framework (CACL)
  for generalized category discovery in open-world modulation recognition:
  recognise known classes and find novel ones in unlabelled data under partial
  supervision (abstract, via search summary). No numbers retrieved. —
  [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0952197626010249) [UNVERIFIED]
- "PCSP: A Novel Class Discovery Algorithm for Radio Signal Classification"
  (2024; title-level) and "Generalized category discovery in radio frequency
  fingerprint identification" (title-level) show the same idea reaching radio
  signals and emitters. Neither found on arXiv. —
  [PCSP](https://bohrium.dp.tech/paper/arxiv/32c085fd0f196df6ef21833fade94b561d2c91d25994b6caeb005919472cc6a2);
  [GCD-RFFI](https://pure.bit.edu.cn/en/publications/generalized-category-discovery-in-radio-frequency-fingerprint-ide/) [UNVERIFIED]
- "Incremental Learning-Based Open-Set Classification of Unknown UAVs via RF
  Signal Semantics" (Julie Liu, Irshad A. Meer, Cicek Cavdar, Mustafa Ozger;
  arXiv preprint 2603.24268, Mar 2026, accepted at ICC 2026). Open-set
  recognition, then clustering of rejected signals choosing between K-Means and
  GMM by composite validity scores, then memory-bounded replay to add the new
  classes; real-world UAV RF data, 24 classes (18 known, 6 unknown) (abstract,
  checked). The authors note that "signal diversity and propagation effects can
  still cause mode-dependent fragmentation" (body, checked). —
  [arXiv 2603.24268](https://arxiv.org/abs/2603.24268)
- "Explicit Discrimination-driven Automatic Unknown Class Clustering for
  Open-World Semi-Supervised Learning" (Journal of Electronics & Information
  Technology, 2025): extreme-value modelling of the known-class boundary plus
  automatic clustering of unknowns, tested on CIFAR-10 and measured radar data
  (search summary). — [JEIT](https://jeit.ac.cn/en/article/doi/10.11999/JEIT251291) [UNVERIFIED]
- "From Identification to Discovery: Holistic RF Fingerprinting via
  Learning-Aided Quantization" (Omer Hazan, Gil Paryanti, Nir Shlezinger; arXiv
  preprint 2610.05979, Oct 2026): closed-set identification, open-set
  recognition and novel-class discovery in one vector-quantised latent space;
  LoRa and WiFi fingerprinting data (abstract, checked). —
  [arXiv 2610.05979](https://arxiv.org/abs/2610.05979)

### Inferences
- Attribute-based zero-shot work is restricted (by its own description) to
  amplitude-phase modulations, where a constellation gives the attributes for
  free. Analog, FSK/CPM and multicarrier classes have no agreed attribute
  vocabulary in what I retrieved. (inference)
- **Extends project finding 3**: zero-shot methods *assume* that an unseen
  class is describable by attributes shared with its family. The reader's
  leave-one-out result is the empirical test of that assumption for a network
  trained with no attributes at all; 16 of 24 says the family structure is
  largely learned unaided, and the 8 misses (APSK to QAM, FM to GMSK) say where
  a hand-made attribute table and the network's own similarity disagree. The
  compositional paper's QPSK → 8PSK failure shows the same: zero-shot fails
  where known classes already overlap. (inference)
- The discovery pipeline everyone converges on is detect, cluster, relabel,
  add incrementally (the UAV preprint is an explicit instance). Each stage is
  usually evaluated separately; no paper found gives an end-to-end error budget
  for AMC. (inference)

### Gaps
- Zero-shot accuracies for the SPL 2025 and TCOM 2025 papers.
- Whether "Seeing Radio"'s out-of-vocabulary accuracy is measured on the
  excluded classes or on all classes.
- Any GCD/NCD number on RadioML 2016.10a / 2018.01A (clustering accuracy, number
  of classes estimated).
- Whether the number of unknown classes is estimated or given in the radio GCD
  papers.

---

## Q4. Few-shot AMC: what accuracy at 1, 5, 10 shots, on which data?

### Takeaway
Reported few-shot numbers range from about 40-50% (RadioML 2016.10a with one
labelled frame per class and SNR; plain prototypical networks, 5-way 5-shot,
RadioML 2018.01A) to about 90% (recent relation/attention networks, 5-way
5-shot) and "up to" 99.67% (one labelled sample per class, linear probe on a
pretrained IQ foundation model, on its own 7-class over-the-air testbed). These
are not comparable: way-count, SNR range, "peak" versus "average", whether the
test classes are new or the same as training, and in-distribution versus
transfer all differ. On RadioML 2016.10a, the reader's dataset, foundation
models transfer poorly (38.1% at 50 labels per class for IQFM).

### Cited Findings
- Baseline level: a cross-domain few-shot study reports **50.82 ± 0.48%** for a
  prototypical network in a **5-way 5-shot** setting on RadioML 2018.01A (body
  excerpt, via search summary; SNR range not retrieved). Source: "Towards
  cross-domain few-shot modulation classification: a feature transformation
  graph neural network approach" (authors and journal not confirmed; 2026,
  "article in press"; a second-pass web search for the title found nothing). —
  [PMC12979580](https://pmc.ncbi.nlm.nih.gov/articles/PMC12979580/) [UNVERIFIED]
- Context, about 2021-2022: "AMCRN: Few-Shot Learning for Automatic Modulation
  Classification" reports prototypical network 52.9% / 51.1% (1-shot / 5-shot),
  relation network 81.6% / 83%, and its own method above 90% ("about 93%")
  (search summary; dataset and SNR not confirmed; note the prototypical 5-shot
  figure is *below* its 1-shot figure as quoted). —
  [ResearchGate](https://www.researchgate.net/publication/357040102_AMCRN_Few-Shot_Learning_for_Automatic_Modulation_Classification) [UNVERIFIED]
- "AR-RN: Attentive Residual Relation Network for Few-Shot Automatic Modulation
  Classification" (ACM Digital Library, DOI 10.1145/3819765.3819768; 2025-era
  per the search): peak accuracy 90.45%, average 88.25% "in the effective SNR
  range", 5-way 5-shot (search summary; dataset not confirmed). —
  [ACM](https://dl.acm.org/doi/full/10.1145/3819765.3819768) [UNVERIFIED]
- "STTMC: A Few-Shot Spatial Temporal Transductive Modulation Classifier" (IEEE,
  2024): accuracy exceeds other transfer-learning and few-shot models "by
  approximately 3%-12%" in 5-way and 10-way 5-shot settings (abstract). —
  [IEEE](https://ieeexplore.ieee.org/document/10497130/) [UNVERIFIED]
- "Leveraging Machine Learning Classifiers in Transfer Learning for Few-Shot
  Modulation Recognition" (Song Li, Yong Wang, Jun Xiong, Xia Wang; Sensors
  26(2):674, 20 Jan 2026). Protocol: pretrain on an auxiliary set of 12 classes,
  then adapt with classical classifiers (kNN, SVM and others) on **five novel
  classes not present in the auxiliary set**; 1-shot to 20-shot results are
  reported (protocol from body excerpt; the numbers were not retrieved). —
  [MDPI](https://www.mdpi.com/1424-8220/26/2/674) [UNVERIFIED]
- Further few-shot AMC methods. Checked: MCLRL, multi-domain contrastive
  learning with reinforcement learning (Dongwei Xu et al., arXiv 2502.19071,
  Feb 2025; abstract claims, no numbers); a reconstruction-driven vision
  transformer under limited labels (Hossein Ahmadi et al., arXiv 2508.20193,
  Aug 2025), which on RML2018.01A "approaches ResNet-level accuracy with only
  15-20% labeled data" (abstract, checked). Not checked: a reinforcement metric
  meta-learning method (Computers 14(9):346, 2025) and a multi-level comparative
  relation network with class reconstruction (Sensors, 2024) [UNVERIFIED]. —
  [MCLRL](https://arxiv.org/abs/2502.19071);
  [Recon-ViT](https://arxiv.org/abs/2508.20193);
  [RMML](https://doi.org/10.3390/computers14090346);
  [MCRN](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11244464/)
- Foundation models. "IQFM: A Wireless Foundational Model for I/Q Streams in
  AI-Native 6G" (Omar Mashaal, Hatem Abou-Zeid; arXiv preprint 2506.06718, v2
  20 Jun 2025) reports "up to" **99.67% modulation-classification accuracy with
  one labelled sample per class** and 65.45% on angle-of-arrival (abstract,
  checked). The 99.67% is **in-distribution, on the authors' own over-the-air
  multi-antenna testbed with 7 modulation classes**, using task-specific
  self-supervised pretraining (14.27% supervised); the jointly pretrained model
  gives 95.71% with 10 labelled samples per class (body, checked). On **RadioML
  2016.10a**, treated as an out-of-distribution task: 38.1% with 50 samples per
  class (1.5× supervised), and 50.00% against 49.30% supervised with 500 samples
  per class and LoRA (abstract and body, checked). Caution: WirelessJEPA's
  Table I lists IQFM at 60.48% 1-shot on the same testbed modulation task (body,
  checked), so the IQFM figure depends on which IQFM variant is quoted. —
  [arXiv 2506.06718](https://arxiv.org/abs/2506.06718)
- "WirelessJEPA: A Multi-Antenna Foundation Model using Spatio-temporal Wireless
  Latent Predictions" (Viet Chu, Omar Mashaal, Hatem Abou-Zeid; arXiv preprint
  2601.20190, Jan 2026): pretrained on IQFM's testbed data; "quite comparable"
  to IQFM in-distribution and better on four of five OOD tasks, including RML16
  74.8% against 65.9% for IQFM (low-shot transfer protocol; shots behind that
  figure not stated in the passage read); time masking gives 80.75% 1-shot on
  testbed modulation; k-NN on the frozen encoder reaches 99.9% on modulation
  (body, checked). — [arXiv 2601.20190](https://arxiv.org/abs/2601.20190)
- "Multimodal Wireless Foundation Models" (Ahmed Aboulfotouh, Hatem Abou-Zeid;
  arXiv preprint 2511.15162, Nov 2025) is evaluated on five tasks across IQ and
  image-like modalities (abstract, checked); "Fast Wireless Foundation Models
  with Early-Exits" (Omar Mashaal, Hatem Abou-Zeid; arXiv preprint 2606.29640,
  June 2026) proposes "a few-shot best-exit selection method" on a frozen IQFM
  backbone (body, checked). —
  [arXiv 2511.15162](https://arxiv.org/abs/2511.15162);
  [arXiv 2606.29640](https://arxiv.org/abs/2606.29640)
- RFShape (arXiv 2611.03947): frozen probe gives 96.4 ± 0.2% on family, 45.4 ±
  0.8% on exact class, on EDGX's 37 schemes (body, checked; see Q2). —
  [arXiv 2611.03947](https://arxiv.org/html/2611.03947)
- FSOS-AMC combines few-shot and open-set, with a 5-way 10-shot protocol on
  RadioML 2016.10a (see Q1). — [arXiv 2410.10265](https://arxiv.org/html/2410.10265v2)
- The survey "AI Empowered Communication and Radar Modulation Recognition: A
  Survey" (Wei Huang, Pengfei Zhang, Huai Qin, Jixuan Zhou, Hao Zhang, Kaitao
  Meng, Christos Masouros; arXiv 2607.23014, 25 Jul 2026; IEEE Internet of
  Things Journal 2026, DOI 10.1109/JIOT.2026.3730814) distinguishes four
  data-limited scenarios: *few-sample learning* (few labels per class, same
  classes in training and test), *novel-class recognition* ("closely related to
  open-set recognition and zero-shot learning"), *cross-domain adaptation* and
  *distribution-shift learning* (body, checked). —
  [arXiv 2607.23014](https://arxiv.org/abs/2607.23014)

### Inferences
- A 5-way episode drawn from 24 classes is a much easier problem than 24-way
  classification, and is easier or harder depending on whether the five ways
  come from one family. No paper read reports the family composition of
  episodes. Given **project finding 3**, the hard few-shot case is the one where
  the novel class and its sink are both in the episode. (inference)
- IQFM's 99.67% at one shot and RFShape's 45.4% fine-class probe describe
  different difficulties: 7 well-separated in-distribution classes versus 37
  classes that differ only by order within a family. Any foundation-model
  few-shot number needs its class list next to it. (inference, now supported by
  the class counts above)
- **Relation to project findings 1 and 2**: cross-domain few-shot AMC is now a
  named sub-topic (the FT-GNN paper, the survey's "cross-domain adaptation"),
  and IQFM's and WirelessJEPA's RML2016.10a results are themselves transfers
  from an over-the-air testbed to the synthetic 2016 file. None attributes the
  transfer gap to a cause; the reader's intervention result (spectral envelope)
  is a candidate explanation these papers do not test. (inference)
- **Relation to project finding 5**: no few-shot paper read states the frame
  length in symbols. With 16QAM/64QAM limited by symbol count rather than SNR, a
  few-shot result on a QAM pair is bounded by frame length before shots matter.
  (inference)

### Gaps
- A clean 1 / 5 / 10-shot table on a named dataset with a named SNR range for
  any 2025-2026 *novel-class* method. Not retrieved (the RML2016.10a numbers
  above and in the Additions are few-sample, same-class results).
- 10-shot numbers for novel classes: none retrieved.

---

## Q5. Class-incremental and continual learning for AMC: methods, forgetting measured, benchmarks

### Takeaway
Class-incremental AMC has moved from applying vision methods with a replay
buffer (BiC, iCaRL-style, 2023-2024) to replay-free methods (gradient projection,
Nov 2026) and to few-shot class-incremental variants (PASS-Net, 2024). There is
no shared protocol: tasks of 2 or 4 classes over RadioML 2018.01A, five tasks of
three random classes, and single-head orders of 9+2 down to 3+2+2+2+2 over the
11 MIGOU classes all appear. One 2026 preprint reports per-class final accuracy
for four explicit class orders; none analyses forgetting by family.

### Cited Findings
- "Dynamic Online Modulation Recognition using Incremental Learning" (Ali Owfi,
  Ali Abbasi, Fatemeh Afghah, Jonathan Ashdown, Kurt Turck; arXiv 2312.04718,
  Dec 2023; CNC 2024). Compares BiC, iCaRL and LUCIR with conventional training
  on the 24 RadioML 2018 classes, in a **2-class increment (12 tasks)** and a
  **4-class increment (6 tasks)** scenario, at SNR = 0 and SNR = 20 dB;
  conventional models forget, and BiC is best, "with the near-to-ideal accuracy
  in SNR=0 cases" (body, checked). With an exemplar memory of 200, 300, 500,
  1,000 and 2,000 samples (SNR = 0, 4-class increments), last-stage accuracy is
  33.64, 35.66, 38.22, 40.04 and 41.80% (body, checked). —
  [arXiv 2312.04718](https://arxiv.org/abs/2312.04718)
- "Leveraging Incremental Learning for Dynamic Modulation Recognition"
  (Electronics 13(19):3948, 2024): BiC-based, with a loss that combines
  distillation on old classes and cross-entropy on new ones (search summary). —
  [MDPI](https://www.mdpi.com/2079-9292/13/19/3948/htm) [UNVERIFIED]
- "Signal Modulation Recognition via Bias Adjustment-Based Class Incremental
  Learning" (BA-CIL; authors not retrieved; IEEE Sensors Journal, 2024, DOI
  10.1109/JSEN.2024.3486021). Coloured constellation diagrams built with a K-D
  tree, an incremental ResNet whose output layer expands and gets bias
  compensation layers, exemplar replay and distillation; tested on 24 modulation
  types; "approaching the accuracy of full retraining"; coloured diagrams are on
  average 7% more accurate than grid diagrams at 20, 10, 5 and 0 dB (abstract
  and summary page). —
  [summary page](https://www.bohrium.com/paper-details/signal-modulation-recognition-via-bias-adjustment-based-class-incremental-learning/1063196031023317003-4018);
  [ResearchGate](https://www.researchgate.net/publication/385412314_Signal_Modulation_Recognition_via_Bias_Adjustment-Based_Class_Incremental_Learning) [UNVERIFIED]
- "PRISM-AMC: Replay-Free Continual Learning for Automatic Modulation
  Classification" (Akram, Graham, Vikalo; arXiv preprint 2611.06066, 4 Nov 2026).
  Gradient projection memory preserves the task-relevant subspaces of
  intermediate representations, so no raw IQ is stored; includes an analysis of
  projected stochastic-gradient updates under an **SNR-dependent gradient-noise
  model**; evaluated in class-incremental and domain-incremental settings on
  MIGOU and DeepSig 2018.01A (abstract, checked). The two sets of numbers
  belong to different settings (body, checked):
  - *Task-specific heads, MIGOU*: five tasks of three randomly chosen classes
    with independent labels (35,000 training frames per class per task). Final
    average accuracy above EWC by 4.88 points and above sequential fine-tuning
    by 60.00 points; backward transfer better by 6.15 and 75.03 points;
    competitive with RSD-AMC and MSNCIL.
  - *Single-head 11-way class-incremental, MIGOU, nearest-prototype inference*:
    Setting 1 (9+2), 2 (7+2+2), 3 (5+2+2+2), 4 (3+2+2+2+2), each with its class
    order stated (AM-DSB and AM-SSB come last in Settings 2-4). PRISM-AMC beats
    the strongest competing baseline (EWC in Settings 1 and 4, RSD-AMC in 2,
    PASS-Net in 3) by 21.15, 18.17, 21.07 and 26.06 points. **Table IX reports final accuracy per class**
    for every method and setting; under joint training the weakest classes are
    AM-DSB 52.39%, GFSK 56.60%, WBFM 63.03% and AM-SSB 72.01%.
  - In a class-disjoint task sequence, "A drop in accuracy on Task 5 exhibited
    by all methods may reflect the difficulty of distinguishing AM-SSB and
    AM-DSB in the I/Q domain".
  - Baselines identified from the reference list: RSD-AMC adapts the replay +
    distillation method of Yang, Chen, Wang, Ma (ICMCCE 2020); MSNCIL is Deng,
    Luo, Tang, Luo, IEEE Communications Letters 29(6):1456-1460, 2025
    (task-incremental, neurons frozen per task, so backward transfer 0 by
    construction); PASS-Net is Tan et al., "a pseudo classes and stochastic
    classifiers-based network for few-shot class-incremental automatic
    modulation classification", IEEE Trans. Wireless Communications
    23(12):17987-18003, 2024.
  — [arXiv 2611.06066](https://arxiv.org/abs/2611.06066)
- Open-set plus incremental, in emitter and UAV work: a complex-valued CNN for
  open-set specific-emitter recognition handles several unknown emitters by
  incremental learning at the classifier (Sun et al., IET Communications, 2025)
  [UNVERIFIED]; the UAV preprint (arXiv 2603.24268) adds discovered clusters
  with memory-bounded replay (abstract, checked). —
  [IET Communications](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/cmu2.12726);
  [arXiv 2603.24268](https://arxiv.org/abs/2603.24268)

### Inferences
- **Extends project finding 3**: if a new class sits inside the decision region
  of one known class before it is learned, then adding it should damage *that*
  class first. Forgetting in class-incremental AMC should therefore be
  concentrated within families and predictable from the leave-one-out routing
  map. PRISM-AMC's Table IX gives the per-class data from which this could be
  read for MIGOU, but the paper does not analyse it by family. (inference)
- The task order matters for the same reason: adding 64QAM after 16QAM is a
  different problem from adding it after BPSK. PRISM-AMC states its orders;
  Owfi et al.'s order was not extracted. (inference)
- PRISM-AMC's SNR-dependent gradient-noise model is the only link found between
  continual-learning theory and the signal's SNR. **Relation to project finding
  4**: on RadioML 2016.10a the label is not the SNR, so any SNR-conditioned
  incremental analysis on that file would need measured SNR. (inference)
- MIGOU's analog classes are weak even under joint training (AM-DSB 52%, WBFM
  63%), on over-the-air data with RML2016.10a's class names. This is consistent
  with **project finding 9** (the ~92% ceiling is a data property) without
  showing that the same pair or the same mechanism is involved. (inference)

### Gaps
- Per-family forgetting in any paper; Owfi et al.'s class order.
- Whether any incremental AMC paper uses RadioML 2016.10a (none found).

---

## Q6. What do authors name as open? Is there a standard open-set benchmark for AMC?

### Takeaway
No standard open-set benchmark for AMC surfaced in either pass; every paper
defines its own held-out classes. The closest thing to a reusable protocol is the
set of four nested RML22 splits defined in the Nov 2026 OSCAL preprint, with its
split sizes published. Open problems are named in individual papers and in two
surveys, whose challenge sections were read in part in the second pass.

### Cited Findings
- OSCAL defines "four nested RML22 open-set protocols" (u2-u5, 0-20 dB, seed
  42) and benchmarks 18 baselines on the identical splits "with zero unseen
  leakage" (body, checked). —
  [arXiv 2611.40870](https://arxiv.org/html/2611.40870v1)
- OSCAL's stated open problem: "Reconciling lexical-free semantic grounding with
  strong open-set rejection margins thus remains an open research problem"
  (body, checked, Appendix D.3). The evidence behind it: anonymising class names
  in training raises description-aligned accuracy from 0.11% to 90.55% but
  lowers open-set AUROC on u5 from 81.95 to 73.86. The limitations paragraph
  (body, checked) says that
  Stage I masked reconstruction and Stage II tuning are optimised "without an
  explicit open-set representation objective" and that "pure reconstruction
  sharpens closed-set accuracy without necessarily widening open-set margins,
  pointing toward joint or open-set-aware pretraining objectives". —
  [arXiv 2611.40870](https://arxiv.org/html/2611.40870v1)
- PRISM-AMC's authors note that for five held-out classes "the mean uncertainty
  of the held-out class is not clearly separated from that of the known
  classes", and propose combining uncertainty with a feature-space novelty
  measure (body, checked). — [arXiv 2611.06066](https://arxiv.org/abs/2611.06066)
- The hierarchical preprint names as a gap that no prior work unifies
  conditional hierarchical classification with open-set recognition for RF
  (body, checked). — [arXiv 2611.25304](https://arxiv.org/abs/2611.25304)
- MODELESS: attribute design for zero-shot AMC needs expert input, "prohibitive
  in the modulation recognition context" (body excerpt; 2021). —
  [MODELESS](https://www.cs.albany.edu/~mariya/lab/papers/modeless_secon21.pdf) [UNVERIFIED]
- The compositional zero-shot preprint: accuracy depends on which class is held
  out (body, checked). — [arXiv 2607.13463](https://arxiv.org/html/2607.13463)
- The UAV discovery preprint: clusters of unknowns fragment by operating mode
  and propagation; the authors suggest "mode-aware or domain-robust clustering
  mechanisms" (body, checked). — [arXiv 2603.24268](https://arxiv.org/abs/2603.24268)
- The adversarial paper: open-set rejection by threshold can be defeated by
  pushing unknowns toward known classes (body, checked). —
  [arXiv 2405.05022](https://arxiv.org/html/2405.05022v1)
- Cost of rejection: the 2021 open-set wireless-standard classifier keeps 86%
  known-class accuracy (94.5% closed-set) while detecting 95.5% of unknowns above
  0 dB (abstract, checked). — [arXiv 2108.01656](https://arxiv.org/abs/2108.01656)
- The surveys. "Revolution of Wireless Signal Recognition for 6G: Recent
  Advances, Challenges and Future Directions" (Hao Zhang, Fuhui Zhou, Hongyang
  Du, Qihui Wu, Chau Yuen; arXiv 2503.08091, Mar 2025, submitted to IEEE COMST)
  lists under "Dynamic Environments" four challenges — fast recognition, few
  samples, open set, non-IID data — and in the open-set part reviews an EVT-based
  scheme (Chen et al. 2023), the two Shebert papers and a meta-supervised
  contrastive few-shot open-set method (MSCL; Zhao et al., IEEE Communications
  Letters 2024) (body, checked). "AI Empowered Communication and Radar
  Modulation Recognition: A Survey" (arXiv 2607.23014; IEEE IoT-J 2026) names
  as open issues accuracy in complex channels, the few-shot problem, model
  complexity, "recognition of different modulation methods and waveforms" and
  ISAC signals (body, checked). Neither names open-set *benchmarking* as an
  issue in the passages read. —
  [arXiv 2503.08091](https://arxiv.org/abs/2503.08091);
  [arXiv 2607.23014](https://arxiv.org/abs/2607.23014)
- From general (non-RF) open-set research: Vaze, Han, Vedaldi, Zisserman, "Open-
  Set Recognition: a Good Closed-Set Classifier is All You Need?" (arXiv
  2110.06207, ICLR 2022 oral). Open-set ability is "highly correlated" with
  closed-set accuracy, and a maximum-logit baseline with a strong closed-set
  classifier matches the state of the art (abstract, checked). Their Semantic
  Shift Benchmark builds 'Easy'/'Medium'/'Hard' open sets by semantic similarity
  to the training classes; "more careful consideration of the semantics of the
  open-set classes leads to harder splits significantly reducing OSR
  performance" — on ImageNet the hard split costs 5-6% AUROC, against about
  0.6% from adding ten times more open-set classes (body, checked). —
  [arXiv 2110.06207](https://arxiv.org/abs/2110.06207)

### Inferences
- "There is no standard open-set benchmark for AMC" is my inference from the
  papers each using a different dataset and split (RML22 nested splits;
  HisarMod2019.1 and RML2016.10a in FSOS-AMC; radar waveforms in CIR; eleven
  leave-one-out runs on MIGOU; TorchSig-derived sets). The second pass's 22
  arXiv searches found no AMC open-set benchmark; the open-set benchmarks of
  2026 found are for drones and RF fingerprinting (see Additions). No author
  states it in those words. (inference)
- Vaze et al.'s semantic 'Hard' split is exactly a same-family split in AMC, and
  their 10:1 ratio (semantic similarity versus number of open classes) says the
  family composition of a held-out set matters more than "openness", the
  quantity CIR and FSOS-AMC vary. OSCAL's 8PSK result is a near-OOD failure. A
  benchmark that reports same-family and other-family unknowns separately does
  not appear to exist for AMC. (inference)

### Gaps
- Whether TorchSig, RML22 or any 2025-2026 dataset ships an official open-set
  split (none found).
- Whether any paper reports open-set results with confidence intervals over
  seeds (OSCAL uses one seed).

---

## Unconfirmed leads

These appeared in search results but could not be confirmed to the standard
required for citation (title, first author, year, venue and URL all verified).

- [UNVERIFIED] "An Orthogonal Pseudo-Prototype and Pseudo-Target-Based Method
  for Few-Shot Class-Incremental Automatic Modulation Recognition" (O3PT;
  introduces the task name FSCIL-AMR; listed as Jan 2025 in a ResearchGate
  sidebar). A second-pass web search for it found nothing; the confirmed
  few-shot class-incremental AMC method is PASS-Net (Tan et al., IEEE TWC 2024,
  see Q5).
- [UNVERIFIED] "Class Feature Space Reconstruction for Automatic Modulation Open
  Set Recognition" — a ResearchGate entry with this title appeared, and OSCAL's
  reference list reportedly cites a 2026 TCCN paper on class feature space
  reconstruction for modulation open-set recognition. Authors and venue not
  confirmed.
  [ResearchGate entry](https://www.researchgate.net/publication/395821885_Class_Feature_Space_Reconstruction_for_Automatic_Modulation_Open_Set_Recognition)
- [UNVERIFIED] "Multi-modal Semantic Reconstruction for Modulation Open-Set
  Recognition" (Transactions of Beijing Institute of Technology, DOI
  10.15918/j.tbit1001-0645.2025.122). Title only.
  [journal page](http://journal.bit.edu.cn/zr/en/article/doi/10.15918/j.tbit1001-0645.2025.122)
- "An Open-Set Modulation Recognition Scheme With Deep Representation Learning"
  — metadata now confirmed from the reference lists of two surveys (arXiv
  2503.08091 ref. 352; arXiv 2607.23014 ref. 126): Y. Chen, X. Xu, X. Qin, IEEE
  Communications Letters 27(3):851-855, 2023. Described in 2503.08091 as triplet-
  loss representation learning, an EVT membership degree and N binary
  classifiers, evaluated by balanced accuracy and openness on public datasets.
  [paper itself not opened]
  [ResearchGate entry](https://www.researchgate.net/publication/367972624_An_Open-Set_Modulation_Recognition_Scheme_with_Deep_Representation_Learning)
- [UNVERIFIED] SigZSLNet: a zero-shot modulation paper for which a search
  summary quoted "accuracy of one unseen class and two unseen classes exceeds
  90% and 76%"; the source page was not identified.
- [UNVERIFIED] A Springer 2025 article (s44291-025-00103-9) on zero-shot
  learning with autoencoders for unseen radar and communication signal types;
  title and authors not retrieved.
- [UNVERIFIED] C-SRCIL, a complex-valued class-incremental method for signal
  recognition, mentioned only through another paper's reference list.
- Further open-set emitter papers seen at title level: "HyDRA: A Hybrid
  Dual-Mode Network for Closed- and Open-Set RFFI with Optimized VMD" (Hanwen
  Liu et al., arXiv 2507.12133, v2 30 Sep 2026; existence checked);
  [UNVERIFIED] "Open-Set Specific Emitter Identification Under Cross-Receiver
  Conditions" (2025) and "Few-Shot Specific Emitter Identification Using
  Open-Set Recognition Classifiers" (Electronics Letters, 2026).
- SpectrumFM (Fuhui Zhou et al., arXiv 2505.06256, accepted to IEEE JSAC): a
  spectrum foundation model claiming AMC gains of up to 12.1% and few-shot
  efficiency (abstract, checked); no few-shot AMC numbers extracted.
- Resolved in the second pass: "SigInt at the Physical Layer" (arXiv 2612.12921)
  exists and is now under Additions; RSD-AMC and MSNCIL are identified in Q5.

---

## Open problems and under-explored questions

Stated by authors:

1. **Semantic grounding versus rejection margin.** How to get a model that
   knows what a modulation *is* and still rejects what it has not seen
   "remains an open research problem"; reconstruction pretraining sharpens
   closed-set accuracy "without necessarily widening open-set margins". —
   Zhang et al., OSCAL (arXiv 2611.40870).
2. **Near-duplicate unknowns defeat score-based detection.** 8PSK with QPSK
   known has per-class AUC 46.99; the authors' rule is that "only a true
   near-duplicate collapses score ranking". — Zhang et al. (arXiv 2611.40870).
   What counts as a near-duplicate is not defined.
3. **Uncertainty does not separate some held-out classes at all** (average AUROC
   0.696 over eleven leave-one-out runs; five classes at chance); the authors
   propose adding a feature-space novelty measure. — Akram et al., PRISM-AMC
   (arXiv 2611.06066).
4. **Hierarchy and open-set have not been unified.** — claimed as a gap by
   Aljarrah and Alsusa (arXiv 2611.25304).
5. **Zero-shot attributes need an expert**, and zero-shot accuracy depends on
   which class is held out. — MODELESS authors (2021) [UNVERIFIED]; Zhao et al.
   (arXiv 2607.13463, 2026).
6. **Discovered clusters fragment** with operating mode and propagation. — Liu
   et al. (arXiv 2603.24268).
7. **Open-set rejection is attackable.** — Yang et al. (arXiv 2405.05022).
8. **Continual learning without storing raw IQ**, and its behaviour as a
   function of SNR. — motivation and analysis in PRISM-AMC (arXiv 2611.06066).
9. **Open-set under cross-domain conditions is much harder** (unknown-F1 58.99%
   falling to 38.67% on the harder protocol, for emitters). — "Calibrated
   Open-Set Prototypes" (Electronics 2026) [UNVERIFIED]; the confirmed RF
   counterpart is CRODA-ST (arXiv 2607.02567, see Additions): receiver shift can
   place unseen transmitters in high-confidence known regions.
10. **Unknowns are absorbed by known classes "with high probability"**, listed
    as an open-set challenge for 6G signal recognition. — Zhang et al. (arXiv
    2503.08091).

Inferred from the evidence above (each is "inference"):

11. **No shared open-set benchmark for AMC**: no fixed class splits, no
    near/far (same-family/other-family) separation, no agreed SNR range.
    (inference)
12. **Where unknowns land is studied only partially.** OSCAL tabulates the
    absorbing class for each held-out class in four nested splits (14 cases,
    one seed); a full leave-one-out routing matrix with a pre-registered family
    map and a chance level (project finding 3) is not in the literature found.
    (inference)
13. **Routing versus detectability.** AM-DSB is 99.9% routed to WBFM yet still
    detectable (AUC 82); 8PSK is 98.8% routed to QPSK and not detectable. What
    signal property decides which case a class falls in is open. (inference)
14. **Conflicting evidence on 8PSK** (AUROC 0.935 by MC-dropout on over-the-air
    MIGOU, 46.99 by OSCAL on RML22) shows that per-class open-set results depend
    on dataset, score and model in ways nobody has controlled. (inference)
15. **Seeds and decision counts.** OSCAL uses one seed (its split table gives
    4,400 test frames per unseen class); no paper found reports per-class AUROC
    variance across seeds. (inference)
16. **Semantic shift versus covariate shift.** Whether a known modulation from
    a new channel or generator is flagged "unknown" more readily than a truly
    new modulation is not answered for AMC; for RF fingerprinting, receiver
    shift is shown to move unseen transmitters into confident known regions
    (arXiv 2607.02567). Given project findings 1 and 2, this is a live
    question. (inference)
17. **SNR-label confound on RadioML 2016.10a.** If classes at the same label
    differ in real SNR by 9-15 dB (project finding 4), an open-set detector
    trained on that file may separate a held-out QAM class by its noise level
    rather than its modulation. No paper found controls for this. (inference)
18. **Frame length and open-set.** No open-set or few-shot AMC paper read states
    frame length in symbols. Project finding 5 predicts that detectability of a
    held-out higher-order QAM is bounded by symbol count; the over-the-air QAM
    study in the Additions (arXiv 2612.12921) separates orders up to 1024-QAM
    one-class with about 250-2,000 symbols per decision, which is consistent
    with that prediction. (inference)
19. **Few-shot numbers are not comparable**: way-count, family composition of
    episodes, peak versus average over SNR, and "few labels" versus "new
    classes" (the distinction drawn in arXiv 2607.23014) are mixed. (inference)
20. **Forgetting is not analysed by family**, and class order is not
    standardised; PRISM-AMC reports per-class accuracy for four stated orders,
    others report averages. (inference)
21. **Heterogeneous detectors for the unknown decision.** One 2023 preprint
    (Shebert et al., wireless standards) reports near-100% unknown detection when
    expert features are added to a deep model; the hierarchical preprint fuses
    two GMM detectors sequentially. The fusion of several unknown-detectors with
    correlated errors has not been analysed with detection-theoretic rules.
    (inference)
22. **Data artefacts as "unknowns inside a known class".** Whether open-set
    detectors flag degenerate frames such as the bare-carrier WBFM frames of
    project finding 9 is untested. (inference)

---

## Research ideas this suggests

All first experiments are sized for one GPU and are set on RadioML 2016.10a
(the reader's current working dataset), at stated labels, with the number of
decisions counted per point.

1. **The routing map as a measurement, with detectability next to it.**
   Question: for each held-out class, where does it go, and can a score still
   find it? This puts project finding 3 and OSCAL's Table 5 in one table.
   *First experiment:* 11 leave-one-class-out trainings of the current backbone
   on RML2016.10a (one seed first, then 5). For each, at labels of 10 and above:
   the routing distribution of the held-out class (decision count stated per
   class), the same-family count against chance, and per-class AUROC for four
   post-hoc scores (max softmax, max logit, energy, distance to class means in
   the penultimate layer). Plot AUROC against routing concentration. Check
   directly whether 8PSK-with-QPSK-known collapses here as it does on RML22.
   OSCAL's nested design (remove the whole family) is the natural second step.

2. **Define "near-duplicate" without a network.**
   Question: can a model-free distance between classes predict both the sink
   and the AUROC? The existing cumulant baseline and signal-geometry results
   give the distances.
   *First experiment:* compute pairwise class distances from cumulants and from
   averaged spectra at one label; rank-correlate (a) nearest class versus
   observed sink over 11 classes, and (b) distance to the nearest class versus
   per-class AUROC from idea 1. Eleven points, stated as eleven.

3. **Decision fusion for the "known or unknown" bit.**
   Question: each model (or each score) is a local detector of "unknown". Are
   their decisions as correlated as their classification errors were (project
   finding 8), and does a correlation-aware rule (Kam-Zhu-Gray) beat
   Chair-Varshney here?
   *First experiment:* three architectures already in the repository, each
   trained with one class held out (start with QAM64, WBFM and 8PSK: 9 runs).
   Threshold each model's score at a fixed false-alarm rate on validation,
   record the 3-bit decision vectors under H0 (known) and H1 (unknown), measure
   the correlation under each hypothesis, and apply the existing binary-fusion
   code unchanged. The hierarchical preprint's sequential (certainty-region)
   fusion of two detectors is a published comparison point.

4. **A heterogeneous unknown-detector.**
   Question: does a cumulant-based detector (one-class model on the existing
   cumulant features) fail on *different* held-out classes than the network's
   score? Shebert et al. suggest expert features are strong at exactly this;
   the over-the-air QAM study (arXiv 2612.12921) warns that C42 alone does not
   separate QAM orders above 16.
   *First experiment:* no new training beyond idea 1. Fit a Gaussian per known
   class on cumulant features, score the held-out class by minimum Mahalanobis
   distance, compare per-class AUROC with the network scores, and compute the
   decision correlation between the two detectors.

5. **Does the SNR-label mismatch leak into open-set results?**
   Question: on RML2016.10a, is a held-out QAM class detected by its
   modulation or by its extra 9-15 dB of SNR (project finding 4)?
   *First experiment:* hold out QAM64; evaluate AUROC twice — once comparing
   QAM64 with known classes at the *same label*, once at *matched measured SNR*
   using the existing per-class SNR measurements. A drop in AUROC under
   matching is the size of the confound.

6. **Open-set detectability against frame length.**
   Question: project finding 5 says 16QAM/64QAM errors are set by symbol count.
   Is the detectability of unseen QAM64 (16QAM known) set the same way?
   *First experiment:* the four-class box with QAM64 held out (three known
   classes), at 128 / 64 / 32 samples, 14 seeds as before; per-class AUROC and
   routing rate into QAM16 at labels of 10 and above, with the number of
   held-out and known decisions behind each AUROC stated.

7. **New modulation or new channel?**
   Question: does an unknown-detector confuse a domain change with a class
   change, and does the method that closes the domain gap also fix that?
   *First experiment:* train on RML2016.10a's five shared classes minus one.
   Score three test sets: known classes in-domain, known classes from the
   128-sample synthetic domain, held-out class in-domain. Report two AUROCs
   (domain shift versus known; new class versus known), with and without the
   standard augmentation that closes the 2016 gap (project finding 2).

8. **Few-shot addition of the held-out class, and who pays for it.**
   Question: when a held-out class is added from K examples, is the damage
   confined to its sink class?
   *First experiment:* take the frozen leave-one-out backbones from idea 1;
   classify by nearest class mean in feature space; add the held-out class from
   K = 1, 5, 10, 50 frames (50 random draws of the K frames each). Report
   accuracy on the new class, on its sink class, and on the rest, separately.
   This gives a 1/5/10-shot novel-class table on a named dataset at a named
   label range, which the literature lacks (IQFM's 38.1% at 50 labels and
   DyCo-CL's 43.84% at one label per class and SNR on RML2016.10a are
   same-class, few-sample numbers).

9. **Per-family forgetting and class order.**
   Question: is forgetting in class-incremental AMC predictable from the
   routing map?
   *First experiment:* two orders of the 11 classes, one that introduces
   families one at a time and one that splits every family across tasks; plain
   fine-tuning and one replay baseline with a small buffer; report accuracy per
   class after each task, not only the average.

10. **Seed variance of open-set metrics.**
    Question: is the between-method difference reported in open-set papers
    larger than the between-seed spread of a single method?
    *First experiment:* 5 seeds of idea 1's leave-one-out runs; report the
    per-class AUROC range across seeds beside the spread across the four
    scores.

11. **Degenerate frames as hidden unknowns.**
    Question: do the bare-carrier WBFM frames of project finding 9 look
    "unknown" to an open-set score when WBFM is a known class?
    *First experiment:* on the existing 11-class checkpoints, compare the score
    distribution of the WBFM frames identified as bare carriers with that of
    the remaining WBFM frames; no training needed.

12. **Distributed unknown detection (longer-term, decision fusion).**
    Question: several receivers at different SNR each send one bit, "known" or
    "unknown", to a fusion centre; what is the optimal rule when the local
    detectors share a backbone and therefore share errors?
    *First experiment:* simulate K = 3 sensors by evaluating one leave-one-out
    model on frames of the same class at three different labels (converted to
    measured SNR); estimate local detection and false-alarm probabilities per
    sensor and apply the fusion rules already implemented.

---

## Additions from the second pass

Every work below was opened with the arXiv abstract page; "body" means the full
text was searched.

**New works**

- **arXiv 2612.12921** — "SigInt at the Physical Layer: Blind Recognition of
  High-order Modulations", Gabriele Oligeri, Ingrid Huso, Savio Sciancalepore,
  8 Dec 2026 (promoted from Unconfirmed leads). Over-the-air SDR captures of
  eight QAM orders, 4-QAM to 1024-QAM, in cable, line-of-sight and
  non-line-of-sight conditions. The cumulant C42 "cannot reliably separate
  modulation orders beyond 16-QAM, regardless of observation time"; a one-class
  autoencoder on raw IQ trained on a single order recognises all orders with AUC
  at least 0.993 from 8 ms and outperforms a state-of-the-art open-set
  classifier (abstract, checked). At 8 samples per symbol and 250 kBd, 8 ms is
  16,000 IQ samples (2,000 symbols); one 1 ms frame (about 250 symbols) gives
  AUC about 0.99 for 1024-QAM (body, checked). **Extends project finding 5**
  (QAM order is a symbol-count problem; here enough symbols make it separable
  one-class) and **qualifies idea 4** (a C42-only detector will not separate
  high-order QAM).
- **arXiv 2605.26600** — "Geometry-Aware Contrastive Learning for Few-Shot
  Automatic Modulation Recognition", Guanqun Zhao, Yitong Liu, Jiaxuan Fang,
  Yufei Mao, Hongwen Yang, 26 May 2026. Semi-supervised contrastive framework
  (DyCo-CL); few-shot means N ∈ {1, 2, 5, 10} labelled instances *per class per
  SNR*, same classes in training and test. On **RML2016.10a** with N = 1 the full
  method reaches 43.84% (ablation table), exceeds the best prior method by 7.7%
  at 10 dB; 6.27% gain in 1-shot settings overall (abstract and body, checked).
  A few-sample, not novel-class, number on the reader's dataset (Q4).
- **arXiv 2610.18404** — "Overcoming Catastrophic Forgetting: Continual Learning
  for Radar Waveform Classification", Mohamed Rabie, Chinthana J. Panagamuwa,
  Konstantinos G. Kyriakopoulos, 13 Oct 2026. First large-scale continual-
  learning benchmark for radar waveforms: 18 methods, a ten-task sequence from
  four public datasets spanning 54 waveforms, task- and class-incremental. Plain
  replay closes 77-88% of the gap between lower and upper limits under
  task-incremental learning but only 46-55% under class-incremental; ablations
  use n = 6 seeds, topped up to 12 when inconclusive, Holm-Bonferroni corrected
  (abstract, checked). A model for the statistical standard Q5's AMC papers
  lack.
- **arXiv 2607.02567** — "Cross-Receiver Open-Set Radio Frequency
  Fingerprinting via Structure-First Adaptation", Fengchong Yao et al., v1 30 Jun
  2026 (v4 14 Jul). "Cross-receiver hardware shifts depress the confidence of
  registered devices and may also place unseen rogue transmitters in
  high-confidence known regions under naive domain adaptation, increasing false
  acceptance"; their CRODA-ST reaches OSCR 0.9580 on WiSig (abstract, checked).
  The clearest statement found that covariate shift and semantic shift interact
  in RF open-set recognition; **extends project findings 1 and 2** into the
  open-set setting (open problem 16, idea 7).
- **arXiv 2607.21564** — "Where You Tap Matters: A Probe-and-Model Benchmark for
  Open-Set RF Fingerprinting", Gabriele Oligeri, Savio Sciancalepore, Ingrid
  Huso, Fatima Al-Mousawi, 23 Jul 2026. Reconstruction-error open-set RFFI
  measured at five probe points along a BPSK receiver chain; "probe selection
  dominates reconstruction-based open-set RFFI performance, more than the
  autoencoder complexity" (abstract, checked). A 2026 open-set benchmark,
  emitters not modulations.
- **arXiv 2601.03302** — "CageDroneRF: A Large-Scale RF Benchmark and Toolkit
  for Drone Perception", Mohammad Rostami, Atik Faysal, Hongtao Xia, Hadi
  Kasasbeh, Ziang Gao, Huaxia Wang, v1 6 Jan 2026. Real captures plus
  SNR-controlled synthetic variants; released with tools for "standardized
  benchmarking for classification, open-set recognition, and object detection"
  (abstract, checked). A 2026 open-set benchmark for drones; nothing comparable
  found for AMC.
- **arXiv 2607.19393** — "Decodable but Not Detectable: A Leakage Fingerprint
  for Near-OOD Benchmarks", Vishnu Bindu Balachandran, 2 Jul 2026 (non-RF). A
  near-OOD class that leaked into training gives a detector AUROC of 0.326;
  removing it and retraining raises it to 0.911. The diagnostic is "near-perfect
  supervised decodability (AUROC approximately 1) coupled with unsupervised
  detection collapsed below 0.65"; under the corrected protocol a supervised
  reader recovers the OOD signal (AUROC 0.87-1.00) while no unsupervised
  detector does (abstract, checked). The same split — information present,
  score blind to it — is OSCAL's 8PSK case; a probe-based check of this kind
  would test it (open problem 13).
- **arXiv 2611.05937** — "Deep Meets Classical: A CPU-Efficient Decision-Fusion
  Model for Automatic Modulation Classification", Zhiyi Yin et al., 4 Nov 2026,
  accepted at AIAHPC 2026. On RML2016.10a (5 seeds, 44k-frame held-out test) a
  residual CNN and a cumulant classifier are complementary by SNR, and a
  logistic-regression combiner over their posteriors reaches 55.8%, +5.1 over
  the best cumulant baseline and +3.2 over the CNN (abstract, checked). Closed-
  set, but it is the heterogeneous-input fusion that **extends project finding
  8** and that ideas 3-4 would carry to the unknown decision.
- **arXiv 2503.04142** — "An Uncertainty Quantification Framework for Deep
  Learning-Based Automatic Modulation Classification", Huian Yang, Rajeev Sahay,
  v2 2 Dec 2025, IEEE Internet of Things Journal. Deep-ensemble uncertainty for
  AMC on real-world data; its "OOD samples" are adversarial perturbations, not
  unseen modulations (body, checked). A terminology warning: "OOD" in AMC papers
  can mean adversarial, SNR-shifted (DiSC-AMC) or unseen-class data.
- **arXiv 2101.01239** — "Explainable Neural Network-based Modulation
  Classification via Concept Bottleneck Models", Lauren J. Wong, Sean McPherson,
  4 Jan 2021 (context, pre-2023). Concept-bottleneck AMC "shows potential for
  classifying modulation schemes not seen during training", tested on an
  out-of-set group of modulations from a liquid-dsp generator (abstract and
  body, checked). An attribute route to zero-shot that predates the 2025 SPL
  paper.

**New content extracted from works already cited** (details in the sections
above)

- OSCAL Table 5: absorbing class and per-class AUC for all 14 held-out cases
  across u2-u5 (Q2). **Confirms project finding 3** where a family member is
  known and **extends** it to the case where the whole family is removed.
- PRISM-AMC: MIGOU is over-the-air with RML2016.10a's eleven class names; Table
  IX reports per-class final accuracy under four stated class orders; AM-DSB,
  GFSK, WBFM and AM-SSB are the weakest classes even under joint training (Q1,
  Q5). Consistent with **project finding 9** on real captures, mechanism
  untested.
- FSOS-AMC has a 5-known-class, 5-way 10-shot open-set protocol on RML2016.10a
  (Q1).
- IQFM's 99.67% is on a 7-class in-distribution testbed; on RML2016.10a IQFM
  reaches 38.1% at 50 labels per class (Q4).
- CIR's arXiv version is a radar-waveform study, and its open-set drop is caused
  by similar waveform pairs (T1/T3, T2/T4) (Q1, Q2).
- Compositional zero-shot: 88.8% of unseen QPSK goes to 8PSK (Q2).
- Vaze et al.: semantic-similarity splits cost 5-6% AUROC against 0.6% for ten
  times more open classes (Q6).

---

## Verification log (second pass)

Second pass of 10 December 2026. Method: `arxiv.py abs` for metadata of every
arXiv id in the notes (43 ids, none withdrawn, none missing), full-text regex
search for every number and quotation attributed to an arXiv body, 22 arXiv
searches (gap filling and the two required topics), and 7 web searches for
journal-only works (CIR journal record, SOAMC, SPL zero-shot, FT-GNN few-shot,
Calibrated Open-Set Prototypes, TCOM VLM zero-shot, O3PT). The first-pass log
is replaced by this one; its five confirmed works (OSCAL, PRISM-AMC, RFShape,
Conditional-Hierarchical, CIR abstract claims) were re-checked in the bodies and
stand, except where corrected below.

**Counts.**
- Confirmed (tag removed or open question resolved, no change of substance):
  28.
- Corrected: 11.
- Still unverified (tag kept): 28.
- Removed: 1 (a claim attributed to a source that does not contain it); no
  work was found to be non-existent or withdrawn.
- Added: 10 works under Additions (one of them, SigInt 2612.12921, promoted
  from Unconfirmed leads), plus new content from 7 works already cited.

**Confirmed** (evidence: arXiv abstract page and/or body search unless noted):
FSOS-AMC (venue, 0.7 vs 0.64, protocols); Shebert et al. 2023 hybrid
classifier; Conditional-Hierarchical confusions (resolved: closed-set) and its
OOD results; OSCAL author list; PRISM-AMC mean-uncertainty quote; PRISM-AMC
Settings 1-4 (resolved, see Q5); DiSC-AMC quote (v1 body) and title history;
adversarial open-set attack 2405.05022; OOD detectors for RFF 2606.12718; drone
OOD 2601.18326; CIR motivation (Q2); compositional zero-shot >93% and its
held-out-class quote; SPL 2025 zero-shot metadata and description (web search,
dblp); existence of RadioLLM, RF-GPT, PReD, LEMMO and AMR-LLM (last by web
search); UAV discovery preprint 2603.24268 and its fragmentation quote; RFF
discovery 2610.05979; MCLRL and Recon-ViT; IQFM 99.67% (scope filled in);
WirelessJEPA; 2511.15162 and 2606.29640; survey 2607.23014 four-scenario
distinction; Owfi et al. 2312.04718 (and the 2-class protocol); the open-issue
sections of 2503.08091 and 2607.23014; OSCAL's "open research problem" quote
(Appendix D.3); Vaze et al. quote; Chen, Xu, Qin 2023 metadata (two survey
reference lists); RSD-AMC, MSNCIL and PASS-Net identified (PRISM-AMC reference list);
HyDRA; SpectrumFM.

**Corrections (before → after, with evidence).**
1. CIR: "Evaluated on simulated, public and real-world datasets ... Metrics are
   AUROC and OSCR (body excerpt)" → the arXiv v2 body evaluates 11 *radar*
   waveforms (LFM, Costas, polyphase, polytime) plus measured signals, with
   AKS/AUS/NA/F-measure and ROC curves; "simulated, public and real-world" is
   the journal abstract (web search), whose version was not read. Journal
   metadata added: TCCN 11(2):1103-1118, DOI 10.1109/TCCN.2024.3460769.
   Evidence: arxiv.org/html/2312.13023v2, Sections V-A, V-B.
2. Shebert et al. 2021: "86% known / 95% unknown" → 86% known and **95.5%**
   unknown above 0 dB (94.5% closed-set), and the classes are wireless
   standards (LTE, 5G NR, 802.11ax, BLE, NB-IoT known; OFDM, SC-FDMA, SC, AM, FM
   unknown), not modulations. Evidence: abstract of arXiv 2108.01656.
3. Plug-and-Play AMC: "raises accuracy from 14.35% to 54.52% ... 13.66% to
   27.81%" → these are **"cleaned" accuracies**; raw accuracies are 12.6 → 19.3%
   and 11.8 → 5.2%; "noisy" is −10 to 10 dB; o3-mini's 69.92% is raw (72.4%
   cleaned). Evidence: arXiv 2505.03112v1, results table.
4. Seeing Radio: quoted v1 wording ("competitive accuracy of 90% compared to
   10%", "high generalization performance to unseen modulation types") → v2
   abstract says "from around 10% to nearly 90%" and "robustness to ...
   out-of-vocabulary modulations"; the OOV protocol and numbers (89.55% →
   78.90% with 16 of 57 classes excluded) added. Evidence: arXiv 2601.13157 v2
   abstract and Section III-D.
5. Compositional zero-shot: "deeper backbones are more robust to that
   variation" → true only within the paper's 1-5-layer convolutional backbone;
   deeper off-the-shelf architectures with comparable known-class accuracy have
   "markedly lower" zero-shot accuracy. Evidence: arXiv 2607.13463, Section V-E.
6. Survey 2607.23014: "arXiv preprint" → also published, IEEE Internet of
   Things Journal 2026, DOI 10.1109/JIOT.2026.3730814. Evidence: arXiv abstract
   page journal reference.
7. Q2 takeaway and open problem 11 (now 12): "the only numbers found are two
   per-class routing rates in one preprint" → OSCAL's Table 5 gives the
   absorbing class for all 14 held-out cases across u2-u5. Evidence: arXiv
   2611.40870, Section 6.2, Table 5.
8. Q5 inference and open problem 19 (now 20): "No retrieved excerpt reports
   forgetting per class" → PRISM-AMC Table IX reports per-class final accuracy
   for four stated class orders on MIGOU; no paper analyses it by family.
   Evidence: arXiv 2611.06066, Section V, Table IX.
9. Q1 gap: "no AMC paper evaluates the standard post-hoc OOD scores side by
   side" → OSCAL's 18 baselines include post-hoc MLS and Energy on one backbone;
   no full MSP/energy/Mahalanobis/kNN/ReAct comparison found. Evidence: arXiv
   2611.40870, Section 5 and Appendix C.
10. Q5 takeaway: "The usual protocol splits the 24 RadioML 2018.01A classes into
    tasks of 4" → protocols differ (2- or 4-class increments in Owfi et al.;
    3-class random tasks and four single-head orders on MIGOU, 22+2 to smaller
    bases on DeepSig, in PRISM-AMC). Evidence: arXiv 2312.04718 Section IV-B;
    arXiv 2611.06066 Section V.
11. Q2 inference: "OSCAL's two routing numbers ... are both same-family
    assignments" → 8PSK → QPSK is; AM-DSB → WBFM is same-family only if the
    family is "analog". Evidence: OSCAL Table 5 against an AM/FM-separated
    family map (inference corrected, not a source error).

**Removed.**
- Q5: "the July 2026 survey cites a graph-based semi-supervised approach
  (attributed there to Zhou et al.) using warm-up classification followed by
  label propagation over similarity graphs" for few-shot class-incremental AMC.
  The survey's text (arXiv 2607.23014) contains no "label propagation",
  "warm-up" or class-incremental passage; its Zhou et al. references [142, 143]
  are a GAN-based semi-supervised framework and a data-union augmentation
  method. Replaced by PASS-Net (Tan et al., IEEE TWC 2024), identified from
  PRISM-AMC's reference list.

**Still unverified (tag kept).** APL; CPLDiff; M-OpenMax; boundary-aware
pyramid network; SOAMC's confusion pairs (metadata now confirmed); Edinburgh and
Heriot-Watt wideband/overlap works; "Calibrated Open-Set Prototypes" numbers
(web search found no such title); 2025 specific-emitter papers (IET, Signal
Processing ×2); TCOM 2025 VLM zero-shot method and authors (existence
confirmed); ModRec-0 and MODELESS; CACL (EAAI); PCSP and GCD-RFFI; JEIT
open-world clustering; FT-GNN 50.82% (web search found no such title); AMCRN;
AR-RN; STTMC; Sensors 26(2):674; RMML and MCRN; Electronics 13(19):3948; BA-CIL;
and the leads O3PT, Class Feature Space Reconstruction, Multi-modal Semantic
Reconstruction, SigZSLNet, the Springer zero-shot article, C-SRCIL, and two
emitter titles. None was found false; none could be opened.
