# Distribution shift and generalization in automatic modulation classification (cross-dataset, sim-to-real, channel, hardware, sampling rate) and the methods proposed against them

**How these notes were made, and their limits (read first).** First pass: searches were run on 9 December 2026 with the web search tool (about 34 queries). Page fetching did not work in that session, so no full text was read, and the shared search budget ran out before the planned queries on foundation models, the RF transfer-learning survey literature, SNR-definition mismatch and named OTA testbeds (POWDER, Colosseum, ORBIT) could be run.

Second pass (same day): every arXiv work was opened through the arXiv metadata service, and numbers and quotations were checked against the arXiv full text (HTML or PDF). Snoap's dissertation (arXiv 2503.19952) and the MILCOM 2022 preprint were used to check the *Sensors* 2023 numbers. The CSP Blog was read directly. Eight web searches were spent on works that are not on arXiv. MDPI, IEEE Xplore, Springer, Nature and GRCon pages were still not opened. Consequences:

- Claims without a tag have been checked against the source named. Claims tagged [UNVERIFIED] have not, and **must be checked before they are quoted in a thesis.**
- Where a number comes from the body of a paper, the note says so. "Abstract" means the claim is in the abstract.
- Coverage of 2025-2026 is still partial. Absence of a paper here is not evidence that it does not exist.
- One first-pass search returned the reader's own public repository as the top hit for "cross-dataset RadioML accuracy drop". It was excluded (it is not a source).

---

## 1. Which papers measure cross-dataset, cross-channel, cross-receiver or synthetic-to-over-the-air accuracy for AMC?

### Takeaway
The measured failures are large wherever the target is truly independent. An I/Q capsule network at 97.5% drops to 23.7% on a sister dataset whose CFO distribution is disjoint and whose symbol rates differ. ResNet and CNN classifiers trained on RadioML 2018.01A score about 20% on CSPB.ML.2018 at every SNR. A RadioML-2018-trained CNN at 61.4% drops to 23.2% on a 24-class over-the-air set. A synthetic-trained CNN reportedly falls to chance (12.5%) over the air [UNVERIFIED]. Where the synthetic generator is designed around the target, transfer can be good: about 93% over the air for OFDM, and up to 95% for 20 HF signal types. So the gap is a property of the mismatch between generator and target, not of "synthetic" data as such.

### Cited Findings

**Independent or differently parameterised generator (no hardware)**

- Snoap, Popescu, Latshaw, Spooner, "Deep-Learning-Based Classification of Digitally Modulated Signals Using Capsule Networks and Cyclic Cumulants", *Sensors* 23(12):5735, 2023. The author order follows the publication list in Snoap's dissertation; the MDPI page itself was not opened.
  - Datasets: CSPB.ML.2018 and CSPB.ML.2022. Each holds eight digital modulations (BPSK, QPSK, 8PSK, π/4-DQPSK, MSK, 16QAM, 64QAM, 256QAM), 112,000 signals (14,000 per class) and 32,768 samples per signal. Pulse shaping is SRRC with roll-off drawn from [0.1, 1.0], and SNR is in-band.
  - Raw I/Q capsule network: trained on 2018, it scores 97.5% on 2018 and 23.7% on 2022. Trained on 2022, it scores 97.7% on 2022 and 25.7% on 2018.
  - The same network on blindly estimated cyclic cumulants: trained on 2018, 92.3% on 2018 and 93.1% on 2022. Trained on 2022, 91.6% on 2018 and 92.5% on 2022.
  - The CSP baseline, which needs no training, scores 82.0% on both.
  - Source of the numbers: Table 2 in Ch. 5 of the dissertation (arXiv 2503.19952). The same I/Q and cumulant rows appear in the MILCOM 2022 preprint (arXiv 2211.00232). The table number inside the *Sensors* article was not checked.
  - Links: [Sensors 2023](https://www.mdpi.com/1424-8220/23/12/5735); [PMC copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC10302682/); [arXiv 2503.19952](https://arxiv.org/abs/2503.19952)
- What separates the two CSPB datasets.
  - The CSP Blog says "the major difference between the two is that the carrier-frequency offset (CFO) random variable has disjoint distributions".
  - It says cyclic-cumulant-input networks "generalize perfectly well between datasets that have different (disjoint) probability density functions governing their carrier frequency offset parameters", while "the capsule network with IQ input generally performs the best but it has by far the worst generalization ability".
  - The dissertation adds that **symbol rates also differ** between the two datasets, although they "overlap substantially". It calls the I/Q network "sensitive to the different CFOs or symbol rates in the two datasets".
  - The explanation "the effect of the carrier-frequency offset is nullified by the blind feature extraction step" is in the MILCOM 2022 paper, not in the blog post.
  - Links: [CSP Blog, 2 Nov 2022 (C. Spooner)](https://cyclostationary.blog/2022/11/02/neural-networks-for-modulation-recognition-iq-input-networks-do-not-generalize-but-cyclic-cumulant-input-networks-generalize-very-well/); [arXiv 2211.00232](https://arxiv.org/abs/2211.00232)
- Snoap, Popescu, Spooner, "On Deep Learning Classification of Digitally Modulated Signals Using Raw I/Q Data", **IEEE CCNC 2022**, pp. 441-444. The arXiv copy (2307.02450) was posted on 5 July 2023. **This is a direct test from RadioML to an independent generator.**
  - Setup: a ResNet and a CNN, modelled on O'Shea et al., are trained on RadioML 2018.01A ("DataSet1") and tested on CSPB.ML.2018 ("DataSet2"), and also the other way round. The CSPB signals are cut into 1,024-sample pieces, giving 3,584,000 frames.
  - Trained on RadioML 2018, accuracy on CSPB "is essentially flat around 0.2 for all SNR values". The confusion matrices show that none of the classes is recognised.
  - Trained on CSPB, accuracy on RadioML jumps near 0 dB and levels off at about 0.5 (ResNet) and 0.6 (CNN). Of the six classes the networks were trained to recognise, the ResNet keeps BPSK, QPSK and 256QAM, and the CNN also keeps 8PSK.
  - The paper notes that RadioML uses total SNR (over the sampling bandwidth) while CSPB uses in-band SNR. It estimates the total SNR of CSPB signals at about 8 dB below the listed in-band value.
  - Source: body. Link: [arXiv 2307.02450](https://arxiv.org/abs/2307.02450)
- Sathyanarayanan, Gerstoft, El Gamal, "RML22: Realistic Dataset Generation for Wireless Modulation Classification", *IEEE Trans. Wireless Commun.* 22(11):7663-7675, Nov. 2023. Volume and pages come from the reference lists of arXiv 2408.07247 and arXiv 2509.15718.
  - The paper is said to state that RML16 "has shortcomings such as errors and ad-hoc choices of parameters" [UNVERIFIED: this wording was not seen in a primary source]. It releases its generation code.
  - Contents: 10 modulations (8 digital, 2 analog) and SNR from -20 to 20 dB in 2 dB steps, i.e. 21 levels (arXiv 2408.07247, body).
  - Size: the figure of 1,260,000 examples is [UNVERIFIED] and conflicts with arXiv 2408.07247, which describes the dataset as 420,000 complex frames of 2 × 128. If that is right, RML22 frames have the same length as RML2016.10a frames.
  - Links: [IEEE Xplore 10070586](https://ieeexplore.ieee.org/document/10070586/). Companion paper "Data Centric Approach to Modulation Classification", listed as COMSNETS 2023 by a secondary index: [IEEE Xplore 10041369](https://ieeexplore.ieee.org/document/10041369/) [UNVERIFIED]
- A UC San Diego thesis summarising that work reports two things: WBFM and AM-DSB accuracy was lower on RML16 "due to errors in analog information source generation", and GFSK scored 0 on RML16 against 1.0 on RML22 "due to incorrect modulation index". This is a secondary source, and the test protocol behind the GFSK figure was not seen. [UNVERIFIED] — [eScholarship thesis](https://www.escholarship.org/content/qt8zz5x206/qt8zz5x206.pdf)

**Synthetic to over-the-air**

- Joly, Cardoso, Gorce, "CorteXforge: Scenario-Based RF Dataset Generation on Real Testbeds", arXiv preprint 2610.26999 (19 Oct 2026).
  - ModForge is an over-the-air modulation dataset recorded on the SLICES-RI/CorteXlab testbed with several SDR configurations. Its frames are 1,024 complex samples covering the same 24 classes as RadioML2018.01A (body).
  - A CNN trained only on RadioML2018 scores 61.4% on the RadioML2018 test set and 23.2% on ModForge without adaptation (body).
  - The abstract adds that synthetic pretraining remains beneficial for adaptation to OTA data. Code and data are public.
  - Links: [arXiv 2610.26999](https://arxiv.org/abs/2610.26999); [GitHub](https://github.com/Andreaj42/CorteXforge)
- Trudeau, Abdalla, McLernon, Botero, Chowdhury, "Data Augmentation for RF Machine Learning: Isolating Frequency Offset and SNR Impairments to Bridge the Simulation-to-Real Gap", IEEE PIMRC 2025, Istanbul (IEEE Xplore 11275364; Genesys Lab, Northeastern). Authors and venue are from the researchr index, found by web search.
  - With a simple CNN, accuracy when training on synthetic data and testing over the air "drops to 12.5% (random chance)" (body of the lab PDF) [UNVERIFIED].
  - The abstract says models trained on synthetic waveform data "frequently fail to generalize when deployed over the air".
  - The OTA datasets are released.
  - Links: [IEEE Xplore](https://ieeexplore.ieee.org/document/11275364/); [lab PDF](https://genesys-lab.org/papers/Data_Augmentation_for_RF_Machine_Learning_Isolating_Frequency_Offset_and_SNR_Impairments_to_Bridge_the_Simulation-to-Real_Gap.pdf); [researchr](https://researchr.org/publication/TrudeauAMBC25)
- "Detect, Extract, Recognize: Wideband RF Signal Detection and Modulation Recognition with Over-the-Air Validation", GNU Radio Conference proceedings (authors and year not shown; a web search in this pass did not find it). [UNVERIFIED]
  - Training: TorchSig synthetic data, 57 waveform classes, 0-30 dB. Testing: over the air on SDR hardware, without retraining.
  - Synthetic accuracy: 62.1% fine-grained, about 92% at family level.
  - Over-the-air accuracy: fine-grained 23.7% at 2 dB rising to 65.2% at 25 dB; family level 75.0% to 98.0% over the same span. One excerpt also gave 64.5% / 97.4% under an unspecified condition.
  - Link: [GRCon proceedings](https://pubs.gnuradio.org/index.php/grcon/article/view/201)
- Nelega, Mezei, Polgar, Kovacs, Puschita, "Deep Learning-Based Automatic Modulation Classification for OFDM Signals: From Synthetic Training to OTA Evaluation", *Sensors* 26(10):2945, 2026 (published 8 May 2026).
  - Setup: a CNN trained on synthetic OFDM and tested on an unseen indoor over-the-air set collected at 13 positions.
  - Best mean OTA accuracy is 93.36%, from a large synthetic set with synchronisation impairments.
  - A mid-scale, perfectly synchronised set with multipath and AWGN gives 91.54% ± 0.29. Adding synchronisation errors gives 92.20% ± 0.54 (body; the table number is [UNVERIFIED]).
  - BPSK and QPSK are near 100%; the errors are among the QAM orders.
  - Training on conducted (cabled) hardware captures "introduces a domain shift due to cabled artifacts (e.g., DC offsets)" and did worse than the large synthetic set [UNVERIFIED].
  - Links: [Sensors 2026](https://www.mdpi.com/1424-8220/26/10/2945); [PMC copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC13211014/)
- Scholl, "RF Signal Classification with Synthetic Training Data and its Real-World Performance", arXiv preprint 2206.12967 (26 Jun 2022).
  - 20 shortwave signal types, trained on synthetic data only and evaluated on real SDR recordings from the field.
  - Real-world accuracy reaches "up to 95 %", depending on which impairments were modelled (abstract).
  - The author's point: ordinary synthetic validation data "can only validate the training process and not the final performance in the real application" (body).
  - Link: [arXiv 2206.12967](https://arxiv.org/abs/2206.12967)
- Scholl, "Large-Scale Classification of Shortwave Communication Signals with Machine Learning", arXiv preprint 2504.05455 (7 Apr 2025).
  - 160 shortwave classes. **The network is trained on "a large number of synthetically generated signals and high quality recordings"** (abstract), so this is not a synthetic-only result.
  - On real-world signals from globally deployed receivers it reaches about 90% accuracy at high SNR and about 95% top-3, for 1 s observations (body, Fig. 4).
  - Links: [arXiv 2504.05455](https://arxiv.org/abs/2504.05455); [Panoradio summary](https://panoradio-sdr.de/automatic-identification-of-160-shortwave-rf-signals-with-deep-learning/)
- Context: O'Shea, Roy, Clancy, "Over the Air Deep Learning Based Radio Signal Classification", *IEEE J. Sel. Topics Signal Process.* 12(1), 2018 (arXiv 1712.04578).
  - 24 classes. The best synthetic model (trained with moderate LO offset) scores 94% on synthetic data and "drops roughly 7% accuracy when evaluating on OTA data, obtaining an accuracy of 87%", with OTA examples at about 10 dB SNR.
  - Trained directly on 1.44M OTA examples, a ResNet reaches 95.6% (body, Sec. V-G and VII).
  - The caption of the matching confusion matrix says "after fine-tuning", so it is unclear whether the 87% is zero-shot.
  - Link: [arXiv 1712.04578](https://arxiv.org/abs/1712.04578)
- Context: Hanna, Dick, Cabric, "Signal Processing Based Deep Learning for Blind Symbol Decoding and Modulation Classification", arXiv 2106.10543 (2021).
  - Two USRP B205mini radios, indoor line-of-sight link at 915 MHz.
  - The simulation-trained model, evaluated on the OTA capture "without any retraining", comes close to simulation at 14 and 20 dB and degrades at 8 dB.
  - The authors attribute the degradation to quantisation errors and "other hardware imperfections (amplifier non-linearity, IQ imbalance, etc)".
  - They add that retraining on the OTA capture "does not guarantee that the results will generalize to different radio hardware or deployment environment" (body).
  - Link: [arXiv 2106.10543](https://arxiv.org/abs/2106.10543)
- GNU Radio Conference 2026 talk, "Open-Source RF Environment Generator for Procedurally-..." (title truncated in the result; slides only). It argues that datasets with fixed channel and impairment models do not reflect a given deployment, and shows a RadioML-trained model failing to generalize across propagation environments against a custom real-channel dataset. [UNVERIFIED] — [GRCon 2026 slides](https://events.gnuradio.org/event/28/contributions/865/attachments/265/690/GRCon_2026-2.pdf)

**Cross-channel and cross-hardware (measured degradation)**

- Shahriar, "Deep Domain-Adversarial Adaptation for Automatic Modulation Classification under Channel Variability", arXiv preprint 2508.06829 (9 Aug 2025, 5 pages).
  - Five classes (BPSK, QPSK, 16QAM, 64QAM, 256QAM), Rayleigh ↔ Rician.
  - **Correction:** the abstract's five "frequency bands" (1, 10 and 100 MHz, 500 MHz, 1 GHz) are called sampling frequencies in the body. The data are extracted numerical features stored as CSV files, classified by fully connected networks rather than I/Q networks.
  - At 1-100 MHz, DANN gives "small but consistent improvements".
  - At 500 MHz and 1 GHz, "performance deteriorates ... with drops exceeding 50% in some cases". A domain classifier separates the two channels perfectly (accuracy 1.0) both before and after adaptation (body).
  - Link: [arXiv 2508.06829](https://arxiv.org/abs/2508.06829)
- Wong, Muller, McPherson, Michaels, "An Analysis of Radio Frequency Transfer Learning Behavior", *Machine Learning and Knowledge Extraction* 6(2):1210-1242, 2024. The journal metadata and its captured-data results are [UNVERIFIED].
  - The synthetic-only arXiv version (Wong, McPherson, Michaels, "An Analysis of RF Transfer Learning Behavior Using Synthetic Data", arXiv 2210.01158) states three things in its body:
    - Transfer performance depends on how similar source and target are.
    - Transfer across frequency-offset ranges is "approximately symmetric".
    - Transfer works better from a harder domain to an easier one than the reverse, and changes in SNR are "more challenging to overcome" than changes in frequency offset.
  - Links: [MAKE 2024](https://doi.org/10.3390/make6020057); [arXiv 2210.01158](https://arxiv.org/abs/2210.01158)
- Cross-receiver shift has its own literature in RF fingerprinting rather than AMC: Pan, Wang, Huo, Cheng, Xu, "Cross-Receiver Generalization for RF Fingerprint Identification via Feature Disentanglement and Adversarial Training", arXiv 2510.09405 (v1 10 Oct 2025, v2 26 May 2026).
  - Replacing the receiver "often results in notable performance degradation". Experiments use multi-receiver WiFi datasets (abstract).
  - The short name "DRIFT" used in the first pass was not seen in the abstract [UNVERIFIED].
  - Link: [arXiv 2510.09405](https://arxiv.org/abs/2510.09405)

### Relation to the reader's findings
- **Finding 1 is confirmed in kind and extended in size.** The literature independently measures how I/Q networks collapse on a second generator: 97.5 → 23.7% on CSPB, about 20% from RadioML 2018 to CSPB.ML.2018, and 61.4 → 23.2% from RadioML 2018 to real hardware. The reader's 0.805 on five shared classes is at the mild end of what is reported.
- **Finding 3 is extended.** In the GRCon OTA result (unverified), family-level accuracy is 75-98% while fine-grained accuracy is 24-65%. That would make the family the level that survives a domain shift, not only the level at which unseen classes land.
- **Finding 9 has an independent route, but only through a secondary source.** The UCSD thesis attributes low WBFM / AM-DSB accuracy on RML16 to errors in the analog source generation [UNVERIFIED].
- **Finding 4 has a partial counterpart.** Snoap et al. (CCNC 2022) note that RadioML labels total SNR while CSPB labels in-band SNR, about 8 dB apart, and convert between them before comparing. They do not study the mismatch as a cause of the gap. Whether the RML22 paper identifies the noise-amplitude issue of RML16 could not be checked.

### Inferences
- The CSPB.ML.2018 → 2022 pair is a third category between "re-split" and "independent software". It comes from the same author and generator, with deliberately different CFO distributions and partly different symbol rates. It is the cleanest published controlled gap, but not a single-factor one.
- The two OTA studies that transfer well (OFDM at 93%, HF at up to 95%) both built the generator around the target. The two that collapse (ModForge, the Genesys baseline) used a generic or clean generator. The gap is a mismatch between generator and target.

### Gaps
- *Corrected in the second pass.* The first pass found no paper that trains on one public dataset and tests on another with shared classes. Two exist: Snoap et al. (CCNC 2022) train on RadioML 2018.01A and test on CSPB.ML.2018 (about 20% at every SNR). Owfi et al. (arXiv 2511.01172) align RML2016.10a with RML2018.01a on seven shared classes, but only under adversarial attack and with 5-10 labelled target frames per class (section 3e).
- A plain test from RML16 to RML22 or HisarMod was still not found. One Springer 2025 paper claims "cross-dataset robustness", but its excerpt shows only per-dataset accuracies ([wavelet CNN](https://link.springer.com/article/10.1007/s44443-025-00382-y)); the term is used loosely. [UNVERIFIED]
- No AMC paper isolating receiver hardware alone was found. de Vrieze et al. (DySPAN 2018, arXiv 1809.06176) report that accuracy "deteriorates significantly" when the training set does not cover the hardware and interference types met in deployment (abstract). That mixes transmitter, receiver and interference.

---

## 2. Which nuisance factors are shown to matter most?

### Takeaway
Carrier frequency offset has the strongest direct evidence. It is the stated main difference behind the 97.5 → 23.7% collapse (with symbol rate a second difference), and it is one of the two factors isolated over the air. SNR range is second. Sampling-rate and samples-per-symbol mismatch are often named but rarely measured. Pulse shape and roll-off were not found as an isolated factor anywhere, which is where the reader's finding sits. Input power normalisation is shown to matter for QAM orders across datasets (Snoap).

### Cited Findings
- **CFO, with symbol rate as a second difference.** The CSP Blog calls the disjoint CFO distributions the major difference between CSPB.ML.2018 and 2022. The dissertation adds that symbol rates differ but "overlap substantially". — [CSP Blog 2022](https://cyclostationary.blog/2022/11/02/neural-networks-for-modulation-recognition-iq-input-networks-do-not-generalize-but-cyclic-cumulant-input-networks-generalize-very-well/); [arXiv 2503.19952](https://arxiv.org/abs/2503.19952)
- **CFO and SNR, isolated over the air.** The Genesys study (Trudeau et al., PIMRC 2025) attributes the sim-to-OTA gap mainly to carrier frequency offset and SNR degradation. It induces frequency mismatches physically and lowers SNR in two ways (transmit attenuation, added noise). Reducing transmit power and injecting Gaussian noise "produced the same classification trends", i.e. the net SNR range matters more than how it is reached (first-pass check). — [IEEE Xplore 11275364](https://ieeexplore.ieee.org/document/11275364/)
- **Sampling frequency.** Perenda, Rajendran, Bovet, Pollin, Zheleva, "Learning the unknown: Improving modulation classification performance in unseen scenarios", IEEE INFOCOM 2021 (authors and venue confirmed by web search). The quoted statement that "the sampling frequency difference of 500 kHz is too large to be generalized by DNNs" was not seen in any text read this pass [UNVERIFIED]. — [author PDF](http://www.cs.albany.edu/~mariya/lab/papers/m67919-perenda.pdf); [NSF copy](https://par.nsf.gov/servlets/purl/10321233)
- **Symbol rate and sampling rate.** "Strategies for Enhanced Signal Modulation Classifications Under Unknown Symbol Rates and Noise Conditions", ICASSP 2023, DOI 10.1109/ICASSP49357.2023.10095277 (Villanova; first author not seen). The full title was corrected by web search. Its abstract examines AMC "under varying sampling rates" and SNR, and reports that multiple observations and known SNR improve accuracy. The quotation that most works assume an integer number of samples per symbol is [UNVERIFIED]. — [ICASSP 2023 PDF](https://www.ece.villanova.edu/~mvaezi/papers/modul_icassp23.pdf)
- **Sampling regime, named in a review.** "Deep Learning for Automatic Modulation Classification: A Review", by Thakur and Imtiaz.
  - The Preprints.org version (202604.0446, 7 Apr 2026) exists. The *Electronics* 15(10):2163 citation was not found by web search [UNVERIFIED].
  - Two statements are attributed to it [UNVERIFIED]: that samples per symbol vary across real captures, which argues for training across several sampling regimes; and that with synthetic data "the learned decision boundary can encode simulator-specific artifacts rather than robust modulation cues".
  - Links: [preprint](https://www.preprints.org/manuscript/202604.0446); [Electronics 2026](https://www.mdpi.com/2079-9292/15/10/2163)
- **Sampling rate, SNR and channel listed together** as the sources of domain shift in "Cross-Domain Automatic Modulation Classification Using Multimodal Information and Transfer Learning" (2023; venue not shown). [UNVERIFIED] — [ResearchGate](https://www.researchgate.net/publication/372938664_Cross-Domain_Automatic_Modulation_Classification_Using_Multimodal_Information_and_Transfer_Learning)
- **Impairment model of the generator.**
  - Scholl compares modelled impairments ("phase, frequency and sample rate offsets, receiver filters, noise and channel models") by their effect on real-world accuracy (abstract). — [arXiv 2206.12967](https://arxiv.org/abs/2206.12967)
  - The OFDM study finds that adding synchronisation errors to the synthetic set moved OTA accuracy only from 91.54 to 92.20%, and that training-set size mattered more. — [Sensors 2026](https://www.mdpi.com/1424-8220/26/10/2945)
- **Multipath / channel type.** DANN adaptation between Rayleigh and Rician feature sets helps a little at 1-100 MHz sampling and fails at 500 MHz and 1 GHz. — [arXiv 2508.06829](https://arxiv.org/abs/2508.06829)
- **Receiver hardware.** Quantisation, amplifier non-linearity and IQ imbalance are blamed for the low-SNR OTA degradation in [arXiv 2106.10543](https://arxiv.org/abs/2106.10543). DC offsets from cabled captures are blamed in [Sensors 2026](https://www.mdpi.com/1424-8220/26/10/2945) [UNVERIFIED].
- **Relative difficulty.** Transfer across SNR is harder than across frequency offset and depends on which domain is harder; transfer across frequency offset is approximately symmetric. — [arXiv 2210.01158](https://arxiv.org/abs/2210.01158)
- **Definition of SNR.** RadioML labels total SNR and CSPB labels in-band SNR, about 8 dB apart for CSPB signals (Snoap et al., CCNC 2022, body). In the UDA study arXiv 2510.00589, the over-the-air frames are labelled with the SNR set on the added AWGN channel, "due to imperfections in OTA signals" (body), so their label is a setting, not a measurement. — [arXiv 2307.02450](https://arxiv.org/abs/2307.02450); [arXiv 2510.00589](https://arxiv.org/abs/2510.00589)
- **Input power normalisation.** Normalising I/Q to unit *total* (signal plus noise) power prevented an I/Q capsule network from generalizing on 16/64/256QAM across CSPB datasets. Per the authors, these orders "are only distinguishable from each other at higher orders when their signal power is known or accurately estimated" (MILCOM 2023, body). A variant normalised to unit *signal* power raised cross-dataset accuracy, e.g. from 77.1 to 88.3% when trained on 2022 and tested on 2018 (dissertation Ch. 7). The two variants also differ in their custom layers, so this is not a pure normalisation ablation. — [arXiv 2308.06886](https://arxiv.org/abs/2308.06886); [arXiv 2503.19952](https://arxiv.org/abs/2503.19952)
- **Dataset errors as a hidden nuisance.**
  - RML16 parameter errors (analog source, GFSK modulation index) change per-class accuracy [UNVERIFIED, secondary]. — [RML22](https://ieeexplore.ieee.org/document/10070586/); [thesis](https://www.escholarship.org/content/qt8zz5x206/qt8zz5x206.pdf)
  - RadioML 2018.01 is described as having "questionable label assignment, strange waveforms and absence of modulated data" [UNVERIFIED]. — [Panoradio dataset overview](https://panoradio-sdr.de/overview-of-open-datasets-for-rf-signal-classification/)
  - The CSPB datasets had a random-number-generator flaw that gave some files identical signal parameters. Both were reissued as CSPB.ML.2018R2 and CSPB.ML.2022R2. — [CSP Blog](https://cyclostationary.blog/category/textbook-signals/)

### Relation to the reader's findings
- **Finding 1 extends the literature.** The reader attributes a gap to the spectral envelope (pulse shape / oversampling) by intervention. No paper found here isolates pulse shape, roll-off or spectral envelope as the cause of a cross-generator AMC gap. The published list of culprits is CFO, symbol rate, SNR, sampling rate, channel, hardware and power normalisation. Note that CSPB draws roll-off from [0.1, 1.0] in *both* datasets, so its gap is not a roll-off gap.
- **Finding 4 has a partial counterpart (corrected).** Snoap et al. 2022 recognise a mismatch in SNR definition between RadioML and CSPB and convert for it (about 8 dB). Nobody found here treats a mismatched or mislabelled SNR axis as a cause of a cross-dataset gap. The Genesys result that "net SNR is what matters" makes a mislabelled SNR axis a real confound for any cross-dataset comparison "at the same SNR".
- **Finding 5 is compatible** with the OFDM OTA result (QAM order carries the residual errors while BPSK/QPSK are near perfect) and with Snoap's QAM-specific failure under total-power normalisation.

### Inferences
- A ranking by evidence, not by effect size:
  1. CFO: two independent demonstrations.
  2. SNR range.
  3. Symbol rate, sampling rate and samples per symbol: often asserted; confounded with CFO in CSPB.
  4. Channel type.
  5. Power normalisation: one demonstration, for QAM.
  6. Receiver hardware: measured for fingerprinting, not isolated for AMC.
  7. SNR definition: noted once and corrected for, never studied.
  8. Pulse shape and roll-off: not found.
- CFO and spectral envelope both concern where the energy sits in the band: one shifts the spectrum, the other reshapes it. A front end that canonicalises both would be the natural generalisation of the reader's whitening.

### Gaps
- No controlled accuracy map over samples per symbol × roll-off was found.
- No measurement of signal bandwidth (the occupied fraction of the sampled band) as a shift variable was found, although wideband pipelines (TorchSig) must handle it.

---

## 3. What methods are proposed, and what gains do they report?

### Takeaway
Seven families appear. Two have evidence on an independent target:
- (a) expert features computed blindly before the network (cyclic cumulants: 23.7 → 93.1%);
- (b) designing or augmenting the synthetic generator toward the target.

Adversarial domain adaptation is the most published family. DANN specifically is reported as only moderately effective, and in the one five-method comparison with a real over-the-air target it is no better than no adaptation (arXiv 2510.00589).

### Cited Findings

**(a) Invariant expert features and physics-inspired layers**
- Blindly estimated cyclic cumulants as network input score 93.1% across datasets, against 23.7% for I/Q.
  - Snoap, Latshaw, Popescu, Spooner, "Robust Classification of Digitally Modulated Signals Using Capsule Networks and Cyclic Cumulant Features", IEEE MILCOM 2022, pp. 298-303 (arXiv 2211.00232); numbers in the body table.
  - Links: [Sensors 2023](https://www.mdpi.com/1424-8220/23/12/5735); [arXiv 2211.00232](https://arxiv.org/abs/2211.00232)
- Snoap, Popescu, Spooner, "Novel Nonlinear Neural-Network Layers for High Performance and Generalization in Modulation-Recognition Applications", IEEE MILCOM 2023, pp. 353-358 (arXiv 2308.06886).
  - Method: custom layers inspired by cyclostationary processing (squaring, cube, FFT) inside an I/Q-input capsule network.
  - Overall accuracy, given as tested on 2018 / tested on 2022 (preprint body table; also dissertation Ch. 7 Table 4):

    | network | trained on 2018 | trained on 2022 |
    |---|---|---|
    | proposed network | 89.8% / 78.2% | 77.1% / 86.7% |
    | image-processing capsule baseline | 67.7% / 68.0% | 62.5% / 72.1% |

  - The classes that do not generalize are 16QAM, 64QAM and 256QAM. The authors attribute this to total-power normalisation (section 2).
  - A second variant in the dissertation (arXiv 2503.19952, Ch. 7 Table 5) uses unit signal-power normalisation and its own custom layers. Same layout:

    | network | trained on 2018 | trained on 2022 |
    |---|---|---|
    | second variant | 90.4% / 86.1% | 88.3% / 92.1% |
    | image-processing baseline | 68.7% / 34.5% | 60.2% / 69.9% |
    | cyclic-cumulant network | 92.3% / 93.1% | 91.6% / 92.5% |

  - *Correction: the first pass called this a "second training variant" and could not verify which column was which. It is a second network variant, and the columns are the test datasets.*
  - Links: [arXiv 2308.06886](https://arxiv.org/abs/2308.06886); [IEEE Xplore](https://ieeexplore.ieee.org/document/10356331/); dissertation "Deep-Learning-Based Classification of Digitally Modulated Signals", Old Dominion University, 2023 — [arXiv 2503.19952](https://arxiv.org/abs/2503.19952)

**(b) Augmentation and generator design**
- Frequency-shift augmentation improves robustness to CFO. Widening the SNR range of the training data gives "up to a 39% increase in accuracy at 0 dB over a baseline model" (abstract; the PDF phrases it as shrinking the sim-to-OTA gap by up to 39%). A residual gap remains (first-pass check). — [IEEE Xplore 11275364](https://ieeexplore.ieee.org/document/11275364/)
- Clark, Hauser, Headley, Michaels, "Training Data Augmentation for Deep Learning Radio Frequency Systems", *J. Defense Modeling and Simulation*, 2021 (arXiv 2010.00178).
  - Compares synthetic, captured and augmented data for AMC. The augmentations are frequency offset, sample-rate mismatch and effective SNR, chosen because they are computationally cheap (body).
  - Concludes that "captured data germane to the intended use case will always provide more significant information and enable the greatest performance" (abstract).
  - Link: [arXiv 2010.00178](https://arxiv.org/abs/2010.00178)
- "Channel and hardware impairment data augmentation for robust modulation classification", TechRxiv preprint (2023; authors not shown): model-based augmentation emulating channel and hardware impairments from a small labelled seed set, with robustness gains of up to 40% against hardware impairments. [UNVERIFIED] — [TechRxiv](https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.22189216.v1)
- Matching the SNR, frequency-offset and sample-rate statistics of the deployment by augmentation improves performance on captured data. [UNVERIFIED] — [Wong et al. 2024](https://doi.org/10.3390/make6020057)
- Large impairment-rich synthetic sets beat small hardware-captured ones (93.36% mean OTA). — [Sensors 2026](https://www.mdpi.com/1424-8220/26/10/2945)

**(c) Unsupervised domain adaptation (adversarial, MMD, correlation alignment)**
- Ali, Li, Zhang, "Signal Classification Recovery Across Domains Using Unsupervised Domain Adaptation", arXiv preprint 2510.00589 (1 Oct 2025).
  - Methods: DANN, MCD, Deep-CORAL, JAN and STAR on a 1-D ResNet-18.
  - Data: four classes (BPSK, QPSK, 8APSK, 16QAM), 2-22 dB in 4 dB steps, 1,024 frames per class and SNR, frames of 2 × 4,096 samples, RRC roll-off 0.35, 8 samples per symbol.
  - Over-the-air target: two USRP NI 2901 radios side by side with line of sight at 916 MHz. The simulated source uses Rician fading plus AWGN.
  - Cross-SNR: "Besides DANN, all adaptation methods are considerably better than the baseline".
  - Simulated to OTA at matched SNR (Table IV, mean accuracy). At 2-10 dB no method clearly beats the baseline:

    | SNR | none | DANN | CORAL | MCD | JAN | STAR |
    |---|---|---|---|---|---|---|
    | 14 dB | 55.93 | 56.59 | 70.52 | 70.78 | 80.21 | 91.69 |
    | 18 dB | 48.90 | 48.75 | 61.47 | 78.15 | 81.15 | 87.20 |

  - Conclusion: "STAR and JAN consistently performed well, particularly at moderate to high SNR levels", and mid-range source SNRs give the best foundation for adaptation (body).
  - *Correction: the first-pass quotations "demonstrated reliable recovery across varying shifts", "showed limited effectiveness in SNR-matched and stepwise scenarios" and the "diminishing returns" claim were not found in the text and have been replaced by the wording above.*
  - Link: [arXiv 2510.00589](https://arxiv.org/abs/2510.00589)
- Shahriar's DANN gives "up to 14.93% absolute accuracy improvement in certain modulation cases" over source-only training (abstract). It "particularly benefits lower-order modulation schemes under moderate domain shift" (body). It works on extracted features, not I/Q (section 1). — [arXiv 2508.06829](https://arxiv.org/abs/2508.06829)
- Wang, Wang, Xing, Mo, Han, Jiao, "DKDNet: Dual Knowledge and Data-Driven Network for Cross-Domain Automatic Modulation Classification", arXiv preprint 2607.08031 (9 Jul 2026).
  - Method: UDA under channel-induced shift, with IQ, amplitude-phase and autocorrelation inputs.
  - On the public RML22 benchmark (source RML22-AWGN, target full RML22), Table IV: source-only accuracy is 23.91 ± 0.41% over -20…18 dB and 28.79 ± 0.66% over 0…18 dB. DKDNet reaches 42.05 ± 3.94% and 56.52 ± 5.71%, gains of 18.14 and 27.73 points (body).
  - On the authors' RML2025 Series with AWGN as source, DKDNet gains 8.03-15.04 points over all SNRs and 7.71-29.27 points at high SNR (body).
  - It states that "a richer representation does not necessarily lead to better cross-domain generalization": some representations keep discriminative cues together with domain-specific distortion, others are more stable but less discriminative.
  - **The RML2025 Series is built on the RadioML (2016) generator code and has the RML2016.10a format:**
    - 11 classes (8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WB-FM);
    - 128-sample frames at 8 samples per symbol;
    - -20…18 dB, 1,000 frames per class and SNR;
    - seven subsets: AWGN, Ri1-Ri3 and Ray1-Ray3, with CFO and sampling-rate offset added at level 2 and harsher multipath and Doppler at level 3.
  - Links: [arXiv 2607.08031](https://arxiv.org/abs/2607.08031); [RML2025-Series](https://github.com/FireTracer/RML2025-Series)
- "Automatic Modulation Classification Based on CNN and Multiple Kernel Maximum Mean Discrepancy", *Electronics* 12(1):66, 2023. [UNVERIFIED] — [Electronics 2023](https://www.mdpi.com/2079-9292/12/1/66)
- Context: Li et al., "Domain Adaptation-Based Automatic Modulation Recognition", *Scientific Programming*, 2021: recognition rate increased by 46% and 8% in two settings (abstract). [UNVERIFIED] — [Wiley](https://onlinelibrary.wiley.com/doi/10.1155/2021/4277061)
- DANN across SNR. Titles only. [UNVERIFIED]
  - "Automatic Modulation Recognition Across SNR Variability Via Domain Adversary" (Ali, Zhang) — [Semantic Scholar](https://www.semanticscholar.org/paper/Automatic-Modulation-Recognition-Across-SNR-Via-Ali-Zhang/1ca60181dec76ab016e6b2869fe347b50858c21f)
  - "Robust Automatic Modulation Classification Using Domain-Adversarial Neural Network with Data Inconsistency" — [ECNU record](https://pure.ecnu.edu.cn/en/publications/robust-automatic-modulation-classification-using-domain-adversari/)
  - Ali and Zhang are also two of the three authors of arXiv 2510.00589; that this is the same group is an inference.

**(d) Test-time adaptation**
- "Adaptive Signal Modulation Classification During Testing", MobiMedia 2025 (Springer). [UNVERIFIED: a web search for the title in the second pass returned nothing.]
  - Method: a ResNet plus two test-time methods, TATS (temperature scaling) and TASD (self-distillation), which adjust batch-normalisation parameters at inference without target labels.
  - Evaluated on RML2016.10A and RML2018.01A, and reported to beat mainstream TTA methods across SNR levels.
  - Link: [Springer chapter](https://link.springer.com/chapter/10.1007/978-3-032-16823-8_17)
- This was the only AMC-specific test-time-adaptation paper found. Second-pass arXiv searches ("modulation" with "test-time adaptation" / "test-time", and "source-free") found none.

**(e) Meta-learning, few-shot and transfer learning with few target labels**
- Perenda et al. (IEEE INFOCOM 2021): spatial transformer networks plus transfer learning on a light ResNeXt raise average accuracy by 10-30% in specific unseen scenarios with only 5% labelled target data, over 20 higher-order modulations (abstract, via web search). — [author PDF](http://www.cs.albany.edu/~mariya/lab/papers/m67919-perenda.pdf)
- Owfi, Bamdad, Seyfi, Afghah (Clemson), "Adapt under Attack and Domain Shift: Unified Adversarial Meta-Learning and Domain Adaptation for Robust Automatic Modulation Classification", arXiv preprint 2511.01172 (3 Nov 2025).
  - Method: meta-learning against adversarial attacks offline, then domain adaptation online.
  - **Source RML2016.10a, target RML2018.01a**, aligned on seven shared classes (QAM16, QAM64, AM-DSB, AM-SSB, BPSK, QPSK, 8PSK), with target-domain attacks unseen during training and 5 or 10 labelled target frames per class.
  - Example: at 10 shots, the error rate (the paper's "SER") of the meta-adversarial model falls from 0.452 with standard fine-tuning to 0.391 with the proposed adaptation; for a model pretrained on clean data it falls from 0.638 to 0.561 (body).
  - Its related work describes PSRNet (a paired-sample relation network that adds few-shot learning to domain adaptation) and FSOS-AMC (meta-learned prototypes for few-shot open-set AMC).
  - Link: [arXiv 2511.01172](https://arxiv.org/abs/2511.01172)
- "Towards cross-domain few-shot modulation classification: a feature transformation graph neural network approach", *Scientific Reports*, 2026: feature-wise transformation layers plus a GNN on RadioML2018.01A and 2016.10A; 76.09% at 0 dB on 2016.10A. [UNVERIFIED] — [Scientific Reports](https://www.nature.com/articles/s41598-026-43563-z)
- CorteXforge: RadioML pretraining then fine-tuning on OTA ModForge beats training from scratch. — [arXiv 2610.26999](https://arxiv.org/abs/2610.26999)
- Mashaal, Abou-Zeid, "IQFM: A Wireless Foundational Model for I/Q Streams in AI-Native 6G", arXiv preprint 2506.06718 (Jun 2025). The encoder is self-supervised on OTA multi-antenna I/Q. With 500 samples per class and LoRA it reaches 50.00% on RML2016a modulation classification against 49.30% supervised (abstract). — [arXiv 2506.06718](https://arxiv.org/abs/2506.06718)

**(f) Channel-invariant and equalising front ends**
- Ryu, Choi, "EMC2-Net: Joint Equalization and Modulation Classification based on Constellation Network", ICASSP 2023 (arXiv 2303.10934). It joins an equaliser and a classifier with separate roles, uses constellation point sets as input, and is evaluated with linear modulations under different channel models (abstract). — [arXiv 2303.10934](https://arxiv.org/abs/2303.10934)
- "Hierarchical Modulation Classification with Channel-Type-Guided Blind Preprocessing for High-Order QAM in Multipath Fading Channels", *Applied Sciences* 16(13):6568, 2026. A convolutional denoising autoencoder acts as blind equaliser on the 2 × 4096 input, followed by down-sampling, blind source separation and a CNN for 16/64/256-QAM. [UNVERIFIED] — [Applied Sciences 2026](https://www.mdpi.com/2076-3417/16/13/6568)
- Ji, Wang et al., "Modulation recognition in maritime multipath channels: A blind equalization-aided deep learning approach" (venue not shown): a blind equaliser followed by a ResNet. [UNVERIFIED] — [Semantic Scholar](https://www.semanticscholar.org/paper/Modulation-recognition-in-maritime-multipath-A-deep-Ji-Wang/4fa44bbf8ccbb3272fa18a75f8ec77d67d74303e)
- Context: "Blind Channel Identification Aided Generalized Automatic Modulation Recognition Based on Deep Learning", IEEE Access 2019: a CNN classifies the channel type first. [UNVERIFIED] — [IEEE Xplore 8793085](https://ieeexplore.ieee.org/document/8793085/)
- Spectral whitening: see section 5.

**(g) Domain generalization without target data, and self-supervision**
- Henneke, Kurth, "Approaching Domain Generalization with Embeddings for Robust Discrimination and Recognition of RF Communication Signals", arXiv preprint 2510.23186 (27 Oct 2025).
  - Embeddings are learned **only from signals of synthetic wireless protocols** and validated on real RF recordings, where they discriminate real-world signals not seen in training (abstract).
  - *Correction: the first pass described this as "autoencoder-based novelty detection"; that is prior work the paper cites, not its method.*
  - Link: [arXiv 2510.23186](https://arxiv.org/abs/2510.23186)
- "Self-Supervised Learning and Nearest Neighbors for Out-of-Distribution Modulation Classification" (2025; venue not shown). [UNVERIFIED] — [ResearchGate](https://www.researchgate.net/publication/389308860_Self-Supervised_Learning_and_Nearest_Neighbors_for_Out-of-Distribution_Modulation_Classification)
- Liu et al., "RIS-MAE: A Self-Supervised Modulation Classification Method Based on Raw IQ Signals and Masked Autoencoder", arXiv 2508.00274 (Aug 2025). Tested on four datasets, it claims better few-shot and cross-domain performance and high accuracy on previously unseen datasets with few fine-tuning samples (abstract). — [arXiv 2508.00274](https://arxiv.org/abs/2508.00274)
- Ahmadi et al., "Enhancing Automatic Modulation Recognition With a Reconstruction-Driven Vision Transformer Under Limited Labels", arXiv 2508.20193. *Correction: its abstract makes no cross-domain claim. It is a label-efficiency study on RML2018.01A only.* — [arXiv 2508.20193](https://arxiv.org/abs/2508.20193)
- "Multi-representation domain attentive contrastive learning based unsupervised automatic modulation recognition", *Nature Communications* 2025. Title and abstract claims only. [UNVERIFIED] — [Nat. Commun.](https://www.nature.com/articles/s41467-025-60921-z)

### Relation to the reader's findings
- **Finding 1 is consistent with the literature's verdict on generic remedies.** Standard augmentation not moving the reader's gap (0.805 → 0.807) matches the Genesys "residual gap remains" and the weak DANN results. Generic methods help when they happen to cover the nuisance that causes the gap, and not otherwise.
- **Finding 2 is consistent with Wong et al.** What closes a gap depends on the pair of domains (similarity and relative difficulty), so one training domain can be fixed by augmentation and another not.
- **Finding 6 is extended by DKDNet and WhiteNet.** Models or representations that tie in-domain can differ widely across domains (section 5).
- The reader's open item "port `dann.py` or drop it" has a literature answer. In arXiv 2510.00589, DANN matches the no-adaptation baseline from simulation to real OTA (56.59 vs 55.93% at 14 dB), while STAR (91.69%) and JAN (80.21%) recover most of the gap at high SNR. CORAL sits between them (70.52%).

### Inferences
- The best cross-domain number found (93.1%) comes from removing the nuisance before the network by signal processing, not from learning invariance. The reader's whitening is the same strategy applied to a different nuisance.
- Reported "gains" are not comparable across papers. Each uses its own source-target pair, and the source-only baselines differ by tens of points.

### Gaps
- No paper found applies invariant risk minimisation, style-mixing or other vision-style domain-generalization algorithms to AMC with an independent target.
- Numbers for PSRNet and FSOS-AMC were not seen.

---

## 4. Which evaluations use a truly independent target, and which only re-split one generator?

### Takeaway
Independent-target evaluation exists but is a minority, concentrated in measurement and augmentation papers. Most adaptation-method papers evaluate on a second simulated domain made by the same authors, or on an SNR split of RadioML. The classification below is from full text where noted in sections 1-3; rows marked (inference) were not confirmed.

### Cited Findings

| Study | Target domain | Category |
|---|---|---|
| Snoap et al., CCNC 2022 — [link](https://arxiv.org/abs/2307.02450) | RadioML 2018.01A ↔ CSPB.ML.2018, shared digital classes | Independent software generators |
| Snoap et al., Sensors 2023 / MILCOM 2022-23 — [link](https://www.mdpi.com/1424-8220/23/12/5735) | CSPB.ML.2022 vs 2018: same author and generator, disjoint CFO, partly different symbol rates | Controlled parameter shift, same software |
| CorteXforge / ModForge — [link](https://arxiv.org/abs/2610.26999) | 24-class OTA on CorteXlab SDRs; source RadioML2018 | Independent, over the air |
| Genesys augmentation study (Trudeau et al.) — [link](https://ieeexplore.ieee.org/document/11275364/) | Controlled OTA with induced frequency mismatch | Independent, over the air |
| "Detect, Extract, Recognize" — [link](https://pubs.gnuradio.org/index.php/grcon/article/view/201) | OTA with SDR hardware; source TorchSig | Independent, over the air [UNVERIFIED] |
| OFDM, Sensors 2026 — [link](https://www.mdpi.com/1424-8220/26/10/2945) | Indoor OTA, 13 positions | Independent, over the air |
| Scholl 2022, 2025 — [link](https://arxiv.org/abs/2206.12967) | Real HF recordings from field receivers | Independent, over the air (2025 trains partly on recordings) |
| O'Shea et al. 2018 — [link](https://arxiv.org/abs/1712.04578) | OTA captures | Independent, over the air |
| Hanna et al. 2021 — [link](https://arxiv.org/abs/2106.10543) | Two-USRP indoor capture | Independent, over the air, no retraining |
| UDA comparison, arXiv 2510.00589 — [link](https://arxiv.org/abs/2510.00589) | Cross-SNR; SNR-matched sim → OTA; stepwise sim → OTA | Two of three scenarios target real OTA (two USRPs, LOS, 4 classes) |
| Wong et al. 2024 — [link](https://doi.org/10.3390/make6020057) | Synthetic and captured datasets | Mixed [UNVERIFIED for the captured part] |
| WhiteNet (protocol ID) — [link](https://arxiv.org/abs/2608.06581) | Held-out OTA session recorded on a different day; same lab and hardware | Real held-out channel realisations, over the air |
| DKDNet — [link](https://arxiv.org/abs/2607.08031) | Authors' simulated RML2025 Series; RML22-AWGN → RML22 full | Simulated shift; own generator and RML22 subsets |
| Shahriar DANN — [link](https://arxiv.org/abs/2508.06829) | Rayleigh ↔ Rician, extracted features | Simulated channel swap |
| Owfi et al., arXiv 2511.01172 — [link](https://arxiv.org/abs/2511.01172) | RML2016.10a → RML2018.01a, 7 shared classes, under attack | Cross-dataset, with 5-10 target labels per class |
| MobiMedia 2025 TTA — [link](https://link.springer.com/chapter/10.1007/978-3-032-16823-8_17) | RML2016.10A, RML2018.01A across SNR | Re-split of one dataset (inference) [UNVERIFIED] |
| DANN-across-SNR papers — [link](https://www.semanticscholar.org/paper/Automatic-Modulation-Recognition-Across-SNR-Via-Ali-Zhang/1ca60181dec76ab016e6b2869fe347b50858c21f) | SNR subsets | Re-split of one dataset [UNVERIFIED] |
| Cross-domain few-shot, Sci. Rep. 2026 — [link](https://www.nature.com/articles/s41598-026-43563-z) | "Domain" is the set of modulation classes | Class-level split, not a signal-level domain [UNVERIFIED] |
| IQFM — [link](https://arxiv.org/abs/2506.06718) | Pretrain OTA, fine-tune on RML2016a with 500 labels/class | Cross-source, but with target labels |

### Inferences
- A pattern: papers that **measure** use independent targets; papers that **propose an adaptation algorithm** mostly do not. Consequently the families with the most publications (adversarial UDA, few-shot, TTA) have the weakest evidence of working on a real second domain. arXiv 2510.00589 is the exception, and there DANN did not help.
- The reader's protocol (public dataset → independently written generator, shared classes, attribution by intervention) is rarer than either extreme. It is closest in design to Snoap et al. 2022, which ran the same kind of test (RadioML → independent CSPB generator) without attributing the gap.
- "Cross-domain" is overloaded: it means cross-SNR, cross-channel-model, cross-class-set, cross-dataset or sim-to-OTA depending on the paper. Any literature table must state which.

### Gaps
- Whether any UDA paper adapts from RadioML to ModForge or to the Genesys OTA sets is unknown; ModForge is two months old.

---

## 5. Is input normalization, spectral whitening, resampling or oversampling invariance studied as a remedy?

### Takeaway
Spectral whitening as a domain-shift remedy was found in exactly one 2026 paper, on a neighbouring task (802.11 protocol identification). There it gives +26 points on a real held-out OTA session at a cost of 6 points in-distribution. No AMC paper using whitening against a cross-generator or cross-channel gap was found, including in second-pass arXiv searches. Input power normalisation has one AMC demonstration (Snoap, for QAM). Resampling to a canonical rate and oversampling invariance were not found as studied remedies.

### Cited Findings
- Alla, Lenders, "WhiteNet: Robust Identification of Overlapping IEEE 802.11 Signals Across Unseen Channels", arXiv preprint 2608.06581 (6 Aug 2026).
  - Spectral whitening is a preprocessing step that "removes channel-specific fading at the signal level without requiring any channel knowledge". It relies on the gap between channel coherence bandwidth and OFDM subcarrier spacing.
  - Reported results (body):
    - +26.0 percentage points attributed to whitening on held-out channels; the in-distribution-to-held-out gap narrows from 40.0 to 8.0 points.
    - A 6.0-point in-distribution decrease, "because whitening removes channel-correlated cues that happen to aid classification when training and test conditions coincide".
    - Per-signal spectral flattening is worse still, collapsing to 23.5% exact match at 25% overlap.
    - A baseline that matches WhiteNet in-distribution (81.5% vs 81.6%) keeps only 22.0% on held-out channels, against 73.6%.
    - Whitening cuts the spectral-envelope divergence between recording sessions from 3.45 dB to 0.063 dB.
  - **The held-out channels are real:** session S3 of a public OTA Wi-Fi dataset, recorded on a different day in the same lab with the same hardware (body).
  - The authors conclude that in-distribution accuracy, parameter count and architecture family do not predict channel robustness.
  - Links: [arXiv 2608.06581](https://arxiv.org/abs/2608.06581); [mirror](https://lenders.ch/publications/reports/arxiv26d.pdf)
- Blind feature extraction that nullifies a nuisance before the network (cyclic cumulants against CFO) is the AMC analogue. — [arXiv 2211.00232](https://arxiv.org/abs/2211.00232)
- Input power normalisation: unit total power versus unit signal power changes cross-dataset accuracy on QAM orders (section 2). — [arXiv 2308.06886](https://arxiv.org/abs/2308.06886); [arXiv 2503.19952](https://arxiv.org/abs/2503.19952)
- Learned geometric normalisation: spatial transformer networks correct signal parameters inside the model, and Perenda et al. report gains with them (INFOCOM 2021). Their statement that a 500 kHz sampling-frequency difference is beyond what DNNs generalize over is [UNVERIFIED]. An STN-based method with low dependence on parameter estimation is also [UNVERIFIED]. — [author PDF](http://www.cs.albany.edu/~mariya/lab/papers/m67919-perenda.pdf); [Applied Sciences 2019](https://doi.org/10.3390/app9051010)
- The effect of varying sampling and symbol rates on accuracy is the subject of the ICASSP 2023 Villanova paper (abstract via web search; details not checked). — [ICASSP 2023 PDF](https://www.ece.villanova.edu/~mvaezi/papers/modul_icassp23.pdf)
- Blind equalisation front ends (section 3f) normalise the channel but are evaluated within one simulator. — [EMC2-Net](https://arxiv.org/abs/2303.10934); [Applied Sciences 2026](https://www.mdpi.com/2076-3417/16/13/6568)

### Relation to the reader's findings
- **Finding 1 is confirmed by WhiteNet on a related task and is, as far as two passes found, new for AMC.** The mechanism differs: WhiteNet whitens to remove a multipath channel envelope, while the reader whitens to remove a transmitter pulse-shape / oversampling envelope. Same operation, different nuisance. That the same operation closes both gaps suggests the spectral envelope is the common variable.
- **Finding 2 is confirmed and sharpened.** WhiteNet also pays in-distribution (-6.0 points) and also finds that a cruder flattening is much worse. The two accounts of that cost compete:
  - the reader's: the cost is noise in the envelope estimate, and it vanishes with enough smoothing;
  - WhiteNet's: whitening removes cues that genuinely help in-distribution.

  They can be separated by experiment (idea 5 below).
- **Finding 6 is extended.** In-distribution ties (81.5 vs 81.6%) hide a 22.0 vs 73.6% difference out of distribution. The reader's five architectures within a point of each other in-domain have not been shown to be within a point across domains.

### Inferences
- Whitening for AMC against transmitter-side spectral shape appears unpublished. Caveat: arXiv searches cover arXiv only, and journal-only work was searched with the web tool in the first pass only.
- Whitening should be expected to hurt classes whose identity is partly spectral shape (FSK family, analog AM/FM, GMSK) more than PSK/QAM. For linear modulations with a common pulse, the envelope carries no class information. Not tested in anything found.

### Gaps
- No study of blind resampling to a fixed number of samples per symbol, as preprocessing for a neural AMC model, was found.

---

## 6. What do authors say remains unsolved? Is there a recognised benchmark for AMC under distribution shift?

### Takeaway
No recognised benchmark exists. In 2026 at least two groups built their own: the simulated RML2025 Series and the over-the-air ModForge. That is evidence of the absence rather than a solution to it. Authors name as unsolved:
- the residual sim-to-real gap after augmentation;
- fine-grained classes over the air;
- severe channel mismatch;
- sampling-rate differences;
- the fact that synthetic validation says nothing about deployment.

### Cited Findings
- From the 2026 review (Thakur and Imtiaz). The preprint exists; these quotations and the journal citation are [UNVERIFIED]:
  - "Evaluations including cross-SNR generalization, cross-dataset transfer, calibration, and out-of-distribution detection are critical, but less common."
  - Public datasets "frequently contain one modulation per capture with known center frequency and simplified impairment models, which can overstate real-world readiness".
  - Domain shift, low SNR, multi-signal interference and open-set recognition are listed as the key practical challenges.
  - Links: [preprint](https://www.preprints.org/manuscript/202604.0446); [Electronics 2026](https://www.mdpi.com/2079-9292/15/10/2163)
- A residual simulation-to-real gap remains after frequency and SNR augmentation. — [Genesys study](https://genesys-lab.org/papers/Data_Augmentation_for_RF_Machine_Learning_Isolating_Frequency_Offset_and_SNR_Impairments_to_Bridge_the_Simulation-to-Real_Gap.pdf)
- The classifier "generalizes well at the modulation-family level, but finer distinctions between closely related modulations remain harder under over-the-air conditions"; outdoor tests with independent radios and longer links are future work. [UNVERIFIED] — [GRCon "Detect, Extract, Recognize"](https://pubs.gnuradio.org/index.php/grcon/article/view/201)
- Adversarial adaptation fails under severe channel mismatch (500 MHz, 1 GHz sampling). — [arXiv 2508.06829](https://arxiv.org/abs/2508.06829)
- A 500 kHz sampling-frequency difference is too large for DNNs to generalize. [UNVERIFIED] — [Perenda et al.](http://www.cs.albany.edu/~mariya/lab/papers/m67919-perenda.pdf)
- Synthetic validation "can only validate the training process and not the final performance in the real application". — [Scholl 2022](https://arxiv.org/abs/2206.12967)
- Which representation is robust across domains is unsettled: richer is not better. — [DKDNet](https://arxiv.org/abs/2607.08031)
- CSP-inspired custom layers still fail to generalize on 16/64/256QAM under total-power normalisation. — [arXiv 2308.06886](https://arxiv.org/abs/2308.06886)
- Retraining on OTA captures may not carry to other radios or environments. — [arXiv 2106.10543](https://arxiv.org/abs/2106.10543)
- The widely used datasets are themselves flawed:
  - RML16 errors [UNVERIFIED wording] — [RML22](https://ieeexplore.ieee.org/document/10070586/)
  - RadioML 2018.01 label and waveform problems [UNVERIFIED] — [Panoradio overview](https://panoradio-sdr.de/overview-of-open-datasets-for-rf-signal-classification/)
  - CSPB.ML.2018 and 2022 were regenerated as CSPB.ML.2018R2 and 2022R2 after a random-number-generator flaw gave some files identical signal parameters. A noise-free CSPB.ML.2018R2.NF was also posted so that users can add their own channel and noise. — [CSP Blog](https://cyclostationary.blog/category/textbook-signals/)
- Public resources that could serve as a benchmark:
  - CSPB.ML.2018R2 / 2022R2 (CSP Blog);
  - RML22 generation code (GitHub `venkateshsathya/RML22`, per a search result);
  - RML2025 Series ([GitHub](https://github.com/FireTracer/RML2025-Series), confirmed in [DKDNet](https://arxiv.org/abs/2607.08031));
  - ModForge ([GitHub](https://github.com/Andreaj42/CorteXforge));
  - the Genesys OTA sets ([IEEE Xplore](https://ieeexplore.ieee.org/document/11275364/)).
- Recent surveys:
  - Huang et al., "AI Empowered Communication and Radar Modulation Recognition: A Survey", *IEEE Internet of Things Journal* 2026 (arXiv 2607.23014). It treats cross-domain adaptation as one of four data-limited AMR scenarios. It states that transfer-learning performance "remains sensitive to channel mismatch and severe multipath propagation", and that AMR models "often suffer from limited generalization capability under distribution shifts" (body). — [arXiv 2607.23014](https://arxiv.org/abs/2607.23014)
  - Jafarigol et al., "AI/ML-Based Automatic Modulation Recognition: Recent Trends and Future Possibilities", arXiv 2502.05315 (Feb 2025). A replication benchmark of published models on RadioML 2016A, not a domain-shift review (abstract). — [arXiv 2502.05315](https://arxiv.org/abs/2502.05315)
  - Not checked [UNVERIFIED]: "Deep learning based algorithms for automatic modulation classification: Trends, challenges, and future directions", *Eng. Appl. Artif. Intell.* 2026 — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0952197626001910); "A survey on deep learning enabled automatic modulation classification methods", *Signal Processing* 2025 — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0165168425005602).

### Inferences
- The field has datasets but no agreed protocol: no shared class subset, no fixed train/target pairs, no common source-only baseline. A fixed train × test matrix over three or four public sets with five shared classes would already be more than exists.
- Because the standard datasets contain generation errors, part of any "cross-dataset gap" involving RML16, RadioML 2018 or the first CSPB releases is a gap between a flawed and a corrected generator, not between two valid domains.

### Gaps
- Whether POWDER, Colosseum or ORBIT host a maintained AMC shift benchmark was not searched.
- TorchSig's own position on generalization to real signals was not retrieved. A web search found that TorchSig 2.0 (2025) added hardware-based transforms, but no evaluation.

---

## Unconfirmed leads

- PSRNet and FSOS-AMC are described in the related work of [arXiv 2511.01172](https://arxiv.org/abs/2511.01172). Their venues (IEEE Trans. Wireless Commun. 2025 and IEEE Internet of Things Journal 2025) are [UNVERIFIED].
- [UNVERIFIED] A paper on unsupervised adversarial adaptation from AWGN to frequency-selective Rayleigh fading, claiming performance "comparable to the target-trained case"; it surfaced in an excerpt without a title. Possibly related to the thesis "Deep Modulation Recognition in an Unknown Environment" ([eScholarship](https://escholarship.org/content/qt8164d3jj/qt8164d3jj.pdf)).
- [UNVERIFIED] A study comparing simulation with over-the-air lab measurements for CFO, symbol rate and multipath as out-of-distribution factors, described in an excerpt but not tied to a title. O'Shea et al. 2018 (arXiv 1712.04578) studies exactly these three factors in simulation plus OTA (abstract) and may be the paper meant (inference).
- [UNVERIFIED] Ji et al. as *China Communications*: recalled, not shown in any result.
- [UNVERIFIED] Wong and Michaels' survey of RF transfer learning and domain adaptation: believed to exist, not searched. (The related Clark et al. lead is now confirmed: arXiv 2010.00178, section 3b.)
- [UNVERIFIED] Genesys Lab titles seen but not opened:
  - "Measure Once, Train Often: Scaling Waveform..." ([PDF](https://genesys-lab.org/papers/CMAT_WiOpt.pdf)). A second-pass web search summary attributes it to Trudeau and Chowdhury (WiOpt) and says its channel augmentation recovers up to 51% of the synthetic-to-real accuracy loss.
  - "Building Trust in IQ-Based RF Deep Learning Models for Wireless Applications" ([PDF](https://genesys-lab.org/papers/AURA.pdf)): the title exists at this URL; content not checked.
- [UNVERIFIED] Gros et al. (UMONS), on AMC with fractional samples per symbol. A web search summary says their pipeline uses rational resampling to avoid fractional samples per symbol and finds symbol timing critical ([PDF](https://orbi.umons.ac.be/bitstream/20.500.12907/56600/1/a1-gros%20stamped-e.pdf)). This is relevant to the sampling-rate thread, but not opened.
- Resolved in the second pass and moved out of this list: Perenda et al. at IEEE INFOCOM 2021 (confirmed); the CSPB class count and size (8 classes, 112,000 signals per dataset, confirmed); Clark et al. (confirmed).
- Three arXiv titles seen only in the first pass are confirmed to exist. None is an AMC domain-shift study:
  - Safak et al., "An Uncertainty-Driven Hybrid Deep Learning Approach for Broad-Coverage RF Modulation Recognition", ASYU 2026 ([arXiv 2608.00796](https://arxiv.org/abs/2608.00796)): simulation only, 83.3 ± 0.7% for the primary CNN path.
  - Aljarrah, Alsusa, "Conditional-Hierarchical Open-Set Deep Learning for Robust Radio Signals Intelligence" ([arXiv 2611.25304](https://arxiv.org/abs/2611.25304), Nov 2026): STFT input, hierarchical heads, out-of-distribution detection with Gaussian mixture models.
  - Luostari et al., "Adapting to Reality: Over-the-Air Validation of AI-Based Receivers Trained with Simulated Channels", WCNC 2025 ([arXiv 2408.04182](https://arxiv.org/abs/2408.04182)): a neural OFDM receiver, not AMC. Training on randomised 3GPP TS38.901 channels generalizes over the air, and narrowly scoped channel models "can compromise both training and validation".

---

## Open problems and under-explored questions

1. **No shared benchmark or protocol for AMC under distribution shift.**
   - Who says so: the 2026 review says cross-dataset evaluations are "less common" [UNVERIFIED quote]. DKDNet states that RadioML datasets are "insufficient for systematically evaluating cross-domain AMC methods" and built its own RML2025 Series. CorteXforge built ModForge.
   - That "no benchmark exists": inference.
2. **Residual sim-to-real gap after frequency-offset and SNR augmentation.** Genesys study authors (Trudeau et al.).
3. **Fine-grained (within-family) classification over the air.**
   - The "Detect, Extract, Recognize" authors say so [UNVERIFIED].
   - It is consistent with the QAM-order errors in the OFDM study and with Snoap's QAM failures.
4. **Adversarial adaptation breaks under severe channel mismatch; DANN is unreliable on a real OTA target.**
   - Shahriar.
   - Ali, Li, Zhang (arXiv 2510.00589): DANN matches no adaptation from simulation to OTA.
5. **Sampling-rate and samples-per-symbol mismatch.**
   - Perenda et al. (500 kHz statement [UNVERIFIED]), the ICASSP 2023 Villanova paper, and Clark et al., who augment sample-rate mismatch.
   - That it is still unmeasured as a controlled accuracy surface: inference.
6. **Which input representation is robust is unsettled.** DKDNet authors; Snoap et al. (I/Q best in-domain, worst across).
7. **In-distribution accuracy does not predict out-of-distribution accuracy.**
   - WhiteNet authors, for protocol identification.
   - That nobody has shown it for the standard AMC architecture zoo: inference. Snoap et al. 2022 show that two I/Q architectures (ResNet, CNN) both fail, which is consistent with it but not a test of it.
8. **Synthetic validation does not validate deployment.** Scholl.
9. **Pulse shape, roll-off and spectral envelope as an isolated cause of cross-generator gaps.** Not found in any paper: inference. The reader's finding 1 addresses it.
10. **Spectral whitening for AMC, and why it costs in-distribution accuracy.** Only WhiteNet, on another task. Two competing explanations of the cost exist (cue removal vs estimation noise): inference.
11. **SNR-definition mismatch between datasets as a confound in cross-dataset comparisons.**
    - Snoap et al. (CCNC 2022) note an 8 dB difference between total and in-band SNR and correct for it.
    - arXiv 2510.00589 labels OTA frames by the AWGN setting.
    - That nobody measures it as a cause of gaps: inference. The reader's finding 4 is the evidence that it is real.
12. **Receiver-hardware shift for AMC.**
    - Studied for RF fingerprinting (Pan et al., arXiv 2510.09405).
    - Measured as a mixed hardware-and-interference effect by de Vrieze et al. (DySPAN 2018).
    - Blamed in passing by arXiv 2106.10543 and *Sensors* 2026.
    - Not isolated for AMC: inference.
13. **Test-time adaptation evaluated on anything other than SNR shift within RadioML.** Only one AMC TTA paper was found, and it is unverified: inference.
14. **Dataset defects contaminate gap measurements.**
    - Defects are reported by the RML22 authors (secondary), Panoradio [UNVERIFIED] and the CSP Blog (confirmed for CSPB).
    - That they bias cross-dataset gaps: inference.
15. **Do detectors' errors stay correlated under domain shift?**
    - Not found in any paper: inference.
    - In-domain, the reader measured a correlation near 0.8 (finding 8). The Snoap result (I/Q network at 24%, cumulant network at 93% on the same signals) implies the correlation must fall sharply across domains.
    - FuseAMC (arXiv 2611.05937, below) shows that a CNN and a cumulant classifier are complementary by SNR *in-domain*.

---

## Research ideas this suggests

Each has a first experiment sized for one Colab GPU. Ideas 1 and 10 need RadioML 2018 as source and therefore depend on lifting the project's current pause on 2018 work; the others run on 2016 or on public sets.

1. **Take whitening to a real over-the-air target without owning a radio.** ModForge is a public 24-class OTA set with the same 24 classes and 1,024-sample frames as RadioML2018.01A. It has a published zero-shot baseline of 23.2%.
   - *First experiment:* evaluate the existing 24-class RadioML 2018 checkpoints on ModForge with no training. Then retrain with whitened input and evaluate again. Report 24-class and family-level accuracy and the decision count per cell.
   - A null result is also publishable: it would say the OTA gap is not a spectral-envelope gap.

2. **Is the CSPB gap CFO, symbol rate, envelope, or a mix? Attribution by intervention on a published gap.** The literature credits CFO with the 97.5 → 23.7% collapse, but the symbol rates also differ, and nobody has intervened on the I/Q input.
   - *First experiment:* use the corrected CSPB.ML.2018R2 / 2022R2 releases and crop signals to 1,024 samples. Train the current backbone on 2018 and test on 2022 under five inputs: raw; blind coarse CFO removal; whitening; resampling to a fixed number of samples per symbol; CFO removal plus whitening.
   - The table shows how much of the gap each nuisance owns, and whether cheap canonicalisation reaches the 93% of cyclic cumulants. The noise-free 2018R2.NF release lets SNR be set exactly.

3. **A canonicalising front end as a ladder, not a network.** Power normalisation (signal power, not total power, per Snoap) → blind CFO removal → spectral whitening → blind resampling to a fixed number of samples per symbol, each step added in turn.
   - *First experiment:* run the ladder on one pair already in hand (RML2016.10a → own generator, 5 classes, 14 seeds as in the existing table). Record which rung moves cross-domain accuracy and which costs in-domain accuracy.

4. **The missing accuracy surface: samples per symbol × roll-off.**
   - *First experiment:* with the reader's own generator, train at 8 samples per symbol and roll-off 0.35. Test on a grid of sps ∈ {4, 6, 8, 10, 12, 16} × roll-off ∈ {0.2, 0.35, 0.5}, five classes, with and without whitening.
   - One trained model, 18 test cells, a fixed number of decisions per cell. This would be the controlled measurement the sampling-rate literature has not produced.

5. **Two explanations for whitening's in-distribution cost, one experiment.** WhiteNet says whitening removes useful cues; the reader's 2016 result says the cost is estimation noise.
   - *First experiment:* on 11-class RML2016.10a, whiten with the 33-bin estimate (where the 4-class cost vanished) and report the change in per-class recall.
   - If the cost is estimation noise, all classes recover. If it is cue removal, the FSK and analog classes stay down while PSK/QAM recover.

6. **Decision fusion under domain shift (decision fusion).** Fusion gained little in-domain because the errors are shared (finding 8). Across domains, an I/Q network and a cumulant detector fail differently (Snoap: 24% vs 93%), and FuseAMC shows they are complementary by SNR even in-domain.
   - *First experiment:*
     - On the existing five-class cross-domain protocol, store per-frame decisions of three local detectors: a raw-input network, a whitened-input network, and the cumulant + SVM baseline.
     - Measure pairwise error correlation in-domain and cross-domain.
     - Score Chair-Varshney and Kam-Zhu-Gray with reliabilities estimated **on the source domain only** and applied to the target.
   - This is fusion with mis-specified local operating points: a distributed-detection question with a direct AMC motivation. PhyCal (arXiv 2611.40779) offers a way to re-estimate local reliabilities from unlabelled target data.

7. **Does test-time adaptation close a spectral gap, or only an SNR gap?**
   - *First experiment:* apply batch-norm statistics re-estimation and entropy minimisation, on unlabelled target frames, to the existing 2018 → generator or 2016 → generator model. Compare with whitening and with augmentation on the same seeds.
   - The literature has only tested TTA on SNR shift.

8. **Replace the unported DANN with the methods reported to work.**
   - *First experiment:* add Deep CORAL (a loss term, no discriminator), and if time allows JAN, on the current backbone for 2016 → generator, 5 classes. Compare against none / augmentation / whitening in the existing table.
   - This settles open-work item 9 with one or two extra columns. arXiv 2510.00589 ranks STAR > JAN > CORAL ≈ MCD > DANN on a real OTA target.

9. **Family-level scoring of cross-domain errors, at zero training cost.**
   - *First experiment:* rescore the stored cross-domain confusion matrices into within-family and across-family errors, using the pre-registered families. Test whether the domain shift moves decisions within the family (as the GRCon OTA result suggests) or out of it.

10. **A minimal cross-generator matrix.**
    - *First experiment:* five shared classes (BPSK, QPSK, 8PSK, 16QAM, 64QAM), one backbone, three seeds. Train on each of {RML2016.10a, RML22, own generator} and test on all three: a 3 × 3 table with decision counts.
    - RML16 → RML22 is the cheapest informative pair: RML22 is a corrected re-implementation of the same chain and, per a citing paper, uses the same 2 × 128 frame.
    - The RML2025 Series adds seven RML2016-format channel conditions at no generation cost.
    - Adding CSPB and ModForge later makes it a benchmark proposal. This step does not need RadioML 2018.

11. **How much of a cross-dataset gap is the SNR axis?**
    - *First experiment:* measure true SNR per class and label in RML22 with the out-of-band method already used on RML2016.10a. Then compare RML16-trained accuracy on RML22 at matched *labels* and at matched *measured* SNR.
    - If the gap shrinks at matched measured SNR, part of every published RML16 cross-dataset number is a units error. Snoap et al. already found an 8 dB definitional offset between RadioML 2018 and CSPB.

12. **Do architectures that tie in-domain tie across domains?**
    - *First experiment:* evaluate the five already-trained 11-class RML2016.10a checkpoints (ICRNNA, LSTM2, MCLDNN, PET-CGDNN, VT-CNN2) on the independent generator's shared classes, with no retraining.
    - WhiteNet's 22.0 vs 73.6% at equal in-distribution accuracy predicts they will not tie.

---

## Additions from the second pass

Works opened with the arXiv metadata service in this pass that were not in the first-pass notes. All are 2025-2026 unless marked "older".

- **arXiv 2611.40779** — Zhang, Zhou, Zhang, Li, "PhyCal: Physics-Informed Unlabeled Conformal Calibration for Automatic Modulation Classification Under Channel Shift", 30 Nov 2026.
  - Abstract: confidence estimates of AMC models "often become unreliable when signal-to-noise ratio, propagation distance, or multipath conditions change".
  - The method uses labelled source waveforms and *unlabelled* target I/Q, without target SNR. It simulates physically plausible channel degradations on source data and transports calibration residuals through a channel-mixture model.
  - It is tested on synthetic channel shifts, real over-the-air distance shifts and a real 2.4 GHz multipath dataset (the body names RML22 and MIGOU-MOD). It improves coverage over twelve unlabelled baselines and approaches target-labelled calibration.
  - *Extends finding 8 and idea 6:* a ready method for re-estimating a local detector's reliability on an unlabelled shifted domain, which is what Chair-Varshney or Kam-Zhu-Gray fusion would need.
- **arXiv 2605.03279** — Uddin, Seyfi, Afghah, "RFPrompt: Prompt-Based Expert Adaptation of the Large Wireless Model for Modulation Classification", 5 May 2026.
  - Prompt-token adaptation of a frozen wireless foundation model for out-of-distribution AMC, tested on real-world over-the-air I/Q (abstract).
  - In the body, a baseline pretrained on RML16 and transferred ("Transfer_RML16") reaches at most 0.64 accuracy on the real-world OOD set, even with 1,600 labelled samples per class.
  - *Extends finding 1:* RML16 pretraining transfers poorly to real captures even with labels.
- **arXiv 2611.05937** — Yin et al., "Deep Meets Classical: A CPU-Efficient Decision-Fusion Model for Automatic Modulation Classification", AIAHPC 2026, 4 Nov 2026.
  - On RML2016.10a (5 seeds, 44k test frames), a small I/Q CNN is "markedly more robust at low SNR" and a higher-order-cumulant classifier "more accurate at high SNR".
  - A logistic-regression meta-combiner over both posteriors, trained on a validation split, reaches 55.8% overall: +3.2 points over the CNN and +5.1 over the best cumulant baseline, with positive bootstrap lower bounds (abstract).
  - *Extends finding 8:* a cumulant detector is a local detector whose errors differ from a CNN's in-domain. Its absolute accuracy is below the reader's ICRNNA (62.2%).
- **arXiv 2510.04927** — Akram, Chen, Vikalo, "Federated Self-Supervised Modulation Classification under Non-IID and Imbalanced Data", v1 6 Oct 2025, v2 15 Aug 2026.
  - Federated triplet-loss self-supervision followed by local SVMs.
  - Evaluated on synthetic and over-the-air datasets with heterogeneous SNRs, carrier-frequency offsets and non-IID labels; it improves over supervised FL baselines (abstract).
  - Relevant as distributed AMC where each client sees a different domain.
- **arXiv 2503.04142** — Yang, Sahay, "An Uncertainty Quantification Framework for Deep Learning-Based Automatic Modulation Classification", *IEEE IoT Journal* (v2 Dec 2025).
  - A deep ensemble of CNNs captures uncertainty better than baselines on in-distribution, out-of-distribution and low-SNR samples, using real-world AMC data (abstract).
  - *Relates to finding 8:* an ensemble is a fusion rule. It assumes diversity among members, which the reader found missing in-domain.
- **arXiv 2608.05793** — Zhou et al., "Radio-FM: A Foundation Model for Radio Signal Representation Learning and Its Applications", 6 Aug 2026.
  - Pretrained on 15 datasets (modulation, radar, communication); state of the art on 13 of 15 downstream benchmarks; "superior few-shot transferability" (abstract).
  - No independent-generator zero-shot test is stated in the abstract.
- **arXiv 2609.07726** — Safak et al., "Sub-6 GHz Over-the-Air AMC via Curriculum Fine-Tuned CNN-Transformers", IDAP 2026, 7 Sep 2026.
  - The base dataset was built on a cabled 915 MHz link. Free-space fine-tuning and testing were done at 4 GHz at five antenna distances, giving 91.8-93.7% at *matched* distance.
  - The authors say their fine-tuning order "confounds cumulative link adaptation with antenna alignment" (abstract).
  - An example of an OTA study whose evaluation is matched, not cross-domain.
- **arXiv 2604.17770** — Gajjar, Tiwari, Seth, Shah, "LLM-AUG: Robust Wireless Data Augmentation with In-Context Learning in Large Language Models", 20 Apr 2026.
  - LLM in-context generation of embeddings as augmentation on RML2016.10A. The "distribution shift" tested is an SNR shift: a 29.4% relative gain over diffusion augmentation at a lower SNR (abstract).
  - Another instance of "shift" meaning an SNR split of one dataset.
- **arXiv 1809.06176 (older, closes a gap above)** — de Vrieze, Simić, Mähönen, "The Importance of Being Earnest: Performance of Modulation Classification for Real RF Signals", DySPAN 2018.
  - 250,000 over-the-air transmissions with heterogeneous transceiver hardware and co-channel interference.
  - High accuracy holds "only if the training dataset fully captures the variety of interference and hardware types". Otherwise performance "deteriorates significantly", and "it is not straightforward to exchange learned classifier models among dissimilar radio environments and devices" (abstract).
  - *Extends finding 1* to hardware shift.
- **arXiv 2206.08329 (older)** — Wong, McPherson, Michaels, "Assessing the Value of Transfer Learning Metrics for RF Domain Adaptation", 2022.
  - Evaluates LEEP and LogME transferability metrics, for choosing a source model for RF domain adaptation and predicting accuracy after transfer without training (abstract).
  - A cheap diagnostic the reader could compute between their domains.

Also opened, and folded into the sections above rather than listed here: Snoap et al. CCNC 2022 (arXiv 2307.02450, section 1), the RML2025 Series inside DKDNet (section 3c), the RML2016.10a → RML2018.01a protocol of arXiv 2511.01172 (section 3e), and Clark et al. 2021 (arXiv 2010.00178, section 3b).

Second-pass arXiv searches with no AMC result: spectral whitening for modulation classification; samples per symbol / oversampling / pulse shaping as a shift variable; source-free adaptation for AMC; test-time adaptation for AMC. These absences support open problems 9, 10 and 13, within the limits of arXiv.

---

## Verification log (second pass)

Run on 9 December 2026.
- arXiv works were checked with the arXiv metadata service and full-text search. 39 papers were opened with the metadata service; two more (arXiv 2408.07247 and 2509.15718) were searched only for their reference lists and dataset descriptions.
- The CSP Blog was read directly.
- Eight web searches were spent on works not on arXiv: Genesys PIMRC 2025, GRCon "Detect, Extract, Recognize", RML22, Perenda et al., the 2026 review, the MobiMedia TTA chapter, the Villanova ICASSP paper, and the Genesys 12.5% figure.
- No arXiv work was flagged as withdrawn, and no cited work was shown not to exist.

**Counts.**
- Confirmed: 24.
- Corrected: 17.
- Still unverified: 38.
- Removed: 0.
- Added: 10.

**Confirmed (no change needed beyond removing the tag or adding metadata)**
- CorteXforge posting date, 19 Oct 2026 (arXiv v1); ModForge has 1,024-sample frames and the same 24 classes as RadioML2018.01A (body).
- RML22 venue, *IEEE TWC* 22(11):7663-7675, 2023, with 10 classes and -20…20 dB in 2 dB steps (references and body of arXiv 2408.07247 and 2509.15718).
- Scholl 2022: "up to 95 %" (abstract) and the synthetic-validation quote (body).
- O'Shea et al.: 94% → 87% (about 7% loss) and 95.6% OTA-trained (body); venue JSTSP 2018.
- Hanna, Dick, Cabric: OTA close at 14/20 dB, degraded at 8 dB, quantisation and hardware imperfections, retraining caveat (body).
- Wong et al.: symmetric frequency-offset transfer, harder-to-easier transfer, SNR harder than frequency offset (arXiv 2210.01158, body).
- Pan et al. (cross-receiver RF fingerprinting): authors and claim (abstract).
- Perenda et al.: IEEE INFOCOM 2021, authors, 10-30% with 5% labels, 20 modulations (web search).
- MILCOM 2022 (arXiv 2211.00232): venue and the I/Q and cumulant numbers (body).
- DKDNet: 23.91 / 28.79 → 42.05 / 56.52 are accuracies over -20…18 and 0…18 dB (Table IV); RML2025 gains 8.03-15.04 and 7.71-29.27 points; the "richer representation" quote; the RML2025-Series GitHub (body).
- arXiv 2511.01172: authors and date (metadata).
- PSRNet and FSOS-AMC are described in the related work of arXiv 2511.01172 (body).
- IQFM: 50.00 vs 49.30% (abstract).
- EMC2-Net: authors Ryu, Choi; ICASSP 2023.
- RIS-MAE: cross-domain claim (abstract).
- CSPB.ML.2022R2 (CSP Blog), plus 2018R2 and the noise-free 2018R2.NF.
- RML2025 Series GitHub repository.
- Survey arXiv 2502.05315 exists (characterised as a replication benchmark).
- Survey arXiv 2607.23014 exists; *IEEE IoT-J* 2026 and its domain-shift statements (body).
- CSPB class count and size: 8 classes, 112,000 per dataset (dissertation body).
- Clark et al. lead resolved: arXiv 2010.00178, J. Defense Modeling and Simulation 2021.
- Three title-only arXiv leads exist: 2608.00796, 2611.25304, 2408.04182.

**Corrections (before → after, with evidence)**
1. *Sensors* 2023 author order: "Snoap, Latshaw, Popescu, Spooner" → "Snoap, Popescu, Latshaw, Spooner". All numbers are confirmed, and two cumulant rows (92.3 / 91.6%) were added. Evidence: arXiv 2503.19952, publication list and Ch. 5 Table 2.
2. The "nullified" quotation was attributed to the CSP Blog → it is from the MILCOM 2022 paper. The CSPB datasets also differ in symbol rate, not only CFO. Evidence: arXiv 2211.00232 body; the blog page; arXiv 2503.19952 body.
3. arXiv 2307.02450: "arXiv preprint (2023), no numbers" → IEEE CCNC 2022. It is a RadioML 2018.01A ↔ CSPB.ML.2018 test with about 0.2 flat accuracy one way and about 0.5-0.6 the other, plus the 8 dB difference between total and in-band SNR. Evidence: arXiv metadata and body.
4. Genesys study: "first author and year not shown" → Trudeau, Abdalla, McLernon, Botero, Chowdhury, IEEE PIMRC 2025. Evidence: researchr index via web search.
5. Scholl 2025: "synthetic to OTA" → trained on synthetic signals *and high-quality recordings*; about 90% and about 95% top-3 at high SNR. Evidence: arXiv 2504.05455 abstract and body.
6. Shahriar: "1-100 MHz bands", implicitly I/Q → the frequencies are sampling frequencies in the body, the data are extracted CSV features, and the classifiers are fully connected networks; "can moderately improve" was replaced by the abstract's wording. Evidence: arXiv 2508.06829 body.
7. ICASSP 2023 title: truncated → full title "...Under Unknown Symbol Rates and Noise Conditions", DOI 10.1109/ICASSP49357.2023.10095277. Evidence: web search (IEEE SPS listing).
8. 2026 review: "*Electronics* 15(10):2163" → the Preprints.org version by Thakur and Imtiaz (7 Apr 2026) exists; the journal citation was not found. Evidence: web search.
9. MILCOM 2023: "second training variant; column mapping not verified" → second *network variant* with signal-power normalisation (dissertation Ch. 7); columns are the test datasets; trained-on-2018 rows added; failing classes are 16/64/256QAM. Evidence: arXiv 2308.06886 body; arXiv 2503.19952 Tables 4-5.
10. arXiv 2510.00589: "authors not shown; three quoted phrases; no numbers" → Ali, Li, Zhang. The quotations were not in the text and were replaced. Table IV numbers were added, and the real two-USRP OTA setup described. Evidence: arXiv 2510.00589 body and conclusion.
11. arXiv 2510.23186: "autoencoder-based novelty detection" → embeddings trained on synthetic protocols, validated on real recordings (Henneke, Kurth). Evidence: abstract and body.
12. arXiv 2508.20193: "claims cross-domain transfer in its abstract" → no such claim; it is a label-efficiency study on RML2018.01A. Evidence: abstract.
13. Gap "whether WhiteNet's held-out channels are simulated" → they are a real OTA session recorded on another day; the gap narrows from 40.0 to 8.0 points. Evidence: arXiv 2608.06581 body.
14. Gap "no paper trains on one public dataset and tests on another with shared classes" → Snoap et al. CCNC 2022; Owfi et al. 2025 (few-shot, under attack). Evidence: arXiv 2307.02450, 2511.01172 bodies.
15. Gap "no study of per-frame power normalisation across datasets" → Snoap's total- vs signal-power results. Evidence: arXiv 2308.06886, 2503.19952.
16. Finding-4 relation "no paper treats SNR-definition mismatch" → partial counterpart in Snoap et al. 2022 (8 dB, corrected for); arXiv 2510.00589 labels OTA SNR by the AWGN setting. Evidence: bodies.
17. Gap "no AMC paper measuring cross-receiver accuracy" → de Vrieze et al. 2018 measure hardware and interference mismatch together (not receiver-only). Evidence: arXiv 1809.06176 abstract.

**Still unverified (tag kept)**
- RML22: the 1,260,000 size (conflicts with 420,000 in a citing paper) and the "errors and ad-hoc choices" wording.
- The Data Centric companion paper.
- The UCSD thesis.
- Genesys "12.5% (random chance)".
- GRCon "Detect, Extract, Recognize" and all its numbers (not found by web search).
- OFDM *Sensors* 2026: table number, and the cabled DC-offset finding.
- GRCon 2026 slides.
- Wong et al. MAKE 2024: metadata and captured-data / augmentation claims.
- The short name "DRIFT".
- The Springer wavelet-CNN paper.
- Perenda's 500 kHz quotation.
- The ICASSP 2023 integer-SPS quotation.
- The 2026 review: journal citation and quotations.
- The 2023 multimodal cross-domain paper.
- The Panoradio RadioML 2018 quotation.
- The TechRxiv augmentation preprint (40%).
- *Electronics* 12(1):66.
- Li et al. 2021 (46%, 8%).
- Ali and Zhang, and the ECNU DANN papers.
- The MobiMedia 2025 TTA chapter (not found by web search).
- *Scientific Reports* 2026 (76.09%).
- *Applied Sciences* 16(13):6568.
- Ji, Wang et al.
- IEEE Access 2019 (8793085).
- The 2025 self-supervised nearest-neighbours paper.
- The *Nature Communications* 2025 paper.
- The *Applied Sciences* 2019 STN paper.
- The *EAAI* 2026 and *Signal Processing* 2025 surveys.
- PSRNet and FSOS-AMC venues.
- The AWGN→Rayleigh lead.
- The CFO / symbol-rate / multipath OOD lead.
- Ji et al. as *China Communications*.
- The Wong and Michaels survey.
- "Measure Once, Train Often" (51%, from a search summary).
- AURA content.
- Gros et al. (UMONS), a new lead.

**Removed:** none. No work was shown not to exist or to be withdrawn.
