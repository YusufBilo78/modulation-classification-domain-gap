# Critical and negative results on ML for modulation classification and neighbouring RF tasks

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the project's finding 5 as frame length or symbol count setting the high-SNR QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700 training frames per (class, label) and 1.39% at 5,600, at the same 128 samples. More frames also brought 8× the gradient updates, and the two are not yet separated. The 64- and 32-sample counts were measured at 700 training frames per cell; whether shorter frames would also fall with more data is untested. The notes below are left as written.*

Scope note on method. The first pass had no page access: every finding came from web-search snippets. In the second pass (9–10 December 2026):
- arXiv works were checked with the arXiv metadata service ("abs") and full-text search ("find").
- The CSP Blog and DeepSig's dataset page were read directly.
- Six web searches were spent on works that are not on arXiv.

Claims still tagged [UNVERIFIED] could not be checked against a source. Untagged claims were confirmed against the source named next to them. "Inference" marks the note-writer's own reasoning, not a source's.

## Q1. Who argues that deep-learning AMC results on RadioML are inflated, not comparable or not meaningful?

### Takeaway
The most sustained critique comes from Chad Spooner's CSP Blog (2017–2026). It has two strands.
- **The DeepSig RadioML datasets are flawed.** The SNR labels are not SNRs, the records are very short, the RML2018 class map is wrong, the stated roll-off range was not actually used, and one class (AM-SSB) carries no signal in 10a or 2016.04C.
- **Papers built on those datasets ignore dataset shift.**

Peer-reviewed support comes mainly from Spooner's co-authors at Old Dominion University (Snoap, Popescu, Latshaw). DeepSig's own dataset page now admits "several known errata" without listing them.

### Cited Findings
- **Overall verdict.** Spooner: "the DeepSig datasets are as flawed as the DeepSig papers". His 2023 update reports that DeepSig still hosts the datasets, now labelled "Historical" with "known errata", but does not say what the errors are. — [Update on DeepSig Datasets, CSP Blog, 19 May 2023](https://cyclostationary.blog/2023/05/19/update-on-deepsig-datasets/)
  - DeepSig's current page says the datasets "have several known errata and are NOT currently used within DeepSig products". It "HIGHLY recommend[s]" that researchers build their own datasets in MATLAB or GNU Radio or use real over-the-air data. — [DeepSig datasets page, read 2026-12-09](https://www.deepsig.ai/datasets)
- **SNR labels (RML2016.10b).** Spooner estimated in-band and total SNR from PSDs at SNR label 0:

  | class | in-band SNR (dB) | total SNR (dB) |
  |---|---|---|
  | BPSK | 15 | 7 |
  | PAM4 | 20 | 12 |
  | QAM16 | 24 | 16 |
  | QAM64 | 29 | 21 |

  - "None of the calculated SNRs is close to the SNR parameter of 0." The noise floor "varies from signal type to signal type even for the same SNR parameter".
  - Using the label as the SNR "makes the machine-learning algorithm results look much much better than they really are".
  - Source: [More on DeepSig's RML Datasets, CSP Blog, 17 Aug 2020, Table 1](https://cyclostationary.blog/2020/08/17/more-on-deepsigs-rml-data-sets/)
  - **Relation to project finding 4: direct, independent confirmation, and closer than the first pass knew.**
    - Relative to BPSK, the blog's offsets at label 0 are PAM4 +5, QAM16 +9 and QAM64 +14 dB (in-band). The reader measured +6.6, +9.5 and +15.2 dB against PSK on 10a.
    - The blog measured one label per class from eyeballed PSD rectangles. The reader's addition is the slope across labels, measured on 1,000 frames per cell (inference).
- **SNR labels (RML2016.10a, QAM16).**
  - At label 0, Spooner estimates a total SNR of about 20 dB and an in-band SNR of about 27 dB; 10 and 17 dB if the PSD height is read 10 dB lower.
  - From label 0 to label 10 the SNR rises by about 13 dB, giving an in-band SNR of about 40 dB at label 10.
  - Source: ["Epistemic Bubbles", CSP Blog, 28 Aug 2022](https://cyclostationary.blog/2022/08/28/epistemic-bubbles-comments-on-modulation-recognition-using-signal-enhancement-and-multi-stage-attention-mechanism-by-lin-zeng-and-gong/)
  - **Relation to finding 4.** Thirteen dB over 10 dB of label is about 1.3 dB per dB, for QAM16 between labels 0 and 10. The reader measured 1.87–1.89 dB per dB for PSK between −6 and +4. Class and range differ, so this is not a contradiction yet. Checking QAM16's slope over 0…10 in the reader's own measurement would settle it (inference).
- **Missing class in 10b.** DeepSig lists 10b as "including AM-SSB", but Spooner's extractor "never encountered any signal label containing the string 'SSB'". — [More on DeepSig's RML Datasets](https://cyclostationary.blog/2020/08/17/more-on-deepsigs-rml-data-sets/)
- **Record length.** The RML2016 records (128 samples) are too short for statistical cross-checks: "It is difficult to do any kind of statistical cross-check on this signals." In the RML2018 post, Spooner himself writes that "the preoccupation with very short data records … prevents verification".
  - A 2025 commenter asked whether 1,024 samples are too short to estimate cyclostationary statistics. Spooner pointed him to the "resolution product" post rather than restating it.
  - Sources: [All BPSK Signals, 2020](https://cyclostationary.blog/2020/04/29/all-bpsk-signals/); [DeepSig's 2018 Dataset, CSP Blog, 24 Sep 2020](https://cyclostationary.blog/2020/09/24/deepsigs-2018-data-set-2018-01-osc-0001_1024x2m-h5-tar-gz/)
  - **Relation to project finding 5: consistent.** The reader shows the high-SNR QAM16/QAM64 error floor is set by the symbol count (16/8/4 symbols), which turns "too short" into a measured number of decisions.
- **Channel effects.** In a reply in the comments of the RML2018 post, Spooner writes: "there doesn't seem to have been any significant application of channel effects to any posted DeepSig signals". — [DeepSig's 2018 Dataset, comments](https://cyclostationary.blog/2020/09/24/deepsigs-2018-data-set-2018-01-osc-0001_1024x2m-h5-tar-gz/)
- **RML2018 class map.** The order in DeepSig's `classes.txt` is incorrect. The order of the confusion matrix in the RML2018 paper (O'Shea, Roy, Clancy, [R137]) fits the data better (OOK first; GMSK and OQPSK last). — [DeepSig's 2018 Dataset](https://cyclostationary.blog/2020/09/24/deepsigs-2018-data-set-2018-01-osc-0001_1024x2m-h5-tar-gz/)
- **Roll-off, symbol rate and carrier offset in RML2018.** From the February 2021 update of the RML2018 post: "It does not appear that the roll-off was actually varied as stated in Table I of [R137]."
  - Either the range of roll-offs is much smaller than claimed, or the pulse is not the usual square-root raised cosine.
  - The dataset still has the "one BPSK signal" flaw: the symbol rate and carrier offset "never significantly change".
  - Source: [DeepSig's 2018 Dataset](https://cyclostationary.blog/2020/09/24/deepsigs-2018-data-set-2018-01-osc-0001_1024x2m-h5-tar-gz/)
  - **Relation to project finding 1: mechanism supported.** The reader attributes the RML2018 → generator gap to the spectral envelope (pulse shape and oversampling). If RML2018 holds the rate, offset and roll-off fixed, the envelope is a constant of the training set that a network can absorb as part of every class. A generator with other values then shifts exactly that input dimension (inference, now resting on the blog's measured evidence rather than a snippet).
- **Generalization ignored.** "I think every paper I've analyzed that used one or more of the DeepSig datasets has failed to either mention or to adequately address the generalization (dataset shift) problem." — ["Correcting the Record", CSP Blog, 4 Nov 2022](https://cyclostationary.blog/2022/11/04/correcting-the-record-comments-on-wireless-signal-representation-techniques-for-automatic-modulation-classification-by-x-liu-et-al/)
- **Critiques of specific papers (CSP Blog "Comments on" posts).** Arguments as read in this pass:
  - **O'Shea, Corgan and Clancy, "Convolutional Radio Modulation Recognition Networks" (2017).**
    - The "expert cyclic-moment features" used as the baseline are never defined.
    - The cited reference ("Signal Interception: Performance Advantages of Cyclic-Feature Detectors") is about cycle detection, not modulation classification.
    - The listed moments are mostly redundant or zero for the signals used.
    - So the claim that the network beats expert features has no well-specified baseline.
    - Source: [CSP Blog, 31 Jan 2017](https://cyclostationary.blog/2017/01/31/machine-learning-and-modulation-recognition-comments-on-convolutional-radio-modulation-recognition-networks-by-t-oshea-j-corgan-and-t-clancy/)
  - **Kulin et al. (2018).**
    - Three invertible representations of the same data (I/Q, amplitude/phase, FFT) change accuracy by "up to 29%", in Kulin et al.'s own abstract. Spooner concludes the network does not learn the transforms that would make the representation irrelevant.
    - Kulin et al. also admit they could not replicate O'Shea et al.'s results.
    - Source: ["Can a Machine Learn the Fourier Transform?" Redux, 27 Feb 2018](https://cyclostationary.blog/2018/02/27/can-a-machine-learn-the-fourier-transform-redux-plus-relevant-comments-on-a-machine-learning-paper-by-m-kulin-et-al/)
  - **S. Zhou et al., *EURASIP J. Adv. Signal Process.* (2021).**
    - Total SNR combined with heavy oversampling makes the processing look like low-SNR work when the in-band SNR is high: "the joint use of very high oversampling and total SNR allows the appearance of processing signals at low SNR, without the actual processing of weak signals."
    - The post also notes that O'Shea et al. "never even attempted to compare the performance of a trained neural network with an actual signal-processing algorithm".
    - Source: ["The Signal-Processing Equivalent of Resume-Padding?", 20 Sep 2021](https://cyclostationary.blog/2021/09/20/the-signal-processing-equivalent-of-resume-padding-comments-on-a-robust-modulation-classification-method-using-convolutional-neural-networks-by-s-zhou-et-al/)
  - **Lin, Zeng and Gong (accepted in *IEEE TWC*, 2022).**
    - "Signal enhancement" amounts to filtering out-of-band noise.
    - The DeepSig label is used as if it were the SNR (numbers above).
    - Source: ["Epistemic Bubbles", 28 Aug 2022](https://cyclostationary.blog/2022/08/28/epistemic-bubbles-comments-on-modulation-recognition-using-signal-enhancement-and-multi-stage-attention-mechanism-by-lin-zeng-and-gong/)
  - **X. Liu et al., "Wireless Signal Representation Techniques for AMC" (*IEEE Access*, 2022).**
    - The catalogue of features gets much of the mathematics wrong.
    - It applies cyclic cumulants and spectral correlation to 1,024-sample RML2018 records "with uncertain cycle frequencies". Feature baselines run on such frames are therefore handicapped.
    - Source: ["Correcting the Record", 4 Nov 2022](https://cyclostationary.blog/2022/11/04/correcting-the-record-comments-on-wireless-signal-representation-techniques-for-automatic-modulation-classification-by-x-liu-et-al/)
  - **Correction:** ["Critic and Skeptic Roundup", 2022](https://cyclostationary.blog/2022/09/14/critic-and-skeptic-roundup/) is not an overview of AMC critiques. It recommends critics outside RF (Gary Marcus on AI, Sabine Hossenfelder on physics, and others).
  - Index: [Comments On category](https://cyclostationary.blog/category/comments-on/)
- **A newer critique, made in comments.** In the comments of the July 2024 post (24 July 2024), Spooner discusses an RF-fingerprinting ("RFAL") paper:
  - It contains "claims about the efficacy of ML/DNNs that I've debunked many times". An example is its description of O'Shea et al. as using "a rigorous baseline method that uses higher order moments".
  - "CSP-based techniques are *more* robust to differences in the PDFs of involved random variables than CNNs/DNNs (with I/Q at the input)."
  - Source: [Final Snoap Doctoral-Work Journal Paper, CSP Blog, 17 Jul 2024](https://cyclostationary.blog/2024/07/17/final-snoap-doctoral-work-journal-paper-my-papers-56-on-novel-network-layers-for-modulation-recognition-that-generalizes/comment-page-1/)
- **A critique from outside the blog.** [UNVERIFIED] A UCSD paper on signal-modality classification points out that RadioML is fully simulated, so its noise and channel are synthetic. It also criticises a metric-learning AMC approach as non-robust because it lacks cyclostationary features. — [UCSD WCSNG, TripletModalityClassifier PDF](https://wcsng.ucsd.edu/files/TripletModalityClassifier.pdf) (title, year and venue not identified; not on arXiv)
- **Comparability.** The paper is P. Suman and Y. Qu, "A Lightweight Deep Learning Model for Automatic Modulation Classification using Dual Path Deep Residual Shrinkage Network", arXiv 2507.04586 (7 Jul 2025), published in *AI* (MDPI) 6(8):195, 2025. It reports 61.20% on RML2016.10a with about 27k parameters.
  - [UNVERIFIED] The comparability admission is not in the arXiv v1 text: direct comparison with SOTA is limited by "inconsistencies in training conditions, preprocessing steps, and experimental setups", and initialisation and batch order can influence results. It was seen only in a snippet of the MDPI version.
  - Sources: [arXiv 2507.04586](https://arxiv.org/abs/2507.04586); [MDPI](https://www.mdpi.com/2673-2688/6/8/195)
- **Radar intrapulse modulation.** "Most existing studies rely on private or internally generated data with limited transparency, making fair comparisons and reproducibility difficult." — [AIMC-Spec, Cocks, Dreo, Ng, Dayoub, arXiv 2601.08265 (v1 13 Jan 2026, v2 12 Mar 2026); first version in *IEEE Access*, DOI 10.1109/ACCESS.2025.3645091](https://arxiv.org/abs/2601.08265)

### Inferences
- I found no 2024–2026 peer-reviewed paper that audits RadioML labels the way the blog did. The reader's SNR measurement on 10a (finding 4) would be one of few quantitative, citable audits, and it now has an independent blog measurement on 10b to agree with (inference).
- Critique of the SNR label also undermines every "accuracy versus SNR" curve in the literature, because classes are compared at one label as if they had one SNR (inference, supported by the blog's tables and project finding 4).

### Gaps
- No published technical response from DeepSig. The errata on its dataset page are not enumerated.
- I found no 2024–2026 "Comments on" post about a third-party AMC paper. The 2026 post "Watch Out!" concerns a covert-DSSS paper (see Additions).

## Q2. Is there evidence of shortcut learning in RF ML: models keying on channel, receiver, day, power, bandwidth or generator artifacts?

### Takeaway
I found no AMC paper that uses the words "shortcut learning". The evidence takes other forms:
- Raw-I/Q networks collapse when generator parameters shift (Snoap, Popescu, Spooner).
- RadioML-trained networks score near chance on an independent generator (Snoap et al., CCNC 2022).
- RF-fingerprinting networks learn the channel, the day, the receiver, the power-cycle and warm-up state, and the capture session along with the transmitter (WiSig; DRIFT; Alhazbi et al. 2023; Elmaghbub et al. 2023; Han 2026; Cao et al. 2025).

That amounts to shortcut learning without the name.

### Cited Findings
- **Dataset shift between two generators (CSPB.ML.2018 → CSPB.ML.2022).** From Table VI of Snoap, Latshaw, Popescu, Spooner, MILCOM 2022 (arXiv 2211.00232); each pair is accuracy on 2018 / on 2022 after training on 2018:
  - I/Q-trained CNN: 85.8% / 41.6%.
  - I/Q-trained capsule network: 97.5% / 23.7%.
  - Capsule network trained on cyclic cumulants: 92.3% / 93.1%.
  - CC-trained CNN: 91.4% / 92.4%.
  - In-band SNR range: [0, 12] dB in CSPB.ML.2018, [1, 18] dB in CSPB.ML.2022 (Table V).
  - **Correction of attribution:** the "82.0% on both" figure is not in that paper. It is the CSP baseline in Snoap's dissertation (arXiv 2503.19952): a conventional cyclic-cumulant classifier with no training, using all 32,768 samples per signal, scoring 82.0% on both datasets.
  - The dissertation also reports the reverse direction: an I/Q capsule network trained on 2022 scores 26.2% on 2018.
  - What changed between the datasets is the probability distribution of the carrier-frequency offset ([Shifted Dataset post, CSP Blog, 2022](https://cyclostationary.blog/2022/01/23/shifted-dataset-for-the-machine-learning-challenge-how-well-does-a-modulation-recognition-dnn-generalize-100th-csp-blog-post/)).
  - Sources: [arXiv 2211.00232](https://arxiv.org/abs/2211.00232); [*Sensors* 23(12):5735, 2023, Snoap, Popescu, Latshaw, Spooner](https://www.mdpi.com/1424-8220/23/12/5735); [arXiv 2503.19952](https://arxiv.org/abs/2503.19952)
  - **Relation to project finding 1: confirms and extends.** A raw-I/Q network fails under a generator change, and an input that is invariant to the nuisance parameters fixes it. The reader's analogue is spectral whitening (0.805 → 0.989).
    - Their drop (to 24–42%) is much larger than the reader's (to 0.805).
    - Their invariant input is a CSP feature; the reader's is a whitened spectrum. Whitening is a cheaper, I/Q-domain cousin of their fix (inference).
- **Stated mechanism.** I/Q data are "affected by the propagation channel or other effects with underlying random variables whose probability distributions widely vary in practice" (arXiv 2211.00232).
  - The dissertation adds that "the CFO shift in the testing dataset relative to the training dataset resulted in significant degradation of the classification performance". A network whose in-domain score is high but cross-domain score is low "was vulnerable to shifts in the signal parameter distributions".
  - **Correction:** the first pass quoted "have difficulty maintaining classification performance when the underlying modulation parameters shift". That wording was not found; the verified wording is above.
  - Source: Snoap, *Deep-Learning-Based Classification of Digitally Modulated Signals*, PhD dissertation, Old Dominion University, 2023; arXiv 2503.19952, 25 Mar 2025.
- **The same group's raw-I/Q paper (RadioML → CSP Blog data).** Snoap, Popescu, Spooner, "On Deep Learning Classification of Digitally Modulated Signals Using Raw I/Q Data", **IEEE CCNC 2022** (arXiv 2307.02450, posted 5 Jul 2023).
  - DataSet1 is DeepSig's RadioML 2018.01A. DataSet2 "was independently generated and is available on the CSP Blog".
  - Trained on RadioML 2018, a ResNet and a CNN score "essentially flat around 0.2 for all SNR values" on DataSet2. The confusion matrices show the networks cannot classify any of their trained modulation types.
  - The two datasets define SNR differently: total SNR for RadioML, in-band SNR for the CSP data, about 8 dB apart.
  - Source: [arXiv 2307.02450](https://arxiv.org/abs/2307.02450)
  - **Relation to finding 1: confirms on the reader's own source dataset.** RadioML 2018 does not transfer to an independent generator, and here the drop is to near chance rather than to 0.805.
- **RF fingerprinting and the channel.** Al-Shawabka et al., "Exposing the Fingerprint: Dissecting the Impact of the Wireless Channel on Radio Fingerprinting", IEEE INFOCOM 2020, pp. 646–655 (Northeastern University; experiments include a 10-radio setup in an anechoic chamber). — [GENESYS PDF](https://genesys-lab.org/papers/AlShawabka2020Exposing.pdf); [Crossref DOI 10.1109/INFOCOM41043.2020.9155259](https://api.crossref.org/works/10.1109%2FINFOCOM41043.2020.9155259)
  - [UNVERIFIED] The dataset is 7 TB from 20 devices with identical RF circuitry, captured in an anechoic chamber, a real testbed and over cable. No accuracy numbers have been seen.
- **Day of capture.** "A neural network trained with RF signals from Day 1 derives much lower accuracy if it is tested with RF signals from Day 2." The source is NSF PAR 10402432, identified as a 2022 IEEE CNS paper by Li et al. (University of Nebraska–Lincoln group), from the web-search summary of its full text. — [NSF PAR 10402432](https://par.nsf.gov/servlets/purl/10402432); [author copy](https://cse.unl.edu/~nghose/pubs/conf/papers/LI_CNS22.pdf)
- **Receiver artifacts.** DRIFT (Pan, Wang, Huo, Cheng, Xu; arXiv 2510.09405, v1 Oct 2025, v2 May 2026) states that "RF signals inherently entangle transmitter-specific characteristics with receiver-dependent distortions, leading models to capture receiver-related patterns". — [arXiv 2510.09405](https://arxiv.org/abs/2510.09405)
- **Raw-signal training entangles fingerprints with environment (new in this pass).**
  - Under domain shift, DL fingerprinting models show "a consistent misclassification behavior … where a device is frequently misclassified as another specific one". Attackers can exploit this as a backdoor.
  - "Training DL models on raw received signals causes the models to entangle RF fingerprints with environmental and signal-pattern features."
  - Source: [Cao, Adhikari, Zhao, Wu, Pan, "An Adversarial-Driven Experimental Study on Deep Learning for RF Fingerprinting", IEEE MILCOM 2025, arXiv 2507.14109](https://arxiv.org/abs/2507.14109)
- **General background.**
  - The shortcut-learning framing comes from [Geirhos et al., "Shortcut Learning in Deep Neural Networks", arXiv 2004.07780, 2020](https://arxiv.org/abs/2004.07780).
  - It is surveyed in [Steinmann et al., "Navigating Shortcuts, Spurious Correlations, and Confounders", arXiv 2412.05152, Dec 2024](https://arxiv.org/abs/2412.05152).
  - Its closest signal-domain example is not RF. In audio deepfake detection, the length of leading silence correlates with the label, and removing the silence degrades performance "by up to a factor of five" — [Müller et al., BMVC 2023, arXiv 2310.19381](https://arxiv.org/abs/2310.19381).

### Inferences
- **Project finding 9 is an instance of the problem in Q2, not just a ceiling.** Some WBFM frames in 10a are bare carriers, indistinguishable from AM-DSB frames recorded during silence. In those frames the label is not recoverable, so the error is irreducible.
  - The blog independently describes 10a's WBFM as "little more than a sine-wave in noise" and AM-DSB as "essentially a sine wave".
  - The audio-silence shortcut above is a close structural analogue: the source content (silence) shapes the waveform independently of the label (inference).
- **Project finding 3 (unseen classes land in their own family) supports the opposite reading.** The networks do encode modulation structure, not only artifacts; shortcut and structure coexist (inference).
  - Cao et al.'s "misclassified as another specific one" under shift is the fingerprinting counterpart of a structured sink (inference).
- No AMC paper was found that tests, by intervention, whether a network keys on power, bandwidth or oversampling. The reader's attribution of the gap to the spectral envelope is such a test (inference: under-explored).

### Gaps
- No RF paper found that uses shortcut-learning tools (counterfactual inputs, group-robustness metrics, attribution) specifically for AMC.
- The Al-Shawabka accuracy numbers (same-day vs cross-day, cable vs wireless) could not be read.

## Q3. What did RF fingerprinting find about train-one-day / test-another-day and cross-receiver generalization, and what transfers to AMC?

### Takeaway
RF fingerprinting accepted that the day and the receiver are nuisance domains and built datasets that vary them on purpose (WiSig and others). The fixes it reached for:
- training on more days or receivers
- explicit equalization using known preambles
- adversarial and disentanglement domain adaptation (DRIFT, 2025)
- methods that need no target-receiver data (information bottleneck, TIFS 2026)

Equalization helps but leaves a residual cross-day drop. Unseen-receiver accuracy remains far below same-receiver accuracy. Newer work finds causes other than the channel: power cycling, warm-up, temperature and the capture session (Additions).

### Cited Findings
- **WiSig dataset.** Hanna, Karunaratne, Cabric (UCLA), arXiv 2112.15363 (v1 31 Dec 2021, v2 12 Jan 2022); *IEEE Access* 2022 (venue from the IEEE Xplore author-version URL).
  - About 10 million packets (9.97 million identification signals) from 174 off-the-shelf WiFi transmitters and 41 USRP receivers, over 4 captures spanning a month.
  - Subsets: ManySig, ManyTx, ManyRx and SingleDay. ManySig is 6 transmitters × 12 receivers × 4 days, 1,000 signals per pair per day.
  - Source: [arXiv 2112.15363](https://arxiv.org/abs/2112.15363)
- **WiSig cross-day protocol.** ManySig, one receiver, train on days 1–3, test on day 4.
  - Same-day accuracy exceeds 99%, but training and test data there come "in the same 0.5s capture".
  - Adding training days improves cross-day accuracy. Equalization with the WiFi preambles reduces the degradation.
  - "However, there is still a small drop in accuracy for different days even with equalization, which might be because some aspects of the Tx fingerprint or Rx fingerprint may vary slightly over time."
  - (Wording corrected from the first pass.)
  - Source: [arXiv 2112.15363](https://arxiv.org/abs/2112.15363)
- [UNVERIFIED] **Zero-forcing equalized ManySig.** A follow-up built ManySig-ZF with the same transmitters, receivers and days. — [KAN-ResNet-Enhanced RF Fingerprint Identification with Zero-Forcing Equalization, PMC11991494, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11991494/)
- **DRIFT (2025).** Channel equalization, then disentanglement of transmitter and receiver features with a gradient-reversal layer.
  - The main experiment is cross-receiver on ManySig, Day 1 only, against ERM, DANN, RIEI and Zhou et al.
  - Accuracy on unseen receivers: 68.66% with two training receivers (5.01 points above the second-best method), 71.28% with four, 77.61–80.82% with five.
  - With one two-receiver set DRIFT is only second-best (69.73%, 2.18 points below the best).
  - Its Table II reports cross-day results per receiver combination.
  - **Correction:** the first pass described the main result as cross-day.
  - Source: [arXiv 2510.09405](https://arxiv.org/abs/2510.09405)
- **TIFS 2026 critique of the field's assumptions.** "Information Bottleneck-Driven Cross-Receiver RF Fingerprinting for Physical-Layer Security", *IEEE TIFS*, September 2026 issue. [UNVERIFIED] The author list was seen only as "Yu Wang" in a search summary.
  - Existing domain adaptation and generalization methods "typically assume access to target-receiver data or receiver labels, which are often difficult or expensive to obtain".
  - The paper drops the domain-invariance assumption, which it argues can over-align. It reports gains in cross-receiver and joint cross-receiver-and-day settings on WiSig and LoRa.
  - Source: [IEEE SPS listing](https://signalprocessingsociety.org/publications-resources/ieee-transactions-information-forensics-and-security/2026/09/information-bottleneck-driven-cross-receiver-rf-fingerprinting-physical-layer-security)
- **Cross-receiver open-set (2026).** CRODA-ST (Yao et al., arXiv 2607.02567, v1 30 Jun – v4 14 Jul 2026), single-source single-target cross-receiver open-set fingerprinting on WiSig ManyTx.
  - Cross-day evaluation "produces measurable but bounded degradation".
  - In the 4/4 few-shot setting, cross-day known-class accuracy is 0.8125 against 0.8153 on the same day. The authors conclude that "temporal shift is not eliminated".
  - **Correction:** the quotation "do not establish universal cross-receiver robustness" was not found in v4.
  - Source: [arXiv 2607.02567](https://arxiv.org/abs/2607.02567)
- **Day-to-day adaptation.** Adversarial domain adaptation lets a Day-1 network be tuned with a small amount of labelled Day-2 data (Li et al., IEEE CNS 2022, NSF PAR 10402432).
  - [UNVERIFIED] The authors' slides, as summarised by a web search, give the testbed (10 HackRF transmitters, 1 receiver, 2 days) and these accuracies: about 26% for train-Day-1/test-Day-2 with no Day-2 data; with 800 labelled Day-2 traces, about 65% with adversarial adaptation against about 55% with fine-tuning.
  - Source: [NSF PAR 10402432](https://par.nsf.gov/servlets/purl/10402432)
- **Related.**
  - Cao et al., MILCOM 2025 (arXiv 2507.14109): see Q2.
  - [Zhang, Ardizzon, Piana, Shen, Tomasin, "Physical Layer-Based Device Fingerprinting for Wireless Security: From Theory to Practice", *IEEE TIFS* 2025, arXiv 2506.09807](https://arxiv.org/abs/2506.09807), a survey (abstract read only).

### Inferences
- **What transfers to AMC (inference):**
  - **Nuisance-varied datasets.** Fingerprinting's key move was a dataset in which day, receiver and channel vary by design, with a protocol that holds one out. AMC lacks a public equivalent with real captures. The reader's held-out generator is the synthetic version of this.
  - **Equalization ↔ whitening.** Preamble equalization removes the channel's spectral shaping before the network sees the signal. Spectral whitening (project finding 1) is the blind analogue for AMC, which has no known preamble.
  - **Residual drops.** WiSig's small drop that remains after equalization parallels the reader's 0.989 rather than 1.0.
  - **Reversed sign of what is signal.** In fingerprinting the transmitter hardware is the signal and the channel is the nuisance; in AMC the hardware is a nuisance too, so a whitening step that helps AMC would destroy fingerprints.
    - Spooner makes the same distinction (July 2024 comments): fingerprint differences are "tiny", and small hardware imperfections "will be averaged away in the computation of cyclic cumulants".
    - Oligeri et al. (2026, Additions) show the converse: the modulation is a nuisance for fingerprinting.
- The TIFS 2026 critique (no target data available) matches the realistic AMC case of no labelled target-domain data. That argues for domain-generalization methods (whitening, augmentation) over adaptation methods such as DANN, which bears on the reader's open `dann.py` item (inference).

### Gaps
- The numerical cross-day drops in WiSig's Fig. 11 were not readable as text.

## Q4. Do simple baselines (cumulants plus a small classifier, a small CNN, likelihood tests) match or beat complex architectures when evaluated fairly or under shift?

### Takeaway
Yes, in the places I could confirm.
- **Under generator shift (Snoap et al.).** A cyclic-cumulant input keeps 92–93% across datasets while raw-I/Q networks fall to 24–42%. A training-free CSP classifier holds 82% on both.
- **On RML2016.10a under careful statistics (FuseAMC, 2026).** A cumulant + SVM baseline is marginally above the fused CNN + cumulant model at high SNR (≥ 6 dB). The CNN's advantage is confined to low SNR (≤ 0 dB).

### Cited Findings
- **Snoap et al.** Cyclic-cumulant capsule network 92.3% / 93.1% on CSPB.ML.2018 / 2022, against I/Q CNN 85.8% / 41.6% (MILCOM 2022, Table VI); CSP baseline 82.0% / 82.0% (dissertation). — [arXiv 2211.00232](https://arxiv.org/abs/2211.00232); [arXiv 2503.19952](https://arxiv.org/abs/2503.19952)
- **FuseAMC (2026).** Yin, Wen, Zhang, Wang, Xu, Jiang, Gong, "Deep Meets Classical: A CPU-Efficient Decision-Fusion Model for Automatic Modulation Classification", arXiv 2611.05937 (v1 4 Nov 2026), accepted at AIAHPC 2026.
  - **Components.** A logistic-regression meta-combiner over the concatenated posteriors of an approximately 198k-parameter residual CNN and a gradient-boosted-tree (GBT) cumulant classifier, fit on a validation split disjoint from test.
  - **Resolved:** the fusion stream is the GBT. "Cumulant+SVM" is a separate baseline, the strongest cumulant baseline overall.
  - **Bins:** low SNR is label ≤ 0 dB; high SNR is label ≥ 6 dB.
  - **Motivating observation.** At low SNR the CNN reaches 33.6% against 24.1% for the best cumulant baseline. At high SNR the order reverses: 84.3% against 76.2%.
  - **Fusion results.** FuseAMC reaches 33.7% at low SNR and 83.5% at high SNR, "0.8 points below the best classical model". The SVM cumulant baseline is 84.3% at high SNR, "so fusion matches, rather than strictly beats, the best classical model there".
  - **Overall.** FuseAMC reaches 55.8%: +5.1 points over the SVM baseline and +3.2 over the CNN alone, with CI lower bounds of 5.0 and 3.1. This is on a reduced split of about 22k training and 44k test frames.
  - **Fusion rules.** Every soft fusion rule lands within 0.4 points overall; the learned combiner is only 0.2 points above plain averaging. SNR-dependent hard switching is worse (0.551 with an oracle SNR threshold).
  - **Test-time shift (Table V).** A sample-rate offset, 2-tap fading, extra noise or a residual carrier offset lowers fused accuracy by 0.08–0.24, carrier offset most of all. "Fusion tracks the two streams down under every shift rather than repairing it." Under fading a fixed posterior average (0.505) is more robust than the learned combiner (0.470).
  - **Intrinsic confusion pairs.** The authors name QAM16/QAM64 and WBFM/AM-DSB, the latter "hard to separate during low-modulation segments".
  - Source: [arXiv 2611.05937](https://arxiv.org/abs/2611.05937)
  - **Relation to project findings 6, 8 and 9: directly relevant.**
    - It fuses a network and a classical detector, which is exactly the "detector with different inputs" that is the reader's next step after finding 8.
    - Its WBFM/AM-DSB remark matches finding 9.
    - Its small spread between fusion rules matches the reader's small vote gain.
    - It does not measure the error correlation between streams. The reader's Kam–Zhu–Gray / Chair–Varshney analysis would add that (inference).

### Inferences
- **An under-tested comparison:** a cumulant baseline under a generator shift, on RadioML. The reader has `baseline_results.npz` (cumulants + SVM) and a cross-domain protocol. Running the baseline cross-domain would test directly whether it is more shift-robust, as Snoap et al. predict.
  - Caveat from Spooner: on 128-sample frames, cumulant estimates are poor, so the prediction is weaker on 2016 than on CSPB data with 32,768 samples (inference).

### Gaps
- I found no 2023–2026 paper comparing a likelihood-ratio test (ALRT/HLRT) against DL under shift.

## Q5. Are reported accuracy differences between architectures within seed-to-seed noise?

### Takeaway
I found no AMC study that quantifies seed variance across standard architectures; the reader's finding 6 already partly fills that gap. The best methodological model found is FuseAMC (2026): five seeds, paired-bootstrap confidence intervals, and a gain counted only if the interval's lower bound is above zero.

A 2025 replication of published models on RML2016.10a, under one protocol and one machine, finds them plateauing near 90% at high SNR, with parameter count a poor predictor of accuracy.

### Cited Findings
- **FuseAMC protocol.**
  - Mean ± s.d. over 5 reporting seeds, and paired-bootstrap 95% CIs of the accuracy difference across seeds. A gain is "established only when the CI lower bound is greater than zero"; the win criteria were pre-committed.
  - The cumulant classifiers each get a 12-trial random search on a tuning seed disjoint from the reporting seeds.
  - The split is drawn once with a fixed seed, so the test set is identical across methods and seeds.
  - Code, fixed splits and per-seed logs "are available at" a GitHub repository "and will be made public upon publication".
  - Source: [arXiv 2611.05937](https://arxiv.org/abs/2611.05937)
- **Replication on RML2016.10a (2025).** Jafarigol, Alaghband, Gilanpour, Hosseinipoor, Mirmozafari, "AI/ML-Based Automatic Modulation Recognition: Recent Trends and Future Possibilities", arXiv 2502.05315 (v1 7 Feb 2025, v2 18 Feb 2025).
  - Published models were re-implemented on one dataset and one hardware setup with one accuracy definition.
  - Parameter count does not order accuracy as expected. MCLDNN, for example, does well with moderate size.
  - The models "fail to achieve 100% accuracy even with clean data", with "the plateau observed around 90%".
  - Per-class accuracies are pooled over all SNRs. QPSK scores 0.89–0.99 for every model while GFSK scores 0.00–0.42.
  - Source: [arXiv 2502.05315](https://arxiv.org/abs/2502.05315)
- [UNVERIFIED] **MDPI *AI* 2025 admission:** initialisation and batch-order randomness can influence results, and direct comparison with SOTA is limited by inconsistent setups (snippet of the MDPI version only; not in arXiv 2507.04586 v1).
- **Outside RF (computational pathology), for the methodology only.** Moutselos and Maglogiannis, arXiv 2608.30835 (31 Aug 2026).
  - An effect of about +0.02 in pooled F1 appears significant under test-set uncertainty alone, but "seed-to-seed variance on that same metric is 0.0133 — two-thirds of the effect".
  - The 0.0133 is the difference between two seeds' clean false-positive rates (4.15% and 2.82%), not a standard deviation over many seeds. (Corrected.)
  - Their rule, "which we state as our own heuristic": "a difference that excludes zero under a bootstrap but is smaller than roughly twice the seed-to-seed standard deviation should not be reported as a finding". The factor of two "is not calibrated".
  - Source: [arXiv 2608.30835](https://arxiv.org/abs/2608.30835)

### Inferences
- **Project finding 6 is a citable instance of this result for AMC.** The top four architectures fall within 1.25 points under one protocol with 3 seeds. Under the "2× seed s.d." heuristic their ranking may not be claimable.
  - Jafarigol et al.'s plateau near 90% matches the reader's plateau near 91% above 10 dB.
  - Their pooled QPSK accuracy of 0.89–0.99 for every model is what a low-SNR sink into QPSK would produce, so pooled per-class tables can hide a sink. The reader's per-SNR matrices could test this (inference).
- Finding 7 (official code 62.56 ± 0.11 against a single-run paper number of 63.24) shows how single-run reporting inflates headline numbers. Kulin et al.'s admitted failure to replicate O'Shea et al. is an early example of the same thing (inference).

### Gaps
- I found no AMC-specific reproducibility study of the kind common in other ML fields beyond Jafarigol et al. That study reports single runs, with no seed variance seen.

## Q6. What methodology do the critics recommend?

### Takeaway
The recommendations converge on five points:
- train on one independently generated or captured dataset and test on another (dataset-shift testing)
- validate the dataset itself: measure the SNR, check the labels and parameters
- use invariant features, or layers that compute them
- report multiple seeds with confidence intervals
- test on unseen channels, devices and sessions, including over the air

### Cited Findings
- **CSP Blog: validate before use.** Spooner observes that ML papers on the RML data "do not ever contain any side analysis or validation of the RML datasets".
  - He hosts CSPB.ML.2018 and CSPB.ML.2022 (now R2 versions), an unlabeled generalization test set (CSPB.ML.2023G1) and a noise-free version (CSPB.ML.2018R2.NF) for shift testing (Additions).
  - Sources: [More on DeepSig's RML Datasets](https://cyclostationary.blog/2020/08/17/more-on-deepsigs-rml-data-sets/); [arXiv 2307.02450](https://arxiv.org/abs/2307.02450)
- **Snoap / Popescu / Spooner: invariant features or layers.** Use features or network layers that are invariant to nuisance parameters, such as cyclic cumulants or CSP-inspired layers, rather than raw I/Q.
  - The final journal paper of Snoap's doctoral work is in *IEEE Transactions on Broadcasting* (2024, "My Papers [56]" on the blog).
  - Spooner defines generalization there as performance that "is not sensitive to smallish changes in the probability density functions of key underlying modulation-related random variables".
  - Sources: [arXiv 2503.19952](https://arxiv.org/abs/2503.19952); [arXiv 2308.06886 (MILCOM 2023)](https://arxiv.org/abs/2308.06886); [CSP Blog, 17 Jul 2024](https://cyclostationary.blog/2024/07/17/final-snoap-doctoral-work-journal-paper-my-papers-56-on-novel-network-layers-for-modulation-recognition-that-generalizes/)
- **Survey guidance (2026).** Huang, Zhang, Qin, Zhou, Zhang, Meng, Masouros, "AI Empowered Communication and Radar Modulation Recognition: A Survey", arXiv 2607.23014 (25 Jul 2026), *IEEE Internet of Things Journal* 2026. Confirmed in arXiv v1:
  - "the majority of reported results are still obtained using simulated datasets", and public large-scale real-world signal datasets "remain extremely limited".
  - A fair comparison of model-based and DL approaches "would require unified implementations, feature extraction pipelines, and benchmark settings, which are often unavailable in the literature".
  - Systems should be evaluated for robustness, reliability, latency and deployment cost, not accuracy alone.
  - [UNVERIFIED] Not found in arXiv v1, so possibly only in the UCL Discovery version: testing on unseen channels, devices, locations or recording sessions with over-the-air tests, and "simulation benchmarks do not remove the sim-to-real gap".
  - Sources: [arXiv 2607.23014](https://arxiv.org/abs/2607.23014); [UCL Discovery PDF](https://discovery.ucl.ac.uk/id/eprint/10230584/1/AI_Empowered_Communication_and_Radar_Modulation_Recognition_A_Survey.pdf)
- **Sim-to-real (2026).** CorteXforge (Joly, Cardoso, Gorce; arXiv 2610.26999, 19 Oct 2026).
  - A CNN at 61.4% on RadioML2018 scores "only 23.2%" on the over-the-air set ModForge, "despite both datasets containing the same modulation classes and identical IQ representations".
  - On ModForge, accuracy "shows no clear" trend with estimated SNR, "so additive noise alone cannot explain the observed degradation".
  - Synthetic pretraining remains beneficial for fine-tuning on OTA data.
  - Source: [arXiv 2610.26999](https://arxiv.org/abs/2610.26999)
- **Measured channels.** Trudeau, Chun, Nguyen, Chowdhury (UT Austin, MIT Lincoln Laboratory), "Measure Once, Train Often: Scaling Waveform Classifiers with Channel-Augmented Data" (WiOpt).
  - At a site, only an OFDM sounding waveform is recorded to estimate channel impulse responses. Training data are made offline by convolving clean synthetic signals with the measured responses.
  - [UNVERIFIED] The claim that this recovers "up to 51%" of the synthetic-to-real loss, and the year, were not seen in this pass.
  - Source: [GENESYS PDF](https://genesys-lab.org/papers/CMAT_WiOpt.pdf)
- **Real links.** "The large majority of reported AMC results … are obtained on synthetic datasets or on cabled/simulated channels that do not expose the model to free-space path loss, hardware gain limitations, or the antenna pointing error." The authors credit O'Shea et al. with first showing that simulation-trained models degrade over the air.
  - The authors also state that their sequential fine-tuning "confounds cumulative link adaptation with antenna alignment".
  - Source: [Safak et al., "Sub-6 GHz Over-the-Air AMC via Curriculum Fine-Tuned CNN-Transformers", IDAP 2026, arXiv 2609.07726](https://arxiv.org/abs/2609.07726)
- **Statistics.** Multi-seed reporting with paired-bootstrap confidence intervals, and splits disjoint for meta-learners. — [FuseAMC, arXiv 2611.05937](https://arxiv.org/abs/2611.05937)
- **Fingerprinting.** Datasets that vary day and receiver by design; protocols that hold out days or receivers; equalization before learning. — [WiSig](https://arxiv.org/abs/2112.15363); [Al-Shawabka et al., INFOCOM 2020](https://genesys-lab.org/papers/AlShawabka2020Exposing.pdf)
- **Domain generalization with embeddings.** Henneke and Kurth learn discriminative embeddings from synthetic wireless protocols only. They report that the embeddings discriminate previously unseen real-world signals. — [arXiv 2510.23186, 27 Oct 2025](https://arxiv.org/abs/2510.23186)

### Inferences
- **The reader already follows most of these recommendations:**
  - an independent generator as the test domain (shift testing)
  - SNR measured in the file (dataset validation)
  - 3–14 seeds with convergence checks
  - official code rerun
- **What it lacks, and what all critics name:** real captured data, which matches the reader's own acknowledged weakness (inference).
- **The critics' own shift benchmarks have no channel.** Spooner confirms that all CSPB.ML datasets "are free from channel effects": an impulsive channel with additive white Gaussian noise. Their 2018 → 2022 shift is a parameter (CFO) shift, as is the reader's generator shift (inference).

### Gaps
- No critic paper found that prescribes a full, written protocol (a checklist) for AMC evaluation.

## Unconfirmed leads
- **Resolved in this pass.**
  - WiSig authors (Hanna, Karunaratne, Cabric).
  - Venue of arXiv 2307.02450 (IEEE CCNC **2022**, not 2023).
  - Venue of the 2024 Snoap journal paper (*IEEE Transactions on Broadcasting*).
  - Identity of NSF PAR 10402432 (Li et al., IEEE CNS 2022).
  - Title of the TIFS 2026 paper.
  - Both surveys (arXiv 2502.05315; arXiv 2607.23014).
- [UNVERIFIED] **Still open.**
  - Title, year and venue of the UCSD TripletModalityClassifier paper.
  - The 7 TB / 20-device details of Al-Shawabka et al.
  - The GENESYS "up to 51%".
  - The TIFS 2026 author list.
- **Areas not searched:**
  - negative-results workshops (e.g. "I Can't Believe It's Not Better")
  - RadioML label-noise studies
  - spectrum sensing failures under shift
- Radar is covered only by AIMC-Spec.

## Open problems and under-explored questions
1. **Generalization across independently generated datasets is the central unsolved problem.** Most RadioML papers do not address it.
   - Who says so: Spooner (["Correcting the Record", 2022](https://cyclostationary.blog/2022/11/04/correcting-the-record-comments-on-wireless-signal-representation-techniques-for-automatic-modulation-classification-by-x-liu-et-al/)); Snoap et al. ([arXiv 2503.19952](https://arxiv.org/abs/2503.19952)).
   - Spooner's Generalized Challenge (train on CSPB.ML.2018, classify CSPB.ML.2022) is unmet: "no one has submitted modulation-type labels … that are anywhere near correct" (July 2024). The two scored submissions reached about 0.125 (2023), which is chance for 8 classes, and 0.37 (2024).
2. **Receiver and day shift in fingerprinting is not solved.**
   - A residual drop remains after equalization (WiSig).
   - Unseen-receiver accuracy stays at 69–81% (DRIFT).
   - "Temporal shift is not eliminated" (arXiv 2607.02567).
   - Methods assume target-receiver data that is rarely available (TIFS 2026).
   - Non-channel causes include power cycling, warm-up, temperature and capture session (Additions).
3. **The sim-to-real gap persists for AMC even with matched classes and representations.**
   - Who says so: [CorteXforge, arXiv 2610.26999](https://arxiv.org/abs/2610.26999); [arXiv 2607.23014](https://arxiv.org/abs/2607.23014); [arXiv 2609.07726](https://arxiv.org/abs/2609.07726).
4. **Fair comparison is hampered by inconsistent training setups and seed randomness.**
   - Who says so: [arXiv 2607.23014](https://arxiv.org/abs/2607.23014) (unified implementations "often unavailable"); for radar, [AIMC-Spec](https://arxiv.org/abs/2601.08265); [UNVERIFIED] MDPI *AI* 2025.
5. **No AMC study quantifies seed variance across architectures.** Inference, from absence in searches. Jafarigol et al. (2025) replicate under one protocol but with single runs.
6. **No AMC study tests shortcut hypotheses by intervention** (power, bandwidth, pulse shape, generator artifacts) with shortcut-learning tools. Inference.
7. **Accuracy-vs-SNR curves on RadioML compare classes at mislabelled, class-dependent SNRs.** Inference, from the blog's 10a/10b tables and project finding 4.
8. **Confidence and fusion under shift.** Fusion "tracks the two streams down under every shift rather than repairing it" (FuseAMC). AMC confidence estimates "often become unreliable" under channel shift (PhyCal, arXiv 2611.40779). Whether fusion rules estimated on the source still hold on a target is open (inference).
9. **Shift benchmarks without propagation channels.** All CSPB.ML sets are channel-free (Spooner, comments on the CSPB.ML.2023G1 post). Spooner cites the size of the multipath parameter space as a reason he has not made one with multipath.

## Research ideas this suggests
1. **Cumulant baseline under shift (tests Q4 on the reader's own protocol).**
   - First experiment: train the existing cumulants + SVM (`baseline_results.npz` pipeline) on RML2016 / RML2018 for the 5 shared classes, and test on the independent generator.
   - Compare its in/cross gap with ICRNNA's (0.948 / 0.920 on 2016; 0.805 cross on 2018).
   - Cost: CPU minutes. Prediction from Snoap et al.: a smaller gap. Spooner's caveat: cumulants from 128 samples are noisy, so 2018 (1,024 samples) is the fairer first test.
2. **Fusion of decorrelated detectors under shift (extends FuseAMC with decision-fusion tools).**
   - First experiment: fuse ICRNNA and the cumulant classifier as two local detectors.
   - Measure their error correlation in-domain and cross-domain.
   - Compare Chair–Varshney, Kam–Zhu–Gray, a FuseAMC-style logistic combiner and a fixed average. FuseAMC found the fixed average more robust under fading.
   - Does decorrelation, and hence fusion gain, grow under shift? Do source-estimated fusion weights stay valid? PhyCal suggests they do not without recalibration.
   - One GPU, existing checkpoints.
3. **Shortcut audit by intervention.**
   - First experiment: on the trained 2018 ICRNNA, change one nuisance at a time on test frames and record the accuracy change per factor: input power scaling, pulse-shape roll-off, oversampling factor (resample) and a frequency offset.
   - FuseAMC (Table V) found carrier offset the most damaging test-time shift on 10a, and Snoap found the power normalisation choice matters (dissertation). Both are cheap candidates.
   - This is an "ablation of nuisances" map, the AMC analogue of fingerprinting's day, receiver and power-cycle hold-outs. One GPU, inference only.
4. **Seed-noise threshold for architecture claims (Q5).**
   - First experiment: extend the five-architecture comparison from 3 to 10 seeds.
   - Report paired-bootstrap CIs on pairwise differences, as in FuseAMC, and state which of the 1.25-point ranking differences survive.
   - About 7 more runs per architecture on Colab.
5. **A citable audit note on RML2016.10a labels.**
   - First experiment: package the measured SNR per (class, label) and the WBFM bare-carrier analysis (project findings 4 and 9) as a short reproducible audit.
   - Cross-reference the blog's 10b Table 1 (offsets +5/+9/+14 dB at label 0) and 10a QAM16 estimate (label 0 → about 27 dB in-band).
   - Add the AM-SSB check: the blog reports AM-SSB frames in 10a and 04C as noise only.
   - No training needed.
6. **Measured-channel augmentation without SDR transmit (in the spirit of GENESYS CMAT).**
   - First experiment: once lab access exists, record only channel impulse responses, or use published measured CIRs. Convolve them into the synthetic generator and test whether the 2018 → generator gap closes as well as whitening does.
   - Before hardware: use CSPB.ML.2018R2.NF, a noise-free set to which exactly defined channels and noise can be added (Spooner, 2025).
7. **Enter the Generalized Challenge with a whitened-input network (new).**
   - First experiment: train on CSPB.ML.2018R2 with and without spectral whitening, and submit labels for CSPB.ML.2022R2 or the unlabeled CSPB.ML.2023G1 to Spooner for scoring.
   - The two published challenger scores (0.125 and 0.37) and the CSP baseline (0.82) give a public bar to beat.
   - One GPU; the data are 32,768-sample records, so crop as needed.

## Additions from the second pass

### CSP Blog posts and DeepSig (read in full in this pass)
- **All BPSK Signals (29 Apr 2020), on RML2016.10a** [expanded]. — [link](https://cyclostationary.blog/2020/04/29/all-bpsk-signals/)
  - The PSK/QAM/PAM classes share one PSD, consistent with one symbol rate (about 8 samples per symbol) and one roll-off (0.35): "If you train your machine using this dataset, you'll have attempted to teach it to recognize one BPSK signal."
  - AM-SSB: "There does not appear to be any signal component for any SNR parameter."
  - AM-DSB "is essentially a sine wave"; WBFM is "very narrowband, little more than a sine-wave in noise".
  - At high SNR labels many traces look noise-free, and the out-of-band noise level varies widely.
  - **Relation:** this confirms finding 9 at the level of the class description. The reader goes further by showing that only some WBFM frames are bare carriers and that they match AM-DSB silence frames.
  - **Inference:** if AM-SSB frames are noise only, a network learns AM-SSB as "no signal", which makes AM-SSB the natural low-SNR sink class on 10a. This can be checked against the reader's 11-class confusion matrices.
- **More on DeepSig's RML Datasets (17 Aug 2020), on RML2016.10b** [expanded]. — [link](https://cyclostationary.blog/2020/08/17/more-on-deepsigs-rml-data-sets/)
  - Table 1 is in Q1.
  - At label −2, about half of the BPSK PSDs "appear to be noise only" (bifurcation). The same happens for the other linear modulations.
  - At label 18 the noise floor varies by about 25 dB across frames, against 5 dB in Spooner's RML-like synthetic BPSK.
  - A commenter notes that the 2016 generator code is public (github.com/radioML/dataset) and attributes the issues to "gnuradio weirdness".
  - **Relation to finding 4:** the bifurcation is a further reason not to read labels near 0 dB as a single SNR (inference).
- **One Last Time (23 Nov 2021), on RML2016.04C** [new]. — [link](https://cyclostationary.blog/2021/11/23/one-last-time/)
  - A manuscript under review used 10a and 04C as two domains for a data-shift study. Spooner finds no evidence of differences in symbol rate, carrier offset, pulse type or roll-off between 04C, 10a and 10b, so they "are not good candidates for a data-shift machine-learning study".
  - DeepSig itself calls 10a/10b cleaner versions meant to supersede 04C.
  - The SSB signal "has zero power in datasets A and 4C" and is absent from B.
  - **Relation to finding 2:** the reader's choice of an independent generator as the second domain is the right one. 04C must not be used as one (inference).
- **DeepSig's 2018 Dataset (24 Sep 2020)** [expanded]: class-map error, roll-off, fixed rate and offset (Q1).
  - The AM and FM classes look "driven by a sinusoidal message signal (non-random)", and "with carrier" and "suppressed carrier" look alike.
  - Otherwise "a much better dataset than the other two". — [link](https://cyclostationary.blog/2020/09/24/deepsigs-2018-data-set-2018-01-osc-0001_1024x2m-h5-tar-gz/)
- **Some Concrete Results on Generalization (18 May 2022)** [new]. — [link](https://cyclostationary.blog/2022/05/18/some-concrete-results-on-generalization-in-modulation-recognition-using-machine-learning/)
  - Reports Latshaw, Popescu, Snoap, Spooner, IEEE ICC 2022 ([arXiv 2205.09287](https://arxiv.org/abs/2205.09287)): capsule networks on I/Q beat the CSP benchmark in-domain, but "no considered network generalizes from one of the datasets to the other when using I/Q data".
  - Spooner: claims of DNN superiority are "constrained to lie entirely within the particular (and always narrow) training/testing dataset".
- **Shifted Dataset for the Machine-Learning Challenge, CSPB.ML.2022 (23 Jan 2022)** [new]. — [link](https://cyclostationary.blog/2022/01/23/shifted-dataset-for-the-machine-learning-challenge-how-well-does-a-modulation-recognition-dnn-generalize-100th-csp-blog-post/)
  - CSPB.ML.2022 differs from 2018 in the probability distribution of the carrier offset.
  - The training-free CSP classifier scores about the same on both (0.82 full length; 0.68 at 8,192 samples).
  - Scored challenger submissions: about 0.125 (January 2023, time-distributed CNN) and 0.37 (April 2024, large CNN, mostly from MSK).
- **CSPB.ML.2018R2 and 2022R2: correcting an RNG flaw (25 Sep and 2 Oct 2023)** [new]. — [link](https://cyclostationary.blog/2023/09/25/cspb-ml-2018r2-correcting-an-rng-flaw-in-cspb-ml-2018/)
  - Random-number seeds in the multi-threaded generator "were not sufficiently independent". Signal parameters were therefore duplicated across files (noise was not), e.g. seven copies of entry 1001.
  - Spooner: this "may … have a serious impact on the training of a neural network" through spurious correlations, though he had "not suspected memorization". The CSP results are unchanged (0.82).
  - **Inference:** the published in-domain I/Q numbers (e.g. 97.5%) were obtained on the flawed versions. Duplicated signals split across train and test would inflate in-domain accuracy, and with it the apparent collapse under shift. No re-run on R2 data was found.
- **CSPB.ML.2023G1 (31 Jan 2024)** [new]. — [link](https://cyclostationary.blog/2024/01/31/cspb-ml-2023g1/)
  - Unlabeled generalization test set companion to the cochannel set CSPB.ML.2023: different seed and an altered carrier-offset distribution; BPSK, QPSK, 8PSK, 16QAM, 64QAM, SQPSK, MSK, GMSK.
  - In the comments Spooner confirms that all CSPB.ML datasets are channel-free: an impulsive channel with AWGN.
- **CSPB.ML.2018R2.NF (9 Apr 2025)** [new]: a noise-free version of 2018R2, so users can "correctly apply propagation-channel effects" and add their own noise. — [link](https://cyclostationary.blog/2025/04/09/cspb-ml-2018r2-nf/)
- **ICARUS (12 Jan 2023)** [new]. Spooner with Northeastern University colleagues, IEEE INFOCOM 2023. — [link](https://cyclostationary.blog/2023/01/12/icarus-more-on-attempts-to-merge-iq-data-with-extracted-feature-data-in-machine-learning/)
  - Task: detecting a weak DSSS signal under LTE.
  - Four pipelines: CSP only, an I/Q network, a CSP-feature network, and a network fusing I/Q and CSP inputs. In-domain, the I/Q network beats CSP alone, and "the fusion network always performs best".
  - Generalization was not tested. Performance depends on which LTE source is used (MATLAB synthetic, srsLTE testbed, captured cellular): "You can't just say 'LTE' and mean much by it."
  - **Relation to finding 8:** a second fusion-of-different-inputs result, in-domain only.
- **The DeepSig dataset page (read 9 Dec 2026)** [new]: quoted in Q1. It is the only DeepSig statement found, and it lists no errata.
- **Watch Out! (11 Mar 2026)** [new; peripheral]. — [link](https://cyclostationary.blog/2026/03/11/watch-out/)
  - A 2026 covert-DSSS paper cites sources that do not contain what it attributes to them, which Spooner suspects comes from LLM-assisted referencing.
  - Its cyclic-periodogram detector statistic does not converge.
  - A caution for any write-up that uses an AI assistant for references (inference).

### arXiv works opened with "abs" in this pass (2023–2026)
- **arXiv 2205.09287.** Latshaw, Popescu, Snoap, Spooner, "Using Capsule Networks to Classify Digitally Modulated Signals with Raw I/Q Data", IEEE ICC 2022 (v2 Jul 2023).
  - Abstract: capsule networks reach high accuracy but "are susceptible to the datashift problem". **Confirms finding 1.**
- **arXiv 2308.06886.** Snoap, Popescu, Spooner, "Novel Nonlinear Neural-Network Layers for High Performance and Generalization in Modulation-Recognition Applications", IEEE MILCOM 2023 (14 Aug 2023).
  - CSP-inspired layers (squaring, cubing, FFT) inside a capsule network on I/Q input.
  - The dissertation tables show that normalising to unit signal power instead of unit total power raises its I/Q results from 77.1% / 86.7% to 88.3% / 92.1% (the two dataset columns of that table).
  - **Extends finding 1:** power normalisation is itself a nuisance choice.
- **arXiv 2305.05285.** Alhazbi, Sciancalepore, Oligeri, "The Day-After-Tomorrow: On the Performance of Radio Fingerprinting over Time" (v1 May 2023, v2 Oct 2023).
  - The cross-day drop "is not solely caused by the variability of the wireless channel" but also "due to the power cycling of the radios".
  - Without power cycling, accuracy rises "from about 0.5 to about 1" in a controlled scenario. I/Q pre-processing raises it from about 0.45 to 0.85 in real-world scenarios.
  - **Relation to finding 1:** it refutes the standard single-cause explanation by intervention, the same method the reader used to attribute the gap to the spectral envelope.
- **arXiv 2308.00156.** Elmaghbub, Immler, Hamdaoui, "On the Impact of the Hardware Warm-Up Time on Deep Learning-Based RF Fingerprinting" (v1 Jul 2023, v2 Dec 2024).
  - Trained after hardware stabilisation, tested right after power-on: accuracy "drops below 37%".
  - Both stable: above 99% on the same day; 88% (wireless) and 96% (wired) across days.
  - The authors release WiFi data with warm-up and stable captures.
- **arXiv 2602.00338.** Elmaghbub, Hamdaoui, HEEDFUL, *IEEE TNSM* 2026: sequential transfer learning with impairment estimation, "up to 96%" during warm-up intervals.
- **arXiv 2301.12360.** Elmaghbub, Hamdaoui, Wong, ADL-ID, IEEE ICC 2023: unsupervised temporal domain adaptation.
  - About 24% gain over a baseline CNN in short-term and up to 9% in long-term temporal adaptation; a 5-day, 2.1 TB WiFi dataset from 50 devices.
- **arXiv 2403.04036.** Chen, Wong, Hamdaoui, IEEE ICC 2024: contrastive learning under time-domain shift improves accuracy by 10.8 to 27.8 points over baselines.
- **arXiv 2611.14835.** Han, "What Does an RF Fingerprint Identify? A Cross-Corpus Evaluation of Hardware-Family-Associated and Unit-Level Signal" (10 Nov 2026).
  - Benchmarks report transmitter separability, "not whether that separability reflects the individual unit or its hardware family".
  - On WiSig the hardware-generation grouping beat all 999 size-matched random groupings (p = 0.001), with a preregistered LoRa replication.
  - On 122 same-model ESP32 radios, device identity is "not separable from per-device capture-session effects".
  - **Relation to finding 3:** a family-level structure in what the network encodes, the fingerprinting counterpart of the reader's family sink (inference).
- **arXiv 2611.40628.** Oligeri, Huso, Sciancalepore, "Cross-Modulation Radio Frequency Fingerprinting" (30 Nov 2026).
  - Fingerprints "largely persist in the received symbols across modulation changes" but "are significantly less stable in raw IQ samples".
  - Median AUC 0.975 with per-symbol models against 0.816 on raw I/Q. Training on cable transfers to over-the-air.
  - **Relation:** the reversed-sign point of Q3. For fingerprinting the modulation is the nuisance, and raw-I/Q models entangle it.
- **arXiv 2607.25070.** Albousayri, Hamdaoui, NoF 2026: device temperature "can significantly alter device signatures"; temperature-aware modelling helps under unseen temperatures (BLE data).
- **arXiv 2608.18642.** Guo et al., IriSig-Spoof (19 Aug 2026).
  - 5.17 million Iridium messages from 66 satellites over 32 days.
  - Temporal robustness "varies across configurations" (best 97.75% cross-day), and "effective unknown-signal rejection does not necessarily ensure reliable identity assignment".
- **arXiv 2611.40779.** Zhang, Zhou, Zhang, Li, PhyCal (30 Nov 2026).
  - AMC models' "confidence estimates often become unreliable when signal-to-noise ratio, propagation distance, or multipath conditions change".
  - Unlabeled conformal recalibration from physical descriptors approaches target-labelled calibration.
  - **Relation to finding 8:** the local-detector reliabilities that fusion rules use are themselves shift-sensitive (inference).

## Verification log (second pass)

Run on 9–10 December 2026.
- **arXiv checks.** 36 cited or candidate arXiv works were opened with the metadata service. The first pass cited arXiv 2508.12660 for WiSig's subset sizes; that citation now points to the primary source, WiSig itself. Numbers and quotations were checked with full-text search in 2611.05937, 2608.30835, 2211.00232, 2503.19952, 2307.02450, 2112.15363, 2510.09405, 2607.02567, 2610.26999, 2609.07726, 2607.23014, 2502.05315, 2507.04586, 2601.08265 and 2310.19381.
- **CSP Blog and DeepSig.** 23 CSP Blog pages and DeepSig's dataset page were read directly. The equations the blog renders as images were read from their alt text.
- **Searches.** About 27 arXiv searches were run. Six web searches were spent on non-arXiv works: Al-Shawabka ×2, GENESYS CMAT, TIFS 2026, MDPI *AI*, NSF PAR.
- **No arXiv work was flagged as withdrawn, and no cited work was shown not to exist.**

**Counts.**
- Confirmed: 30.
- Corrected: 17.
- Still unverified: 8.
- Removed: 0.
- Added: 21 (9 CSP Blog/DeepSig sources, 12 arXiv works).

**Confirmed (tag removed, sometimes with metadata added)**
- **CSP Blog claims.**
  - "As flawed as the DeepSig papers", and the 2023 "Historical" / "known errata" update.
  - AM-SSB absent from 10b.
  - The RML2018 `classes.txt` mapping is wrong.
  - The five "Comments on" posts exist with the stated targets and dates.
  - The July 2024 "debunked many times" comment, which concerns an RF-fingerprinting paper.
  - The CSP Blog's validation and shift-testing recommendations.
- **Snoap group.**
  - MILCOM 2022 Table VI (85.8/41.6, 97.5/23.7, 92.3/93.1) and Table V SNR ranges ([0, 12] and [1, 18] dB).
  - *Sensors* 23(12):5735 authors.
  - The "widely vary in practice" quote (arXiv 2211.00232).
  - Dissertation metadata (PhD ODU 2023, arXiv March 2025).
  - The "independently generated and is available on the CSP Blog" quote (arXiv 2307.02450).
  - Venue of the 2024 journal paper (*IEEE T-Broadcasting*, per the blog).
- **Shortcut background.** Geirhos et al. (arXiv 2004.07780), Steinmann et al. (2412.05152), and the leading-silence example (2310.19381).
- **Fingerprinting.**
  - Al-Shawabka et al.: INFOCOM 2020 metadata and the anechoic-chamber setup (web search, Crossref record).
  - The Day-1/Day-2 claim of NSF PAR 10402432 (web-search summary of the full text).
  - DRIFT's receiver-artifact motivation.
  - WiSig sizes (9.97 M signals, 174 Tx, 41 Rx, 4 captures in a month), ManySig 6 Tx × 12 Rx × 4 days, and the authors.
  - WiSig cross-day protocol (days 1–3 train, day 4 test, one receiver; more days and equalization help).
  - The TIFS 2026 statement on target-receiver data (abstract, via web search).
  - arXiv 2607.02567: cross-day nearly equal to same-day in one few-shot setting (0.8125 vs 0.8153).
  - arXiv 2507.14109 and 2506.09807 metadata.
- **FuseAMC.**
  - 33.7 / 24.1 / 83.5 / 84.3%, about 198k parameters, logistic meta-combiner on a disjoint validation split, "matches, rather than strictly beats".
  - Protocol: 5 seeds, paired bootstrap, lower bound above zero, tuning seed.
- **Others.**
  - arXiv 2608.30835 "twice the seed-to-seed s.d." heuristic.
  - CorteXforge's synthetic-to-real gap and pretraining benefit.
  - arXiv 2609.07726 on cabled and synthetic validation.
  - AIMC-Spec quote and metadata.
  - arXiv 2510.23186 and 2502.05315 metadata.

**Corrected (with evidence)**
1. **RML2016.10b SNR at label 0.** "15–30 dB" became in-band 15/20/24/29 dB and total 7/12/16/21 dB for BPSK/PAM4/QAM16/QAM64. The claim that the reader "goes further than the blog" was narrowed: the blog does give per-class offsets at one label. — Blog Table 1.
2. **Record length.** "A commenter made this point and the author accepted it" became: Spooner himself states that short records prevent verification, and a 2025 commenter's question got a pointer to the resolution-product post. — RML2018 post and comments.
3. **Channel-effects claim.** It is from Spooner's comment reply on the RML2018 post, not from "All BPSK Signals".
4. **Roll-off claim.** It is in the RML2018 post (February 2021 update) and concerns Table I of O'Shea, Roy, Clancy (RML2018), not "More on DeepSig's RML Datasets".
5. **"Generalization ignored" quote.** It is from "Correcting the Record" (November 2022), not the RML category page.
6. **"Critic and Skeptic Roundup".** It recommends critics outside RF; it is not an overview of AMC critiques.
7. **The 82.0% "baseline".** It is the training-free CSP classifier of Snoap's dissertation (arXiv 2503.19952), not a row of MILCOM 2022 Table VI.
8. **Snoap quote.** "Have difficulty maintaining classification performance…" was not found. It was replaced by verified wording from arXiv 2211.00232 and 2503.19952.
9. **Venue of arXiv 2307.02450.** IEEE CCNC 2022, not 2023 (arXiv comment and DOI 10.1109/CCNC49033.2022.9700688).
10. **WiSig quotation.** The exact wording replaces the paraphrase in quotation marks. "10 million" is 9.97 million identification signals. Same-day ">99%" is within one 0.5 s capture.
11. **DRIFT.** The main result is cross-receiver on Day 1 (68.66–80.82% on unseen receivers), best in most but not all receiver sets. Cross-day results are a separate table.
12. **arXiv 2607.02567.** The quotation "do not establish universal cross-receiver robustness" is not in v4. It was replaced by "temporal shift is not eliminated" and the 0.8125 / 0.8153 figures.
13. **FuseAMC cumulant stream** ("unresolved"). The fusion stream is a gradient-boosted-tree classifier; Cumulant+SVM is the strongest separate baseline. The SNR bins are ≤ 0 dB and ≥ 6 dB.
14. **FuseAMC release.** Code, splits and logs "are available at" GitHub "and will be made public upon publication", not "released".
15. **arXiv 2608.30835.** 0.0133 is the difference between two seeds' clean false-positive rates (4.15% vs 2.82%), which the authors call "seed-to-seed variance". It is not a standard deviation.
16. **UCL survey metadata.** arXiv 2607.23014; Huang, Zhang, Qin, Zhou, Zhang, Meng, Masouros; *IEEE IoT Journal* 2026. Part of the attributed wording is not in arXiv v1 and stays tagged.
17. **MDPI *AI* 6(8):195 metadata.** Suman and Qu; arXiv 2507.04586, 7 July 2025. The comparability quote is not in arXiv v1 and stays tagged.

**Still unverified (8)**
- The UCSD TripletModalityClassifier claims (paper not identified).
- The MDPI *AI* comparability and randomness quote (snippet of the MDPI version only).
- Al-Shawabka et al.: 7 TB, 20 devices with identical circuitry, testbed and cable settings.
- KAN-ResNet ManySig-ZF (PMC11991494).
- The GENESYS CMAT "up to 51%" and its year.
- The UCL survey wording on unseen channels, devices, locations and sessions.
- The NSF PAR slide numbers (about 26%, 65% and 55%; web-search summary of slides).
- The TIFS 2026 author list.

**Removed:** none. No work was shown not to exist or to be withdrawn.

**Sources used for the web searches:**
- [Crossref record, Al-Shawabka et al.](https://api.crossref.org/works/10.1109%2FINFOCOM41043.2020.9155259)
- [GENESYS PDF, Exposing the Fingerprint](https://genesys-lab.org/papers/AlShawabka2020Exposing.pdf)
- [Unpaywall record](https://unpaywall.org/10.1109%2FINFOCOM41043.2020.9155259)
- [CMAT WiOpt PDF](https://genesys-lab.org/papers/CMAT_WiOpt.pdf)
- [IEEE SPS TIFS listing](https://signalprocessingsociety.org/publications-resources/ieee-transactions-information-forensics-and-security/2026/09/information-bottleneck-driven-cross-receiver-rf-fingerprinting-physical-layer-security)
- [MDPI *AI* 6(8):195](https://mdpi.com/2673-2688/6/8/195)
- [arXiv 2507.04586](https://arxiv.org/abs/2507.04586)
- [NSF PAR 10402432](https://par.nsf.gov/servlets/purl/10402432)
- [LI_CNS22 author copy](https://cse.unl.edu/~nghose/pubs/conf/papers/LI_CNS22.pdf)
- [LI_CNS22 slides](https://cse.unl.edu/~nghose/pubs/conf/presentations/LI_CNS22.pdf)
