# Idea 5 check: a Wald test on a deep classifier

Checked 2026-12-10. The check was sceptical: the idea was assumed to be already done until the search failed to show it.

**Verdict: partly done.**

What is published:
- **Sequential modulation classification with Wald's test, with likelihoods.** Lin and Kuo, ICASSP 1996 ("dependent samples": M-PSK and trellis-coded modulation modelled as a finite-state Markov chain), and the QAM version in *Signal Processing*, 1997.
- **Deep networks estimating the log-likelihood ratio for an SPRT on dependent data.** SPRT-TANDEM (arXiv 2006.05587, ICLR 2021) and its follow-ups 2105.13636, 2302.09810 and 2501.18059. They model the dependence as an N-th order Markov process; the 0th order is exactly the "sum the window log-ratios" statistic of this idea. They report speed–accuracy curves, Bayes risk and the cost of ignoring dependence in accuracy, on video and synthetic data, never on radio signals.
- **Deep modulation classifiers that stop once confident, over a growing observation.**
  - Moore, Clark, Buehrer and Headley (arXiv 2010.06352, 2020): an RNN reads symbol by symbol and stops on softmax-threshold rules. It reports accuracy against the fraction of the 1,024 symbols processed, per class; 16-QAM needs about 80% of them, BPSK under 10%.
  - Follow-ups: *Sensors* 2022 and an MIT M.Eng. thesis (2019).
  - Width-wise early exit over frame segments (arXiv 2405.03222).
- **Averaging a short network's outputs over chunks of a longer signal.** It loses up to 15% against a variable-length network (2106.10543).

Not found anywhere:
- realised error checked against Wald's nominal α for any deep RF classifier;
- calibrated per-window log-ratios fed to Wald thresholds in modulation classification;
- any measurement of how strongly the windows of one burst are correlated in a deep classifier's evidence;
- a threshold correction for that correlation.

**One premise of the idea needs correcting before it is run.** Wald's error inequalities do not need independence. They hold for the true likelihood ratio of the observed prefix under any dependence, because the change-of-measure argument uses nothing else. Independence is needed for the average-sample-number formula and for optimality. So dependence cannot "break Wald's bounds" directly. It breaks them only through the statistic: the sum of per-window log-ratios is a composite likelihood, not the joint one. The experiment has to separate that from plain miscalibration, and the rewritten question below does.

## The idea as submitted

**Question.** If a classifier's outputs on successive 4-symbol windows are calibrated into log-likelihood ratios and summed in a sequential probability ratio test, does the realised error meet the nominal α at the predicted average number of windows? Or does the dependence between windows of one burst break Wald's bounds, and by how much?

**Stage A (no training, RML2016.10a).**
- Run the 14-seed four-class 32-sample networks on the four disjoint 32-sample windows of each 128-sample test frame.
- Calibrate the QAM64/QAM16 log-ratio isotonically on validation windows.
- Run a truncated SPRT with at most 4 looks, α ∈ {0.2, 0.1, 0.05}.
- Compare with the fixed 64- and 128-sample networks (QAM16 recall 65.9 / 86.7%, QAM64 74.9 / 91.9% above 10 dB).
- Measure the log-ratio correlation between windows of one frame, against windows of different frames.
- Decisions: 21,000 sequences on the pair above 10 dB.

**Stage B (generator).**
- 1,024-sample bursts with random phase, multipath and AWGN.
- A 32-sample backbone plus fixed-length references at 128/256/512 samples, 3 seeds each.
- An untruncated SPRT up to 32 windows; realised error against nominal α, and the average number of windows per class against error.
- Then thresholds inflated by an effective-sample factor from the within-burst correlation.
- 5,000 bursts per hypothesis per SNR and α.

## Searches run

**arXiv: 71 query strings** through the helper (metadata and abstract search; unquoted terms are ANDed, and an `OR` breaks the query). An empty result is weak evidence, so the closest papers were opened in full text.

Zero hits:
- "sequential probability ratio test" "modulation classification"
- SPRT "modulation recognition"
- "sequential modulation classification"
- "modulation classification" with each of:
  - "observation length" variable
  - anytime
  - "number of symbols" adaptive
  - segments voting
  - calibration "log-likelihood ratio" neural
- "modulation recognition" with each of:
  - "variable length"
  - "early classification"
  - segments fusion long
- modulation classification sequential hypothesis testing
- quickest modulation classification
- modulation classification reinforcement learning observation length stop
- recurrent neural network modulation classification symbol-by-symbol decision stopping
- "early classification" radio frequency signals
- "early exit" "radio frequency" classification samples input length
- "sequential classification" radio signal deep
- SPRT with each of:
  - deep learning wireless
  - radar classification neural
  - "correlated observations"
  - "misspecified" likelihood ratio error probabilities
  - "Markov" dependent "Wald" approximation error probabilities
  - neural network overconfident log-likelihood ratio error probability
- "sequential probability ratio test" with each of:
  - wireless learning
  - "dependent observations"
- "sequential" "spectrum sensing" "deep learning" SPRT
- "sequential detection" "neural network" "log-likelihood ratio"
- "sequential test" classifier "log-likelihood ratio" calibrated
- "sequential hypothesis testing" "neural" "type I error"
- likelihood-free sequential hypothesis test classifier
- "anytime-valid" classifier sequential test signal
- "log-likelihood ratio" "early classification" sequential
- "RF fingerprinting" sequential multiple packets
- physical layer authentication sequential probability ratio test
- Verbruggen early exiting rejection
- Waltman modulation classification
- Yilmaz sequential detection deep wireless
- sequential test deep classifier stated false alarm rate radio

Searches with hits, each screened:
- "sequential probability ratio test" modulation (3, all off topic: LiDAR, radar HMM, molecular communication)
- "sequential" "modulation classification" (6; the only relevant one is 2610.14208)
- "modulation" classification "stopping rule" (1: 2610.14208)
- "early exit" modulation classification (10: 2604.08783, 2405.03222, 2308.11100; the rest are not RF)
- "modulation classification" "variable length" (3: 2106.10543, 1707.08908, 2508.01719)
- "modulation classification" "prediction averaging" (1: 2106.10543)
- "SPRT-TANDEM" (1: 2006.05587)
- "sequential density ratio estimation" (2: 2006.05587, 2302.09810)
- Ebihara sequential (4 relevant: 2006.05587, 2105.13636, 2302.09810, 2501.18059)
- "early classification of time series" SPRT (2: 2501.18059, 2302.09810)
- "sequential probability ratio test" "deep neural network" (2: 2202.12457 anomaly detection, 2006.05587)
- "sequential probability ratio test" "neural network" (5; only 2006.05587 relevant)
- sequential probability ratio test learned likelihood ratio error rates (2: 1508.07964 Wald-Kernel, one off topic)
- "sequential probability ratio test" "error rates" estimated likelihood (1: 2605.19193, LLM debate)
- "sequential probability ratio test" calibration (6, none RF: online experiments, LLMs, clinical trials, DP-SPRT, drug safety)
- "sequential probability ratio test" radar (2, off topic)
- SPRT spectrum sensing (4: DualSPRT and level-triggered cooperative sensing, 2010–2013, likelihood-based)
- sequential spectrum sensing neural network (3, off topic)
- "radio frequency fingerprint" "multi-packet" (2: 2207.03001, 2111.14275)
- RF fingerprinting sequential test (3: 2610.19115, withdrawn; two off topic)
- "specific emitter identification" sequential (1, off topic)
- "width-wise" early exit wireless and Pollin early exit modulation (1 each: 2405.03222)
- "just enough" decision making radio frequency, Headley recurrent neural network symbols inference, Megan Moore radio frequency machine learning (1 each: 2010.06352)
- "composite likelihood" sequential test (2: 2009.00848, one off topic)
- "composite likelihood ratio" adjustment (2: 1611.05302, 1403.7093)
- "calibrated discriminative classifiers" likelihood ratios (1: 1506.02169)
- "sequential classification" "empirically observed statistics" (2: 1912.01170, 2401.16213)

**Abstracts opened:**
- 2006.05587, 2105.13636, 2302.09810, 2501.18059
- 2610.14208, 2610.19115
- 2010.06352, 2405.03222, 2106.10543, 1707.08908
- 2207.03001, 2111.14275
- 1508.07964, 1506.02169, 1611.05302, 1907.07326, 2507.07150, 2605.19193

**Full-text checks:**
- 2006.05587: introduction, TANDEM formula, experiments, Fig. 3, Appendix A.
- 2501.18059: introduction, experiments, Appendix B, Theorem I.1.
- 2010.06352: Sections II–V.
- 2405.03222: model, exit criterion, dataset.
- 2106.10543: contributions and Fig. 13.
- 2207.03001: Section III-F, multi-packet inference.
- 1508.07964: framework and experiments.
- 2610.19115: full text is not available, because the paper is withdrawn; only the abstract was checked.

**Web search: 5 of the 5 allowed calls.**
1. SPRT plus deep modulation classification, all venues. Found 2010.06352, the *Sensors* 2022 paper and the MIT thesis.
2. The *Sensors* 22(13):4706 paper.
3. Authors and year of "Sequential modulation classification of dependent samples".
4. The MIT thesis.
5. SPRT with neural log-likelihood ratios in radar, spectrum sensing or emitter work, 2023–2025. Nothing found.

**A correction to the earlier notes.** The fusion notes say "no retrieved deep-learning paper reports error against *average* symbols used". That is wrong: Moore et al. (2010.06352) plot accuracy against the fraction of the signal processed, per technique and per class. The notes missed it because it uses neither "SPRT" nor "early exit".

## Closest works

| arXiv / source | Title, authors, year | What it did | How the idea differs |
|---|---|---|---|
| Not on arXiv; DOI 10.1109/ICASSP.1996.548019 (web search) | *Sequential modulation classification of dependent samples*, Y.-C. Lin, C.-C. J. Kuo, ICASSP 1996, vol. 5, pp. 2690–2693 | From the indexed abstract and keywords: the fixed-sample likelihood ratio test against the SPRT, "a fixed error rate classifier using a variable amount of data". M-PSK and trellis-coded modulation, with **samples modelled as a finite-state Markov chain**. Lower complexity and decision delay. | **The SPRT for modulation classification with dependent samples, in likelihood form, 30 years ago.** There the dependence comes from coding and is modelled exactly. Here it comes from an unknown burst-level channel, and the log-ratios come from a network, not a model. |
| Not on arXiv; DOI 10.1016/S0165-1684(97)00077-7 (earlier notes, web-verified there) | *Classification of QAM signals via SPRT*, Lin, Kuo, *Signal Processing* 1997, pp. 263–280 | SPRT for QAM with likelihoods; error-rate control at lower delay (abstract). | Known channel model, no network. Whether it reports realised error against nominal α was not checked: the full text was not reached. |
| 2006.05587 | *Sequential Density Ratio Estimation for Simultaneous Optimization of Speed and Accuracy* (SPRT-TANDEM), Ebihara, Miyagawa, Sakurai, Imaoka, ICLR 2021 | Names both of the idea's obstacles: the original SPRT assumes "(i) samples are independently and identically distributed, and (ii) the likelihood ... can be calculated precisely". A deep network estimates the log-likelihood ratio with an N-th order Markov approximation (the TANDEM formula); the 0th order is the i.i.d. sum. Results are speed–accuracy curves on NMNIST, UCF101 and SiW, where the 10th order beats the 0th (e.g. 93.77 against 92.43 on NMNIST at the stated hitting time). Fig. 3f compares SPRT with a fixed-sample Neyman–Pearson test. | **The mechanism is done in general ML.** A learned log-ratio drives an SPRT, and the cost of assuming independence is measured, **in accuracy at equal mean hitting time, not as realised error against nominal α.** It is not RF. Its dependence model is Markov of finite order. A burst-level channel shared by all windows is not Markov of any finite order: it is a latent variable, the hierarchical conditional independence of idea 3. |
| 2105.13636 | *The Power of Log-Sum-Exp: Sequential Density Ratio Matrix Estimation for Speed-Accuracy Optimization* (MSPRT-TANDEM), Miyagawa, Ebihara, ICML 2021 | The multiclass matrix SPRT with learned density-ratio matrices. | The same as above, multiclass. |
| 2302.09810 | *Toward Asymptotic Optimality: Sequential Unsupervised Regression of Density Ratio for Early Classification*, Ebihara et al., ICASSP 2023 | Shows that learned log-ratios are biased by "overnormalization", which keeps the SPRT from its asymptotic optimality. | A known source of miscalibration in learned log-ratios. Non-RF. |
| 2501.18059 | *Learning the Optimal Stopping for Early Classification within Finite Horizons via SPRT* (FIRMBOUND), Ebihara et al., ICLR 2025 | Truncated (finite-horizon) SPRT: the stopping thresholds are learned by backward induction rather than set by Wald's formula. It notes that classifiers "often produce overconfident or miscalibrated outputs". Evaluated by Bayes risk and speed–accuracy curves on i.i.d. and non-i.i.d. data. | **This is the right tool for Stage A's 4-look truncated test**: Wald's static thresholds are not optimal at a finite horizon. It too evaluates Bayes risk, not realised error against a stated α. |
| 1508.07964 | *Wald-Kernel: Learning to Aggregate Information for Sequential Inference*, Teng, Ertin, 2015–2017 | A log-likelihood ratio learned in an RKHS, accumulated with Wald thresholds (compared with WaldBoost). Examples include MSTAR radar images. Test sequences are drawn by "uniform sampling with replacement", i.e. i.i.d. | Learned-LLR SPRT under i.i.d. resampling, so dependence never arises. |
| 2010.06352 | *When is Enough Enough? "Just Enough" Decision Making with Recurrent Neural Networks for RFML*, Moore, Clark, Buehrer, Headley, IEEE IPCCC 2020 | An RNN classifies BPSK, QPSK, 8PSK, 16-QAM and 64-QAM from 1,024 matched-filtered symbols, AWGN 0–10 dB, perfect synchronisation. Four stopping rules: fixed subset, softmax threshold, threshold held for a duration, and stable softmax. Accuracy is plotted against the portion of signal processed. BPSK is decided in under 10% of the symbols, 16-QAM in about 80%; with a 200-symbol subset, accuracy falls 11% on 64-QAM and 17% on 16-QAM (full text). | **The deep, variable-length AMC with per-class stopping is done.** Not done: thresholds are on softmax with no error target, there are no log-ratios and no calibration, no dependence is studied, and the channel is AWGN only. |
| *Sensors* 22(13):4706, 2022 (web search, snippets only) | *Decoupling RNN Training and Testing Observation Intervals for Spectrum Sensing Applications* (authors not confirmed; same line of work as above) | AMC accuracy is "limited only by the number of symbols seen in inference"; a joint training method ("JED") raises accuracy and lowers the average number of samples processed. | Average-sample reduction again, with no stated error rate. Numbers not checked. |
| MIT DSpace 1721.1/128574 (web search, abstract only) | *Sequential decision making for automatic modulation classification*, N. Waltman, M.Eng. thesis, MIT, 2019 | Deep AMC where "at each time step" the system decides to request more data or return a decision. | The closest thesis-level match. Whether it uses an SPRT or reports error against nominal α is **unknown**: the full text was not read. |
| 2405.03222 | *Computational Efficient Width-Wise Early Exiting in Wireless Communication Systems*, Verbruggen, Sallouha, Pollin, 2024 | The 1,024-sample frame is split into three segments with an expert per segment, and later experts reuse earlier features. The exit test is softmax entropy against a threshold set halfway between "accuracy drops below 95%" and "25% of training frames exit". Six classes (BPSK–QAM64) from an RML22-style generator. Computation falls 26% on average and 60% at high SNR (abstract). | Segment-wise stopping on a deep AMC, but tuned for computation, with no error guarantee and no log-ratio accumulation. |
| 2106.10543 | *Signal Processing Based Deep Learning for Blind Symbol Decoding and Modulation Classification*, Hanna, Dick, Cabric, 2021 | A network trained and tested at variable lengths beats "averaging the predictions calculated using the same network trained and tested only using a short fixed input size" by up to 15% in modulation classification. | **Fixed-number window fusion is shown to lose information**, which is the 4-window sum of Stage A without the stopping rule. It explains why Stage A will compare badly with the 128-sample network (see Feasibility). |
| 2207.03001, 2111.14275 | Shen, Zhang, Marshall, Valkama, Cavallaro, LoRa RFFI, 2021–2022 | "Multi-packet inference": average the softmax over N_pkt packets. It gains "over 20%" at low SNR. | Fixed N, plain averaging, across packets rather than windows. |
| 2610.19115 (**withdrawn** 27 Oct 2026; abstract only) | *Sequential RF Fingerprinting for AIS*, Razak, Turgut, Clark, Yilmaz, 2026 | Scores of a fixed deep encoder over bursts, "calibrated into a tail probability", accumulated by GEM-CUSUM. A threshold refreshed from genuine traffic "holds 5.3% false alarms (3.0–9.2% across five independently trained encoders)". | **The only RF paper found that checks a deep sequential test's realised error rate against a stated one.** But it is change detection over bursts, not an SPRT over windows of one burst, and the results are withdrawn for revision. |
| 2610.14208 | *Sequential Change Point Detection for PSK Modulation Switching*, Kataria, Sequeira, Yardi, 2026 | CUSUM and MOSUM from the exact PSK log-likelihood ratio in AWGN. Derived false-alarm run length and delay match Monte Carlo. States that existing AMC methods "do not provide stopping rules with controlled false-alarm and delay performance". | Confirms the gap from the likelihood side in 2026. No network. |
| 2308.11100, 2604.08783, 2606.29640 | Depth-wise early exits for AMC: Mohammed, Mashaal, Abou-Zeid 2023; BEACON 2026; wireless foundation models 2026 | Exits along network depth with entropy or recoverability criteria; computation savings. | Depth, not observation length. No error target. |
| 1506.02169 | *Approximating Likelihood Ratios with Calibrated Discriminative Classifiers*, Cranmer, Pavez, Louppe, 2015 | A calibrated classifier's output is a monotone map of the likelihood ratio, so calibration recovers the ratio. | The justification for Stage A's isotonic step. |
| 1611.05302, 1403.7093 | Baskurt and Strug 2016; Cattelan and Sartori 2014 | A composite likelihood with a robust adjustment keeps a bounded probability of misleading evidence (Royall's bound, the fixed-sample twin of Wald's); there are empirical and simulated adjustments of composite likelihood ratio statistics. | **Stage B's "effective-sample inflation" is the known composite-likelihood magnitude adjustment.** Using it inside a sequential test on a classifier's log-ratios was not found. |

## What is done and what remains

**Done:**
1. **SPRT for modulation classification with dependent samples, with likelihoods** (Lin and Kuo 1996; QAM 1997).
2. **SPRT on network-estimated log-ratios, with the independence assumption relaxed and its cost measured as speed and accuracy** (SPRT-TANDEM 2020–2025, non-RF). FIRMBOUND covers the finite-horizon, truncated case.
3. **Deep AMC that stops once confident over a growing observation, with accuracy against the fraction of signal used and per-class differences** (Moore et al. 2020; *Sensors* 2022; Waltman 2019; Verbruggen et al. 2024).
4. **Averaging a short network over chunks loses to a variable-length network** (Hanna et al. 2021).

**Open:**
1. **Realised error against nominal α for any SPRT on a deep modulation classifier.** Nobody has checked whether Wald's promise is kept, in AMC or, as far as was found, in any RF classification task. The one RF exception (2610.19115) is withdrawn change detection.
2. **The size and structure of within-burst dependence in a network's evidence.** Not found:
   - the intra-burst correlation of window log-ratios;
   - its split into a burst-level part (channel, scale, SNR), which no number of windows averages out, and a window-level part, which does.
   SPRT-TANDEM's Markov-order model does not cover a shared latent channel.
3. **Whether a constant threshold inflation can restore nominal error.** Under equicorrelation the effective number of windows saturates at 1/ρ, so the answer is predicted to be no at small α.
4. **Window-sum against full-prefix statistic.** The sum ignores dependence, while a network applied to the whole growing prefix, if calibrated, is the joint ratio. They have not been compared on a deep classifier.

## Feasibility for this reader

**Data and compute.**
- RML2016.10a is public, and the generator is the repository's own, so Stage B is fully specified.
- Stage A needs no training only if the 14 per-seed four-class checkpoints at 32, 64 and 128 samples are still on Drive. `train_backbone.py` writes one `state_dict` per seed. Retraining otherwise costs about 10 minutes per seed at these lengths.
- Stage B is a few dozen short runs on one Colab GPU and CPU-side test bookkeeping: about a day of GPU and two weeks of work.
- Within the 2016-first rule; no 2018 work is needed.

**The most likely ways the first experiment would mislead, most serious first.** The numbers below are computed from the repository's own confusion matrices above 10 dB, pooled over 14 seeds. They use QAM-pair errors among frames called QAM16 or QAM64, mapped to a Gaussian, consistent log-ratio (mean μ, variance 2μ). The mapping is crude; the orders of magnitude are what matter.

1. **Stage A has almost nothing to test.**
   - At 32 samples the pair error is 0.424 (QAM16→QAM64 0.508, QAM64→QAM16 0.340), which implies a mean per-window log-ratio of about **0.07 nats**.
   - Even if the four windows were independent, their sum would have mean 0.29 and s.d. 0.76: a fixed 4-window error of about 35%.
   - The Wald thresholds are ±1.39, ±2.20 and ±2.94 for α = 0.2, 0.1 and 0.05. At look 4 the sum crosses the correct threshold with probability about 0.076, 0.006 and 0.0003.
   - So almost every sequence reaches the forced decision at look 4. The "realised error" is then the forced-decision error, near 35–40%, against a nominal 5–20%. It would be read as "dependence breaks Wald's bound" when it is truncation with uninformative increments.
2. **The per-window statistic throws away the information.**
   - The implied log-ratio means are 0.07, 0.67 and 3.39 nats at 32, 64 and 128 samples.
   - Under independence, two 32-sample windows should equal one 64-sample window, and four should equal one 128-sample window. In fact one 64-sample window carries **4.6×** what two 32-sample windows carry, and one 128-sample window **11.6×** what four 32-sample windows carry.
   - The evidence for QAM16 against QAM64 is strongly super-additive in window length. Each window is power-normalised on its own (`cnn.normalize_frames` after the crop), so the amplitude scale must be re-estimated from 4 symbols each time, and the shared scale, which only the whole frame pins down, is lost.
   - This is Hanna et al.'s 15% loss in an extreme form. Stage A would lose heavily to the fixed 64- and 128-sample networks for a reason unrelated to Wald.
3. **"Dependence breaks Wald" is the wrong target.** Wald's inequalities hold for the true prefix likelihood ratio under any dependence. A violation can come from two places:
   - (a) the per-window map is miscalibrated, a marginal effect;
   - (b) the sum of calibrated marginal ratios is not the joint ratio, a composite likelihood.

   Without a control in which the windows are truly independent given the class, (a) and (b) cannot be told apart. The isotonic map is also flat and data-starved exactly in the tails where the thresholds sit: about 6,000 validation windows per seed on the pair above 10 dB, almost all with |log-ratio| < 1.
4. **The 21,000 decisions are about 9,000 frames.** Each seed draws its own 15% test split from the same 1,000 frames per cell. With 14 seeds the expected number of distinct test frames is 1,000 × (1 − 0.85¹⁴) ≈ 897 per cell, so about 9,000 on the pair above 10 dB. Each frame appears in about 2.3 seeds' test sets, and the seeds' errors on it are correlated. Error bars must be bootstrapped by frame, not by decision, and the plot must state both counts.
5. **On RML2016 the class carries a burst-level SNR cue.** At the same label, QAM64 sits about 5.7 dB above QAM16 in measured SNR (+15.2 against +9.5 dB over PSK, `rml2016_measured_snr.json`). Every window of a frame shares that cue. A network that reads noise level then produces window log-ratios that are positively correlated through the frame, and summing them double-counts. This is a real instance of the effect, but it belongs to this file, not to modulation, and has to be reported as such.

**What changes to keep the idea and avoid these:**
- On 2016, use the statistic that does not need independence: the calibrated log-ratio of the growing prefix (looks at 32, 64 and 128 samples, using the three existing networks). Put it beside the window-sum statistic, not in place of it.
- Make the windows informative enough that thresholds are crossed before truncation. On the generator that means 8-symbol (64-sample) windows over long bursts, not 4-symbol windows.
- Add a condition in which the windows of a burst are made independent by construction, so miscalibration and dependence separate.

## Rewritten question

**How much of a deep modulation classifier's window-level evidence is shared by every window of a burst, and therefore cannot be averaged away by more windows? Does that shared part make an SPRT on summed window log-ratios miss its nominal error by an amount that no constant threshold inflation repairs, when the same network applied to the whole growing burst meets it?**

Write each calibrated window log-ratio as ℓ_bw = class effect + u_b + e_bw, where u_b is a burst-level component (channel, scale, SNR) and e_bw a window-level one. The intra-burst correlation is ρ = Var(u) / (Var(u) + Var(e)). Then:
- The summed statistic over n windows has effective size n / (1 + (n − 1)ρ), which saturates at 1/ρ.
- Its calibration slope b_n (logistic regression of the class on S_n) should be 1 for all n under conditional independence, and fall roughly as 1 / (1 + (n − 1)ρ) under equicorrelation.
- The realised error of the summed SPRT at small α should flatten at a floor set by the probability that u_b has the wrong sign. A constant inflation factor can match one α, not all.
- The prefix statistic (a network on samples 1…t, calibrated per length) estimates the joint ratio. It should meet α if calibrated, and its residual error is a direct test of that: under each hypothesis, E[exp(ℓ_{t+1} − ℓ_t) | ℓ_t] should equal 1.

This is the time-domain twin of idea 3: u_b plays the role of the shared symbol sequence, here a shared channel. The decomposition is the hierarchical conditional independence of Chen, Chen and Varshney (2012).

**First experiment, Stage A′ (RML2016.10a, no training if the checkpoints exist).**
- **Window log-ratios.**
  - QAM64/QAM16 log-ratio from the 14 four-class networks at 32 samples on the 4 disjoint windows of each test frame, and at 64 samples on its 2 windows.
  - Isotonic calibration on each seed's validation windows, clipped at the largest validation magnitude.
- **Prefix log-ratios.** The 32-, 64- and 128-sample networks on the first 32, 64 and 128 samples (3 looks), each calibrated on validation frames at its own length.
- **Measured above 10 dB and at 0–8 dB, per label:**
  - ρ by a one-way random-effects decomposition over windows within frames;
  - b_n for n = 1…4;
  - for both statistics, at every look: among sequences that crossed a threshold at that look, the fraction wrong, against 1/(1 + e^A);
  - the forced-decision error at the last look, separately.
- **Thresholds.** Wald's α ∈ {0.2, 0.1, 0.05}, and FIRMBOUND-style finite-horizon thresholds fitted on validation as the truncated reference.
- **Counts.** Every point gives both decisions and distinct frames (about 900 per class and label), with a frame-clustered bootstrap.
- **What it can show on 2016:** whether the 4-symbol evidence is correlated within a frame (ρ, b_n), and whether the prefix statistic's stopped decisions are as reliable as their thresholds claim. Not whether Wald holds at small α: there are too few looks for that.

**First experiment, Stage B′ (generator, GPU).**
- **Data.**
  - QAM16/QAM64 (main) and BPSK/QPSK (control, where most bursts should stop at look 1).
  - Bursts of 2,048 samples (256 symbols) at true SNR, with noise set from the burst's average received power.
  - Two conditions:
    - **S**: one random phase, one multipath draw and one carrier offset per burst;
    - **T**: an independent channel draw for every 64-sample window, the same symbols' statistics but windows i.i.d. given the class.
- **Models, 3 seeds each.**
  - `backbone(4)` at 64 samples (8 symbols), for windows;
  - prefix networks at 128, 256, 512, 1,024 and 2,048 samples (looks at doubling lengths);
  - all trained on single frames of their length, under per-frame power normalisation as in the repository.
- **Tests.**
  - Summed SPRT over up to 32 windows;
  - the same with thresholds inflated by 1 + (n − 1)ρ̂, estimated on validation bursts;
  - prefix SPRT over the 6 looks.
  - α ∈ {0.2, 0.1, 0.05, 0.01}, applied to the same bursts.
- **Plotted:**
  - realised error against nominal α for each statistic and condition;
  - average number of windows per class against error, beside the fixed-length curve;
  - ρ̂ and b_n against SNR;
  - the error floor predicted from the fitted u_b distribution, against the realised floor.
- **Decisions.** 5,000 bursts per hypothesis per SNR point (4–5 points where the 64-sample pair error is 10–40%) per condition. An error near 1% is then resolved to about ±0.14 points.
- **The reading.**
  - Under T the summed SPRT must meet α, or the problem is calibration.
  - Under S the gap from T is the price of dependence.
  - If the inflated test still misses at small α while the prefix test does not, the shared-channel component is a floor that no rescaling of window evidence removes.

**Why this is new given the search.**
- The likelihood SPRTs (Lin and Kuo) know their model.
- SPRT-TANDEM and FIRMBOUND report speed–accuracy and Bayes risk on non-RF data, with Markov-order dependence.
- The deep AMC stopping papers (Moore et al., Verbruggen et al.) use softmax or entropy thresholds with no error target.

None reports realised error against nominal α, an intra-burst correlation of a network's evidence, or an independent-window control.

**What would make it a negative result worth keeping.**
- ρ ≈ 0 under S: the network's window evidence is conditionally independent given the class, for example because per-window normalisation removes the shared scale and phase effects. Then the summed SPRT meets α, and the only cost of windowing is the information lost per window (point 2 above). That cost would then be measured exactly, as the ratio of prefix to summed log-ratio means.

## Sources from the web searches

- [Sequential Density Ratio Estimation for Simultaneous Optimization of Speed and Accuracy (arXiv 2006.05587)](https://arxiv.org/pdf/2006.05587)
- [Same paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2006.05587)
- [When is Enough Enough? "Just Enough" Decision Making with RNNs for RFML (ar5iv 2010.06352)](https://ar5iv.arxiv.org/html/2010.06352)
- [When is Enough Enough? (arXiv PDF)](https://arxiv.org/pdf/2010.06352)
- [Decoupling RNN Training and Testing Observation Intervals for Spectrum Sensing Applications, Sensors 22(13):4706](https://www.mdpi.com/1424-8220/22/13/4706)
- [Same paper (HTML)](https://www.mdpi.com/1424-8220/22/13/4706/htm)
- [Sequential decision making for automatic modulation classification, N. Waltman, MIT M.Eng. thesis 2019 (DSpace)](https://dspace.mit.edu/handle/1721.1/128574)
- [Same thesis, full record](https://dspace.mit.edu/handle/1721.1/128574?show=full)
- [Sequential modulation classification of dependent samples, Lin and Kuo, ICASSP 1996 (index record)](https://manuscript.isc.ac/Inventory/49/302983.htm)
- [Survey of automatic modulation classification techniques: classical approaches and new trends (IET Communications, lists the Lin–Kuo papers)](https://www.doi.org/10.1049/IET-COM:20050176)
- [Sequential Change Point Detection for PSK Modulation Switching (arXiv 2610.14208)](https://arxiv.org/pdf/2610.14208)
- [Combining Deep Learning and Linear Processing for Modulation Classification and Symbol Decoding (arXiv 2006.00729)](https://arxiv.org/pdf/2006.00729)
- [A Neural Network Detector for Spectrum Sensing under Uncertainties (arXiv 1907.07326)](https://pdf.arxiv.org/pdf/1907.07326)
- [Cooperative Distributed Sequential Spectrum Sensing (arXiv 1010.1069)](https://arxiv.org/pdf/1010.1069)
- [Cooperative Sequential Spectrum Sensing Based on Level-triggered Sampling (arXiv 1111.5046)](https://arxiv.org/pdf/1111.5046)
- [Cognitive sequential likelihood ratio test, 2016 preprint (UBC)](https://people.ece.ubc.ca/lampe/Preprints/2016-Cognitive-Sequential-LRT.pdf)
