# Idea 3 check: shared symbols, and what a second receiver can and cannot fix at 16 symbols

Checked 2026-12-10. The check was sceptical: the idea was assumed to be already done until the search failed to show it.

**Verdict: partly done.**
- The mechanism and the likelihood half of the question are published. Ozdemir, Varshney, Su and Drozd (arXiv 1211.6631, 2012) prove that receivers sharing a symbol window are dependent. Their Figs. 5–6 measure, at finite N, the product-of-likelihoods rule under complete overlap (condition S) against non-overlapping windows (condition T).
- Deep cooperative classification under condition S is published three times (1909.06031, 2008.06720, 2605.00849).
- Not found anywhere:
  - the deep classifier under S against T;
  - any correlation between receivers' decisions;
  - the coupled likelihood against the product rule at N = 16;
  - a one-receiver predictor (condition R).

## The idea as submitted

**Question.** K receivers see the same 16-symbol QAM16/QAM64 burst through independent noise and fading. How much of the K-receiver fusion gain does the shared symbol sequence remove, for the deep classifier and for the likelihood classifier? Can that gain be predicted from one receiver by re-noising its own frames?

**First experiment.**
- **Data.** Generator BPSK/QPSK/16QAM/64QAM, 128 samples (16 symbols), true SNR 0–20 dB in 2 dB steps. Each receiver applies its own random phase, 8-tap multipath and AWGN.
- **Four conditions:**
  - S: the same symbols reach K receivers;
  - S-ρ: as S, with taps correlated across receivers, ρ ∈ {0, 0.5, 0.9};
  - T: K independent symbol sequences;
  - R: one frame re-noised K times.
- **Model.** `backbone(4)` trained on single-receiver frames, 3 seeds.
- **Genie references on CPU:**
  - (a) the centralised likelihood Π_n Σ_s p(s) Π_k f(r_kn | h_k s);
  - (b) the product of per-receiver likelihoods.
- **Fusion.** Majority, Chair–Varshney, Kam–Zhu–Gray at all orders, and summed calibrated log-ratios.
- **Measured per SNR and K ∈ {1, 2, 3, 4, 8}:**
  - QAM-pair error;
  - conditional error correlation;
  - Chair–Varshney's predicted against realised error;
  - gain under S divided by gain under T;
  - the gap between (a) and (b).
- **Decisions.** 8,000 per point.

## Searches run

**arXiv: 52 query strings** through the helper (metadata and abstract search; unquoted terms are ANDed). An empty result is weak evidence, so the closest papers were opened in full text.

Zero hits:
- "cooperative modulation classification"
- "distributed modulation classification"
- "modulation classification" with each of:
  - "fusion center"
  - "receive diversity"
  - "antenna array"
  - "maximal ratio combining"
  - SIMO
  - "spatial diversity"
  - "wireless sensor networks"
  - "multiple frames"
  - "test-time augmentation"
  - "Chair-Varshney"
  - "number of symbols" sensors
  - "observation length" likelihood deep
  - "average likelihood" deep
  - "maximum likelihood" "neural network" comparison
  - "noise injection" inference ensemble
  - voting antennas
  - diversity fusion deep learning
  - fusion segments long signal
- "modulation recognition" "test-time augmentation"
- "automatic modulation" "multi-sensor"
- "modulation" classification "multiple observations" fusion deep
- "signal classification" "multiple receivers" fusion correlated
- "wireless signal" classification "decision fusion" receivers
- "radio frequency" classification "multiple receivers" fusion
- "decision fusion" "modulation" receivers deep correlated
- "spatial diversity" "temporal diversity" classification deep wireless
- "cooperative spectrum sensing" correlated decisions deep learning fusion
- "hierarchical conditional independence"
- distributed detection "common random signal" dependent observations sensors
- "randomized smoothing" "radio frequency"
- "modulation classification" "likelihood" "deep learning" gap optimal bound short

Searches with hits, each screened:
- "modulation classification" multiple sensors (1: 1409.8370)
- "modulation classification" "multiple receivers" (3)
- "modulation classification" sensors fusion (1: 1211.6631)
- "modulation classification" "decision fusion" (3: 2611.05937, 2004.00378, 1211.6631)
- "modulation recognition" "multi-antenna" (4: 2605.00849, 2512.04899, 2008.06720, 1804.03593)
- "modulation classification" "multiple antennas" (3)
- "modulation recognition" "multiple receivers" (2: 2510.24722, 2008.06720)
- Dulek modulation classification (1)
- Varshney modulation classification (3: 1409.8370, 1303.0775, 1211.6631)
- "modulation recognition" cooperative (2)
- "cooperative radio signal classification" (1: 1909.06031)
- "modulation recognition" "multi-receiver" (1)
- "modulation" "spatially correlated" classification deep (4, all off topic)
- "modulation classification" correlated fading (1, a dataset paper, off topic)
- "conditionally dependent observations" distributed detection (1: 1605.00194)
- "distributed detection" "conditionally dependent" (2: 1605.00194, 1209.4246)
- "distributed detection" correlated observations sensors fusion (2)
- "randomized smoothing" modulation classification (1: 2410.06339)
- "RF fingerprinting" multiple receivers fusion (1: 2303.10691, multi-channel feature fusion, not multi-receiver decisions)

**Abstracts opened:** 1211.6631, 1303.0775, 1409.8370, 1909.06031, 2008.06720, 2605.00849, 2512.04899, 2205.09916, 2001.01395.

**Full-text checks:** 1211.6631 (Sections V-C and VI, Figs. 4–6), 1303.0775 (formulation and Section V), 1409.8370 (likelihood and E-step), 1909.06031 (PDF, Sections IV-A and IV-B), 2605.00849 (datasets and Sections 4.2.1–4.2.3), 2008.06720 (data model and Fig. 5). Also 2205.09916 and 2001.01395, both of which do compare a CNN with an ALRT in AWGN, as the fusion notes say.

**Web search: 4 of the 5 allowed calls.**
1. Centralised against distributed cooperative AMC.
2. The Zhang–Ansari–Su signal-fusion paper.
3. Deep cooperative AMC with correlated receivers, spatial against temporal diversity.
4. Verification of the hierarchical-conditional-independence paper.

## Closest works

| arXiv / source | Title, authors, year | What it did | How the idea differs |
|---|---|---|---|
| 1211.6631 | *Asymptotic Properties of Likelihood Based Linear Modulation Classification Systems*, Ozdemir, Varshney, Su, Drozd, 2012 | States the dependence: sensor observations are independent "if and only if" their symbol windows do not overlap. If they overlap, "even though each sensor noise is independent, the joint conditional distribution at the fusion center cannot be written as a product". Theorem 5: as N → ∞ the product rule over overlapping windows reaches the independent-sensor optimum. **Figs. 5–6 measure this at finite N** (full text): "Dependent Observations" (complete overlap = condition S) against "Independent Observations" (non-overlapping = condition T), both with the product rule. Settings: coherent, known SNR, AWGN, 0 dB, L × N fixed (1000 or 3000), 10⁴ Monte Carlo runs. 16PSK vs 16QAM converges by N = 250, L = 4; 64/128/256-QAM by N = 1000, L = 3. "Modulations with larger constellation sets require more number of observations". Under independence "P_e is identical for all the points where L × N is constant". | **This is the likelihood half of the question, answered qualitatively.** Shared symbols cost gain at small N, the cost shrinks with N, and it is slower for dense QAM. Not done: no fading, no unknown phase, only the product rule (b) and never the coupled rule (a), and the N = 16 values exist only in the figure (not extractable as text). No deep classifier, no hard-decision correlation. **The fusion notes' statement that "the size of the loss at finite N is not given" is too strong**: Figs. 5–6 give it for this setting. |
| 1303.0775 | *Hybrid Maximum Likelihood Modulation Classification Using Multiple Radios*, Ozdemir, Li, Varshney, 2013 | **Writes rule (a) exactly**: p_i(r \| u) = M^(−N) Π_n Σ_m Π_l p(r_ln \| I_n^m, u), with L radios seeing "the same communication signal" under independent flat Rayleigh block fading. Unknown gain, phase and N0 are estimated by EM. 16/32/64-QAM, N = 500: P_c at 5 dB rises from about 0.54 with one radio to 0.88 with four. Close to a clairvoyant ALRT. Notes that an earlier antenna-array method (Abdi et al., MILCOM 2004) ignored "the coupling (due to common received constellation symbols)". | Reference (a) exists, with the shared-symbol coupling named as the point. It is compared with one radio and with a clairvoyant bound, **not with the product rule (b)**, and at N = 500, not 16. |
| 1409.8370 | *Asynchronous Linear Modulation Classification with Multiple Sensors via Generalized EM Algorithm*, Ozdemir, Wimalajeewa, Dulek, Varshney, Su, 2015 | The same coupled likelihood with unknown time offsets. The E-step computes P(I_n \| y_n,1 … y_n,L), the symbol posterior given all sensors (full text). Shows large multi-sensor gains at low SNR with "a small number of samples (in the order of hundreds)". | The same as above: coupled rule against one sensor, no product-rule comparison, no S against T. |
| 1909.06031 | *Deep Learning for Cooperative Radio Signal Classification*, Zheng, Chen, Yang, 2019 | **Condition S with deep networks**: "the same transmitted signal is simulated, and it arrives at the receiving node after different delays, different phase offsets, different frequency deviations, different amplitude attenuations, and different noises". 64 symbols, 8 sps. Decision fusion (voting) is worst, feature fusion is next, and signal fusion is best. Doubling the nodes buys about 1 dB (feature fusion) or 2 dB (signal fusion). Decision fusion's "performance gain is not significant enough" (full text). | S is measured, but there is no T control, so it cannot say how much of the shortfall is due to the shared symbols. No error correlation and no likelihood reference. Voting only. |
| 2008.06720 | *Deep Modulation Recognition with Multiple Receive Antennas*, Li, Peng, Wang, 2020 | Per-antenna CNNs averaged ("Co-AMC", direct averaging) against learned multi-view fusion; i.i.d. Rayleigh across antennas. Eight antennas improve noise tolerance by about 10 dB and accuracy by up to 30% near 0 dB (full text). | Condition S with independent fading. No T, no correlated antennas, no correlation of decisions. |
| 2605.00849 | *Deep Learning for Multi-Antenna Modulation Recognition of Radio Signals* (MAMR-IQ), Chen, Zheng, Chen, Pei, Xuan, Yang, 2026 | 64-symbol frames, 12 classes, 2–16 antennas. Concatenating the antennas' IQ into one ResNet beats direct voting and weight averaging. With random phase across antennas, voting and averaging are only "slightly higher" than one antenna (full text). | The same as above. The flat voting curve is reported but not explained, and spatial correlation is not modelled. |
| 2510.24722 | *Distributed learning for automatic modulation recognition in bandwidth-limited networks*, Rashvand et al., 2024/2025 | Six receivers each with "a partial perspective" of the same RF signal: 41% alone, 91% centralised, consensus voting "marginally lower" (abstract). | Real multi-receiver data with no correlation analysis and no time-diversity control. |
| Hao Chen, Biao Chen, P. K. Varshney, *A New Framework for Distributed Detection With Conditionally Dependent Observations*, IEEE TSP 60(3):1409–1419, 2012 (not on arXiv; web search) | Hierarchical conditional independence: a hidden variable makes sensor observations conditionally independent. One of its two worked examples is "a random signal in independent noise". | **The shared symbol sequence is exactly such a hidden variable.** The dependence structure of condition S is a known special case. What is new is measuring the hidden variable's effect on a deep classifier at N = 16. |
| 2410.06339 | *Filtered Randomized Smoothing: A New Defense for Robust Modulation Classification*, Zhang, Zhong, Tandon, Krunz, 2024 | Re-noises an input many times and votes, as an adversarial defence. | This is condition R's mechanics, but for robustness. It is not used to predict a multi-receiver gain. |
| Markovic & Dukic, cooperative AMC papers 2013–2015 (not on arXiv; fusion notes, web search) | Cumulant-based cooperative AMC in multipath fading. A Belgrade thesis reports centralised data and decision fusion worst under realistic multipath, and sensitive to mismatched reference values. | Cumulant classifiers, no deep network, and no S against T. |
| Zhang, Ansari, Su, *Multi-sensor signal fusion-based modulation classification by using wireless sensor networks*, WCMC 15(12):1621–1632, 2015 (web search) | Signal-level fusion of sensors before a moment-based classifier, in AWGN and flat fading. | No comparison with decision fusion was found in the search results, and no S against T. |

## What is done and what remains

**Done:**
1. Shared symbols make receivers dependent, and this matters at finite N: 1211.6631, with numbers in Figs. 5–6. In general form it is also hierarchical conditional independence (Chen, Chen, Varshney 2012).
2. The coupled centralised likelihood (a) is written and evaluated: 1303.0775 and 1409.8370.
3. Deep multi-receiver classification under condition S: 1909.06031, 2008.06720 and 2605.00849. Decision voting barely helps in two of them.

**Open:**
1. **Any deep-classifier measurement of S against T.** Nobody has separated the shared-symbol loss from everything else in deep cooperative AMC.
2. **Correlation between receivers' decisions.** No AMC paper found estimates it. Chair–Varshney's predicted against realised error has never been reported for multi-receiver AMC.
3. **(a) against (b) at N = 16** for QAM16/QAM64. Under a known flat channel and equal noise, (a) under S equals one receiver's ALRT on the maximal-ratio-combined frame, so it is a short calculation. It is a cheap extension of 1211.6631 Fig. 5, not a contribution on its own.
4. **Condition R as a one-receiver predictor.** Not found.
5. **Correlated channels across receivers (S-ρ) with deep classifiers.** Not found. 2605.00849 models a random phase across antennas only.

## Feasibility for this reader

**Data.** Self-generated with the repository's own generator (`src/modem.py`), so there is no access problem and every quantity is exactly defined. That suits a detection-theory reading.

**Compute.**
- Three `backbone(4)` trainings at 128 samples fit one Colab GPU in hours. The reader's four-class 2016 runs converged at 16–46 epochs.
- Inference on a few million 128-sample frames takes minutes to tens of minutes.
- Fusion and flat-fading likelihoods run on CPU: 16 × 64 × K terms per burst.
- One to two weeks of work.

**The most likely ways the first experiment would mislead, most serious first:**
1. **The generator's SNR removes the diversity being tested.** `modem.awgn` sets the noise power from each frame's own measured power after `modem.multipath`. Every receiver therefore gets exactly the same SNR, whatever its fading draw. Rayleigh fading then creates no SNR diversity, which is where most of the cooperative gain in 1303.0775 and 2008.06720 comes from. Condition S would look worse than it does in the literature for a reason that has nothing to do with shared symbols. The noise power also follows the realised energy of the 16 symbols, which is itself shared across receivers under S. Fix: define N0 from the average received power, and state it.
2. **The "genie" with 8-tap multipath is not a bound.** The formula Π_n Σ_s Π_k f(r_kn | h_k s) assumes one complex gain per receiver. With `multipath` (exponential profile, delay spread 2 samples, 8 taps) the matched-filter samples carry ISI. The 128-sample window also cuts RRC tails of neighbouring symbols (`linear_digital` crops from a longer stream). The exact likelihood would need a trellis over the symbols. Fix: run the genie references on a flat channel only, and call any multipath version a reference, not a bound.
3. **At 16 symbols the likelihood classifier has essentially no symbol-draw floor.** With a known flat channel, 64QAM is confusable with scaled 16QAM only if all 16 symbols fall on the inner 4 × 4 sub-grid: (16/64)^16 ≈ 2 × 10⁻¹⁰. So in the genie's 5–30% band the errors come from noise, which K receivers do average out. Comparing the network and the genie at the same SNR would then confound "shared symbols" with "different operating point". Fix: compare at matched single-receiver error. Expect the "symbol-limited" story, if it holds, to be a property of the network, not of the information in the frame. The reader's finding 5 was on RML2016.10a, whose label is not an SNR and which carries fading and offsets the generator lacks. The generator may show no 16-symbol floor at all, so check that first.
4. **Condition R cannot predict condition S.** R keeps the channel and re-draws only the noise, so its copies share the symbols *and* the channel. By the law of total variance, R's error correlation is S's plus the channel's share. R can only overstate the dependence and understate the gain. A "failure" of R is then a prediction, not a finding.
5. **The fusion-rule comparison collapses.** Receivers under S and T are exchangeable (i.i.d. channels and noise). With equal local error rates, Chair–Varshney is a count threshold, and so is the optimal correlated rule. Majority, Chair–Varshney and Kam–Zhu–Gray then differ only in the vote count at which they switch. At K = 8, "all orders" means 256 cells per hypothesis, estimated from 4,000 bursts. The informative quantity is the distribution of the vote count, not the rule.

## Rewritten question

**Is a deep classifier's QAM16/QAM64 error at 16 symbols a property of the symbol draw, which every receiver shares, or of the channel and noise, which receivers do not share? How much of it can no number of receivers remove?**

Define p(s) as the classifier's error probability on one fixed 16-symbol sequence s, averaged over independently drawn receiver channels and noise. Receivers are conditionally independent given s, which is the hierarchical conditional independence of Chen, Chen and Varshney (2012) with s as the hidden variable. Then:
- the K-receiver majority error is E_s[P(Binomial(K, p(s)) > K/2)];
- its limit as K → ∞ is P(p(s) > 1/2): the part of the error that space diversity cannot touch and time diversity removes;
- the pairwise conditional error correlation under S is the intra-class correlation Var_s(p(s)) / (p̄(1 − p̄)).

**What is measured.**
1. The distribution of p(s) for `backbone(4)` and for the flat-channel genie ALRT, at matched single-receiver error between 5 and 30%.
2. Whether the first two moments of the vote count at K = 2 (a beta-binomial fit) predict the measured error at K = 3–8 under S.
3. How much condition R overstates the correlation: the channel's share, E_s Var_h p(s, h).

**First experiment, sized for one Colab GPU.**
- **Data.**
  - Generator 16QAM and 64QAM only, scored through `backbone(4)`'s pairwise QAM decision as in `tools/binary_fusion.py`.
  - The model is trained on the four classes with single-receiver frames, 3 seeds.
  - Noise is set from the average received power, so fading creates SNR diversity.
  - Two channels: (i) flat Rayleigh with uniform phase (one tap per receiver); (ii) `modem.multipath` as is.
- **Bursts.** Per hypothesis and per SNR point in the single-receiver 5–30% band (about 4–5 points): 4,000 symbol sequences, each received by M = 32 independent receivers.
  - Condition S takes K-subsets of the 32 receivers of one sequence.
  - Condition T takes K receivers of K different sequences.
  - Condition R keeps one channel per sequence and re-draws only the noise, 32 times.
  - That is 8,000 bursts per plotted point, 256,000 frames per SNR and condition, a few million frames in all.
- **Genie (flat channel only).**
  - (a), the coupled rule, which under a known flat channel equals the single-receiver ALRT on the maximal-ratio-combined frame (a unit test);
  - (b), the product rule.

  Both are run under S and T at N = 16. This extends 1211.6631 Fig. 5 to fading, QAM16/64 and the coupled rule.
- **Reported per SNR and K ∈ {1, 2, 3, 4, 8}:**
  - majority error under S, T and R, with the number of decisions behind each point;
  - the estimated p(s) histogram, with the binomial sampling noise of M = 32 removed from its variance;
  - the space-irreducible fraction P(p(s) > 1/2), with a bootstrap interval;
  - the K = 2 beta-binomial prediction against the measured K = 3–8 error;
  - the channel share of the dependence, R against S;
  - Chair–Varshney's predicted against realised error, and the soft sum of calibrated log-ratios against the best count threshold.
- **Second step, only if (i) shows a non-trivial P(p(s) > 1/2).** Correlate the taps across receivers (ρ ∈ {0.5, 0.9}). Correlated channels move the dependence from s alone towards (s, h), so they should move S towards R.

**Why this is new given the search.**
- 1211.6631 has S against T only for the likelihood product rule in coherent AWGN.
- The deep cooperative papers have S only, with no T and no correlation.
- No paper found estimates a per-sequence error distribution, a space-irreducible error, or a one-receiver bound on the multi-receiver gain for any modulation classifier.

**What would make it a negative result worth keeping.** If P(p(s) > 1/2) is near zero for the network as well as for the genie, then the network's 16-symbol errors are not symbol-limited, and voting across receivers fails for another reason. Candidates are the SNR definition and calibration, which the R/S/T comparison then isolates.

## Sources from the web searches

- [Hybrid Maximum Likelihood Modulation Classification Using Multiple Radios (ar5iv 1303.0775)](https://ar5iv.arxiv.org/html/1303.0775)
- [Asymptotic Properties of Likelihood Based Linear Modulation Classification Systems (ar5iv 1211.6631)](https://ar5iv.labs.arxiv.org/html/1211.6631)
- [Distributed Hybrid Two-Stage Multi-Sensor Fusion for Cooperative Modulation Classification (Sensors 2019, PMC6806176)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6806176/)
- [University of Belgrade doctoral thesis on cooperative AMC (phaidrabg)](https://phaidrabg.bg.ac.rs/open/o:11808)
- [Cooperative cumulants-based modulation classification in distributed networks (Arizona record)](https://experts.arizona.edu/en/publications/cooperative-cumulants-based-modulation-classification-in-distribu/)
- [Distributed automatic modulation classification with multiple sensors (NJIT)](https://digitalcommons.njit.edu/fac_pubs/6078)
- [Multi-sensor signal fusion-based modulation classification by using wireless sensor networks (NJIT)](https://digitalcommons.njit.edu/fac_pubs/6830)
- [Zhang, Ansari, Su WCMC paper (PDF, NJIT)](https://web.njit.edu/~ansari/papers/13WCMC.pdf)
- [US8295409B1, Signal modulation classification device using distributed sensors](https://patents.google.com/patent/US8295409)
- [Deep Modulation Recognition with Multiple Receive Antennas (arXiv 2008.06720)](https://arxiv.org/abs/2008.06720v2)
- [Multihydrophone Fusion Network for Modulation Recognition (PMC9103318)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9103318/)
- [Distributed learning for automatic modulation recognition in bandwidth-limited networks (arXiv 2510.24722)](https://arxiv.org/pdf/2510.24722)
- [Deep Learning for Multi-Antenna Modulation Recognition of Radio Signals (arXiv 2605.00849)](https://arxiv.org/abs/2605.00849)
- [A New Framework for Distributed Detection with Conditionally Dependent Observations (Syracuse repository)](https://surface.syr.edu/eecs/230)
- [Same paper, bibliographic record (researchr)](https://researchr.org/publication/ChenCV12/bibtex)
- [Same paper (Boise State record)](https://experts.boisestate.edu/en/publications/a-new-framework-for-distributed-detection-with-conditionally-depe/)
- [Fusion of Correlated Decisions Using Regular Vine Copulas (arXiv 1803.09350)](https://arxiv.org/pdf/1803.09350)
