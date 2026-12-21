# Idea 2 check: the likelihood ladder

Checked 2026-12-10. Sceptical search: the starting assumption was that the
idea has already been done, and that assumption was held until the search
failed to support it.

## The idea as proposed

**Question.** Above 10 dB the four-class box (BPSK, QPSK, QAM16, QAM64 on
RML2016.10a) makes 2,421 / 6,443 / 10,431 errors in 42,000 decisions at
16 / 8 / 4 symbols, almost all QAM16 <-> QAM64. Is that the lowest error any
classifier can reach from so few symbols? If not, which unknown opens the gap
between the network and the optimum: phase and gain, symbol timing, or
multipath and offset walks?

**First experiment as proposed.** The generator (`modem.py`, RRC 0.35,
8 samples per symbol). A ladder that adds one unknown per rung: L0 AWGN with
everything known; L1 unknown phase and gain (Rician K = 4); L2 unknown symbol
timing as well; L3 the 2016 channel rebuilt in GNU Radio 3.10. References:
exact ML at L0, ALRT by grid integration at L1–L2, and at L3 a bracket between
a genie that knows the channel and an HLRT with a blind channel estimate.
ICRNNA on the QAM pair, 4 rungs x 4 lengths x 3 seeds = 48 runs, true
per-sample SNR 10/15/20/25 dB, 20,000 decisions per point, an acceptance check
of the L3 replica against the pickle, and the gap reported in equivalent
symbols.

## Verdict: partly done

Every component exists. What I did not find is the combination:

- likelihood classifiers for linear modulations with unknown phase, gain,
  timing and frequency-selective fading;
- comparisons of a deep network against an ALRT or coherent-ML curve;
- the claim that networks do not use the Bayes-optimal statistics.

No paper I found compares a converged deep network with a likelihood
reference rung by rung, adding one nuisance at a time. None does it at 4–32
symbols, and none on a RadioML-style channel. None asks whether RadioML's
QAM16/QAM64 floor is a Bayes floor. The two papers that do put a network
against a likelihood curve use AWGN and one long frame (100 and 1,000
symbols).

The search has limits. The arXiv search helper ranks poorly: it missed
2205.09916 and 2001.01395, which are known to be relevant, until they were
opened by id. Most classical likelihood-AMC work is in IEEE journals and is
not on arXiv. That includes Wei & Mendel 2000, Panagiotou et al. 2000,
Hameed–Dobre–Popescu 2009 and Chavali & da Silva 2011. I could not open those
and only know them through abstracts and citations. A finite-N ALRT curve for
16QAM vs 64QAM with unknown phase may already be in one of them. If so, it
would cover the reference half of L1, not the comparison with a network.

## Searches run

**arXiv, through the helper (52 queries).** Many came back empty because the
engine does not handle long phrases. Relevant hits are noted after each query.

1. `"modulation classification" "likelihood ratio" "deep learning"` — 0
2. `modulation classification likelihood deep learning` — 2211.00748
3. `"modulation classification" "average likelihood"` — 1211.6631
4. `"modulation classification" ALRT` — 1211.6631
5. `"modulation classification" HLRT` — 1211.6631
6. `"modulation classification" "upper bound" likelihood` — 1605.07505 (MIMO), 1307.4430 (MIMO-OFDM); not relevant
7. `"modulation recognition" "maximum likelihood" "neural network"` — 2105.13746 (adversarial)
8. `"modulation classification" "maximum likelihood" CNN` — 2008.04874
9. `likelihood-based modulation classification` — 2008.04874, 2004.00378, 1610.03362; nothing new
10. `modulation classification maximum likelihood unknown phase` — 1409.8370
11. `modulation classification timing offset likelihood` — 1409.8370
12. `modulation classification Bayes optimal` — 2103.14977
13. `modulation classification optimal classifier gap deep` — nothing relevant
14. `modulation classification number of symbols` — nothing relevant
15–20. Six natural-language versions of the suggested phrases (DL approaching ML performance; NN compared with likelihood classifier; QAM order identification; blind constellation order, short observation; fundamental limit; KL distance / error exponent) — 0 relevant each
21. `"modulation classification" likelihood` — adds 1303.0775 and 2610.14208
22. `"modulation recognition" likelihood` — nothing new
23. `"modulation classification" "maximum likelihood"` — nothing new
24. `"modulation classification" optimal` — 2001.01395, 1302.4773, 2009.02023, 2405.11263
25. `"modulation classification" "expectation maximization"` — 1409.8370, 1303.0775
26. `"modulation classification" Gibbs` — 1408.0765, 1509.03353
27. `"modulation classification" "model-driven"` — 0
28. `"modulation format identification" "maximum likelihood"` — 0
29. `"modulation classification" "timing offset"` — 1409.8370
30. `"modulation classification" "frequency-selective"` — 1408.0765
31. `"modulation format identification" deep` — 0
32. `"automatic modulation" "Bayes error"` — 0
33. `RadioML "upper bound"` — 0
34. `"modulation classification" "theoretical" "probability of error"` — 0
35. `"modulation classification" "short observation"` — 0
36. `"modulation classification" "few symbols"` — 0
37. `modulation format identification` — optical-network papers only (2104.14475, 2406.13549); none compares with ML
38. `RadioML bound` — 2611.05937 (cumulant + CNN fusion; no bound)
39. `"RF fingerprinting" "likelihood ratio"` — 0
40. `"wireless signal" classification "Bayes optimal"` — 0
41. `"simulation-based inference" modulation` — nothing in RF
42. `"signal classification" "likelihood ratio" neural` — 0
43. `constellation classification "deep learning" "maximum likelihood" QAM` — 0
44. `"automatic modulation" ALRT` — 0
45. `modulation recognition upper bound` — 2312.13023 (open set); not relevant
46. `16QAM 64QAM classification` — 2608.28865, 2508.06829; no likelihood reference
47. `modulation classification theoretical performance` — 2610.14208 (sequential PSK switch detection)
48. `modulation classification Rician fading` — 2510.19985, 2310.08021; no likelihood reference
49. `modulation classification nuisance parameters` — 0 relevant
50. `modulation classification observation length` — 0 relevant
51. `Bayes error RadioML` — 0
52. `modulation classification signal length accuracy` — 2405.11263 (long signals); no bound

**Opened by id (abstract, and full text with `find` where the abstract did
not settle it):** 2205.09916, 2001.01395, 1211.6631, 2211.00748, 2103.14977,
1409.8370, 1303.0775, 1408.0765, 1302.4773, 2008.04874, 2009.02023,
2612.12921, 2610.14208, 2412.08251, 2611.05937, 2604.08783, 1911.04970,
1811.06103, 2301.11773.

**WebSearch (5 of 5 allowed).**

1. DL vs ALRT with unknown phase and timing, by number of symbols, 16QAM/64QAM
   (extended). No direct comparison found. Surfaced Ge et al., Sensors 2021.
2. Hameed–Dobre–Popescu, "On the likelihood-based approach to modulation
   classification". A catalogue abstract only: HLRT and QHLRT with unknown
   amplitude, phase and noise power, plus a QHLRT upper bound, with BPSK/QPSK
   as the case study. No curves by number of symbols retrieved.
3. CNN vs HLRT/ALRT benchmark under fading with unknown phase and timing,
   2021–2025 (extended). No such paper found. The summary credited 1911.04970
   with "CNN approaches perfect-channel ML and beats EM/ECM". The arXiv text
   of 1911.04970 contains no such comparison, so the claim is untraced.
4. A follow-up on that claim. It could not be traced. **[UNVERIFIED]**
5. Ge et al., Sensors 2021. Authors and setup confirmed. An ML comparison is
   mentioned, but its content could not be confirmed.

## Closest works

| arXiv / ref | Title, authors, year | What it did | How the idea differs |
|---|---|---|---|
| 2205.09916 | *Modulation and Classification of Mixed Signals Based on Deep Learning*, J. Xu, Z. Lin, 2022 | CNN vs ALRT on {BPSK, 4QAM, 8PSK, 16QAM}, AWGN, sequence length L = 100. Body, Fig. 10(a): "the CNN-based modulation classification method has a small gap from the upper bound of ALRT" | AWGN only, one length, no nuisance ladder, no 64QAM, no RadioML channel. The gap is shown, not measured per nuisance |
| 2001.01395 | *Accumulated Polar Feature-based Deep Learning ...*, C.-F. Teng, C.-Y. Chou, C.-H. Chen, A.-Y. Wu, 2020 | Coherent ML (their ref. [13]) treated as "the upper bound for the recognition accuracy" under AWGN. QPSK/8PSK/16QAM/64QAM, symbol length N = 1000. The polar-feature CNN is "very close to the upper bound under high SNR" | 1,000 symbols, AWGN, coherent ML only. Channel effects are handled by an NN channel estimator, not by a reference with nuisance |
| 2211.00748 | *Maximum Likelihood Distillation for Robust Modulation Classification*, J. Maroto, G. Bovet, P. Frossard, 2022 | Coherent ML posteriors (known channel, matched filter, symbol-sampled) used as **training labels**. 8 sps, RRC 0.35, 1024 samples, AWGN and Rician/Rayleigh. Says that adding parameter uncertainty to ML "makes it much more costly computationally, without being more performant than neural networks", but reports no measurement of this | The same transmitter as the project's generator. But ML is a teacher, not a floor: no ML error is reported per nuisance, there is no symbol-count sweep, and the claim above is untested |
| 2103.14977 | *On the benefits of robust models in modulation recognition*, Maroto, Bovet, Frossard, 2021 | Adversarial analysis: DNNs "do not base their decisions on signal statistics that are important for the Bayes-optimal modulation recognition model" | Qualitative; no error floor computed |
| 1211.6631 | *Asymptotic Properties of Likelihood Based Linear Modulation Classification Systems*, O. Ozdemir, P. K. Varshney, W. Su, A. L. Drozd, 2012 | HLRT error vanishes as N grows; "the same result cannot be proven for ALRT". Also covers decision fusion across sensors | Asymptotic only. No finite-N error at 4–32 symbols, no network |
| 1409.8370 | *Asynchronous Linear Modulation Classification with Multiple Sensors via Generalized EM*, O. Ozdemir, T. Wimalajeewa, B. Dulek, P. K. Varshney, W. Su, 2015 | Hybrid ML via GEM with unknown **time offset, phase and amplitude**. RRC 0.3, span 8T. Compared against a "Clairvoyant classifier" that knows the nuisance vector. BPSK/QPSK/8PSK/16QAM, N = 100, 500 Monte Carlo runs | Already does L0 vs L2 for likelihood methods, but at N = 100, without 64QAM and with no network. Its GEM is ready-made machinery for the L2 HLRT |
| 1303.0775 | *Hybrid Maximum Likelihood Modulation Classification Using Multiple Radios*, O. Ozdemir, R. Li, P. K. Varshney, 2013 | EM-based HLRT for amplitude-phase modulations, fusion across radios | No network; not short frames |
| 1408.0765 | *Modulation Classification via Gibbs Sampling Based on a Latent Dirichlet Bayesian Network*, Y. Liu, O. Simeone, A. M. Haimovich, W. Su, 2014 | Bayesian classification over **frequency-selective fading** by Gibbs sampling, with a fix for its convergence problem | No network. Gives the machinery for an L3 reference that is an estimate, not only a bracket |
| 1302.4773 | *Optimal Discriminant Functions Based On Sampled Distribution Distance ...*, P. Urriza, E. Rebeiz, D. Cabric, 2013 | A Bayes-derived discriminant on CDF test points | Feature-based; not a floor |
| 2612.12921 | *SigInt at the Physical Layer: Blind Recognition of High-order Modulations*, G. Oligeri, I. Huso, S. Sciancalepore, 2026 | Over-the-air 4-QAM to 1024-QAM. C42 "cannot reliably separate modulation orders beyond 16-QAM, regardless of observation time". A one-class autoencoder on raw IQ reaches AUC >= 0.993 from 8 ms | No likelihood reference; long observations. It does show that raw IQ separates QAM orders that C42 cannot |
| 1911.04970 | *Robust and Fast AMC with CNN under Multipath Fading Channels*, K. Tekbıyık et al., 2020 | HisarMod2019.1 dataset. Criticises RML2016.10a's channel ("only considers two distributions for channel models for a single tap configuration") | No likelihood comparison in the arXiv text |
| 2301.11773 | *Automatic Modulation Classification with Deep Neural Networks*, C. Harper, M. Thornton, E. Larson, 2023 | Architecture ablation on RML2018, including short bursts | No reference classifier |
| (not arXiv) | Z. Ge, H. Jiang, Y. Guo, J. Zhou, *Accuracy Analysis of Feature-Based AMC via Deep Neural Network*, Sensors 21(24) 8252, 2021 | Feature DNN under Gaussian noise, phase and frequency offset, non-Gaussian noise and flat fading. MQAM at N = 512 | ML comparison mentioned; content **[UNVERIFIED]** |
| (not arXiv) | F. Hameed, O. A. Dobre, D. C. Popescu, IEEE TWC 8(12):5884–5892, 2009 | HLRT/QHLRT with unknown amplitude, phase and noise power, plus a QHLRT upper bound; BPSK/QPSK case study (catalogue abstract) | The reference half of L1, with no network. Whether it has 16/64QAM curves by N is **[UNVERIFIED]** |

Also seen and judged not relevant: 2008.04874 (ML on CNN-derived features,
not on the signal), 2009.02023 (Chain-Net), 2610.14208 (sequential detection
of a PSK switch in AWGN), 2412.08251, 2611.05937, 2604.08783, 1811.06103.

## What remains open

1. **No network-vs-Bayes comparison below 100 symbols.** Every comparison
   found is at 100 or 1,000 symbols, in AWGN. Nothing is at 4–32 symbols.
2. **No per-nuisance attribution.** Classical work compares clairvoyant, HLRT
   and ALRT classifiers with no network (1409.8370, Hameed et al.). DL work
   compares a network with coherent ML (2205.09916, 2001.01395). Nobody adds
   one nuisance at a time and records where the network's error leaves the
   reference's.
3. **No Bayes reference for RadioML's channel.** In particular, no reference
   for the three fractional-delay taps of the 2016 dynamic channel model, and
   no answer to whether RML2016.10a's QAM16/QAM64 floor is Bayes.
4. **An untested claim.** Maroto et al. say that ML with parameter uncertainty
   is "not more performant than neural networks" (2211.00748). They give no
   numbers. The ladder would measure exactly that.

## Feasibility for this reader

**Data.** All of it is available. The RML2016.10a pickle is public. The
generator (`src/modem.py`) and the GNU Radio 3.10 rebuild of the 2016 channel
(`tools/rml2016_channel_snr.py`, with the generator's own
`dynamic_channel_model(..., K=4, [0.0, 0.9, 1.7], [1, 0.8, 0.3], 8, ...)`)
are already in the repository.

**Compute.**
- Two-class ICRNNA runs on 4–32 symbol frames take minutes each on one Colab
  GPU, so 48 runs is a day.
- Grid ALRTs at L1–L2 take minutes on a GPU. For example: 20,000 frames x
  64 phases x 16 gains x 8 timings x 16 symbols x 64 points ≈ 10^11 simple
  operations.
- GNU Radio runs on CPU. The project already has it under Python 3.12.

**How the first experiment is most likely to mislead.** In order of
likelihood:

1. **The L0 "exact ML" is not exact for a window cut from a stream, and the
   project's own data already prove it.**
   - `modem.py` crops frames out of a continuous RRC pulse train (span 10,
     ramp-up discarded). So does the 2016 pickle. The window therefore holds
     partial pulses and tails of symbols outside it.
   - A likelihood written as "product over N symbols of a sum over
     constellation points" ignores both.
   - The test case is the four-class run at 32 samples (4 symbols), above
     10 dB:
     - The network loses **809 of 10,500 QPSK frames to BPSK (7.7%)**.
     - A classifier that sees only 4 whole symbols must lose every QPSK frame
       whose four symbols fall on one diagonal: (1/2)^3 = **12.5%**.
     - The network does better than the "bound" by a third, so the window
       carries more than 4 symbols' worth of information.
   - Consequence: a symbol-based reference at 4–8 symbols will be beaten by
     the network. "Network below the floor" would then be read as a bug or a
     learning floor, when it is really a wrong floor.
   - The reference must work on the raw window and marginalise the
     out-of-window symbols. Out-of-window symbols are linear in the window, so
     they can be sampled (Monte Carlo) or bounded. It must also pass the PSK
     check: on the BPSK/QPSK pair at 32 samples it has to beat 7.7%.
2. **L0–L2 will probably say nothing, because both errors will be about zero.**
   *(Inference, by counting.)*
   - At high SNR a coherent receiver can confuse a 64QAM frame with 16QAM only
     when every symbol falls in the inner 4x4 points. That happens with
     probability (1/4)^N:
     - 0.39% at N = 4 (41 of 10,500 frames);
     - 1.5e-5 at N = 8;
     - 2e-10 at N = 16.
   - Unknown phase and gain add little at 16 symbols and high SNR: a 16QAM
     frame fits the 64QAM lattice only at about twice the gain.
   - The proposed per-sample SNRs of 10–25 dB are Es/N0 of 19–34 dB at 8 sps
     (+9.03 dB). In the pickle the QAM pair sits at per-sample >= 17 dB
     (Es/N0 >= 26 dB) from label +2 up, where 64QAM symbol error is about
     1e-5.
   - The pickle's network, by contrast, misses 10.7% of QAM decisions at
     16 symbols (QAM16 86.7%, QAM64 91.9% recall) and about 45% at 4 symbols.
     Both are flat in SNR.
   - Unless ICRNNA fails even on clean L0–L2 frames, the whole floor lives in
     L3 or in features of the pickle, and 36 of the 48 runs measure a known
     zero.
     - *2026-12-21 (`QAM_FLOOR_2016.md`): it does fail, at 700 training frames
       per cell. A replica of the generator with the 2016 channel replaced by
       AWGN and one random phase per frame gives 9.97–11.43% QAM pair error,
       so the floor lives neither in L3 nor in features of the pickle; with 8×
       the frames it falls to 1.26% (AWGN) and 1.39% (replica channel). More
       frames also brought 8× the gradient updates, and the two are not yet
       separated. On the pickle "flat in SNR" is flat in the label: its
       measured SNR stops near 20 dB from label +4 for the QAMs, cause
       unknown. The replica's floor is flat while its measured SNR rises.*
   - The 2018 counterpart agrees: 40,654 of 40,656 correct above 10 dB at 128
     symbols.
     - *2026-12-21: confounded. 2018 also had 2,048 frames per cell (about
       1,400 training) against 1,000, so it does not isolate frame length
       (`QAM_FLOOR_2016.md`).*
3. **The L3 bracket will almost surely contain the network.**
   - The genie that knows the taps will be near zero.
   - A blind HLRT with three complex taps estimated from 16 symbols will be
     poor.
   - The 2016 channel is not flat. Taps at 0.9 and 1.7 samples turn the phase
     by 0.48 and 0.9 rad at the band edge of an RRC 0.35 signal at 8 sps.
   - *(Inference)* The residual ISI is plausibly what makes the pickle's QAM
     floor flat in SNR. That is exactly the rung the proposed bracket cannot
     resolve.
     - *2026-12-21: not supported. The floor is there without the channel at
       700 training frames per cell and falls with more frames (notes under 2
       above; `QAM_FLOOR_2016.md`).*
   - A tighter route exists. Given the symbols, the window is linear in the
     tap gains. With fD = 1 Hz the gains are static per frame: Rayleigh, with
     Rician K = 4 on the line-of-sight tap. They can therefore be integrated
     in closed form, with a 1-D grid over the LOS phase. The sum over symbol
     sequences can be estimated by Gibbs sampling (Liu, Simeone, Haimovich,
     Su, 1408.0765). That gives an estimate, not only a bracket. It is harder
     code, but it is the part that would be new.
4. **"Learning floor" mixed up with a data floor.**
   - The pickle has 1,000 frames per class and label. The generator is
     unlimited.
   - A gap that closes with 10x more training frames is a sample-size floor,
     not an architecture floor.
   - Report a learning curve (for example 10k / 100k / 1M frames per class)
     at the rung where the gap appears.
5. **Side information.** An ALRT given the true noise variance has side
   information that a network trained across SNRs does not have. Either give
   the reference the same ignorance (integrate N0) or train the network per
   SNR.
6. **Acceptance check.** The pickle's QAM constellations behave as if never
   scaled: QAM64 is 5.7 dB above QAM16 at the same label (finding 4). A
   replica that normalises power will fail the check for a reason unrelated to
   the channel.

**Feasibility, in short.** L0–L2 are easy and fit the time and compute. L3 is
the only informative rung, and it is the hard one. The idea is feasible if it
is re-centred on L3 and the crop, with L0–L2 kept as one-day sanity checks.

## Rewritten question

> In RML2016.10a's four-class box, about 10.7% of QAM16/QAM64 decisions
> above +10 dB are wrong at 128 samples and about 45% at 32. This is flat
> across a range where 64QAM symbol error is about 1e-5. A receiver that sees
> N whole symbols coherently would err on fewer than (1/4)^N of 64QAM
> frames.
>
> Which step of the 2016 generation chain turns that near-zero count into the
> observed floor? The candidates are: cutting the frame out of a continuous
> RRC stream; unknown phase, gain and timing; or the three-tap
> fractional-delay fading channel.
>
> On the step where the floor appears, is ICRNNA within a stated margin of a
> Monte Carlo Bayes classifier? That classifier works on the raw window, adds
> up the out-of-window symbols, and integrates the tap gains in closed form.

*2026-12-21: answered by a replica of the generator instead of the ladder
(`QAM_FLOOR_2016.md`). No step of the chain sets the floor: it reproduces at
700 training frames per cell with or without the channel and with text or
random payload, and falls to 1.3–1.4% with 8× the frames (frames and gradient
updates not yet separated). The Bayes classifier was not built.*

**First experiment, simplified.**

1. **Network-only ladder (about one day).**
   - Train ICRNNA on the QAM pair from the generator on five rungs:
     (a) whole bursts, AWGN;
     (b) cut from a continuous stream;
     (c) + phase and gain;
     (d) + timing;
     (e) + the 2016 three-tap channel from GNU Radio 3.10.
   - Lengths 4 and 16 symbols; per-sample SNR 10 and 20 dB; 3 seeds; the
     convergence test (`best_epoch + patience <= ceiling`).
   - Pre-registered prediction: errors near zero on (a)–(d) at 16 symbols,
     and the floor appears at (e).
     - *2026-12-21: did not hold in the replica test that replaced the ladder
       (`QAM_FLOOR_2016.md`). At 700 training frames per cell the floor is
       there without the 2016 channel (9.97–11.43%); with 8× the frames it
       falls to 1.39% with the replica's channel and 1.26% without it
       (gradient updates not yet separated).*
2. **Reference only where the network's error jumps.**
   - Write the raw-window likelihood. Sample the out-of-window symbols. For
     (e), integrate the tap gains in closed form and estimate the sum over
     symbols by Gibbs sampling.
   - Validity gate: on BPSK/QPSK at 32 samples the reference must beat the
     network's 7.7%. On every rung, no network may beat it.
3. **Learning curve at the jump.** Use 10k / 100k / 1M training frames per
   class to separate a data floor from an architecture floor.
4. **Acceptance check against the pickle.** As in the original idea, with
   the replica's QAM power offsets matched to finding 4.
5. **Report.** Errors out of 20,000 decisions per point, with exact binomial
   bounds when the count is near zero. Give the gap in equivalent symbols
   only where both curves are away from zero.

## Sources (web)

- [Accuracy Analysis of Feature-Based Automatic Modulation Classification via Deep Neural Network (Sensors 2021)](https://doi.org/10.3390/s21248252); [PMC full text](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8706053/)
- [On the likelihood-based approach to modulation classification, catalogue record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_pascalfrancis_primary_22308964)
- [Robust and Fast Automatic Modulation Classification with CNN under Multipath Fading Channels (arXiv 1911.04970)](https://arxiv.org/pdf/1911.04970)
- [Asynchronous Linear Modulation Classification with Multiple Sensors via Generalized EM Algorithm (arXiv 1409.8370)](https://arxiv.org/pdf/1409.8370)
- [Automatic Modulation Classification with Deep Neural Networks (arXiv 2301.11773)](https://arxiv.org/pdf/2301.11773)
- [Deep Neural Networks based Modrec ... Inter-Symbol Interference (arXiv 1811.06103)](https://www.arxiv.org/pdf/1811.06103)
