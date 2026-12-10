# Idea 1 check: data or model? Are the shared errors and the 91.5% ceiling properties of the frames?

Checked 2026-12-10. The check was sceptical: the idea was assumed to be already done until the search failed to show it.

## The idea as submitted

**Question.** Above label 10 dB on RadioML 2016.10a, the three best networks (ICRNNA, LSTM2, MCLDNN) have an error correlation of about 0.8, and all three stop near 91.5%. Condition on what the frame contains:
- a bare carrier in WBFM or AM-DSB;
- or the constellation statistics of the 16 QAM symbols.

Given that, are the networks' errors conditionally independent, and is the error that remains the Bayes error of the file? If yes, no network reading the same frame can lift the ceiling. If no, a detector that reads something else can.

**First experiment.**
1. `wbfm_silence.py` on every WBFM and AM-DSB test frame.
2. |C42|, |C40| and amplitude-histogram quintiles for QAM16 and QAM64.
3. Pairwise conditional error correlation within each stratum, with bootstrap intervals.
4. A cross-fitted two-sample test, bare-carrier WBFM against bare-carrier AM-DSB.
5. An isotonically calibrated ensemble posterior plugged into mean(min(c, 1 − c)) as the Bayes-error estimate.
6. A cumulant plus instantaneous-feature classifier as a fourth detector, fused by majority, Chair–Varshney, Kam–Zhu–Gray and per-stratum Chair–Varshney.

## Searches run

**arXiv, all fields: 52 query strings.** The arXiv engine matches metadata and abstracts and ANDs unquoted terms. Class names such as WBFM and AM-DSB never appear in abstracts: "WBFM" alone returns nothing. An empty result is therefore weak evidence of absence, and the closest papers were checked in full text with `find`.

Zero or irrelevant hits:
- "modulation classification" with each of: "error correlation"; "Bayes error"; irreducible; "Bayes optimal"; "noisy labels"; "shortcut"; hierarchical QAM; "high SNR" saturation; explainability confusion; "expert features"; "hand-crafted"; "two-stage" QAM.
- RadioML WBFM AM-DSB confusion silence; "RadioML" "WBFM" "AM-DSB"; WBFM AM-DSB; WB-FM AM-DSB; WBFM; WBFM silence modulation classification; "modulation" "silence" analog classification; "modulation" QAM16 QAM64 confusion; "modulation recognition" "16QAM" "64QAM" confusion.
- RadioML Bayes; "Bayes error" radio; "RadioML" dataset flaws; automatic modulation classification upper bound accuracy RadioML; modulation classification ensemble diversity correlated errors.
- "modulation recognition" "hard samples"; "modulation classification" ambiguous samples; "data centric" modulation classification; "confident learning" modulation; "RF fingerprinting" ensemble diversity.
- "cooperative modulation classification"; "Chair-Varshney" neural; Chair Varshney fusion rule correlated; "correlated decisions" fusion "deep"; "decision fusion" "correlated local decisions"; "distributed detection" "correlated" "neural network" decisions; "distributed detection" "deep learning" correlated; "hierarchical conditional independence"; "latent class" classifiers conditional dependence fusion; "double-fault" diversity ensemble neural; "error correlation" ensemble classifiers deep; "irreducible error" classification signal.
- "modulation recognition" "decision fusion"; "modulation recognition" "feature fusion" cumulant.

Searches with hits, each screened:
- "modulation classification" ensemble (8)
- "modulation recognition" ensemble (1)
- "modulation classification" "decision fusion" (3)
- "modulation classification" "cumulant" CNN fusion (1)
- "modulation classification" cumulants deep learning (3)
- "modulation classification" complementary (3)
- "modulation classification" "label noise" (2)
- "modulation classification" "upper bound" (2)
- "modulation classification" QAM (5)
- "modulation classification" explainable (6)
- RadioML 2016.10a (5)
- "RML2016.10a" (9)
- RML22 (3)
- RadioML ensemble (1)
- "RadioML" analysis dataset (4)
- AM-DSB (2)
- "modulation classification" fusion multiple receivers (1)
- "modulation classification" "multiple sensors" (1)
- "conditionally dependent observations" distributed detection (1)
- "dependent classifiers" ensemble unsupervised (1)
- "conditional independence" classifiers errors latent (1)
- "Bayes error" estimation (44)
- "Bayes error rate" estimator (16)
- "Bayes error" estimation benchmark deep (1)
- "error consistency" classifiers (2)
- "remaining mistakes" ImageNet (1)
- "error correlation" ensemble (20)
- "correlated errors" ensemble models (14)
- "models make the same mistakes" (2)
- "modulation" aleatoric epistemic classification (5)
- "classifier two-sample test" (23)

**Full-text checks.** 1602.04105, 1703.09197, 1712.04578, 2207.09647, 2611.05937, 2505.20761, 2408.07247, 2308.11100 and 2506.19956.

**CSP Blog.** Searched the site for RML2016, read the RML category page, and read "All BPSK Signals" (2020).

**Web search: 2 of the 5 allowed calls.** Both concerned the RML22 dataset paper, which is not on arXiv: what it changed in the analog source.

## Closest works

| arXiv / source | Title, authors, year | What it did | How the idea differs |
|---|---|---|---|
| 1602.04105 | *Convolutional Radio Modulation Recognition Networks*, O'Shea, Corgan, Clancy, 2016 | The dataset's own authors look at the +18 dB confusion matrix. They write: "In the case of WBFM/AM-DSB the analog voice signal has periods of silence where only a carrier tone is present making these examples indiscernible. Therefore it is unlikely that and accuracy of 100% can be obtained even at high SNR on this data set" (full text). | **This is the idea's conclusion, asserted in 2016 and never measured.** No frames are counted, nothing is checked frame by frame, there is no two-sample test and no bound. |
| 2207.09647 | *Deep Learning Based Automatic Modulation Recognition: Models, Datasets, and Challenges*, Zhang, Luo, Xu, Luo, Zheng, 2022 (DSP 129) | Benchmarks 14 models on RML2016.10a and 10b. "A significant number of WBFM modulation data could be classified as AM-DSB by all models", attributed to speech "with some interludes and off-time". "All models confuse a limited number of samples modulated with 16QAM and 64QAM" (full text). | **Shared errors across models are observed and attributed to the data, in words.** No per-frame agreement, no correlation and no conditioning. |
| 2611.05937 | *Deep Meets Classical: A CPU-Efficient Decision-Fusion Model for AMC* (FuseAMC), Yin et al., 2026 | Fuses a residual CNN with a gradient-boosted cumulant classifier on RML2016.10a. They are complementary across SNR, and fusion gains 3.2 points. At +18 dB the residual errors are QAM16/QAM64 and WBFM/AM-DSB ("hard to separate during low-modulation segments"), which the fusion "inherits" as "intrinsic" (full text). | **This is step 6 of the idea, done in part: a detector that reads something else (cumulants) is fused, and the two pairs survive.** It reports no error correlation, no conditioning on frame content, no count of carrier frames and no bound. Its CNN is the weaker member at high SNR. |
| CSP Blog, "All BPSK Signals", Spooner, 2020 | — | Averaged spectra: WBFM "appears to be a tone", AM-DSB "is essentially a sine wave", AM-SSB is noise only. | This is spectral, averaged over frames and class-level. Nothing is done per frame, and nothing involves classifiers' errors. |
| RML22, Sathyanarayanan, Gerstoft, El Gamal, IEEE TWC 22(11) 2023 (not on arXiv) | *RML22: Realistic dataset generation for wireless modulation classification* | Regenerates RML2016.10a with its shortcomings corrected. A secondary source says it models "the impacts of information sources … specifically in analog modulation types" (web search). Networks reach about 99% at high SNR on RML22: QSLA gets 97.8% at 16 dB (2408.07247, full text). | **This is indirect evidence that the 2016 ceiling is made by the generator.** It is a different file with many fixes at once, so it is not a frame-level test. What exactly was changed in the analog source is [UNVERIFIED]. |
| 2202.00395, 2505.20761, 2609.02304, 2607.18162 | Ishida et al. 2022/23; Ushio, Ishida, Sugiyama 2025 and 2026; Khandale 2026 | These estimate the Bayes error from soft labels as β = E[min(c, 1 − c)]. Ushio et al.: "even perfectly calibrated soft labels can result in a substantially inaccurate estimate". Isotonic calibration is consistent only when the scores are an order-preserving transform of the true posterior (full text). Khandale: temperature scaling can make a fixed classifier "report any proxy value whatsoever". | These are general methods, never applied to an AMC file. **They also show that step 5 of the idea is circular (see Feasibility).** |
| 2006.16736, 2507.06645 | Geirhos, Meding, Wichmann 2020; Klein et al. 2025 | Trial-by-trial error consistency between classifiers, and bootstrap intervals for it. | Vision. The tool is the same, but the idea's question (conditioned on a physical property of the input) is not addressed. |
| 2205.04596 | *When does dough become a bagel? Analyzing the remaining mistakes on ImageNet*, Vasudevan et al., 2022 | The remaining shared mistakes of top models were reviewed by hand. About half are not mistakes (label or data issues). | **This is the vision analogue of "the ceiling is the data".** It reviews by hand and has no statistical test. |
| 2612.02380 | *Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes*, Yue, Vance, 2026 | Shows that shared errors among frontier LLMs are made by the answer keys, teachers and graders. With the key corrected, models err no more alike than earlier ones. | The same logic as the idea (shared error attributed to the data, not the models), in another field. |
| 2606.27288 | *A Co-Failure Ceiling on Routing, Voting, and Mixture-of-Agents*, Chen, 2026 | No selection-based combiner can exceed 1 − β, where β is the all-wrong rate. "Average pairwise error correlation rho cannot identify beta." | **This directly weakens the idea's choice of statistic.** The fusion ceiling is set by the all-wrong rate per stratum, not by the pairwise correlation. |
| 1510.05830 | *Unsupervised Ensemble Learning with Dependent Classifiers*, Jaffe et al., 2016 | Detects violations of conditional independence among classifiers and models the dependence with a latent variable. | This is a latent-class model of dependence. Here the latent variable is an observable physical statistic, which is not done there. |
| 2103.14977, 2211.00748 | Maroto, Bovet, Frossard 2021, 2023 | Use the maximum-likelihood classifier as the Bayes-optimal reference on synthetic data. DNNs "do not base their decisions on signal statistics that are important for the Bayes-optimal" model. | This is the right reference for the QAM half (a likelihood bound), but on synthetic data, not on RadioML. |
| 1610.06545 | *Revisiting Classifier Two-Sample Tests*, Lopez-Paz, Oquab, 2017 | The classifier two-sample test. | This is the method for step 4. |

## Verdict: **partly done**

What is published:
- **The answer, in words.** The WBFM→AM-DSB errors are carrier-only frames from silent audio, those frames are indiscernible, and the file cannot be classified perfectly. This is stated by the dataset's own authors (1602.04105, 2016) and restated by a 14-model survey that saw "all models" make the WBFM→AM-DSB error (2207.09647, 2022).
- **One piece of the experiment.** A cumulant detector fused with a CNN on RML2016.10a leaves both confusable pairs in place (FuseAMC, 2611.05937, 2026).

What is not published, on any AMC dataset, as far as 52 arXiv queries, nine full-text checks, the CSP Blog and two web searches show:
- a per-frame count of carrier-only frames;
- a check that the shared errors are those frames;
- error correlation between AMC classifiers at all, let alone conditioned on frame content;
- a two-sample test inside the ambiguous stratum;
- any Bayes-error estimate or bound for a RadioML file.

The claim is ten years old. The measurement is new.

## Feasibility for this reader

- **Data and compute: easy.** RML2016.10a is public. The per-frame decisions of all three networks are already saved (`vote_rml2016_..._frames.npz`). `wbfm_silence.py` is written. Everything except reading the pickle on Colab is CPU work in minutes. One student can do it in two to three weeks, well inside one Colab GPU.

### Ways the first experiment would most likely mislead

1. **The pre-registered reading is wrong for an indistinguishable stratum (the main risk).** Near-Bayes classifiers trained on the same file do not make *independent* errors on frames that carry no class information. They all apply the same deterministic tie-break: the stratum's majority class.
   - On bare carriers, every network then calls every frame AM-DSB.
   - The error indicators are constant within (stratum, hypothesis), so the "conditional correlation" is 0/0 or noise.
   - A small conditional correlation would be reported as "the dependence is in the data" when it only measures zero variance.
   - The project's own vote table already shows this pattern. WBFM is 1,358 wrong of 2,250 for ICRNNA and 1,353 for the vote. The QAM errors are mostly *not* shared (40 all-three of about 390). So the 0.8 is almost entirely the WBFM cell.
   - The right test of "the ceiling is the data" is not conditional independence. It is three things:
     - (a) the networks' decision on the stratum equals the stratum's majority class;
     - (b) their mean posterior there equals the stratum's class ratio;
     - (c) the error count equals min(n_bare_WBFM, n_bare_AMDSB).
2. **Step 5 assumes its conclusion.** Isotonic calibration of the *ensemble's* score, plugged into mean(min(c, 1 − c)), estimates the error of the best rule built on that score. That is an upper bound on the Bayes error of the frames. Ushio et al. prove consistency only when the score is an order-preserving transform of the true posterior, which is exactly the claim under test. If the networks share a deficiency, the estimate inherits it and still reads "the remaining error is Bayes error". The step can only confirm, so it should be dropped or replaced by a bound computed without the networks (the stratum count in item 1; a likelihood bound for QAM).
3. **Pseudo-replication.** Each seed draws its own split, so the 3 × 150 test frames per cell overlap: about 386 distinct frames of 450 decisions. The 1,331 shared errors are decisions, not frames, and a bootstrap over decisions gives intervals that are too narrow.
   - The silence count and the two-sample test need no network. Run them on all 1,000 frames per (class, label) of the file: 5,000 WBFM and 5,000 AM-DSB at labels 10–18. That roughly doubles the power claimed (about ±1 point instead of ±1.5).
   - Bootstrap over frames, not over decisions.
4. **The two-sample test's verdict depends on what it reads.** "At chance" with hand-picked features means that feature set fails, not that the frames are indistinguishable. Two concrete readers to include:
   - **The mean frequency offset.** FM of a slow, non-silent audio level is a frequency shift within 128 samples, whereas AM-DSB has only the channel's few-Hz walk. So "bare carrier" may not mean "silence". It may mean audio far slower than the frame, and a frequency-offset feature could separate the two.
   - **A small network trained only on the bare-carrier stratum.**
5. **The SNR label is a side channel.** At the same label the classes do not share an SNR (`NOISE_2016.md`: QAM64 is about 5.7 dB above QAM16). A detector given the label as well as the frame can separate classes through the generator's scaling bug.
   - "Bayes error of the file" must say whether the label is an input.
   - The fourth detector of step 6 must not see the label, or its "decorrelation" from the networks will be the artifact.
6. **The QAM half is ambiguous by design.** Quintiles of |C42| are themselves a detector, and 16 symbols at 8 samples per symbol with pulse shaping are not symbol-rate cumulants. Partial explanation is the likely outcome. The defensible bound for QAM16/QAM64 at 16 symbols is a likelihood (ALRT) computed on a synthetic replica (Maroto et al.; Ozdemir et al. 2012), not a stratification.

## Rewritten question

> On RadioML 2016.10a at labels 10–18, is the WBFM→AM-DSB part of the shared error exactly the set of frames that show no modulation within 128 samples? And are those frames statistically indistinguishable between the two classes, so that the file's ceiling for this pair is min(n_bare_WBFM, n_bare_AMDSB) / n, and every classifier near that ceiling must make the *same* errors?

Test, CPU only:
1. Count carrier-only frames over the whole file (5,000 per class) as a curve over the detection threshold, with the frame's mean frequency offset reported separately. Then check frame by frame whether the networks' shared WBFM→AM-DSB errors are those frames.
2. On the carrier-only stratum:
   - compare the networks' decisions and mean posteriors with the stratum's majority class and class ratio;
   - run a cross-fitted classifier two-sample test, carrier-only WBFM against carrier-only AM-DSB, with three readers: frame-only features (offset, phase and envelope statistics, spectrum), a small network trained on the stratum alone, and frame plus SNR label. Report each reader's held-out accuracy with an interval from a bootstrap over frames.
3. For fusion, report per stratum the all-wrong rate (the co-failure ceiling of 2606.27288) rather than the pairwise correlation. Show that a per-stratum Chair–Varshney rule matches the best achievable error, because the detectors are identical on the carrier-only stratum and nearly error-free off it.

Readings fixed in advance:
- **Every reader at chance, and the networks' errors equal the stratum count.** The ceiling for this pair is in the data, with an error bar. No fusion can help on that stratum.
- **Any reader clearly above chance.** The ceiling belongs to the networks, and the separating feature names the detector to add.

The QAM16/QAM64 pair is a separate question, answered against a likelihood bound at 16, 8 and 4 symbols on a synthetic replica, not by cumulant strata.

**Scores:** novelty 3 of 5 (the claim dates from 2016, the measurement is new). Feasibility 4 of 5 (public data, CPU, decisions already saved; the original pre-registered reading and step 5 need the changes above).
