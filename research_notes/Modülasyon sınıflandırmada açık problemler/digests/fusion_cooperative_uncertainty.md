# Digest: fusion, ensembles, cooperative and federated AMC, uncertainty

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the project's finding 5 as frame length or symbol count setting the high-SNR QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700 training frames per (class, label) and 1.39% at 5,600, at the same 128 samples. More frames also brought 8× the gradient updates, and the two are not yet separated. The 64- and 32-sample counts were measured at 700 training frames per cell; whether shorter frames would also fall with more data is untested. The notes below are left as written.*

Second-pass checked, 10 December 2026; part (a) uses confirmed claims only.

## (a) Most important findings

1. **Shared symbols make cooperative receivers dependent.** Observations are independent only if their symbol windows do not overlap. For long observations the overlap stops mattering (Ozdemir et al., arXiv 1211.6631, 2012).
2. **Fusion level matters.** In deep cooperative classification, raw-signal fusion is best and decision fusion is next (Zheng et al., arXiv 1909.06031, 2019).
3. **Diverse observations pay.** Six receivers fused centrally reach 91%, against about 41% for one receiver. Consensus voting is "marginally lower" at 1/256 of the bandwidth (Rashvand et al., SPIE 2024, arXiv 2510.24722).
4. **Different inputs pay too.** A raw-IQ CNN fused with cumulants gains +3.2 points over the CNN on RadioML 2016.10a (95% CI [3.1, 3.4]). At high SNR, fusion only matches the best member (FuseAMC, arXiv 2611.05937, 2026).
5. **Correlated-decision theory.** The Bahadur–Lazarsfeld rule reduces to Chair–Varshney when all conditional correlations are zero (Kam, Zhu and Gray, IEEE TAES 1992). On highly correlated data, Chair–Varshney can fall below chance (arXiv 1803.09350, IEEE TSP 2019).
6. **Estimation without labels.** Spectral meta-learner (Parisi et al., PNAS 2014); detecting dependent members (Jaffe et al., AISTATS 2016, arXiv 1510.05830); out-of-distribution agreement tracks accuracy (NeurIPS 2022, arXiv 2206.13089).
7. **Correlated members cap the vote.** Seventeen vision-language models act as 2.5–3.6 independent voters (arXiv 2603.17111, 2026). Diversity is a term to trade off, not maximise (Wood et al., JMLR 2023).
8. **Conformal calibration for AMC without target labels.** PhyCal reaches 0.84 points mean coverage error at 90% coverage (README). Its authors prove that distribution-free validity without target labels is unachievable (arXiv 2611.40779, 2026).
9. **Prediction sets can be fused.** A majority vote over arbitrarily dependent sets keeps nearly the same guarantee (arXiv 2401.09379). P-value aggregation over several observations of one instance gives class-conditional coverage (NeurIPS 2025, arXiv 2507.07150). Multi-robot fusion returns both labels where evidence is weak (arXiv 2607.14906).
10. **Pooled calibration hides groups.** Pooled federated conformal control violated coverage at 40% of 20 hospitals (arXiv 2606.20115). Marginal coverage "holds only for the entire label distribution" (arXiv 2603.20000).
11. **Confidence thresholds are questioned.** For early exits, "calibration alone is not sufficient" (arXiv 2508.21495). BEACON predicts whether deeper inference would correct an error and gains up to 24% accuracy at equal compute (arXiv 2604.08783).
12. **Federated AMC.** FedSSL-AMC handles clients that differ in SNR, carrier-frequency offset and labels (arXiv 2510.04927). Attention-weighted aggregation resists poisoning (arXiv 2401.11039).

## (b) Open problems

- **Fusion under change.** Robust fusion and uncertainty calibration under heterogeneous data, missing reports and changing conditions (Abdelkader et al., arXiv 2611.26442).
- **Cooperative trade-offs.** Overhead against accuracy; adversarial and open-set cooperative classification (Zheng et al.).
- **Shift without labels.** Coverage under shift without target labels can only be approximate (PhyCal authors).
- **Hidden dependence.** Detecting dependence between classifiers without labels (Jaffe et al.).
- **Real hardware.** SDR validation of uncertainty-driven AMC (Safak et al., 2608.00796).
- **Finite frames.** How much gain shared symbols remove at 16 symbols (*inference*).
- **Unmeasured correlation.** No AMC paper reports error correlation between models (*inference*).
- **Sample complexity.** The data needed by correlated-decision rules (*inference*).
- **Generator shift.** Calibration and fusion under generator or pulse-shape shift. AMC "out-of-distribution" tests use adversarial perturbations (*inference*, from arXiv 2503.04142).
- **Sets in RF.** Prediction-set fusion is untried in RF; federated clients differing in pulse shape are untested (*inference*).

## (c) Research ideas that fit the reader

1. **Same frame against different frames.** K noisy copies of one 128-sample QAM16/QAM64 frame against K independent frames. Report error correlation and vote error. A finite-length test of Ozdemir's Theorem 5; no training.
2. **The learning curve of a fusion rule.** Fused error against labelled decisions per hypothesis for majority vote, Chair–Varshney and a truncated correlated rule. CPU only, saved decisions.
3. **Conformal sets per label and class.** Test whether per-class coverage at one RadioML 2016.10a label is uneven (finding 4), and whether bare-carrier WBFM frames get {WBFM, AM-DSB} (finding 9). Then fuse the three networks' sets with the Gasparin–Ramdas vote.
4. **A fusion rule across the domain gap.** Estimate on the source, score on the generator, against label-free re-estimates (spectral meta-learner, agreement-on-the-line).
5. **A sequential test over the 32/64/128-sample networks.** Error against the average number of symbols used.

## (d) The reader's findings against the literature

- **Finding 8: confirmed in direction, and extended.** Correlated members cap vote gains (2603.17111); an independence rule can mislead (1803.09350). No AMC paper measures the dependence, so the measurement is new. FuseAMC suggests different inputs help more, though its CNN is weak at high SNR.
- **Finding 5: extended.** The shared-symbol dependence has been known since 2012, but its asymptotics give no protection at 16 symbols. QAM sequential tests date from Lin and Kuo (Signal Processing, 1997).
- **Finding 4: extended.** Pooled calibration conceals group under-coverage (2606.20115, 2603.20000). PhyCal avoids ground-truth SNR.
- **Findings 1 and 2: extended.** No AMC uncertainty paper tests a generator shift.
- **Finding 3: consistent.** OSCAL reports that "modulation proximity" governs rejection of unseen classes (2611.40870).
- **Finding 6: consistent.** Intermediate exits beat a full foundation-model encoder on RML2016.10a as an unseen task (2606.29640).
- **Finding 9: extended.** Conformal outputs that keep both labels where evidence is weak exist (2607.14906, 2603.20000).
- **Contradictions:** none found; general machine learning disagrees on whether diversity metrics predict ensemble accuracy (1908.11091 against 2511.16982).
