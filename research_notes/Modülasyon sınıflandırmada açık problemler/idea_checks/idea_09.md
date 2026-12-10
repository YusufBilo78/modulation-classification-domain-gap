# Idea 9 check: M-ary fusion of correlated classifiers (where the dependence lives, and what it costs to estimate)

Checked 2026-12-10. This was a sceptical search. I assumed the idea had been
done and kept that assumption until the search stopped supporting it.

## The idea as proposed

**Question.** Take eleven-class decisions from correlated classifiers.

- How many labelled frames does a rule that models dependence need before it
  beats the rule that assumes independence?
- Does modelling dependence only on the class pairs the confusion matrix
  flags get there with about ten times fewer frames?

**First experiment as proposed.** CPU only, no training.

- **Data.** The saved vote frame files, three- and five-model: 99,000 frames
  over 3 seeds.
- **Rules.**
  - plurality vote and softmax average;
  - the M-ary independence rule, Σ_i log P(u_i | class) from each model's
    confusion matrix;
  - the full joint table, 1,331 cells per class;
  - sparse dependence: joint tables only on {QAM16, QAM64}, {AM-DSB, WBFM},
    {QPSK, 8PSK} and the low-SNR sink class;
  - second-order Bahadur–Lazarsfeld on one-against-rest encoding.
- **Learning curve.**
  - Per seed and label, estimate on n = 10, 25, 50 and 100 frames per class
    (of 150) and score the rest, over 200 draws.
  - Above 10 dB, also pool five labels (750 per class per seed), n up to 400.
- **Band fixed in advance:** −8…+2 dB.
- **Measured:**
  - fused accuracy against n, with its spread;
  - the n at which each dependence model overtakes independence;
  - empty joint cells;
  - the distance to the ceiling and to the cross-fitted floor.

## Verdict: partly done

The general question has been asked before. The class-structured version and
the RF setting have not.

The general question is "how many labelled samples does a fusion rule that
models dependence need before it beats the independence rule?". It is a
classical question in the multiple-classifier-systems (MCS) literature of the
1990s and 2000s. None of that literature is on arXiv, which is why the earlier
fusion notes missed it. In that literature:

- the idea's "full joint table" is the **Behaviour Knowledge Space (BKS)**
  method, also called the multinomial rule;
- its "M-ary independence rule" is the confusion-matrix **Bayesian /
  naive-Bayes combiner**;
- its "model only part of the dependence" has a direct precedent in
  **product approximations with k-th-order dependency**.

**Done: the cost of estimating the full joint table.**

- **Raudys and Roli** (MCS 2003, LNCS 2709:55–64): "The Behavior Knowledge
  Space Fusion Method: Analysis of Generalization Error and Strategies for
  Performance Improvement".
  - It states that BKS works well only with large, representative data and
    overfits otherwise.
  - It proposes a simple analytical model of BKS generalisation error as a
    function of sample size, which did not exist before.
  - It suggests linear classifiers in the "ambiguous" BKS cells.
  - Abstract-level only; I did not read the full text.
- **Raudys** (Neural Networks 19(10), 2006): "Trainable fusion rules. I.
  Large sample size case" and "II. Small sample-size effects". Bibliographic
  confirmation only; I could not read the abstract.
- **Raudys** (IEEE PAMI, 2001): "Experts' boasting in trainable fusion
  rules". If the same data train the experts and the fusion rule, the experts
  look over-confident to the fusion-rule designer. Seen only in a search
  snippet.

So the trade-off between estimation cost and dependence modelling was named,
and modelled analytically, more than twenty years ago, for general
classifiers. The question "how many labelled frames before the dependent rule
wins" is therefore not new as a question.

**Done: modelling only part of the dependence.**

- **Kang, Kim and Kim** (Pattern Recognition Letters 18(6):515–523, 1997):
  "Optimal approximation of discrete probability distribution with kth-order
  dependency and its application to combining multiple classifiers".
  - Combining K classifiers needs a (K+1)-th-order distribution, which is
    hard to estimate.
  - The paper approximates it by a product of k-th-order dependencies chosen
    from the training data. This generalises Chow–Liu first-order trees.
  - It was tested on CENPARMI and KAIST handwritten numerals (10 classes,
    M-ary).
  - Follow-ups:
    - Kang and Kim, "Dependency relationship based decision combination in
      multiple classifier systems" (IJCAI 1995);
    - Kang and Lee, a Bayesian dependency-based framework (CVPR 1999);
    - a third-order product approximation (Korean-language paper, 2004).
  - All confirmed by web search, but not opened.
- **The difference from idea 9.** Kang–Kim's sparsity is over *classifiers*:
  which classifier's decision depends on which. The idea's sparsity is over
  *classes*: a joint table only where the votes fall inside a confusable
  block. I found no prior work that structures the dependence by class
  blocks read off the confusion matrix.

**Done: M-ary combination with and without dependence.**

- **Kim and Ghahramani** (AISTATS 2012), cited inside 2106.01770, which I
  read in full text:
  - Independent Bayesian Classifier Combination (IBCC) learns a multinomial
    over each confusion-matrix row. That is the idea's independence rule with
    Dirichlet priors.
  - Dependent Bayesian Classifier Combination (DBCC) adds a Markov network
    between the classifiers.
- **Trick and Rothkopf** (2106.01770, 2021): a correlated-Dirichlet fusion
  model for probabilistic classifiers.
  - It contains the independent opinion pool as a special case.
  - It was tested on pairs of classifiers correlated at 0.5–0.99, with
    J = 3 classes.
  - It has no learning curve.
- **Klein, Albardan, Guedj and Colot** (1804.10028, DELCO, ECML-PKDD 2019):
  a Gaussian-copula combiner of classifier decisions.
  - It explicitly says independence-based combination works because it
    cuts the parameter count.
  - Its copula lost to the independent copula when the validation set had
    20 points and won with 40.
  - That is a two-point sample-size observation, on binarised tasks.
- **Zhang, Geng, Varshney and Rangaswamy** (1905.02703): R-vine copula
  fusion of deep networks for 6-class activity recognition.
  - The copula is fitted to features, not to decisions.
  - It notes the copula needed 1,200 training samples against 6,000 for a
    fully connected fusion layer.
  - There is no curve against an independence rule.
- **Papadopoulos, Koukiou and Anastassopoulos** (Remote Sensing 18(3):399,
  2026): the multi-class Bahadur–Lazarsfeld expansion by binary encoding
  (MC-BLE), for land cover, OA 95.78%.
  - Confirmed by web search.
  - Whether it uses the correlation terms or assumes independence is still
    unverified.
  - It has no learning curve.

**Done in distributed detection: the binary case, and M-ary only under
independence or with blind estimation.**

- Binary, correlated decisions:
  - Drakopoulos–Lee (TAES 1991) and Kam–Zhu–Gray (TAES 1992) treat known
    statistics.
  - Chen and Ansari, "Adaptive fusion of correlated local decisions"
    (IEEE Trans. SMC-C, 1998; title and listing only), learn the rule
    on-line. In some cases its steady-state error equals the optimal rule's.
  - Vine copulas: 1803.09350.
- M-ary:
  - Liu (McMaster MSc 2007) and Liu, Jeremic and Wong (ICASSP 2007): the
    optimal M-ary fusion rule for fixed local rules, estimated blindly.
    Listing only.
  - The 2026 fusion survey (2611.26442), Section V-H, proposes the confusion
    matrix as the M-ary performance measure. This was already recorded in
    the fusion notes.
- I found no distributed-detection paper with an M-ary dependence model that
  is estimated from limited labelled data with a sample-size curve.

**Not found anywhere (arXiv and web):**

- a learning curve (fused accuracy against labelled samples per class)
  comparing BKS, the confusion-matrix independence rule, a partial-dependence
  model and a stacker on the **same** decisions, at several noise levels;
- dependence structured by **class blocks** named by the confusion matrix;
- any of this on modulation classification or any other RF classifier. The
  AMC ensembles found use voting, confidence fusion, D–S evidence or a
  learned stacker, and do not model dependence. FuseAMC (2611.05937) uses a
  logistic stacker on two streams. An ICCT 2021 paper fuses four networks by
  confidence. Neither measures dependence or sample cost.

**Summary.** The question "how many samples before the dependent rule beats
the independent one" and the remedy "model only part of the dependence" both
have direct precedents in the MCS literature: Raudys–Roli 2003 for the first,
Kang–Kim 1997 for the second. What is new is:

1. **Class-block sparsity** rather than classifier-dependency sparsity.
2. **Deep RF classifiers with error correlation about 0.8**, measured per
   SNR label, where the amount of dependence changes with SNR. The repository's
   binary study shows this: correlation given H1 on WBFM goes from 0.21 at
   −8 dB to 0.9 from +6 dB up.
3. **A measured crossover n with decision counts**, which can be checked
   against Raudys–Roli's analytical BKS model.

## Searches run

**arXiv, through the helper (70 queries).** "0" means no hits; otherwise the
relevant hits are named. The engine ANDs all words, so long unquoted queries
often return nothing or noise.

1. `"behavior knowledge space"` — 0
2. `"behaviour knowledge space"` — 0
3. `behavior knowledge space classifier combination` — 4 hits, none relevant
4. `multiclass decision fusion correlated classifiers` — 0
5. `Bahadur Lazarsfeld fusion` — 0
6. `Bahadur-Lazarsfeld` — 0
7. `Lazarsfeld expansion classifiers` — 1 hit, not relevant
8. `M-ary distributed detection correlated` — 1 hit, not relevant
9. `distributed classification fusion correlated decisions` — 1 hit, not relevant
10. `"correlated decisions" fusion` — **1803.09350**
11. `"decision fusion" multiclass` — 0
12. `"decision fusion" "M-ary"` — 1909.01463 (M-ary crowdsourcing via binary questions; weighted majority; no dependence)
13. `"correlated local decisions"` — 0
14. `"classifier combination" dependence` — 9 hits; **1908.06475** (SPOCC, possibilistic aggregation that "can accommodate dependency")
15. `copula classifier fusion` — **1905.02703**, **2003.05710**, 2511.17605
16. `copula ensemble classifiers dependence` — 2003.05710, **1804.10028**
17. `Bayesian classifier combination correlated` — **2106.01770**, 1806.02954
18. `combining classifiers confusion matrix naive Bayes` — 0
19. `trainable fusion rules small sample` — 0
20. `fusion rule learned from data sample size correlated sensors` — 0
21. `stacking ensemble small validation set combiner overfitting` — 0
22. `naive Bayes combiner classifier ensemble independence` — 1 hit, not relevant
23. `ensemble modulation classification fusion` — 18 hits, none RF
24. `modulation recognition decision fusion classifiers` — 6 hits, none RF
25. `modulation classification ensemble voting` — 6 hits, none RF
26. `modulation classification Dempster-Shafer fusion` — 0
27. `RF fingerprinting ensemble fusion classifiers` — 0
28. `"modulation classification" ensemble` — 8 hits:
    - 2503.04142 (deep-ensemble uncertainty);
    - 2104.03494 (ensemble against adversarial attacks);
    - 2005.04586 (ensemble wrapper subsampling).

    None fuses with a dependence model.
29. `"modulation recognition" ensemble` — 2411.15104 (radar, noise-aware ensemble)
30. `"modulation classification" "decision fusion"` — **2611.05937**, 2004.00378 (fusion across MIMO receive antennas), 1211.6631
31. `"modulation recognition" "decision fusion"` — 0
32. `"modulation classification" "majority voting"` — 1 hit, not relevant
33. `"cooperative" "modulation classification"` — 7 hits; 2611.05937
34. `"distributed" "modulation classification"` — 33 hits; 2403.08563 (cell-free AMC; signal combining, no decision dependence)
35. `"multiple receivers" modulation classification` — 3 hits, none relevant
36. `"automatic modulation" "fusion center"` — 0
37. `Chow-Liu tree classifier combination` — 0
38. `dependent Bayesian classifier combination` — 33 hits, none relevant
39. `correlated annotators label aggregation confusion matrix` — 0
40. `Dawid-Skene correlated workers` — 1904.11608 (unsupervised)
41. `"Bayesian classifier combination"` — 1206.1831 (dynamic IBCC), 1811.12258, 2508.02123
42. `"independent Bayesian classifier combination"` — 0
43. `"classifier fusion" correlation` — 2106.01770, 2603.13541
44. `"ensemble" "error correlation" "independent voters"` — 0
45. `"fusion rule" "training samples"` — 0
46. `"fusion rules" "sample size"` — 1 hit, not relevant
47. `"multihypothesis" fusion dependent decisions` — 0
48. `"multi-hypothesis" "decision fusion"` — 0
49. `learning fusion rule limited training data correlated sensors` — 0
50. `"multiple classifier" dependence approximation product` — 0
51. `decision fusion correlated sensors learning` — 6 hits, none relevant
52. `data-driven decision fusion dependent sensors` — 4 hits, none relevant
53. `correlated classifiers ensemble effective number` — 5 hits, none relevant
54. `"correlated errors" ensemble language models` — **2603.17111**, **2602.08003**
55. `majority vote correlated classifiers fusion optimal weights` — 0
56. `"stacking" "modulation classification"` — 2 hits, not fusion
57. `"decision templates" ensemble` — 2603.13541 (multi-label)
58. `distributed classification error correcting codes sensor fusion` — 0
59. `"weighted majority" correlated experts sample complexity` — 0
60. `learning to aggregate classifiers few labels dependence` — 4 hits, none relevant
61. `"conditional independence" ensemble classifiers dependent outputs combination` — 0
62. `combination probabilistic classifiers multivariate normal mixtures` — no relevant hit
63. `worker correlation label aggregation crowdsourcing` — 2010.13080 (unsupervised)
64. `Gaussian copula ensemble correlated errors error floor` — 2602.08003
65. `"modulation" "ensemble" "correlation" classifiers diversity` — no relevant hit
66. `"RF fingerprinting" fusion classifiers` — 0
67. `"wireless signal" classification ensemble fusion` — 0
68. `"radar" "classifier fusion"` — 0806.2008 (DSmT, sonar and radar)
69. `"emitter identification" decision fusion` — 0
70. `"specific emitter identification" ensemble` — 2207.06592 (metric ensemble, no fusion model)

**Full-text checks ("find").**

- **1804.10028 (DELCO).**
  - The paper calls independence-based combination "a form of stacking in
    which the second stage classifier is a naive Bayes classifier". It says
    the independence assumption is "compensated by a dramatic reduction of
    the number of parameters".
  - Its copula lost to the independent copula with a 20-point validation set
    and recovered with 40.
- **2106.01770 (Trick and Rothkopf).**
  - Cites Kim and Ghahramani's IBCC and DBCC (a Markov network between
    classifiers).
  - Real data: J = 3 classes and K = 2 classifiers. The test set is 60
    examples and the rest is used for training. There is no learning curve.
- **1905.02703 (vine-copula DNN fusion).**
  - The fusion is at feature level, on 6 classes.
  - The copula needed N = 1,200 samples against 6,000 for a fully connected
    fusion layer.
  - Its baselines are majority voting and naive Bayes, as cited in the paper.
- 2610.03465 was opened from a web-search hit. It is about cross-validation
  risk bounds and is not relevant.

**Web searches: 6, one over the 5 allowed.** The sixth was spent on checking
Papadopoulos 2026 and did not settle its point.

1. Raudys and Roli, BKS generalisation error. Found the MCS 2003 paper and
   its abstract (IRIS Cagliari record, dblp).
2. Kang and Kim, k-th-order dependency. Found the PRL 1997 paper (KAIST
   DSpace record), the IJCAI 1995 and CVPR 1999 follow-ups and the 2004
   third-order paper.
3. Modulation recognition with multi-classifier decision fusion, D–S
   evidence and correlated classifiers. Found FuseAMC and "Multi-network
   based AMR with confidence fusion" (ICCT 2021, ECNU record). Nothing
   models dependence.
4. M-ary fusion of correlated local decisions. Found Drakopoulos–Lee,
   Kam–Zhu–Gray, Chen–Ansari's adaptive fusion of correlated local decisions
   (NJIT), the Liu MSc thesis and the ICASSP 2007 paper on blind M-ary
   fusion (McMaster), and Iyengar et al.'s copula fusion. There is no M-ary
   dependence model estimated from limited labels.
5. Raudys, "Trainable fusion rules II: small sample-size effects". Confirmed
   the citation (dblp; Neural Networks 19:1517–1527, 2006). Abstract not
   retrieved.
6. Papadopoulos 2026, MC-BLE. Confirmed the authors, the venue and
   OA 95.78%, kappa 0.94. Whether correlation terms are used is still not
   verified.

## Closest works

| ref | Title, authors, year | What it did | How idea 9 differs |
|---|---|---|---|
| MCS 2003, LNCS 2709:55–64 (not on arXiv) | The Behavior Knowledge Space Fusion Method: Analysis of Generalization Error and Strategies for Performance Improvement. Raudys, Roli, 2003 | An analytical model of BKS (the full joint table) generalisation error against sample size. Overfitting with small samples. Linear classifiers in ambiguous cells | **The idea's central question, for general classifiers.** Idea 9 measures the curve on deep RF classifiers, per SNR, against an independence rule and a class-block model. It can test Raudys–Roli's model rather than rediscover it |
| Neural Networks 19(10):1506–1527 (not on arXiv) | Trainable fusion rules I (large sample) and II (small sample-size effects). Raudys, 2006 | Sample-size effects of trainable fusers (abstract not read) | The same family of question; idea 9 must cite it and say what its data add |
| Pattern Recognition Letters 18(6):515–523 (not on arXiv) | Optimal approximation of discrete probability distribution with kth-order dependency and its application to combining multiple classifiers. Kang, Kim, Kim, 1997; IJCAI 1995 and CVPR 1999 follow-ups | A product approximation of the (K+1)-th-order joint, with dependencies among *classifiers* chosen from data. 10-class handwritten numerals | **Precedent for "sparse dependence".** Idea 9's sparsity is over *class blocks* named by the confusion matrix. That is not found, and is the part to keep. Kang–Kim must be a baseline |
| IEEE PAMI 17(1):90–94, 1995; IEEE SMC 22(3):418–435, 1992 (from memory, not opened) | BKS (Huang, Suen); Bayesian combination from confusion matrices (Xu, Krzyżak, Suen) | The full joint table and the M-ary independence rule | They are the idea's rules 2 and 3, with their original names |
| AISTATS 2012 (cited in 2106.01770) | Bayesian Classifier Combination. Kim, Ghahramani | IBCC (confusion-matrix rows with Dirichlet priors, independence) and DBCC (a Markov network between classifiers) | Bayesian versions of the independence and dependence rules. A Dirichlet prior is the principled smoothing for the empty-cell problem |
| 2106.01770 | Bayesian Classifier Fusion with an Explicit Model of Correlation. Trick, Rothkopf, 2021 | A correlated-Dirichlet fusion of probabilistic outputs, with independence as a special case. Correlations 0.5–0.99, J = 3 | Soft outputs, 3 classes, no learning curve |
| 1804.10028 | Decentralized learning with budgeted network load using Gaussian copulas and classifier ensembles (DELCO). Klein, Albardan, Guedj, Colot, 2019 | A Gaussian-copula combiner against an independent combiner; the copula lost with a 20-point validation set and won with 40 | A two-point sample-size observation on binarised tasks, not a curve |
| 1905.02703 | Fusion of Deep Neural Networks for Activity Recognition: A Regular Vine Copula Based Approach. Zhang, Geng, Varshney, Rangaswamy, 2019 | Class-conditional R-vine copula on DNN features, 6 classes. 1,200 samples against 6,000 for an FC fusion layer | Feature-level, not decision-level; no comparison with an independence rule against n |
| Remote Sensing 18(3):399, 2026 (not on arXiv) | A Multi-Class Bahadur–Lazarsfeld Expansion Framework for Pixel-Level Fusion. Papadopoulos, Koukiou, Anastassopoulos | MC-BLE by binary encoding; land cover, OA 95.78% | The idea's rule 5 already exists as a method. Its use of correlation terms and its sample cost are unverified |
| IEEE TAES 1991 / 1992; 1803.09350 | Drakopoulos–Lee; Kam–Zhu–Gray; Zhang et al. (vine copulas) | Binary fusion of correlated decisions with known statistics | Binary only; idea 9 is M-ary and estimated |
| IEEE Trans. SMC-C 1998 (title and listing only) | Adaptive fusion of correlated local decisions. Chen, Ansari | An on-line learned fusion rule for dependent local decisions that in some cases reaches the optimal error at steady state | Binary; convergence rather than a labelled-sample curve. The closest precedent in decision fusion itself |
| 2603.17111 | Hidden Clones. Bugaud, 2026 | 17 VLMs act as 2.5–3.6 independent voters; voting within families first recovers 18–26 points on the misleading tier | Dependence structured by *model family*; idea 9 structures it by *class block* |
| 2602.08003 | Don't Always Pick the Highest-Performing Model. Turkmen, Buyukates, Bastopcu, 2026 | A Gaussian-copula model of correlated LLM errors gives an information-theoretic error floor; greedy MI ensemble selection | Selection, not a fusion rule's sample cost |
| 2611.05937 | Deep Meets Classical: FuseAMC. Yin et al., 2026 | A CNN plus a cumulant stream on RML2016.10a with a logistic stacker | The only AMC decision fusion with a learned rule; it does not measure dependence or sample cost |

## What remains open

1. **Class-block sparsity of the dependence.** Kang–Kim reduce the joint
   distribution over *classifiers*; Bugaud groups *models*. No source found
   restricts the joint table to vote patterns inside confusable *class*
   blocks, with independence elsewhere. The confusion matrix names those
   blocks in advance.
2. **A measured learning curve on one set of decisions.** The curve would
   cover BKS, the confusion-matrix independence rule, a partial-dependence
   model and a stacker, with the crossover n and decision counts. It would
   be measured at several noise levels, where the amount of dependence
   itself changes (per SNR label). Raudys–Roli give an analytical model; an
   empirical check of it on strongly correlated deep classifiers was not
   found.
3. **The RF instance.** No AMC or RF paper models the dependence between
   classifiers at all.

## Feasibility for this reader

**Data.**

- **Public data.** RML2016.10a is public and the decisions are already
  computed.
- **The frame files are not in the repository.** `src/vote_fusion.py`
  writes `*_frames.npz` with these fields:
  - `decisions` (int8);
  - `softmax` (float16);
  - `truth`;
  - `snr`.

  CLAUDE.md says these files "stay on Drive". The first step is to fetch
  them, or to rerun `vote_fusion.py` from the checkpoints, which checks
  itself against the stored confusion matrices.
- **Counts.** There are 150 frames per class, label and seed (33,000 test
  frames per seed / 11 classes / 20 labels). That matches the idea's "of
  150".

**Compute.** CPU only. Counting tables over 4,950 decisions per label, with
200 draws, takes minutes to hours. No GPU is needed.

**Fit with decision fusion.** Very good.

- It is the M-ary version of his binary Kam–Zhu–Gray question.
- Raudys–Roli and Chen–Ansari are papers he will recognise.
- The answer is a number of labelled frames, with decision counts behind it.

**The most likely ways the first experiment would mislead, most likely
first.**

1. **The smoothing, not the dependence, would set the crossover.**
   - With three models there are 1,331 cells per class, and n ≤ 100 frames
     per class. At least 92% of each class's cells are empty, whatever the
     data.
   - So the full table's accuracy at small n is the accuracy of whatever
     fills the empty cells: add-one counts, a fall-back to plurality, or
     shrinkage toward independence. "The n at which the full table
     overtakes independence" would then measure the prior.
   - Fix:
     - Pre-register one smoothing family: a Dirichlet prior centred on the
       independence model, i.e. shrinkage toward it, with its strength
       chosen by inner cross-validation on the estimation set only.
     - Report, per draw, the share of scored decisions whose vote pattern
       was seen in the estimation set.
   - With five models the full table has 11^5 = 161,051 cells per class and
     cannot be estimated at all. Drop it from the five-model run instead of
     reporting a number for it.
2. **The differences are smaller than the noise the design can resolve.**
   - In the binary study, rules differed by under a point above 0 dB and by
     about 3 points at −4…−2 dB.
   - At n = 100 a draw scores 1,650 decisions per label. The standard error
     of one accuracy is about 1.2 points near 50%.
   - The 200 draws share frames, so their spread is not a confidence
     interval. Only 3 seeds are independent replicates of the models.
   - Fix:
     - Score every rule on the same held-out frames of each draw and report
       paired differences.
     - Pool the band for the headline.
     - Give the crossover n with a seed-level range, not an interval from
       the draws.
   - The disagreement is concentrated at −8…−4 dB. All three differ on 14.4%,
     12.9% and 7.1% of frames there, against 0.3% at +2 dB. The upper half of
     the pre-registered band will tie by construction; say so in advance.
3. **Hard against soft is confused with independent against dependent.**
   - The softmax average uses more information than any rule on hard
     decisions. A table rule that fails to beat it shows that decisions lose
     information, not that dependence is cheap or dear.
   - The natural ML baseline is missing: a multinomial logistic stacker on
     the concatenated log-softmax, which models dependence implicitly. It is
     also what FuseAMC uses.
   - Fix: add the stacker and a soft independence rule (the product of
     per-model calibrated posteriors). Compare hard rules with hard rules
     and soft rules with soft rules.
4. **"At least one right" is not a ceiling for table rules.** A BKS-type
   rule may output a class none of the members chose. Use the in-sample
   BKS floor (resubstitution on all frames of the label) as the bound,
   since it is optimal for the decision pattern. Report the oracle
   separately.
5. **The blocks are read off the frames the rules are scored on.**
   - The blocks ({QAM16, QAM64}, {AM-DSB, WBFM}, {QPSK, 8PSK}, sink) come
     from `VOTE_2016.md` and `BINARY_FUSION_2016.md`, which used all
     frames. That is a mild leak.
   - Fix: fix them in writing now from the 2016 literature and the
     11-class confusion matrices of the *training-backbone* runs, or select
     them per draw from the estimation set only.
   - Name the sink class before running. At −20 dB it is AM-SSB, but which
     class absorbs decisions at −8…−4 dB has not been stated.
6. **The class-block rule needs a precise factorisation, or it will be
   tuned after the fact.**
   - One definition: P(u | c) = P(b(u) | c) · Π_blocks P(u restricted to
     block | b(u), c). Here b(u) is the vector of block indices of the three
     decisions; independence holds across models in the first factor, and
     there is a joint table inside each block.
   - Write it down before the first run.
7. **The second-order Bahadur–Lazarsfeld truncation is not always a
   probability.** The binary study had to clip it in 23 of 960 cells on the
   QAM pair and 87 of 960 on WBFM. With 11 one-against-rest bits per model
   that will be worse. Report how often it is clipped.

## Rewritten question

**Primary.**

- **Setting.** Eleven-class RML2016.10a decisions of three deep classifiers
  whose errors correlate at about 0.8, at labels −8…−4 dB, where they
  disagree most.
- **The question.** How many labelled frames per class does each rule need
  before it beats the confusion-matrix independence rule (Xu–Krzyżak–Suen,
  i.e. M-ary Chair–Varshney) by more than paired sampling noise? The rules:
  - the BKS table, shrunk toward independence (Kim–Ghahramani-style
    Dirichlet);
  - a Kang–Kim classifier-dependency product approximation;
  - a **class-block** model that keeps a joint table only for votes inside
    the confusable blocks fixed in advance;
  - a logistic stacker on the softmax outputs (a separate soft-rule
    comparison against the softmax average).
- **The test.** Does the class-block model reach the in-sample BKS floor
  with at least five times fewer frames than BKS and fewer than Kang–Kim?
- **The check.** Does the BKS crossover agree with Raudys and Roli's
  analytical small-sample model of BKS generalisation error?

**Reporting.**

- Paired differences on the same scored frames.
- The crossover n with its range over 3 seeds.
- Decision counts behind every point.
- The share of scored decisions in seen cells.

**Interesting either way.**

- If the class-block model wins, the structure of the dependence is
  readable from the confusion matrix in advance. That is a concrete M-ary
  rule for the 2026 survey's confusion-matrix proposal.
- If it does not, the dependence is spread through the low-SNR sink. The
  crossover n is then a measured sample cost of M-ary dependence modelling
  for RadioML-sized data, set against Raudys–Roli's prediction.
