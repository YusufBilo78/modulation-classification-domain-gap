# Digest: foundation models, self-supervised pretraining and LLMs for modulation classification

*Note added 2026-12-21 (`QAM_FLOOR_2016.md`). Where this file cites the
project's finding 5 as frame length or symbol count setting the high-SNR
QAM16/QAM64 floor, that reading is withdrawn at 128 samples. In a numpy
replica of the 2016 generator the QAM pair error above 10 dB is 10.00% at 700
training frames per (class, label) and 1.39% at 5,600, at the same 128
samples. More frames also brought 8× the gradient updates, and the two are not
yet separated. The 64- and 32-sample counts were measured at 700 training
frames per cell; whether shorter frames would also fall with more data is
untested. The notes below are left as written.*

Source: `../foundation_models_selfsupervised.md`, second pass. Part (a) uses confirmed claims only.

## (a) Most important findings

1. **Pretrained IQ encoders encode the acquisition, not the modulation.**
   - EMind and SpectrumFM embeddings cluster by dataset and sampling rate; dataset identity is more decodable than modulation.
   - Source: arXiv 2611.15566, NeurIPS 2026.
2. **A sampling-rate shift costs 35-45 points.**
   - A single-rate encoder falls from 58.47% to 23.58% on RML16A, and from 61.57% to 16.19% on RML18A, at unseen rates.
   - Multi-rate augmentation recovers part (31.01% on RML16A); physical-time positions recover more (37.86%).
   - Source: 2611.15566.
3. **On full-label RML2016.10a, foundation models sit in the supervised band.**
   - SpectrumFM 63.75%, EMind 60.95%, Radio-FM Base / Large / XLarge 63.50 / 63.24 / 63.32%.
   - No scaling from 17M to 115M parameters; fine-tuning is a fixed 25 epochs.
   - Source: 2608.05793.
4. **The pretraining gain disappears as labels grow.**
   - IQFM on RML2016: 38.1% at 50 labels per class (1.5× supervised), but 50.0% against 49.3% at 500.
   - Its 99.67% one-shot headline is a task-specific encoder on in-distribution testbed data.
   - Source: 2506.06718.
5. **Few-label SSL on RML2016.10a is modest.**
   - Mod-CL's linear probe reaches 57.33% with 5 labels per class per SNR, against SimCLR's 47.95% (2605.11875).
   - SemiAMC's gain comes mainly from high-SNR frames (2203.15932).
6. **Frozen features give the family, not the order.**
   - RFShape: 96.4% family vs 45.4% exact class (37 classes); tokenizer fine-tuning reaches only 50.0%.
   - Source: 2611.03947.
7. **Unseen classes are absorbed by their nearest neighbour.**
   - OSCAL (frozen Qwen3-0.6B, RML22): 98.8% of unseen 8PSK is called QPSK; "routing absorption follows modulation physics".
   - Source: 2611.40870.
8. **LLM prompting barely beats a good baseline.**
   - DiSC-AMC's fine-tuned 7B model reaches 83.0% vs DenoMAE2.0's 82.40% on a synthetic 10-class set, and collapses to about 5-10% at −30 dB (2510.00316).
   - Plug-and-Play: 69.92% on 2,000 synthetic test signals (IEEE WOCC 2025).
9. **VLM accuracy depends on the question format.**
   - "Nearly 90%" is 10-way multiple choice; on 57 classes a fine-tuned VLM reaches 56% vs 53.8% for a CNN (2601.13157).
10. **The evidence base is weak.**
    - "Strong OOD evidence remains limited"; 30 of 66 dataset entries serve both pretraining and evaluation; only 22 are public.
    - Source: 2609.04707.

## (b) Open problems

- **Attributing transfer gains; controlled protocols; OOD tests that separate pretraining from downstream data:** Pacheco Huachaca et al. (2609.04707).
- **Observation-biased pretraining, sampling-rate consistency:** Gui et al. (2611.15566); LatentWave (2606.06373).
- **Modulation order from frozen features:** RFShape (2611.03947).
- **Shift not removed by scale; no standardized datasets:** Khan et al. (2608.14694).
- **Token cost and low-SNR collapse in LLM pipelines:** DiSC-AMC (2510.00316); BATok (2610.12142).
- **Semantic grounding of synthetic-trained VLMs on live captures:** RF-Analyzer (2605.04676).
- **Abstaining on unseen classes:** OSCAL (2611.40870).
- **Inference:**
  - nobody audits RML2016.10a's SNR labels or separates data ceilings from model limits;
  - few-shot baselines are from-scratch networks, not feature classifiers;
  - error correlation between pretrained, LLM and supervised classifiers is unmeasured;
  - fixed epoch budgets leave convergence unreported.

## (c) Research ideas that fit the reader best

1. **Does SSL learn the envelope / rate shortcut?**
   - Pretrain a small encoder (masked vs contrastive, with and without resampling) on RML2016 source frames.
   - Probe "which domain" against "which modulation"; test on the generator; compare with whitening and augmentation; vary samples per symbol (4-16).
2. **Objective diversity as error decorrelation.**
   - Fine-tune a contrastive-pretrained backbone; measure error correlation with the supervised model on the same 99,000 frames; rerun Chair-Varshney and Kam-Zhu-Gray on QAM16/QAM64 and AM-DSB/WBFM.
3. **Honest few-shot baselines.**
   - At 1, 5, 50 and 500 labels per class: cumulants + SVM, nearest centroid, a converged augmented network, an SSL linear probe; IQFM's 17.8 / 38.1 / 50.0% alongside.
4. **Family-not-order as a frame-length law.**
   - Frozen probe and full fine-tuning on the four-class task at 128 / 64 / 32 samples, against the supervised 2,421 / 6,443 / 10,431 errors in 42,000.
5. **Abstention versus the sink as censoring-sensor fusion.**
   - Leave-one-class-out with threshold abstention (does it track "unseen" or "low SNR"?); fuse ternary A / B / abstain decisions from three models.

## (d) The reader's findings against the literature

| Finding | Verdict | Evidence |
|---|---|---|
| 1. Envelope / oversampling causes the gap | **Confirmed and extended** | Pretrained encoders cluster by dataset and rate; unseen rates cost 35-45 points (2611.15566) |
| 2. On 2016, augmentation closes a small gap | **Consistent, untested** | IQFM's gain gone at 500 labels per class |
| 3. Unseen classes sink into their family | **Confirmed** | OSCAL 8PSK → QPSK 98.8%; RFShape family 96.4% vs order 45.4% |
| 4. 2016 SNR label is not an SNR | **Not addressed** | — |
| 5. Frame length caps QAM16/QAM64 | **Possible tension** | RFShape blames adaptation; fine-tuning adds 4.6 points |
| 6. Architectures within about one point | **Confirmed and extended** | Three foundation-model families at 61-64%, no scaling (2608.05793). To check: AMR-LLM's claimed +5% (IJCAI 2026) |
| 7. Under-training reports a floor | **Risk present** | Fixed epoch budgets, no stopping rules |
| 8. Shared errors, little fusion gain | **Extended** | VLM-CNN complementarity across task types (2604.03774); expert routing (2611.15609) |
| 9. Ceiling about 92% is a data property | **Consistent** | No model exceeds about 64% overall on RML2016.10a |
