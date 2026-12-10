# Digest: datasets, benchmarking practice and reproducibility in AMC

Source notes: `../datasets_benchmarks_reproducibility.md` (second pass, 9–10 Dec 2026). Part (a) uses only claims checked against the source.

## (a) Most important findings

1. **RML2016.10a's AM-SSB class contains no signal.** It is noise at every SNR label, so a network "learns to recognize noise as AM-SSB". AM-DSB and WBFM are near-bare tones. The same holds in 2016.04C. (CSP Blog, 2020, 2021)
2. **The 2016 SNR label is not an SNR.** It is "off by tens of dB" (the signals are much stronger), and the noise floor varies "from signal type to signal type even for the same SNR parameter" (2016.10b). (CSP Blog, Aug 2020)
3. **RML2018.01A has a wrong `classes.txt` and little variation.** The roll-off is "not actually varied", symbol rate and carrier offset barely change, and there is no physical sample rate. (CSP Blog, Sep 2020)
4. **DeepSig has disowned the sets without listing the errata.** They are "Historical", with "several known errata", "NOT currently used within DeepSig products". Licence CC BY-NC-SA 4.0. (deepsig.ai, Dec 2026)
5. **Synthetic-to-real transfer collapses onto a few classes.** A CNN at 61.4% on RadioML 2018 scores 23.2% on ModForge, a 24-class over-the-air set; "numerous modulation classes collapse towards a small subset of predicted classes". (arXiv 2610.26999)
6. **The CSPB.ML pair isolates a carrier-offset shift.** A cyclic-cumulant classifier is unaffected by it (0.82); a CNN on I/Q "fails". Accuracy falls with record length: 0.82 / 0.78 / 0.68 at 32,768 / 16,384 / 8,192 samples. (CSP Blog, 2022)
7. **Generators have bugs too.** CSPB.ML.2018/2022 held duplicated signal parameters from RNG seeding, fixed as R2 in 2023; their SNR truth files were wrong until 2020. (CSP Blog)
8. **The tuning protocol can manufacture an architecture gap.** On RadioML 2018 a 22.94-point lead shrinks to 2.46 points under per-family tuning, "primarily hyperparameter-driven". (arXiv 2605.27673)
9. **A unified replication on RML2016.10a spreads over 12.8 points.** Ten models score 47.0–59.8% under one protocol: single runs, three of them at the 100-epoch ceiling. (arXiv 2502.05315)
10. **No shared split or benchmark.** RadioML is "a single set" (arXiv 2207.09918); the field is "lacking solid common benchmarks" (arXiv 2207.09647).

## (b) Open problems

- **No cross-dataset or over-the-air benchmark.** Zhang et al. (arXiv 2207.09647); Electronics 15(10) 2112 (unverified).
- **Undisclosed RadioML errata.** DeepSig; CSP Blog (2023).
- **Why transfer collapses onto particular sinks.** CorteXforge reports the collapse but does not explain it; inference.
- **Effect of empty and degenerate classes on accuracy and on low-SNR sinks.** The classes are documented by the CSP Blog; the effect is unquantified (inference).
- **Per-class SNR-label calibration.** The phenomenon is documented by the CSP Blog; no calibration was found (inference).
- **Budget, convergence and seeds as sources of irreproducibility.** The selection rule is shown in arXiv 2605.27673; the rest is inference.
- **Generator hygiene beyond CSPB.ML** (RML22, TorchSig, CSRD2025). Inference.

## (c) Ideas that fit the reader's situation

1. **An RML2016.10a audit note.** Cite the CSP Blog, add the per-class SNR slope and offsets (finding 4), remove carrier-only WBFM/AM-DSB and noise-only AM-SSB frames, and retrain to see how much of the ~92% ceiling remains.
2. **An explicit AWGN class** (Spooner's suggestion). Test whether AM-SSB stops being the low-SNR sink, with decision counts per cell.
3. **CSPB.ML.2018R2 → 2022R2 as a third domain pair.** Run none / augmentation / whitening at 33 bins with 5 converged seeds. A carrier-offset shift should not yield to whitening, which tests the limits of finding 1. Then submit blind predictions on CSPB.ML.2023G1.
4. **A seed, budget and selection-rule table.** Retrain published 2016 models at 100 vs 150 epoch ceilings over 5 seeds, and measure how much of the 12.8-point spread in arXiv 2502.05315 survives.
5. **MIGOU-MOD as a real test.** It uses 128-sample frames, so the existing checkpoints apply once the licence and samples per symbol are checked.

## (d) Relation to the reader's findings

- **1: supported.** RML2018's fixed roll-off and symbol rate mean one spectral envelope per family. Isolating the envelope as a cause has no counterpart.
- **2: consistent.** 2016.04C and 2016.10a are too similar to form a shift pair (CSP Blog), which supports using an independent generator.
- **3: extended.** ModForge's collapse is the same behaviour under a real shift.
- **4: confirmed qualitatively.** No slope-and-offset calibration exists; the reader's measurement extends it.
- **5: confirmed and extended.** Short records prevent validation; a model-based classifier loses 14 points from 32,768 to 8,192 samples.
- **6: partly contradicted.** One other unified replication finds a 12.8-point spread, though with single runs and some models at the ceiling.
- **7: no counterpart.** The paper / rebuild / authors'-code comparison, and budget as the cause, are unmatched.
- **8: extended.** Decision correction with heterogeneous evidence gains 1–3 points, tested with McNemar (arXiv 2608.02063, abstract).
- **9: confirmed.** WBFM and AM-DSB are tones in the spectrum; the reader's frame-level link to the ceiling goes further.
