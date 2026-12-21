# Where does the four-class QAM floor on 2016 come from?

Above 10 dB the four-class box on RML2016.10a (BPSK, QPSK, QAM16, QAM64; 128
samples) keeps confusing the two QAMs. Over 14 seeds, 9.52% of the QAM frames
are called the other QAM (2,000 of 21,000 decisions). The rate is flat with
the label from +2 dB up (`SNR_2016.md`). Cropping the frame to 64 or 32 samples
raises it. This repository read that as a frame-length ceiling, not a noise
one.

The literature review (`reports/Modülasyon sınıflandırmada açık problemler.md`,
idea 6) objected: an ideal coherent receiver would almost never confuse 16QAM
and 64QAM at 16 symbols. So the floor could come from the channel chain the
file was made with, from the text payload, or from the amount of training data
(about 700 frames per class and label).

This page tests those candidates with a numpy rebuild of the generator. Colab
task `qam_floor_2016`, run 2026-12-20/21. The reading was fixed in advance in
`src/qam_floor.py`.

## The short answer

- **In domain, a replica of the published generator reproduces the floor.**
  At 1000 frames per cell it gives 10.0%, against 9.5% for the model trained on
  the file. Removing the channel, or replacing the text payload with random
  bits, moves it by less than five seeds can resolve: each 95% interval is
  within ±1.7 points, and 2.4 points would have been detected.
- **With 8× the frames, the floor falls to 1.3–1.4%.** That is 5,600 training
  frames per cell instead of 700, at the same 128 samples. So 16 symbols do
  carry the information; at 700 training frames per cell the backbone does not
  extract it. More frames also mean 8× the gradient updates, and the two are
  not yet separated.
- **The file's own learning curve agrees.** It gives 20.4 / 17.3 / 9.5% at
  250 / 500 / 1000 frames per cell. Its last doubling cuts the error by the
  same factor as the replica's doublings.
- **Models trained only on replica frames at 8000 per cell beat every
  file-trained model on the file's QAM pair.** The six replica models score
  0.9–5.9%; the 14 file-trained models score 6.9–14.7%. The safe number is the
  AWGN one, 5.1%, which does not depend on a fading trajectory.
- **At 1000 per cell the replica does not transfer.** On the file it scores
  17.8–21.0%. Replica-trained models call 30–34% of the file's QAM16 frames
  QAM64; the file-trained model calls 12% of them QAM64.
- **The replica is not the file in two ways found here.**
  - Its multipath tap kernel is not the one GNU Radio 3.7.10 used.
  - The file's measured SNR stops rising near 20 dB, from label +4 up for
    the QAMs and from +10 for PSK. The replica's does not. On the file, "flat with label" is therefore not
    "flat with SNR".

**What this withdraws.** "Frame-length ceiling, not a noise one" is withdrawn
as a statement about 128 samples. The floor is not set by the frame length.
It comes with about 700 training frames per (class, label), and more frames
remove it. The replica carries the "not noise" half: its floor is flat while
its SNR keeps rising.

![figure 42](figures/42_qam_floor_2016.png)

## Setup

**The replica** is `src/rml2016_replica.py`. It follows the published code:
`radioML/dataset`, gr-mapper and GNU Radio 3.7's channel blocks. It covers:
- the text payload, read from its first byte in every run under a 256-bit
  mask;
- unscaled integer QAM grids;
- an RRC filter (β = 0.35, 88 symbols, 8 samples per symbol), causal, so every
  run starts with about 350 samples of ramp-up;
- the generator's frame sampler;
- the dynamic channel: three paths at 0, 0.9 and 1.7 samples, sum-of-sinusoids
  faders at 1 Hz Doppler, a carrier walk, and noise of amplitude
  10^(−label/10).

Two switches:
- `source`: `text`, or `random` (fair coin flips).
- `channel`: `rml`, or `awgn`. The `awgn` setting replaces fading, multipath
  and the carrier walk by one uniformly random phase per frame, scaled by the
  channel's mean power gain.

**One seed is about one channel.** `generate()` draws the faders first, from
`default_rng([20160, seed])`. So replica seed *k* has the same fading
trajectory for both payloads and for both frame counts. The torch seed is also
*k*. Every run of the generator replays its trajectory from t = 0, as the
file's generator does with its fixed seed 0x1337. A QAM run is 40,000 samples
(0.2 s), so at 1 Hz Doppler it covers about 0.2 of a fading cycle.

**Protocol.** The same as the four-class table: 70/15/15 split per (class,
label), batch 256, learning rate 1e-3, ceiling 100, patience 20, checkpoint
chosen on validation accuracy. Runs:
- **1000 frames per cell:** all four configurations, 5 seeds each.
- **8000 frames per cell:** the text payload only, rml and awgn, seeds 0–2.
- **Trained on the file:** 250 and 500 frames per cell, 5 seeds each, for the
  learning curve (`train_backbone.py --frames-per-cell`). The 1000 point is
  the 14-seed file already in the repository.

**Scoring.** Each replica model is scored twice:
- **in domain:** on its own test split;
- **on the file:** on all 80,000 BPSK/QPSK/QAM16/QAM64 frames of RML2016.10a,
  none of which it saw.

A file-trained model is scored on its own test split (150 frames per cell).

**The metric.** QAM pair error is the share of QAM16 and QAM64 frames called
the other QAM, pooled over labels 10–18.

**Convergence.** Every run converged (`best_epoch + patience <= ceiling`).

| run | best epochs (ceiling 100, patience 20) |
|---|---|
| replica text/rml f1000 | 18 25 39 30 40 |
| replica random/rml f1000 | 18 23 41 28 37 |
| replica text/awgn f1000 | 28 23 19 18 26 |
| replica random/awgn f1000 | 29 29 18 25 24 |
| replica text/rml f8000 | 16 33 21 |
| replica text/awgn f8000 | 30 14 15 |
| file f250 | 35 34 27 29 34 |
| file f500 | 33 33 32 44 40 |
| file f1000 (s14) | 16–46 |

## Results

QAM pair error above 10 dB, pooled over seeds; seed standard deviation in
brackets. The decision counts are QAM frames. For a model trained on the file,
"in domain" is the file (its own test split).

| model | frames per cell (training) | seeds | in domain | QAM decisions | on the file | QAM decisions |
|---|---|---|---|---|---|---|
| trained on the file | 250 (175) | 5 | 20.42% (1.89) | 1,900 | — | |
| trained on the file | 500 (350) | 5 | 17.31% (2.11) | 3,750 | — | |
| trained on the file | 1000 (700) | 14 | **9.52%** (1.94) | 21,000 | — | |
| replica text/rml | 1000 (700) | 5 | **10.00%** (1.83) | 7,500 | 19.94% (15.21) | 50,000 |
| replica random/rml | 1000 (700) | 5 | 11.31% (1.29) | 7,500 | 21.01% (14.20) | 50,000 |
| replica text/awgn | 1000 (700) | 5 | 11.43% (2.90) | 7,500 | 18.83% (2.90) | 50,000 |
| replica random/awgn | 1000 (700) | 5 | 9.97% (0.91) | 7,500 | 17.83% (1.09) | 50,000 |
| replica text/rml | 8000 (5,600) | 3 | **1.39%** (1.08) | 36,000 | 2.72% (2.79) | 30,000 |
| replica text/awgn | 8000 (5,600) | 3 | **1.26%** (0.11) | 36,000 | **5.14%** (0.32) | 30,000 |

Per seed:

| | in domain | on the file |
|---|---|---|
| text/rml f1000 | 9.6, 8.3, 8.3, 12.3, 11.5 | 14.9, 10.5, 7.5, 21.4, 45.5 |
| random/rml f1000 | 10.8, 10.2, 13.3, 10.3, 11.9 | 14.0, 14.1, 11.1, 20.0, 45.7 |
| text/awgn f1000 | 10.9, 8.7, 11.7, 16.2, 9.6 | 20.2, 15.4, 17.6, 23.1, 18.0 |
| random/awgn f1000 | 9.1, 9.8, 9.7, 11.5, 9.7 | 17.7, 17.9, 17.3, 19.6, 16.7 |
| text/rml f8000 | 2.6, 0.6, 0.9 | 5.9, 1.3, 0.9 |
| text/awgn f8000 | 1.2, 1.4, 1.2 | 5.4, 4.8, 5.2 |

The 14 file-trained seeds range 6.9–14.7. The first five of them, pooled,
give 9.69%.

## 1. In domain the replica reproduces the floor, and neither switch sets it

**The level matches.** text/rml gives 10.00% against the file's 9.52%. The
split between the two QAMs matches too: QAM16 / QAM64 recall is 87.1 / 91.1
against 86.7 / 91.9. The pre-registered tolerance was 3 points; the difference
is 0.5.

**The shape matches.** In domain the floor is flat with label from +4 up:
11.3, 9.9, 10.1, 10.9, 10.9, 9.2, 9.1 and 9.9% at labels 4–18. Over the same
labels the replica's measured QAM16 SNR rises from 24 to 52 dB (section 5).
In the replica, then, the floor is not noise.

**Neither switch moves it beyond the noise.** The 2 × 2 at 1000 per cell,
normal approximation, 10 models per arm:

| effect | points | 95% interval |
|---|---|---|
| channel (rml − awgn) | −0.05 | −1.70 … +1.61 |
| payload (text − random) | +0.07 | −1.58 … +1.73 |
| interaction | −2.76 | SE 1.69 |

- The pooled seed sd is 1.89 points. Binomial noise alone (1,500 QAM
  decisions per seed) would give 0.79; the rest is training-to-training
  variation.
- An effect of 2.4 points would have been detected with 80% power. A 1-point
  effect could not be.
- The interaction is 1.6 standard errors: not resolved.

**The awgn switch changes two things.** It removes fading, multipath and the
carrier walk, and it also gives every frame a uniformly random phase. The rml
replica's phase is partly pinned by its fixed trajectory. The totals match,
but the errors are not the same:
- awgn models lean harder towards QAM16 → QAM64: 76–77% of their pair errors,
  against 60–61% under rml.
- Their QPSK recall is lower: 97.0 / 97.2 against 99.1 / 99.3.

**A fixed multipath channel does not set it either.** The five rml
trajectories span an in-band SIR (power of a flat complex gain against the
rest) of 5.9 to 23.2 dB (section 4). Their in-domain floors run 8.3–12.3% for
text/rml, in no order related to it.

**Ramp-up frames do not explain it.** Frames that start inside the RRC ramp-up
(start < 350 samples) are 1.8% of the QAM frames. At 1000 per cell they carry
2.5–3.5% of the pair errors. Without them the floor is 9.8–11.3%.

## 2. More frames remove it

At 8000 frames per cell (text payload, seeds 0–2) the in-domain floor is
**1.39%** (rml) and **1.26%** (awgn). Both are separated from their
1000-per-cell values: the seed ranges are disjoint. The fall is:
- 7.2× (rml) and 9.0× (awgn) against all five 1000-per-cell seeds;
- 6.3× and 8.3× against the same seeds 0–2.

The 8000-per-cell floor is flat with label too: 1.9, 1.5, 1.2, 1.3, 1.3, 1.4,
1.2, 1.7 and 1.3% at labels 2–18 (rml).

**What is left of the 1.3% is not shown to be an information limit.**
- Ramp-up frames (1.8% of QAM frames) carry 18% (rml) and 16% (awgn) of the
  remaining pair errors. Without them the floor is 1.16 / 1.08%.
- Under rml the error rises with position in the run: 0.4% at samples
  700–2,000, then 0.9, 1.0, 1.3 and 1.5% at samples 30,000–40,000, with
  7,000–9,000 frames per bin. The carrier walk's phase spread grows during a
  run, so late frames carry rotations the model sees less often.
- Under awgn, which draws a random phase for every frame, it is flat at about
  1.0%.

**Frames are not separated from training length.** Patience and the
learning-rate schedule are counted in epochs. An epoch at 8000 per cell is
1,750 updates, against 219 at 1000 per cell.

| | 1000 per cell | 8000 per cell |
|---|---|---|
| updates to the best checkpoint | 3.9–9.0k | 24.5–57.8k |
| patience window | 4.4k | 35k |

The checkpoint is chosen on overall validation accuracy, which is nearly blind
to this floor:
- At 1000 per cell the whole 10-point floor is about 150 of 12,000 validation
  frames.
- A 5-point change in it is 0.6% of validation accuracy. The validation
  accuracy's own standard error is about 0.4%.

The file-trained seeds hint that stopping matters. Across the 14 seeds at 1000
per cell:
- Best epoch against QAM pair error gives r = −0.61 (permutation p 0.025
  two-sided).
- The two earliest stoppers (epochs 16 and 20) are the two worst seeds (14.7%
  and 11.3%).
- Across the 20 replica models at 1000 per cell, r = +0.03.

So the evidence on this point is mixed. The finding stands as: **not
information; more frames remove it; whether through the frames or the updates
that come with them is not yet separated.** Experiment (b) under "Next"
separates them.

## 3. The file's own learning curve agrees

Trained on the file, the floor is **20.42 / 17.31 / 9.52%** at 250 / 500 /
1000 frames per cell. That is 175 / 350 / 700 training frames per cell, and
1,900 / 3,750 / 21,000 QAM decisions.

The error factor per doubling:
- 0.85 from 250 to 500. This step is within the seed spread (t 2.5, ranges
  overlap).
- 0.55 from 500 to 1000. Separated.
- 0.52 (rml) and 0.48 (awgn) per doubling for the replica from 1000 to 8000.

The direction of the errors changes along the curve in the same way:
- At 250 and 500 frames per cell the pair errors split evenly: 53% and 52% go
  QAM16 → QAM64.
- At 1000 they lean to one side: 64% (QAM16 → QAM64 12.1%, QAM64 → QAM16
  6.9%).
- The replica at 1000 per cell leans the same way, 60–77%.

The file cannot go further, because it has only 1,000 frames per cell; the
replica takes over from there.

Two caveats:
- The 250 and 500 runs use one fixed subset (loader seed 0) for all five seeds.
  Their seed sd leaves out subset-to-subset variation.
- The 1000 point was written by an older version of `train_backbone.py`
  (2026-12-09). Batch size and learning rate were not stored; 256 and 1e-3 are
  inferred from the defaults. Rerunning 1000 per cell alongside 250 and 500
  would remove the doubt.

## 4. On the file

### At 1000 per cell the replica does not transfer

On the file the four configurations score 17.83–21.01%, against 9.52% for the
file-trained model. The awgn configurations are separated from it (disjoint
seed ranges).

**The extra errors go one way.**

| | QAM16 called QAM64 | QAM64 called QAM16 | share of pair errors that are QAM16 → QAM64 |
|---|---|---|---|
| replica configurations, on the file | 30.0–33.9% | 5.6–8.5% | 79–84% |
| file-trained model | 12.1% | 6.9% | 64% |

The replica rate holds at every label from 0 to 18 (28–38%). To a model
trained on the replica, the file's QAM16 looks more like QAM64 than the
replica's own QAM16 does.

One candidate is the file's SNR ceiling (section 5). Above label 10 the file's
QAM16 measures about 20 dB; the replica's measures 36–52 dB (seed 0). This is
not shown.
Experiment (a) under "Next" tests it without training.

### Only seed 4 collapses, and the channel says which seeds transfer

- **Seed 4 collapses** in both rml payloads, which share its fading
  trajectory. It calls 71.5% / 75.5% of the file's QPSK and 80% / 83% of its
  QAM16 frames QAM64.
- The same seed under awgn scores a normal 18.0 / 16.7%.
- **Seed 3 does not collapse.** At 21.4 / 20.0% it sits inside the awgn range.
- Without seed 4, rml pools to 13.55% (text) and 14.83% (random) on the file.

**The file's channel, rebuilt.** `tools/rml2016_file_channel.py` rebuilds it
from the GNU Radio 3.7.10 source:
- fader *j* is seeded with boost::mt19937(0x1337 + *j*);
- the uniform draws follow Boost's mapping;
- the cosine table is emulated;
- the taps use 3.7.10's kernel (section 5).

The script also measures each channel state over the signal band.

| channel | in-band SIR median (dB) | deepest in-band null median (dB) | power gain median |
|---|---|---|---|
| the file (0x1337) | 18.5 | −0.79 | 3.51 |
| replica seed 0 | 17.1 | −0.29 | 4.45 |
| replica seed 1 | 10.6 | −0.73 | 1.43 |
| replica seed 2 | 18.3 | −1.21 | 1.95 |
| replica seed 3 | 23.2 | −0.38 | 0.91 |
| replica seed 4 | **5.9** | **−3.05** | 1.01 |

Seed 4 is a deep two-path cancellation, in every frame of every run.

**Distance to the file's channel orders the seeds.** The script takes each
frame's band response with its flat phase removed, over 40 runs with the
carrier walk, and finds each file state's nearest neighbour among a seed's
states. The median distance, against the seed's on-file error (mean of the two
payloads):

| seed | 2 | 1 | 0 | 3 | 4 |
|---|---|---|---|---|---|
| distance | 0.065 | 0.082 | 0.086 | 0.162 | 0.525 |
| QAM pair error on the file | 9.3% | 12.3% | 14.5% | 20.7% | 45.6% |

- Spearman 1.0, exact one-sided p = 1/120 = 0.008.
- With the phase kept (modulo 90°), the order is 0.90 (p 0.042).

Read this as an observation found after the fact, not a test:
- two distance definitions were tried;
- seeds 0 and 1 differ by 0.004;
- the rebuilt trajectory has not yet been checked against the file's frames.

What it says: **at 1000 per cell, transfer to the file depends on how close
the trained channel is to the file's.**

Among 60 replica seeds:
- 23% are at least as far from the file as seed 3;
- 2% are as far as seed 4.

### At 8000 per cell the replica beats the file-trained model on the file

**All six 8000-per-cell models score below the best of the 14 file-trained
seeds** (6.93%):
- text/awgn: **5.14%** (5.4, 4.8, 5.2);
- text/rml: 2.72% (5.9, 1.3, 0.9).

Qualifiers:
- They trained on 8× the frames: 5,600 per cell against 700.
- The rml 8000 runs used seeds 0–2. Those are the three trajectories that
  transferred best at 1000 per cell, so 2.72% depends on the trajectory. The
  awgn 5.14% does not; quote that one.
- rml against awgn at 8000 is not separated: text/rml seed 0, at 5.9%, is above
  all three awgn seeds.
- The replica models are scored on all 1,000 frames per cell; the
  file-trained model on its 150-per-cell test split.

Seed-matched, the on-file error falls 4.0× (rml, 10.94 → 2.72) and 3.4× (awgn,
17.71 → 5.14) from 1000 to 8000 per cell. The errors still lean the same way:
90% (rml) and 94% (awgn) of the on-file pair errors are QAM16 → QAM64. QAM16
recall on the file is 94.1 / 89.4%, against 98.5 / 98.4% for QAM64.

**Where they pay.** Accuracy by label, four classes. Replica models are scored
on the file; the file-trained model on its own test split.

| label | −16 | −14 | −12 | −10 | −8 | −6 | −4 | −2 | 0 | 10 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| file-trained, 1000 per cell | 27.5 | 32.0 | 38.9 | 44.4 | 53.6 | 66.2 | 74.1 | 87.6 | 92.8 | 94.7 | 94.0 |
| replica text/rml, 8000 | 24.9 | 27.5 | 34.7 | 43.8 | 55.7 | 73.9 | 87.2 | 94.9 | 96.7 | 97.8 | 97.2 |
| replica text/awgn, 8000 | 25.1 | 27.3 | 33.2 | 45.9 | 60.5 | 74.3 | 85.6 | 93.2 | 95.8 | 96.4 | 96.2 |

- They are worse at −16 … −12 dB, and rml at −10.
- They are better at every label from −8 up.
- Accuracy over all labels: 73.34 / 72.89% against 70.80%.
- Accuracy above 10 dB: 97.58 / 96.24% against 94.24%.
- They give a little up on PSK above 10 dB. BPSK recall is 98.8% (rml)
  against 99.3%. QPSK recall is 98.0% (awgn; seed 1 alone 94.9%) against
  98.9%.

## 5. Where the replica is not the file

### The multipath tap kernel

GNU Radio 3.7.10, `selective_fading_model_impl.cc:98`, spreads each path over 8
taps with:

    interpmag = d_sintable.sinc(2*M_PI*dist);    // sinc(x) = sin(x)/x

That is `np.sinc(2(k − d))`. The replica uses `np.sinc(k − d)`. GNU Radio
3.7.5 to 3.7.11 all have 2π; it became π only by 3.7.12, after RML2016.10a was
made.

| | replica kernel | GNU Radio 3.7.10 kernel |
|---|---|---|
| path 1 (delay 0.9): phase against a pure delay | ±1.5° | ±15° |
| path 2 (delay 1.7): gain over the band | 0.92–1.00 | 0.49–0.54 |
| path 2: phase against a pure delay | ±3° | ±56° |
| mean power gain | 2.41 (the scale the awgn switch uses) | 2.20 (0.4 dB less) |

With the file's own faders, the replica's kernel gives a median in-band SIR of
24.0 dB; GNU Radio's gives 18.5 dB.

**What follows:**
- For the same fader state, the file's channel is more dispersive than the
  replica's rml channel. That makes transfer to the file harder, not easier.
- It does not touch the in-domain results. The floor did not depend on the
  channel at all, within 2.4 points.
- It does mean `channel="rml"` was not the published channel. The replica's
  docstring now says so.

### The file's SNR stops rising; the replica's does not

`tools/replica_snr.py` measures the replica's frames with the repository's
own estimator (`tools/measure_rml2016_snr.snr_db`): text/rml, seed 0, 400
frames per cell, frames starting after the ramp-up. The file's values are
`rml2016_measured_snr.json`. In each cell, the replica's value comes first,
then the file's.

| label | QPSK: replica / file (dB) | QAM16: replica / file (dB) | QAM64: replica / file (dB) |
|---|---|---|---|
| 0 | 6.2 / 5.1 | 15.9 / 14.0 | 22.3 / 17.2 |
| 4 | 14.1 / 12.2 | 23.9 / 18.5 | 30.2 / 19.1 |
| 10 | 26.2 / 19.6 | 36.1 / 20.4 | 42.2 / 21.8 |
| 18 | 42.1 / 19.4 | 52.0 / 20.9 | 58.3 / 19.5 |

**The replica's SNR keeps rising**, about 2 dB per dB of label, as the
published code predicts. **The file's stops** near 20 dB: from label +4 up for
the QAMs, from +10 for PSK. The same estimator reads 58 dB on the replica. So
the 18–22 dB ceiling that `NOISE_2016.md` §4.3 put down to the method is in
the file.

Its cause is not known. Something in the chain that made the file adds about
−20 dB of signal-proportional content that the published code does not. Two
possibilities:
- **real noise**: the file's frames above label 10 then really sit near 20 dB;
- **content outside the band that the estimator counts as noise**: their true
  SNR is then higher than read.

Candidates for the source: the parts the replica leaves out, such as the
sample-rate-offset resampler and table quantisation, or code that differs
from the published version.

**Consequences:**
- On the file, "flat with SNR" was flat with the label over a measured SNR of
  about 20 dB at every label from +4 up. It is no evidence against noise on its
  own. The replica carries that argument instead: its floor is flat while its
  measured SNR rises from 24 to 52 dB.
- "Above 10 dB" compares a file band at about 20 dB with a replica band at
  36–58 dB. That is harmless for the floor, which is flat in both.

Two more differences:
- **The QAM offset over PSK.** At labels −6 … +2 the replica's QAM sits +10.3 /
  +16.5 dB above PSK; the file's sits +9.2 / +13.5 dB. Unscaled integer grids
  predict +10.0 / +16.2. The file's QAM64 value is likely pulled down by the
  ceiling, which it reaches by label +2.
- **Power gain varies by seed.** Each seed's trajectory has its own power gain
  (median 0.91–4.45; the file's is 3.51). Replica seeds therefore sit at
  different true SNRs at one label.

The power gain probably also explains a mid-label difference. In domain,
the replica's QAM error reaches its floor about 4 dB later than the file's: at
labels −2 / 0 / +2 it is 22.3 / 15.9 / 15.7% (text/rml), against the file's
16.0 / 12.0 / 10.0%. The SNR table above uses seed 0, which has the largest
gain of the five. Seeds 1–4 sit 2.6–5.9 dB below the file's channel at one
label, and seed 4 measures 6 dB below seed 0. So, pooled over seeds, the
replica is at a lower SNR than the file at mid labels.

## 6. The pre-registered reading, scored

The four clauses written in `src/qam_floor.py` before the run:

1. **"Replica text/rml reproduces the file's QAM pair error (within 3 points)
   and transfers to the file."**
   - In domain: yes, 10.00 against 9.52.
   - Transfer at 1000 per cell: no, 19.94 on the file.
   - At 8000 per cell: transfers, and does better than the file-trained models.
2. **"random/awgn still shows the floor: it is the 16-symbol frame and the
   backbone."** Fired: 9.97%.
3. **"The floor falls with 8× the frames: data, not information."** Fired:
   1.26–1.39%, with the training-length caveat of section 2.
4. **"The replica does not reproduce the file: something in the file is not in
   the published code."** Partly, in two ways:
   - the replica was not exactly the published code (the kernel, section 5);
   - the file has something the published code does not produce (the SNR
     ceiling).

Clauses 2 and 3 both fired, and the pre-registration did not say which wins.
Clause 3 is the direct test. It runs the same 128-sample frame and the same
backbone with more frames, and the floor goes away. So clause 2's floor is the
frame and the backbone at 700 training frames per cell, not the frame and the
backbone as such.

## What this changes elsewhere

- **The four-class table** (`CLAUDE.md`, `SNR_2016.md`). "The QAM pair does
  not separate with SNR at 128 samples, so this is a frame-length ceiling, not
  a noise one" is withdrawn. It is a ceiling at about 700 training frames per
  cell. More frames remove it (frames and updates not yet separated). On the
  file, "flat with SNR" was flat with the label at a nearly constant measured
  SNR.
- **The frame-length results** (64 and 32 samples) were measured at the same
  700 training frames per cell. They show the floor rising as the frame
  shortens at that data size. Whether 64 or 32 samples would also fall to
  about 1% with 8× the frames is untested.
- **The 2016 / 2018 contrast.** The 2018 four-class table is 40,654 of 40,656
  above 10 dB. It had 2,048 frames per cell (about 1,400 training) as well as
  8× longer frames, so the contrast does not isolate frame length.
- **`NOISE_2016.md` §4.3.** The 18–22 dB ceiling is in the file, not in the
  method.
- **The literature review's idea 6** is answered. The floor is not the channel
  chain and not the payload; it is the amount of training data (or training).

## Next (proposed, not run)

- **(a) Inference only, on the saved 8000-per-cell checkpoints.** Score replica
  frames above label 10 with white noise added to bring their measured SNR to
  about 20 dB. This shows how much of the on-file error (2.7 / 5.1%) and its
  QAM16 → QAM64 lean is the file's SNR ceiling.
- **(b) Frames against training length.** Code written 2026-12-21, not yet
  run: `src/qam_floor_budget.py`, Colab task `qam_budget_2016`, read by
  `tools/qam_budget_analysis.py`. The protocol's epoch becomes a *decision*
  (plateau, patience, ceiling), and its length in updates is set apart from
  the number of frames. text/awgn, seeds 0–2, four arms, all at ceiling 100,
  patience 20, plateau 6 decisions:
  - A: 1000 per cell, a decision every 219 updates (qam_floor's protocol);
  - B: 1000 per cell, a decision every 1,752 updates (the 8000 run's
    schedule), run to 175,200 updates;
  - C: 8000 per cell, a decision every 219 updates;
  - D: 8000 per cell, a decision every 1,750 updates (qam_floor's protocol).

  Checkpoints are chosen on validation accuracy (the old rule; A and D check
  that they reproduce the runs above) and on validation accuracy above 10 dB
  (not the QAM pair error itself, which a read that sends QAM frames to QPSK
  lowers). Every read logs the test confusions, never used for any choice, so
  B is scored inside D's run length and C inside A's: nothing in training
  looks ahead, so the cut is exactly a run with that ceiling. The reading, with
  its thresholds, is fixed in the script's docstring before the run:
  u = (E_A − E_B) / (E_A − E_D) and f = (E_A − E_C) / (E_A − E_D); u ≥ 2/3
  with f ≤ 1/3 is the updates, the reverse the frames. About 1.4× the compute
  of qam_floor_2016, most of it B. Before the run, an automated review
  (four reviewers, each finding checked by a second agent) shaped the design
  above, and a CPU smoke run at 20 frames per cell checked that arm A's code
  reproduces qam_floor.py's predictions frame for frame (a code-path check
  only; nothing from it is quoted).
- **(c) The file's channel in the replica.** Fix the kernel (as a new option
  with its own output name, so the runs above stay reproducible). Add
  `channel="file"` with the rebuilt 0x1337 trajectory. First check that
  trajectory against the in-band tilt of the file's frames, on Colab where the
  pickle is. Then run 1000 per cell with 3 torch seeds, decoupled from the
  replica seed.
- **(d) Dose points.**
  - text/awgn at 250, 500, 2000 and 4000 per cell, to compare the shape of the
    curve with the file's, not only its last slope;
  - random/awgn at 8000;
  - text/rml at 8000 for seeds 3 and 4.
- **(e) Frame length with enough data.** 64 and 32 samples at 8000 per cell.
- **(f) Pretrain on the replica, fine-tune on the file.**

## Files

**Results**
- `qam_floor_rml2016_summary.json`: convergence and the pooled and per-seed
  confusions at every label, in domain and on the file, for the six replica
  configurations and the three file-trained points.
- `train_backbone_rml2016_f250_c4_colab.npz` and
  `train_backbone_rml2016_f500_c4_colab.npz`: the learning-curve points.
- Not in the repository: the per-frame files `qam_floor_rml2016_*.npz`
  (predictions with each frame's run position, about 9 MB) and the checkpoints
  stay on Drive.

**Code**
- `src/qam_floor.py` and `src/rml2016_replica.py`; Colab task
  `qam_floor_2016`.

**Analysis**
- `tools/qam_floor_analysis.py`: every number on this page from the result
  files, except the channel and SNR sections.
- `tools/rml2016_file_channel.py`: the GNU Radio 3.7.10 channel, the kernels,
  per-seed channel statistics, distances and the rank correlation.
- `tools/replica_snr.py`: the replica's measured SNR against the file's.
- `tools/qam_floor_figure.py`: figure 42.

**How the numbers were checked.** Four independent agents re-checked them from
the npz files:
- every headline number reproduced;
- the file's frame order was rebuilt, and the on-file confusions recomputed
  from the per-frame predictions matched the stored ones exactly for all 26
  models;
- a code audit found nothing that inflates the result: class order, I/Q order,
  normalisation, the 80,000-frame evaluation and leakage all check out.

They also found the kernel, the SNR ceiling, the training-length confound and
the seed-4 channel, all reported above.
