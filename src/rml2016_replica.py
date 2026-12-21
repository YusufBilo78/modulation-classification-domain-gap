"""
rml2016_replica.py -- the RML2016.10a generator rebuilt in numpy, with a switch
for each thing it does that an idealised generator would not.

Why: the four-class box on RML2016.10a loses 12-13% of QAM16 and 8% of QAM64
above 10 dB, flat with SNR (SNR_2016.md), while an ideal receiver would almost
never confuse the two at 16 symbols. To find out where that floor comes from,
the file has to be rebuilt with each candidate cause on or off. GNU Radio
3.7 is not available on Colab, so this module follows the published code
step by step instead (radioML/dataset, generate_RML2016.10a.py,
source_alphabet.py, transmitters.py; gr-mapper's constellation.cc; GNU
Radio 3.7's dynamic_channel_model, selective_fading_model and flat_fader).

What the published generator does, and what this module copies
---------------------------------------------------------------
payload    source_alphabet("discrete", tx_len, True): a text file read **from
           its first byte in every run**, unpacked one bit per byte, least
           significant bit first, XORed with a 256-bit random mask that repeats
           and is drawn afresh for every run. tx_len is 10,000 bits, 20,000 for
           QAM16 and 30,000 for QAM64, so every run carries 5,000 symbols
           (BPSK 10,000) of the same text. ASCII bits 5-7 are nearly constant,
           so in every symbol some bits are fixed by the mask rather than free.
           The original file (source_material/gutenberg_shakespeare.txt) is not
           in the dataset repository; rml2016_payload_standin.txt is the first
           4 KB of another Shakespeare text, which has the same ASCII-English
           bit statistics. `source="random"` replaces the payload with fair
           coin flips.
mapping    gr-mapper: bits taken most significant first, idx -> symvals[idx]
           -> the integer point table (QAM16 on {+-1,+-3}^2, QAM64 on
           {+-1..+-7}^2, unscaled: the pickle sits +9.5 / +15.2 dB above PSK at
           one label, as unscaled integer grids predict, NOISE_2016.md section 4).
shaping    pfb_arb_resampler_ccf at 8 samples per symbol with
           root_raised_cosine(32, 32, 1, 0.35, 32*11*8): an RRC with roll-off
           0.35 spanning 88 symbols. Causal, so a run's output starts with ~350
           samples of filter ramp-up, and the generator's sampler starts at a
           random sample in 50..500: the first frame of a run is often mostly
           ramp-up.
channel    dynamic_channel_model(200e3, 0.01, 50, .01, 0.5e3, 8, 1, True, 4,
           [0, 0.9, 1.7], [1, 0.8, 0.3], 8, 10**(-label/10), 0x1337):
             - carrier offset: a random walk, std 0.01 Hz per sample, clipped
               at 500 Hz, fresh every run (3.7 draws it with lrand48)
             - fading: three paths, each a sum-of-sinusoids fader (8
               sinusoids, Doppler 1 Hz at 200 kHz), the first Rician K = 4,
               spread over 8 taps by sinc interpolation. The fader is seeded,
               so **every run replays the same fading trajectory from t = 0**:
               all frames of all classes and labels see channel states from the
               same 0.2-0.4 s of one realisation. Here that realisation is drawn
               once per `seed`.
             - noise: complex Gaussian of power 10**(-label/5) (the label sets
               an amplitude), added after the fading
           `channel="awgn"` keeps the run structure, the shaping and the noise,
           and replaces fading, multipath and carrier walk by one uniformly
           random phase per frame, with the signal scaled by the fading
           channel's mean power gain so a label means the same SNR on average.
sampling   per run: first frame at randint(50, 500), then steps of
           randint(128, round(0.05 * run length)), until the run is used up;
           runs repeat until the cell has its frames.

Not copied: the sample-rate-offset walk (std 0.01 Hz on 200 kHz moves timing by
well under a sample over a run), the fader's angle walk (step 1e-10 rad), and
the sinc table's quantisation. Frames are returned at unit average power, as
every loader in this repository returns them.

Note, 2026-12-21: the tap kernel is not the one that made the file. GNU Radio
3.7.5-3.7.11 (selective_fading_model_impl.cc:98) interpolates with
d_sintable.sinc(2*M_PI*dist), sinc(x) = sin(x)/x, which is np.sinc(2(k - d));
_SINC below uses np.sinc(k - d), the form GNU Radio adopted only by 3.7.12. For
the same fader state the file's channel is more dispersive (path 2 at about
half the gain and +-56 degrees from a pure delay over the band, against +-3
here; mean power gain 2.20 against 2.41). `channel="rml"` is therefore not
the published channel. It is left unchanged so that the qam_floor_2016 runs
stay reproducible; QAM_FLOOR_2016.md section 5 has the details and
tools/rml2016_file_channel.py rebuilds the 3.7.10 kernel and the file's own
0x1337 fading trajectory.
"""

from __future__ import annotations

import pathlib

import numpy as np

import modem

FS = 200e3
SPS = 8
BETA = 0.35
RRC_SPAN = 88                       # symbols: 32 * 11 * 8 taps at 32 per symbol
FRAME = 128
LABELS = tuple(range(-20, 20, 2))

BPS = {"BPSK": 1, "QPSK": 2, "8PSK": 3, "PAM4": 2, "QAM16": 4, "QAM64": 6}
TX_BITS = {"QAM16": 20_000, "QAM64": 30_000}          # everything else 10,000

# transmitters.py
SYMVALS = {
    "BPSK": [0, 1],
    "QPSK": [0, 1, 3, 2],
    "8PSK": [0, 1, 3, 2, 7, 6, 4, 5],
    "PAM4": [0, 1, 3, 2],
    "QAM16": [2, 6, 14, 10, 3, 7, 15, 11, 1, 5, 13, 9, 0, 4, 12, 8],
    "QAM64": [0, 32, 8, 40, 3, 35, 11, 43, 48, 16, 56, 24, 51, 19, 59, 27,
              12, 44, 4, 36, 15, 47, 7, 39, 60, 28, 52, 20, 63, 31, 55, 23,
              2, 34, 10, 42, 1, 33, 9, 41, 50, 18, 58, 26, 49, 17, 57, 25,
              14, 46, 6, 38, 13, 45, 5, 37, 62, 30, 54, 22, 61, 29, 53, 21],
}


def _grid(levels):
    """Row-major, top row first, as gr-mapper's sym_qam tables are written."""
    return np.array([complex(re, im) for im in levels[::-1] for re in levels])


# gr-mapper constellation.cc, unscaled
POINTS = {
    "BPSK": np.array([1, -1], dtype=complex),
    "QPSK": np.array([1, 1j, -1, -1j]) * (np.sqrt(0.5) + 1j * np.sqrt(0.5)),
    "8PSK": np.exp(1j * np.pi / 4 * np.arange(8)),
    "PAM4": np.array([-3, -1, 3, 1], dtype=complex),
    "QAM16": _grid([-3, -1, 1, 3]),
    "QAM64": _grid([-7, -5, -3, -1, 1, 3, 5, 7]),
}

# dynamic_channel_model as generate_RML2016.10a.py builds it
DELAYS = (0.0, 0.9, 1.7)
MAGS = (1.0, 0.8, 0.3)
NTAPS = 8
N_SIN = 8
K_RICE = 4.0
FD_TS = 1.0 / FS
CFO_STD = 0.01
CFO_MAX = 500.0

STANDIN = pathlib.Path(__file__).with_name("rml2016_payload_standin.txt")


# --------------------------------------------------------------------------
# transmitter
# --------------------------------------------------------------------------

def text_bits(n_bits: int, path: pathlib.Path = STANDIN) -> np.ndarray:
    """The first n_bits of the file, one bit per byte, least significant first."""
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if raw.size * 8 < n_bits:
        raise ValueError(f"{path} holds {raw.size * 8} bits, {n_bits} needed")
    return np.unpackbits(raw, bitorder="little")[:n_bits]


def payload(cls: str, source: str, rng, text: np.ndarray | None) -> np.ndarray:
    n = TX_BITS.get(cls, 10_000)
    if source == "random":
        return rng.integers(0, 2, n, dtype=np.uint8)
    mask = rng.integers(0, 2, 256, dtype=np.uint8)
    return text[:n] ^ mask[np.arange(n) % 256]


def symbols(bits: np.ndarray, cls: str) -> np.ndarray:
    bps = BPS[cls]
    b = bits[: len(bits) // bps * bps].reshape(-1, bps).astype(np.int64)
    idx = (b << np.arange(bps - 1, -1, -1)).sum(1)
    return POINTS[cls][np.asarray(SYMVALS[cls])[idx]]


_RRC = modem.rrc_filter(RRC_SPAN, SPS, BETA) * np.sqrt(SPS)   # per-sample power = symbol power


def shape(sym: np.ndarray) -> np.ndarray:
    """Causal RRC at 8 samples per symbol; as many outputs as the resampler gives."""
    up = np.zeros(len(sym) * SPS, dtype=complex)
    up[::SPS] = sym
    n = len(up)
    m = n + len(_RRC) - 1
    nfft = 1 << (m - 1).bit_length()
    return np.fft.ifft(np.fft.fft(up, nfft) * np.fft.fft(_RRC, nfft))[:n]


# --------------------------------------------------------------------------
# channel
# --------------------------------------------------------------------------

class Fader:
    """GNU Radio 3.7 flat_fader_impl, phases drawn once and replayed every run."""

    def __init__(self, rng, los: bool):
        self.theta = rng.uniform(-np.pi, np.pi)
        self.theta_los = rng.uniform(-np.pi, np.pi)
        self.psi = rng.uniform(-np.pi, np.pi, N_SIN + 1)
        self.phi = rng.uniform(-np.pi, np.pi, N_SIN + 1)
        self.los = los

    def at(self, m: np.ndarray) -> np.ndarray:
        m = np.asarray(m, dtype=np.float64)[:, None]
        n = np.arange(1, N_SIN)
        alpha = (2 * np.pi * n - np.pi + self.theta) / (4 * N_SIN)
        s = np.sqrt(2.0 / N_SIN)
        h = (s * np.cos(2 * np.pi * FD_TS * m * np.cos(alpha) + self.psi[n + 1])
             + 1j * s * np.cos(2 * np.pi * FD_TS * m * np.sin(alpha) + self.phi[n + 1])).sum(1)
        if self.los:
            ang = 2 * np.pi * FD_TS * m[:, 0] * np.cos(self.theta_los) + self.psi[0]
            h = h / np.sqrt(K_RICE + 1) + np.exp(1j * ang) * np.sqrt(K_RICE / (K_RICE + 1))
        return h


_SINC = np.array([[np.sinc(k - d) for k in range(NTAPS)] for d in DELAYS])   # (paths, taps)


def mean_power_gain() -> float:
    """E sum_k |h_k|^2 of the fading channel: what `awgn` scales the signal by."""
    nlos = 2.0 * (N_SIN - 1) / N_SIN
    path = [nlos / (K_RICE + 1) + K_RICE / (K_RICE + 1)] + [nlos] * (len(DELAYS) - 1)
    return float(sum(g * a ** 2 * (_SINC[p] ** 2).sum() for p, (g, a) in enumerate(zip(path, MAGS))))


def starts_in_run(length: int, need: int, rng) -> list[int]:
    """generate_RML2016.10a.py's sampler (random.randint is inclusive at both ends)."""
    s = int(rng.integers(50, 501))
    hi = int(round(length * 0.05))
    out = []
    while s + FRAME < length and len(out) < need:
        out.append(s)
        s += int(rng.integers(FRAME, hi + 1))
    return out


def cell(cls: str, label: int, n_frames: int, source: str, channel: str, faders, rng,
         text) -> tuple[np.ndarray, np.ndarray]:
    """n_frames complex frames for one (class, label), and each frame's start in its run."""
    out = np.empty((n_frames, FRAME), dtype=np.complex128)
    pos = np.empty(n_frames, dtype=np.int32)
    noise_amp = 10.0 ** (-label / 10.0)
    gain = np.sqrt(mean_power_gain())
    k = 0
    while k < n_frames:
        x = shape(symbols(payload(cls, source, rng, text), cls))
        st = np.array(starts_in_run(len(x), n_frames - k, rng), dtype=np.int64)
        if st.size == 0:
            continue
        if channel == "rml":
            f = np.clip(np.cumsum(rng.normal(0.0, CFO_STD, len(x))), -CFO_MAX, CFO_MAX)
            x = x * np.exp(1j * 2 * np.pi * np.cumsum(f) / FS)
            xp = np.concatenate([np.zeros(NTAPS - 1, dtype=complex), x])
            # segment covering x[s-7 .. s+127], one row per frame
            seg = xp[st[:, None] + np.arange(FRAME + NTAPS - 1)[None, :]]
            H = np.stack([fd.at(st) for fd in faders], axis=1)           # (frames, paths)
            taps = (H * np.asarray(MAGS)[None, :]) @ _SINC                # (frames, taps)
            # y[n] = sum_k taps[k] x[n-k]
            y = np.zeros((len(st), FRAME), dtype=complex)
            for t in range(NTAPS):
                y += taps[:, t:t + 1] * seg[:, NTAPS - 1 - t: NTAPS - 1 - t + FRAME]
        else:
            y = x[st[:, None] + np.arange(FRAME)[None, :]] * gain
            y = y * np.exp(1j * rng.uniform(0, 2 * np.pi, (len(st), 1)))
        y = y + noise_amp * np.sqrt(0.5) * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
        out[k:k + len(st)] = y
        pos[k:k + len(st)] = st
        k += len(st)
    return out, pos


def generate(classes, frames_per_cell: int, source: str = "text", channel: str = "rml",
             seed: int = 0, labels=LABELS):
    """
    (X, y, z, start): X as (n, 2, 128) float32 at unit average power, y the
    class index in `classes` order, z the label, start the frame's first
    sample in its run (frames below ~350 hold filter ramp-up).
    """
    if source not in ("text", "random") or channel not in ("rml", "awgn"):
        raise ValueError(f"source {source!r}, channel {channel!r}")
    rng = np.random.default_rng([20160, seed])
    faders = [Fader(rng, los=(p == 0)) for p in range(len(DELAYS))]
    text = text_bits(max(TX_BITS.values())) if source == "text" else None
    Xs, ys, zs, ps = [], [], [], []
    for ci, cls in enumerate(classes):
        for label in labels:
            frames, pos = cell(cls, label, frames_per_cell, source, channel, faders, rng, text)
            Xs.append(np.stack([frames.real, frames.imag], axis=1).astype(np.float32))
            ys.append(np.full(frames_per_cell, ci, dtype=np.int64))
            zs.append(np.full(frames_per_cell, label, dtype=np.int16))
            ps.append(pos)
    X = np.concatenate(Xs)
    power = np.mean(X[:, 0] ** 2 + X[:, 1] ** 2, axis=1, keepdims=True)
    X = X / (np.sqrt(power)[:, None] + 1e-12)
    return X.astype(np.float32), np.concatenate(ys), np.concatenate(zs), np.concatenate(ps)


if __name__ == "__main__":
    import time

    t0 = time.time()
    X, y, z, st = generate(("BPSK", "QPSK", "QAM16", "QAM64"), 200)
    print(X.shape, X.dtype, f"{time.time() - t0:.1f} s", "mean power gain", round(mean_power_gain(), 3))
