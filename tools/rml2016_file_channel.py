"""
The RML2016.10a file's own fading channel, rebuilt from GNU Radio 3.7.10's
source, against the replica's channels (src/rml2016_replica.py).

    python tools/rml2016_file_channel.py [SUMMARY_JSON]

SUMMARY_JSON defaults to qam_floor_rml2016_summary.json in the repository root
(written by tools/qam_floor_analysis.py); it supplies each replica seed's QAM
pair error on the file. No training, no data file: only the generator's code.

What is rebuilt, and from where (GNU Radio 3.7.10 sources):
  - dynamic_channel_model passes its noise_seed, 0x1337 in
    generate_RML2016.10a.py, to selective_fading_model, which seeds fader j
    with 0x1337 + j (selective_fading_model_impl.cc:61).
  - flat_fader_impl draws theta, theta_los, then psi[i], phi[i] interleaved
    for i = 0..N from boost::uniform_real(-pi, pi) over boost::mt19937(seed);
    Boost >= 1.47 maps a 32-bit draw r to r / 2**32 * 2pi - pi. The 8192-entry
    cosine table (FASTSINCOS == 2) is emulated; the angle walk (steps of
    about 1e-9 rad) is left out.
  - selective_fading_model_impl.cc:98 spreads each path over 8 taps with
    `interpmag = d_sintable.sinc(2*M_PI*dist)`, sinc(x) = sin(x)/x on a
    1024-entry table: np.sinc(2(k - d)), not the np.sinc(k - d) the replica
    uses. GNU Radio changed it to sinc(M_PI*dist) only by 3.7.12.
Assumption not yet checked against the pickle: that the frames in the file
were made with this trajectory. The check is to compare the in-band tilt of
the file's frames above 10 dB with the one printed here.

Prints:
  1. the tap kernels and what they do across the signal band
  2. the channel over one QAM run, file and replica seeds 0-4
  3. the distance from the file's channel states to each replica seed's, the
     seeds' QAM pair error on the file, and the rank correlation between them
  4. how far 60 replica seeds sit from the file's channel
"""

from __future__ import annotations

import json
import pathlib
import sys
from itertools import permutations

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import rml2016_replica as rep  # noqa: E402

FS, NT = rep.FS, rep.NTAPS
DEL = np.float32(rep.DELAYS)
MAGS = np.array(rep.MAGS)
QAM_RUN = 40000                     # samples in one QAM16/QAM64/QPSK run (5,000 symbols x 8)


# ---------------------------------------------------------------- GNU Radio 3.7.10
class Table:
    """gr::sincostable: cos and sin by truncating lookup into an n-entry table."""

    def __init__(self, n):
        self.n = n
        self.c = np.cos(2 * np.pi * np.arange(n) / n).astype(np.float32)
        self.scale = np.float32(n / (2 * np.pi))

    def _idx(self, x):
        return np.trunc(np.float32(x) * self.scale).astype(np.int64)

    def cos(self, x):
        return self.c[np.mod(self._idx(x) + self.n, self.n)]

    def sin(self, x):
        return self.c[np.mod(self._idx(x) + self.n - self.n // 4, self.n)]


T8, T1 = Table(8 * 1024), Table(1024)


def gr37_kernel() -> np.ndarray:
    """(paths, taps): sinc(2*pi*(k - d)) as sin(x)/x on the 1024-entry table."""
    k = np.zeros((len(DEL), NT))
    for j, d in enumerate(DEL):
        for kk in range(NT):
            x = np.float32(2 * np.pi * np.float32(kk - d))
            k[j, kk] = 1.0 if x == 0 else float(T1.sin(x)) / float(x)
    return k


class GRFader:
    """flat_fader_impl with boost::mt19937(seed), as the file's generator ran it."""

    def __init__(self, seed: int, los: bool, n_sin: int = rep.N_SIN, k_rice: float = rep.K_RICE):
        bg = np.random.MT19937(0)
        bg._legacy_seeding(seed)                       # init_genrand(seed), as boost::mt19937(seed)
        u = bg.random_raw(2 + 2 * (n_sin + 1)).astype(np.float64) / 2.0 ** 32 * (2 * np.pi) - np.pi
        self.theta, self.theta_los = u[0], np.float32(u[1])
        self.psi, self.phi = np.float32(u[2::2]), np.float32(u[3::2])
        self.n, self.k, self.los = n_sin, k_rice, los

    def at(self, m):
        m = np.asarray(m, np.float64)
        s = np.sqrt(2.0 / self.n)
        h = np.zeros(m.shape, complex)
        for n in range(1, self.n):
            a = np.float32((2 * np.pi * n - np.pi + self.theta) / (4 * self.n))
            h = h + s * T8.cos(2 * np.pi * rep.FD_TS * m * float(T8.cos(a)) + self.psi[n + 1]) \
                  + 1j * s * T8.cos(2 * np.pi * rep.FD_TS * m * float(T8.sin(a)) + self.phi[n + 1])
        if self.los:
            arg = 2 * np.pi * rep.FD_TS * m * float(T8.cos(self.theta_los)) + self.psi[0]
            h = h / np.sqrt(self.k + 1) + (T8.cos(arg) + 1j * T8.sin(arg)) * np.sqrt(self.k / (self.k + 1))
        return h


def file_faders():
    return [GRFader(0x1337 + j, los=(j == 0)) for j in range(len(DEL))]


def replica_faders(seed):
    rng = np.random.default_rng([20160, seed])            # as rml2016_replica.generate draws them
    return [rep.Fader(rng, los=(p == 0)) for p in range(len(DEL))]


GRK, REPK = gr37_kernel(), rep._SINC


# ---------------------------------------------------------------- band metrics
F = np.linspace(-0.0844, 0.0844, 41)                      # the RRC band at 8 sps, roll-off 0.35
_af = np.abs(F) * rep.SPS
W = np.where(_af <= (1 - rep.BETA) / 2, 1.0,
             0.5 * (1 + np.cos(np.pi / rep.BETA * (_af - (1 - rep.BETA) / 2))))
W = np.where(_af > (1 + rep.BETA) / 2, 0.0, W)
E = np.exp(-2j * np.pi * F[:, None] * np.arange(NT)[None])
SUB = W > 0.3


def taps(faders, kern, t):
    h = np.stack([f.at(t) for f in faders], 1)            # (n, paths)
    return (h * MAGS[None]) @ kern                         # (n, taps)


def metrics(h):
    """Per channel state: power gain over the band, SIR (power of a flat complex
    gain against the rest), deepest in-band null, delay spread, and the
    band-normalised response."""
    hf = h @ E.T
    g = (W * np.abs(hf) ** 2).sum(1) / W.sum()
    c = (W * hf).sum(1) / W.sum()
    sir = -10 * np.log10(1 - np.abs(c) ** 2 / g)
    null = 10 * np.log10((np.abs(hf[:, _af <= (1 - rep.BETA) / 2]) ** 2).min(1) / g)
    p = np.abs(h) ** 2
    tau = (p * np.arange(NT)).sum(1) / p.sum(1)
    spread = np.sqrt((p * (np.arange(NT) - tau[:, None]) ** 2).sum(1) / p.sum(1))
    return dict(gain=g, sir=sir, null=null, spread=spread, phase=np.angle(c), hn=hf / np.sqrt(g)[:, None])


def frame_states(faders, kern, rng, nruns=40):
    """The channel at every frame start of `nruns` QAM runs, carrier walk included."""
    out = []
    for _ in range(nruns):
        st = np.array(rep.starts_in_run(QAM_RUN, 10 ** 6, rng))
        f = np.clip(np.cumsum(rng.normal(0, 0.01, QAM_RUN)), -500, 500)
        ph = (2 * np.pi * np.cumsum(f) / FS)[st]
        out.append(metrics(taps(faders, kern, st))["hn"] * np.exp(1j * ph)[:, None])
    return np.concatenate(out)


def shape(hn):
    """Remove each state's flat phase: what is left is the dispersion."""
    c = (hn[:, SUB] * W[SUB]).sum(1)
    return hn * np.exp(-1j * np.angle(c))[:, None]


def nn_distance(a, b):
    """For every state in a, the RMS distance to the nearest state in b over the band."""
    a, b = a[:, SUB], b[:, SUB]
    return np.concatenate([np.sqrt((np.abs(a[i:i + 256, None] - b[None]) ** 2).mean(-1)).min(1)
                           for i in range(0, len(a), 256)])


def pct(v, q=(5, 50, 95)):
    return " ".join(f"{x:6.2f}" for x in np.percentile(v, q))


def spearman(a, b):
    return np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]


def main() -> None:
    summary = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "qam_floor_rml2016_summary.json"
    S = json.loads(summary.read_text())["replica"]

    print("1. Tap kernels (rows: path delays 0, 0.9, 1.7 samples)")
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    print(" replica np.sinc(k - d):\n", REPK, "\n GNU Radio 3.7.10 sinc(2 pi (k - d)):\n", GRK)
    pg = [2.0 * 7 / 8 / 5 + 4 / 5, 2.0 * 7 / 8, 2.0 * 7 / 8]
    for name, K in (("replica", REPK), ("GR 3.7.10", GRK)):
        for j in (1, 2):
            hk = K[j] @ E.T
            ph = np.unwrap(np.angle(hk / np.exp(-2j * np.pi * F * DEL[j])))
            print(f"   {name:9s} path {j}: |H| over the band {np.abs(hk).min():.3f}..{np.abs(hk).max():.3f}, "
                  f"phase against a pure delay {np.degrees(ph.min()):+5.1f}..{np.degrees(ph.max()):+5.1f} deg")
        print(f"   {name:9s} mean power gain {sum(g * a ** 2 * (K[p] ** 2).sum() for p, (g, a) in enumerate(zip(pg, MAGS))):.3f}")

    print("\n2. The channel over one QAM run (states every 20 samples, carrier walk left out)")
    print("   SIR dB, null dB, power gain and delay spread (samples): 5th / 50th / 95th percentile")
    t = np.arange(0, QAM_RUN, 20)
    rows = [("file (GR 3.7.10, 0x1337)", file_faders(), GRK),
            ("file faders, replica kernel", file_faders(), REPK)]
    rows += [(f"replica seed {s}", replica_faders(s), REPK) for s in range(5)]
    for name, fd, K in rows:
        m = metrics(taps(fd, K, t))
        print(f"   {name:28s} SIR {pct(m['sir'])} | null {pct(m['null'])} | gain {pct(m['gain'])} | "
              f"spread {pct(m['spread'])}")

    print("\n3. Distance from the file's channel states to each seed's, against the seed's QAM pair error on the file")
    print("   (40 QAM runs each, carrier walk included; median nearest-neighbour RMS distance over the band)")
    hfile = frame_states(file_faders(), GRK, np.random.default_rng(7))
    d_shape, d_full = [], []
    for s in range(60):
        hs = frame_states(replica_faders(s), REPK, np.random.default_rng(100 + s))
        d_shape.append(np.median(nn_distance(shape(hfile), shape(hs))))
        d_full.append(np.median(np.min([nn_distance(hfile, hs * 1j ** r) for r in range(4)], 0)))
    d_shape, d_full = np.array(d_shape), np.array(d_full)
    err = []
    for s in range(5):
        e = [S[f"{p}_rml_f1000"]["on_file"]["pair_error_high_by_seed"][s] for p in ("text", "random")]
        err.append(100 * np.mean(e))
        print(f"   seed {s}: shape distance {d_shape[s]:.3f}, with phase (mod 90 deg) {d_full[s]:.3f}; "
              f"QAM pair error on the file, mean of text and random payload, {err[-1]:.1f}%")
    for name, d in (("shape", d_shape[:5]), ("with phase", d_full[:5])):
        rho = spearman(d, err)
        null = [spearman(np.array(p), err) for p in permutations(d)]
        print(f"   Spearman, {name} distance against file error, seeds 0-4: {rho:.2f}; "
              f"exact one-sided p {np.mean(np.array(null) >= rho - 1e-12):.3f} (120 orderings)")

    print("\n4. 60 replica seeds (0-59)")
    print(f"   shape distance, 10th / 50th / 90th percentile: {' '.join(f'{x:.3f}' for x in np.percentile(d_shape, [10, 50, 90]))}")
    for s in (3, 4):
        print(f"   share at least as far from the file as seed {s}: {np.mean(d_shape >= d_shape[s]):.2f}")


if __name__ == "__main__":
    main()
