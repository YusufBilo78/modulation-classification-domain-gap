"""
Figure 42: the four-class QAM pair error on RML2016.10a against training frames
per cell, and by SNR label. Reads only qam_floor_rml2016_summary.json (written
by tools/qam_floor_analysis.py --json).

    python tools/qam_floor_figure.py [path/to/qam_floor_rml2016_summary.json]
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "qam_floor_rml2016_summary.json"
OUT = ROOT / "figures" / "42_qam_floor_2016.png"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"


def pair_error(C):
    C = np.asarray(C)
    q = C[..., 2:, 2:]
    return (q[..., 0, 1] + q[..., 1, 0]) / C[..., 2:, :].sum((-1, -2))


def high(C, labels, lo=10):
    return np.asarray(C)[..., np.asarray(labels) >= lo, :, :].sum(-3)


d = json.loads(SRC.read_text())
R, F = d["replica"], d["file_trained"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150, gridspec_kw={"width_ratios": [1, 1.15]})

# left: against frames per cell --------------------------------------------
def series(ax, xs, runs, key, color, ls, filled, label):
    ys, seeds = [], []
    for x, r in zip(xs, runs):
        C = np.asarray(r[key])
        H = high(C, r["labels"])
        ys.append(100 * pair_error(H.sum(0)))
        seeds.append(100 * pair_error(H))
        ax.scatter(np.full(len(H), x) * np.exp(np.linspace(-0.04, 0.04, len(H))), seeds[-1], s=10,
                   color=color, alpha=0.45, lw=0, zorder=2)
    ax.plot(xs, ys, color=color, lw=2, ls=ls, marker="o", ms=7,
            mfc=color if filled else "white", mec=color, mew=1.6, zorder=3, label=label)
    return ys


file_runs = [F["f250"], F["f500"], F["f1000"]]
series(a1, [250, 500, 1000], file_runs, "confusions_by_snr", BLUE, "-", True,
       "file-trained, own test split")
series(a1, [1000, 8000], [R["text_rml_f1000"], R["text_rml_f8000"]], "confusions_by_snr", ORANGE, "-", True,
       "replica, fading, own test split")
series(a1, [1000, 8000], [R["text_rml_f1000"], R["text_rml_f8000"]], "real_confusions_by_snr", ORANGE, (0, (4, 3)),
       False, "replica, fading, on the file")
series(a1, [1000, 8000], [R["text_awgn_f1000"], R["text_awgn_f8000"]], "confusions_by_snr", GREEN, "-", True,
       "replica, AWGN, own test split")
series(a1, [1000, 8000], [R["text_awgn_f1000"], R["text_awgn_f8000"]], "real_confusions_by_snr", GREEN, (0, (4, 3)),
       False, "replica, AWGN, on the file")
a1.axvline(1000, color=MUTED, lw=0.8, ls=":", zorder=1)
a1.text(1000 / 1.06, 46, "1000: all the file has", color=MUTED, fontsize=7.5, va="top", ha="right")
a1.set_xscale("log", base=2)
a1.set_xticks([250, 500, 1000, 2000, 4000, 8000])
a1.set_xticklabels(["250", "500", "1000", "2000", "4000", "8000"])
a1.set_xlim(200, 10000)
a1.set_ylim(0, 48)
a1.set_xlabel("frames per (class, label) cell, of which 70% train", color=MUTED, fontsize=8)
a1.set_ylabel("QAM16 / QAM64 pair error above 10 dB (%)", color=TEXT, fontsize=9)
a1.set_title("Against training frames: big dots pooled, small dots one seed each", loc="left", fontsize=10, color=TEXT)
a1.legend(loc="upper left", bbox_to_anchor=(0.45, 1.0), fontsize=7, frameon=False, labelcolor=TEXT)

# right: by label ------------------------------------------------------------
def by_label(ax, r, key, color, ls, filled, label):
    labels = np.asarray(r["labels"])
    C = np.asarray(r[key]).sum(0)
    keep = labels >= -4
    ax.plot(labels[keep], 100 * pair_error(C[keep]), color=color, lw=2, ls=ls, marker="o", ms=5,
            mfc=color if filled else "white", mec=color, mew=1.3, label=label)


by_label(a2, F["f1000"], "confusions_by_snr", BLUE, "-", True, "trained on the file, 1000 per cell (14 seeds)")
by_label(a2, R["text_rml_f1000"], "confusions_by_snr", ORANGE, "-", True, "replica, 1000 per cell, own test split")
by_label(a2, R["text_rml_f8000"], "confusions_by_snr", ORANGE, "-", False, "replica, 8000 per cell, own test split")
by_label(a2, R["text_rml_f8000"], "real_confusions_by_snr", ORANGE, (0, (4, 3)), False,
         "replica, 8000 per cell, scored on the file")
a2.axvspan(9, 19, color="#f2f2f2", zorder=0)
a2.set_xticks(range(-4, 19, 2))
a2.set_xlim(-5, 19)
a2.set_ylim(0, 32)
a2.set_xlabel("SNR label (dB); shaded: the labels pooled on the left", color=MUTED, fontsize=8)
a2.set_title("By label: the replica's fading channel, text payload", loc="left", fontsize=10, color=TEXT)
a2.legend(loc="upper right", fontsize=7, frameon=False, labelcolor=TEXT)

for ax in (a1, a2):
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)

fig.suptitle("The QAM floor falls with training frames: 9.5% on the file at 1000 per cell, 1.3-1.4% on the replica at 8000",
             x=0.01, ha="left", fontsize=11.5, color=TEXT)
fig.text(0.01, 0.005, "RML2016.10a, BPSK/QPSK/QAM16/QAM64, 128 samples, backbone ICRNNA, text payload. QAM decisions "
         "behind each pooled point above 10 dB: file-trained 1,900 / 3,750 / 21,000;\nreplica 1000 per cell 7,500 on its own "
         "test split and 50,000 on the file; replica 8000 per cell 36,000 and 30,000. 70% of each cell trains. More frames also "
         "mean more gradient updates per epoch: the two are not yet separated.", fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.05, 1, 0.94))
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"wrote {OUT}")
