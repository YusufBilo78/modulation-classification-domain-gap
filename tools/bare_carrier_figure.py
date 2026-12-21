"""
Figure 41: out-of-fold AUC by label for the three readers of the bare-carrier
two-sample test (src/bare_carrier_test.py), bare frames against the positive
control. Reads only bare_carrier_test_rml2016.json.

    python tools/bare_carrier_figure.py [path/to/bare_carrier_test_rml2016.json]
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "bare_carrier_test_rml2016.json"
OUT = ROOT / "figures" / "41_bare_carrier_2016.png"

READERS = (("measures", "three measures + noise, logistic", "#257de0", "o"),
           ("features", "48 features, boosted trees", "#f47230", "s"),
           ("network", "backbone(2) on raw frames", "#00b894", "^"))
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

d = json.loads(SRC.read_text())
labels = d["labels"]
n = d["bare_per_label_per_class"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, dpi=150)
for ax, stratum, title in ((axes[0], "bare", "Bare frames (neither FM nor AM visible)"),
                           (axes[1], "positive", "Positive control (all frames)")):
    null_hi = max(d["readers"][r]["bare"].get("null_auc_p99", 0.5) for r, _, _, _ in READERS)
    ax.axhspan(1 - null_hi, null_hi, color="#e9e9e9", zorder=0,
               label=f"shuffled classes, 99th percentile ({null_hi:.3f})")
    ax.axhline(0.5, color=MUTED, lw=0.8, zorder=1)
    if stratum == "bare":
        ax.axhline(d["rule"]["separates_auc"], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1,
                   label="pre-registered 'separates' line, 0.55")
    for r, name, col, mk in READERS:
        b, c = d["readers"][r]["bare"]["auc"], d["readers"][r]["positive"]["auc"]
        y = [d["readers"][r][stratum]["auc_by_label"][str(s)] for s in labels]
        ax.plot(labels, y, color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.2, zorder=3,
                label=f"{name}: bare {b:.3f}, control {c:.3f}")
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xticks(labels)
    ax.set_xticklabels([f"{s}\n{n[str(s)]}" for s in labels], fontsize=8, color=MUTED)
    ax.set_xlim(labels[0] - 1, labels[-1] + 1)
    ax.set_ylim(0.44, 0.88)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)
axes[0].set_ylabel("out-of-fold AUC, WBFM against AM-DSB", color=TEXT, fontsize=9)
for ax in axes:
    ax.set_xlabel("SNR label (dB)  /  frames per class at that label", color=MUTED, fontsize=8)
h, l = axes[0].get_legend_handles_labels()
order = [2, 3, 4, 1, 0]
axes[0].legend([h[i] for i in order], [l[i] for i in order], loc="upper right", fontsize=7.5,
               frameon=False, labelcolor=TEXT, title="pooled AUC", title_fontsize=7.5)
fig.suptitle("Bare frames: AUC 0.54-0.60 for the three readers, against 0.76-0.79 on all frames",
             x=0.01, ha="left", fontsize=12, color=TEXT)
fig.text(0.01, 0.005, "RML2016.10a, labels 2-18, balanced per label (5,091 frames per class). "
         "Five folds, every frame scored by a reader that never saw it. Grey band: shuffled classes, pooled; "
         "at one label chance spreads about +/-0.045.",
         fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"wrote {OUT}")
