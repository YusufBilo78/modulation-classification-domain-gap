"""
Measured SNR of the replica's frames against the file's, per class and label.

    python tools/replica_snr.py

Uses the repository's own estimator (tools/measure_rml2016_snr.snr_db: in-band
power over the out-of-band noise floor) on 400 replica frames per (class,
label), text payload, frames starting after the ~350-sample RRC ramp-up, for
the rml channel at seeds 0 and 4 and the awgn channel at seed 0. The file's
values are rml2016_measured_snr.json. No training, no data file.

The point (QAM_FLOOR_2016.md, section 5): the file's QAM SNR stops rising at
about 20 dB from label +4 up, and PSK's from +10; the replica's keeps rising
about 2 dB per dB of label to 42-58 dB at +18. So the 18-22 dB ceiling is in
the file, not in the method.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import rml2016_replica as rep  # noqa: E402
from measure_rml2016_snr import snr_db  # noqa: E402

CLASSES = ("BPSK", "QPSK", "QAM16", "QAM64")
LABELS = list(range(-12, 20, 2))
RAMP = 350


def main() -> None:
    meas = json.loads((ROOT / "rml2016_measured_snr.json").read_text())["measured_snr_db"]
    res = {}
    for channel, seed in (("rml", 0), ("rml", 4), ("awgn", 0)):
        X, y, z, st = rep.generate(CLASSES, 400, "text", channel, seed=seed, labels=LABELS)
        x = X[:, 0] + 1j * X[:, 1]
        keep = st >= RAMP
        res[channel, seed] = {c: {L: snr_db(x[(y == i) & (z == L) & keep]) for L in LABELS}
                              for i, c in enumerate(CLASSES)}
    print("measured SNR, dB: the file, then the replica (rml seed 0, rml seed 4, awgn seed 0)")
    print("label | " + " | ".join(f"{c:^23s}" for c in CLASSES))
    print("      | " + " | ".join(f"{'file':>5} {'rml0':>5} {'rml4':>5} {'awgn':>5}" for _ in CLASSES))
    for L in LABELS:
        row = [f"{meas[c].get(str(L), np.nan):5.1f} {res['rml', 0][c][L]:5.1f} {res['rml', 4][c][L]:5.1f} "
               f"{res['awgn', 0][c][L]:5.1f}" for c in CLASSES]
        print(f"{L:5d} | " + " | ".join(row))
    print("\nQAM over PSK (mean of BPSK and QPSK), labels -6..+2:")
    for src in ("file", ("rml", 0), ("rml", 4), ("awgn", 0)):
        get = (lambda c, L: meas[c][str(L)]) if src == "file" else (lambda c, L, s=src: res[s][c][L])
        off = {c: np.mean([get(c, L) - 0.5 * (get("BPSK", L) + get("QPSK", L)) for L in range(-6, 4, 2)])
               for c in ("QAM16", "QAM64")}
        print(f"   {str(src):12s} QAM16 {off['QAM16']:+.1f}  QAM64 {off['QAM64']:+.1f}")


if __name__ == "__main__":
    main()
