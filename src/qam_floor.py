"""
qam_floor.py -- where does the four-class QAM floor on RML2016.10a come from?

Above 10 dB the four-class box (BPSK/QPSK/QAM16/QAM64, 128 samples) keeps
losing 12-13% of QAM16 and 8% of QAM64, flat with SNR from +2 dB up
(train_backbone_rml2016_f1000_c4_colab_s14.npz, SNR_2016.md). Cropping the
frame moves the floor (FRAME_LEN results), so the symbol count matters; but an
ideal coherent receiver would almost never confuse 16QAM and 64QAM at 16
symbols, so frame length alone does not explain it. Candidates:

  channel   the dynamic channel model: two strong paths 0.9 sample apart
            (inter-symbol interference no receiver is told about), Rician
            fading, carrier walk
  payload   the text payload: the same text in every run, with a repeating
            256-bit mask, so the symbols are not independent and uniform
  data      about 700 training frames per class and label
  generator anything else in how the file was made, which a replica built
            from the published code would not reproduce

rml2016_replica.py rebuilds the generator with `source` (text | random) and
`channel` (rml | awgn) as switches. This script trains the backbone on one
replica configuration under exactly train_backbone.py's protocol for the
four-class table (70/15/15 split per (class, label), patience 20, ceiling
100, batch 256), with a fresh replica per seed (fresh fading trajectory and
masks), and scores each model twice:

  in domain   on its own replica's test frames, with each frame's position in
              its run kept, so errors on ramp-up frames can be told apart
  on the file every BPSK/QPSK/QAM16/QAM64 frame of RML2016.10a (80,000). A
              replica that is faithful should score on the file about what it
              scores on itself, and about what a model trained on the file
              scores (QAM16 86.7%, QAM64 91.9% above 10 dB)

Reading, fixed before the run (QAM pair error = QAM16 and QAM64 frames called
the other QAM, above 10 dB, as a share of QAM frames):
  - replica text/rml reproduces the file's QAM pair error (within 3 points)
    and transfers to the file: the published generator explains the floor,
    and the switches say which part of it does
  - random/awgn still shows the floor: it is the 16-symbol frame and the
    backbone, not the generator
  - the floor falls with 8x the frames: data, not information
  - the replica does not reproduce the file: something in the file is not in
    the published code (as with the constellation scaling, NOISE_2016.md 4)

    cd src && python qam_floor.py --source text --channel rml --frames-per-cell 1000 \\
        --seeds 5 --real-path /content/drive/MyDrive/RadioML/RML2016.10a_dict.pkl --out-dir ...

Writes qam_floor_rml2016_<source>_<channel>_f<N>.npz, resumable per seed,
with the same keys as train_backbone.py's files plus the per-frame test
records and the confusions on the real file.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch

import cnn
import rml2016_replica as rep
import train_backbone as tb

CLASSES = ("BPSK", "QPSK", "QAM16", "QAM64")
HIGH = tb.HIGH_SNR


def confusion_by_label(y, pred, z, labels, n):
    by = np.zeros((len(labels), n, n), dtype=np.int64)
    for k, s in enumerate(labels):
        at = z == s
        np.add.at(by[k], (y[at], pred[at]), 1)
    return by


def summary_line(by, labels, tag):
    hi = by[np.asarray(labels) >= HIGH].sum(0)
    rec = hi.diagonal() / hi.sum(1)
    q = hi[2:, 2:]
    pair = (q[0, 1] + q[1, 0]) / hi[2:].sum()
    return (f"  {tag:9s} >= {HIGH}: " + "  ".join(f"{c} {100 * r:5.1f}" for c, r in zip(CLASSES, rec))
            + f"   QAM pair error {100 * pair:4.1f}%")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=("text", "random"), default="text")
    p.add_argument("--channel", choices=("rml", "awgn"), default="rml")
    p.add_argument("--frames-per-cell", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--real-path", default=None, help="RML2016.10a pickle, for the test on the file")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    args.arch = "ICRNNA"

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"qam_floor_rml2016_{args.source}_{args.channel}_f{args.frames_per_cell}"
    path = out_dir / f"{stem}.npz"
    labels = list(rep.LABELS)
    n, S = len(CLASSES), args.seeds

    Xr = yr = zr = None
    if args.real_path:
        Xr, yr, zr, names = tb.load_dataset("rml2016", 1000, args.real_path, classes=",".join(CLASSES))
        assert tuple(names) == CLASSES, names
        assert sorted(np.unique(zr).tolist()) == labels
        print(f"the file: {len(yr):,} frames of {', '.join(CLASSES)}")

    res = {"overall": np.full(S, np.nan), "high": np.full(S, np.nan), "best_epochs": np.full(S, np.nan),
           "stopped_early": np.zeros(S, dtype=bool),
           "confusions_by_snr": np.zeros((S, len(labels), n, n), dtype=np.int64),
           "real_confusions_by_snr": np.zeros((S, len(labels), n, n), dtype=np.int64)}
    per_frame = {}
    if path.is_file():
        old = dict(np.load(path, allow_pickle=False))
        if old["overall"].shape == (S,):
            for k in res:
                res[k] = old[k]
            per_frame = {k: v for k, v in old.items() if k.startswith("seed")}
            print(f"resuming: {int(np.count_nonzero(~np.isnan(res['overall'])))}/{S} seeds done")
        else:
            raise SystemExit(f"{path} was written with a different seed count; move it aside")

    def save():
        np.savez(path, **res, **per_frame, snrs=np.array(labels), class_names=np.array(CLASSES),
                 source=args.source, channel=args.channel, frames_per_cell=args.frames_per_cell,
                 epochs=args.epochs, patience=args.patience, high_snr_threshold=HIGH,
                 power_gain=rep.mean_power_gain(), payload_standin=rep.STANDIN.name)

    for seed in range(S):
        if not np.isnan(res["overall"][seed]):
            continue
        print(f"{'=' * 66}\n {stem}  seed {seed}\n{'=' * 66}")
        t0 = time.time()
        X, y, z, start = rep.generate(CLASSES, args.frames_per_cell, args.source, args.channel, seed=seed)
        print(f"  replica: {len(y):,} frames in {time.time() - t0:.0f} s")
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr, va, te = cnn.split(X, y, z, test_fraction=0.15, val_fraction=0.15, seed=seed)
        print(f"  {len(tr):,} train / {len(va):,} val / {len(te):,} test")
        model = tb.build("ICRNNA", n, X.shape[-1])
        model = cnn.train_model(model, X[tr], y[tr], X[va], y[va], epochs=args.epochs,
                                batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                                grad_clip=5.0)
        pred = cnn.predict(model, X[te])
        res["confusions_by_snr"][seed] = confusion_by_label(y[te], pred, z[te], labels, n)
        res["overall"][seed] = float((pred == y[te]).mean())
        hi = z[te] >= HIGH
        res["high"][seed] = float((pred[hi] == y[te][hi]).mean())
        res["best_epochs"][seed] = model.best_epoch
        res["stopped_early"][seed] = bool(getattr(model, "stopped_early", False))
        per_frame[f"seed{seed}_test_y"] = y[te].astype(np.int8)
        per_frame[f"seed{seed}_test_pred"] = pred.astype(np.int8)
        per_frame[f"seed{seed}_test_label"] = z[te]
        per_frame[f"seed{seed}_test_start"] = start[te]
        print(summary_line(res["confusions_by_snr"][seed], labels, "replica"))
        if Xr is not None:
            pr = cnn.predict(model, Xr)
            res["real_confusions_by_snr"][seed] = confusion_by_label(yr, pr, zr, labels, n)
            per_frame[f"seed{seed}_real_pred"] = pr.astype(np.int8)
            print(summary_line(res["real_confusions_by_snr"][seed], labels, "the file"))
        conv = model.best_epoch + args.patience <= args.epochs
        print(f"  best epoch {model.best_epoch} of {args.epochs}"
              + ("" if conv else "  ** NOT CONVERGED: best_epoch + patience > ceiling **")
              + f"   ({(time.time() - t0) / 60:.1f} min)")
        save()
        torch.save(model.state_dict(), out_dir / f"{stem}_seed{seed}.pt")
        del model, X, y, z, start
        torch.cuda.empty_cache()

    done = ~np.isnan(res["overall"])
    print(f"\n{stem}: {int(done.sum())}/{S} seeds")
    pooled = res["confusions_by_snr"][done].sum(0)
    print(summary_line(pooled, labels, "replica"))
    if Xr is not None:
        print(summary_line(res["real_confusions_by_snr"][done].sum(0), labels, "the file"))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
