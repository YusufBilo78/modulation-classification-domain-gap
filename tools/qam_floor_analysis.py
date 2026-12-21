"""
Every number QAM_FLOOR_2016.md quotes from the qam_floor_2016 Colab run.

    python tools/qam_floor_analysis.py RESULT_DIR [--json OUT.json]

RESULT_DIR holds, from the Drive results folder:
  qam_floor_rml2016_{text,random}_{rml,awgn}_f1000.npz
  qam_floor_rml2016_text_{rml,awgn}_f8000.npz
  train_backbone_rml2016_f{250,500}_c4_colab.npz
The 1000-frame model trained on the file itself is read from the repository
(train_backbone_rml2016_f1000_c4_colab_s14.npz).

QAM pair error = QAM16 and QAM64 frames called the other QAM, as a share of
all QAM frames, at labels >= 10 unless stated. "In domain" is a replica model
on its own replica's test frames; "on the file" is the same model on all
80,000 BPSK/QPSK/QAM16/QAM64 frames of RML2016.10a, none of which it saw.
A model trained on the file is scored on its own test split (15% per cell).

--json writes the small summary (convergence, the pooled and per-seed
confusions at every label, in domain and on the file) that the write-up's
tables come from, so they can be checked without the per-frame npz files.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLASSES = ("BPSK", "QPSK", "QAM16", "QAM64")
HIGH = 10
RAMP = 350          # samples of RRC ramp-up at the start of every replica run
POS_BINS = [0, 350, 700, 2000, 10000, 20000, 30000, 40000]
BATCH = 256         # not stored in the npz files; the default of qam_floor.py and train_backbone.py
REPLICA = [("text", "rml", 1000), ("random", "rml", 1000), ("text", "awgn", 1000),
           ("random", "awgn", 1000), ("text", "rml", 8000), ("text", "awgn", 8000)]


def pair_error(C):
    """C: (..., 4, 4) confusion. Share of QAM frames called the other QAM."""
    q = C[..., 2:, 2:]
    return (q[..., 0, 1] + q[..., 1, 0]) / C[..., 2:, :].sum((-1, -2))


def recall(C):
    return C.diagonal(axis1=-2, axis2=-1) / C.sum(-1)


def high(C, labels, lo=HIGH):
    return C[..., np.asarray(labels) >= lo, :, :].sum(-3)


def fmt_seeds(v, scale=100, d=1):
    return " ".join(f"{scale * x:.{d}f}" for x in v)


def describe(tag, C, labels, out):
    """C: (seeds, labels, 4, 4)."""
    H = high(C, labels)                       # (seeds, 4, 4)
    P = H.sum(0)
    pe = pair_error(H)
    acc = np.trace(P) / P.sum()
    print(f"   {tag:9s} >= {HIGH} dB: recall " + " ".join(f"{c} {100 * r:5.1f}" for c, r in zip(CLASSES, recall(P)))
          + f" | accuracy {100 * acc:5.2f} | QAM pair {100 * pair_error(P):5.2f}%"
          f" (seeds {fmt_seeds(pe)}; mean {100 * pe.mean():.2f} sd {100 * pe.std(ddof=1):.2f})"
          f" | {int(P.sum()):,} decisions, {int(P[2:].sum()):,} QAM")
    allacc = np.trace(C.sum((0, 1))) / C.sum()
    print(f"   {'':9s} all labels: accuracy {100 * allacc:5.2f}")
    out.update({"recall_high": recall(P).tolist(), "accuracy_high": float(acc),
                "pair_error_high": float(pair_error(P)), "pair_error_high_by_seed": pe.tolist(),
                "accuracy_all": float(allacc), "decisions_high": int(P.sum()),
                "confusion_high": P.tolist()})


def per_seed(C, labels):
    return pair_error(high(np.asarray(C), labels))


def comparisons(S) -> None:
    """The derived numbers the write-up quotes: effects, ratios, correlations."""
    R, F = S["replica"], S["file_trained"]
    lab = R["text_rml_f1000"]["labels"]
    pe = {k: per_seed(v["confusions_by_snr"], lab) for k, v in R.items()}
    pf = {k: per_seed(v["real_confusions_by_snr"], lab) for k, v in R.items()}
    print("\n3. Comparisons")

    print("\n == 2 x 2 at 1000 per cell, in domain (5 seeds per configuration; normal approximation)")
    cells = {(a, b): pe[f"{a}_{b}_f1000"] for a in ("text", "random") for b in ("rml", "awgn")}
    sd = np.sqrt(np.mean([v.var(ddof=1) for v in cells.values()]))
    se_main = sd * np.sqrt(1 / 10 + 1 / 10)            # two arms of 10 models each
    se_int = sd * np.sqrt(4 / 5)                         # difference of two differences of 5-model means
    m = {k: v.mean() for k, v in cells.items()}
    ch = (m["text", "rml"] + m["random", "rml"] - m["text", "awgn"] - m["random", "awgn"]) / 2
    pl = (m["text", "rml"] + m["text", "awgn"] - m["random", "rml"] - m["random", "awgn"]) / 2
    it = (m["text", "rml"] - m["random", "rml"]) - (m["text", "awgn"] - m["random", "awgn"])
    print(f"   pooled within-configuration seed sd {100 * sd:.2f} points "
          f"(binomial part at 1,500 QAM decisions per seed: {100 * np.sqrt(0.105 * 0.895 / 1500):.2f})")
    for name, v in (("channel, rml - awgn", ch), ("payload, text - random", pl)):
        print(f"   {name}: {100 * v:+.2f} points, SE {100 * se_main:.2f}, 95% CI "
              f"{100 * (v - 1.96 * se_main):+.2f}..{100 * (v + 1.96 * se_main):+.2f}; "
              f"detectable at 80% power: {100 * 2.80 * se_main:.2f}")
    print(f"   interaction: {100 * it:+.2f} points, SE {100 * se_int:.2f}")

    print("\n == 1000 -> 8000 frames per cell (text payload; the 8000 runs are seeds 0-2 only)")
    for ch_ in ("rml", "awgn"):
        a, b = f"text_{ch_}_f1000", f"text_{ch_}_f8000"
        for tag, d, C in (("in domain", pe, "confusions_by_snr"), ("on file", pf, "real_confusions_by_snr")):
            all5 = pair_error(high(np.asarray(R[a][C]), lab).sum(0))
            s03 = pair_error(high(np.asarray(R[a][C])[:3], lab).sum(0))
            big = pair_error(high(np.asarray(R[b][C]), lab).sum(0))
            print(f"   text/{ch_:4s} {tag:9s}: f1000 all seeds {100 * all5:5.2f}, seeds 0-2 {100 * s03:5.2f} -> "
                  f"f8000 {100 * big:4.2f}; ratio {all5 / big:.1f}x, seed-matched {s03 / big:.1f}x")
    for k in ("text_rml_f1000", "random_rml_f1000"):
        C = np.asarray(R[k]["real_confusions_by_snr"])
        print(f"   {k} on file without seed 4: seeds 0-3 pooled {100 * pair_error(high(C[:4], lab).sum(0)):.2f}%")
    best_file = per_seed(F["f1000"]["confusions_by_snr"], F["f1000"]["labels"])
    f8 = np.concatenate([pf["text_rml_f8000"], pf["text_awgn_f8000"]])
    print(f"   on file at 8000 per cell, all six models: {fmt_seeds(f8)}; best of the "
          f"{len(best_file)} file-trained seeds {100 * best_file.min():.2f}")

    for k in ("text_rml_f8000", "text_awgn_f8000"):
        H = high(np.asarray(R[k]["real_confusions_by_snr"]), lab)
        print(f"   {k} on file, recall per seed above {HIGH} dB: " + "; ".join(
            " ".join(f"{c} {100 * r:.1f}" for c, r in zip(CLASSES[:2], recall(h)[:2])) for h in H))

    print("\n == the file-trained learning curve (factor per doubling of frames)")
    fl = {f: pair_error(high(np.asarray(F[f'f{f}']['confusions_by_snr']), F[f'f{f}']['labels']).sum(0))
          for f in (250, 500, 1000)}
    print(f"   250 -> 500: {fl[500] / fl[250]:.2f}; 500 -> 1000: {fl[1000] / fl[500]:.2f}")
    for ch_ in ("rml", "awgn"):
        a = pair_error(high(np.asarray(R[f"text_{ch_}_f1000"]["confusions_by_snr"]), lab).sum(0))
        b = pair_error(high(np.asarray(R[f"text_{ch_}_f8000"]["confusions_by_snr"]), lab).sum(0))
        print(f"   replica text/{ch_} 1000 -> 8000: {(b / a) ** (1 / 3):.2f} per doubling")

    print("\n == file-trained, 1000 per cell: best epoch against QAM pair error, 14 seeds")
    be = np.asarray(F["f1000"]["best_epochs"], float)
    r = np.corrcoef(be, best_file)[0, 1]
    rng = np.random.default_rng(0)
    null = np.array([np.corrcoef(rng.permutation(be), best_file)[0, 1] for _ in range(100000)])
    print(f"   r = {r:+.2f}; permutation p (100,000, one-sided, r this low) {np.mean(null <= r):.3f}, "
          f"two-sided {np.mean(np.abs(null) >= abs(r)):.3f}")
    bes = np.concatenate([R[k]["best_epochs"] for k in R if k.endswith("f1000")]).astype(float)
    pes = np.concatenate([pe[k] for k in R if k.endswith("f1000")])
    print(f"   the same on the 20 replica models at 1000 per cell (in domain): r = {np.corrcoef(bes, pes)[0, 1]:+.2f}")

    print("\n == accuracy by label on the file: 8000-per-cell replica models against the file-trained model")
    fC = np.asarray(F["f1000"]["confusions_by_snr"]).sum(0)
    rows = {"file-trained f1000 (own test)": fC}
    for k in ("text_rml_f8000", "text_awgn_f8000"):
        rows[k + " (on file)"] = np.asarray(R[k]["real_confusions_by_snr"]).sum(0)
    print("   label " + " ".join(f"{L:5d}" for L in lab))
    for name, C in rows.items():
        print(f"   {name}\n         " + " ".join(f"{100 * np.trace(c) / c.sum():5.1f}" for c in C))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    D = pathlib.Path(a.result_dir)
    summary = {"classes": list(CLASSES), "high_snr_threshold": HIGH, "replica": {}, "file_trained": {}}

    print("1. Replica models: convergence, in domain, on the file")
    for source, channel, f in REPLICA:
        name = f"qam_floor_rml2016_{source}_{channel}_f{f}"
        z = np.load(D / f"{name}.npz", allow_pickle=False)
        labels = z["snrs"].tolist()
        assert tuple(z["class_names"]) == CLASSES
        be, ceil, pat = z["best_epochs"], int(z["epochs"]), int(z["patience"])
        conv = be + pat <= ceil
        print(f"\n == {source}/{channel}, {f} frames per cell, {len(be)} seeds: best epochs "
              f"{' '.join(str(int(b)) for b in be)} under {ceil}, patience {pat}, "
              f"{'all converged' if conv.all() else 'NOT ALL CONVERGED'}")
        s = {"seeds": len(be), "best_epochs": be.tolist(), "ceiling": ceil, "patience": pat,
             "converged": bool(conv.all()), "labels": labels,
             "confusions_by_snr": z["confusions_by_snr"].tolist(),
             "real_confusions_by_snr": z["real_confusions_by_snr"].tolist(),
             "in_domain": {}, "on_file": {}}
        describe("in domain", z["confusions_by_snr"], labels, s["in_domain"])
        describe("on file", z["real_confusions_by_snr"], labels, s["on_file"])
        for tag, key in (("in domain", "confusions_by_snr"), ("on file", "real_confusions_by_snr")):
            C = z[key].sum(0)
            pe = [pair_error(C[k]) for k in range(len(labels))]
            print(f"   {tag:9s} QAM pair by label: " + " ".join(
                f"{L}:{100 * p:.1f}" for L, p in zip(labels, pe) if L >= -4))
        # QPSK on the file: where it goes
        R = high(z["real_confusions_by_snr"], labels).sum(0)
        print(f"   on file, QPSK frames >= {HIGH} dB called: " + " ".join(
            f"{c} {100 * v:.1f}" for c, v in zip(CLASSES, R[1] / R[1].sum())))
        # ramp-up frames, in domain
        ramp_err = ramp_n = rest_err = rest_n = 0
        for k in range(len(be)):
            y, p_, lab, st = (z[f"seed{k}_test_{x}"] for x in ("y", "pred", "label", "start"))
            hi = lab >= HIGH
            r = st < RAMP
            ramp_err += int(((y != p_) & hi & r).sum()); ramp_n += int((hi & r).sum())
            rest_err += int(((y != p_) & hi & ~r).sum()); rest_n += int((hi & ~r).sum())
        print(f"   in domain >= {HIGH} dB, all classes, any error: frames starting in the ramp-up (start < {RAMP}) "
              f"{ramp_n:,}, error {100 * ramp_err / max(ramp_n, 1):.1f}%; the rest {rest_n:,}, "
              f"error {100 * rest_err / rest_n:.2f}%")
        s["ramp"] = {"frames": ramp_n, "errors": ramp_err, "rest_frames": rest_n, "rest_errors": rest_err}
        # the same for the QAM pair error only
        q = {"ramp_n": 0, "ramp_e": 0, "rest_n": 0, "rest_e": 0}
        rest_seed = []
        for k in range(len(be)):
            y, p_, lab, st = (z[f"seed{k}_test_{x}"] for x in ("y", "pred", "label", "start"))
            m = (lab >= HIGH) & (y >= 2)
            e = m & (p_ == 5 - y)                   # QAM16 <-> QAM64 (indices 2 and 3)
            r = st < RAMP
            q["ramp_n"] += int((m & r).sum()); q["ramp_e"] += int((e & r).sum())
            q["rest_n"] += int((m & ~r).sum()); q["rest_e"] += int((e & ~r).sum())
            rest_seed.append((e & ~r).sum() / (m & ~r).sum())
        tot_e = q["ramp_e"] + q["rest_e"]
        print(f"   in domain >= {HIGH} dB, QAM pair: ramp-up frames {q['ramp_n']:,} of {q['ramp_n'] + q['rest_n']:,} "
              f"({100 * q['ramp_n'] / (q['ramp_n'] + q['rest_n']):.2f}%) carry {q['ramp_e']} of {tot_e} pair errors "
              f"({100 * q['ramp_e'] / tot_e:.1f}%); without them {100 * q['rest_e'] / q['rest_n']:.2f}% "
              f"(seeds {fmt_seeds(rest_seed, d=2)})")
        s["ramp_qam_pair"] = q
        # QAM pair error by where the frame starts in its run
        row = []
        for b0, b1 in zip(POS_BINS[:-1], POS_BINS[1:]):
            e = n = 0
            for k in range(len(be)):
                y, p_, lab, st = (z[f"seed{k}_test_{x}"] for x in ("y", "pred", "label", "start"))
                m = (lab >= HIGH) & (y >= 2) & (st >= b0) & (st < b1)
                e += int((m & (p_ == 5 - y)).sum()); n += int(m.sum())
            row.append(f"{b0}-{b1}: {100 * e / max(n, 1):.1f} ({n})")
        print("   in domain QAM pair by start in run (samples): " + "  ".join(row))
        # where the pair errors go
        for tag, key in (("in domain", "confusions_by_snr"), ("on file", "real_confusions_by_snr")):
            H = high(z[key], labels).sum(0)
            print(f"   {tag:9s} >= {HIGH} dB: QAM16 called QAM64 {100 * H[2, 3] / H[2].sum():.1f}%, "
                  f"QAM64 called QAM16 {100 * H[3, 2] / H[3].sum():.1f}%; "
                  f"{100 * H[2, 3] / (H[2, 3] + H[3, 2]):.0f}% of pair errors go QAM16 -> QAM64")
        # gradient updates to the best checkpoint
        spe = -(-int(f * 0.7) * 80 // BATCH)
        print(f"   gradient updates to the best checkpoint: {' '.join(f'{b * spe / 1000:.1f}k' for b in be)} "
              f"({spe} per epoch at batch {BATCH}); patience window {pat * spe / 1000:.1f}k")
        summary["replica"][f"{source}_{channel}_f{f}"] = s

    print("\n2. Models trained on the file (scored on their own test split)")
    files = [(250, D / "train_backbone_rml2016_f250_c4_colab.npz"),
             (500, D / "train_backbone_rml2016_f500_c4_colab.npz"),
             (1000, ROOT / "train_backbone_rml2016_f1000_c4_colab_s14.npz")]
    for f, p in files:
        z = np.load(p, allow_pickle=False)
        labels = z["snrs"].tolist()
        be, ceil, pat = z["best_epochs"], int(z["epochs"]), int(z["patience"])
        print(f"\n == {f} frames per cell, {len(be)} seeds: best epochs {' '.join(str(int(b)) for b in be)}"
              f" under {ceil}, patience {pat}, {'all converged' if (be + pat <= ceil).all() else 'NOT ALL CONVERGED'}")
        s = {"seeds": len(be), "best_epochs": be.tolist(), "ceiling": ceil, "patience": pat,
             "confusions_by_snr": z["confusions_by_snr"].tolist(), "labels": labels}
        describe("own test", z["confusions_by_snr"], labels, s)
        if len(be) > 5:
            pe5 = pair_error(high(z["confusions_by_snr"][:5], labels).sum(0))
            print(f"   first five seeds only: QAM pair {100 * pe5:.2f}%")
            s["pair_error_high_first5"] = float(pe5)
        H = high(z["confusions_by_snr"], labels).sum(0)
        print(f"   own test  >= {HIGH} dB: QAM16 called QAM64 {100 * H[2, 3] / H[2].sum():.1f}%, "
              f"QAM64 called QAM16 {100 * H[3, 2] / H[3].sum():.1f}%; "
              f"{100 * H[2, 3] / (H[2, 3] + H[3, 2]):.0f}% of pair errors go QAM16 -> QAM64")
        C = z["confusions_by_snr"].sum(0)
        print("   QAM pair by label: " + " ".join(
            f"{L}:{100 * pair_error(C[k]):.1f}" for k, L in enumerate(labels) if L >= -4))
        summary["file_trained"][f"f{f}"] = s

    comparisons(summary)

    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(summary, indent=1))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
