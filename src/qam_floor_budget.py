"""
qam_floor_budget.py -- frames or gradient updates? Experiment (b) of
QAM_FLOOR_2016.md.

On the numpy replica of the 2016 generator (text payload, AWGN channel), the
four-class QAM pair error above 10 dB is about 10% when each (class, label)
cell has 1000 frames (700 training), and 1.26% when it has 8000 (5,600). But
the protocol counts patience, the learning-rate plateau and the ceiling in
epochs, and an epoch is 219 updates at 1000 per cell against 1,750 at 8000.
So the 8000-frame runs also had 8x the updates: for text/awgn seeds 0-2 their
best checkpoints were at 24,500-52,500 updates and their runs ended at
59,500-87,500; the 1000-frame runs' best checkpoints were at 4,161-6,132 and
their runs ended at 8,541-10,512. And the checkpoint was chosen on overall
validation accuracy, which barely sees the QAM pair: 15 of the 20 labels are
below 10 dB, and the whole 10-point floor is about 150 of 12,000 validation
frames.

What this script changes
------------------------
The protocol's "epoch" becomes a *decision*: every `--eval-every` updates the
validation set is read, and every `--reads-per-decision` reads the schedule
decides -- the learning-rate plateau (ReduceLROnPlateau on validation
accuracy, factor 0.2, `--plateau` decisions), the stopping rule (`--patience`
decisions without a gain in validation accuracy) and the ceiling
(`--ceiling` decisions). Everything else is qam_floor.py's protocol: the same
replica per seed, the same 70/15/15 split per (class, label), the same initial
weights (torch seed = replica seed, set after the replica is generated), batch
256, AdamW at 1e-3 with weight decay 1e-4, gradient clipping at 5, mixed
precision. With one read per decision and a decision every epoch it *is*
cnn.train_model, update for update.

The runner (Colab task `qam_budget_2016`) trains four arms, text/awgn, seeds
0-2, all with ceiling 100, patience 20 and plateau 6 decisions:

  arm  frames    read every   reads per   decision every    stops early
       per cell  (updates)    decision    (updates)
  A    1000       219          1           219 (1 epoch)     yes   qam_floor's f1000 protocol
  B    1000       219          8          1752 (8 epochs)    no    f8000's schedule in updates,
                                                                   run to 175,200 updates
  C    8000       219          1           219 (1/8 epoch)   yes   f1000's schedule in updates
  D    8000      1750          1          1750 (1 epoch)     yes   qam_floor's f8000 protocol

A and B share their frames, split and initial weights and differ only in the
update scale of the schedule; so do C and D. A and C share the schedule and
differ in the frames (training and validation alike); so do B and D. B runs to
its ceiling, and C usually reaches its own (21,900 updates): that is the
treatment there, not a convergence failure.

Nothing in training looks ahead: the plateau, the stopping rule and both
checkpoint rules only see reads already made. So a run cut at U updates is
exactly the run a ceiling of U would have made, and the analysis can give
every arm the same window as the arm it is compared with.

Two checkpoints from every run, both chosen on validation only:

  old  the best validation accuracy over all labels, among decision reads,
       frozen once it has not improved for `patience` decisions -- the
       original protocol's output. A and D should reproduce qam_floor.py's
       text/awgn predictions frame for frame on the GPU type that made them;
       the check runs when that run's file is in --out-dir.
  hi   the read with the most correct validation decisions at labels >= 10,
       all four classes; ties go to more correct over all labels, then to the
       earlier read. (Not the QAM pair error itself: a read that sends QAM
       frames to QPSK lowers it, and on a smoke run it picked exactly such a
       read.)

Every read logs the validation confusions at every label, the test
confusions at labels >= 10, the learning rate and the mean training loss since
the previous read. The test confusions are never read by training, by the
schedule or by either rule; they are there so the error can be plotted
against updates and the matched windows below scored without retraining.
A best-over-reads *test* number is selection on the test set and must not be
quoted.

Reading, fixed before the run
-----------------------------
E = test QAM pair error above 10 dB (QAM16 and QAM64 frames called the other
QAM, as a share of QAM frames), pooled over seeds 0-2, in domain, at the `hi`
rule applied over:

  E_A  A's whole run
  E_D  D's whole run
  E_B  B's decision reads (one every 1,752 updates, D's density) up to the
       number of updates D's run of the same seed made
  E_C  C's reads up to the number of updates A's run of the same seed made

For these seeds qam_floor gave 10.4% at 1000 per cell and 1.26% at 8000 (old
rule). gap = E_A - E_D. If gap < 3 points there is no gap to apportion and
nothing below is read. Otherwise u = (E_A - E_B) / gap and
f = (E_A - E_C) / gap:

  - u >= 2/3 and f <= 1/3: the updates. Given the 8000-frame run's updates,
    1000 frames close at least two thirds of the gap; given the 1000-frame
    run's updates, 8000 frames close at most a third.
  - f >= 2/3 and u <= 1/3: the frames, the same way round.
  - both >= 2/3: either one closes most of the gap.
  - both <= 1/3: neither alone; it takes the frames and the updates together.
  - anything else: both contribute; quote u and f.

The verdict is called resolved only if each seed, scored alone, gives the same
one. E_A at `old` minus E_A at `hi`, if at least 3 points, says part of the
1000-frame floor was the checkpoint rule; under 3 it is not shown either way.
Any checkpoint that sends more than 0.5% of the QAM frames above 10 dB to BPSK
or QPSK is flagged, and its E is then quoted next to its any-class QAM error.

A high E_C cannot separate "the frames do not help" from "8000 frames need
more updates than A's run had", so it is read only as "f is small under that
budget". Reported but not read: B over all its reads and to its own stop
(D's stopping rule applied to B), C over its whole run, every arm at `old`.

    cd src && python qam_floor_budget.py --arm A --source text --channel awgn \\
        --frames-per-cell 1000 --seeds 3 --eval-every epoch:1000 --ceiling 100 \\
        --patience 20 --plateau 6 --real-path .../RML2016.10a_dict.pkl --out-dir ...

Writes qam_budget_rml2016_<source>_<channel>_f<N>_u<E>[_k<K>]_c<C>_p<P>[_pl<Q>][_full].npz,
resumable per seed, and two checkpoints per seed (<stem>_seed<k>_{old,hi}.pt).
tools/qam_budget_analysis.py reads the four files.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import pathlib
import sys
import time

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn.functional as F

import cnn
import rml2016_replica as rep
import train_backbone as tb

CLASSES = ("BPSK", "QPSK", "QAM16", "QAM64")
HIGH = tb.HIGH_SNR
TEST, VAL = 0.15, 0.15
TEST_BATCH = 512      # cnn.predict's batch size, so a logged read equals cnn.predict on those weights
CHECKPOINTS = ("old", "hi")


def updates_per_epoch(frames_per_cell: int, batch_size: int) -> int:
    """Updates in one epoch of an N-per-cell run, with cnn.split's own arithmetic."""
    n_train = int(frames_per_cell * (1 - TEST - VAL))
    return math.ceil(len(CLASSES) * len(rep.LABELS) * n_train / batch_size)


def parse_eval_every(raw: str, batch_size: int) -> int:
    if raw.startswith("epoch:"):
        return updates_per_epoch(int(raw.split(":", 1)[1]), batch_size)
    return int(raw)


def pair_counts(conf: np.ndarray, labels) -> tuple[int, int]:
    """(QAM16<->QAM64 errors, QAM frames) above HIGH, from a (L, n, n) confusion."""
    hi = conf[np.asarray(labels) >= HIGH].sum(0)
    return int(hi[2, 3] + hi[3, 2]), int(hi[2:].sum())


def high_correct(conf: np.ndarray, labels) -> int:
    """Correct decisions above HIGH, all classes, from a (L, n, n) confusion."""
    return int(np.trace(conf[np.asarray(labels) >= HIGH].sum(0)))


def by_label(y, pred, lab_idx, n_labels, n):
    """(L, n, n) confusion counts on the GPU; lab_idx is each frame's label index."""
    flat = (lab_idx * n + y) * n + pred
    return torch.bincount(flat, minlength=n_labels * n * n).reshape(n_labels, n, n)


def by_label_np(y, pred, z, labels, n):
    """(L, n, n) confusion counts per label, numpy (qam_floor.confusion_by_label)."""
    by = np.zeros((len(labels), n, n), dtype=np.int64)
    for k, s in enumerate(labels):
        at = z == s
        np.add.at(by[k], (y[at], pred[at]), 1)
    return by


@torch.no_grad()
def predict_t(model, X_t, batch_size, use_amp):
    """Argmax predictions for a GPU tensor, batch by batch, as cnn.evaluate_accuracy does."""
    model.eval()
    out = []
    for i in range(0, len(X_t), batch_size):
        with torch.amp.autocast("cuda", enabled=use_amp):
            out.append(model(X_t[i:i + batch_size]).argmax(1))
    return torch.cat(out)


def clone_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def train(model, Xtr, ytr, val, test_hi, *, eval_every, reads_per_decision, ceiling, patience,
          plateau, early_stop, batch_size, lr, grad_clip, labels, log_every):
    """
    cnn.train_model's early-stopping branch with its epoch replaced by a
    decision: the same optimiser, scaler, clipping, batches (one
    torch.randperm per pass over the training set, last batch short) and
    plateau schedule, and validation read at the training batch size as
    cnn.train_model does. With eval_every = one epoch, one read per decision
    and early stopping on, `old` is exactly what cnn.train_model returns.

    `val` and `test_hi` are (X, y, label index) numpy triples; `test_hi`
    holds only the test frames at labels >= HIGH.
    """
    dev = cnn.DEVICE
    model = model.to(dev)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.2, patience=plateau, min_lr=1e-6)

    n, L = len(CLASSES), len(labels)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(val[0]).to(dev), torch.from_numpy(val[1]).to(dev)
    lva_t = torch.from_numpy(val[2]).to(dev)
    Xte_t, yte_t = torch.from_numpy(test_hi[0]).to(dev), torch.from_numpy(test_hi[1]).to(dev)
    lte_t = torch.from_numpy(test_hi[2]).to(dev)

    n_params = sum(p.numel() for p in model.parameters())
    per_epoch = math.ceil(len(Xtr) / batch_size)
    K = reads_per_decision
    print(f"  {n_params:,} parameters on {dev}; {per_epoch} updates per epoch; a read every {eval_every} "
          f"updates, a decision every {K} read(s) = {K * eval_every:,} updates "
          f"({K * eval_every / per_epoch:.3g} epochs); ceiling {ceiling} decisions = "
          f"{ceiling * K * eval_every:,} updates, patience {patience}, plateau {plateau}"
          + ("" if early_stop else "; runs to the ceiling"))

    traj = {k: [] for k in ("updates", "lr", "loss", "val_conf", "test_conf")}
    best_acc, old_state, old_read, stale, frozen, stop_read = -1.0, None, 0, 0, False, -1
    best_h, hi_state, hi_read = None, None, 0
    updates = reads = decisions = 0
    loss_sum, loss_n = 0.0, 0
    t0 = time.time()
    done = False
    while not done:
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb = Xtr_t[idx].to(dev, non_blocking=True)
            yb = ytr_t[idx].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(model(xb), yb)
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(idx)
            loss_n += len(idx)
            updates += 1
            if updates % eval_every:
                continue

            # ---- a read: validation decides, the test slice is only logged ----
            reads += 1
            pv = predict_t(model, Xva_t, batch_size, use_amp)
            correct = int((pv == yva_t).sum().item())
            acc = correct / len(yva_t)
            vconf = by_label(yva_t, pv, lva_t, L, n).cpu().numpy()
            pt = predict_t(model, Xte_t, TEST_BATCH, use_amp)
            tconf = by_label(yte_t, pt, lte_t, L, n).cpu().numpy()
            traj["updates"].append(updates)
            traj["lr"].append(opt.param_groups[0]["lr"])
            traj["loss"].append(loss_sum / max(loss_n, 1))
            traj["val_conf"].append(vconf.astype(np.int32))
            traj["test_conf"].append(tconf.astype(np.int32))
            loss_sum, loss_n = 0.0, 0

            h = (high_correct(vconf, labels), correct)
            if best_h is None or h > best_h:          # more correct above 10 dB, then overall; ties keep the earlier
                best_h, hi_read, hi_state = h, reads, clone_state(model)

            decision = reads % K == 0
            if decision:
                decisions += 1
                sched.step(acc)
                if not frozen:
                    if acc > best_acc:
                        best_acc, old_read, stale = acc, reads, 0
                        old_state = clone_state(model)
                    else:
                        stale += 1
                    if stale >= patience:
                        frozen, stop_read = True, reads

            q_err, q_n = pair_counts(vconf, labels)
            if reads == 1 or (decision and decisions % log_every == 0) or (frozen and stop_read == reads):
                print(f"  dec {decisions:>3}/{ceiling} read {reads:>4} upd {updates:>7,}  loss {traj['loss'][-1]:.4f}"
                      f"  val acc {acc:.4f}  >=10 dB {h[0] / max(1, np.asarray(vconf)[np.asarray(labels) >= HIGH].sum()):.4f}"
                      f"  QAM pair {100 * q_err / max(q_n, 1):5.2f}%  | old {best_acc:.4f} @{old_read}"
                      f"  hi @{hi_read}  lr {opt.param_groups[0]['lr']:.1e}  {(time.time() - t0) / 60:5.1f} min")
            if frozen and stop_read == reads:
                print(f"  old rule: no gain in validation accuracy for {patience} decisions; "
                      f"best {best_acc:.4f} at read {old_read}"
                      + ("" if early_stop else " (this arm keeps training to its ceiling)"))
            model.train()
            if (early_stop and frozen) or decisions >= ceiling:
                done = True
                break

    out = {k: np.asarray(v) for k, v in traj.items()}
    out.update(old_state=old_state, old_read=old_read, stop_read=stop_read, hi_state=hi_state,
               hi_read=hi_read, reads=reads, decisions=decisions, n_updates=updates,
               stopped_early=bool(early_stop and frozen), per_epoch=per_epoch)
    return out


def atomic_savez(path: pathlib.Path, **arrays) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def atomic_torch_save(obj, path: pathlib.Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="", help="label printed and stored (A, B, C, D)")
    p.add_argument("--source", choices=("text", "random"), default="text")
    p.add_argument("--channel", choices=("rml", "awgn"), default="awgn")
    p.add_argument("--frames-per-cell", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--eval-every", default="epoch:1000",
                   help="updates between validation reads, or epoch:N for one epoch of an N-per-cell run")
    p.add_argument("--reads-per-decision", type=int, default=1)
    p.add_argument("--ceiling", type=int, default=100, help="decisions")
    p.add_argument("--patience", type=int, default=20, help="decisions")
    p.add_argument("--plateau", type=int, default=None, help="decisions; default patience // 3")
    p.add_argument("--no-early-stop", action="store_true", help="run every seed to the ceiling")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--log-every", type=int, default=5, help="decisions between progress lines")
    p.add_argument("--real-path", default=None, help="RML2016.10a pickle, for the score on the file")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    eval_every = parse_eval_every(args.eval_every, args.batch_size)
    K = args.reads_per_decision
    default_plateau = max(1, args.patience // 3)
    plateau = default_plateau if args.plateau is None else args.plateau
    early = not args.no_early_stop

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (f"qam_budget_rml2016_{args.source}_{args.channel}_f{args.frames_per_cell}_u{eval_every}"
            + (f"_k{K}" if K != 1 else "") + f"_c{args.ceiling}_p{args.patience}"
            + ("" if plateau == default_plateau else f"_pl{plateau}") + ("" if early else "_full"))
    path = out_dir / f"{stem}.npz"
    labels = list(rep.LABELS)
    hi_mask_labels = np.asarray(labels) >= HIGH
    n, L, S = len(CLASSES), len(labels), args.seeds
    config = dict(source=args.source, channel=args.channel, frames_per_cell=args.frames_per_cell,
                  eval_every=eval_every, reads_per_decision=K, ceiling=args.ceiling,
                  patience=args.patience, plateau=plateau, early_stop=early,
                  batch_size=args.batch_size, lr=args.lr, grad_clip=args.grad_clip)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"arm {args.arm or '-'}: {stem}\n  gpu {gpu}")

    # The qam_floor run this one should reproduce, when it is the same protocol.
    prev_path = out_dir / f"qam_floor_rml2016_{args.source}_{args.channel}_f{args.frames_per_cell}.npz"
    reproduces = (early and K == 1 and eval_every == updates_per_epoch(args.frames_per_cell, args.batch_size)
                  and args.ceiling == 100 and args.patience == 20 and plateau == 6
                  and args.batch_size == 256 and args.lr == 1e-3 and args.grad_clip == 5.0)
    prev = None
    if reproduces and prev_path.is_file():
        prev = dict(np.load(prev_path, allow_pickle=False))
        print(f"  will check the old checkpoint against {prev_path.name}")
    elif reproduces:
        print(f"  {prev_path.name} not in --out-dir: no reproduction check")

    Xr = yr = zr = None
    if args.real_path:
        Xr, yr, zr, names = tb.load_dataset("rml2016", 1000, args.real_path, classes=",".join(CLASSES))
        assert tuple(names) == CLASSES, names
        assert sorted(np.unique(zr).tolist()) == labels
        print(f"  the file: {len(yr):,} frames of {', '.join(CLASSES)}")

    def nan():
        return np.full(S, np.nan)

    res = {"n_reads": np.zeros(S, dtype=np.int64), "n_decisions": np.zeros(S, dtype=np.int64),
           "n_updates": np.zeros(S, dtype=np.int64), "stop_read": np.full(S, -1, dtype=np.int64),
           "stopped_early": np.zeros(S, dtype=bool), "seconds": nan(),
           "repro_identical": nan(), "repro_real_identical": nan(), "repro_prev_best_epoch": nan(),
           "repro_ok": nan()}
    for ck in CHECKPOINTS:
        res.update({f"{ck}_read": np.zeros(S, dtype=np.int64), f"{ck}_updates": np.zeros(S, dtype=np.int64),
                    f"{ck}_val_acc": nan(), f"{ck}_val_high": nan(), f"{ck}_val_pair_err": nan(),
                    f"{ck}_test_overall": nan(), f"{ck}_test_high": nan(), f"{ck}_test_pair_err": nan(),
                    f"{ck}_log_mismatch": np.zeros(S, dtype=np.int64),
                    f"{ck}_confusions_by_snr": np.zeros((S, L, n, n), dtype=np.int64),
                    f"{ck}_real_confusions_by_snr": np.zeros((S, L, n, n), dtype=np.int64)})
    per_seed = {}
    if path.is_file():
        old = dict(np.load(path, allow_pickle=False))
        for k, v in config.items():
            if old[k].item() != v:
                raise SystemExit(f"{path} has {k}={old[k].item()!r}, this run {v!r}; move it aside")
        if old["n_reads"].shape != (S,):
            raise SystemExit(f"{path} was written with a different seed count; move it aside")
        for k in res:
            res[k] = old[k]
        per_seed = {k: v for k, v in old.items() if k.startswith("seed")}
        print(f"  resuming: {int(np.count_nonzero(~np.isnan(res['old_test_high'])))}/{S} seeds done")

    def save():
        atomic_savez(path, **res, **per_seed, **config, arm=args.arm, snrs=np.array(labels),
                     class_names=np.array(CLASSES), high_snr_threshold=HIGH, gpu=gpu,
                     updates_per_epoch=updates_per_epoch(args.frames_per_cell, args.batch_size),
                     power_gain=rep.mean_power_gain(), payload_standin=rep.STANDIN.name)

    lab_index = {s: i for i, s in enumerate(labels)}
    for seed in range(S):
        if not np.isnan(res["old_test_high"][seed]):
            continue
        print(f"{'=' * 72}\n arm {args.arm or '-'}  {stem}  seed {seed}\n{'=' * 72}")
        t0 = time.time()
        X, y, z, start = rep.generate(CLASSES, args.frames_per_cell, args.source, args.channel, seed=seed)
        print(f"  replica: {len(y):,} frames in {time.time() - t0:.0f} s")
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr, va, te = cnn.split(X, y, z, test_fraction=TEST, val_fraction=VAL, seed=seed)
        print(f"  {len(tr):,} train / {len(va):,} val / {len(te):,} test")
        assert math.ceil(len(tr) / args.batch_size) == updates_per_epoch(args.frames_per_cell, args.batch_size)
        li = np.array([lab_index[int(s)] for s in z], dtype=np.int64)
        te_hi = te[z[te] >= HIGH]
        model = tb.build("ICRNNA", n, X.shape[-1])
        out = train(model, X[tr], y[tr], (X[va], y[va], li[va]), (X[te_hi], y[te_hi], li[te_hi]),
                    eval_every=eval_every, reads_per_decision=K, ceiling=args.ceiling,
                    patience=args.patience, plateau=plateau, early_stop=early,
                    batch_size=args.batch_size, lr=args.lr, grad_clip=args.grad_clip,
                    labels=labels, log_every=args.log_every)

        res["n_reads"][seed], res["n_decisions"][seed] = out["reads"], out["decisions"]
        res["n_updates"][seed], res["stop_read"][seed] = out["n_updates"], out["stop_read"]
        res["stopped_early"][seed] = out["stopped_early"]
        for k in ("updates", "lr", "loss", "val_conf", "test_conf"):
            per_seed[f"seed{seed}_traj_{k}"] = out[k]
        per_seed[f"seed{seed}_test_y"] = y[te].astype(np.int8)
        per_seed[f"seed{seed}_test_label"] = z[te]
        per_seed[f"seed{seed}_test_start"] = start[te]
        per_seed[f"seed{seed}_test_sha1"] = np.array(hashlib.sha1(np.ascontiguousarray(X[te]).tobytes()).hexdigest())

        for ck in CHECKPOINTS:
            r = out[f"{ck}_read"]
            model.load_state_dict(out[f"{ck}_state"])
            pred = cnn.predict(model, X[te])
            conf = by_label_np(y[te], pred, z[te], labels, n)
            logged = out["test_conf"][r - 1]
            res[f"{ck}_log_mismatch"][seed] = int(np.abs(conf[hi_mask_labels] - logged[hi_mask_labels]).sum())
            res[f"{ck}_read"][seed], res[f"{ck}_updates"][seed] = r, out["updates"][r - 1]
            vconf = out["val_conf"][r - 1]
            res[f"{ck}_val_acc"][seed] = np.trace(vconf.sum(0)) / vconf.sum()
            res[f"{ck}_val_high"][seed] = high_correct(vconf, labels) / vconf[hi_mask_labels].sum()
            e, m = pair_counts(vconf, labels)
            res[f"{ck}_val_pair_err"][seed] = e / m
            res[f"{ck}_confusions_by_snr"][seed] = conf
            res[f"{ck}_test_overall"][seed] = float((pred == y[te]).mean())
            hm = z[te] >= HIGH
            res[f"{ck}_test_high"][seed] = float((pred[hm] == y[te][hm]).mean())
            e, m = pair_counts(conf, labels)
            res[f"{ck}_test_pair_err"][seed] = e / m
            hi_c = conf[hi_mask_labels].sum(0)
            leak = int(hi_c[2:, :2].sum())
            per_seed[f"seed{seed}_test_pred_{ck}"] = pred.astype(np.int8)
            line = (f"  {ck:>3}: read {r} ({out['updates'][r - 1]:,} updates)  val acc "
                    f"{res[f'{ck}_val_acc'][seed]:.4f}, >=10 dB {res[f'{ck}_val_high'][seed]:.4f}"
                    f"  | test QAM pair {100 * e / m:.2f}% ({e} of {m}), QAM->PSK {leak}, "
                    f">=10 dB {res[f'{ck}_test_high'][seed]:.4f}")
            if Xr is not None:
                pr = cnn.predict(model, Xr)
                rc = by_label_np(yr, pr, zr, labels, n)
                res[f"{ck}_real_confusions_by_snr"][seed] = rc
                per_seed[f"seed{seed}_real_pred_{ck}"] = pr.astype(np.int8)
                re_, rm = pair_counts(rc, labels)
                line += f"  | on the file {100 * re_ / rm:.2f}%"
            print(line)
            if res[f"{ck}_log_mismatch"][seed]:
                print(f"  ** {ck}: cnn.predict differs from the logged read by "
                      f"{res[f'{ck}_log_mismatch'][seed]} counts **")
            atomic_torch_save(out[f"{ck}_state"], out_dir / f"{stem}_seed{seed}_{ck}.pt")

        old_dec = out["old_read"] // K
        print(f"  old rule: best at decision {old_dec} of {args.ceiling}"
              + ("" if old_dec + args.patience <= args.ceiling else "  ** best + patience > ceiling **")
              + f"; hi rule: read {out['hi_read']} of {out['reads']}"
              + ("" if out["hi_read"] + args.patience * K <= out["reads"]
                 else "  (still improving within patience of the run's end)"))

        if prev is not None and f"seed{seed}_test_pred" in prev:
            same = (np.array_equal(prev[f"seed{seed}_test_y"], y[te].astype(np.int8))
                    and np.array_equal(prev[f"seed{seed}_test_label"], z[te])
                    and np.array_equal(prev[f"seed{seed}_test_start"], start[te]))
            if same:
                ident = float((prev[f"seed{seed}_test_pred"] == per_seed[f"seed{seed}_test_pred_old"]).mean())
                res["repro_identical"][seed] = ident
                res["repro_prev_best_epoch"][seed] = prev["best_epochs"][seed]
                ok = ident == 1.0 and int(prev["best_epochs"][seed]) == out["old_read"]
                txt = f"{100 * ident:.2f}% of test predictions"
                if Xr is not None and f"seed{seed}_real_pred" in prev:
                    ri = float((prev[f"seed{seed}_real_pred"] == per_seed[f"seed{seed}_real_pred_old"]).mean())
                    res["repro_real_identical"][seed] = ri
                    ok = ok and ri == 1.0
                    txt += f" and {100 * ri:.2f}% of the file's 80,000"
                res["repro_ok"][seed] = float(ok)
                print(f"  reproduction of {prev_path.name}: {txt} identical; best epoch then "
                      f"{int(prev['best_epochs'][seed])}, now read {out['old_read']} -> "
                      + ("REPRODUCED" if ok else "** NOT REPRODUCED ** (another GPU type, or the trainer differs)"))
            else:
                res["repro_ok"][seed] = 0.0
                print(f"  reproduction: ** the test frames differ from {prev_path.name} **")

        res["seconds"][seed] = time.time() - t0
        print(f"  seed {seed}: {res['seconds'][seed] / 60:.1f} min")
        save()
        del model, out, X, y, z, start
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    done = ~np.isnan(res["old_test_high"])
    print(f"\n{stem}: {int(done.sum())}/{S} seeds")
    for ck in CHECKPOINTS:
        e, m = pair_counts(res[f"{ck}_confusions_by_snr"][done].sum(0), labels)
        line = (f"  {ck:>3}: pooled test QAM pair error {100 * e / m:.2f}% ({e} of {m}); per seed "
                + " ".join(f"{100 * v:.1f}" for v in res[f"{ck}_test_pair_err"][done]))
        if Xr is not None:
            e, m = pair_counts(res[f"{ck}_real_confusions_by_snr"][done].sum(0), labels)
            line += f"; on the file {100 * e / m:.2f}%"
        print(line)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
