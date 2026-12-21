"""
bare_carrier_test.py -- can anything tell a bare WBFM carrier from a bare AM-DSB one?

WBFM_2016.md found that above 10 dB the WBFM frames all three models call AM-DSB
are the frames that show no FM. On frames with neither FM nor AM visible ("bare
carriers"), WBFM and AM-DSB are AUC 0.46-0.52 apart on the three measures that
script used. If that holds for every reader, the pair has a 28.0% floor that
belongs to the file, not to the models. Three hand-made measures are weak
evidence for "every reader", so this script asks stronger ones.

The test is a classifier two-sample test (Lopez-Paz & Oquab, ICLR 2017): train a
reader to tell the two samples apart and score it on folds it never saw. If its
out-of-fold AUC stays at 0.5, the samples are indistinguishable to that reader.

The stratum
-----------
Every WBFM and AM-DSB frame in the file is measured exactly as wbfm_silence.py
measures it (same function, same 99th-percentile thresholds per label). A frame
with neither FM nor AM beyond its own noise is bare. Labels from +2 up only:
below that the thresholds are so high that nearly every frame reads as bare, so
"bare" means nothing there (WBFM_2016.md).

**Balanced per label.** AM-DSB's bare share falls with SNR (87% at label 10,
63% at 18) while WBFM's stays at 52-55%. Pooled as they come, the label -- and
anything that tracks it, such as the noise level -- would tell the classes
apart without saying anything about the signal. So at each label the same
number of bare frames is drawn from each class (all of the smaller class).

Readers (all fixed before the run)
----------------------------------
  measures        the three measures and the noise level, logistic regression
  features        those four plus a 32-bin log spectrum, instantaneous
                  frequency and envelope statistics, normalised cumulants and
                  the carrier's share of the power; gradient-boosted trees.
                  The noise level stands in for the SNR label (it tracks it
                  closely), so the label is not added: in a smoke test the
                  trees never split on it
  network         model_zoo.backbone(2) on the raw frames, early stopping on a
                  validation split carved from the training folds

Five folds, stratified by class and label. Every frame is scored once, by a
reader that never saw it.

Controls
--------
  positive  the same readers on all WBFM against all AM-DSB frames, the same
            number per label as the bare stratum. A reader that cannot separate
            these at this sample size has no power, and its null on the bare
            frames means nothing.
  null      the class labels shuffled within each label: 100 permutations for
            measures, 20 for features, one full run for the network. Gives
            the AUC a reader reaches on noise alone.

Pre-registered reading
----------------------
A reader **separates** the bare frames when its out-of-fold AUC is at least
0.55, the frame-bootstrap 95% interval excludes 0.5, and (where permutations
exist) fewer than 1% of permutations reach it. A reader **has power** when its
positive-control AUC is at least 0.60.

  - No reader with power separates the bare frames: the 28.0% floor is a
    property of the file, as far as these readers can tell.
  - Some reader separates them: its out-of-fold posteriors are turned into the
    best decision under the real bare counts at each label >= 10 (prior odds
    = bare WBFM / bare AM-DSB), and the pair floor that decision leaves is
    reported against the trivial one. If it is within 1 point of the trivial
    floor, the difference is real but worthless; if not, part of the floor
    belongs to the models, and the reader says how much.

Note after the run (2026-12-21). Two things in this rule were not as stated
above. (1) With 20 permutations the smallest attainable p is 1/21 = 0.048, so
the features reader could never meet "fewer than 1% of permutations"; read on
AUC and interval it separates. (2) The network has no permutations; the code
below requires its AUC to exceed its one shuffled run by 0.02, a clause that
was not written here beforehand. WBFM_2016.md reports both.

Every reader's AUC is reported by label too, because a difference at labels
2-8 (where faint modulation can sit just under the threshold) is a different
finding from one at 10-18.

    cd src && python bare_carrier_test.py --data-path /content/drive/MyDrive/RadioML/RML2016.10a_dict.pkl \\
        --out-dir /content/drive/MyDrive/amc-results

Writes, to --out-dir:
  bare_carrier_test_rml2016.json         every number above, and the verdict
  bare_carrier_test_rml2016_scores.npz   out-of-fold scores for every reader,
                                         stratum and frame
  bare_carrier_test_rml2016_partial.npz  network folds done so far (resume)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.stdout.reconfigure(line_buffering=True)

import numpy as np

import train_backbone as tb
import wbfm_silence as ws

STEM = "bare_carrier_test_rml2016"
LOW = 2                 # lowest label at which the measures can see modulation
HIGH = 10
FOLDS = 5
SEPARATES_AUC = 0.55
POWER_AUC = 0.60
PERM_P = 0.01
N_BOOT = 1000


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------

def features(X: np.ndarray, m: dict) -> tuple[np.ndarray, list[str]]:
    """X (n, 2, L) at unit average power -> (n, k) features and their names."""
    x = X[:, 0].astype(np.float64) + 1j * X[:, 1].astype(np.float64)
    n, L = x.shape
    cols, names = [], []

    def add(v, name):
        cols.append(np.asarray(v, dtype=np.float64).reshape(n, -1))
        names.extend([name] if cols[-1].shape[1] == 1 else [f"{name}{i}" for i in range(cols[-1].shape[1])])

    add(np.log(m["fm_ratio"]), "log_fm_ratio")
    add(np.log(m["am_ratio"]), "log_am_ratio")
    add(np.abs(m["offset"]), "abs_offset")
    add(np.log(m["noise"]), "log_noise")

    spec = np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2 / L
    bins = 32
    add(np.log10(spec.reshape(n, bins, L // bins).sum(2) + 1e-12), "spec")
    add(np.exp(np.log(spec + 1e-12).mean(1)) / (spec.mean(1) + 1e-12), "spec_flatness")

    phase = np.unwrap(np.angle(x), axis=1)
    f = np.diff(phase, axis=1)
    fc = f - f.mean(1, keepdims=True)
    add(fc.std(1), "if_std")
    add((fc ** 3).mean(1) / (fc.std(1) ** 3 + 1e-12), "if_skew")
    add((fc ** 4).mean(1) / (fc.std(1) ** 4 + 1e-12), "if_kurt")

    env = np.abs(x)
    env = env / env.mean(1, keepdims=True)
    ec = env - 1.0
    add(ec.std(1), "env_std")
    add((ec ** 3).mean(1) / (ec.std(1) ** 3 + 1e-12), "env_skew")
    add((ec ** 4).mean(1) / (ec.std(1) ** 4 + 1e-12), "env_kurt")

    # normalised cumulants (frames are at unit average power, so M21 = 1)
    M20 = (x ** 2).mean(1)
    M21 = (np.abs(x) ** 2).mean(1)
    M40 = (x ** 4).mean(1)
    M41 = (x ** 3 * np.conj(x)).mean(1)
    M42 = (np.abs(x) ** 4).mean(1)
    add(np.abs(M20), "abs_C20")
    add(np.abs(M40 - 3 * M20 ** 2), "abs_C40")
    add(np.abs(M41 - 3 * M20 * M21), "abs_C41")
    add((M42 - np.abs(M20) ** 2 - 2 * M21 ** 2).real, "C42")

    # how much of the power is a steady carrier: |mean|^2 after removing the
    # frame's own mean frequency
    k = np.arange(L)
    derot = x * np.exp(-1j * 2 * np.pi * m["offset"][:, None] * k[None, :])
    add(np.abs(derot.mean(1)) ** 2 / (M21 + 1e-12), "carrier_share")
    return np.hstack(cols), names


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def auc(score: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney AUC of `score` for the positive class, ties counted half."""
    return ws.auc(score[pos], score[~pos])


def boot_ci(score: np.ndarray, pos: np.ndarray, rng) -> list[float]:
    """95% interval of the AUC, resampling frames within each class."""
    ip, ineg = np.flatnonzero(pos), np.flatnonzero(~pos)
    vals = np.empty(N_BOOT)
    for b in range(N_BOOT):
        a = score[rng.choice(ip, len(ip))]
        c = score[rng.choice(ineg, len(ineg))]
        vals[b] = ws.auc(a, c)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def folds_of(cls: np.ndarray, lvl: np.ndarray, seed: int = 0) -> np.ndarray:
    """Fold id per row, stratified by (class, label)."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(cls), dtype=np.int64)
    for key in np.unique(cls * 1000 + lvl):
        idx = np.flatnonzero(cls * 1000 + lvl == key)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % FOLDS
    return fold


# --------------------------------------------------------------------------
# readers
# --------------------------------------------------------------------------

def sk_reader(kind: str):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, early_stopping=False,
                                          random_state=0)


def oof_sklearn(F: np.ndarray, cls: np.ndarray, fold: np.ndarray, kind: str) -> np.ndarray:
    out = np.empty(len(cls))
    for k in range(FOLDS):
        tr, te = fold != k, fold == k
        model = sk_reader(kind).fit(F[tr], cls[tr])
        out[te] = model.predict_proba(F[te])[:, 1]
    return out


def oof_network(X: np.ndarray, cls: np.ndarray, lvl: np.ndarray, fold: np.ndarray, tag: str,
                partial: dict, partial_path: pathlib.Path, args) -> tuple[np.ndarray, list[dict]]:
    """Out-of-fold P(WBFM) from backbone(2); each fold checkpointed to `partial`."""
    import torch
    import torch.nn.functional as F

    import cnn
    import model_zoo

    out = np.empty(len(cls))
    info = []
    for k in range(FOLDS):
        key = f"{tag}|{k}"
        if key + "|score" in partial:
            if len(partial[key + "|score"]) != int((fold == k).sum()):
                raise SystemExit(f"{partial_path} holds {tag} fold {k} for a different stratum; "
                                 "move it aside to start over")
            out[fold == k] = partial[key + "|score"]
            info.append(json.loads(str(partial[key + "|info"])))
            print(f"    {tag} fold {k}: done earlier (best epoch {info[-1]['best_epoch']})")
            continue
        tr_all, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        # validation from the training folds only, stratified by (class, label)
        rng = np.random.default_rng(100 + k)
        va_mask = np.zeros(len(tr_all), dtype=bool)
        for key2 in np.unique(cls[tr_all] * 1000 + lvl[tr_all]):
            idx = np.flatnonzero(cls[tr_all] * 1000 + lvl[tr_all] == key2)
            rng.shuffle(idx)
            va_mask[idx[: max(1, int(round(0.15 * len(idx))))]] = True
        tr, va = tr_all[~va_mask], tr_all[va_mask]

        torch.manual_seed(1000 + k)
        np.random.seed(1000 + k)
        t0 = time.time()
        model = model_zoo.backbone(2)
        model = cnn.train_model(model, X[tr], cls[tr].astype(np.int64), X[va], cls[va].astype(np.int64),
                                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                                patience=args.patience, grad_clip=5.0)
        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(te), 512):
                xb = torch.from_numpy(X[te[i:i + 512]]).to(cnn.DEVICE)
                probs.append(F.softmax(model(xb).float(), dim=1)[:, 1].cpu().numpy())
        out[te] = np.concatenate(probs)
        meta = {"best_epoch": int(model.best_epoch), "ceiling": int(model.epoch_ceiling),
                "patience": int(args.patience), "best_val": float(model.best_val),
                "converged": bool(model.best_epoch + args.patience <= model.epoch_ceiling),
                "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                "seconds": round(time.time() - t0, 1)}
        info.append(meta)
        partial[key + "|score"] = out[te]
        partial[key + "|info"] = np.array(json.dumps(meta))
        np.savez(partial_path, **partial)
        print(f"    {tag} fold {k}: best epoch {meta['best_epoch']} of {meta['ceiling']}, "
              f"val acc {meta['best_val']:.3f}, {meta['seconds']:.0f} s"
              + ("" if meta["converged"] else "  ** NOT CONVERGED: best_epoch + patience > ceiling **"))
    return out, info


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def balanced_draw(group_a: np.ndarray, group_b: np.ndarray, lvl: np.ndarray, labels, rng):
    """Equal numbers from a and b (index arrays) at every label; all of the smaller one."""
    pick_a, pick_b, per_label = [], [], {}
    for s in labels:
        a = group_a[lvl[group_a] == s]
        b = group_b[lvl[group_b] == s]
        n = min(len(a), len(b))
        pick_a.append(rng.choice(a, n, replace=False))
        pick_b.append(rng.choice(b, n, replace=False))
        per_label[str(s)] = int(n)
    return np.concatenate(pick_a), np.concatenate(pick_b), per_label


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", default=None, help="the RML2016.10a pickle")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--frames-per-cell", type=int, default=1000)
    p.add_argument("--readers", default="measures,features,network")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--perms-measures", type=int, default=100)
    p.add_argument("--perms-features", type=int, default=20)
    args = p.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    readers = [r.strip() for r in args.readers.split(",") if r.strip()]

    X, y, z, class_names = tb.load_dataset("rml2016", args.frames_per_cell, args.data_path)
    wb, dsb = class_names.index("WBFM"), class_names.index("AM-DSB")
    sel = np.flatnonzero((y == wb) | (y == dsb))
    Xs, is_wb, lvl = X[sel], y[sel] == wb, z[sel].astype(int)
    del X
    m = ws.measures(Xs)
    labels_all = sorted(int(s) for s in np.unique(lvl))
    t_fm = {s: float(np.percentile(m["fm_ratio"][~is_wb & (lvl == s)], ws.NULL_PCT)) for s in labels_all}
    t_am = {s: float(np.percentile(m["am_ratio"][is_wb & (lvl == s)], ws.NULL_PCT)) for s in labels_all}
    bare = (m["fm_ratio"] <= np.array([t_fm[s] for s in lvl])) & \
           (m["am_ratio"] <= np.array([t_am[s] for s in lvl]))
    print(f"{len(sel):,} WBFM and AM-DSB frames measured")

    # the same bare frames wbfm_silence.py found, or stop
    check = "wbfm_carrier_rml2016.json not found; not checked"
    ref = out_dir / "wbfm_carrier_rml2016.json"
    if ref.is_file() and args.frames_per_cell == 1000:
        s99 = json.loads(ref.read_text())["sensitivity_ge_high"]["99"]
        hi = lvl >= HIGH
        mine = (float(bare[hi & is_wb].mean()), float(bare[hi & ~is_wb].mean()))
        if abs(mine[0] - s99["wbfm_bare"]) > 1e-9 or abs(mine[1] - s99["amdsb_bare"]) > 1e-9:
            raise SystemExit(f"bare shares above {HIGH} dB {mine} differ from wbfm_carrier_rml2016.json "
                             f"({s99['wbfm_bare']}, {s99['amdsb_bare']}); refusing to test other frames")
        check = f"matched wbfm_carrier_rml2016.json: bare WBFM {mine[0]:.4f}, bare AM-DSB {mine[1]:.4f} above {HIGH}"
    print(check)

    labels = [s for s in labels_all if s >= LOW]
    rng = np.random.default_rng(0)
    idx_w = np.flatnonzero(is_wb & bare & (lvl >= LOW))
    idx_a = np.flatnonzero(~is_wb & bare & (lvl >= LOW))
    bw, ba, n_bare = balanced_draw(idx_w, idx_a, lvl, labels, rng)
    pw, pa, _ = balanced_draw(np.flatnonzero(is_wb & (lvl >= LOW)), np.flatnonzero(~is_wb & (lvl >= LOW)),
                              lvl, labels, np.random.default_rng(1))
    # the positive control uses the bare stratum's count at each label
    pw2, pa2 = [], []
    for s in labels:
        pw2.append(pw[lvl[pw] == s][: n_bare[str(s)]])
        pa2.append(pa[lvl[pa] == s][: n_bare[str(s)]])
    strata = {"bare": np.concatenate([bw, ba]),
              "positive": np.concatenate([np.concatenate(pw2), np.concatenate(pa2)])}
    print(f"bare stratum: {len(bw):,} frames per class at labels {labels[0]}..{labels[-1]}, "
          f"per label {n_bare}")

    F_all, fnames = features(Xs, m)

    summary = {"labels": labels, "null_percentile": ws.NULL_PCT, "folds": FOLDS, "check": check,
               "bare_per_label_per_class": n_bare,
               "bare_counts_all_frames": {str(s): {"wbfm": int((is_wb & bare & (lvl == s)).sum()),
                                                   "amdsb": int((~is_wb & bare & (lvl == s)).sum())}
                                          for s in labels},
               "feature_names": fnames, "rule": {"separates_auc": SEPARATES_AUC, "power_auc": POWER_AUC,
                                                 "perm_p": PERM_P},
               "readers": {}}
    scores_out = {}
    partial_path = out_dir / f"{STEM}_partial.npz"
    partial = dict(np.load(partial_path, allow_pickle=False)) if partial_path.is_file() else {}

    for reader in readers:
        summary["readers"][reader] = {}
        for sname, rows in strata.items():
            cls = is_wb[rows].astype(np.int64)
            lv = lvl[rows]
            fold = folds_of(cls, lv, seed=0)
            t0 = time.time()
            info = None
            if reader == "measures":
                Fr = F_all[rows][:, :4]
                score = oof_sklearn(Fr, cls, fold, "logistic")
            elif reader == "features":
                Fr = F_all[rows]
                score = oof_sklearn(Fr, cls, fold, "trees")
            elif reader == "network":
                score, info = oof_network(Xs[rows], cls, lv, fold, f"{sname}", partial, partial_path, args)
            else:
                raise SystemExit(f"unknown reader {reader!r}")
            pos = cls == 1
            res = {"auc": auc(score, pos), "ci95": boot_ci(score, pos, np.random.default_rng(7)),
                   "auc_ge_high": auc(score[lv >= HIGH], pos[lv >= HIGH]),
                   "auc_by_label": {str(s): auc(score[lv == s], pos[lv == s]) for s in labels},
                   "balanced_acc": float(0.5 * ((score[pos] > 0.5).mean() + (score[~pos] <= 0.5).mean())),
                   "n_per_class": int(pos.sum())}
            if info is not None:
                res["folds"] = info
                res["all_converged"] = all(f["converged"] for f in info)

            # the null: class shuffled within each label
            if sname == "bare" and reader != "network":
                n_perm = args.perms_measures if reader == "measures" else args.perms_features
                prng = np.random.default_rng(11)
                null = []
                for _ in range(n_perm):
                    cp = cls.copy()
                    for s in labels:
                        ii = np.flatnonzero(lv == s)
                        cp[ii] = prng.permutation(cp[ii])
                    kind = "logistic" if reader == "measures" else "trees"
                    null.append(auc(oof_sklearn(Fr, cp, fold, kind), cp == 1))
                null = np.array(null)
                res["null_auc_mean"] = float(null.mean())
                res["null_auc_p99"] = float(np.percentile(null, 99))
                res["perm_p"] = float((1 + (null >= res["auc"]).sum()) / (1 + len(null)))
                res["n_perm"] = n_perm
            if sname == "bare" and reader == "network":
                prng = np.random.default_rng(11)
                cp = cls.copy()
                for s in labels:
                    ii = np.flatnonzero(lv == s)
                    cp[ii] = prng.permutation(cp[ii])
                nscore, ninfo = oof_network(Xs[rows], cp, lv, fold, "null", partial, partial_path, args)
                res["null_auc"] = auc(nscore, cp == 1)
                res["null_folds"] = ninfo
            res["seconds"] = round(time.time() - t0, 1)
            summary["readers"][reader][sname] = res
            scores_out[f"{reader}|{sname}|score"] = score
            scores_out[f"{reader}|{sname}|rows"] = sel[rows]      # indices into the loaded dataset
            print(f"  {reader:15s} {sname:8s} AUC {res['auc']:.3f} "
                  f"[{res['ci95'][0]:.3f}, {res['ci95'][1]:.3f}]  >= {HIGH}: {res['auc_ge_high']:.3f}"
                  + (f"  perm p {res['perm_p']:.3f}" if "perm_p" in res else "")
                  + (f"  null {res['null_auc']:.3f}" if "null_auc" in res else ""))

    # verdict, and what a separating reader would do to the floor above HIGH
    cnt = summary["bare_counts_all_frames"]
    hi_labels = [s for s in labels if s >= HIGH]
    n_pair_hi = 2 * args.frames_per_cell * len(hi_labels)
    trivial = sum(min(cnt[str(s)]["wbfm"], cnt[str(s)]["amdsb"]) for s in hi_labels) / n_pair_hi
    summary["floor_ge_high_trivial"] = trivial
    verdicts = {}
    for reader, by in summary["readers"].items():
        r, c = by["bare"], by["positive"]
        power = c["auc"] >= POWER_AUC
        sep = (r["auc"] >= SEPARATES_AUC and r["ci95"][0] > 0.5
               and r.get("perm_p", 0.0) < PERM_P
               and (reader != "network" or r["auc"] > r.get("null_auc", 0.5) + 0.02))
        sc = scores_out[f"{reader}|bare|score"]
        rows = strata["bare"]
        cls, lv = is_wb[rows], lvl[rows]
        errs = 0.0
        for s in hi_labels:
            nw, na = cnt[str(s)]["wbfm"], cnt[str(s)]["amdsb"]
            q = np.clip(sc[lv == s], 1e-6, 1 - 1e-6)
            call_wb = q / (1 - q) * (nw / na) > 1.0
            cw = cls[lv == s]
            errs += nw * (~call_wb[cw]).mean() + na * call_wb[~cw].mean()
        rule = errs / n_pair_hi
        floor = min(trivial, rule)          # a reader that does not help can be ignored
        verdicts[reader] = {"has_power": bool(power), "separates": bool(sep), "rule_error_ge_high": rule,
                            "floor_ge_high": floor, "floor_drop_points": 100 * (trivial - floor)}
    summary["verdict_by_reader"] = verdicts
    powered = [k for k, v in verdicts.items() if v["has_power"]]
    seps = [k for k in powered if verdicts[k]["separates"]]
    if not powered:
        verdict = "no reader has power on the positive control: the test says nothing"
    elif not seps:
        verdict = (f"no reader with power separates the bare frames ({', '.join(powered)}): "
                   "the floor is a property of the file, as far as these readers can tell")
    else:
        best = max(seps, key=lambda k: verdicts[k]["floor_drop_points"])
        drop = verdicts[best]["floor_drop_points"]
        verdict = (f"{', '.join(seps)} separate the bare frames; the best ({best}) lowers the floor above "
                   f"{HIGH} dB by {drop:.2f} points: "
                   + ("real but worthless (within 1 point)" if drop < 1.0
                      else "part of the floor belongs to the models"))
    summary["verdict"] = verdict
    print("\nverdict: " + verdict)
    print(f"floor above {HIGH} dB, trivial: {100 * trivial:.1f}%  |  "
          + ", ".join(f"{k}: {100 * v['floor_ge_high']:.1f}%" for k, v in verdicts.items()))

    (out_dir / f"{STEM}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out_dir / f"{STEM}_scores.npz", **scores_out)
    print(f"wrote {out_dir / (STEM + '.json')}")


if __name__ == "__main__":
    main()
