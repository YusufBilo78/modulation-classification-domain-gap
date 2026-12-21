"""
Checks on the bare-carrier two-sample test that are not stored in
bare_carrier_test_rml2016.json. WBFM_2016.md quotes every number this prints.

    python tools/bare_carrier_checks.py SCORES_NPZ FRAMES_NPZ [RESULT_JSON]

SCORES_NPZ   bare_carrier_test_rml2016_scores.npz (Drive, from src/bare_carrier_test.py)
FRAMES_NPZ   wbfm_carrier_rml2016_frames.npz (Drive, from src/wbfm_silence.py)
RESULT_JSON  bare_carrier_test_rml2016.json, default: the repository copy

No network is trained. The only fitting is sklearn on the four measures (a few
seconds on a CPU), for the label and fold checks.

Prints:
  1. pooled AUC per reader (must match the JSON), within-label AUC, and AUC
     within label x noise-quintile cells
  2. the noise level, phase jitter, envelope jitter and am_ratio alone, by label
  3. the network score against the noise level, and its quantiles above 10 dB
  4. logistic regression with the label added; trees on the four measures
     with random folds and with contiguous-block folds (frames sit in time
     order in the pickle)
  5. the pair error above 10 dB under the real bare counts: the reader's own
     reweighted rule (must match the JSON), what that rule calls WBFM, its
     effect by label, a threshold tuned in-sample per label (optimistic), one
     tuned on half and scored on the other half, and the network used only at
     labels 10-12
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
FOLDS = 5
LABELS = [2, 4, 6, 8, 10, 12, 14, 16, 18]
HIGH = [10, 12, 14, 16, 18]
READERS = ("measures", "features", "network")


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    neg = np.sort(neg)
    lo = np.searchsorted(neg, pos, "left")
    ties = np.searchsorted(neg, pos, "right") - lo
    return float((lo + 0.5 * ties).sum() / (len(pos) * len(neg)))


def pooled_within(score, wb, cell) -> float:
    """AUC compared only within cells, pair-weighted."""
    num = den = 0.0
    for c in np.unique(cell):
        m = cell == c
        a, b = score[m & wb], score[m & ~wb]
        if len(a) > 5 and len(b) > 5:
            num += auc(a, b) * len(a) * len(b)
            den += len(a) * len(b)
    return num / den


def folds_random(cls, lab, seed=0):
    """The script's folds: stratified by class and label."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(cls), dtype=np.int64)
    for key in np.unique(cls * 1000 + lab):
        idx = np.flatnonzero(cls * 1000 + lab == key)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % FOLDS
    return fold


def folds_block(cls, lab, order):
    """Contiguous blocks in file order within each class and label."""
    fold = np.empty(len(cls), dtype=np.int64)
    for key in np.unique(cls * 1000 + lab):
        idx = np.flatnonzero(cls * 1000 + lab == key)
        idx = idx[np.argsort(order[idx])]
        fold[idx] = np.arange(len(idx)) * FOLDS // len(idx)
    return fold


def oof(F, y, fold, model):
    out = np.empty(len(y))
    for k in range(FOLDS):
        out[fold == k] = model().fit(F[fold != k], y[fold != k]).predict_proba(F[fold == k])[:, 1]
    return out


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    S = np.load(sys.argv[1], allow_pickle=False)
    W = np.load(sys.argv[2], allow_pickle=False)
    J = json.loads(pathlib.Path(sys.argv[3] if len(sys.argv) > 3
                                else ROOT / "bare_carrier_test_rml2016.json").read_text())

    pos_of = {int(d): i for i, d in enumerate(W["dataset_index"])}
    rows = S["network|bare|rows"]
    for r in READERS:
        assert np.array_equal(S[f"{r}|bare|rows"], rows), r
    idx = np.array([pos_of[int(x)] for x in rows])
    isw_all = W["is_wbfm"].astype(bool)
    snr_all = W["snr"].astype(int)
    bare_all = ~W["fm_visible"] & ~W["am_visible"]
    assert bare_all[idx].all(), "a stratum frame is not bare"
    wb, lab = isw_all[idx], snr_all[idx]
    order = W["dataset_index"][idx]
    lnoise = np.log(W["noise"][idx].astype(np.float64))
    fm = W["fm_ratio"][idx].astype(np.float64)
    am = W["am_ratio"][idx].astype(np.float64)
    off = np.abs(W["offset"][idx].astype(np.float64))
    score = {r: S[f"{r}|bare|score"].astype(np.float64) for r in READERS}
    print(f"bare stratum: {wb.sum()} WBFM, {(~wb).sum()} AM-DSB, labels {LABELS[0]}-{LABELS[-1]}")

    # 1 ---------------------------------------------------------------------
    print("\n1. AUC, bare WBFM against bare AM-DSB")
    q = np.empty(len(idx), dtype=np.int64)
    for L in LABELS:
        m = lab == L
        q[m] = np.digitize(lnoise[m], np.quantile(lnoise[m], [0.2, 0.4, 0.6, 0.8]))
    print(f"   {'reader':9s} {'pooled':>7s} {'json':>7s} {'within label':>13s} {'label x noise fifth':>20s}")
    for r in READERS:
        v = score[r]
        print(f"   {r:9s} {auc(v[wb], v[~wb]):7.3f} {J['readers'][r]['bare']['auc']:7.3f}"
              f" {pooled_within(v, wb, lab):13.3f} {pooled_within(v, wb, lab * 10 + q):20.3f}")

    # 2 ---------------------------------------------------------------------
    print("\n2. single quantities by label (> 0.5: WBFM higher)")
    single = {"noise level": lnoise, "phase jitter": np.log(fm) + lnoise,
              "envelope jitter": np.log(am) + lnoise, "am_ratio": np.log(am)}
    print("   " + " " * 16 + " ".join(f"{L:>6d}" for L in LABELS) + "  within  pooled  >=10 dB")
    hi = lab >= 10
    for name, v in single.items():
        per = [auc(v[(lab == L) & wb], v[(lab == L) & ~wb]) for L in LABELS]
        print(f"   {name:16s}" + " ".join(f"{a:6.3f}" for a in per)
              + f"  {pooled_within(v, wb, lab):6.3f}  {auc(v[wb], v[~wb]):6.3f}"
              f"  {auc(v[hi & wb], v[hi & ~wb]):6.3f}")

    # 3 ---------------------------------------------------------------------
    net = score["network"]
    print("\n3. network score against the noise level")
    print("   correlation within label: " + " ".join(
        f"{L}:{np.corrcoef(net[lab == L], lnoise[lab == L])[0, 1]:+.2f}" for L in LABELS))
    for name, m in (("bare WBFM", hi & wb), ("bare AM-DSB", hi & ~wb)):
        print(f"   {name:11s} >= 10 dB, median / p90 / p99: "
              + " / ".join(f"{x:.3f}" for x in np.quantile(net[m], [0.5, 0.9, 0.99])))

    # 4 ---------------------------------------------------------------------
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def logistic():
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    def trees():
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                              early_stopping=False, random_state=0)

    y = wb.astype(np.int64)
    F4 = np.column_stack([np.log(fm), np.log(am), off, lnoise])
    onehot = (lab[:, None] == np.array(LABELS)[None, :]).astype(np.float64)
    fr, fb = folds_random(y, lab), folds_block(y, lab, order)
    print("\n4. refits on the four measures (out-of-fold AUC)")
    for name, F, model, fold in (("logistic, 4 measures", F4, logistic, fr),
                                 ("logistic, 4 measures + label", np.hstack([F4, onehot]), logistic, fr),
                                 ("trees, 4 measures, random folds", F4, trees, fr),
                                 ("trees, 4 measures, block folds", F4, trees, fb),
                                 ("logistic, 4 measures, block folds", F4, logistic, fb)):
        v = oof(F, y, fold, model)
        print(f"   {name:34s} {auc(v[wb], v[~wb]):.3f}")
    lag = []
    for c in (True, False):
        for L in LABELS:
            allm = (isw_all == c) & (snr_all == L)
            o = np.argsort(W["dataset_index"][allm])
            b = bare_all[allm][o].astype(float)
            lag.append(np.corrcoef(b[:-1], b[1:])[0, 1])
    print(f"   lag-1 autocorrelation of bare status in file order, per class and label: "
          f"{min(lag):.2f}-{max(lag):.2f}")

    # 5 ---------------------------------------------------------------------
    cnt = {L: (int((isw_all & bare_all & (snr_all == L)).sum()),
               int((~isw_all & bare_all & (snr_all == L)).sum())) for L in HIGH}
    N = int((snr_all >= 10).sum())
    triv = sum(min(cnt[L]) for L in HIGH)
    print(f"\n5. pair error over all {N:,} pair frames >= 10 dB, at the real bare counts")
    print(f"   bare (WBFM, AM-DSB) by label: {cnt}")
    print(f"   call every bare frame AM-DSB: {triv} errors = {100 * triv / N:.2f}%")

    def rule_errors(v, L):
        nw, na = cnt[L]
        m = lab == L
        call = v[m] > na / (na + nw)             # posterior odds x prior odds > 1
        return nw * (~call[wb[m]]).mean() + na * call[~wb[m]].mean(), call, wb[m]

    print("   reader's own reweighted rule:")
    for r in READERS:
        v = score[r]
        tot = 0.0
        n_w = n_a = tw = fa = 0.0
        per = []
        for L in HIGH:
            e, call, c = rule_errors(v, L)
            tot += e
            per.append(min(cnt[L]) - e)
            n_w += call[c].sum()
            n_a += call[~c].sum()
            tw += cnt[L][0] * call[c].mean()
            fa += cnt[L][1] * call[~c].mean()
        print(f"     {r:9s} {100 * tot / N:.2f}% (json {J['verdict_by_reader'][r]['rule_error_ge_high'] * 100:.2f}%);"
              f" calls WBFM on {int(n_w)} bare WBFM and {int(n_a)} bare AM-DSB of the stratum's"
              f" {int((hi & wb).sum())} each; at real counts {tw + fa:.0f} calls, {100 * tw / (tw + fa):.0f}%"
              f" right; errors saved by label {' '.join(f'{L}:{x:+.0f}' for L, x in zip(HIGH, per))}")

    def best_threshold(v, w, nw, na):
        """Fewest errors at the real counts over every threshold, either direction."""
        best = (float(nw), None, 1)
        for sign in (1, -1):
            vv = sign * v
            ts = np.unique(vv)
            o, a = np.sort(vv[w]), np.sort(vv[~w])
            e = nw * np.searchsorted(o, ts, "left") / len(o) + na * (1 - np.searchsorted(a, ts, "left") / len(a))
            k = int(np.argmin(e))
            if e[k] < best[0]:
                best = (float(e[k]), ts[k], sign)
        return best

    from scipy.stats import rankdata
    combos = dict(score)
    combos["noise level"] = lnoise
    combos["network + features + noise (rank sum)"] = sum(rankdata(x) for x in (net, score["features"], lnoise))
    rng = np.random.default_rng(0)
    print("   threshold per label, in-sample (optimistic) and tuned on one half, scored on the other:")
    for name, v in combos.items():
        ins = sum(best_threshold(v[lab == L], wb[lab == L], *cnt[L])[0] for L in HIGH)
        held = 0.0
        for L in HIGH:
            m = np.flatnonzero(lab == L)
            half = rng.random(len(m)) < 0.5
            for h in (half, ~half):
                tr, te = m[h], m[~h]
                _, t, sign = best_threshold(v[tr], wb[tr], *cnt[L])
                if t is None:
                    held += 0.5 * cnt[L][0]
                else:
                    call = sign * v[te] >= t
                    held += 0.5 * (cnt[L][0] * (~call[wb[te]]).mean() + cnt[L][1] * call[~wb[te]].mean())
        print(f"     {name:38s} in-sample {100 * ins / N:.2f}% ({100 * (triv - ins) / N:+.2f} points),"
              f" held-out {100 * held / N:.2f}% ({100 * (triv - held) / N:+.2f})")
    e12 = sum(rule_errors(net, L)[0] for L in (10, 12)) + sum(min(cnt[L]) for L in (14, 16, 18))
    print(f"   network rule at labels 10-12 only, AM-DSB elsewhere: {100 * e12 / N:.2f}%"
          f" ({100 * (triv - e12) / N:+.2f} points; the labels were picked after seeing the result)")


if __name__ == "__main__":
    main()
