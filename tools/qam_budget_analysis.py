"""
The numbers experiment (b) of QAM_FLOOR_2016.md is read from: the Colab task
qam_budget_2016 (src/qam_floor_budget.py), frames against gradient updates.

    python tools/qam_budget_analysis.py RESULT_DIR [--json OUT.json]

RESULT_DIR holds the four arm files the runner writes:
  A  qam_budget_rml2016_text_awgn_f1000_u219_c100_p20.npz
  B  qam_budget_rml2016_text_awgn_f1000_u219_k8_c100_p20_full.npz
  C  qam_budget_rml2016_text_awgn_f8000_u219_c100_p20.npz
  D  qam_budget_rml2016_text_awgn_f8000_u1750_c100_p20.npz
Other qam_budget files in the folder (set-aside copies, other settings) are
listed and ignored.

QAM pair error = QAM16 and QAM64 frames called the other QAM, as a share of
QAM frames, at labels >= 10, on the arm's own test split. Every rate is pooled
over the seeds all four arms have finished, from integer counts; the
thresholds are compared as exact fractions.

The reading is the one fixed in src/qam_floor_budget.py before the run. The
`hi` rule (most correct validation decisions at labels >= 10, then most
correct over all labels, then the earlier read) is applied over:
  A  its whole run            D  its whole run
  B  its decision reads (every 1,752 updates, D's density) up to the updates
     D's run of the same seed made
  C  its reads up to the updates A's run of the same seed made
A cut at U updates is exactly the run a ceiling of U would have made: the
plateau, the stopping rule and both checkpoint rules only look back. The test
confusions at the chosen read come from the per-read log, which the trainer
checks against cnn.predict at its own two checkpoints. No number here is
chosen on the test set.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from fractions import Fraction

import numpy as np

HIGH = 10
ARMS = ("A", "B", "C", "D")
# The pre-registered configurations: frames per cell, updates per read, reads
# per decision, ceiling, patience, plateau, early stop.
EXPECTED = {"A": (1000, 219, 1, 100, 20, 6, True), "B": (1000, 219, 8, 100, 20, 6, False),
            "C": (8000, 219, 1, 100, 20, 6, True), "D": (8000, 1750, 1, 100, 20, 6, True)}
GAP_MIN = Fraction(3, 100)
LEAK_MAX = Fraction(5, 1000)
BUDGETS = (2_000, 5_000, 10_000, 21_900, 35_000, 60_000, 90_000, 175_200)


def pair(C, labels):
    """(QAM16<->QAM64 errors, QAM frames, QAM frames called BPSK/QPSK) above HIGH."""
    hi = np.asarray(C)[..., np.asarray(labels) >= HIGH, :, :].sum(-3)
    return (int(hi[..., 2, 3] + hi[..., 3, 2]), int(hi[..., 2:, :].sum()), int(hi[..., 2:, :2].sum()))


def pct(fr):
    return float("nan") if fr is None else 100 * float(fr)


def load(result_dir: pathlib.Path) -> dict:
    arms = {}
    for p in sorted(result_dir.glob("qam_budget_rml2016_*.npz")):
        d = dict(np.load(p, allow_pickle=False))
        arm = str(d["arm"].item()) if "arm" in d else ""
        cfg = tuple(d[k].item() for k in ("frames_per_cell", "eval_every", "reads_per_decision",
                                          "ceiling", "patience", "plateau", "early_stop")) \
            if "reads_per_decision" in d else None
        src = (str(d["source"].item()), str(d["channel"].item()))
        if arm not in EXPECTED or cfg != EXPECTED[arm] or src != ("text", "awgn"):
            print(f"ignoring {p.name}: arm {arm!r}, {src}, config {cfg}")
            continue
        d["_name"] = p.name
        d["_done"] = np.flatnonzero(~np.isnan(d["old_test_high"]))
        arms[arm] = d
    return arms


def choose(d, seed, labels, upto=math.inf, decisions_only=False):
    """0-based read chosen by the hi rule among reads with updates <= upto, or None."""
    upd = d[f"seed{seed}_traj_updates"]
    vc = d[f"seed{seed}_traj_val_conf"]
    K = int(d["reads_per_decision"])
    ok = upd <= upto
    if decisions_only:
        ok &= (np.arange(1, len(upd) + 1) % K) == 0
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return None
    hm = np.asarray(labels) >= HIGH
    high = vc[idx][:, hm].trace(axis1=-2, axis2=-1).sum(-1)
    allc = vc[idx].trace(axis1=-2, axis2=-1).sum(-1)
    return int(idx[np.lexsort((idx, -allc, -high))[0]])


def score(arms, spec, seeds, labels):
    """Per-seed (errors, QAM frames, leak, read) under a window spec: arm -> (seed -> upto, decisions_only)."""
    out = {}
    for s in seeds:
        upto, dec = spec(s)
        d = spec.arm
        r = choose(d, s, labels, upto, dec)
        if r is None:
            return None
        e, m, leak = pair(d[f"seed{s}_traj_test_conf"][r], labels)
        out[s] = (e, m, leak, r, int(d[f"seed{s}_traj_updates"][r]))
    return out


class Spec:
    def __init__(self, arm, fn, text):
        self.arm, self.fn, self.text = arm, fn, text

    def __call__(self, s):
        return self.fn(s)


def pooled(per):
    e = sum(v[0] for v in per.values())
    m = sum(v[1] for v in per.values())
    leak = sum(v[2] for v in per.values())
    return Fraction(e, m), e, m, Fraction(leak, m)


def lr_drops(d, s):
    lr = d[f"seed{s}_traj_lr"]
    upd = d[f"seed{s}_traj_updates"]
    ch = np.flatnonzero(np.diff(lr) != 0) + 1
    return [(float(lr[i]), int(upd[i])) for i in ch]


def describe(arm, d, labels, seeds, out):
    cfg = dict(zip(("frames", "read_every", "reads_per_decision", "ceiling", "patience", "plateau",
                    "early_stop"), EXPECTED[arm]))
    K = cfg["reads_per_decision"]
    print(f"\n=== arm {arm}: {d['_name']}  (gpu {d['gpu'].item()})")
    print(f"    {cfg['frames']} frames per cell, a read every {cfg['read_every']} updates, a decision every "
          f"{K * cfg['read_every']:,}, ceiling {cfg['ceiling']} decisions, patience {cfg['patience']}, "
          f"plateau {cfg['plateau']}, {'early stop' if cfg['early_stop'] else 'to the ceiling'}; "
          f"seeds done {d['_done'].tolist()}")
    rec = {"file": d["_name"], "config": cfg, "seeds": {}}
    for s in d["_done"]:
        old_dec = int(d["old_read"][s]) // K
        n_reads = int(d["n_reads"][s])
        notes = []
        if arm == "C":
            notes.append("ceiling is the treatment")
        elif old_dec + cfg["patience"] > cfg["ceiling"]:
            notes.append("old: best + patience > ceiling")
        if int(d["hi_read"][s]) + cfg["patience"] * K > n_reads:
            notes.append("hi rule still improving within patience of the run's end")
        if not np.isnan(d["repro_ok"][s]):
            notes.append(("REPRODUCED" if d["repro_ok"][s] == 1 else "** NOT REPRODUCED **")
                         + f" qam_floor ({100 * d['repro_identical'][s]:.2f}% of test"
                         + ("" if np.isnan(d["repro_real_identical"][s]) else
                            f", {100 * d['repro_real_identical'][s]:.2f}% of the file")
                         + f"; best epoch then {int(d['repro_prev_best_epoch'][s])})")
        if d["old_log_mismatch"][s] or d["hi_log_mismatch"][s]:
            notes.append(f"** log mismatch {d['old_log_mismatch'][s]} / {d['hi_log_mismatch'][s]} **")
        drops = lr_drops(d, s)
        print(f"    seed {s}: {n_reads} reads, {int(d['n_updates'][s]):,} updates, {d['seconds'][s] / 60:.0f} min;"
              f" old at read {int(d['old_read'][s])} ({int(d['old_updates'][s]):,} upd), hi at read "
              f"{int(d['hi_read'][s])} ({int(d['hi_updates'][s]):,} upd)" + "".join(f"; {x}" for x in notes))
        print(f"            lr: " + (", ".join(f"{v:.0e} from {u:,}" for v, u in drops) or "never cut"))
        rec["seeds"][int(s)] = {"n_reads": n_reads, "n_updates": int(d["n_updates"][s]),
                                "old_read": int(d["old_read"][s]), "hi_read": int(d["hi_read"][s]),
                                "lr_drops": drops, "notes": notes}
    for ck in ("old", "hi"):
        C = d[f"{ck}_confusions_by_snr"][seeds]
        e, m, leak = pair(C.sum(0), labels)
        per = [pair(c, labels) for c in C]
        R = d[f"{ck}_real_confusions_by_snr"][seeds].sum(0)
        re_, rm, _ = pair(R, labels)
        flag = "  ** QAM->PSK above 0.5% **" if Fraction(leak, m) > LEAK_MAX else ""
        print(f"    {ck:>3} (trainer's checkpoint): {100 * e / m:.2f}% ({e:,} of {m:,}); per seed "
              + " ".join(f"{100 * a / b:.2f}" for a, b, _ in per)
              + f"; QAM->PSK {100 * leak / m:.2f}%" + (f"; on the file {100 * re_ / rm:.2f}%" if rm else "") + flag)
        rec[ck] = {"errors": e, "qam": m, "leak": leak,
                   "per_seed": [[a, b, c] for a, b, c in per],   # [errors, QAM decisions, QAM->PSK]
                   "on_file": [re_, rm]}
    out["arms"][arm] = rec


def verdict(u, f):
    if u >= Fraction(2, 3) and f <= Fraction(1, 3):
        return "the updates"
    if f >= Fraction(2, 3) and u <= Fraction(1, 3):
        return "the frames"
    if u >= Fraction(2, 3) and f >= Fraction(2, 3):
        return "either one closes most of the gap"
    if u <= Fraction(1, 3) and f <= Fraction(1, 3):
        return "neither alone: frames and updates together"
    return "both contribute"


def reading(arms, labels, seeds, out):
    if any(a not in arms for a in ARMS):
        print(f"\n=== reading: arm(s) {[a for a in ARMS if a not in arms]} missing; not scored")
        return
    A, B, C, D = (arms[a] for a in ARMS)
    UA = {s: int(A["n_updates"][s]) for s in seeds}
    UD = {s: int(D["n_updates"][s]) for s in seeds}
    specs = {
        "A": Spec(A, lambda s: (math.inf, False), "whole run"),
        "B": Spec(B, lambda s: (UD[s], True), "decision reads up to D's updates"),
        "C": Spec(C, lambda s: (UA[s], False), "reads up to A's updates"),
        "D": Spec(D, lambda s: (math.inf, False), "whole run"),
    }
    secondary = {
        "B, every read up to D's updates": Spec(B, lambda s: (UD[s], False), ""),
        "B, decision reads up to its own stop": Spec(
            B, lambda s: (int(B[f"seed{s}_traj_updates"][B["stop_read"][s] - 1]) if B["stop_read"][s] > 0
                          else math.inf, True), ""),
        "B, whole run (every read)": Spec(B, lambda s: (math.inf, False), ""),
        "C, whole run": Spec(C, lambda s: (math.inf, False), ""),
    }
    print(f"\n=== matched windows (seeds {seeds}); A's runs made {[UA[s] for s in seeds]} updates, "
          f"D's {[UD[s] for s in seeds]}")
    per, E = {}, {}
    for a in ARMS:
        per[a] = score(arms, specs[a], seeds, labels)
        if per[a] is None:
            print(f"    ** arm {a}: no read inside its window ({specs[a].text}); not scored **")
            return
        E[a], e, m, leak = pooled(per[a])
        flag = "  ** QAM->PSK above 0.5% **" if leak > LEAK_MAX else ""
        print(f"    E_{a} = {pct(E[a]):6.2f}%  ({e:,} of {m:,}; per seed "
              + " ".join(f"{100 * v[0] / v[1]:.2f}@{v[4]:,}" for v in per[a].values())
              + f"; QAM->PSK {pct(leak):.2f}%)  {specs[a].text}{flag}")
    # the trainer's own hi checkpoint must be what the rule picks over a whole run
    for a in ("A", "D"):
        for s in seeds:
            if per[a][s][3] + 1 != int(arms[a]["hi_read"][s]):
                print(f"    ** arm {a} seed {s}: rule picks read {per[a][s][3] + 1}, trainer saved "
                      f"{int(arms[a]['hi_read'][s])} **")
    print("    secondary, not read:")
    sec = {}
    for name, sp in secondary.items():
        pr = score(arms, sp, seeds, labels)
        if pr is None:
            continue
        v, e, m, _ = pooled(pr)
        sec[name] = [e, m]
        print(f"      {name}: {pct(v):.2f}% ({e:,} of {m:,})")
    for a in ARMS:
        e, m, _ = pair(arms[a]["old_confusions_by_snr"][seeds].sum(0), labels)
        sec[f"{a} at old"] = [e, m]
    print("      at the old checkpoint: " + ", ".join(f"{a} {100 * sec[f'{a} at old'][0] / sec[f'{a} at old'][1]:.2f}%"
                                                  for a in ARMS))

    gap = E["A"] - E["D"]
    res = {"fields": {"E": "[QAM pair errors, QAM decisions], pooled over seeds",
                      "per_seed": "[errors, QAM decisions, QAM->PSK, read, updates] at the chosen read",
                      "secondary": "[errors, QAM decisions]"},
           "E": {a: [pooled(per[a])[1], pooled(per[a])[2]] for a in ARMS},
           "per_seed": {a: {int(s): list(v) for s, v in per[a].items()} for a in ARMS},
           "U_A": UA, "U_D": UD, "secondary": sec}
    print("\n=== reading (fixed before the run)")
    if gap < GAP_MIN:
        print(f"    gap E_A - E_D = {pct(gap):.2f} points < 3: no gap to apportion; u and f not read")
        res.update(gap=float(gap), verdict="no gap to apportion")
    else:
        u, f = (E["A"] - E["B"]) / gap, (E["A"] - E["C"]) / gap
        v = verdict(u, f)
        seed_v = {}
        for s in seeds:
            Es = {a: Fraction(per[a][s][0], per[a][s][1]) for a in ARMS}
            g = Es["A"] - Es["D"]
            seed_v[int(s)] = ("no gap" if g < GAP_MIN else
                              (float((Es["A"] - Es["B"]) / g), float((Es["A"] - Es["C"]) / g),
                               verdict((Es["A"] - Es["B"]) / g, (Es["A"] - Es["C"]) / g)))
        resolved = all(isinstance(x, tuple) and x[2] == v for x in seed_v.values())
        print(f"    gap {pct(gap):.2f} points;  u = {float(u):.3f}  f = {float(f):.3f}  ->  {v}"
              f"  ({'resolved: every seed alone agrees' if resolved else 'UNRESOLVED: the seeds disagree'})")
        for s, x in seed_v.items():
            print(f"      seed {s}: " + (x if isinstance(x, str) else f"u {x[0]:.3f}  f {x[1]:.3f}  -> {x[2]}"))
        print("      paired differences, points (A - B shares frames, split and weights with B):  "
              + "  ".join(f"A-{a} " + " ".join(f"{100 * (per['A'][s][0] / per['A'][s][1] - per[a][s][0] / per[a][s][1]):+.2f}"
                                               for s in seeds) for a in ("B", "C", "D")))
        if f <= Fraction(1, 3):
            print("      (a small f is read only as 'small under A's update budget')")
        res.update(gap=float(gap), u=float(u), f=float(f), verdict=v, resolved=resolved, per_seed_verdicts=seed_v)

    ea, ma, _ = pair(A["old_confusions_by_snr"][seeds].sum(0), labels)
    diff = Fraction(ea, ma) - E["A"]
    per_diff = [100 * (pair(A["old_confusions_by_snr"][s], labels)[0] / pair(A["old_confusions_by_snr"][s], labels)[1]
                       - per["A"][s][0] / per["A"][s][1]) for s in seeds]
    print(f"    checkpoint rule in A: old {100 * ea / ma:.2f}% -> hi {pct(E['A']):.2f}% "
          f"({pct(diff):+.2f} points; per seed " + " ".join(f"{x:+.2f}" for x in per_diff) + "): "
          + ("at least 3 -- part of the 1000-frame floor was the checkpoint rule" if diff >= GAP_MIN
             else "under 3 -- not shown either way"))
    res["selection_A_points"] = float(100 * diff)
    out["reading"] = res


def budgets(arms, labels, seeds, out):
    print("\n=== within budget U (hi rule over the reads at or below U; '=' every seed had ended before U,"
          "\n    '~' some had; '-' no read that early). Test QAM pair error, %")
    cols = [(a, False) for a in ARMS if a in arms] + ([("B", True)] if "B" in arms else [])
    print("    " + "U".rjust(9) + "".join(f"{a + (' dec' if dec else ''):>10}" for a, dec in cols))
    table = {}
    for U in BUDGETS:
        row = []
        for a, dec in cols:
            d = arms[a]
            confs, ended = [], []
            for s in seeds:
                r = choose(d, s, labels, U, dec)
                if r is None:
                    confs = None
                    break
                confs.append(d[f"seed{s}_traj_test_conf"][r])
                ended.append(int(d[f"seed{s}_traj_updates"][-1]) < U)
            key = a + (" dec" if dec else "")
            if not confs:
                row.append("-".rjust(10))
                table.setdefault(key, {})[U] = None
                continue
            e, m, _ = pair(np.sum(confs, 0), labels)
            mark = "=" if all(ended) else "~" if any(ended) else " "
            row.append(f"{100 * e / m:9.2f}{mark}")
            table.setdefault(key, {})[U] = [e, m]
        print("    " + f"{U:>9,}" + "".join(row))
    out["within_budget"] = {k: {str(u): v for u, v in t.items()} for k, t in table.items()}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Fraction):
        return float(o)
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--json")
    a = ap.parse_args()
    arms = load(pathlib.Path(a.result_dir))
    arms = {k: v for k, v in arms.items() if len(v["_done"])}
    if not arms:
        raise SystemExit("no finished qam_budget_rml2016_* arm files with the pre-registered settings")
    labels = next(iter(arms.values()))["snrs"].tolist()
    seeds = sorted(set.intersection(*(set(v["_done"].tolist()) for v in arms.values())))
    S = max(len(v["old_test_high"]) for v in arms.values())
    print(f"seeds finished by every arm present: {seeds} (of {S})"
          + ("" if len(seeds) == S and len(arms) == 4 else "  -- PROVISIONAL"))
    out = {"seeds": seeds, "arms": {}}
    for arm in ARMS:
        if arm in arms:
            describe(arm, arms[arm], labels, seeds, out)
    budgets(arms, labels, seeds, out)
    if seeds:
        reading(arms, labels, seeds, out)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(clean(out), indent=1, allow_nan=False))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
