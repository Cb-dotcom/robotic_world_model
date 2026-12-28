#!/usr/bin/env python3
"""First day, the reading (RULE-first-day.md, orders 17.67 C, 17.69 B, 17.70), once, on the laptop's processor. All scores are the live run's own functions (LIVE = its worktree 231836a5cb25).

  read --run DIR --root /mnt/UbuntuData/go2_sprint --h24 PT --norm NPZ --tools DIR --checks JSON JSON JSON --out NEW.json
       --run     fits/fd_s<seed>, fits_fr/fr_s<seed> (from the workstation) and pools/s<seed> (built on the laptop from the same bundle)
       --checks  go2_fixed_checks.py of each pair, 7601 first, with --model H24= control=<e1> random= fd= fr=
LINE 1  fd minus e1.  LINE 2  fd minus the random arm on top of e1.  LINE 4  fr minus e1.   "within 5 points" = lower bound above -0.05 in 3 of 3 pairs and no guard missed; "worse" = upper bound under -0.05 in 3 of 3; else not decided.
LINE 3  fr minus H24: lower bound above +0.05 in 3 of 3 and no guard missed = part of the gap; upper bound under +0.05 in 3 of 3 = hardly.
GUARDS  calm limit of go2_fixed_checks.py; false falls after hard changes at most 4 points above e1 of the pair. A reference that misses one tips too much, which raises its kept: "worse" is then not decided, and
        "within 5 points" counts only if it keeps at least as much as e1 there (17.37).
OLDER   START's older test recordings: if the model is more than 0.05 under its reference there (mean of the pairs), the sentence ends with "on falls after the same hard commands".
SEEN    printed: test falls whose last command change is one of the run's own falls' changes, and the others.
Exit: 0 written, 1 an input is not as planned.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
BAR, FALSE = 0.05, 0.04
PAIRS = (7601, 7602, 7603)
E1 = "to within 5 points of e1, which also had 1,024 robot minutes of START, data of walker 7101 and the added falls of s2"
WORDS = {1: (f"10.7 robot minutes of hard walking repaired the model {E1}", "The model needs more than these 10.7 minutes."),
         2: ("Without e1's added data the model lost less than 5 points", "The earlier data still help."),
         3: ("These minutes repaired part of the gap also without their falls", "Without their falls these minutes hardly repair the gap."),
         4: (f"Without their falls these minutes repaired the model {E1}", "Without their falls the model needs more than these minutes.")}


def line(k, diffs, missed, ref_missed=(), fair=True, older=0.0):
    """diffs = [(point, low, high)] of the three pairs -> (result, words)"""
    bar = BAR if k == 3 else -BAR
    if all(hi < bar for _, _, hi in diffs):
        return ("not decided", f"not decided (the reference missed a guard: {'; '.join(ref_missed)})") if ref_missed else ("hardly" if k == 3 else "worse", WORDS[k][1])
    if not all(lo > bar for _, lo, _ in diffs):
        return "not decided", "not decided"
    if missed or (ref_missed and not fair):
        return "not decided", f"not decided (guard missed: {'; '.join([*missed, *ref_missed])})"
    small = sum(hi < 0 for _, _, hi in diffs)
    return "part of the gap" if k == 3 else "within 5 points", WORDS[k][0] + ", on falls after the same hard commands" * (older < -BAR) + f"; a small loss was measured in {small} of 3 pairs" * (small > 0 and k != 3) + "."


def with_change(O, files):
    """(usable falls as the reader's windows, [last command change of each], [that of every fall]); a change = (command before, command after), only inside the episode"""
    s, usable, every = O.Set(), [], []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            S, A, N, C, done, fall = z["state"], z["action"], z["next_state"], np.round(z["command"], 2), z["done"], z["terminated"] & ~z["time_out"]
        for e in range(done.shape[1]):
            a = 0
            for b in np.flatnonzero(done[:, e]):
                if fall[b, e]:
                    ch = np.flatnonzero((C[a + 1:b + 1, e] != C[a:b, e]).any(-1))
                    pair = (tuple(C[a + ch[-1], e]), tuple(C[a + ch[-1] + 1, e])) if len(ch) else None
                    every.append(pair)
                    if b - a + 1 >= O.MIN_FALL:
                        s.add([(S[a:b + 1, e].copy(), A[a:b + 1, e].copy(), N[a:b + 1, e].copy(), True)], "", ("fall",))
                        usable.append(pair)
                a = b + 1
    return s.pack()["fall"] if usable else None, usable, every


def seen_new(O, models, norm, tests, own):
    """{model: (kept after seen changes, after new ones)}, share of the test falls after a seen change"""
    import go2_g0_replay as rp
    x, pairs, _ = with_change(O, tests)
    known = {p for p in with_change(O, [own])[2] if p}
    seen = np.array([p in known for p in pairs])
    before = O.up.tilt(x["S"][:, -1])
    real, out = O.up.tilt(x["T"]) - before, {}
    for n, f in models.items():
        sd, _, nm, _ = rp.load_model(str(f), norm, "cpu")
        shown = O.up.tilt(O.up.roll(sd, nm, x["S"], x["A"], O.OWN)[:, :, -1]).mean(0) - before
        out[n] = [float(shown[m].sum() / real[m].sum()) if m.any() else float("nan") for m in (seen, ~seen)]
    return out, float(seen.mean()), len(known)


def read(a):
    live = Path(os.environ.get("LIVE", Path.home() / "wt/live-refit")) / "scripts/reinforcement_learning/model_based"
    sys.path[2:2] = [str(live), str(live / "analysis")]                          # behind this worktree
    import go2_first_day as fd
    import go2_live_read as LR
    need, sha, load, root, run = LR.need, LR.sha, LR.load, Path(a.root), Path(a.run)
    iv = lambda v: (float(v[0]), *(float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5])))
    f3 = lambda v: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*v)
    LINES = {1: ("fd", "e1"), 2: ("fd", "random"), 3: ("fr", "H24"), 4: ("fr", "e1")}
    T, D, out = [], {**{k: [] for k in LINES}, "fd minus fr": []}, {}
    missed, fair, older = {n: [] for n in ("H24", "e1", "random", "fd", "fr")}, dict.fromkeys(LINES, True), {k: [] for k in LINES}
    for s, c in zip(PAIRS, a.checks):
        d, fam = root / f"live_s{s}", root / f"night6_family_s{s}/fits"
        fits = dict(fd=run / f"fits/fd_s{s}", fr=run / f"fits_fr/fr_s{s}")
        models = dict(H24=Path(a.h24), e1=fam / f"e1_s{s}/stop/wm_stop.pt", random=d / f"fits/er_s{s}/stop/wm_stop.pt", **{n: f / "stop/wm_stop.pt" for n, f in fits.items()}, e5=fam / f"e5_s{s}/stop/wm_stop.pt")
        need(sha(models["H24"]).startswith("7393a4f2b1d6") and sha(models["e5"]).startswith(LR.E5[s]), "H24 or e5 is another file")
        base, plan = load(fam / f"e1_s{s}/wm.pt.pilot.json"), load(run / f"pools/s{s}/first_day.json")
        need(base["seed"] == s, "e1 has another fit seed")
        for n, f in fits.items():
            need((f / "stop/reload_ok").is_file() and fd.main(["shares", "--fit", str(f)]) == 0, f"{f}: not a finished fit with the planned draws")
            need(load(f / "stop/option1.json")["model_sha256"] == sha(models[n]), f"{f}: the model is not the one its stop calibration wrote")
            p = load(f / "wm.pt.pilot.json")
            bad = [k for k in LR.SAME if k not in ("script_sha256", *["new_falls"] * (n == "fr")) and base.get(k) != p.get(k)]      # the trainer has one more option; fr has no falls on purpose
            bad += ["rows_per_update"] * (abs(base["rows_per_update"] - p["rows_per_update"]) >= 56) + ["updates"] * (sum(g["updates"] for g in base["groups"].values()) != sum(g["updates"] for g in p["groups"].values()))
            need(not bad and p["new_segments_sha256"] == plan["files"][f"{n}/new.json"], f"{n} {s} differs from e1 in {bad or 'its pool'}")
        x, name = load(c), dict(e1="control")
        need(all(x["models"][name.get(n, n)]["sha256"] == sha(models[n]) for n in missed), f"{c} is of other models")
        tests = [(str(t), d / f"rec/test_{t}.npz") for t in LR.tests_of(d, s)]
        for t, f in tests:
            LR.recorded(f, "random", int(t), LR.TEST_SIZE)
        LR.recorded(d / "rec/random.npz", "random", fd.RUNS[s], (16, 2000))
        K, falls = LR.kept(models, a.norm, tests)
        need(falls >= LR.FALLS, f"only {falls} usable falls")
        W, moments = LR.false_falls(models, a.norm, a.tools, tests)
        old = [(str(r["seed"]), r["path"]) for r in load(root / "own_data_pools/pools.json")["test"] if r["checkpoint_sha256"].startswith(fd.START) and abs(r["floor"] - fd.P.FLOOR) < 1e-6]
        S, sfalls = LR.kept(models, a.norm, old)
        V, share, pairs = seen_new(LR.O, models, a.norm, [f for _, f in tests], d / "rec/random.npz")
        heart, hfalls = LR.kept({n: models[n] for n in fits}, a.norm, [(f.stem, f) for f in sorted((run / f"pools/s{s}/parts").glob("*.csv"))])
        bad = {n: [f"{n} {s} calm limit"] * any(m.startswith(f"{name.get(n, n)}:") for m in x["calm_missed"]) + [f"{n} {s} false falls"] * (W[n] > W["e1"] + FALSE + 1e-9) for n in missed}
        for n in missed:
            missed[n] += bad[n]
        for k, (n, ref) in LINES.items():
            D[k].append(iv(K[n] - K[ref]))
            older[k].append(float(S[n][0] - S[ref][0]))
            fair[k] &= not bad[ref] or bool(K[ref][0] >= K["e1"][0])
        D["fd minus fr"].append(iv(K["fd"] - K["fr"]))
        cost = load(d / "arms.json")["arms"]["random"]                           # the bundle lacks falls that are too short for the trainer (7603: 27, not 26)
        T += [f"PAIR {s}: {falls} usable falls of START, {sfalls} in the older recordings. Cost of the first day: {cost['robot_minutes']:.1f} robot minutes and {cost['falls']} falls; fr leaves them out of the data, but the robot fell",
              f"model | kept [95 %] | kept, older recordings | kept after a command change of the run's own falls ({pairs} changes, {100 * share:.0f} % of the test falls) | after another change | false falls after hard commands, % | "
              "older hard changes: tips over 60 degrees where START really fell, and elsewhere, % | 7104's calm moments that tip, %"]
        for n in models:
            q = name.get(n, n)
            T.append(f"{n} | {LR.iv(K[n])} | {LR.iv(S[n])} | {V[n][0]:.2f} | {V[n][1]:.2f} | {100 * W[n]:.2f} | " + ("{:.1f}, {:.1f} | {:.1f}".format(100 * x["tilt_only"][q]["really_fell"], 100 * x["tilt_only"][q]["others"], 100 * x["calm"][q]["7104"]) if q in x["models"] else "- | -"))
        T += ["; ".join(f"{n} minus {ref} {f3(D[k][-1])}" for k, (n, ref) in LINES.items()) + f"; fd minus fr {f3(D['fd minus fr'][-1])}; kept on the run's {hfalls} own usable falls: fd {heart['fd'][0]:.2f}, fr, which never had them, {heart['fr'][0]:.2f}"]
        out[s] = dict(kept={n: iv(v) for n, v in K.items()}, older={n: iv(v) for n, v in S.items()}, seen_new=V, seen_share=share, false_falls=W, usable_falls=falls, moments=moments)
    res = {k: line(k, D[k], missed[n], missed[ref], fair[k], float(np.mean(older[k])) if k != 3 else 0.0) for k, (n, ref) in LINES.items()}
    T += ["older recordings, mean of three pairs: " + ", ".join(f"{n} minus {ref} {np.mean(older[k]):+.3f}" for k, (n, ref) in LINES.items()), "GUARD MISSED: " + ("; ".join(m for v in missed.values() for m in v) or "none")]
    T += [f"LINE {k}, {n} against {ref}{' (a low bar)' if k == 1 else ''}: {res[k][0].upper()}: {res[k][1]}" for k, (n, ref) in LINES.items()]
    T += [f"{PAIRS[2]} alone, the pair looked at least: " + ", ".join(f"line {k} {f3(D[k][2])}" for k in LINES)]
    with Path(a.out).open("x") as f:
        json.dump(dict(pairs=out, lines={k: dict(result=v[0], words=v[1], diffs=D[k]) for k, v in res.items()}, fd_minus_fr=D["fd minus fr"], older=older, guard_missed=missed, text=T, tool_sha256=sha(__file__)), f, indent=1)
    print("\n".join(T))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="mode", required=True).add_parser("read")
    for x in ("--run", "--root", "--h24", "--norm", "--tools", "--out"):
        s.add_argument(x, required=True)
    s.add_argument("--checks", nargs=3, required=True)
    a = p.parse_args(argv)
    try:
        read(a)
        return 0
    except (ValueError, OSError, KeyError) as e:
        print(f"FIRST DAY READ STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
