#!/usr/bin/env python3
"""Own-falls family (orders 17.20 D, 17.21 D): the readout of the fits of step_c_fits.sh e0 to e5. CPU only; writes only --out (a new folder).

Every number is the one of go2_own_data_read.py (its functions, unchanged): kept, recovery and walking error, stops, alone from the same moments, START
alone from its own falls. The test recordings are those of the parent pools; 7102 and 7104 come with --more-test. Arms that are not fitted are named and left out.

READING, one seed, a sign and no verdict, fixed before any fit. "kept" = mean of START and 7101 on their test falls:
  e5 minus e1    +0.20 or more: own falls add much beyond own recoveries, at an equal share of fall windows. Under +0.05: they add little. Between: not decided
  e1 minus e0    what own recoveries bring: number and interval only
  e5 minus e0    printed, no reading (recoveries and falls change together)
  e2 against e2b how much the choice of the falls matters: number and interval only
  THREE SEEDS    (17.22 A) e5 minus e1, +0.20 or more in 3 of 3: own falls add much; under +0.05 in 3 of 3: they add little; else not decided
  size for goal 3 = the smallest number of falls within 0.10 of e5; with two draws of 5 both must be within
LEARNED BY HEART (17.22 A): kept on the new falls each arm was trained on, beside kept on the test falls of the same walkers. No verdict.
"Falls alone" and "false stops" of e2, e2b, e3 and e4 get no reading against e5: their stop calibration saw fewer falls.
Exit: 0 done, 1 error.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_own_data_read as R  # noqa: E402
import go2_own_falls_family as fam  # noqa: E402
P = R.P

MUCH, LITTLE, NEAR = 0.20, 0.05, 0.10
SIZES = ((5, ("e2", "e2b")), (10, ("e3",)), (19, ("e4",)), (77, ("e5",)))
ci = lambda v: "{:+.2f} [{:+.2f}, {:+.2f}]".format(v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))
iv = lambda v: "{:.2f} [{:.2f}, {:.2f}]".format(v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))
points = lambda v: f"{100 * v['sim']['p']:.0f} / {100 * v['model']['p']:.0f} / {100 * v['gap']['p']:+.0f} [{100 * v['gap']['ci'][0]:+.0f}, {100 * v['gap']['ci'][1]:+.0f}]"


def reading(kept):
    """{arm: kept, mean of START and 7101, [value, resamples]} of one seed -> lines"""
    out, eps = [], 1e-9

    def pair(a, b, say):
        if a in kept and b in kept:
            d = kept[a] - kept[b]
            out.append(f"{a} minus {b}: {ci(d)}{say(d[0])}")
        else:
            out.append(f"{a} minus {b}: not fitted yet: {', '.join(x for x in (a, b) if x not in kept)}")
    pair("e5", "e1", lambda d: " -> " + ("own falls add much beyond own recoveries, at an equal share of fall windows" if d >= MUCH - eps
                                         else "own falls add little beyond own recoveries" if d < LITTLE - eps else "not decided") + " (one seed: a sign, no verdict)")
    pair("e1", "e0", lambda d: " (what own recoveries bring; no reading)")
    pair("e5", "e0", lambda d: " (recoveries and falls change together; no reading)")
    pair("e2", "e2b", lambda d: " (how much the choice of 5 falls matters; no reading)")
    if "e5" not in kept:
        return [*out, "size for goal 3: not fitted yet: e5"]
    missing = []
    for n, arms in SIZES:
        have = [a for a in arms if a in kept]
        missing += [a for a in arms if a not in kept]
        if have and all(kept[a][0] >= kept["e5"][0] - NEAR - eps for a in have):
            out.append(f"size for goal 3: {n} falls for each walker is the smallest number within {NEAR:.2f} of e5 (one seed: a sign, no verdict)"
                       + (f"; not fitted yet: {', '.join(missing)}" if missing else ""))
            break
    return out


def three(diff):
    """{seed: e5 minus e1} -> the line of the main comparison"""
    if len(diff) < 3:
        return f"MAIN COMPARISON, e5 minus e1: no verdict yet, 3 seeds needed, {len(diff)} there"
    v, eps = list(diff.values()), 1e-9
    return ("MAIN COMPARISON, e5 minus e1 (" + ", ".join(f"{s} {x:+.2f}" for s, x in diff.items()) + "): "
            + ("own falls add much beyond own recoveries, at an equal share of fall windows" if min(v) >= MUCH - eps
               else "own falls add little beyond own recoveries" if max(v) < LITTLE - eps else "not decided"))


def trained_falls(family, arm):
    """{walker: its new falls in the pool of this arm}: pieces cut as on the test falls (52 rows or more)."""
    d, sets = family / arm, {}
    for n in json.loads((d / "new.json").read_text())["tilted"]:
        f = d / "segments" / f"{n}.csv"
        if float(f.read_text().rstrip().rsplit(",", 1)[1]) > 0.5:
            w = next(w for w in P.WALKERS if n.startswith(f"{w}s"))
            sets.setdefault(w, R.Set()).add(R.up.episodes(str(f)), n, ("fall",))
    return {w: x for w, x in ((w, x.pack()) for w, x in sets.items()) if "fall" in x}


def own_part(family, arm):
    """{walker: (its falls, robot minutes of its new episodes)}, START and 7101."""
    d = family / arm
    steps = {r[0]: int(r[1]) for r in fam.read(d)}
    new = json.loads((d / "new.json").read_text())
    last = lambda n: float((d / "segments" / f"{n}.csv").read_text().rstrip().rsplit(",", 1)[1])
    return {w: (sum(last(n) > 0.5 for n in new["tilted"] if n.startswith(f"{w}s")), sum(steps[n] for v in new.values() for n in v if n.startswith(f"{w}s")) * 0.02 / 60) for w in R.WALKERS}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--fits", "--family", "--h24", "--norm", "--out"):
        p.add_argument(x, required=True)
    p.add_argument("--same-moments", default=None, help="folder of the finished same-moments test (pick, sim)")
    p.add_argument("--start-own-falls", default=None, help="folder of the finished test from START's own falls (pick, sim)")
    p.add_argument("--tools", default=None, help="folder of t31_rekap.py, for the two above")
    p.add_argument("--more-test", action="append", default=[], help="another walker: name=recordings (npz, x0.30, test only)")
    a = p.parse_args(argv)
    out, family = Path(a.out), Path(a.family)
    if out.exists():
        raise SystemExit(f"{out} exists")
    if (a.same_moments or a.start_own_falls) and not a.tools:
        raise SystemExit("--same-moments and --start-own-falls need --tools")
    import torch
    import go2_g0_replay as rp
    import go2_stop_retrain as sr
    from go2_d2_qualify import probe_episodes
    torch.set_num_threads(int(R.os.environ.get("OMP_NUM_THREADS", 2)))
    dose = Path(json.loads((family / "family.json").read_text())["dose"])
    pools = json.loads((Path(json.loads((dose / "dose.json").read_text())["pools"]) / "pools.json").read_text())
    more = {w: [P.identity(f) for f in src.split(",")] for w, src in (x.split("=", 1) for x in a.more_test)}
    if set(more) & set(P.WALKERS):
        raise SystemExit("--more-test: START, 7101 and s2 come from the pools")
    P.separate(sum(pools["train"].values(), []), pools["test"] + sum(more.values(), []))
    if any(abs(r["floor"] - P.FLOOR) > 1e-6 for r in sum(more.values(), [])):
        raise SystemExit(f"--more-test: only recordings on x{P.FLOOR}")

    paths = {"H24": a.h24}
    for f in sorted(Path(a.fits).glob("e*_s*/stop/reload_ok")):
        d = f.parents[1]
        rec, arm = json.loads((d / "wm.pt.pilot.json").read_text()), d.name.split("_s")[0]
        if arm not in fam.ARMS or rec["draws_only"] or not rec["new_falls"] or rec["new_segments_sha256"] != P.sha256(family / arm / "new.json"):
            raise SystemExit(f"{d.name} was not fitted on these pools")
        paths[d.name] = str(d / "stop/wm_stop.pt")
    seeds = sorted({n.split("_s")[1] for n in paths if n != "H24"})
    if not seeds:
        raise SystemExit("no finished fit")
    models = {}
    for n, path in paths.items():
        sd, hist, norm, _ = rp.load_model(path, a.norm, "cpu")
        if hist != R.H:
            raise SystemExit(f"{path}: history {hist}")
        models[n] = sd, norm

    who, data, stop = {h: w for w, h in P.WALKERS.items()}, {}, {}
    listed = [(who.get(r["checkpoint_sha256"][:12]), r) for r in pools["test"] if abs(r["floor"] - P.FLOOR) < 1e-6] + [(w, r) for w, rs in more.items() for r in rs]
    for w, r in listed:                                                                # one recording in memory at a time
        if w is None:
            continue
        if P.sha256(r["path"]) != r["sha256"]:
            raise SystemExit(f"{r['path']} changed")
        data.setdefault(w, R.Set()).add(R.up.episodes(r["path"]), r["sha256"][:12])
        for n, (sd, norm) in models.items():
            stop[n, w] = stop.get((n, w), 0) + R.stops(sd, norm, r["path"], sr, probe_episodes)
    data = {w: d.pack() for w, d in data.items()}
    if any("fall" not in data.get(w, {}) for w in P.WALKERS):
        raise SystemExit("START, 7101 or s2 has no usable test fall")
    S = {n: {w: R.score(sd, norm, d) for w, d in data.items()} for n, (sd, norm) in models.items()}
    heart = {arm: trained_falls(family, arm) for arm in fam.ARMS if any(n.split("_s")[0] == arm for n in paths)}
    H = {n: {w: R.score(sd, norm, d)["kept"] for w, d in heart[n.split("_s")[0]].items()} for n, (sd, norm) in models.items() if n != "H24"}
    alone = R.same_moments(paths, a.same_moments, a.tools, a.norm, out) if a.same_moments else {}
    start = R.start_own(paths, a.start_own_falls, a.tools, a.norm, out) if a.start_own_falls else {}

    own = {arm: own_part(family, arm) for arm in fam.ARMS if any(n.split("_s")[0] == arm for n in paths)}
    walkers = [*R.WALKERS, "s2", *more]
    T = ["OWN-FALLS FAMILY, test recordings only. Models: " + ", ".join(f"{n} {P.sha256(x)[:12]}" for n, x in paths.items()),
         "test pieces, falls / recoveries / walking: " + ", ".join(f"{w} " + " / ".join(str(len(data[w][k]["S"])) if k in data[w] else "0" for k in R.KINDS) for w in walkers)]
    E = []
    for s in seeds:
        names = ["H24", *(f"{arm}_s{s}" for arm in fam.ARMS if f"{arm}_s{s}" in paths)]
        for w in walkers:
            mine = w in R.WALKERS
            T.append(f"{w}, seed {s}" + ("" if mine else ", tips too much if 'kept minus H24' is above 0") + ": " + ("its own falls | " if mine else "") + "kept [95 %]" + ("" if mine else " | kept minus H24")
                     + " | recovery error (deg), x H24 | walking error (deg), x H24 | false stops on episodes without a fall, falls detected | falls alone (points), simulator / model / difference"
                     + (", from its own falls" if w == "START" else ""))
            for n in names:
                x, v = S[n][w], stop[n, w]
                one = start.get(n) if w == "START" else alone.get(n, {}).get(w)
                T.append(f"  {n:10s} " + (f"{own[n.split('_s')[0]][w][0] if n != 'H24' else 0:3d} | " if mine else "") + iv(x["kept"]) + ("" if mine else " | " + ci(x["kept"] - S["H24"][w]["kept"])) + " | "
                         + " | ".join(f"{iv(x[k])}, x {iv(x[k] / S['H24'][w][k])}" if k in x else "none" for k in ("recovery", "walking"))
                         + f" | {v[2] / max(v[3], 1):.3f}, {v[0] / max(v[1], 1):.2f} | " + (points(one) if one else "not given"))
        kept = {n.split("_s")[0]: np.mean([S[n][w]["kept"] for w in R.WALKERS], 0) for n in names[1:]}
        E.append(f"KEPT, mean of START and 7101, seed {s}: " + ", ".join(f"{arm} {iv(v)}" for arm, v in kept.items()))
        E += [f"READING seed {s}: {x}" for x in reading(kept)]
    T.append("LEARNED BY HEART? Kept [95 %] on the new falls the model was TRAINED on | on the TEST falls of the same walker | pieces trained / test. High on trained and low on test = too few different falls, not 'falls do not help'")
    T += [f"  {n:10s} {w}: {iv(v)} | {iv(S[n][w]['kept'])} | {len(heart[n.split('_s')[0]][w]['fall']['S'])} / {len(data[w]['fall']['S'])}" for n, x in H.items() for w, v in x.items()]
    T.append("Falls alone and false stops of e2, e2b, e3, e4: no reading against e5 (their stop calibration saw fewer falls)")
    pair = {s: float(np.mean([S[f"e5_s{s}"][w]["kept"][0] - S[f"e1_s{s}"][w]["kept"][0] for w in R.WALKERS])) for s in seeds if f"e5_s{s}" in S and f"e1_s{s}" in S}
    E.append(three(pair))
    T.append("OWN DATA IN THE POOL, not the cost of collecting it (robot minutes in the chosen episodes, falls): "
             + "; ".join(f"{arm} " + ", ".join(f"{w} {m:.0f} min, {n} falls" for w, (n, m) in v.items()) for arm, v in own.items()))
    print("\n".join(T + E))
    out.mkdir(parents=True, exist_ok=True)
    num = lambda v: [float(v[0]), *(float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5]))]
    (out / "own_falls.json").write_text(json.dumps(dict(models={n: dict(path=x, sha256=P.sha256(x)) for n, x in paths.items()}, reading=E, alone=alone, start_own_falls=start,
        numbers={n: {w: {k: num(v) for k, v in d.items()} for w, d in x.items()} for n, x in S.items()}, trained_falls={n: {w: num(v) for w, v in x.items()} for n, x in H.items()}, stops={f"{n}|{w}": v.tolist() for (n, w), v in stop.items()}, own=own,
        family_sha256=P.sha256(family / "family.json"), tool_sha256=P.sha256(__file__)), indent=1))
    (out / "own_falls.txt").write_text("\n".join(T + E) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
