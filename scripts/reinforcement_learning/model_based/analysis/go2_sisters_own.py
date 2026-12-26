#!/usr/bin/env python3
"""The simulator half of START's sisters (W2, orders 17.20 E, 17.21 G row 109): every sister alone from its own falls, 0.5 s before, 50 steps, 16 runs in
the simulator and five copies in H24, as for START (go2_start_own_falls.py). CPU only; go2_queue_jobs.sh runs go2_same_moments_sim.py between the two parts.

  pick  --base DIR --restore DIR --out NEW     the starts of all 18 recordings of go2_sisters.py (SISTERS_FIRST_ROUND=4: of the 18 more) (all must be there, and the restore check must say PASS)
  score --pick DIR --sim DIR --tools DIR --h24 PT --norm NPZ --out NEW

THE RECORDINGS ARE TEST ONLY, FOR EVER.
READING  the table of 17.19 B (go2_sisters.own_reading, unchanged) with the shares measured here. A sister counts only with at least 20 usable falls AND if it
         falls in at least 50 % of its simulator runs. The gap, model minus simulator, stands beside every share.
Difference from the model half of go2_sisters.py: the first sensor reading and first action are those of the simulator runs, as for START; there they came from
the recording. So the two shares of a sister can differ a little.
Exit: as go2_same_moments.py (0 done, 1 failure, 2 refused, 3 gate).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_sisters as g  # noqa: E402
import go2_start_own_falls as of  # noqa: E402
sm, st, need = of.sm, of.st, of.need

KIND = of.KINDS[0]
REAL = 0.50                                                                    # share of simulator runs that must fall


def pick(a):
    st.allowed(a.base)
    sm.restore_passed(a.restore)
    done = g.finished(a.base)
    want = [f"{t}_r{k + 1}" for t in g.WALKERS for k in g.rounds()]
    need(sorted(done) == sorted(want), f"{len(done)} of {len(want)} recordings of the sisters are finished; missing: {sorted(set(want) - set(done))}")
    out, files, table, counts, seconds = Path(a.out), [], [], {t: {} for t in g.WALKERS}, 0
    out.mkdir(parents=True)
    for name in want:
        d, walker = done[name], name[:-3]
        w = json.loads((d.parent / "list.json").read_text())["walkers"][name]
        tr, sha = g.check(d, w)
        need(sha == json.loads((d / "summary.json").read_text())["trace_sha256"], f"{d}: another file than at its check")
        seconds += tr["done"].size * 0.02
        with np.load(d / "trace.npz", allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            picks, n = of.select(tr, 0.02)
            picks = [p for p in picks if p[0] == KIND]
            rows = sm.rows_of(z, picks, name) if picks else None
        counts[walker] = {k: counts[walker].get(k, 0) + v for k, v in n.items()}
        if not picks:
            continue
        with np.load(d / "constants.npz", allow_pickle=False) as z:
            rows.update({c: z[c] for c in sm.CONSTANTS})
        meta["moments"] = dict(name=name, floor="x0.30", trace_sha256=sha, steps=sm.STEPS, runs=sm.RUNS, seed=None,
                               walkers=dict(own=dict(name=walker, path=w["checkpoint"], sha256=w["checkpoint_sha256"])))
        f = out / f"{name}.npz"
        np.savez_compressed(f, **rows, metadata=json.dumps(meta))
        files.append(dict(name=name, file=f.name, sha256=st.sha(f), trace_sha256=sha, floor="x0.30", falls=n["used"], moments=len(picks), counts=n))
        table += [dict(id=str(i), kind=str(k)) for i, k in zip(rows["moment_id"], rows["group"])]
    need(files, "no usable fall", ValueError)
    tmp = out / "moments.tmp"
    tmp.write_text(json.dumps(dict(use=g.USE, runs=sm.RUNS, steps=sm.STEPS, files=files, moments=table, counts=counts, seconds=seconds,
                                   tool_sha256=st.sha(sm.__file__), own_tool_sha256=st.sha(__file__)), indent=1))
    tmp.rename(out / "moments.json")                                           # whole or not there: this file says that the starts are chosen
    for t, n in counts.items():
        print(f"  {t}: {n}")
    print(f"MOMENTS {len(table)} in {len(files)} recordings, sha256 {st.sha(out / 'moments.json')[:12]}")
    return 0


def results(d):
    walker = np.array([str(i).split("_r")[0] for i in d["id"]])
    table = {t: of.compare(d, walker == t) if (walker == t).any() else None for t in g.WALKERS}
    counts = {t: x is not None and x["moments"] >= g.OWN_FALLS and x["sim"]["own"]["p"] >= REAL - 1e-9 for t, x in table.items()}
    return dict(table=table, counts=counts,
                reading=g.own_reading({t: dict(own=dict(used=x["moments"], share=[x["model"]["own"]["p"]])) for t, x in table.items() if counts[t]}))


def text(res, listed):
    f = lambda v: f"{100 * v['p']:4.0f} [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}]"
    T = ["START'S SISTERS FROM THEIR OWN FALLS, 0.5 s before, 50 steps, x0.30. TEST ONLY recordings. Fall: model = tilt over 60 deg or its own stop; "
         "simulator = its own rule. % [95 %, whole episodes]. START, the same way: simulator 94, model 4, gap -90",
         "walker | usable of all falls | simulator | model H24 | gap, model minus simulator, points || tilt reaches 45 deg: simulator, model, gap | counts"]
    for t, x in res["table"].items():
        n = listed["counts"][t]
        if x is None:
            T.append(f"  {t} | 0 of {n.get('falls', 0)} | NO USABLE FALL | does not count")
            continue
        s = {k: x[k]["own"] for k in ("sim", "model", "gap", "sim45", "model45", "gap45")}
        why = "yes" if res["counts"][t] else f"NO, under {g.OWN_FALLS} usable falls" if x["moments"] < g.OWN_FALLS else "NO, it falls again in under 50 % of the simulator runs"
        T.append(f"  {t} | {x['moments']} of {n['falls']} | {f(s['sim'])} | {f(s['model'])} | {f(s['gap'])} || {f(s['sim45'])} | {f(s['model45'])} | {f(s['gap45'])} | {why}")
    falls = sum(n.get("falls", 0) for n in listed["counts"].values())
    return T + ["READING of 17.19 B, only walkers that count: " + res["reading"],
                "FIVE NUMBERS (17.21 H): (1) falls shown by the model: column 'model'; (2) real falls in the simulator: column 'simulator'; (3) normal walking kept: "
                "not measured, H24 is unchanged; (4) other walkers: this table is about six of them; (5) cost: "
                f"{listed['seconds'] / 60:.0f} robot minutes and {falls} falls, test only"]


def score(a):
    listed = json.loads((Path(st.allowed(a.pick)) / "moments.json").read_text())
    need(listed["own_tool_sha256"] == st.sha(__file__), "the starts were chosen by another version of this file")
    sm.text = lambda res: text(res, listed)
    return sm.score(a)


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="mode", required=True)
    for mode, names in (("pick", ("base", "restore")), ("score", ("pick", "sim", "tools", "h24", "norm"))):
        s = sub.add_parser(mode)
        for n in (*names, "out"):
            s.add_argument(f"--{n}", required=True)
    a = pa.parse_args(argv)
    keep, keep_of = {k: getattr(sm, k) for k in ("WALKERS", "BEFORE", "KINDS", "results", "text")}, of.WALKERS
    vars(sm).update(WALKERS=("own",), BEFORE=(KIND,), KINDS=(KIND,), results=results)
    of.WALKERS = ("own",)
    try:
        need(st.sha(sm.__file__).startswith(of.SM_SHA), f"go2_same_moments.py is not {of.SM_SHA}")
        need(not Path(st.allowed(a.out)).exists(), f"{a.out} exists")
        return dict(pick=pick, score=score)[a.mode](a)
    except Exception as e:                                                    # as go2_same_moments.main()
        code = {"Refuse": 2, "Gate": 3}.get(type(e).__name__, 1)
        print(f"sisters, own falls: {'REFUSED' if code == 2 else 'GATE' if code == 3 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    finally:
        vars(sm).update(keep)
        of.WALKERS = keep_of


if __name__ == "__main__":
    sys.exit(main())
