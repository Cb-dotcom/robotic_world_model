#!/usr/bin/env python3
"""T36 secondary descriptive report (#32): falls and exposure by phase per study (T28, T32 separately and pooled), per arm
and per block (policy tag), from EXISTING evaluation cells, using go2_cmd_exposure.cell() unchanged. Read-only, stdlib.

Phases (20 s episodes, 10 s commands): FIRST-COMMAND phase = from the episode start (spawn) until the first command change
at step 499/500 (not 'immediately after reset': it lasts up to 10 s); CHANGE phase = after that change until the episode
ends. Per group: falls and exposure by go2_cmd_exposure.BINS_S, falls per episode start, falls per observed command
transition (and per observed + rebuilt), falls per 1000 s of phase exposure, ambiguous and rebuilt transitions separately,
and where in the first-command phase falls happen (step histogram, 25-step bins = 0.5 s).
Usage: go2_cmd_exposure_report.py --study NAME=<folder> [--study ...] --out <new folder>
  each study folder is searched recursively for eval/f*/*_cmd*_s*/ cells. Exit 0; 2 refused.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_cmd_exposure as ce  # noqa: E402

FIRST_BINS = list(range(0, 525, 25))          # steps; first-command phase ends at step 499/500


def arm_of(tag):
    m = re.match(r"([A-Za-z]+)", tag)
    return m.group(1) if m else tag


def summary(v):
    f_s, f_c = sum(v["falls"]["start"]), sum(v["falls"]["change"])
    e_s, e_c = sum(v["exposure"]["start"]), sum(v["exposure"]["change"])
    tr_o, tr_r = v["transitions_observed"], v["reconstructed_timeouts"]
    hist = [sum(a < x <= b for x in v["start_fall_steps"]) for a, b in zip(FIRST_BINS, FIRST_BINS[1:])]
    return dict(falls=v["falls_total"], exposure_s=v["exposure_s"], episodes=v["episodes"],
                first_phase=dict(falls=f_s, exposure_s=e_s, per_1000s=1000 * f_s / e_s if e_s else None,
                                 per_start=f_s / v["episodes"] if v["episodes"] else None, falls_by_bin=v["falls"]["start"],
                                 exposure_by_bin=v["exposure"]["start"], fall_step_hist_25=hist),
                change_phase=dict(falls=f_c, exposure_s=e_c, per_1000s=1000 * f_c / e_c if e_c else None,
                                  transitions_observed=tr_o, transitions_rebuilt=tr_r,
                                  per_observed_transition=f_c / tr_o if tr_o else None,
                                  per_transition_incl_rebuilt=f_c / (tr_o + tr_r) if tr_o + tr_r else None,
                                  falls_by_bin=v["falls"]["change"], exposure_by_bin=v["exposure"]["change"]),
                ambiguous=v["ambiguous"], bins_s=ce.BINS_S)


def line(k, s):
    fp, cp = s["first_phase"], s["change_phase"]
    r = lambda x, d=3: "n/a" if x is None else f"{x:.{d}f}"
    return (f"{k}: {s['falls']} falls / {s['exposure_s']:.0f} s, {s['episodes']} starts | FIRST-COMMAND {fp['falls']} falls / "
            f"{fp['exposure_s']:.0f} s = {r(fp['per_1000s'], 2)} per 1000 s, {r(fp['per_start'], 4)} per start, by bin {fp['falls_by_bin']} | "
            f"CHANGE {cp['falls']} / {cp['exposure_s']:.0f} s = {r(cp['per_1000s'], 2)} per 1000 s, {r(cp['per_observed_transition'], 4)} per "
            f"observed transition ({cp['transitions_observed']}), {r(cp['per_transition_incl_rebuilt'], 4)} incl. {cp['transitions_rebuilt']} rebuilt, "
            f"by bin {cp['falls_by_bin']} | ambiguous {s['ambiguous']['episodes']} episodes / {s['ambiguous']['falls']} falls")


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--study", action="append", required=True, help="NAME=folder")
    a.add_argument("--out", required=True)
    x = a.parse_args(argv)
    out = Path(x.out)
    if out.exists():
        print(f"T36 REPORT: REFUSED ({out} exists)")
        return 2
    G, problems, cells = {}, [], {}
    for spec in x.study:
        name, folder = spec.split("=", 1)
        found = sorted(p.parent for p in Path(folder).glob("**/eval/f*/*_cmd*_s*/episodes.csv"))
        cells[name] = len(found)
        for c in found:
            tag, f = c.name.split("_cmd")[0], c.parent.name
            n0, tmp = len(problems), ce.new()
            ce.cell(c, tmp, problems)
            if len(problems) != n0:
                continue
            sub = c.parent.parent.parent.name                                    # launch sub-folder (r1, r1_off, ...)
            for key in (f"pooled@{f}", f"{name}@{f}", f"{name}:{arm_of(tag)}@{f}", f"{name}:{sub}:{tag}@{f}"):
                ce.merge(G.setdefault(key, ce.new()), tmp)
    res = dict(cells=cells, problems=problems, first_bins_steps=FIRST_BINS, groups={k: summary(v) for k, v in G.items()},
               note="descriptive; not part of any registered rule; T28 cells predate the review's windows, T32's do not")
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(res, indent=1))
    order = sorted(G, key=lambda k: (k.count(":"), k))
    L = [f"T36 EXPOSURE REPORT (descriptive): cells {cells}; bins {ce.BINS_S} s; first-command step histogram bins of 25 steps"]
    L += [line(k, res["groups"][k]) for k in order]
    L += [f"  first-command fall steps {k}: {res['groups'][k]['first_phase']['fall_step_hist_25']}" for k in order if k.count(":") == 1]
    L += [f"  PROBLEM {p}" for p in problems]
    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"T36 REPORT {'OK' if not problems else 'WITH PROBLEMS'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
