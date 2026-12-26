#!/usr/bin/env python3
"""Own-falls family (orders 17.20 D with 17.21 D): the seven training pools. CPU only.

arm   tilted new episodes without a fall     new falls                    every arm: the same old files and the same calm own files
e0    s2                                     s2, all 154
e1    START and 7101                         s2, all 154
e2    START and 7101                         5 of START and 5 of 7101
e2b   START and 7101                         5 + 5 others
e3    START and 7101                         10 + 10 = those of e2 and e2b
e4    START and 7101                         19 + 19 = the balanced choice of arm25 (go2_own_data_dose.py)
e5    START and 7101                         all, 77 + 77

The parts are those of go2_own_data_pool.py, unchanged: no new recording is read. The share of fall windows is not set here: the trainer's
--new-falls draws the same share in every arm, whatever the number of falls.
CHOICE  the 19 falls of each walker in arm25 are put in a random order with a fixed seed: 1 to 5 = e2, 6 to 10 = e2b, 1 to 10 = e3. So every size holds the
        smaller ones, and e2 and e2b share no fall. No model and no result is read.
CHECK   (also alone, the launcher runs it) the parent pools and the dose pools again; every arm holds exactly the planned files; its recordings are
        in the training list and none is a test recording (sha256; walker + seed + floor in the parent's check).

Usage: go2_own_falls_family.py make --dose DIR --out NEW          go2_own_falls_family.py check --out DIR
Exit: 0 done, 1 a rule failed or an error.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_own_data_dose as D  # noqa: E402
import go2_own_data_pool as P  # noqa: E402
need = P.need

ARMS = ("e0", "e1", "e2", "e2b", "e3", "e4", "e5")
OWN, FEW, ORDER = ("START", "7101"), 5, 5                                       # ORDER: this choice's own random stream beside P.SEED
FILES = ("segments/manifest.csv", "startup.json", "new.json", "manifest.json")


def plan(dose, name, walker, fall):
    """{arm: mask of its tilted new episodes}"""
    s2, balanced = walker == "s2", np.isin(name, json.loads((dose / "arm25/new.json").read_text())["tilted"])
    first, second = np.zeros(len(name), bool), np.zeros(len(name), bool)
    for i, w in enumerate(OWN):
        have = np.flatnonzero((walker == w) & fall & balanced)
        need(len(have) >= 2 * FEW, f"{w}: {len(have)} falls in the balanced choice, {2 * FEW} needed")
        order = np.random.default_rng([P.SEED, ORDER, i]).permutation(have[np.argsort(name[have])])
        first[order[:FEW]], second[order[FEW:2 * FEW]] = True, True
    rest, falls = ~s2 & ~fall, dict(e1=s2 & fall, e2=first, e2b=second, e3=first | second, e4=~s2 & fall & balanced, e5=~s2 & fall)
    return dict(e0=s2, **{arm: rest | m for arm, m in falls.items()})


def read(folder):
    return [ln.split(",") for ln in (folder / "segments/manifest.csv").read_text().split()[1:]]


def digests(out):
    return {f"{arm}/{f}": P.sha256(out / arm / f) for arm in ARMS for f in FILES}


def inputs(dose):
    """The dose pools and their parent, both checked; (parent folder, names, walkers, falls) of the tilted episodes."""
    with contextlib.redirect_stdout(io.StringIO()) as said:
        rc = D.main(["check", "--out", str(dose)])
    need(rc == 0, f"the dose pools are not as planned: {said.getvalue().strip().splitlines()[-1]}")
    pools = Path(json.loads((dose / "dose.json").read_text())["pools"])
    name, walker, c = D.table(pools)
    return pools, name, walker, c


def make(a):
    out, dose = Path(a.out), Path(a.dose).resolve()
    need(not out.exists(), f"{out} exists")
    pools, name, walker, c = inputs(dose)
    both = {arm: read(pools / arm) for arm in ("arm1", "arm2")}
    line = {r[0]: ",".join(r) for rs in both.values() for r in rs}
    where = {r[0]: (pools / arm / "segments" / f"{r[0]}.csv").resolve() for arm, rs in both.items() for r in rs}
    new2 = json.loads((pools / "arm2/new.json").read_text())
    manifest = {arm: json.loads((pools / arm / "manifest.json").read_text()) for arm in both}
    source = {k: v for m in manifest.values() for k, v in m["sources"].items()}
    new_source = {n.split("_env")[0] for n in [*name, *new2["calm"]]}
    for arm, m in plan(dose, name, walker, c[:, 0] > 0).items():
        d = out / arm
        (d / "segments").mkdir(parents=True)
        new = dict(calm=new2["calm"], tilted=name[m].tolist())
        names = [r[0] for r in both["arm2"] if r[0] not in set(new2["tilted"])] + new["tilted"]
        for n in names:
            (d / "segments" / f"{n}.csv").symlink_to(where[n])
        (d / "segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(line[n] for n in names)]) + "\n")
        (d / "startup.json").write_bytes((pools / "arm2/startup.json").read_bytes())
        (d / "new.json").write_text(json.dumps(new))
        used = {n.split("_env")[0] for part in new.values() for n in part}
        (d / "manifest.json").write_text(json.dumps(dict(sources={k: v for k, v in source.items() if k in used or k not in new_source}, split_check_ok=True,
                                                         split_check="go2_own_falls_family.py check", old=manifest["arm2"]["old"]), indent=1))
    (out / "family.json").write_text(json.dumps(dict(dose=str(dose), dose_sha256=P.sha256(dose / "dose.json"), files=digests(out), code_sha256=P.sha256(__file__)), indent=1))
    return check(a)


def check(a):
    out = Path(a.out)
    p = json.loads((out / "family.json").read_text())
    dose = Path(p["dose"])
    need(P.sha256(dose / "dose.json") == p["dose_sha256"], "the dose pools changed")
    pools, name, walker, c = inputs(dose)
    need(digests(out) == p["files"], "a file of the arms changed")
    parent, bad = json.loads((pools / "pools.json").read_text()), []
    train, test = {x["sha256"] for x in sum(parent["train"].values(), [])}, {x["sha256"] for x in parent["test"]}
    new2 = json.loads((pools / "arm2/new.json").read_text())
    old = {r[0]: r for r in read(pools / "arm2") if r[0] not in set(new2["tilted"])}
    same = {f"{n}.csv": (pools / "arm2/segments" / f"{n}.csv").resolve() for n in old}
    tilted = {n: pools / "parts" / ("tilted_s2" if w == "s2" else "tilted_own") / f"{n}.csv" for n, w in zip(name, walker)}
    print("arm  walker  episodes without a fall  falls    rows   10-20   20-30   30-45 deg")
    for arm, m in plan(dose, name, walker, c[:, 0] > 0).items():
        new, listed = json.loads((out / arm / "new.json").read_text()), read(out / arm)
        got = {f.name: f.resolve() for f in (out / arm / "segments").glob("*.csv") if f.name != "manifest.csv"}
        want = {**same, **{f"{n}.csv": tilted[n].resolve() for n in name[m]}}
        rows = {r[0]: int(r[1]) for r in listed}
        if got != want or new != dict(calm=new2["calm"], tilted=name[m].tolist()) or sorted(f"{r[0]}.csv" for r in listed) != sorted(want) \
                or any(r != old.get(r[0], r) for r in listed) or any(rows[n] != k for n, k in zip(name[m], c[m, 1]) if n in rows) \
                or (out / arm / "startup.json").read_bytes() != (pools / "arm2/startup.json").read_bytes():
            bad.append(f"{arm}: other files than planned")
        source = json.loads((out / arm / "manifest.json").read_text())["sources"]
        recordings = {n.split("_env")[0] for part in new.values() for n in part}
        if {x["sha256"] for x in source.values()} & test or not recordings <= set(source) or not {source[r]["sha256"] for r in recordings & set(source)} <= train:
            bad.append(f"{arm}: a test recording, or one that is not in the training list")
        for w in ("START", "7101", "s2"):
            q = m & (walker == w)
            if q.any():
                print(f"{arm:4s} {w:6s} {(c[q, 0] == 0).sum():24d} {c[q, 0].sum():6d} " + " ".join(f"{v:7d}" for v in c[q, 1:5].sum(0)))
    need(not bad, "; ".join(bad))
    print(f"FAMILY POOLS OK: {len(ARMS)} arms on the same {len(old)} old and calm files; no test recording; family "
          f"{hashlib.sha256(json.dumps(p['files'], sort_keys=True).encode()).hexdigest()[:12]}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    m, c = sub.add_parser("make"), sub.add_parser("check")
    m.add_argument("--dose", required=True)
    for x in (m, c):
        x.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        return dict(make=make, check=check)[a.mode](a)
    except (ValueError, OSError, KeyError) as e:
        print(f"FAMILY POOLS STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
