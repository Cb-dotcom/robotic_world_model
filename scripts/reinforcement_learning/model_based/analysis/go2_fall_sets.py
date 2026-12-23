#!/usr/bin/env python3
"""Two fall sets from Go2 recordings (E5): set A chooses the model, set B is opened once. CPU, read only on recordings.

FAMILY = training lineage: the last ancestor in go2_walker_families.json (parent = the walker whose weights PPO started
from). So D7 and U8 are one family, and so are D7, D3, H24A and s2: all of them were trained from s2.
A recording names its walker by the checkpoint sha256 in its own metadata, never by its file name.

build refuses (exit 2, nothing written):
  a family on both sides; a recording (or branches of a recording) that a scored model, or a model it was refitted from,
  was fitted or stop-calibrated on; endings of one start, or a recording and its own branches, on different sides; a
  recording given twice; an unknown checkpoint or model; fewer than 150 falls or 3 families with falls in either set; a
  path that contains t15, holdout, sealed or anymal.
FALL = an episode that ends by physical termination and not by time-out (go2_friction_shift). Endings of one start count as
ONE fall towards the 150; the raw number is printed beside it.
SEAL: set_b/SEAL.json holds the sha256 of set B's fall list and of its recordings. open-b (or open_b) checks them, writes
set_b/OPENED.json first and returns the fall list; a second opening is refused. The seal's own hash is printed by build:
put it into the run log, it shows if the set was built again.
  shortcut: the seal is a record, not a lock: whoever deletes OPENED.json or reads the recordings directly gets past it.
  Keep set B's recordings in a folder that no other script gets.

Usage:
  go2_fall_sets.py table                       families, and if 3 + 3 are possible with what is recorded
  go2_fall_sets.py table --recordings R ...    falls of each family in these recordings (the report if 3 + 3 fails)
  go2_fall_sets.py build --a R ... --b R ... --models M ... --out NEW
  go2_fall_sets.py open-b OUT --model M --reason "..."
Open points (simplest reading taken): the orders name only D7 and U8 as one family; the same reason joins everything that
starts from s2. Two seeds of one recipe from scratch are two families. A scored model may have seen OTHER recordings of a
set's family; build prints this and does not refuse it.
Exit: 0 done; 2 refused.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from go2_friction_shift import episodes  # noqa: E402
from pre_reset_transitions import sha256, validate_trace  # noqa: E402

REGISTRY = HERE / "go2_walker_families.json"
MIN_FALLS, MIN_FAMILIES = 150, 3
FORBIDDEN = re.compile(r"t15|holdout|sealed|anymal", re.I)


class Refused(ValueError):
    pass


def need(ok, why):
    if not ok:
        raise Refused(why)


def safe(path):
    for p in (str(path), str(Path(path).resolve())):
        need(not FORBIDDEN.search(p), f"{p}: t15, holdout, sealed and anymal paths are never read")
    return Path(path)


def chain(table, name):
    """[name, parent, ..., root]."""
    out = []
    while name is not None:
        need(name in table, f"{name} is not in the family table: add it with its parent")
        need(name not in out, f"the family table has a loop at {name}")
        out.append(name)
        name = table[name].get("parent")
    return out


def walker_of(reg, sha):
    hits = [n for n, w in reg["walkers"].items() if w.get("checkpoint_sha256") and sha.startswith(w["checkpoint_sha256"])]
    need(len(hits) == 1, f"checkpoint {sha[:12]} matches {hits or 'no walker'} in the family table: add it with its parent")
    return hits[0]


def read(path, reg):
    """One recording: who walked, where its starts come from, and its falls."""
    path = safe(path)
    with np.load(path) as f:
        tr = {k: f[k] for k in f.files}
    meta = validate_trace(tr)
    need("anymal" not in str(meta.get("robot", "")).lower() + str(meta.get("task", "")).lower(), f"{path}: ANYmal recording")
    sha, walker = sha256(path), walker_of(reg, meta["checkpoint_sha256"])
    origin = meta["branch"]["base_trace_sha256"] if "branch" in meta else sha
    falls = []
    for n, s, e, finished in episodes(tr["done"]):
        if finished and tr["terminated"][e, n] and not tr["time_out"][e, n]:
            c = meta["columns"][n] if "branch" in meta else None
            falls.append(dict(env=int(n), first=int(s), last=int(e),
                              start=f"{origin[:12]}:{c['robot']}:{c['start']}" if c else f"{origin[:12]}:env{n}:row{s}"))
    return dict(path=str(path.resolve()), sha256=sha, origin=origin, seed=meta["seed"], walker=walker,
                family=chain(reg["walkers"], walker)[-1], falls=falls)


def counts(recs):
    """{family: [distinct starts that fell, raw falls]}."""
    return {f: [len({x["start"] for r in recs if r["family"] == f for x in r["falls"]}),
                sum(len(r["falls"]) for r in recs if r["family"] == f)] for f in sorted({r["family"] for r in recs})}


def trained_on(reg, models):
    """{(family, recording seed)} of the scored models and every model they were refitted from."""
    need(models, "name the scored models")
    return {(t["family"], s): m for name in models for m in chain(reg["models"], name)
            for t in reg["models"][m]["trained_on"] for s in t["seeds"]}


def check(a, b, reg, models):
    every, seen = a + b, trained_on(reg, models)
    twice = [k for k, n in Counter(r["sha256"] for r in every).items() if n > 1]
    need(not twice, f"recording given twice: {[k[:12] for k in twice]}")
    # origins first: a branch shares its family with its parent only if the same walker acted in both
    both = {r["origin"] for r in a} & {r["origin"] for r in b}
    need(not both, f"endings of one start on different sides (parent recording {sorted(x[:12] for x in both)})")
    both = {r["family"] for r in a} & {r["family"] for r in b}
    need(not both, f"family on both sides: {sorted(both)}")
    for r in every:
        k = (r["family"], r["seed"])
        need(k not in seen, f"{r['path']} (walker {r['walker']}, seed {r['seed']}): model {seen.get(k)} was trained on it")
    for name, recs in (("A", a), ("B", b)):
        c = counts(recs)
        n, fam = sum(x[0] for x in c.values()), sum(x[0] > 0 for x in c.values())
        need(n >= MIN_FALLS and fam >= MIN_FAMILIES,
             f"set {name} has {n} falls from {fam} families; {MIN_FALLS} and {MIN_FAMILIES} are needed. Report each family alone: {c}")
    return sorted({r["family"] for r in every} & {f for f, _ in seen})


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=1)
    path.chmod(0o444)


def build(a, b, models, out, reg):
    out = safe(out)
    need(not out.exists(), f"{out} exists")
    a, b = [read(p, reg) for p in a], [read(p, reg) for p in b]
    known = check(a, b, reg, models)
    for name, recs in (("set_a", a), ("set_b", b)):
        (out / name).mkdir(parents=True)
        write(out / name / "falls.json", dict(recordings=recs))
    write(out / "set_b" / "SEAL.json", dict(
        falls_sha256=sha256(out / "set_b" / "falls.json"), recordings={r["path"]: r["sha256"] for r in b}, models=sorted(models),
        tool_sha256=sha256(__file__)))
    return counts(a), counts(b), known, sha256(out / "set_b" / "SEAL.json")


def open_b(out, model, reason):
    """The one opening of set B: hashes are checked first (a changed file does not use up the opening), then logged."""
    folder = safe(out) / "set_b"
    seal = json.loads((folder / "SEAL.json").read_text())
    need(model in seal["models"], f"{model} is not one of the models the sets were checked for: {seal['models']}")
    need(reason.strip(), "give the reason for the opening")
    need(sha256(folder / "falls.json") == seal["falls_sha256"], "set B's fall list was changed after the seal")
    for p, h in seal["recordings"].items():
        need(sha256(safe(p)) == h, f"{p} was changed after the seal")
    try:
        write(folder / "OPENED.json", dict(opened_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), model=model,
                                           reason=reason, seal_sha256=sha256(folder / "SEAL.json")))
    except FileExistsError:
        raise Refused(f"set B was opened before: {(folder / 'OPENED.json').read_text()}") from None
    return json.loads((folder / "falls.json").read_text())["recordings"]


def table(reg, recs=()):
    W, L = reg["walkers"], []
    for root in [n for n in W if chain(W, n)[-1] == n]:
        members = [n for n in W if chain(W, n)[-1] == root]
        L.append(f"FAMILY {root}: {len(members)} entries")
        for n in members:
            w = W[n]
            rec = "; recorded " + ", ".join(f"seed {s}: {'?' if k is None else k}" for s, k in w["recorded_falls"].items()) \
                if w.get("recorded_falls") else ""
            L.append(f"  {n} <- {w.get('parent') or 'from scratch'}; falls {w['falls']}{rec} [{w['source']}]"
                     + (f" ({w['note']})" if w.get("note") else ""))
    have = sorted({chain(W, n)[-1] for n, w in W.items() if any((w.get("recorded_falls") or {}).values())})
    could = sorted(n for n, w in W.items() if w.get("candidate") and n not in have)
    want = 2 * MIN_FAMILIES
    L.append(f"{MIN_FAMILIES} + {MIN_FAMILIES} FAMILIES {'POSSIBLE' if len(have) >= want else 'NOT POSSIBLE'} with the recordings listed: "
             f"{len(have)} of {want} families have recorded falls ({', '.join(have)}); {max(0, want - len(have))} missing. "
             f"From-scratch walkers without a fall recording: {', '.join(could)}")
    if recs:
        L += [f"  {f}: {n} falls from different starts ({raw} endings)" for f, (n, raw) in counts(recs).items()]
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--families", type=Path, default=REGISTRY)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--recordings", nargs="+", default=[])
    q = sub.add_parser("build")
    for k in ("--a", "--b", "--models"):
        q.add_argument(k, nargs="+", required=True)
    q.add_argument("--out", required=True)
    o = sub.add_parser("open-b")
    o.add_argument("out")
    o.add_argument("--model", required=True)
    o.add_argument("--reason", required=True)
    x = p.parse_args(argv)
    try:
        reg = json.loads(x.families.read_text())
        if x.cmd == "table":
            print(table(reg, [read(r, reg) for r in x.recordings]))
        elif x.cmd == "build":
            a, b, known, seal = build(x.a, x.b, x.models, x.out, reg)
            for name, c in (("A", a), ("B", b)):
                print(f"[fall-sets] set {name}: " + ", ".join(f"{f} {n} falls ({raw} endings)" for f, (n, raw) in c.items()))
            print(f"[fall-sets] families of which a scored model has seen OTHER recordings: {known or 'none'}")
            print(f"[fall-sets] SEAL sha256 {seal} (put this into the run log)")
        else:
            c = counts(open_b(x.out, x.model, x.reason))
            print(f"[fall-sets] set B OPENED for {x.model}: {c}; fall list {Path(x.out) / 'set_b' / 'falls.json'}")
    except (Refused, ValueError, KeyError, OSError) as e:
        print(f"[fall-sets] REFUSED: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
