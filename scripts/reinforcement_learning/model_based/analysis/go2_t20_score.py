#!/usr/bin/env python3
"""T20 (#20) scorer: penalty on (ON, lambda 1) vs off (OFF, lambda 0) from s2 in H24, paired PPO seeds, with the
donor arm (DON) and unchanged s2 (S2E) evaluated on the same fresh seeds. Read-only, CPU. Rule: go2_t20_rule.json
("score"); the file's sha256 is written into the output.

Cells: <dir>/<TAG>_cmd<C>_s<seed>/ (go2_d8_qualify_cells.py), TAG = <ARM><PPO seed> (ON2001, OFF2001, DON2001) or
S2E; one folder per friction condition (--cells FRICTION DIR). Every cell: go2_d8_qualify_score.validate (protocol,
no pushes, friction record, complete episodes, exposure, falls, checkpoint present) and its checkpoint sha256 =
--expect TAG=SHA256. Pooled per tag and per arm by go2_d8_score.policy (falls, exposure, Poisson CI, speed_ratio,
track_per_step, falls within startup_rows rows of a reset).

Readout (question (a)); f = effect_factor; an arm keeps movement when EVERY one of its PPO seeds has speed_ratio >=
speed_min and track_per_step >= S2E's - margin (pooling would hide one seed that stops walking):
  primary condition (x0.30): both ON and OFF keep movement, else "MOVEMENT NOT KEPT (<arms>)";
    ON better  = pooled ON falls <= f x pooled OFF falls AND ON < OFF in >= min_pairs_same_direction PPO-seed pairs;
    OFF better = the mirror;
  the better arm must also keep movement at nominal friction with falls <= factor x the other arm's + slack
  ("retained"); verdicts PENALTY HELPS / PENALTY HURTS, "... AT x0.30 ONLY" when not retained, else NO CLEAR DIFFERENCE.
  donor (first PPO seed, one seed, development reading): a descriptive outcome only, "DON vs ON at x0.3: falls a vs b
  (OFF c), one PPO seed (2001)". It is interpretable only when --donor-check is the post-run realized-dose check
  (go2_t20_donor_check.py --own ON --donor DON) under this rule file with verdict PASS; otherwise the reading is
  "NOT INTERPRETABLE: <reason>" (check missing, unreadable, wrong mode or rule, or not PASS). The donor reading never
  changes the primary verdict or the exit code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import go2_d8_score as sc  # noqa: E402
from go2_d8_qualify_score import validate, check_seeds  # noqa: E402

RULE_FILE = HERE / "go2_t20_rule.json"


def pool(cells_by_tag, tags):
    return sc.policy([c for t in tags for c in cells_by_tag[t]])


def score(cells_dirs, rule, expect):
    """cells_dirs: {friction str: Path}; expect: {tag: sha256}. Returns per-condition tag and arm statistics."""
    seeds_ppo = rule["ppo_seeds"]
    out = {}
    for cond, seeds in rule["conditions"].items():
        if cond not in cells_dirs:
            raise sc.CellInvalid(f"no cells folder for condition x{cond}")
        seeds = check_seeds(seeds)
        tags = [f"{a}{s}" for a in ("ON", "OFF") for s in seeds_ppo] + [rule["reference"]]
        don = [f"DON{seeds_ppo[0]}"] if (Path(cells_dirs[cond]) / f"DON{seeds_ppo[0]}_cmd{rule['cmd']}_s{seeds[0]}").exists() else []
        cells = {}
        for t in tags + don:
            cells[t] = [validate(Path(cells_dirs[cond]) / f"{t}_cmd{rule['cmd']}_s{s}", rule["cmd"], s, float(cond),
                                 rule["envs"], rule["steps"]) for s in seeds]
            for c in cells[t]:
                if c["checkpoint_sha256"] != expect.get(t):
                    raise sc.CellInvalid(f"{t}: checkpoint sha256 {c['checkpoint_sha256'][:12]} != expected "
                                         f"{str(expect.get(t))[:12]}")
        if len({round(c["exposure_s"], 6) for v in cells.values() for c in v}) != 1:
            raise sc.CellInvalid(f"x{cond}: exposure differs between cells")
        tagstats = {t: sc.policy(v) for t, v in cells.items()}
        arms = {a: pool(cells, [f"{a}{s}" for s in seeds_ppo]) for a in ("ON", "OFF")}
        arms.update({"DON": tagstats[don[0]]} if don else {})
        arms["S2E"] = tagstats[rule["reference"]]
        out[cond] = dict(seeds=seeds, tags=tagstats, arms=arms,
                         pairs=[dict(ppo_seed=s, on=tagstats[f"ON{s}"]["falls"], off=tagstats[f"OFF{s}"]["falls"])
                                for s in seeds_ppo])
    return out


def load_check(path, rule_sha):
    """The post-run donor check's JSON -> dict(verdict, problem, ...); problem is None only for a usable PASS."""
    if path is None:
        return dict(path=None, verdict=None, problem="realized-dose check missing")
    try:
        raw = Path(path).read_bytes()
        j = json.loads(raw)
        c = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), verdict=j["verdict"],
                 mode=j["inputs"]["mode"], rule_sha256=j["rule_sha256"], inputs=j["inputs"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return dict(path=str(path), verdict=None, problem=f"realized-dose check missing or unreadable ({type(e).__name__})")
    if c["mode"] != "post-run":
        c["problem"] = f"donor check mode {c['mode']!r}, not the post-run realized-dose check"
    elif c["rule_sha256"] != rule_sha:
        c["problem"] = f"donor check rule {c['rule_sha256'][:12]} != scorer rule {rule_sha[:12]}"
    elif c["verdict"] != "PASS":
        c["problem"] = f"realized-dose check {c['verdict']}"
    else:
        c["problem"] = None
    return c


def readout(res, rule, check=None):
    f, mv = rule["effect_factor"], rule["movement"]
    prim = rule["primary_condition"]
    other = [c for c in res if c != prim]

    def moves(cond, arm):
        ref = res[cond]["arms"]["S2E"]["track_per_step"] - mv["track_margin"]
        seeds = rule["ppo_seeds"][:1] if arm == "DON" else rule["ppo_seeds"]
        return all(res[cond]["tags"][f"{arm}{s}"]["speed_ratio"] >= mv["speed_min"]
                   and res[cond]["tags"][f"{arm}{s}"]["track_per_step"] >= ref for s in seeds)

    def better(cond, a, b):
        A, B = res[cond]["arms"][a]["falls"], res[cond]["arms"][b]["falls"]
        key = {"ON": "on", "OFF": "off"}
        n = sum(p[key[a]] < p[key[b]] for p in res[cond]["pairs"])
        return A <= f * B and n >= rule["min_pairs_same_direction"]

    def retained(a, b):
        nr = rule["nominal_retention"]
        return all(moves(c, a) and res[c]["arms"][a]["falls"] <= nr["factor"] * res[c]["arms"][b]["falls"] + nr["slack"]
                   for c in other)

    movement = {c: {a: moves(c, a) for a in res[c]["arms"] if a != "S2E"} for c in res}
    lost = [a for a in ("ON", "OFF") if not movement[prim][a]]
    if lost:
        verdict = f"MOVEMENT NOT KEPT ({', '.join(lost)})"
    elif better(prim, "ON", "OFF"):
        verdict = "PENALTY HELPS" if retained("ON", "OFF") else f"PENALTY HELPS AT x{prim} ONLY"
    elif better(prim, "OFF", "ON"):
        verdict = "PENALTY HURTS" if retained("OFF", "ON") else f"PENALTY HURTS AT x{prim} ONLY"
    else:
        verdict = "NO CLEAR DIFFERENCE"
    donor = None
    if "DON" in res[prim]["arms"]:
        s0 = rule["ppo_seeds"][0]
        t = res[prim]["tags"]
        on, off, dn = t[f"ON{s0}"]["falls"], t[f"OFF{s0}"]["falls"], t[f"DON{s0}"]["falls"]
        outcome = (f"DON vs ON at x{prim}: falls {dn} vs {on} (OFF {off}), one PPO seed ({s0}); "
                   f"DON keeps movement: {'yes' if movement[prim]['DON'] else 'no'}")
        check = check or load_check(None, "")
        donor = dict(interpretable=check["problem"] is None, outcome=outcome, ppo_seed=s0, falls=dict(ON=on, DON=dn, OFF=off),
                     reading=outcome if check["problem"] is None else f"NOT INTERPRETABLE: {check['problem']}",
                     check={k: v for k, v in check.items() if k != "inputs"})
    return dict(verdict=verdict, movement=movement, donor=donor)


def text(res, r, rule):
    L = [f"T20 ({rule['label']}); PPO seeds {rule['ppo_seeds']}"]
    for cond, x in res.items():
        L.append(f" x{cond}, eval seeds {x['seeds']}:")
        for a, p in x["arms"].items():
            st = p["startup"]["within_40_rows"]
            L.append(f"  {a}: falls {p['falls']} ({p['rate_per_1000s']:.2f}/1000 s [{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}]); "
                     f"speed {p['speed_ratio']:.3f}; track {p['track_per_step']:.4f}; within 40 rows {st['falls']}")
        L.append("  pairs (ON / OFF falls): " + ", ".join(f"{q['ppo_seed']}: {q['on']} / {q['off']}" for q in x["pairs"]))
    L.append(f"READOUT (a): {r['verdict']}")
    if r["donor"]:
        L.append(f"DONOR (one PPO seed, development reading): {r['donor']['reading']}")
        if not r["donor"]["interpretable"]:
            L.append(f"  (falls, not interpretable: {r['donor']['outcome']})")
    return "\n".join(L) + "\n"


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--cells", nargs=2, action="append", required=True, metavar=("FRICTION", "DIR"))
    pa.add_argument("--expect", action="append", required=True, metavar="TAG=SHA256")
    pa.add_argument("--rule", type=Path, default=RULE_FILE)
    pa.add_argument("--donor-check", type=Path, default=None,
                    help="post-run realized-dose check JSON (go2_t20_donor_check.py --own --donor); needed to read DON")
    pa.add_argument("--out", type=Path, required=True)
    a = pa.parse_args(argv)
    rule = json.loads(a.rule.read_text())["score"]
    expect = dict(e.split("=", 1) for e in a.expect)
    try:
        res = score({str(float(fr)): Path(d) for fr, d in a.cells}, rule, expect)
    except sc.CellInvalid as e:
        print(f"[t20-score] INVALID CELL: {e}", flush=True)
        return 3
    rule_sha = hashlib.sha256(a.rule.read_bytes()).hexdigest()
    r = readout(res, rule, load_check(a.donor_check, rule_sha))
    strip = lambda p: {k: v for k, v in p.items() if k != "per_seed"}
    with a.out.open("x") as f:
        json.dump(dict(rule=rule, rule_sha256=rule_sha,
                       analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), readout=r,
                       conditions={c: dict(x, tags={t: strip(p) for t, p in x["tags"].items()},
                                           arms={k: strip(p) for k, p in x["arms"].items()}) for c, x in res.items()},
                       cells={c: {t: p["per_seed"] for t, p in x["tags"].items()} for c, x in res.items()}),
                  f, indent=1, default=float)
    t = text(res, r, rule)
    a.out.with_suffix(".txt").write_text(t)
    print(t, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
