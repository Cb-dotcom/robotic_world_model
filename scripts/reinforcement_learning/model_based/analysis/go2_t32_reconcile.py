#!/usr/bin/env python3
"""T36 / T32 (#28) archive reconciliation: read-only, CPU, numpy (torch optional). Writes only --out (a new folder).

Independent of the launcher's own bookkeeping: every number is re-derived from the files on disk and compared with what
the launcher recorded (completion.json, score/off.json, reports, status outputs, collection logs, manifests).
Sections (reconcile.json keys; reconcile.txt is the readable copy):
  continuation  the orchestrator's 19 Dec check, field names verified against go2_t32_launch.py / go2_t32_score.py
  tables        paired ON/OFF per surface (friction names "0.3" and "1"), R1 (U_1 vs F_1), R2 (U_2 vs F_2), R3 (U_2 vs
                C_2), each with START, exposure, falls, speed_ratio, track_per_step and the movement / retention
                thresholds of r1/bar.json; every pooled value recomputed from the cells' episodes_summary.json and
                episodes.csv and compared with the reports, completion.json readouts and the reported totals (EXPECT)
  checkpoints   every policy and model re-hashed and compared with train records, reports, cells, run_args.json,
                chained launch manifests, the refit / retrain status outputs and r1_off's recorded models
  archive       every output recorded in every sub-launch's status/*.json re-hashed
  recordings    every recording file (record*/r*/*.npz of every sub-launch): falls, resets, env steps and exposure
                recounted from the arrays, compared with its collection-log entry and completion.json costs; grouped
                as shared round-1 collection, round-2 updated (U), round-2 frozen (F shadow), diagnostic traces; the
                evaluation cells' falls and exposure listed apart
  fitting       which recordings (and which env streams of them, with their falls) went into each refit: split
                provenance + prepare manifest; held-out coverage of the split check
  integrity     leakage (probe / calibration / shadow / trace recordings never a fitting source), calibration
                provenance (incl. reuse-previous), optimizer restoration per lane (train logs; checkpoints with torch),
                seed registry and the shared-seed / shared-START clustering of the comparisons
  falls_audit   the 131 core and 32 diagnostic recording falls traced to individual recordings
Exit: 0 reconciled; 1 any discrepancy (RECONCILIATION FAILED, every problem listed); 2 refused (out exists, no T32 run).
Usage (from the folder the launch ran in, /workspace/wt/t32):
  go2_t32_reconcile.py --run logs/p2/t32_repeated_1218_1531 --out <new folder>
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FS, FN = "0.3", "1"                              # score.off_readout / readouts friction keys (f"{x:g}")
FRICTION = {FS: 0.3, FN: 1.0}
H24A_PREFIX, H24_PREFIX = "c9602925006d", "7393a4f2b1d6"
R1_OPT = (4298, 6000, "2.562891e-04")            # H24A's registered optimizer (go2_t28_launch.START_OPTIMIZER)
UPDATES, STEPS_PER_UPDATE, ENVS, STEPS = 300, 20, 64, 5000
# reported numbers (completion.json totals as the coordinator read them; vault start-here 19 Dec): any difference fails
EXPECT = dict(
    recording_falls={"r1": 84, "r2_b1_U": 4, "r2_b1_F": 7, "r2_b2_U": 4, "r2_b2_F": 11, "r2_b3_U": 1, "r2_b3_F": 20,
                     "r1_off": 0, "r1_traces": 32},
    recordings={"r1": 12, "r2_b1_U": 4, "r2_b1_F": 4, "r2_b2_U": 4, "r2_b2_F": 4, "r2_b3_U": 4, "r2_b3_F": 4,
                "r1_off": 0, "r1_traces": 18},
    r1_kinds={"probe": 30, "batch": 23, "nominal": 2, "calibration": 29},
    trace_kinds={"trace x0.3": 11, "trace x1": 21}, core_falls=131, trace_falls=32,
    off={FN: [6, 34], FS: [2, 7]},                       # ON, OFF evaluation falls
    R1={FS: [2, 19]}, R2={FS: [5, 34]}, R3={FS: [5, 5], FN: [4, 2]})   # U vs reference
CORE = ["r1"] + [f"r2_b{k}_{c}" for k in (1, 2, 3) for c in ("U", "F")]
ROOT = Path(".")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RESTORE = re.compile(r"^\[t22\] optimizer continued from (\S+): learning rate (\S+), Adam steps \[(\d+)\]$", re.M)


def R(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


@functools.lru_cache(maxsize=None)
def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha(p):
    return _sha(str(R(p).resolve()))


def jl(p):
    return json.loads(R(p).read_text())


def same_path(a, b):
    return R(a).resolve() == R(b).resolve()


class Run:
    def __init__(self, run):
        self.run, self.P = Path(run), []
        self.man = jl(self.run / "t32_manifest.json")
        self.plan = self.man["plan"]
        self.comp = jl(self.run / "completion.json")
        self.r1 = jl(self.run / "r1" / "launch_manifest.json")
        self.names = CORE + ["r1_off", "r1_traces"]

    def need(self, ok, msg):
        if not ok:
            self.P.append(msg)
        return bool(ok)

    def folder(self, name):
        return self.run / name


# ---------------------------------------------------------------- 1. the orchestrator's check, fields verified
def continuation(X):
    c, off = X.comp, jl(X.run / "score" / "off.json")
    X.need(c.get("complete") is True and c.get("problems") == [] and c.get("final_round") == 2,
           f"completion: complete {c.get('complete')}, problems {c.get('problems')}, final_round {c.get('final_round')}")
    X.need(c.get("off_pilot") == off, "completion.json off_pilot differs from score/off.json")
    X.need(set(off.get("frictions", {})) == {FS, FN}, f"off.json surfaces {sorted(off.get('frictions', {}))}")
    seeds = set(X.plan["settings"]["ppo_seeds"][0])
    out = {}
    for f, g in off.get("frictions", {}).items():
        rows = g["blocks"]
        X.need(len(rows) == 3 and {r["seed"] for r in rows} == seeds, f"off.json x{f}: blocks {[r['seed'] for r in rows]}")
        for r in rows:
            for a in ("ON", "OFF"):
                X.need(math.isclose(r[a]["exposure_s"], 12800, abs_tol=1e-5), f"off.json x{f} seed {r['seed']} {a} exposure")
        counts = [sum(r[a]["falls"] for r in rows) for a in ("ON", "OFF")]
        gm = math.prod((r["ON"]["falls"] + .5) / (r["OFF"]["falls"] + .5) for r in rows) ** (1 / max(len(rows), 1))
        X.need(counts == [g["falls_ON"], g["falls_OFF"]], f"off.json x{f}: block sums {counts} != totals")
        X.need(math.isclose(gm, g["gm_ratio_ON_OFF"]), f"off.json x{f}: gm {gm} != {g['gm_ratio_ON_OFF']}")
        X.need(counts == EXPECT["off"][f], f"off.json x{f}: ON/OFF falls {counts}, reported {EXPECT['off'][f]}")
        out[f] = dict(falls_ON_OFF=counts, gm_ratio_ON_OFF=gm)
    costs = c.get("costs", {})
    core = sum(costs.get(n, {}).get("falls") or 0 for n in CORE)
    X.need(core == EXPECT["core_falls"], f"completion costs: core collection falls {core}, reported {EXPECT['core_falls']}")
    X.need(costs.get("r1_traces", {}).get("falls") == EXPECT["trace_falls"],
           f"completion costs: trace falls {costs.get('r1_traces', {}).get('falls')}, reported {EXPECT['trace_falls']}")
    parts = (c.get("cost_totals") or {}).get("parts") or {}
    for part, want in (("core collection", EXPECT["core_falls"]), ("diagnostic traces", EXPECT["trace_falls"]),
                       ("T29 OFF pilot", 0)):
        X.need((parts.get(part) or {}).get("falls") == want, f"cost_totals.parts[{part!r}].falls {(parts.get(part) or {}).get('falls')} != {want}")
    return dict(off=out, costs={n: {k: x.get(k) for k in ("state", "recordings", "env_steps", "falls", "resets", "exposure_s")}
                                for n, x in sorted(costs.items())},
                notes=["completion.json off_pilot and score/off.json are both written by the final Protocol.finish "
                       "(off_readout), so equality is expected", "off.json friction keys are f'{x:g}': '0.3' and '1'",
                       "completion costs[*].falls are recording falls only (launch_cost); evaluation falls are in the cells"])


# ---------------------------------------------------------------- 2. policies recomputed from the cells
def cells_and_policies(X):
    pol, cells = {}, []
    for name in CORE + ["r1_off"]:
        rp = X.folder(name) / "report" / "report.json"
        if not X.need(R(rp).is_file(), f"{name}: no report/report.json"):
            continue
        rep = jl(rp)
        by = {}
        for c in rep["validated_cells"]:
            f = f"{c['friction']:g}"
            folder = R(c["folder"])
            s, csvp = folder / "episodes_summary.json", folder / "episodes.csv"
            X.need(sha(s) == c["episodes_summary_sha256"] and sha(csvp) == c["episodes_csv_sha256"],
                   f"{c['folder']}: summary or csv changed since the report")
            summ = json.loads(s.read_text())
            inner = summ["summary"]
            falls_csv = sum(1 for r in _csv(csvp) if r["fall"] == "True" and r["censored"] == "False")
            ck = summ.get("checkpoint")
            ck_sha = sha(ck) if ck and R(ck).is_file() else None
            X.need(falls_csv == inner["falls"] == c["falls"], f"{c['folder']}: falls csv {falls_csv}, summary {inner['falls']}, report {c['falls']}")
            X.need(ck_sha == c["checkpoint_sha256"], f"{c['folder']}: checkpoint on disk {str(ck_sha)[:12]} != report {c['checkpoint_sha256'][:12]}")
            X.need(int(summ.get("seed", -1)) == c["seed"] and summ.get("cmd_resample_s") == 10, f"{c['folder']}: seed / command schedule")
            row = dict(launch=name, tag=c["tag"], friction=f, seed=c["seed"], folder=c["folder"], falls=inner["falls"],
                       exposure_s=inner["exposure_s"], episodes=inner.get("episodes_completed", 0) + inner.get("episodes_censored", 0),
                       speed_ratio=inner["speed_ratio"], track_per_step=inner["track_per_step"], checkpoint_sha256=ck_sha)
            cells.append(row)
            by.setdefault(f"{c['tag']}@{f}", []).append(row)
        for key, rows in by.items():
            mine = dict(falls=sum(r["falls"] for r in rows), exposure_s=sum(r["exposure_s"] for r in rows),
                        speed_ratio=sum(r["speed_ratio"] for r in rows) / len(rows),
                        track_per_step=sum(r["track_per_step"] for r in rows) / len(rows), seeds=sorted(r["seed"] for r in rows))
            got = rep["policies"].get(key, {})
            X.need(all(math.isclose(mine[k], got.get(k, math.nan), rel_tol=1e-9, abs_tol=1e-12)
                       for k in ("falls", "exposure_s", "speed_ratio", "track_per_step")), f"{name} {key}: cells give {mine}, report {got}")
            if key in pol and {k: pol[key][k] for k in mine} != mine:
                X.P.append(f"{key} differs between reports")
            pol[key] = dict(mine, launch=name)
    return pol, cells


def _csv(p):
    import csv
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- 3. tables
def thresholds(X, pol):
    bar = jl(X.run / "r1" / "bar.json")["t19"]
    R_, S_ = bar["retention"], bar["shifted"]
    X_ = pol[f"START@{FN}"]["exposure_s"] / 12800.0
    st = {f: pol[f"START@{f}"] for f in (FS, FN)}
    return dict(exposure_multiple=X_, start={f: {k: st[f][k] for k in ("falls", "exposure_s", "speed_ratio", "track_per_step")} for f in st},
                **{FS: dict(speed_min=S_["speed_min"], track_min=st[FS]["track_per_step"] - S_["track_margin_vs_START"],
                            fall_bar=R_["fall_factor"] * st[FS]["falls"] + R_["fall_slack"] * X_),
                   FN: dict(speed_min=R_["speed_min"], track_min=st[FN]["track_per_step"] - R_["track_margin"],
                            fall_bar=R_["fall_factor"] * st[FN]["falls"] + R_["fall_slack"] * X_)},
                rule="movement: speed_ratio >= speed_min and track_per_step >= track_min (START's track - margin) on that "
                     "surface; nominal retention also falls <= fall_bar = 1.25 x START + 3 x exposure multiple (bar.json t19)")


def cellrow(pol, tag, f, th):
    x = pol.get(f"{tag}@{f}")
    if x is None:
        return dict(tag=tag, missing=True)
    t = th[f]
    return dict(tag=tag, falls=x["falls"], exposure_s=x["exposure_s"], speed_ratio=x["speed_ratio"], track_per_step=x["track_per_step"],
                moves=x["speed_ratio"] >= t["speed_min"] and x["track_per_step"] >= t["track_min"], within_fall_bar=x["falls"] <= t["fall_bar"])


def tables(X, pol):
    th = thresholds(X, pol)
    rd = X.plan["rounds"]
    t = dict(thresholds=th)
    pairs = dict(
        ONOFF=[(x["block"], x["pair"], x["tag"]) for x in X.plan["side"][0]["lanes"]],
        R1=[(b["block"], b["tags"]["U"], b["tags"]["F"]) for b in rd[0]["blocks"]],
        R2=[(b["block"], b["tags"]["U"], b["tags"]["F"]) for b in rd[1]["blocks"]],
        R3=[(b["block"], b["tags"]["U"], b["tags"]["C"]) for b in rd[1]["blocks"]])
    names = dict(ONOFF=("ON", "OFF"), R1=("U", "F"), R2=("U", "F"), R3=("U", "C"))
    for name, ps in pairs.items():
        a, b = names[name]
        tab = {}
        for f in (FS, FN):
            rows = [dict(block=k, **{a: cellrow(pol, x, f, th), b: cellrow(pol, y, f, th)}) for k, x, y in ps]
            ok = all(not r[a].get("missing") and not r[b].get("missing") for r in rows)
            X.need(ok, f"{name} x{f}: missing cells {[r for r in rows if r[a].get('missing') or r[b].get('missing')]}")
            sums = [sum(r[s]["falls"] for r in rows) for s in (a, b)] if ok else None
            gm = math.prod((r[a]["falls"] + .5) / (r[b]["falls"] + .5) for r in rows) ** (1 / 3) if ok else None
            tab[f] = dict(rows=rows, falls=sums, gm_ratio=gm, START=th["start"][f])
            want = (EXPECT.get(name if name != "ONOFF" else "off") or {}).get(f)
            if want is not None:
                X.need(sums == want, f"{name} x{f}: {a}/{b} falls {sums}, reported {want}")
        t[name] = tab
    # completion.json's own readouts, same numbers
    rds = (X.comp.get("readouts") or {})
    for name, ref in (("R1", "F"), ("R2", "F")):
        pairs_ = (((rds.get(name) or {}).get("verdict") or {}).get("t19") or {}).get("pairs")
        if X.need(pairs_, f"completion readouts {name}: no verdict pairs"):
            got = {p["seed"]: (p["shifted_falls"]["U"], p["shifted_falls"]["F"], p["nominal_falls"]["U"]) for p in pairs_}
            mine = {r[1]: (pol[f"{r[1]}@{FS}"]["falls"], pol[f"{r[2]}@{FS}"]["falls"], pol[f"{r[1]}@{FN}"]["falls"]) for r in pairs[name]}
            mine = {int(k[1:]): v for k, v in mine.items()}
            X.need(got == mine, f"completion readouts {name}: pairs {got} != cells {mine}")
        X.need(str((rds.get(name) or {}).get("label", "")).endswith("PASS"), f"completion readouts {name} label {(rds.get(name) or {}).get('label')!r}")
    r3 = ((rds.get("R3") or {}).get("frictions") or {})
    for f in (FS, FN):
        X.need([r3.get(f, {}).get("falls_U"), r3.get(f, {}).get("falls_C")] == t["R3"][f]["falls"],
               f"completion readouts R3 x{f}: {r3.get(f, {}).get('falls_U')}/{r3.get(f, {}).get('falls_C')} != cells {t['R3'][f]['falls']}")
        t["R3"][f]["label"] = r3.get(f, {}).get("label")
    return t


# ---------------------------------------------------------------- 4. checkpoints
def lanes(X):
    """Every lane: tag, round, block, launch, record path, expected start (path, sha) key, expected model key, penalty."""
    out = []
    for rd in X.plan["rounds"]:
        r = rd["round"]
        for b in rd["blocks"]:
            for x in b["lanes"]:
                out.append(dict(tag=x["tag"], arm=x["arm"], round=r, block=b["block"], seed=x["ppo_seed"], record=x["record"],
                                start=("H24A" if r == 1 else f"{'U' if x['arm'] in 'UC' else 'F'}_1,{b['block']}"),
                                model=("H24" if x["arm"] == "F" else f"M_{r if x['arm'] == 'U' else r - 1},{b['block']}"), penalty=-1.0))
    for x in X.plan["side"][0]["lanes"]:
        out.append(dict(tag=x["tag"], arm="OFF", round=1, block=x["block"], seed=x["ppo_seed"], record=x["record"], start="H24A",
                        model=f"M_1,{x['block']}", penalty=0.0))
    return out


def status_out(X, name, stage):
    p = R(X.folder(name) / "status" / f"{stage}.json")
    return json.loads(p.read_text()).get("outputs", {}) if p.is_file() else {}


def recorded(X, name, stage, path):
    rel = str(Path(R(path).resolve()).relative_to(R(X.folder(name)).resolve()))
    return status_out(X, name, stage).get(rel)


def checkpoints(X, cells):
    inp = X.r1["inputs"]
    ref = {"H24A": (inp["start_policy"]["path"], sha(inp["start_policy"]["path"])),
           "H24": (inp["h24_model"]["path"], sha(inp["h24_model"]["path"]))}
    X.need(ref["H24A"][1].startswith(H24A_PREFIX) and ref["H24A"][1] == inp["start_policy"]["sha256"], f"H24A sha {ref['H24A'][1][:12]}")
    X.need(ref["H24"][1].startswith(H24_PREFIX) and ref["H24"][1] == inp["h24_model"]["sha256"], f"H24 sha {ref['H24'][1][:12]}")
    models = []
    for rd in X.plan["rounds"]:
        r = rd["round"]
        for b in rd["blocks"]:
            k, name = b["block"], "r1" if r == 1 else f"r{r}_b{b['block']}_U"
            f = b["refit"]
            raw, cal = sha(f["out"]), sha(f["recalibrated"])
            pilot = jl(str(f["out"]) + ".pilot.json")
            init_want = ref["H24"][1] if r == 1 else ref[f"M_1,{k}"][1]
            row = dict(round=r, block=k, refit=f["out"], refit_sha256=raw, model=f["recalibrated"], model_sha256=cal,
                       init_sha256=pilot.get("init_sha256"), refit_seed=pilot.get("seed"))
            X.need(recorded(X, name, "refit", f["out"]) == raw, f"M_{r},{k} refit {f['out']}: not the refit stage's recorded output")
            X.need(recorded(X, name, "retrain", f["recalibrated"]) == cal, f"M_{r},{k} {f['recalibrated']}: not the retrain stage's recorded output")
            X.need(pilot.get("init_sha256") == init_want, f"M_{r},{k}: refit init {str(pilot.get('init_sha256'))[:12]} != {init_want[:12]} ({'H24' if r == 1 else f'M_1,{k}'})")
            X.need(pilot.get("seed") == f["seed"], f"M_{r},{k}: refit seed {pilot.get('seed')} != plan {f['seed']}")
            ref[f"M_{r},{k}"] = (f["recalibrated"], cal)
            models.append(row)
    pols, cell_sha = [], {}
    for c in cells:
        cell_sha.setdefault(c["tag"], set()).add(c["checkpoint_sha256"])
    for x in lanes(X):
        t = jl(x["record"])
        got = sha(t["policy"])
        key = x["tag"] if x["arm"] == "C" else f"{x['arm']}_{x['round']},{x['block']}"      # U_r,k  F_r,k  OFF_1,k  C tag
        ref[key] = (t["policy"], got)
        ra_p = R(t["run_dir"]) / "run_args.json"
        ra = json.loads(ra_p.read_text()) if ra_p.is_file() else {}
        g = lambda *ks, d=ra: functools.reduce(lambda a, k: (a or {}).get(k), ks, d)
        start, model = ref[x["start"]], ref[x["model"]]
        launch = Path(x["record"]).parent.parent.name
        rep = jl(X.folder(launch) / "report" / "report.json").get("train", {}).get(x["tag"], {})
        checks = {"train record = file": t["policy_sha256"] == got, "report train = file": rep.get("policy_sha256") == got,
                  "cells evaluated this policy": cell_sha.get(x["tag"]) == {got},
                  "trained in the expected model": same_path(t["world_model"], model[0]),
                  "run_args model sha": g("world_model_checkpoint", "sha256") == model[1],
                  "run_args start sha": g("initial_policy_checkpoint", "sha256") == start[1],
                  "run_args seed": ra.get("seed") == x["seed"],
                  "run_args penalty": g("resolved_config", "environment_config", "uncertainty_penalty_weight") == x["penalty"]}         # iteration count: optimizer() reads the log ("logged_iterations" counts startup-share lines)
        X.P += [f"lane {x['tag']}: {n}" for n, ok in checks.items() if not ok]
        pols.append(dict(x, policy=t["policy"], policy_sha256=got, start_sha256=start[1], model_sha256=model[1], checks=checks))
    for rd in X.plan["rounds"][1:]:
        for b in rd["blocks"]:
            k = b["block"]
            for c, want in (("U", dict(start_policy=ref[f"U_1,{k}"][1], h24_model=ref[f"M_1,{k}"][1])), ("F", dict(start_policy=ref[f"F_1,{k}"][1]))):
                m = jl(X.folder(f"r2_b{k}_{c}") / "launch_manifest.json")["inputs"]
                X.need(all(m[i]["sha256"] == v for i, v in want.items()), f"r2_b{k}_{c}: chained inputs are not round 1's files")
    off = jl(X.folder("r1_off") / "launch_manifest.json")["settings"]["off"]["models"]
    for x in X.plan["side"][0]["lanes"]:
        X.need(off.get(x["tag"], [None, None])[1] == ref[f"M_1,{x['block']}"][1], f"r1_off: recorded M_1,{x['block']} for {x['tag']}")
    return dict(references={k: dict(path=str(v[0]), sha256=v[1]) for k, v in ref.items() if k in ("H24A", "H24")},
                models=models, policies=pols), ref


def archive(X):
    n, bad, attempts = 0, [], []
    for name in X.names:
        for p in sorted(R(X.folder(name) / "status").glob("*.json")):
            if ".attempt" in p.stem:              # a retried stage: its folder was renamed to <stage>.attemptN
                attempts.append(f"{name}/status/{p.name}: {json.loads(p.read_text()).get('state')}")
                continue
            for rel, d in (json.loads(p.read_text()).get("outputs") or {}).items():
                f = R(X.folder(name)) / rel
                n += 1
                if not f.is_file() or sha(f) != d:
                    bad.append(f"{name}/{rel}")
    X.P += [f"archive: {b} changed or missing since its stage finished" for b in bad]
    return dict(files_checked=n, changed=bad, retried_stage_attempts=attempts)


# ---------------------------------------------------------------- 5. recordings
def load(npz):
    import numpy as np
    with np.load(R(npz), allow_pickle=False) as z:
        m = json.loads(str(z["metadata"]))
        a = {k: z[k].astype(bool) for k in ("terminated", "time_out", "done")}
    return m, a


def falls_of(a, cols=None):
    f = a["terminated"] & ~a["time_out"]
    return int((f if cols is None else f[:, cols]).sum())


def calib_counts(a):
    """go2_t19_launch.calibration_counts on the arrays: finished episodes of >= 2 rows; fall = terminated, not time-out."""
    import numpy as np
    term, tout, done = a["terminated"], a["time_out"], a["done"]
    falls = surv = 0
    for n in range(done.shape[1]):
        s = 0
        for e in np.flatnonzero(done[:, n]):
            if e - s + 1 >= 2:
                if term[e, n] and not tout[e, n]:
                    falls += 1
                else:
                    surv += 1
            s = int(e) + 1
    return falls, surv


CATEGORY = lambda name: dict(r1="shared round-1 collection (H24A; U_1 = F_1 start)", r1_traces="diagnostic traces (never fitted)",
                             r1_off="T29 OFF pilot (training and evaluation only)").get(
    name, "round-2 updated (U) collection" if name.endswith("_U") else "round-2 frozen (F shadow) collection (never fitted)")


def recordings(X, ref):
    planned = {}
    for rd in X.plan["rounds"]:
        for b in rd["blocks"]:
            for x in b["recordings"]:
                planned[str(R(x["out"]).resolve())] = dict(x, block=b["block"], round=rd["round"])
    for x in X.plan["side"][1]["recordings"]:
        planned[str(R(x["out"]).resolve())] = dict(x, kind=f"trace x{x['friction']:g}")
    tag_of = {v[1]: k for k, v in ref.items()}
    rows, per = [], {}
    for name in X.names:
        f = R(X.folder(name))
        logs = {}
        for d in sorted(x for x in f.glob("record*") if x.is_dir()):
            if (d / "collection_log.json").is_file():
                logs.update({str(R(e["file"]).resolve()): dict(e, _folder=d.name) for e in json.loads((d / "collection_log.json").read_text())["entries"]})
        files = sorted(p for d in f.glob("record*") if d.is_dir() for p in d.glob("r*/*.npz"))
        for p in files:
            key, attempt = str(p.resolve()), p.parent.parent.name          # record, or record.attemptN (a retried stage)
            e, pl = logs.get(key), planned.get(str((p.parent.parent.parent / "record" / p.parent.name / p.name).resolve()))
            m, a = load(p)
            n_env, n_step, dt = int(m["num_envs"]), int(m["num_steps"]), float(m["step_dt"])
            fs = (m.get("friction_shift") or {}).get("factor")
            row = dict(launch=name, category=CATEGORY(name), file=str(p.relative_to(ROOT.resolve()) if p.is_relative_to(ROOT.resolve()) else p),
                       kind=(e or {}).get("kind") or (pl or {}).get("kind"), block=(pl or {}).get("block"), seed=m.get("seed"),
                       friction=fs if fs is not None else 1.0, policy=tag_of.get(m.get("checkpoint_sha256"), str(m.get("checkpoint_sha256"))[:12]),
                       envs=n_env, steps=n_step, env_steps=n_env * n_step, exposure_s=n_env * n_step * dt, falls=falls_of(a),
                       resets=int(a["done"].sum()), time_outs=int((a["time_out"] & a["done"]).sum()), sha256=sha(p), attempt=attempt)
            chk = {"in the collection log": e is not None, "planned": pl is not None,
                   "sha256 = log": e is not None and e["sha256"] == row["sha256"],
                   "falls = log": e is not None and e["falls"] == row["falls"], "resets = log": e is not None and e["resets"] == row["resets"],
                   "env steps = log": e is not None and e["env_steps"] == row["env_steps"],
                   "seed = plan": pl is not None and pl["seed"] == row["seed"],
                   "friction = plan": pl is not None and math.isclose(pl["friction"], row["friction"]),
                   f"{ENVS} x {STEPS}": (n_env, n_step) == (ENVS, STEPS), "arrays": a["done"].shape == (n_step, n_env)}
            if pl is not None and "policy_sha256" not in pl and name != "r1_traces":
                want = "H24A" if name == "r1" else (f"U_1,{pl['block']}" if name.endswith("_U") else f"F_1,{pl['block']}")
                chk["collected by the planned policy"] = row["policy"] == want
            if name == "r1_traces" and pl is not None:
                arm = "OFF" if pl["tag"].startswith("OFF") else pl["tag"][0]
                chk["traced the planned policy"] = row["policy"] == f"{arm}_1,{pl['block']}"
            X.P += [f"recording {row['file']}: {n}" for n, ok in chk.items() if not ok]
            row["checks"] = chk
            rows.append(row)
            s = per.setdefault(name, dict(recordings=0, env_steps=0, exposure_s=0.0, falls=0, resets=0, per_kind={}))
            for k in ("env_steps", "exposure_s", "falls", "resets"):
                s[k] += row[k]
            s["recordings"] += 1
            pk = s["per_kind"].setdefault(row["kind"], dict(recordings=0, falls=0))
            pk["recordings"] += 1
            pk["falls"] += row["falls"]
        cost = X.comp.get("costs", {}).get(name, {})
        s = per.setdefault(name, dict(recordings=0, env_steps=0, exposure_s=0.0, falls=0, resets=0, per_kind={}))
        for k in ("recordings", "env_steps", "falls", "resets"):
            X.need(cost.get(k) == s[k], f"{name}: recounted {k} {s[k]} != completion.json costs {cost.get(k)}")
        X.need(math.isclose(cost.get("exposure_s") or 0.0, s["exposure_s"]), f"{name}: exposure {s['exposure_s']} != costs {cost.get('exposure_s')}")
        X.need(s["recordings"] == EXPECT["recordings"][name], f"{name}: {s['recordings']} recordings, planned {EXPECT['recordings'][name]}")
    return rows, per


def falls_audit(X, per):
    got = {n: per.get(n, {}).get("falls") for n in X.names}
    for n, want in EXPECT["recording_falls"].items():
        X.need(got[n] == want, f"FALLS {n}: {got[n]} recounted from the recordings, reported {want}")
    r1k = {k: v["falls"] for k, v in per["r1"]["per_kind"].items()}
    tk = {k: v["falls"] for k, v in per["r1_traces"]["per_kind"].items()}
    X.need(r1k == EXPECT["r1_kinds"], f"FALLS r1 by kind {r1k}, reported {EXPECT['r1_kinds']}")
    X.need(tk == EXPECT["trace_kinds"], f"FALLS traces by friction {tk}, reported {EXPECT['trace_kinds']}")
    core = sum(got[n] or 0 for n in CORE)
    X.need(core == EXPECT["core_falls"], f"FALLS core {core}, reported {EXPECT['core_falls']}")
    return dict(by_launch=got, r1_by_kind=r1k, traces_by_friction=tk, core=core, diagnostic=got["r1_traces"])


# ---------------------------------------------------------------- 6. fitting, leakage, calibration
def fitting(X, recs):
    by_sha = {r["sha256"]: r for r in recs}
    out, fitted_raw, t16 = [], set(), {}
    for rd in X.plan["rounds"]:
        for b in rd["blocks"]:
            k, r = b["block"], rd["round"]
            name = "r1" if r == 1 else f"r{r}_b{k}_U"
            pv = jl(X.folder(name) / "split" / f"r{k}" / "provenance.json")
            man = jl(b["refit"]["data"] + "/manifest.json")
            sc = jl(b["refit"]["data"] + "/split_check.json")
            src = man["sources"]
            row = dict(round=r, block=k, launch=name, sources={})
            for t, role, raw_key, raw_kind in (("o1", "shared", "x030", "batch"), ("o2", "nominal_half", "nominal", "nominal")):
                sl = pv["slices"][role]
                raw = by_sha.get(pv["sources"][raw_key]["sha256"])
                X.need(src[t]["sha256"] == sl["sha256"] == sha(sl["path"]), f"M_{r},{k} {t}: not the {role} slice")
                X.need(raw is not None and raw["launch"] == name and raw["kind"] == raw_kind and raw["block"] == k and
                       sl["source_sha256"] == pv["sources"][raw_key]["sha256"], f"M_{r},{k} {t}: slice source is not block {k}'s {raw_kind}")
                cols = sl["env_ids"]
                fit_falls = falls_of(load(raw["file"])[1], cols) if raw else None
                X.need(fit_falls == src[t]["counts"]["falls"], f"M_{r},{k} {t}: {fit_falls} falls in the fitted streams, prepare counted {src[t]['counts']['falls']}")
                row["sources"][t] = dict(recording=raw and raw["file"], streams=len(cols), env_ids=cols, falls_in_streams=fit_falls,
                                         training_falls=src[t]["counts"]["training_falls"], withheld_falls=src[t]["counts"]["withheld_falls"])
                if raw:
                    fitted_raw.add(raw["sha256"])
            row["t16_sources"] = {t: v["sha256"] for t, v in src.items() if t not in ("o1", "o2")}
            t16[f"M_{r},{k}"] = json.dumps(row["t16_sources"], sort_keys=True)
            X.need(sc.get("ok") is True and man.get("split_check_ok") is True and all(g["found_in_outputs"] == 0 for g in sc["groups"].values()),
                   f"M_{r},{k}: split check not clean")
            row["held_out_checked"] = sorted(g["path"] for g in sc["groups"].values() if g.get("path"))
            out.append(row)
    X.need(len(set(t16.values())) == 1, "the refits do not share the same T16 base sources")
    return out, fitted_raw


def leakage(X, recs, fit, fitted_raw):
    all_sources = {v for row in fit for v in row["t16_sources"].values()}
    for row in fit:
        all_sources |= {sha(R(X.folder(row["launch"])) / "split" / f"r{row['block']}" / f"{r}.npz") for r in ("shared", "nominal_half")}
    never = [r for r in recs if r["kind"] in ("probe", "calibration") or r["launch"] == "r1_traces" or r["launch"].endswith("_F")]
    leaked = [r["file"] for r in never if r["sha256"] in all_sources or r["sha256"] in fitted_raw]
    X.P += [f"LEAK: {f} is a fitting source" for f in leaked]
    # row-level split-check coverage: each refit's held-out list vs the probes / calibrations recorded before it
    cover = []
    for row in fit:
        checked = {str(R(p).resolve()) for p in row["held_out_checked"]}
        before = [r for r in recs if r["kind"] in ("probe", "calibration") and (row["round"] == 2 and r["launch"] == "r1" or r["launch"] == row["launch"])]
        miss = [r["file"] for r in before if str(R(r["file"]).resolve()) not in checked]
        X.P += [f"M_{row['round']},{row['block']}: held-out {m} not in its split check" for m in miss]
        traces = [r["file"] for r in recs if r["launch"] == "r1_traces" and str(R(r["file"]).resolve()) in checked]
        cover.append(dict(model=f"M_{row['round']},{row['block']}", held_out_checked=len(checked), traces_in_split_check=len(traces)))
    return dict(never_fitted_checked=len(never), leaked=leaked, split_check_coverage=cover,
                note="traces and shadow (F) recordings are never fitting sources (checked by sha256); the split check's "
                     "row-level overlap list holds probes and calibrations only, so traces are covered by the source check alone")


def calibration(X, recs, ref, torch_ok):
    out = []
    for rd in X.plan["rounds"]:
        for b in rd["blocks"]:
            k, r = b["block"], rd["round"]
            name = "r1" if r == 1 else f"r{r}_b{k}_U"
            f = R(X.folder(name))
            cal = next((x for x in recs if x["launch"] == name and x["kind"] == "calibration" and x["block"] == k), None)
            falls, surv = calib_counts(load(cal["file"])[1]) if cal else (None, None)
            cc = json.loads((f / "record" / "calibration_counts.json").read_text())[f"r{k}"]
            ss = json.loads((f / "retrain" / "stop_settings.json").read_text())
            w = ss["chosen_w"].get(f"r{k}M")
            row = dict(round=r, block=k, recording=cal and cal["file"], complete_falls=falls, surviving=surv, chosen_w=w, mode="fresh")
            X.need((falls, surv) == (cc["falls"], cc["surviving"]), f"M_{r},{k} calibration: recount {falls}/{surv} != calibration_counts {cc['falls']}/{cc['surviving']}")
            reuse = f / "retrain" / "calibration_reuse.json"
            if reuse.is_file():
                j = json.loads(reuse.read_text())
                prev = jl(X.folder(name) / "launch_manifest.json")["settings"].get("prev_calibration") or {}
                w1 = jl(X.folder("r1") / "retrain" / "stop_settings.json")["chosen_w"].get(f"r{k}M")
                checks = {"round >= 2": r >= 2, "0 complete falls, >= 1 survivor": falls == 0 and (surv or 0) >= 1,
                          "round 1 chose a stop weight": isinstance(w1, (int, float)) and prev.get("chosen_w") == w1,
                          "previous model = M_1,k": prev.get("model_sha256") == ref[f"M_1,{k}"][1] and same_path(j["stop_branch_from"], ref[f"M_1,{k}"][0]),
                          "dynamics = this refit": j["dynamics_sha256"] == sha(b["refit"]["out"]),
                          "model = M_r,k on disk": j["model_sha256"] == sha(b["refit"]["recalibrated"]),
                          "stop_branch_kept": j["conditions"].get("stop_branch_kept") is True, "no new weight": w is None}
                if torch_ok:
                    checks["tensors: stop branch of M_1,k, dynamics of the refit"] = stop_branch_tensors(ref[f"M_1,{k}"][0], b["refit"]["out"], b["refit"]["recalibrated"])
                X.P += [f"M_{r},{k} reuse-previous: {n}" for n, ok in checks.items() if not ok]
                row.update(mode="reuse-previous (stop branch of M_1,%d)" % k, chosen_w_round1=w1, checks=checks)
            else:
                X.need(isinstance(w, (int, float)) and (falls or 0) > 0 and (surv or 0) > 0, f"M_{r},{k}: fresh calibration without a stop weight or with a degenerate recording")
            out.append(row)
    return out


def stop_branch_tensors(prev, refit, model):
    """torch: model's stop-branch tensors (go2_t16_horizon_pilot.AUX_PREFIXES) equal prev's, every other tensor the refit's."""
    import torch
    aux = ("auxiliary_base.", "auxiliary_heads.")
    sd = {n: torch.load(R(p), map_location="cpu", weights_only=False)["system_dynamics_state_dict"] for n, p in
          (("prev", prev), ("refit", refit), ("model", model))}
    m = sd["model"]
    src = lambda k: sd["prev"] if k.startswith(aux) else sd["refit"]
    return any(k.startswith(aux) for k in m) and all(k in src(k) and torch.equal(v, src(k)[k]) for k, v in m.items())


# ---------------------------------------------------------------- 7. optimizer, seeds, clustering
def optimizer(X, ckpts, ref, torch_ok):
    out = []
    for x in ckpts["policies"]:
        log = R(x["record"]).with_suffix(".log")
        text = ANSI.sub("", log.read_text(errors="replace")) if log.is_file() else ""
        rl = RESTORE.findall(text)
        its = [int(i) for i in re.findall(r"Learning iteration (\d+)/\d+", text)]
        if x["round"] == 1:
            want = dict(path=ref["H24A"][0], lr=R1_OPT[2], steps=R1_OPT[1], last=R1_OPT[0] + UPDATES - 1)
        else:
            so = jl(R(x["record"]).parent.parent / "launch_manifest.json")["settings"]["start_optimizer"]
            want = dict(path=ref[x["start"]][0], lr=so[2], steps=so[1], last=so[0] + UPDATES - 1)
            X.need(so[:2] == [R1_OPT[0] + UPDATES - 1, R1_OPT[1] + STEPS_PER_UPDATE * UPDATES], f"{x['tag']}: manifest start optimizer {so}")
        row = dict(tag=x["tag"], round=x["round"], restore=rl, iterations=[its[0], its[-1], len(its)] if its else None, expected=want)
        ok = len(rl) == 1 and same_path(rl[0][0], want["path"]) and rl[0][1] == want["lr"] and int(rl[0][2]) == want["steps"] and \
            len(its) == UPDATES and its[-1] == want["last"] and its == list(range(its[0], its[0] + len(its))) and \
            bool(re.search(r"; saved optimizer$", text, re.M))
        X.need(ok, f"{x['tag']}: optimizer restore {rl}, iterations {row['iterations']}, expected {want}")
        if torch_ok:
            import torch
            c = torch.load(R(x["policy"]), map_location="cpu", weights_only=False)
            st = {int(s["step"]) for s in c["optimizer_state_dict"]["state"].values()}
            row["final_checkpoint"] = dict(iter=int(c["iter"]), adam_steps=sorted(st), lr=f"{float(c['optimizer_state_dict']['param_groups'][0]['lr']):.6e}")
            X.need(int(c["iter"]) == want["last"] and st == {want["steps"] + STEPS_PER_UPDATE * UPDATES},
                   f"{x['tag']}: final checkpoint iteration {c['iter']}, Adam steps {sorted(st)}")
        out.append(row)
    if torch_ok:                         # a round-2 lane restores the lr its round-1 start ended with
        fin = {r["tag"]: r["final_checkpoint"]["lr"] for r in out}
        r1 = {(p["arm"], p["block"]): p["tag"] for p in ckpts["policies"] if p["round"] == 1}
        for p, r in zip(ckpts["policies"], out):
            if p["round"] == 2 and r["restore"]:
                src = r1[("F" if p["arm"] == "F" else "U", p["block"])]
                X.need(r["restore"][0][1] == fin[src], f"{r['tag']}: restored lr {r['restore'][0][1]} != {src}'s final lr {fin[src]}")
    pair = {r["tag"]: r["restore"] for r in out}
    for b in X.plan["rounds"][1]["blocks"]:
        X.need(pair.get(b["tags"]["U"]) == pair.get(b["tags"]["C"]), f"{b['tags']['U']} and {b['tags']['C']} restored different optimizers")
    return out


def seeds(X, recs, cells):
    s = X.plan["settings"]
    sys.path[:0] = [str(HERE.parent), str(HERE)]
    try:
        import go2_t32_launch as L
        reserved = dict(ppo=sorted(L.RESERVED_PPO_SEEDS), recording=sorted(L.RESERVED_SEEDS), refit=sorted(L.RESERVED_REFIT_SEEDS),
                        eval_used=sorted(L.EVAL_USED))
        L.check_config(dict(s))
        registry_ok = True
    except Exception as e:                                 # noqa: BLE001  (a registry failure is one finding)
        reserved, registry_ok = {}, f"{type(e).__name__}: {e}"
    X.need(registry_ok is True, f"seed registry: {registry_ok}")
    flat = lambda k: [v for row in s[k] for v in row]
    ev = {c["tag"]: sorted({c2["seed"] for c2 in cells if c2["tag"] == c["tag"]}) for c in cells}
    X.need(all(v == sorted(s["eval_seeds"]) for v in ev.values()), f"evaluation seeds per policy {ev}")
    return dict(plan=dict(ppo=flat("ppo_seeds"), recording={k: flat(k) for k in ("probe_seeds", "batch_seeds", "nominal_seeds", "calibration_seeds")},
                          refit=flat("refit_seeds"), eval=s["eval_seeds"], traces=[v for row in s["trace_seeds"] for v in row]),
                reserved_before_t32=reserved, recorded_seeds_match_plan=all(r["checks"].get("seed = plan") for r in recs),
                eval_seeds_by_policy=ev,
                clustering=["every policy (25 incl. START and OFF) is evaluated on the same seeds 90 + 91: comparisons are "
                            "paired by seed, but the trajectories diverge after the first reset, so this is common initial "
                            "conditions, not common commands", "one START (4 cells) is the reference of every block in R1, R2 "
                            "and the thresholds: block comparisons against START share START's sampling error",
                            "R2 / R3 blocks continue R1's blocks (U_2, C_2 from U_1,k; F_2 from F_1,k): rounds are not "
                            "independent replicates", "U, C, F and OFF of a block-round share one PPO seed by design; OFF_1,k "
                            "also shares M_1,k with U_1,k", "all refits share H24 / H24A, the T16 base sources and the split "
                            "rule's env IDs per block number (go2_t28_split.select(k) is the same in T28, T32 r1 and r2)"])


# ---------------------------------------------------------------- report
def text(res):
    L = [f"T32 RECONCILIATION {res['run']}: {'RECONCILED' if not res['problems'] else 'RECONCILIATION FAILED (%d)' % len(res['problems'])}"]
    th = res["tables"]["thresholds"]
    L.append(f"thresholds (bar.json t19; exposure {th['exposure_multiple']:g}x): " + "; ".join(
        f"x{f}: speed >= {th[f]['speed_min']:.2f}, track >= {th[f]['track_min']:.4f} (START {th['start'][f]['track_per_step']:.4f} - margin), "
        f"fall bar {th[f]['fall_bar']:g}" for f in (FS, FN)))
    L.append("START: " + "; ".join(f"x{f} falls {th['start'][f]['falls']} / {th['start'][f]['exposure_s']:.0f} s, speed "
                                  f"{th['start'][f]['speed_ratio']:.3f}, track {th['start'][f]['track_per_step']:.4f}" for f in (FS, FN)))
    for name in ("ONOFF", "R1", "R2", "R3"):
        for f, d in res["tables"][name].items():
            a, b = [k for k in d["rows"][0] if k != "block"]
            L.append(f"{name} x{f}: {a}/{b} falls {d['falls']}, gm (a+0.5)/(b+0.5) {d['gm_ratio']:.3f}" + (f", label {d['label']}" if d.get("label") else ""))
            for r in d["rows"]:
                L.append(f"  block {r['block']}: " + " | ".join(
                    f"{s} {r[s]['tag']} {r[s].get('falls')} falls / {r[s].get('exposure_s', 0):.0f} s, speed {r[s].get('speed_ratio', math.nan):.3f}, "
                    f"track {r[s].get('track_per_step', math.nan):.4f}, moves {r[s].get('moves')}" for s in (a, b)))
    L.append("MODELS: " + "; ".join(f"M_{m['round']},{m['block']} {m['model_sha256'][:12]} (refit {m['refit_sha256'][:12]}, init {str(m['init_sha256'])[:12]})"
                                    for m in res["checkpoints"]["models"]))
    L.append("POLICIES: " + "; ".join(f"{p['tag']} {p['policy_sha256'][:12]}" for p in res["checkpoints"]["policies"]))
    L.append(f"ARCHIVE: {res['archive']['files_checked']} recorded stage outputs re-hashed, {len(res['archive']['changed'])} changed")
    L.append("RECORDINGS (recording falls only; evaluation falls are the cells'):")
    for n, s in res["recordings"]["per_launch"].items():
        L.append(f"  {n} [{CATEGORY(n)}]: {s['recordings']} recordings, {s['env_steps']} env steps, {s['exposure_s']:.0f} s, "
                 f"{s['falls']} falls, {s['resets']} resets; by kind " + ", ".join(f"{k} {v['falls']}" for k, v in s["per_kind"].items()))
    ev = res["recordings"]["evaluation"]
    L.append(f"  evaluation cells: {ev['cells']} cells, {ev['exposure_s']:.0f} s, {ev['falls']} falls (by launch {ev['by_launch']})")
    a = res["falls_audit"]
    L.append(f"FALLS AUDIT: core {a['core']} = " + " + ".join(f"{n} {a['by_launch'][n]}" for n in CORE) +
             f"; r1 by kind {a['r1_by_kind']}; diagnostic {a['diagnostic']} = {a['traces_by_friction']}")
    L.append("FITTING (recipe M: o1 = 32 shared x0.30 streams of the batch, o2 = 32 nominal streams; the other halves, probe, "
             "calibration, shadow and traces never fitted):")
    for r in res["fitting"]:
        L.append(f"  M_{r['round']},{r['block']}: " + "; ".join(f"{t} {v['recording']} ({v['streams']} streams, {v['falls_in_streams']} falls, "
                                                               f"{v['training_falls']} in training after the E22 withholding)" for t, v in r["sources"].items()))
    L.append(f"LEAKAGE: {res['leakage']['never_fitted_checked']} never-fitted recordings checked, leaked {res['leakage']['leaked'] or 'none'}")
    for c in res["calibration"]:
        L.append(f"CALIBRATION M_{c['round']},{c['block']}: {c['mode']}; {c['complete_falls']} falls / {c['surviving']} surviving; w {c['chosen_w']}")
    L.append("OPTIMIZER: " + "; ".join(f"{o['tag']} lr {o['restore'][0][1] if o['restore'] else '?'} steps {o['restore'][0][2] if o['restore'] else '?'} "
                                      f"it {o['iterations']}" for o in res["optimizer"]) + f" (checkpoints read with torch: {res['torch']})")
    L += [f"  PROBLEM: {p}" for p in res["problems"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    global ROOT
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", required=True, help="the T32 launch folder (relative to --root)")
    a.add_argument("--out", required=True, help="a new folder")
    a.add_argument("--root", default=".", help="where the launch ran (manifest paths are relative to it) [.]")
    a.add_argument("--no-torch", action="store_true", help="skip the checkpoint reads even when torch is importable")
    x = a.parse_args(argv)
    ROOT, out = Path(x.root), Path(x.out)
    if out.exists() or not (R(x.run) / "t32_manifest.json").is_file():
        print(f"T32 RECONCILE: REFUSED ({out} exists or no {R(x.run) / 't32_manifest.json'})")
        return 2
    try:
        import torch  # noqa: F401
        torch_ok = not x.no_torch
    except ImportError:
        torch_ok = False
    try:
        X = Run(x.run)
    except (OSError, ValueError, KeyError) as e:
        print(f"T32 RECONCILE: REFUSED (the run's t32_manifest.json / completion.json / r1 manifest is not readable: {e!r})")
        return 2
    res = dict(run=str(x.run), torch=torch_ok)
    res["continuation"] = _safe(X, "continuation", lambda: continuation(X))
    pol, cells = _safe(X, "cells", lambda: cells_and_policies(X)) or ({}, [])
    res["tables"] = _safe(X, "tables", lambda: tables(X, pol))
    ck = _safe(X, "checkpoints", lambda: checkpoints(X, cells))
    res["checkpoints"], ref = ck if ck else (dict(models=[], policies=[]), {})
    res["archive"] = _safe(X, "archive", lambda: archive(X))
    rp = _safe(X, "recordings", lambda: recordings(X, ref)) or ([], {})
    recs, per = rp
    res["recordings"] = dict(per_launch=per, files=recs, evaluation=dict(
        cells=len(cells), exposure_s=sum(c["exposure_s"] for c in cells), falls=sum(c["falls"] for c in cells),
        by_launch={n: sum(c["falls"] for c in cells if c["launch"] == n) for n in CORE + ["r1_off"]}, cell_list=cells))
    res["falls_audit"] = _safe(X, "falls_audit", lambda: falls_audit(X, per))
    fr = _safe(X, "fitting", lambda: fitting(X, recs)) or ([], set())
    res["fitting"] = fr[0]
    res["leakage"] = _safe(X, "leakage", lambda: leakage(X, recs, fr[0], fr[1]))
    res["calibration"] = _safe(X, "calibration", lambda: calibration(X, recs, ref, torch_ok))
    res["optimizer"] = _safe(X, "optimizer", lambda: optimizer(X, res["checkpoints"], ref, torch_ok))
    res["seeds"] = _safe(X, "seeds", lambda: seeds(X, recs, cells))
    res["problems"] = X.P
    out.mkdir(parents=True)
    (out / "reconcile.json").write_text(json.dumps(res, indent=1, default=str))
    try:
        t = text(res)
    except Exception as e:                                   # noqa: BLE001  (the JSON is already written)
        t = f"T32 RECONCILIATION {res['run']}: RECONCILIATION FAILED (text not built: {type(e).__name__}: {e})\n" + \
            "".join(f"  PROBLEM: {p}\n" for p in X.P)
    (out / "reconcile.txt").write_text(t)
    print(t, end="")
    print(f"[t32-reconcile] {'RECONCILED' if not X.P else 'RECONCILIATION FAILED'}; wrote {out}")
    return 0 if not X.P else 1


def _safe(X, key, fn):
    """A missing or malformed file is one named problem in its section, never a crash of the whole reconciliation."""
    try:
        return fn()
    except Exception as e:                                   # noqa: BLE001
        X.P.append(f"{key}: {type(e).__name__}: {e}")
        return None


if __name__ == "__main__":
    sys.exit(main())
