#!/usr/bin/env python3
"""T37 (#25 follow-up) fresh training replication of the start-transient penalty effect. DRAFT 22 Dec 2026 (PI decision
22 Dec: FRESH TRAINING REPLICATION); not approved, never run. Protocol and frozen rule: CoGaR/t37_spawn/PROTOCOL.md;
scorer analysis/go2_t37_score.py (rule_sha256() == PINNED_RULE_SHA256, refused otherwise).

T29's launcher (go2_t29_launch.T29Confirm: fresh lanes, inventory, match, lock) with fresh PPO seeds 3701-3706 and runs
6701-6712 on the same six Mixed models (inventory 2459abb9af29), ON (-1.0) vs OFF (0.0) from H24A with its restored Adam
state and lr, 300 updates, T16's bank and share. No lane is adopted. Stages:
  import_check -> preflight -> validate -> smoke -> train -> match -> eval_spawn -> eval -> traces -> report -> verdict
  smoke       START, nominal, seed 163, 32 envs x 300 steps with env.episode_length_s=2.0 (Hydra override; the evaluator
              is unchanged): summary episode_length_s 2.0, 10 s commands, no pushes, every completed non-fall episode
              exactly 100 steps. Runs BEFORE training (the brief listed it after match): an override that does not apply
              stops the launch before 12 lanes of GPU are spent. Never scored.
  eval_spawn  every policy (START + 12) at x0.30 and nominal, seeds 160 + 161, 2.0 s episodes, 32 envs x 10,000 steps:
              eval_spawn/f{030,100}/<tag>_cmd10_ep2_s<seed>/ (outside eval/, so no T29 / T36 tool globs it); 52 cells.
  eval        T29's standard cell (20 s) on seed 162: 26 cells (movement guards G1, overall and later-phase falls).
  traces      T28's recorder (T32's trace_cmd: 64 envs x 5,000 steps, 10 s commands, 20 s episodes) on every tested
              policy at x0.30 and nominal, fresh seeds 3711-3723 / 3731-3743: 26 recordings, synchronized state, command,
              action, previous action, policy observation; traces/lanes.json binds each to its block model, H24 and the
              normalizer (t32_optimism.bind format) so model predictions can be computed offline (CPU). The recorder does
              not store model predictions.
  report      T29's (26 standard cells validated) + the 52 spawn cells (first 100 completed episodes per env: 6,400 starts
              per policy and friction), the smoke record, the standard phase split and the trace movement summary (G3).
Modes: --dry-run (plan.json + plan.txt in a fresh folder; reads no checkpoint), --validate-only (inventory; prints
"T37 INVENTORY sha256 <hex>"), real (T29's lock: T28 record + approval + --inventory-sha256; exit 0 complete, 1 not
complete, 2 refused).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t29_launch as t29  # noqa: E402  (T32 / T28 / T23 / T19 / T18 launchers: stdlib only at import)
from go2_t29_launch import t18, t32  # noqa: E402
from go2_d8_launch import AN_REL, MB_REL, StageError, eval_cmd, sha256  # noqa: E402
import go2_t37_score as score  # noqa: E402

CODE = t29.CODE + [f"{MB_REL}/go2_t37_launch.py", f"{AN_REL}/go2_t37_score.py"]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t37_launch.py", "test_go2_t37_score.py")] + t29.TESTS
PPO_SEEDS = (3701, 3702, 3703, 3704, 3705, 3706)
RUN_BASE = 6701                                     # ON_k = 6701 + 2 (k - 1), OFF_k = ON_k + 1: 6701-6712
EVAL_SEEDS = (162,)                                 # standard 20 s cells
SPAWN_SEEDS = (160, 161)
SMOKE_SEED, SMOKE_STEPS = 163, 300
TRACE_BASE = {0.30: 3710, 1.0: 3730}                # policy i (START, ON3701, OFF3701, ...) -> base + i + 1
FRICTIONS = (0.30, 1.0)
SPAWN_S, SPAWN_STEPS, WINDOW = 2.0, 100, 50         # 2.0 s / 0.02 s = 100 steps; start falls = length <= 50
OVERRIDE = "env.episode_length_s=2.0"
INVENTORY_SHA = score.FROZEN["inventory_sha256"]    # T29's validated inventory (same six models)
# reserved outside the launcher chain's sets: T29 (t29-confirm), T34 (t34-olddata-control 036b3dd), donor draft
OTHERS = dict(T29=dict(ppo=set(range(2901, 2907)), runs=set(range(6401, 6413)), seeds={92, 93}),
              T34=dict(ppo=set(range(9401, 9407)), runs=set(range(6501, 6519)), seeds={94, 95, 96, 97}),
              donor=dict(ppo=set(range(3601, 3607)), runs=set(range(6601, 6625)), seeds={120, 121, 124, 125}))
STAGES = (("import_check", "cpu"), ("preflight", "cpu"), ("validate", "cpu"), ("smoke", "gpu"), ("train", "gpu"),
          ("match", "cpu"), ("eval_spawn", "gpu"), ("eval", "gpu"), ("traces", "gpu"), ("report", "cpu"), ("verdict", "cpu"))
# measured seconds per unit: T28's lightly loaded run (lane, cell, record) and T32's r1_off on the shared GPU (lane, cell)
LIGHT = {k: s / n for k, (s, n) in t32.T28_MEASURED.items() if k in ("lane", "cell", "record")}
SHARED = {k: s / n for k, (s, n) in t29.T32_MEASURED.items()}
SHARED["record"] = LIGHT["record"] * SHARED["cell"] / LIGHT["cell"]      # shortcut: not measured shared; scaled like a cell


# ---------------------------------------------------------------- the plan (pure: no file is read or written)
def tags_in_order():
    return ["START"] + [f"{a}{s}" for s in PPO_SEEDS for a in t29.PENALTY]


def trace_seeds():
    return {f"{t}@{f:g}": TRACE_BASE[f] + i + 1 for f in FRICTIONS for i, t in enumerate(tags_in_order())}


def check_plan(ppo=PPO_SEEDS, ev=EVAL_SEEDS + SPAWN_SEEDS + (SMOKE_SEED,), traces=None, runs=None):
    """Every seed and run ID new: not in the launcher chain's reserved sets, not used by T32 (as run), T29, T34 or the
    donor draft, and distinct from each other."""
    u = t29.used_by_t32()
    traces = list(trace_seeds().values()) if traces is None else list(traces)
    runs = runs or [RUN_BASE + i for i in range(2 * len(ppo))]
    o = {k: set().union(*(x[k] for x in OTHERS.values())) for k in ("ppo", "runs", "seeds")}
    used_seeds = t32.EVAL_USED | t32.RESERVED_SEEDS | u["eval"] | u["rec"] | o["seeds"]
    p = []
    bad = set(ppo) & (t32.RESERVED_PPO_SEEDS | u["ppo"] | o["ppo"])
    if len(set(ppo)) != len(ppo) or bad:
        p.append(f"PPO seeds {list(ppo)} repeat or reuse {sorted(bad)}")
    allseeds = list(ev) + traces
    bad = set(allseeds) & (used_seeds | set(ppo))
    if len(set(allseeds)) != len(allseeds) or bad:
        p.append(f"evaluation / smoke / trace seeds repeat or reuse {sorted(bad)}")
    bad = set(runs) & (t32.RESERVED_RUNS | u["runs"] | o["runs"])
    if len(set(runs)) != len(runs) or bad:
        p.append(f"run IDs {list(runs)} repeat or reuse {sorted(bad)}")
    if p:
        raise StageError("; ".join(p))


def spawn_cell_dir(out, tag, f, s):
    return Path(out) / "eval_spawn" / f"f{round(f * 100):03d}" / f"{tag}_cmd10_ep2_s{s}"


def plan(out):
    check_plan()
    out = Path(out)
    with t32.swapped(t29, PPO_SEEDS=PPO_SEEDS, EVAL_SEEDS=EVAL_SEEDS, RUN_BASE=RUN_BASE, check_plan=lambda: None, score=score):
        P = t29.plan(out)
    P.pop("budget")
    P["protocol"] = "T37 fresh training replication of the start-transient penalty effect, draft 22 Dec 2026"
    tags, ts = tags_in_order(), trace_seeds()
    P["spawn_cells"] = {t: [str(spawn_cell_dir(out, t, f, s)) for f in FRICTIONS for s in SPAWN_SEEDS] for t in tags}
    P["smoke"] = dict(tag="START", friction=1.0, seed=SMOKE_SEED, envs=32, steps=SMOKE_STEPS,
                      cell=str(out / "smoke" / "f100" / f"START_cmd10_ep2_s{SMOKE_SEED}"))
    blk = {t: b["block"] for b in P["blocks"] for t in b["tags"].values()}
    P["traces"] = [dict(tag=t, block=blk.get(t, 0), friction=f, seed=ts[f"{t}@{f:g}"],
                        out=str(out / "traces" / f"{t}_f{round(f * 100):03d}.npz")) for f in FRICTIONS for t in tags]
    P.update(spawn_seeds=list(SPAWN_SEEDS), override=OVERRIDE, adopted=False)
    c = P["counts"]
    c.update(spawn_cells=sum(map(len, P["spawn_cells"].values())), smoke_cells=1, traces=len(P["traces"]))
    P["budget"] = budget(c)
    return P


def budget(c):
    """GPU hours at the measured rates (LIGHT, SHARED); the smoke counted as one cell (mostly Isaac Sim start-up);
    spawn cells assumed to cost a standard cell (reset overhead unmeasured; the smoke measures seconds per env-step)."""
    n = dict(lane=c["trainings"], cell=c["cells"] + c["spawn_cells"] + c["smoke_cells"], record=c["traces"])
    h = lambda r: sum(n[k] * r[k] for k in n) / 3600
    return dict(units=n, light_h=h(LIGHT), shared_h=h(SHARED), light_per_unit_s=LIGHT, shared_per_unit_s=SHARED,
                note="GPU stages only; queue and CPU stages excluded; shared record rate scaled from the cell rates (not measured)")


def plan_text(P):
    c, g = P["counts"], P["budget"]
    L = [f"T37 plan ({P['protocol']}); out {P['out']}", f"rule sha256 {P['rule_sha256']} (go2_t37_score.rule_sha256)",
         f"fresh lanes (nothing adopted): H24A with restored Adam state + lr, {P['ppo_iterations']} updates, T16 bank; "
         f"spawn seeds {SPAWN_SEEDS} with {OVERRIDE}; standard seed {EVAL_SEEDS}; smoke seed {SMOKE_SEED}"]
    for b in P["blocks"]:
        L.append(f"block {b['block']} ({b['source']} refit {b['refit']}): PPO seed {b['seed']}; model {b['model']}")
        for a, t in b["tags"].items():
            L.append(f"  lane {t} run {b['runs'][t]} penalty {b['penalty'][a]:g}; spawn {', '.join(P['spawn_cells'][t])}; "
                     f"standard {', '.join(b['cells'][t])}")
    L.append(f"smoke: {P['smoke']['cell']} ({P['smoke']['envs']} envs x {P['smoke']['steps']} steps)")
    L.append("traces: " + ", ".join(f"{x['tag']} x{x['friction']:g} s{x['seed']}" for x in P["traces"]))
    L.append(f"COUNTS: {c['blocks']} blocks, {c['trainings']} trainings, {c['spawn_cells']} spawn cells, {c['cells']} standard "
             f"cells ({c['start_cells']} START), {c['smoke_cells']} smoke cell, {c['traces']} traces")
    L.append(f"GPU estimate: light {g['light_h']:.2f} h, shared {g['shared_h']:.2f} h (units {g['units']}); {g['note']}")
    return "\n".join(L)


def launch_settings(P, records, digest, t28_args=None):
    s = t29.launch_settings(P, records, digest, t28_args=t28_args)
    s["t37"] = dict(spawn_seeds=list(SPAWN_SEEDS), smoke_seed=SMOKE_SEED, smoke_steps=SMOKE_STEPS, spawn_episode_length_s=SPAWN_S,
                    spawn_steps=SPAWN_STEPS, window=WINDOW, override=OVERRIDE, traces=P["traces"], rule_sha256=P["rule_sha256"])
    return s


# ---------------------------------------------------------------- cell and trace readers (numpy only, no Isaac Sim)
def episodes(folder):
    with open(Path(folder) / "episodes.csv", newline="") as f:
        return [dict(env=int(r["env"]), start=int(r["start"]), length=int(r["length"]), fall=r["fall"] == "True",
                     censored=r["censored"] == "True") for r in csv.DictReader(f)]


def spawn_cell(folder, seed, friction, envs, steps, ep_steps=SPAWN_STEPS, window=WINDOW):
    """A 2.0 s spawn cell: the D8 validation (go2_d8_qualify_score.validate: task, envs, steps, seed, std, 10 s commands,
    no pushes, complete env-steps, falls, friction record) plus: summary episode_length_s 2.0 and command range [10, 10];
    no episode longer than ep_steps; every completed non-fall episode exactly ep_steps; per env the first steps //
    ep_steps completed episodes (by start), which no fall can remove. Raises go2_d8_score.CellInvalid."""
    import go2_d8_qualify_score as qs
    import go2_d8_score as sc
    c = qs.validate(folder, 10, seed, friction, envs, steps)
    summ = json.loads((Path(folder) / "episodes_summary.json").read_text())
    eps, n_first, p = episodes(folder), steps // ep_steps, []
    if summ.get("episode_length_s") != SPAWN_S:
        p.append(f"episode_length_s {summ.get('episode_length_s')!r}, expected {SPAWN_S} (the override did not apply)")
    if [float(x) for x in summ.get("command_resampling_time_range_s") or []] != [10.0, 10.0]:
        p.append(f"command_resampling_time_range_s {summ.get('command_resampling_time_range_s')!r}")
    longest = max((e["length"] for e in eps), default=0)
    if longest > ep_steps:
        p.append(f"an episode of {longest} steps (> {ep_steps})")
    short = [e for e in eps if not e["censored"] and not e["fall"] and e["length"] != ep_steps]
    if short:
        p.append(f"{len(short)} completed non-fall episodes not {ep_steps} steps (e.g. {short[0]['length']})")
    first = []
    for env in range(envs):
        done = sorted((e for e in eps if e["env"] == env and not e["censored"]), key=lambda e: e["start"])
        if len(done) < n_first:
            p.append(f"env {env}: {len(done)} completed episodes, fewer than {n_first}")
        first += done[:n_first]
    if p:
        raise sc.CellInvalid(f"{folder}: " + "; ".join(p))
    keep = {k: v for k, v in c.items() if k not in ("lengths", "fall_mask")}
    return dict(keep, episode_length_s=summ["episode_length_s"], max_length=longest, nonfall_not_100=len(short),
                starts=len(first), start_falls=sum(e["fall"] and e["length"] <= window for e in first),
                falls_51_100=sum(e["fall"] and window < e["length"] <= ep_steps for e in first))


def phases(folder):
    """Falls of a standard 20 s cell by episode step: 1-50, 51-500 (first command), 501-1000 (after the 10 s change)."""
    eps = [e for e in episodes(folder) if e["fall"] and not e["censored"]]
    return {"1-50": sum(e["length"] <= 50 for e in eps), "51-500": sum(50 < e["length"] <= 500 for e in eps),
            "501-1000": sum(e["length"] > 500 for e in eps)}


def trace_movement(npz, window=WINDOW):
    """First-second movement of a trace: rows with episode_step 1..window (every episode start, falls included until the
    fall); progress = base velocity along the command direction (next_state[..., :2] . c / |c|), speed = |v|, both summed
    and divided by the summed commanded speed |c| on the same rows."""
    import numpy as np
    with np.load(npz, allow_pickle=False) as z:
        step, v, c = z["episode_step"], z["next_state"][..., :2].astype(np.float64), z["command"][..., :2].astype(np.float64)
    m = (step >= 1) & (step <= window)
    cn = np.linalg.norm(c, axis=-1)
    prog = (v * c).sum(-1) / np.maximum(cn, 1e-9)
    cmd = float(cn[m].sum())
    return dict(rows_50=int(m.sum()), starts=int((step == 1).sum()), cmd_sum=cmd, progress_sum=float(prog[m].sum()),
                speed_sum=float(np.linalg.norm(v, axis=-1)[m].sum()),
                progress_ratio_50=float(prog[m].sum()) / cmd if cmd > 0 else 0.0,
                speed_ratio_50=float(np.linalg.norm(v, axis=-1)[m].sum()) / cmd if cmd > 0 else 0.0)


def smoke_problems(folder, seed, envs, steps, start_sha):
    import go2_d8_score as sc
    try:
        c = spawn_cell(folder, seed, 1.0, envs, steps)
    except sc.CellInvalid as e:
        return [str(e)], None
    p = [] if c["checkpoint_sha256"] == start_sha else [f"smoke evaluated {c['checkpoint_sha256'][:12]}, not START"]
    if c["starts"] != envs * (steps // SPAWN_STEPS):
        p.append(f"{c['starts']} starts, expected {envs * (steps // SPAWN_STEPS)}")
    return p, c


# ---------------------------------------------------------------- the launch
class T37Replication(t29.T29Confirm):
    """T29's fresh-lane launch on fresh seeds and runs, plus the smoke, spawn cells, traces and T37's verdict."""
    STAGES = STAGES
    LABEL = "T37 fresh training replication of the start-transient penalty effect"
    PROTOCOL = "T37 fresh training replication (#25 follow-up): T29's launcher, fresh seeds, spawn cells, traces"

    @classmethod
    def tables(cls):
        return dict(super().tables(), code=CODE, approves="T37 replication launch approved")

    def X(self):
        return self.S("t37")

    def smoke_dir(self):
        return self.out / "smoke" / "f100" / f"START_cmd10_ep2_s{self.X()['smoke_seed']}"

    def commands(self):
        c = super().commands()
        c["preflight"] = [[self.py(), "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS]]
        X, PY, S = self.X(), self.py(), self.S
        pol = lambda t: self.inp("start_policy") if t == "START" else f"{{{t}_policy}}"
        spawn = lambda t, f, s, cell, steps: [str(x) for x in eval_cmd(PY, pol(t), s, 10, f, cell / "episodes.csv",
                                                                       S("eval_envs"), steps)] + [X["override"]]
        tags = ("START",) + self.arms()
        c["smoke"] = [spawn("START", 1.0, X["smoke_seed"], self.smoke_dir(), X["smoke_steps"])]
        c["eval_spawn"] = [spawn(t, f, s, spawn_cell_dir(self.out, t, f, s), S("eval_steps"))
                           for f in S("eval_frictions") for t in tags for s in X["spawn_seeds"]]
        c["traces"] = [t32.trace_cmd(self, dict(x, policy=pol(x["tag"]))) for x in X["traces"]]
        return c

    def _cells(self, stage, cmds):
        """Run evaluator cells (T23's eval loop for another stage name): fresh folder, log copied, friction read-back."""
        pol = {f"{{{t}_policy}}": p for t, (p, _) in self.policies().items()} if stage != "smoke" else {}
        outs, walls = [], {}
        for cmd in cmds:
            cmd = [pol.get(x, x) for x in cmd]
            cell = Path(cmd[cmd.index("--out_csv") + 1]).parent
            cell.mkdir(parents=True, exist_ok=False)
            t0 = time.time()
            code, log = self.call(stage, f"{cell.parent.name}_{cell.name}", cmd, gpu=True, need_mb=8192)
            walls[f"{cell.parent.name}/{cell.name}"] = time.time() - t0
            shutil.copyfile(log, cell / "eval.log")
            shifted = float(cmd[cmd.index("--friction-scale") + 1]) != 1.0
            if shifted != ("[friction] verified in the simulator" in log.read_text(errors="replace")):
                raise StageError(f"friction record in {log} does not match the condition (shifted {shifted})")
            if not (cell / "episodes_summary.json").is_file():
                raise StageError(f"no summary for {cell} (exit {code})")
            outs += [cell / "episodes_summary.json", cell / "episodes.csv"]
        return outs, walls

    def stage_smoke(self):
        X = self.X()
        outs, walls = self._cells("smoke", self.commands()["smoke"])
        envs, steps = self.S("eval_envs"), X["smoke_steps"]
        p, c = smoke_problems(self.smoke_dir(), X["smoke_seed"], envs, steps, self.manifest["inputs"]["start_policy"]["sha256"])
        wall = sum(walls.values())
        j = self.out / "smoke" / "smoke.json"
        j.write_text(json.dumps(dict(ok=not p, problems=p, cell=c, wall_s=wall, s_per_env_step=wall / (envs * steps),
                                     standard_cell_s_per_env_step=dict(light=LIGHT["cell"] / 320000, shared=SHARED["cell"] / 320000),
                                     note="never scored; the s per env-step includes Isaac Sim start-up"), indent=1, default=float))
        if p:
            raise StageError("smoke: " + "; ".join(p) + " (no scored cell runs; the fallback evaluator flag needs a new pin and approval)")
        return outs + [j], f"override applied: episode_length_s 2.0, {c['starts']} starts, every time-out 100 steps ({wall:.0f} s)"

    def stage_eval_spawn(self):
        outs, walls = self._cells("eval_spawn", self.commands()["eval_spawn"])
        p = self.out / "eval_spawn" / "cells.json"
        p.write_text(json.dumps(dict(wall_s=walls), indent=1))
        return outs + [p], f"{len(walls)} spawn cells, {sum(walls.values()) / max(len(walls), 1):.0f} s per cell"

    def stage_traces(self):
        pols = self.policies()
        outs, entries, envs, steps = [], [], self.S("envs_record"), self.S("batch_steps")
        for x in self.X()["traces"]:
            path, want = pols[x["tag"]]
            npz = Path(x["out"])
            npz.parent.mkdir(parents=True, exist_ok=True)
            code, log = self.call("traces", npz.stem, t32.trace_cmd(self, dict(x, policy=path)), gpu=True, need_mb=8192)
            if not npz.is_file():
                raise StageError(f"the recorder wrote no {npz} (exit {code}; {log})")
            if (x["friction"] != 1.0) != ("[friction] verified in the simulator" in log.read_text(errors="replace")):
                raise StageError(f"{npz}: friction read-back in {log} does not match x{x['friction']}")
            e = t32.t19.collection_entry(npz, f"trace x{x['friction']:g}", x["block"])
            q = t32.t28.recording_problems(e, want, x["friction"], envs, steps, x["seed"])
            if q:
                raise StageError(f"{npz}: {'; '.join(q)}")
            os.chmod(npz, 0o444)
            entries.append(dict(e, tag=x["tag"], planned_friction=x["friction"]))   # e["friction"] is None at nominal
            outs += [npz, log]
        p = self.out / "traces" / "collection_log.json"
        p.write_text(json.dumps(t32.t19.collection_log(entries), indent=1))
        m = self.out / "traces" / "lanes.json"
        m.write_text(json.dumps(self.lanes_manifest(entries), indent=1))
        return outs + [p, m], f"{len(entries)} traces of {len({e['tag'] for e in entries})} tested policies"

    def lanes_manifest(self, entries):
        """t32_optimism.bind's manifest (norm, lanes: name, block, arm, friction, recordings, model, reference_model);
        START's traces under 'start' (bind reads only norm and lanes). T38's check_design wants 3 blocks x ON/OFF/F
        and refuses this 6-block ON/OFF manifest as written."""
        ref = lambda k: dict(path=self.inp(k), sha256=self.manifest["inputs"][k]["sha256"])
        pair = {t: p for p in self.T()["pairs"] for t in (p["ON"], p["OFF"])}
        lanes, start = [], []
        for e in entries:
            rec = dict(name=f"{e['tag']}_f{round(e['planned_friction'] * 100):03d}", friction=e["planned_friction"],
                       recordings=[dict(path=e["file"], sha256=e["sha256"])])
            if e["tag"] == "START":
                start.append(rec)
                continue
            p = pair[e["tag"]]
            lanes.append(dict(rec, block=p["block"], arm="ON" if e["tag"] == p["ON"] else "OFF",
                              model=dict(path=p["model"], sha256=p["model_sha256"]), reference_model=dict(ref("h24_model"), name="H24")))
        return dict(protocol=self.PROTOCOL, norm=ref("t16_norm"), lanes=lanes, start=start)

    def pipeline_checks(self):
        return dict(super().pipeline_checks(), smoke_passed=t18._file_ok(self.out / "smoke" / "smoke.json", lambda x: json.loads(x)["ok"]))

    def spawn_report(self, want):
        """The 52 spawn cells: exactly the expected folders, each valid (spawn_cell), evaluated with want[tag], equal to the
        files the eval_spawn stage recorded; pooled per policy and friction over the spawn seeds."""
        import go2_d8_score as sc
        X, envs, steps = self.X(), self.S("eval_envs"), self.S("eval_steps")
        expected = {spawn_cell_dir(self.out, t, f, s).resolve() for t in want for f in self.S("eval_frictions") for s in X["spawn_seeds"]}
        on_disk = {p.resolve() for p in (self.out / "eval_spawn").glob("*/*") if p.is_dir()}
        if expected != on_disk:
            raise StageError(f"spawn cells: missing {sorted(map(str, expected - on_disk))[:3]}, unexpected {sorted(map(str, on_disk - expected))[:3]}")
        recorded = (self.status("eval_spawn") or {}).get("outputs") or {}
        pooled, cells = {}, []
        for f in self.S("eval_frictions"):
            for t, sha in want.items():
                rows = []
                for s in X["spawn_seeds"]:
                    folder = spawn_cell_dir(self.out, t, f, s)
                    try:
                        c = spawn_cell(folder, s, f, envs, steps)
                    except sc.CellInvalid as e:
                        raise StageError(f"invalid spawn cell: {e}") from e
                    if c["checkpoint_sha256"] != sha:
                        raise StageError(f"{folder}: evaluated {c['checkpoint_sha256'][:12]}, not {t}'s policy {sha[:12]}")
                    for name, key in (("episodes_summary.json", "episodes_summary_sha256"), ("episodes.csv", "episodes_csv_sha256")):
                        if recorded.get(os.path.relpath((folder / name).resolve(), self.out.resolve())) != c[key]:
                            raise StageError(f"{folder / name} is not the file the eval_spawn stage recorded")
                    rows.append(c)
                    cells.append(dict(tag=t, friction=f, seed=s, **{k: c[k] for k in (
                        "folder", "checkpoint_sha256", "episodes_summary_sha256", "episodes_csv_sha256", "eval_log_sha256",
                        "start_falls", "starts", "falls_51_100", "falls", "exposure_s", "episode_length_s", "max_length")}))
                pooled[f"{t}@{f:g}"] = dict(
                    start_falls=sum(c["start_falls"] for c in rows), starts=sum(c["starts"] for c in rows),
                    falls_51_100=sum(c["falls_51_100"] for c in rows), falls=sum(c["falls"] for c in rows),
                    speed_ratio=sum(c["speed_ratio"] for c in rows) / len(rows), track_per_step=sum(c["track_per_step"] for c in rows) / len(rows),
                    episode_length_s=sorted({c["episode_length_s"] for c in rows}), max_length=max(c["max_length"] for c in rows),
                    nonfall_not_100=sum(c["nonfall_not_100"] for c in rows), seeds=list(X["spawn_seeds"]))
        return pooled, cells

    def standard_report(self, want):
        """Each standard cell at 20.0 s episodes (refused otherwise) and its fall phases, pooled per policy and friction."""
        out = {}
        for f in self.S("eval_frictions"):
            for t in want:
                tot = {"1-50": 0, "51-500": 0, "501-1000": 0}
                for s in self.S("eval_seeds"):
                    cell = self.cell(t, f, s)
                    e = json.loads((cell / "episodes_summary.json").read_text()).get("episode_length_s")
                    if e != 20.0:
                        raise StageError(f"{cell}: standard cell with episode_length_s {e!r}, not 20.0")
                    tot = {k: tot[k] + v for k, v in phases(cell).items()}
                out[f"{t}@{f:g}"] = tot
        return out

    def trace_report(self, want):
        log = json.loads((self.out / "traces" / "collection_log.json").read_text())
        out = {}
        for e in log["entries"]:
            if sha256(e["file"]) != e["sha256"] or e["deployed_policy_sha256"] != want[e["tag"]]:
                raise StageError(f"trace {e['file']} changed since the traces stage or is not {e['tag']}'s policy")
            out[f"{e['tag']}@{e['planned_friction']:g}"] = dict(trace_movement(e["file"]), seed=e["seed"], sha256=e["sha256"])
        if len(out) != len(self.X()["traces"]):
            raise StageError(f"{len(out)} traces recorded, {len(self.X()['traces'])} planned")
        return out

    def stage_report(self):
        outs, note = super().stage_report()                  # T29's: 26 standard cells validated, pairs, inventory, match
        p = self.out / "report" / "report.json"
        rep = json.loads(p.read_text())
        want = {t: h for t, (_, h) in self.policies().items()}
        rep["spawn"], rep["spawn_cells"] = self.spawn_report(want)
        rep["standard_phases"] = self.standard_report(want)
        rep["traces"] = self.trace_report(want)
        rep["smoke"] = json.loads((self.out / "smoke" / "smoke.json").read_text())
        p.write_text(json.dumps(rep, indent=1, default=float))
        return outs, note + f"; {len(rep['spawn_cells'])} spawn cells and {len(rep['traces'])} traces validated"

    def stage_verdict(self):
        if score.rule_sha256() != self.X()["rule_sha256"]:
            raise StageError(f"the scorer's rule {score.rule_sha256()[:12]} is not the launch's {self.X()['rule_sha256'][:12]}")
        try:
            v = score.launch_verdict(self.out)
        except score.ScoreInvalid as e:
            raise StageError(f"verdict refused: {e}") from e
        p = self.out / "verdict" / "verdict.json"
        p.write_text(json.dumps(v, indent=1, default=float))
        p.with_suffix(".txt").write_text(score.text(v))
        return [p, p.with_suffix(".txt")], v["label"]


def completion(L):
    """T32's completion (every stage done, outputs unchanged, 26 validated standard cells) + 52 spawn cells, 26 traces and
    a T37 outcome."""
    problems = t32.round_completion(L)
    try:
        rep = json.loads((L.out / "report" / "report.json").read_text())
        want = len(L.X()["spawn_seeds"]) * len(L.S("eval_frictions")) * (1 + len(L.arms()))
        if len(rep.get("spawn_cells", [])) != want:
            problems.append(f"report validated {len(rep.get('spawn_cells', []))} spawn cells, not {want}")
        if len(rep.get("traces", {})) != len(L.X()["traces"]):
            problems.append(f"report holds {len(rep.get('traces', {}))} traces, not {len(L.X()['traces'])}")
    except (OSError, ValueError) as e:
        problems.append(f"no readable report ({e!r})")
    try:
        out = json.loads((L.out / "verdict" / "verdict.json").read_text())["outcome"]
        if out not in score.OUTCOMES:
            problems.append(f"outcome {out} is not a T37 outcome")
    except (OSError, ValueError, KeyError) as e:
        out = None
        problems.append(f"no readable verdict ({e!r})")
    (L.out / "completion.json").write_text(json.dumps(dict(complete=not problems, problems=problems, outcome=out,
                                                           stopped_early=None), indent=1))
    return problems


# ---------------------------------------------------------------- command line
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--t28-verified", default=t29.T28_VERIFY)
    p.add_argument("--t28-sha256", default=t29.T28_VERIFY_SHA)
    p.add_argument("--t28-root", default=t32.T28_ROOT)
    p.add_argument("--approval", default=None)
    p.add_argument("--inventory-sha256", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry", default=None)
    p.add_argument("--start-policy", default=None, help="H24A's policy file (default T18's registered path)")
    p.add_argument("--rsl-root", default=None)
    a = p.parse_args(argv)
    t28_args = dict(t28_verified=str(Path(a.t28_verified).resolve()), t28_sha=a.t28_sha256.strip().lower(),
                    t28_root=str(Path(a.t28_root).resolve()))
    try:
        if a.dry_run:
            out = a.out or Path(tempfile.mkdtemp(prefix="t37_dry_")) / "plan"
            if out.exists():
                raise StageError(f"{out} exists: the dry run writes only to a fresh folder")
            P = plan(out)
            out.mkdir(parents=True)
            (out / "plan.json").write_text(json.dumps(P, indent=1))
            (out / "plan.txt").write_text(plan_text(P) + "\n")
            print("[t37] DRY RUN: nothing runs; no checkpoint is read\n" + plan_text(P) + f"\n[t37] plan written to {out}")
            return 0
        if a.validate_only:
            if a.out and a.out.exists():
                raise StageError(f"{a.out} exists")
            q, recs, digest = t29.inventory(**t28_args)
            if not q and digest != INVENTORY_SHA:
                q = [f"inventory {digest} is not T29's validated {INVENTORY_SHA} (the same six models)"]
            print(json.dumps(recs, indent=1))
            if a.out:
                a.out.mkdir(parents=True)
                (a.out / "inventory.json").write_text(json.dumps(dict(ok=not q, problems=q, records=recs, digest=digest), indent=1))
            print("".join(f"[t37] PROBLEM {x}\n" for x in q) + (f"T37 INVENTORY sha256 {digest}" if not q else "[t37] INVENTORY REFUSED"))
            return 0 if not q else 2
        lock = dict(t28_verified=t28_args["t28_verified"], t28_sha256=a.t28_sha256, t28_root=t28_args["t28_root"], recipe="M",
                    approval=a.approval, inventory_sha256=a.inventory_sha256)
        q, recs, digest = t29.inventory(**t28_args)
        if not q and digest != INVENTORY_SHA:
            q = [f"inventory {digest} is not T29's validated {INVENTORY_SHA}"]
        out = a.out or Path("logs/p2") / time.strftime("t37_replication_%m%d_%H%M", time.gmtime())
        P = plan(out)
        s = launch_settings(P, recs, digest, t28_args=t28_args) if not q else dict(t29={})
        problems = q + t29.lock_problems(lock, s)
        if problems:
            print("[t37] REFUSED (real mode is locked): " + "; ".join(problems))
            return 2
        lock.update(t28_sha256=t28_args["t28_sha"], t28=t32.t28_evidence(lock["t28_verified"], lock["t28_root"], "M")[1])
        if a.resume:
            L = T37Replication(out, root=".")
            m = L.manifest
            if json.dumps({k: v for k, v in m["settings"].items() if k in s}, sort_keys=True) != json.dumps(s, sort_keys=True) or \
                    any((m["approval"] or {}).get(k) != lock.get(k) for k in ("t28_sha256", "t28_root", "recipe", "t28", "inventory_sha256")):
                raise StageError("--resume: the settings, the inventory or the T28 record differ from the launch's")
        else:
            if out.exists():
                raise StageError(f"{out} exists: T37 starts in a fresh folder (or --resume it)")
            T37Replication.init(out, lock, dict(start_policy=a.start_policy) if a.start_policy else {}, s, root=".", rsl_root=a.rsl_root)
            (out / "plan.json").write_text(json.dumps(P, indent=1))
            (out / "plan.txt").write_text(plan_text(P) + "\n")
            L = T37Replication(out, root=".")
        res = L.run(retry=a.retry)
        problems = completion(L)
        v = out / "verdict" / "verdict.txt"
        print((v.read_text() if v.is_file() else "") + f"[t37] run {res}; " + ("COMPLETE" if not problems else "NOT COMPLETE: " + "; ".join(problems)))
        return 0 if not problems else 1
    except StageError as e:
        print(f"[t37] ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
