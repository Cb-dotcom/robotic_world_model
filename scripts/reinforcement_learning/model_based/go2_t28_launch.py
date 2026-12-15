#!/usr/bin/env python3
"""T28 (#23) staged launcher: does a refit on mixed x0.30 + nominal feedback keep nominal walking? Draft 15 Dec 2026.

go2_t19_launch.T19Launch (per_pair, fresh calibration) with T23's restored optimizer, two refits per block and three PPO
arms per block k, all from unchanged H24A (START) with its saved Adam state and learning rate and PPO seed k:
  F = Frozen (frozen H24); S = Shift-only (H24 refit on 32 shared + 32 more fresh x0.30 streams); M = Mixed (H24 refit on
  the same 32 shared x0.30 streams + 32 fresh nominal streams). START is evaluated once on the common evaluation seeds.
Per block: probe, x0.30 fitting batch, nominal fitting batch and calibration, each 64 x 5,000 with H24A; the split stage
(go2_t28_split.py) takes whole env streams by the fixed seeded rule, audits provenance and held-out overlap; each refit
pools T16's sources + o1 (shared) + o2 (S: the other x0.30 half, M: the nominal half): 320,000 fresh transitions per arm
before the E22 split, checked equal. The shared source gives identical training and withheld files in both refits
(checked by hash). Refit (T25's fitter at d05fa29, uniform draw), the same stop recalibration on the block's calibration
recording, Q1 + Q3 gate, PPO (300 updates), go2_d8_match per pair (F vs S, F vs M: only the world model differs), and the
Adam step counts after every lane (6,000 + 20 per update). Evaluation: every policy at x0.30 and nominal. Verdict:
analysis/go2_t28_score.py on the validated report and the frozen bar (bar.json, written and hashed at init).
A refit's draws are replayed on CPU (analysis/go2_t28_draws.py: by source and friction, startup draws included).
Rounds: one per refit, named <block><S|M> (r1S, r1M, ...); recordings and the split are per block (record/r<block>).
Stages, gates, retries and exit codes as go2_t19_launch.py (+ split and draws, CPU); the approval row is "T28 launch
approved". Console lines keep #19's "[t19]" prefix.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t23_launch as t23  # noqa: E402
from go2_t23_launch import t18, t19  # noqa: E402
from go2_d8_launch import AN_REL, MB_REL, RSL_REL, TASK, StageError, sha256  # noqa: E402
import go2_t28_score as score  # noqa: E402
import go2_t28_split as split  # noqa: E402

_n = [n for n, _ in t19.STAGES]
STAGES = t19.STAGES[:_n.index("prepare")] + (("split", "cpu"),) + t19.STAGES[_n.index("prepare"):_n.index("retrain")] + \
    (("draws", "cpu"),) + t19.STAGES[_n.index("retrain"):]
CODE = t23.CODE + [f"{MB_REL}/go2_t28_launch.py", f"{MB_REL}/go2_t28_split.py", f"{AN_REL}/go2_t28_score.py",
                   f"{AN_REL}/go2_t28_draws.py"]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t28_launch.py", "test_go2_t28_score.py", "test_go2_t28_split.py",
                                         "test_go2_t25_fit_pair.py")] + t23.TESTS
T23_RUN = "logs/p2/t23_restored_1209_1136"
T24_REC = "logs/p2/t24_nominal_rec_1210_1103"
# held out besides T19's list (T16 probes, 913, 914, round 0, every T28 probe and calibration): T23's probes and
# calibrations and the T24 nominal traces (the only T24-T27 diagnostic recordings; T25-T27 recorded nothing new)
EXTRA_HELD = {f"t23_{k}_r{r}": (f"{T23_RUN}/record/r{r}/{k}.npz", None) for r in (1, 2, 3) for k in ("probe", "calibration")}
EXTRA_HELD.update(t24_nominal_ur6001=(f"{T24_REC}/UR6001_f1.0_s951/rec.npz", "5a09bb0d904d"),
                  t24_nominal_ur6003=(f"{T24_REC}/UR6003_f1.0_s952/rec.npz", "35a6a766ebcd"))
INPUTS = dict(t23.INPUTS, **EXTRA_HELD)
INPUTS["start_policy"] = (INPUTS["start_policy"][0], "c9602925006d")        # H24A only
APPROVES = "T28 launch approved"
SETTINGS = {k: v for k, v in t23.SETTINGS.items() if k != "early_updates"}
SETTINGS.update(ppo_seeds=[8001, 8002, 8003], run_base=5801, probe_seeds=[961, 962, 963], batch_seeds=[141, 142, 143],
                nominal_seeds=[144, 145, 146], calibration_seeds=[964, 965, 966], refit_seeds=[55, 56, 57], eval_seeds=[80, 81],
                nominal_steps=5000, split_envs=32)
KINDS = ("probe", "batch", "nominal", "calibration")
ARMS = ("F", "S", "M")
FRESH_PER_ARM = 320_000
START_OPTIMIZER = (4298, {6000}, "2.562891e-04")          # H24A: iteration, Adam steps, learning rate
# every seed and run registered by #16-#19, T20-T25 (launchers, approvals scripts, decisions-log)
RESERVED_SEEDS = t23.RESERVED_SEEDS | set(range(931, 937)) | {111, 112, 113} | {70, 71} | {951, 952, 953}
EVAL_USED = set(range(42, 52)) | set(range(60, 64)) | {70, 71}
RESERVED_REFIT_SEEDS = {1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 21, 22, 23}       # + T17's paired fit seeds 21-23
RESERVED_PPO_SEEDS = t23.RESERVED_PPO_SEEDS | {2999, 6001, 6002, 6003}
RESERVED_RUNS = t23.RESERVED_RUNS | {5299} | set(range(5401, 5410))
T19_COMPLETION = t19.completion_problems
RATE = t23.RATE
adam_steps = t23.adam_steps


def blk(r):
    """Block number of a round (refit) name such as '2M', or of a block number."""
    return int(str(r).rstrip("SM"))


def blocks_of(s):
    return [dict(seed=seed, F=f"F{seed}", S=f"S{seed}", M=f"M{seed}", round=i + 1) for i, seed in enumerate(s["ppo_seeds"])]


def lanes(s):
    """#19's pairs: (block index, PPO seed, F tag, updated tag, round) for F vs S and F vs M."""
    return [(b["round"] - 1, b["seed"], b["F"], b[a], f"{b['round']}{a}") for b in blocks_of(s) for a in ("S", "M")]


def runs_of(s):
    return {f"{a}{seed}": s["run_base"] + 3 * i + j for i, seed in enumerate(s["ppo_seeds"]) for j, a in enumerate(ARMS)}


def cells_of(s):
    return (1 + 3 * len(s["ppo_seeds"])) * len(s["eval_frictions"]) * len(s["eval_seeds"])


def check_settings(s, root="."):
    try:
        score.check_bar(s["bar"])
    except score.BarInvalid as e:
        raise StageError(f"bar: {e}") from e
    if s["design"] != "per_pair" or s["calibration"] != "fresh":
        raise StageError("T28 is per_pair with a fresh calibration per block")
    if s["friction"] != s["bar"]["t19"]["shifted_friction"] or sorted(s["eval_frictions"]) != sorted([s["friction"], 1.0]):
        raise StageError(f"friction x{s['friction']} (the bar's x{s['bar']['t19']['shifted_friction']}); every policy at it and "
                         f"nominal: {s['eval_frictions']}")
    ppo = s["ppo_seeds"]
    R = len(ppo)
    if R < s["bar"]["t19"]["min_pairs"] or len(set(ppo)) != R or set(ppo) & RESERVED_PPO_SEEDS:
        raise StageError(f"PPO seeds: at least {s['bar']['t19']['min_pairs']} distinct new seeds, not {sorted(RESERVED_PPO_SEEDS)}: {ppo}")
    for k in ("probe_seeds", "batch_seeds", "nominal_seeds", "calibration_seeds", "refit_seeds"):
        if len(s[k]) != R:
            raise StageError(f"{k}: {R} needed, {len(s[k])} given")
    rec = [x for k in ("probe_seeds", "batch_seeds", "nominal_seeds", "calibration_seeds") for x in s[k]]
    if len(set(rec)) != len(rec) or set(rec) & RESERVED_SEEDS:
        raise StageError(f"recording seeds must be distinct and new: {rec}")
    if len(set(s["refit_seeds"])) != R or set(s["refit_seeds"]) & RESERVED_REFIT_SEEDS:
        raise StageError(f"refit seeds must be distinct and new (not {sorted(RESERVED_REFIT_SEEDS)}): {s['refit_seeds']}")
    ev = s["eval_seeds"]
    if len(ev) < 2 or len(set(ev)) != len(ev) or set(ev) & (RESERVED_SEEDS | EVAL_USED | set(rec)):
        raise StageError(f"evaluation seeds must be distinct and new (42-51, 60-63, 70, 71 are used): {ev}")
    if s["envs_record"] * s["batch_steps"] != FRESH_PER_ARM or s["nominal_steps"] != s["batch_steps"] or \
            2 * s["split_envs"] != s["envs_record"]:
        raise StageError(f"fresh data: {s['envs_record']} x {s['batch_steps']} x0.30 and {s['envs_record']} x {s['nominal_steps']} "
                         f"nominal, {s['split_envs']} streams each way: each arm needs {FRESH_PER_ARM} transitions")
    if s["ppo_iterations"] != 300 or s["start_bank"] != "t16" or not set(s["ppo_gate"]) <= set(t18.t16.GATES):
        raise StageError("300 PPO updates, start bank t16 (the H24A recipe) and a PPO gate from Q1-Q4")
    runs = runs_of(s)
    if set(runs.values()) & RESERVED_RUNS:
        raise StageError(f"run IDs {sorted(runs.values())} reuse {sorted(set(runs.values()) & RESERVED_RUNS)}")
    busy = sorted(str(d) for r in runs.values() for d in (Path(root) / "logs" / "offline" / "go2_flat").glob(f"*_{r}"))
    if busy:
        raise StageError(f"run IDs already used: {busy}")
    s["runs"] = runs


def recording_problems(e, start_sha, friction, envs, steps, seed):
    """One recording's collection entry (go2_t19_launch.collection_entry) against what was asked."""
    p = []
    if e["deployed_policy_sha256"] != start_sha:
        p.append(f"recorded policy {str(e['deployed_policy_sha256'])[:12]} != start {start_sha[:12]}")
    if friction == 1.0 and e["friction"] is not None:
        p.append(f"nominal recording has friction x{e['friction']}")
    if friction != 1.0 and not (e["friction"] == friction and e["friction_verified"]):
        p.append(f"friction x{e['friction']} (verified {e['friction_verified']}), expected x{friction}")
    if (e["envs"], e["steps"], e["seed"]) != (envs, steps, seed):
        p.append(f"{e['envs']} x {e['steps']} seed {e['seed']}, expected {envs} x {steps} seed {seed}")
    return p


def fresh_count(paths):
    """Recorded transitions (envs x steps from the metadata) of an arm's fresh sources."""
    import numpy as np
    n = 0
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            m = json.loads(str(z["metadata"]))
        n += int(m["num_envs"]) * int(m["num_steps"])
    return n


def tree(folder):
    folder = Path(folder)
    return {str(p.relative_to(folder)): sha256(p) for p in sorted(folder.rglob("*")) if p.is_file()}


class T28Launch(t19.T19Launch):
    STAGES = STAGES
    TAG = "t28"
    PROTOCOL = "T28 retention: Frozen vs Shift-only vs Mixed refit, H24A's optimizer restored (#23; scored under the frozen bar)"

    @staticmethod
    def tables():
        return dict(inputs=INPUTS, code=CODE, settings=dict(SETTINGS, bar=score.BAR), check=check_settings, approves=APPROVES)

    # ------------------------------------------------------------ blocks, rounds (= refits), arms, paths
    def blocks(self):
        return blocks_of(self.manifest["settings"])

    def rounds(self):
        return [f"{b['round']}{a}" for b in self.blocks() for a in ("S", "M")]

    def lanes(self):
        return lanes(self.manifest["settings"])

    def arms(self):
        return tuple(b[a] for b in self.blocks() for a in ARMS)

    def seed(self, key, r):
        return self.S(key)[blk(r) - 1]

    def rec(self, r):
        return self.out / "record" / f"r{blk(r)}"

    def split_dir(self, r):
        return self.out / "split" / f"r{blk(r)}"

    def fresh(self, r):
        """An arm's two fresh sources: o1 = the shared x0.30 streams, o2 = the other x0.30 half (S) or the nominal half (M)."""
        d = self.split_dir(r)
        return d / "shared.npz", d / ("shift_rest.npz" if str(r).endswith("S") else "nominal_half.npz")

    def held_out(self):
        return list(dict.fromkeys(super().held_out() + [self.inp(k) for k in EXTRA_HELD]))

    def frictions_of(self, tag):
        return self.S("eval_frictions")

    def e3(self, wm, out, rec=None, data=None):
        """T18's E3 suite with the startup check's o1 withheld episodes read from the shared slice (source o1)."""
        cmds = super().e3(wm, out, rec, data)
        old = f"o1_withheld={Path(rec) / 'batch.npz'}:"
        new = f"o1_withheld={self.out / 'split' / Path(rec).name / 'shared.npz'}:"
        return [[str(x).replace(old, new) for x in c] for c in cmds]

    def policies(self):
        out = {"START": (self.inp("start_policy"), self.manifest["inputs"]["start_policy"]["sha256"])}
        for a in self.arms():
            out[a] = (json.loads((self.out / "train" / f"{a}.json").read_text())["policy"], t18.trained_policy(self, a))
        return out

    # ------------------------------------------------------------ commands
    def commands(self):
        cmds = super().commands()
        PY, S, o = self.py(), self.S, self.out
        start = self.inp("start_policy")
        t16_sources = [(x["tag"], x["sub"], self.t16_manifest()["sources"][x["tag"]]["path"]) for x in self.t16_manifest()["source_order"]]

        def record(b, kind):
            return [PY, f"{RSL_REL}/record_pre_reset_transitions.py", "--task", TASK, "--checkpoint", start, "--num_envs",
                    S("envs_record"), "--num_steps", S(f"{kind}_steps"), "--seed", S(f"{kind}_seeds")[b - 1], "--cmd_resample_s",
                    "10", "--friction-scale", 1.0 if kind == "nominal" else S("friction"), "--headless", "--out", self.rec(b) / f"{kind}.npz"]

        def prepare(r):
            o1, o2 = self.fresh(r)
            src = t16_sources + [("o1", "o1", o1), ("o2", "o2", o2)]
            return [PY, f"{MB_REL}/go2_multistage_prepare.py", *[x for t, sub, p in src for x in ("--source", f"{t}:{sub}:{p}")],
                    *[x for p in self.held_out() for x in ("--probe", p)], "--reset-torque", "zero", "--normalizer", "none",
                    "--out", self.data(r)]

        def train(seed, arm):
            sd, rs = self.bank(1)
            return [PY, f"{MB_REL}/e1_train.py", "--wm-checkpoint", self.models()[arm], "--penalty-weight", S("penalty_weight"),
                    "--reward-contract", "s2", "--asset-trace", self.inp("e16_asset"), "--start-data", sd,
                    "--init-policy-checkpoint", start, "--init-policy-optimizer", "--max-iterations", S("ppo_iterations"),
                    "--startup-resets", rs, "--startup-share", "{q}", "paper_warm", S("runs")[arm], "go2_flat", "--seed", seed]
        blocks = [b["round"] for b in self.blocks()]
        cmds.update({
            "preflight": [[PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS]],
            "record": [record(b, k) for b in blocks for k in KINDS],
            "split": [[PY, f"{MB_REL}/go2_t28_split.py", "--block", b, "--x030", self.rec(b) / "batch.npz", "--nominal",
                       self.rec(b) / "nominal.npz", "--start-sha256", self.manifest["inputs"]["start_policy"]["sha256"],
                       "--friction", S("friction"), "--envs", S("envs_record"), "--steps", S("batch_steps"), "--take",
                       S("split_envs"), *[x for p in self.held_out() for x in ("--held-out", p)], "--out", self.split_dir(b)]
                      for b in blocks],
            "prepare": [prepare(r) for r in self.rounds()],
            "draws": [[PY, f"{AN_REL}/go2_t28_draws.py", "--pool", self.data(r), "--pilot", o / "refit" / f"r{r}" / "wm.pt.pilot.json",
                       "--out", o / "draws" / f"r{r}"] for r in self.rounds()],
            "train": [train(b["seed"], b[a]) for b in self.blocks() for a in ARMS],
            "match": [[PY, f"{AN_REL}/go2_d8_match.py", "--f8", f"{{{F}_run_args}}", "--u8", f"{{{U}_run_args}}",
                       "--expect", o / "match" / f"expect_{U}.json"] for _, _, F, U, _ in self.lanes()],
            "eval": [t18.d8.eval_cmd(PY, start if t == "START" else f"{{{t}_policy}}", s, 10, f, self.cell(t, f, s) / "episodes.csv",
                                     S("eval_envs"), S("eval_steps"))
                     for f in S("eval_frictions") for t in ("START",) + self.arms() for s in S("eval_seeds")],
            "verdict": [[PY, f"{AN_REL}/go2_t28_score.py", "--report", o / "report" / "report.json", "--bar", o / "bar.json",
                         "--out", o / "verdict" / "verdict.json"]]})
        return {k: [[str(x) for x in c] for c in v] for k, v in cmds.items()}

    def budget(self):
        """GPU seconds at the measured ter-ws-3 rates (go2_t23_launch.RATE) by stage, low and high."""
        s = self.manifest["settings"]
        R = len(s["ppo_seeds"])
        n = dict(record=len(KINDS) * R, refit=2 * R, retrain=2 * R, train=3 * R, eval=cells_of(s))
        rate = dict(record=RATE["record"], refit=RATE["refit"], retrain=RATE["retrain"], train=RATE["lane"], eval=RATE["cell"])
        by = {k: tuple(n[k] * (v if isinstance(v, int) else v[i]) for i in (0, 1)) for k, v in rate.items()}
        lo, hi = (sum(x[i] for x in by.values()) for i in (0, 1))
        return {"per_pair": dict(rounds=2 * R, lanes=3 * R, cells=n["eval"], counts=n, by_stage_s=by, low_h=lo / 3600, total_h=hi / 3600)}

    def plan_text(self):
        s, a = self.manifest["settings"], self.manifest["approval"]
        g = self.budget()["per_pair"]
        L = [f"T28 {self.out}; HEAD {self.manifest['head'][:12]}; GPU stages "
             f"{'allowed (' + a['date'] + ' ' + a['time'] + ')' if a else 'NOT allowed (no T28 approval row)'}; "
             f"rule record {self.manifest['rule_record']}; bar.json {self.manifest['bar_sha256'][:12]}",
             f"start gate evidence: {'ok' if (self.manifest['start_gate_evidence'] or {}).get('ok') else 'NOT ok'}; "
             f"record {self.manifest['start_gate_record']}",
             "blocks: " + ", ".join(f"seed {b['seed']}: F {s['runs'][b['F']]} / S {s['runs'][b['S']]} / M {s['runs'][b['M']]}"
                                    for b in self.blocks()),
             f"split rule: {split.RULE}", "settings:"]
        L += [f"  {k} = {json.dumps(v)}" for k, v in s.items() if k != "bar"]
        for stage, cmds in self.commands().items():
            L.append(f"[{stage}] {dict(STAGES)[stage].upper()}")
            L += [f"  {' '.join(c)}" for c in cmds]
        L.append(f"GPU at measured ter-ws-3 rates: {g['low_h']:.1f}-{g['total_h']:.1f} h ({g['counts']['record']} recordings, "
                 f"{g['rounds']} refits, {g['lanes']} lanes, {g['cells']} cells)")
        return "\n".join(L)

    # ------------------------------------------------------------ stages
    def stage_record(self):
        want = self.manifest["inputs"]["start_policy"]["sha256"]
        outs, entries = [], []
        todo = [(b["round"], k) for b in self.blocks() for k in KINDS]
        for cmd, (b, kind) in zip(self.commands()["record"], todo):
            npz = self.rec(b) / f"{kind}.npz"
            npz.parent.mkdir(parents=True, exist_ok=True)
            code, log = self.call("record", f"r{b}_{kind}", cmd, gpu=True, need_mb=8192)
            if not npz.is_file():
                raise StageError(f"the recorder wrote no {npz} (exit {code}; {log})")
            shifted = kind != "nominal"
            if shifted != ("[friction] verified in the simulator" in log.read_text(errors="replace")):
                raise StageError(f"{npz}: friction read-back in {log} does not match a {'x0.30' if shifted else 'nominal'} recording")
            e = t19.collection_entry(npz, kind, b)
            p = recording_problems(e, want, self.S("friction") if shifted else 1.0, self.S("envs_record"),
                                   self.S(f"{kind}_steps"), self.S(f"{kind}_seeds")[b - 1])
            if p:
                raise StageError(f"{npz}: {'; '.join(p)}")
            os.chmod(npz, 0o444)
            entries.append(e)
            outs += [npz, log]
        if len({e["sha256"] for e in entries}) != len(entries):
            raise StageError("two recordings are the same file")
        p = self.out / "record" / "collection_log.json"
        log = t19.collection_log(entries)
        p.write_text(json.dumps(log, indent=1))
        counts = {f"r{b['round']}": t19.calibration_counts(self.calibration(b["round"])) for b in self.blocks()}
        (self.out / "record" / "calibration_counts.json").write_text(json.dumps(counts, indent=1))
        for b in self.blocks():
            t19.calibration_gate(counts[f"r{b['round']}"], b["round"])
        note = "; ".join(f"{k}: {v['falls']} falls in {v['exposure_s']:.0f} s" for k, v in log["per_kind"].items())
        return outs + [p, self.out / "record" / "calibration_counts.json"], note

    def stage_split(self):
        coll = {e["file"]: e["sha256"] for e in json.loads((self.out / "record" / "collection_log.json").read_text())["entries"]}
        outs = []
        for cmd, b in zip(self.commands()["split"], [x["round"] for x in self.blocks()]):
            d = self.split_dir(b)
            d.parent.mkdir(parents=True, exist_ok=True)
            code, log = self.call("split", f"r{b}", cmd)
            pj = d / "provenance.json"
            if code != 0 or not pj.is_file():
                raise StageError(f"block {b}: the split refused or wrote nothing (exit {code}; {log})")
            pv = json.loads(pj.read_text())
            want = split.select(b, self.S("envs_record"), self.S("split_envs"))
            problems = [] if pv["audit"]["ok"] else ["the held-out overlap audit failed"]
            problems += [] if pv["env_ids"] == want else [f"env IDs {pv['env_ids']} are not the fixed rule's {want}"]
            for k, f in (("x030", "batch.npz"), ("nominal", "nominal.npz")):
                if pv["sources"][k]["sha256"] != coll.get(str(self.rec(b) / f)) or sha256(self.rec(b) / f) != pv["sources"][k]["sha256"]:
                    problems.append(f"{k} source is not the recorded {f}")
            for r, x in pv["slices"].items():
                if sha256(x["path"]) != x["sha256"] or Path(x["path"]).resolve() != (d / f"{r}.npz").resolve():
                    problems.append(f"slice {r} changed or misplaced")
            if set(want["shared"]) & set(want["shift_rest"]) or pv["fresh_env_steps"] != dict(shift_only=FRESH_PER_ARM, mixed=FRESH_PER_ARM):
                problems.append(f"fresh env steps {pv['fresh_env_steps']}")
            if problems:
                raise StageError(f"block {b}: {'; '.join(problems)} ({pj})")
            for r in pv["slices"]:
                os.chmod(d / f"{r}.npz", 0o444)
            outs += [d / f"{r}.npz" for r in pv["slices"]] + [pj, log]
        return outs, f"{len(self.blocks())} blocks split by the fixed rule; provenance and overlap audit ok against {len(self.held_out())} held-out recordings"

    def stage_prepare(self):
        n = {r: fresh_count(self.fresh(r)) for r in self.rounds()}
        if set(n.values()) != {FRESH_PER_ARM}:
            raise StageError(f"fresh recorded transitions per arm must all be {FRESH_PER_ARM}: {n}")
        outs, note = super().stage_prepare()
        start, same, problems = self.manifest["inputs"]["start_policy"]["sha256"], {}, []
        for r in self.rounds():
            m = json.loads((self.data(r) / "manifest.json").read_text())
            for t, p in zip(("o1", "o2"), self.fresh(r)):
                if m["sources"][t]["checkpoint_sha256"] != start or m["sources"][t]["sha256"] != sha256(p):
                    problems.append(f"r{r} {t}: not {p} recorded with the start policy")
        for b in self.blocks():
            a, c = (self.data(f"{b['round']}{x}") for x in ("S", "M"))
            ta, tc = tree(a / "o1"), tree(c / "o1")
            ma, mc = (json.loads((d / "manifest.json").read_text()) for d in (a, c))
            ok = ta == tc and bool(ta) and ma["outputs"]["o1_withheld_sha256"] == mc["outputs"]["o1_withheld_sha256"] and \
                ma["sources"]["o1"] == mc["sources"]["o1"]
            same[f"r{b['round']}"] = dict(ok=ok, files=len(ta), o1_withheld_sha256=ma["outputs"]["o1_withheld_sha256"],
                                          o1_tree_sha256=sha256_text(json.dumps(ta, sort_keys=True)))
            if not ok:
                problems.append(f"block {b['round']}: the shared source's training / withheld files differ between the refits")
        p = self.out / "prepare" / "shared_split.json"
        p.write_text(json.dumps(dict(ok=not problems, blocks=same, fresh_transitions=n, problems=problems), indent=1))
        if problems:
            raise StageError("; ".join(problems))
        return outs + [p], note + f"; shared source identical in both refits of {len(same)} blocks; {FRESH_PER_ARM} fresh transitions per arm"

    def stage_refit(self):
        outs, note = super().stage_refit()
        keys = ("eligible_forecast", "startup_forecast", "num_mini_batches", "mini_batch_size", "max_grad_norm", "script_sha256",
                "event_weight", "init_sha256", "norm_sha256", "forecast", "iterations", "lr")
        rec = {r: json.loads((self.out / "refit" / f"r{r}" / "wm.pt.pilot.json").read_text()) for r in self.rounds()}
        fixed = {r: {k: p.get(k) for k in keys} for r, p in rec.items()}
        if len({json.dumps(v, sort_keys=True) for v in fixed.values()}) != 1 or next(iter(fixed.values()))["event_weight"] is not None:
            raise StageError(f"refits differ in fit compute or use a weighted draw: {fixed}")
        for b in self.blocks():
            if rec[f"{b['round']}S"]["seed"] != rec[f"{b['round']}M"]["seed"]:
                raise StageError(f"block {b['round']}: the two refits use different seeds")
        return outs, note + "; fit compute identical in every refit, uniform draw"

    def stage_draws(self):
        outs, summ = [], {}
        for cmd, r in zip(self.commands()["draws"], self.rounds()):
            code, log = self.call("draws", f"r{r}", cmd)
            j = self.out / "draws" / f"r{r}" / "draws.json"
            if code != 0 or not j.is_file():
                raise StageError(f"r{r}: the draw replay does not reproduce the refit (exit {code}; {log})")
            d = json.loads(j.read_text())
            if d["draws_sha256"] != json.loads((self.out / "refit" / f"r{r}" / "wm.pt.pilot.json").read_text())["draws_sha256"]:
                raise StageError(f"r{r}: draws.json is not this refit's")
            summ[f"r{r}"] = {k: d[k] for k in ("by_source", "by_friction", "standard_draws", "startup_draws", "startup_minibatches")}
            outs += [j, j.with_suffix(".txt"), log]
        p = self.out / "draws" / "summary.json"
        p.write_text(json.dumps(dict(ok=True, fits=summ), indent=1))
        return outs + [p], f"{len(summ)} refits' draws reproduced (by source and friction, startup included)"

    def stage_retrain(self):
        outs, note = super().stage_retrain()
        w = {f"r{r}": json.loads((self.out / "retrain" / f"r{r}" / "run" / "option1.json").read_text())["chosen_w"] for r in self.rounds()}
        p = self.out / "retrain" / "stop_settings.json"
        p.write_text(json.dumps(dict(chosen_w=w, calibration={f"r{r}": str(self.calibration(r)) for r in self.rounds()}), indent=1))
        return outs + [p], note

    def stage_train(self):
        it0, steps0, lr0 = adam_steps(self.inp("start_policy"))
        if (it0, steps0, f"{lr0:.6e}") != START_OPTIMIZER:
            raise StageError(f"the start policy's optimizer is iteration {it0}, Adam steps {sorted(steps0)}, lr {lr0:.6e}; "
                             f"expected {START_OPTIMIZER}")
        outs, note = t18.T18Launch.stage_train(self)
        n, base = self.S("ppo_iterations"), min(steps0)
        for arm in self.arms():
            p = self.out / "train" / f"{arm}.json"
            rec = json.loads(p.read_text())
            text = (self.out / "train" / f"{arm}.log").read_text(errors="replace")
            line = re.findall(r"^\[t22\] optimizer continued from (\S+): learning rate (\S+), Adam steps \[(\d+)\]$", text, re.M)
            want = [(str(Path(self.inp("start_policy")).resolve()), f"{lr0:.6e}", base)]
            if [(str(Path(x).resolve()), y, int(z)) for x, y, z in line] != want or not re.search(r"; saved optimizer$", text, re.M):
                raise StageError(f"{arm}: the log does not show the restored optimizer ({line})")
            for k in (3, n):
                f = Path(rec["run_dir"]) / f"policy_{it0 + k - 1}.pt"
                it, st, _ = adam_steps(f)
                if it != it0 + k - 1 or st != {base + t23.STEPS_PER_UPDATE * k}:
                    raise StageError(f"{arm}: {f.name} has iteration {it} and Adam steps {sorted(st)}, expected {base + t23.STEPS_PER_UPDATE * k}")
            rec.update(optimizer="restored")
            p.write_text(json.dumps(rec, indent=1))
        return outs, note + f"; restored optimizer and Adam steps checked at 3 and {n} updates"

    def stage_match(self):
        outs = []
        for cmd, (_, seed, F, U, r) in zip(self.commands()["match"], self.lanes()):
            tr = {a: json.loads((self.out / "train" / f"{a}.json").read_text()) for a in (F, U)}
            expect = dict(head=self.manifest["head"], seed=seed, task="go2_flat", mode="paper_warm",
                          init_policy_sha256=self.manifest["inputs"]["start_policy"]["sha256"],
                          startup_resets_sha256=sha256(self.bank(r)[1]), startup_reset_share=self._q(r),
                          max_iterations=self.S("ppo_iterations"), penalty_weight=self.S("penalty_weight"),
                          wm_f8_sha256=self.manifest["inputs"]["h24_model"]["sha256"], wm_u8_sha256=sha256(self.round_model(r)),
                          rsl_rl_commit=self.manifest["rsl_rl_rwm"]["head"])
            ej = self.out / "match" / f"expect_{U}.json"
            ej.write_text(json.dumps(expect, indent=1))
            ra = {f"{{{a}_run_args}}": str(Path(tr[a]["run_dir"]) / "run_args.json") for a in (F, U)}
            self.call("match", f"pair_{U}", [ra.get(x, x) for x in cmd])
            log = self.out / "match" / f"pair_{U}.log"
            if "MATCH: True" not in log.read_text():
                raise StageError(f"{F} vs {U}: the arms differ beyond the world model ({log})")
            outs += [ej, log]
        return outs, f"{len(outs) // 2} pairs (F vs S, F vs M) differ only in the world model (same clean HEAD)"

    stage_eval = t23.T23Launch.stage_eval

    def pipeline_checks(self):
        o = self.out
        ok = lambda p, k="ok": t18._file_ok(p, lambda x: json.loads(x)[k])
        return dict(split_and_leak=all(ok(self.data(r) / "manifest.json", "split_check_ok") for r in self.rounds())
                    and ok(o / "prepare" / "leak_coverage.json"),
                    provenance_audit=all(t18._file_ok(self.split_dir(b["round"]) / "provenance.json",
                                                      lambda x: json.loads(x)["audit"]["ok"]) for b in self.blocks()),
                    shared_split_identical=ok(o / "prepare" / "shared_split.json"),
                    t16_reproduced=all(ok(self.data(r).parent / "reproduction.json") for r in self.rounds()),
                    draws_reproduced=ok(o / "draws" / "summary.json"),
                    run_args_match=all(t18._file_ok(o / "match" / f"pair_{U}.log", lambda x: "MATCH: True" in x)
                                       for _, _, _, U, _ in self.lanes()))

    def stage_report(self):
        t0 = time.time()
        if sha256(self.inp("start_policy")) != self.manifest["inputs"]["start_policy"]["sha256"]:
            raise StageError("the start policy changed since init")
        want = {t: h for t, (_, h) in self.policies().items()}
        pooled, cells = t23.validated_cells(self, want)
        coll = json.loads((self.out / "record" / "collection_log.json").read_text())
        for e in coll["entries"]:
            if sha256(e["file"]) != e["sha256"]:
                raise StageError(f"recording changed since the record stage: {e['file']}")
        admitted = {}
        for r in self.rounds():
            m = json.loads((self.data(r) / "manifest.json").read_text())
            admitted[f"r{r}"] = dict(fresh_transitions=fresh_count(self.fresh(r)), fresh_sources={t: dict(
                path=m["sources"][t]["path"], sha256=m["sources"][t]["sha256"], counts=m["sources"][t]["counts"]) for t in ("o1", "o2")},
                startup_reset_share=m["startup_reset_share"])
        trains = {a: json.loads((self.out / "train" / f"{a}.json").read_text()) for a in self.arms()}
        rep = dict(label="T28 retention: Frozen vs Shift-only vs Mixed refit (#23)", policies=pooled, validated_cells=cells,
                   validation_s=time.time() - t0, blocks=[{k: b[k] for k in ("seed", "F", "S", "M", "round")} for b in self.blocks()],
                   collection=coll, admitted=admitted,
                   provenance={f"r{b['round']}": json.loads((self.split_dir(b["round"]) / "provenance.json").read_text()) for b in self.blocks()},
                   draws=json.loads((self.out / "draws" / "summary.json").read_text())["fits"],
                   stop_settings=json.loads((self.out / "retrain" / "stop_settings.json").read_text()),
                   e3_before_after=json.loads((self.out / "e3_after" / "compare.json").read_text())["before_after"],
                   train={a: dict(policy_sha256=t["policy_sha256"], optimizer=t.get("optimizer"), wall_s=t["wall_s"],
                                  realized_startup_share=t["realized_startup_share"]) for a, t in trains.items()},
                   eval_cell_wall_s=json.loads((self.out / "eval" / "cells.json").read_text())["wall_s"], verdicts=t18.verdicts(self))
        p = self.out / "report" / "report.json"
        p.write_text(json.dumps(rep, indent=1, default=float))
        p.with_suffix(".txt").write_text(t19.report_text(rep) + "\n")
        return [p, p.with_suffix(".txt")], f"pipeline {rep['verdicts']['pipeline']}; start gate {rep['verdicts']['start_gate']}"

    def stage_verdict(self):
        outs, note = super().stage_verdict()
        if note == "OUTCOME: INCOMPLETE":
            raise StageError("the scorer found missing cells: INCOMPLETE, no verdict")
        return outs, note


def sha256_text(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()


def completion_problems(L):
    """go2_t19_launch.completion_problems with T28's cell count and readout labels."""
    problems = [p for p in T19_COMPLETION(L) if not p.startswith(("report validated", "unknown outcome"))]
    try:
        got = len(json.loads((L.out / "report" / "report.json").read_text())["validated_cells"])
        if got != cells_of(L.manifest["settings"]):
            problems.append(f"report validated {got} cells, not {cells_of(L.manifest['settings'])}")
        out = json.loads((L.out / "verdict" / "verdict.json").read_text())["outcome"]
        if out not in score.OUTCOMES:
            problems.append(f"outcome {out} is not a T28 readout")
    except (OSError, ValueError, KeyError) as e:
        problems.append(f"no readable validated report or verdict ({e!r})")
    (L.out / "completion.json").write_text(json.dumps(dict(complete=not problems, problems=problems), indent=1))
    return problems


def main(argv=None):
    """go2_t19_launch.main with T28's class, settings, inputs, rule and completion."""
    names = ("T19Launch", "SETTINGS", "STAGES", "APPROVES", "INPUTS", "completion_problems", "score")
    saved = {k: getattr(t19, k) for k in names}
    try:
        t19.T19Launch, t19.SETTINGS, t19.STAGES, t19.APPROVES, t19.INPUTS = T28Launch, SETTINGS, STAGES, APPROVES, INPUTS
        t19.completion_problems, t19.score = completion_problems, score
        return t19.main(argv)
    finally:
        for k, v in saved.items():
            setattr(t19, k, v)


if __name__ == "__main__":
    sys.exit(main())
