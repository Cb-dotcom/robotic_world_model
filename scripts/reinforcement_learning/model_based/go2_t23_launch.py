#!/usr/bin/env python3
"""T23 (#23) staged launcher: the #19 online comparison on fresh seeds, with H24A's optimizer restored. Draft 9 Dec 2026.

go2_t19_launch.T19Launch (design per_pair) with three PPO arms per block k, all from unchanged H24A (START) with PPO seed k:
  FR = frozen H24, UR = H24 refit on block k's fresh H24A x0.30 collection then recalibrated (the #18 / #19 recipe), both
  continuing H24A's saved Adam state and learning rate (--init-policy-optimizer); FN = frozen H24 with a new optimizer.
FR and UR differ only in the world model (go2_d8_match, as #19); FR and FN only in the optimizer option (checked here).
After each lane: the optimizer line in its log, and the Adam step count in its saved policies (FR / UR: H24A's + 20 per
update; FN: 20 per update) at 3, 53 and 300 updates. Evaluation (evaluation seeds common to every policy):
  300 updates   START, FR, UR at x0.30 and nominal
  53 updates    FR, UR, FN at nominal (policy_<start + 52>.pt; the train stage records its sha256)
Verdict: analysis/go2_t23_score.py on the validated report and the frozen bar (bar.json, written and hashed at init).
Stages, gates, retries and exit codes as go2_t19_launch.py; the approval row is "T23 launch approved".
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t19_launch as t19  # noqa: E402
from go2_t19_launch import t18  # noqa: E402
from go2_d8_launch import AN_REL, MB_REL, StageError, sha256  # noqa: E402
import go2_t23_score as score  # noqa: E402

STAGES = t19.STAGES
CODE = t19.CODE + [f"{MB_REL}/go2_t23_launch.py", f"{AN_REL}/go2_t23_score.py"]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t23_launch.py", "test_go2_t23_score.py", "test_t22_optimizer.py")] + t19.TESTS
INPUTS = t19.INPUTS
APPROVES = "T23 launch approved"
SETTINGS = dict(t19.SETTINGS)
SETTINGS.update(design="per_pair", ppo_seeds=[6001, 6002, 6003], run_base=5401, probe_seeds=[931, 932, 933],
                batch_seeds=[111, 112, 113], calibration_seeds=[934, 935, 936], refit_seeds=[5, 6, 7], eval_seeds=[70, 71],
                early_updates=53)
CHOICE = t19.CHOICE | {"early_updates"}
# every seed and run used by a Go2 launch so far (#18, #19, #20, T21, T22 included)
RESERVED_SEEDS = t19.RESERVED_SEEDS | set(range(918, 924)) | {106, 107, 108} | {50, 51} | set(range(60, 64))
RESERVED_PPO_SEEDS = t19.RESERVED_PPO_SEEDS | {1001, 1002, 1003, 2001, 2002, 2003}
RESERVED_RUNS = t19.RESERVED_RUNS | set(range(5031, 5037)) | {5201, 5202, 5203, 5211, 5212, 5213, 5221, 5311, 5312, 5313, 5321, 5322, 5323}
RESTORED = ("FR", "UR")
T19_COMPLETION = t19.completion_problems   # main() swaps t19.completion_problems for ours; keep the original (run 1209_1136 recursed)
STEPS_PER_UPDATE = 20                    # 5 epochs x 4 mini-batches
# shortcut: measured ter-ws-3 rates (#19 7 Dec, T21b 8 Dec, T22 9 Dec): recording 340 s, refit 1,744 s, recalibration 113 s,
# PPO 1,400-2,260 s per lane, cell 410-560 s; not rescaled when a setting changes
RATE = dict(record=340, refit=1744, retrain=113, lane=(1400, 2260), cell=(410, 560))


def lanes(s):
    """[(block index, PPO seed, FR tag, UR tag, round)]: UR uses round (block) k's model."""
    return [(i, seed, f"FR{seed}", f"UR{seed}", i + 1) for i, seed in enumerate(s["ppo_seeds"])]


def runs_of(s):
    return {f"{a}{seed}": s["run_base"] + 3 * i + j for i, seed in enumerate(s["ppo_seeds"]) for j, a in enumerate(("FR", "UR", "FN"))}


def cells_of(s):
    n = len(s["ppo_seeds"])
    return dict(final=(1 + 2 * n) * len(s["eval_frictions"]) * len(s["eval_seeds"]), early=3 * n * len(s["eval_seeds"]))


def check_settings(s, root="."):
    try:
        score.check_bar(s["bar"])
    except score.BarInvalid as e:
        raise StageError(f"bar: {e}") from e
    if s["design"] != "per_pair" or s["calibration"] != "fresh":
        raise StageError("T23 is per_pair with a fresh calibration per block")
    ppo = s["ppo_seeds"]
    if len(ppo) < s["bar"]["t19"]["min_pairs"] or len(set(ppo)) != len(ppo) or set(ppo) & RESERVED_PPO_SEEDS:
        raise StageError(f"PPO seeds: at least {s['bar']['t19']['min_pairs']} distinct new seeds, not {sorted(RESERVED_PPO_SEEDS)}: {ppo}")
    R = len(ppo)
    for k in ("probe_seeds", "batch_seeds", "calibration_seeds", "refit_seeds"):
        if len(s[k]) < R:
            raise StageError(f"{k}: {R} needed, {len(s[k])} given")
    rec = [x for k in ("probe_seeds", "batch_seeds", "calibration_seeds") for x in s[k][:R]]
    if len(set(rec)) != len(rec) or set(rec) & RESERVED_SEEDS:
        raise StageError(f"recording seeds must be distinct and new: {rec}")
    if set(s["refit_seeds"][:R]) & {2, 3, 4}:
        raise StageError(f"refit seeds 2-4 were used by #18 / #19: {s['refit_seeds']}")
    ev = s["eval_seeds"]
    if len(ev) < 2 or len(set(ev)) != len(ev) or set(ev) & (RESERVED_SEEDS | set(rec)) or set(ev) & set(range(42, 52)):
        raise StageError(f"evaluation seeds must be distinct and new (42-51 and 60-63 are used): {ev}")
    if sorted(s["eval_frictions"]) != sorted([s["friction"], 1.0]) or s["bar"]["t19"]["shifted_friction"] != s["friction"]:
        raise StageError(f"evaluation at x{s['friction']} and nominal: {s['eval_frictions']}")
    if s["early_updates"] != s["bar"]["early_updates"] or s["ppo_iterations"] != s["bar"]["final_updates"]:
        raise StageError("early / final update counts differ from the bar")
    if s["start_bank"] != "t16" or not set(s["ppo_gate"]) <= set(t18.t16.GATES):
        raise StageError("start bank t16 (the H24A recipe) and a PPO gate from Q1-Q4")
    runs = runs_of(s)
    if set(runs.values()) & RESERVED_RUNS:
        raise StageError(f"run IDs {sorted(runs.values())} reuse {sorted(set(runs.values()) & RESERVED_RUNS)}")
    busy = sorted(str(d) for r in runs.values() for d in (Path(root) / "logs" / "offline" / "go2_flat").glob(f"*_{r}"))
    if busy:
        raise StageError(f"run IDs already used: {busy}")
    s["runs"] = runs


def adam_steps(path):
    import torch
    c = torch.load(path, map_location="cpu", weights_only=False)
    return int(c["iter"]), {int(x["step"]) for x in c["optimizer_state_dict"]["state"].values()}, float(c["optimizer_state_dict"]["param_groups"][0]["lr"])


def fn_match_problems(fr, fn, seed):
    """FR and FN run_args: equal except identity and the optimizer option (True in FR, absent in FN)."""
    a, b = _flatten(fr), _flatten(fn)
    skip = ("created_utc", "run_num", "args.run_num", "args.init_policy_optimizer")
    p = [f"differs: {k} {a.get(k, '<absent>')!r} vs {b.get(k, '<absent>')!r}" for k in sorted(set(a) | set(b))
         if k not in skip and a.get(k, "<absent>") != b.get(k, "<absent>")]
    if a.get("args.init_policy_optimizer") is not True or "args.init_policy_optimizer" in b:
        p.append(f"optimizer option: FR {a.get('args.init_policy_optimizer')!r}, FN {b.get('args.init_policy_optimizer', '<absent>')!r}")
    if not (a.get("seed") == b.get("seed") == seed) or fr.get("git", {}).get("dirty") is not False:
        p.append(f"seed {a.get('seed')} / {b.get('seed')} (expected {seed}) or a dirty worktree")
    return p


def _flatten(x):
    from go2_d8_match import flatten
    return flatten(x)


class T23Launch(t19.T19Launch):
    STAGES = STAGES
    TAG = "t23"
    PROTOCOL = "T23 fresh #19 comparison with H24A's optimizer restored (#23; scored under the frozen bar)"

    @staticmethod
    def tables():
        return dict(inputs=INPUTS, code=CODE, settings=dict(SETTINGS, bar=score.BAR), check=check_settings, approves=APPROVES)

    def lanes(self):
        return lanes(self.manifest["settings"])

    def blocks(self):
        return [dict(seed=seed, FR=F, UR=U, FN=f"FN{seed}", round=r) for _, seed, F, U, r in self.lanes()]

    def arms(self):
        return tuple(b[a] for b in self.blocks() for a in ("FR", "UR", "FN"))

    def models(self):
        return {b[a]: (str(self.round_model(b["round"])) if a == "UR" else self.inp("h24_model")) for b in self.blocks() for a in ("FR", "UR", "FN")}

    def lane_round(self, arm):
        return next(b["round"] for b in self.blocks() if arm in (b["FR"], b["UR"], b["FN"]))

    def early(self, tag):
        return f"{tag}i{self.S('early_updates')}"

    def commands(self):
        cmds = super().commands()
        PY, S, o = self.py(), self.S, self.out
        sd, rs = self.bank(1)

        def train(seed, arm):
            restored = arm.startswith(RESTORED)
            return [str(x) for x in [PY, f"{MB_REL}/e1_train.py", "--wm-checkpoint", self.models()[arm], "--penalty-weight", S("penalty_weight"),
                    "--reward-contract", "s2", "--asset-trace", self.inp("e16_asset"), "--start-data", sd,
                    "--init-policy-checkpoint", self.inp("start_policy")] + (["--init-policy-optimizer"] if restored else []) +
                    ["--max-iterations", S("ppo_iterations"), "--startup-resets", rs, "--startup-share", "{q}", "paper_warm",
                     S("runs")[arm], "go2_flat", "--seed", seed]]
        cmds["preflight"] = [[str(PY), "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS]]   # T23's list (1726687 ran #19's)
        cmds["train"] = [train(b["seed"], b[a]) for b in self.blocks() for a in ("FR", "UR", "FN")]
        ev = lambda tag, f, s: [str(x) for x in t18.d8.eval_cmd(PY, self.inp("start_policy") if tag == "START" else f"{{{tag}_policy}}", s, 10, f,
                                                                 self.cell(tag, f, s) / "episodes.csv", S("eval_envs"), S("eval_steps"))]
        final = ("START",) + tuple(b[a] for b in self.blocks() for a in RESTORED)
        cmds["eval"] = [ev(t, f, s) for f in S("eval_frictions") for t in final for s in S("eval_seeds")] + \
                       [ev(self.early(b[a]), 1.0, s) for b in self.blocks() for a in ("FR", "UR", "FN") for s in S("eval_seeds")]
        cmds["verdict"] = [[str(x) for x in (PY, f"{AN_REL}/go2_t23_score.py", "--report", o / "report" / "report.json", "--bar",
                                             o / "bar.json", "--out", o / "verdict" / "verdict.json")]]
        return cmds

    def budget(self):
        s = self.manifest["settings"]
        n, c = len(s["ppo_seeds"]), cells_of(s)
        fixed = n * (3 * RATE["record"] + RATE["refit"] + RATE["retrain"])
        lo, hi = (fixed + 3 * n * RATE["lane"][i] + (c["final"] + c["early"]) * RATE["cell"][i] for i in (0, 1))
        return {"per_pair": dict(rounds=n, lanes=3 * n, cells=c["final"] + c["early"], total_h=hi / 3600, low_h=lo / 3600)}

    def plan_text(self):
        s = self.manifest["settings"]
        g = self.budget()["per_pair"]
        return (super().plan_text().replace("T19 replication", "T23") + "\nblocks: " +
                ", ".join(f"seed {b['seed']}: FR {s['runs'][b['FR']]} / UR {s['runs'][b['UR']]} / FN {s['runs'][b['FN']]}" for b in self.blocks()) +
                f"\nGPU at measured ter-ws-3 rates: {g['low_h']:.1f}-{g['total_h']:.1f} h ({g['lanes']} lanes, {g['cells']} cells)")

    # ------------------------------------------------------------ stages
    def stage_train(self):
        it0, steps0, lr0 = adam_steps(self.inp("start_policy"))
        if len(steps0) != 1:
            raise StageError(f"the start policy's optimizer has mixed step counts {steps0}")
        outs, note = super().stage_train()
        e, n = self.S("early_updates"), self.S("ppo_iterations")
        for b in self.blocks():
            for a in ("FR", "UR", "FN"):
                arm, restored = b[a], a in RESTORED
                p = self.out / "train" / f"{arm}.json"
                rec = json.loads(p.read_text())
                text = (self.out / "train" / f"{arm}.log").read_text(errors="replace")
                line = re.findall(r"^\[t22\] optimizer continued from (\S+): learning rate (\S+), Adam steps \[(\d+)\]$", text, re.M)
                want = [(str(Path(self.inp("start_policy")).resolve()), f"{lr0:.6e}", min(steps0))] if restored else []
                if [(str(Path(x).resolve()), y, int(z)) for x, y, z in line] != want or not re.search(
                        rf"; {'saved' if restored else 'new'} optimizer$", text, re.M):
                    raise StageError(f"{arm}: the log does not show {'the restored' if restored else 'a new'} optimizer ({line})")
                base = min(steps0) if restored else 0
                run_dir = Path(rec["run_dir"])
                for k in (3, e, n):
                    f = run_dir / f"policy_{it0 + k - 1}.pt"
                    it, st, _ = adam_steps(f)
                    if it != it0 + k - 1 or st != {base + STEPS_PER_UPDATE * k}:
                        raise StageError(f"{arm}: {f.name} has iteration {it} and Adam steps {sorted(st)}, expected {base + STEPS_PER_UPDATE * k}")
                pe = run_dir / f"policy_{it0 + e - 1}.pt"
                rec.update(optimizer="restored" if restored else "new", early_updates=e, early_policy=str(pe), early_policy_sha256=sha256(pe))
                p.write_text(json.dumps(rec, indent=1))
        return outs, note + f"; optimizer and Adam steps checked at 3, {e} and {n} updates"

    def stage_match(self):
        outs, note = super().stage_match()
        for b in self.blocks():
            ra = {a: json.loads((Path(json.loads((self.out / "train" / f"{b[a]}.json").read_text())["run_dir"]) / "run_args.json").read_text())
                  for a in ("FR", "FN")}
            p = fn_match_problems(ra["FR"], ra["FN"], b["seed"])
            log = self.out / "match" / f"fn_{b['seed']}.log"
            log.write_text("".join(f"[t23-match] {x}\n" for x in p) + f"MATCH: {not p}\n")
            if p:
                raise StageError(f"block {b['seed']}: FR and FN differ beyond the optimizer option ({log})")
            outs.append(log)
        return outs, note + f"; FR vs FN only the optimizer option in {len(self.blocks())} blocks"

    def pipeline_checks(self):
        c = super().pipeline_checks()
        c["fn_match"] = all(t18._file_ok(self.out / "match" / f"fn_{b['seed']}.log", lambda x: "MATCH: True" in x) for b in self.blocks())
        return c

    def policies(self):
        """{tag: (path, sha256)} of every policy to evaluate, from the train records (re-derived and re-hashed)."""
        out = {"START": (self.inp("start_policy"), self.manifest["inputs"]["start_policy"]["sha256"])}
        for b in self.blocks():
            for a in ("FR", "UR", "FN"):
                rec = json.loads((self.out / "train" / f"{b[a]}.json").read_text())
                if a in RESTORED:
                    out[b[a]] = (rec["policy"], t18.trained_policy(self, b[a]))
                if sha256(rec["early_policy"]) != rec["early_policy_sha256"]:
                    raise StageError(f"{b[a]}: the {self.S('early_updates')}-update policy changed since training")
                out[self.early(b[a])] = (rec["early_policy"], rec["early_policy_sha256"])
        return out

    def frictions_of(self, tag):
        return [1.0] if tag.endswith(f"i{self.S('early_updates')}") else self.S("eval_frictions")

    def stage_eval(self):
        pol = {f"{{{t}_policy}}": p for t, (p, _) in self.policies().items()}
        outs, walls = [], {}
        for cmd in self.commands()["eval"]:
            cmd = [pol.get(x, x) for x in cmd]
            cell = Path(cmd[cmd.index("--out_csv") + 1]).parent
            cell.mkdir(parents=True, exist_ok=False)
            t0 = time.time()
            code, log = self.call("eval", f"{cell.parent.name}_{cell.name}", cmd, gpu=True, need_mb=8192)
            walls[f"{cell.parent.name}/{cell.name}"] = time.time() - t0
            shutil.copyfile(log, cell / "eval.log")
            shifted = float(cmd[cmd.index("--friction-scale") + 1]) != 1.0
            if shifted != ("[friction] verified in the simulator" in log.read_text(errors="replace")):
                raise StageError(f"friction record in {log} does not match the condition (shifted {shifted})")
            if not (cell / "episodes_summary.json").is_file():
                raise StageError(f"no summary for {cell} (exit {code})")
            outs += [cell / "episodes_summary.json", cell / "episodes.csv"]
        p = self.out / "eval" / "cells.json"
        p.write_text(json.dumps(dict(wall_s=walls), indent=1))
        return outs + [p], f"{len(walls)} cells, {sum(walls.values()) / max(len(walls), 1):.0f} s per cell"

    def stage_report(self):
        t0 = time.time()
        if sha256(self.inp("start_policy")) != self.manifest["inputs"]["start_policy"]["sha256"]:
            raise StageError("the start policy changed since init")
        want = {t: h for t, (_, h) in self.policies().items()}
        pooled, cells = validated_cells(self, want)
        coll = json.loads((self.out / "record" / "collection_log.json").read_text())
        for e in coll["entries"]:
            if sha256(e["file"]) != e["sha256"]:
                raise StageError(f"recording changed since the record stage: {e['file']}")
        trains = {a: json.loads((self.out / "train" / f"{a}.json").read_text()) for a in self.arms()}
        rep = dict(label="T23 fresh #19 comparison with H24A's optimizer restored (#23)", policies=pooled, validated_cells=cells,
                   validation_s=time.time() - t0, blocks=[{k: b[k] for k in ("seed", "FR", "UR", "FN", "round")} for b in self.blocks()],
                   pairs=[dict(seed=b["seed"], F=b["FR"], U=b["UR"], round=b["round"]) for b in self.blocks()], collection=coll,
                   e3_before_after=json.loads((self.out / "e3_after" / "compare.json").read_text())["before_after"],
                   train={a: dict(policy_sha256=t["policy_sha256"], early_policy_sha256=t["early_policy_sha256"], optimizer=t["optimizer"],
                                  wall_s=t["wall_s"], realized_startup_share=t["realized_startup_share"]) for a, t in trains.items()},
                   eval_cell_wall_s=json.loads((self.out / "eval" / "cells.json").read_text())["wall_s"], verdicts=t18.verdicts(self))
        p = self.out / "report" / "report.json"
        p.write_text(json.dumps(rep, indent=1, default=float))
        p.with_suffix(".txt").write_text(t19.report_text(rep) + "\n")
        return [p, p.with_suffix(".txt")], f"pipeline {rep['verdicts']['pipeline']}; start gate {rep['verdicts']['start_gate']}"


def validated_cells(L, want):
    """go2_t18_launch.validated_cells with each tag at its own frictions (L.frictions_of): exactly the expected cells, each
    valid, evaluated with want[tag], equal to the files the eval stage recorded, exposure equal across policies."""
    import go2_d8_qualify_score as qs
    import go2_d8_score as sc
    S, seeds = L.S, L.S("eval_seeds")
    expected = {L.cell(t, f, s).resolve() for t in want for f in L.frictions_of(t) for s in seeds}
    on_disk = {p.resolve() for p in (L.out / "eval").glob("*/*") if p.is_dir()}
    if expected - on_disk or on_disk - expected:
        raise StageError(f"evaluation cells: missing {sorted(map(str, expected - on_disk))[:3]}, unexpected {sorted(map(str, on_disk - expected))[:3]}")
    recorded = (L.status("eval") or {}).get("outputs") or {}
    pooled, cells = {}, []
    for f in S("eval_frictions"):
        expo = {}
        for t, sha in want.items():
            if f not in L.frictions_of(t):
                continue
            rows = []
            for s in seeds:
                folder = L.cell(t, f, s)
                try:
                    c = qs.validate(folder, 10, s, f, S("eval_envs"), S("eval_steps"))
                except sc.CellInvalid as e:
                    raise StageError(f"invalid cell: {e}") from e
                if c["checkpoint_sha256"] != sha:
                    raise StageError(f"{folder}: evaluated {c['checkpoint_sha256'][:12]}, not {t}'s policy {sha[:12]}")
                for name, key in (("episodes_summary.json", "episodes_summary_sha256"), ("episodes.csv", "episodes_csv_sha256")):
                    if recorded.get(os.path.relpath((folder / name).resolve(), L.out.resolve())) != c[key]:
                        raise StageError(f"{folder / name} is not the file the eval stage recorded")
                expo.setdefault(s, set()).add(round(c["exposure_s"], 6))
                rows.append(c)
                cells.append(dict(tag=t, friction=f, seed=s, folder=str(folder), checkpoint_sha256=c["checkpoint_sha256"],
                                  episodes_summary_sha256=c["episodes_summary_sha256"], episodes_csv_sha256=c["episodes_csv_sha256"],
                                  eval_log_sha256=c["eval_log_sha256"], friction_record=c["friction_record"], falls=c["falls"],
                                  exposure_s=c["exposure_s"]))
            x = sc.policy(rows)
            pooled[f"{t}@{f:g}"] = dict(falls=x["falls"], rate_per_1000s=x["rate_per_1000s"], ci95=x["ci95"], speed_ratio=x["speed_ratio"],
                                         track_per_step=x["track_per_step"], exposure_s=x["exposure_s"], resets=x["resets"],
                                         falls_within_40_rows=x["startup"]["within_40_rows"]["falls"],
                                         protocol=f"x{f:g} friction, 10 s commands, {S('eval_envs')} envs x {S('eval_steps')} steps, "
                                                  f"seeds {'+'.join(map(str, seeds))}, std 0.5")
        bad = {s: sorted(v) for s, v in expo.items() if len(v) != 1}
        if bad:
            raise StageError(f"exposure differs between policies at x{f:g}: {bad}")
    return pooled, cells


def completion_problems(L):
    """go2_t19_launch.completion_problems with T23's cell count."""
    problems = [p for p in T19_COMPLETION(L) if not p.startswith("report validated")]
    try:
        c = cells_of(L.manifest["settings"])
        got = len(json.loads((L.out / "report" / "report.json").read_text())["validated_cells"])
        if got != c["final"] + c["early"]:
            problems.append(f"report validated {got} cells, not {c['final'] + c['early']}")
    except (OSError, ValueError, KeyError) as e:
        problems.append(f"no readable validated report ({e!r})")
    (L.out / "completion.json").write_text(json.dumps(dict(complete=not problems, problems=problems), indent=1))
    return problems


def main(argv=None):
    """go2_t19_launch.main with T23's class, settings, rule and completion."""
    saved = {k: getattr(t19, k) for k in ("T19Launch", "SETTINGS", "STAGES", "APPROVES", "completion_problems", "score")}
    try:
        t19.T19Launch, t19.SETTINGS, t19.STAGES, t19.APPROVES = T23Launch, SETTINGS, STAGES, APPROVES
        t19.completion_problems, t19.score = completion_problems, score
        return t19.main(argv)
    finally:
        for k, v in saved.items():
            setattr(t19, k, v)


if __name__ == "__main__":
    sys.exit(main())
