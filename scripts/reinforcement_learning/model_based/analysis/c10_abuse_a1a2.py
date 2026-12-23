#!/usr/bin/env python3
"""A1 and A2: did two walkers that abused the learned model see their own falls inside it (A1), and does the
abuse belong to one model (A2)? CPU, descriptive, one training seed per arm ("seen once").

Walkers (ANYmal, training seed 1, paper recipe): 2001 (old model, no penalty) and 2003 (updated model, no
penalty) are the abusing walkers; 1701 (old model, penalty 1) and 2004 (updated model, penalty 1) the controls.
Each acts alone in imagination. The loop, seed (0), size (640 robots x 1000 steps x 0.02 s = 12,800 imagined
seconds per action rule) and all checks of the recorded configuration are those of c10_optimism_gap.py, which is
imported unchanged; here its environment is only watched, so its counts cannot change.

Outputs per cell and action rule (deterministic = as in the simulator test, used for every reading; sampled = as
in training, printed only):
  falls     imagined stops as today: the driving head's fall probability is above 50 %.
  sum p     the sum of that probability over EVERY row of the rollout, the row of a stop included. The rollout is
            today's: a row at or below 50 % goes on to the next row, a row above 50 % (or step 256) ends the
            episode and the robot goes on from a new start. No stop is drawn, so several rows of one path can
            together add more than one fall to this sum.
  drawn     what stops drawn by chance would give: in each episode, row t counts p_t x (chance that no earlier row
            of this episode drew a stop), so an episode gives at most one fall; divided by the imagined time that
            is left with the same weights. Exact for paths without a stop above 50 %; after such a stop the small
            rest of the weight is dropped. Use this one, not sum p, as the rate of the "drawn stops" rule.
  tracking  mean of exp(-|command - speed|^2 / 0.25), forward and sideways; speed ratio = sum of predicted speed
            over sum of commanded speed (the definitions of the simulator test).
  uncertainty  mean disagreement of the five heads per row, the quantity the penalty uses.
  by start  "first" = the first episode of each robot, whose memory was filled with 32 recorded rows; "reset" =
            every later episode, which starts from one recorded row with empty memory (recipe "paper").

Check first: 1701 and 2004 must repeat 0.08 and 0.47 falls per 1,000 s (18 Nov, deterministic, two decimals).
If not: NO RESULT, and the abusing walkers are not run.

Reading of A1 (fixed before the run). Real falls, 10 s commands, seeds 42 + 43 pooled: 2001 2,080 and 2003 1,545,
each in 12,800 s (2 x 32 robots x 10,000 steps x 0.02 s): the same time as here, so counts compare directly.
208 and 154 are the 10 % limits, NOT the real falls.
  both walkers at most 10 %   the walker did not see its falls in training
  both walkers 50 % or more   missing falls are not the main cause; look at speed and reward
  anything else               partly

Reading of A2: 2001 and 1701 act in the updated model, 2003 and 2004 in the old one. A walker "changes" if tracking
drops by 0.20 or more, or falls rise 5 times or more AND by at least 20, against its own cell of A1.
  both abusing walkers change, no control changes   abuse of one model's errors
  anything else                                     cannot decide (the updated model was fitted from the old one)

Open points (simplest reading, to be confirmed):
  - A rise of 5 times from 0 falls is not defined: 5 x max(own falls, 1) is used; the rise of 20 then decides.
  - A1: "between" includes one walker at most 10 % and the other 50 % or more.
  - A2 with a change in one arm only, or also in a control, is "cannot decide".
  - A crossed cell is built from the record of the partner with the same penalty (2001 <-> 2003, 1701 <-> 2004);
    the two records must be equal except for the model.
Limits: only the final policy of each run is tested, so "in training" means the end of training. Pushes and command
times differ from the simulator test (commands every 2 to 2.4 s, episodes of at most 5.12 s).

Usage (from the robotic_world_model root that holds the runs; inputs are fixed below, no other file is read):
  c10_abuse_a1a2.py check | a1 --out DIR | a2 --a1 DIR/a1.json --out DIR
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c10_optimism_gap as c10  # noqa: E402

# the only inputs, relative to the run root: glob (exactly one match) or path, and the known sha256 prefix
RUNS = {"1701": ("logs/offline/anymal_d_flat/2026-10-21_13-59-55_1701", "ab186ece1d73f20a"),
        "2001": ("logs/offline/anymal_d_flat/2026-11-13_09-42-35_2001", "c033d9d2"),
        "2003": ("logs/offline/anymal_d_flat/2026-11-13_*_2003", "267cffbe"),
        "2004": ("logs/offline/anymal_d_flat/2026-11-13_*_2004", "bcce574abddc470f")}
MODELS = {"old": ("assets/models/pretrain_rnn_ens.pt", "2ac8686c8c7736287853c0fe1438c379320068adf97be71609b5f1afb52c6e5a"),
          "updated": ("logs/p2/e1v_1113_0939/wm/e1v_wm.pt", "42ca00e14a305ed11f5a2f1276159996751a8f8f3f8f751cbc86701497f4081b")}
START_SHA = "1b2e00b8a2bc10dc9b5f62840de72410adb448a57a9a2f6adbcd735be9e78921"
OWN = {"1701": ("old", -1.0), "2001": ("old", 0.0), "2003": ("updated", 0.0), "2004": ("updated", -1.0)}
PARTNER = {"2001": "2003", "2003": "2001", "1701": "2004", "2004": "1701"}
ARMS, CONTROLS = ("2001", "2003"), ("1701", "2004")
OLD_RATE = {"1701": 0.08, "2004": 0.47}
REAL_FALLS, REAL_SECONDS = {"2001": 2080, "2003": 1545}, 12800
ENVS, STEPS, SEED, THREADS = 640, 1000, 0, 8
SEALED = re.compile(r"t15|holdout|sealed", re.I)


class NoResult(RuntimeError):
    """The old values were not repeated."""


def safe(path):
    if SEALED.search(str(path)) or SEALED.search(str(Path(path).resolve())):
        raise ValueError(f"refused path: {path}")
    return Path(path)


def checked(path, want):
    got = c10.sha256(safe(path))
    if not got.startswith(want):
        raise RuntimeError(f"{path}: sha256 {got[:16]} is not {want[:16]}")
    return got


def verify(root):
    """Hash every input and compare the four records; returns {walker: (run dir, record)} and the hashes."""
    hashes, runs = {}, {}
    for name, (path, sha) in MODELS.items():
        hashes[name] = checked(root / path, sha)
    for name, (pattern, sha) in RUNS.items():
        dirs = sorted(root.glob(pattern))
        if len(dirs) != 1:
            raise RuntimeError(f"{name}: need exactly one {pattern}, found {len(dirs)}")
        hashes[name] = checked(dirs[0] / "policy_2499.pt", sha)
        rec_path = safe(dirs[0] / "run_args.json")
        hashes[f"{name} run_args.json"] = c10.sha256(rec_path)
        rec = json.loads(rec_path.read_text())
        cfg, args = rec["resolved_config"], rec.get("args", {})
        model, penalty = OWN[name]
        data = cfg["data_config"]
        start = safe(Path(data["dataset_root"]) / data["dataset_folder"] / "state_action_data_0.csv")
        hashes["start file"] = checked(start, START_SHA)
        # the loader would wait for a second file for ever
        if data["batch_data_size"] > data["file_data_size"]:
            raise RuntimeError(f"{name}: the record asks for more than one start file")
        facts = dict(run=(int(rec["run_num"]), int(name)), seed=(rec["seed"], 1),
                     model=((rec.get("world_model_checkpoint") or {}).get("sha256"), hashes[model]),
                     penalty=(float(cfg["environment_config"]["uncertainty_penalty_weight"]), penalty),
                     mode=(args.get("mode", rec.get("mode")), "paper"),
                     rule=(args.get("termination_rule", "selected"), "selected"),
                     threshold=(args.get("termination_threshold", 0.5), 0.5),
                     uncertainty_stop=(args.get("termination_uncertainty"), None))
        wrong = {k: v for k, v in facts.items() if v[0] != v[1]}
        if wrong:
            raise RuntimeError(f"{name}: record differs from the run-log (found, expected): {wrong}")
        runs[name] = (dirs[0], rec)
    for a, b in (("2001", "2003"), ("1701", "2004")):
        x, y = (c10.flatten(runs[n][1]["resolved_config"]) for n in (a, b))
        diff = sorted(k for k in (set(x) | set(y)) - c10.ALLOWED if k not in x or k not in y or not c10._same(x[k], y[k]))
        if diff:
            raise RuntimeError(f"{a} and {b} differ in more than the model: {diff[:10]}")
    return runs, hashes


class Watch:
    """Watches one rollout of c10.imagined_terminations; changes no value and draws no random number."""
    KINDS = ("first", "reset")

    def __init__(self, env):
        n = env.num_envs
        self.env, self.kind, self.alive = env, torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.float64)
        self.by = {k: dict.fromkeys(("rows", "falls", "sum_p", "drawn", "drawn_rows"), 0.0) for k in self.KINDS}
        self.total = dict.fromkeys(("track", "speed", "command", "uncertainty"), 0.0)

    def __enter__(self):
        env = self.env
        parse, reward, step = env._parse_terminations, env._compute_imagination_reward_terms, env.imagination_step

        def _parse(logits):
            self.p = torch.sigmoid(logits).squeeze(-1).double()
            return parse(logits)

        def _reward(states, *args):
            self.total["speed"] += float(states["base_lin_vel"][:, :2].norm(dim=1).double().sum())
            self.total["command"] += float(env.base_velocity[:, :2].norm(dim=1).double().sum())
            return reward(states, *args)

        def _step(*args):
            out = step(*args)
            self.row(self.p, out[2].bool(), out[3]["time_outs"].bool())
            self.total["track"] += float(env.imagination_reward_per_step["track_lin_vel_xy_exp"].double().sum())
            self.total["uncertainty"] += float(env.epistemic_uncertainty.double().sum())
            return out

        env._parse_terminations, env._compute_imagination_reward_terms, env.imagination_step = _parse, _reward, _step
        return self

    def __exit__(self, *_):
        for name in ("_parse_terminations", "_compute_imagination_reward_terms", "imagination_step"):
            delattr(self.env, name)

    def row(self, p, done, time_out):
        for i, name in enumerate(self.KINDS):
            m, b = self.kind == i, self.by[name]
            b["rows"] += int(m.sum())
            b["falls"] += int((m & done & ~time_out).sum())
            b["sum_p"] += float(p[m].sum())
            b["drawn"] += float((self.alive * p)[m].sum())
            b["drawn_rows"] += float(self.alive[m].sum())
        self.alive = torch.where(done, torch.ones_like(self.alive), self.alive * (1 - p))
        self.kind[done] = 1

    def result(self, dt):
        def rates(b):
            s = b["rows"] * dt
            return dict(seconds=s, falls=int(b["falls"]), sum_p=b["sum_p"],
                        falls_per_1000s=1000 * b["falls"] / s if s else None,
                        sum_p_per_1000s=1000 * b["sum_p"] / s if s else None,
                        drawn_per_1000s=1000 * b["drawn"] / (b["drawn_rows"] * dt) if b["drawn_rows"] else None)
        both = {k: sum(b[k] for b in self.by.values()) for k in self.by["first"]}
        rows = both["rows"]
        return dict(**rates(both), tracking=self.total["track"] / rows, uncertainty=self.total["uncertainty"] / rows,
                    speed_ratio=self.total["speed"] / self.total["command"],
                    by_start={k: rates(b) for k, b in self.by.items()})


def cell(root, runs, walker, model, rules=("deterministic", "sampled")):
    """One walker in one model; a crossed cell is rebuilt from the partner's own record."""
    host = walker if OWN[walker][0] == model else PARTNER[walker]
    t0 = time.time()
    exp, _, notes = c10.build_experiment(runs[host][0], ENVS, str(root / MODELS[model][0]))
    c10.load_policy(exp, runs[walker][0] / "policy_2499.pt")
    out = {}
    for rule in rules:
        with Watch(exp.env) as w:
            base = c10.imagined_terminations(exp, STEPS, SEED, rule == "deterministic")
        out[rule] = w.result(exp.env._step_dt)
        # a stop that falls on a time-out row is a time-out for both counts
        if out[rule]["falls"] != base["terminations"]:
            raise RuntimeError(f"{walker}: watched {out[rule]['falls']} falls, the C10 loop {base['terminations']}")
    print(f"[a1a2] {walker} in the {model} model: {time.time() - t0:.0f} s", flush=True)
    return dict(walker=walker, model=model, config=notes, **out)


def gate(cells):
    """1701 and 2004 must repeat the old values."""
    got = {n: round(cells[n]["deterministic"]["falls_per_1000s"], 2) for n in CONTROLS}
    text = "; ".join(f"{n} {got[n]:.2f} (old {OLD_RATE[n]:.2f})" for n in CONTROLS)
    if got != OLD_RATE:
        raise NoResult(f"the old values are not repeated: {text}")
    return f"OLD VALUES REPEATED: {text} falls per 1,000 imagined s"


def read_a1(cells):
    share = {n: (cells[n]["deterministic"]["falls"] / cells[n]["deterministic"]["seconds"])
             / (REAL_FALLS[n] / REAL_SECONDS) for n in ARMS}
    if all(s <= 0.10 for s in share.values()):
        label = "THE WALKER DID NOT SEE ITS FALLS (at the end of training)"
    elif all(s >= 0.50 for s in share.values()):
        label = "MISSING FALLS ARE NOT THE MAIN CAUSE; look at speed and reward"
    else:
        label = "PARTLY"
    return dict(label=label, share_of_real_falls=share, note="seen once: one training seed per arm")


def read_a2(own, crossed):
    change = {}
    for n in OWN:
        a, b = own[n]["deterministic"], crossed[n]["deterministic"]
        drop, limit = a["tracking"] - b["tracking"], 5 * max(a["falls"], 1)
        change[n] = dict(tracking_drop=drop, falls_own=a["falls"], falls_crossed=b["falls"],
                         changes=bool(drop >= 0.20 or (b["falls"] >= limit and b["falls"] - a["falls"] >= 20)))
    if all(change[n]["changes"] for n in ARMS) and not any(change[n]["changes"] for n in CONTROLS):
        label = "ABUSE OF ONE MODEL'S ERRORS"
    else:
        label = "CANNOT DECIDE"
    return dict(label=label, change=change, note="seen once: one training seed per arm")


def table(cells):
    lines = ["walker model   actions       | falls  per 1,000 s | sum p  | drawn per 1,000 s | tracking speed ratio | "
             "uncertainty | first starts: falls / s | reset starts: falls / s"]
    for c in cells.values():
        for rule in ("deterministic", "sampled"):
            r, f, z = c[rule], c[rule]["by_start"]["first"], c[rule]["by_start"]["reset"]
            lines.append(f"{c['walker']}   {c['model']:7s} {rule:13s} | {r['falls']:5d}  {r['falls_per_1000s']:11.2f} | "
                         f"{r['sum_p']:6.1f} | {r['drawn_per_1000s']:17.2f} | {r['tracking']:8.3f} {r['speed_ratio']:11.3f} | "
                         f"{r['uncertainty']:11.3f} | {f['falls']:6d} / {f['seconds']:.0f} | {z['falls']:6d} / {z['seconds']:.0f}")
    return lines


def settings():
    return dict(envs=ENVS, steps=STEPS, seed=SEED, tool_sha256=c10.sha256(__file__), c10_sha256=c10.sha256(c10.__file__))


def write(out, name, report, lines):
    out.mkdir(parents=True)
    (out / f"{name}.json").write_text(json.dumps(report, indent=1))
    (out / f"{name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("check", "a1", "a2"))
    p.add_argument("--out", type=Path)
    p.add_argument("--a1", type=Path, help="a1.json of the finished A1 (mode a2)")
    a = p.parse_args(argv)
    if a.mode != "check" and (a.out is None or safe(a.out).exists()):
        p.error("--out must be a new folder")
    if (a.mode == "a2") != (a.a1 is not None):
        p.error("--a1 belongs to mode a2")
    torch.set_num_threads(THREADS)
    root = Path.cwd()
    own = None
    if a.mode == "a2":
        first = json.loads(safe(a.a1).read_text())
        if first["settings"] != settings():
            raise RuntimeError("this A1 result was made with other settings or another tool")
        own = first["cells"]
    runs, hashes = verify(root)
    print("[a1a2] inputs: " + ", ".join(f"{k} {v[:12]}" for k, v in hashes.items()), flush=True)
    if a.mode == "a2":
        if hashes != first["hashes"]:
            raise RuntimeError("the inputs changed since A1")
        cells = {n: cell(root, runs, n, "updated" if OWN[n][0] == "old" else "old") for n in OWN}
        reading = read_a2(own, cells)
        lines = ["A2: the same walkers in the other model (12,800 imagined s per row)", *table(cells),
                 "own model (A1):", *table(own),
                 *(f"{n}: tracking drop {c['tracking_drop']:+.3f}, falls {c['falls_own']} -> {c['falls_crossed']}: "
                   f"{'CHANGES' if c['changes'] else 'no change'}" for n, c in reading["change"].items()),
                 f"A2 READING: {reading['label']} ({reading['note']})"]
    else:
        rules = ("deterministic",) if a.mode == "check" else ("deterministic", "sampled")
        try:
            cells = {n: cell(root, runs, n, OWN[n][0], rules) for n in CONTROLS}
            line = gate(cells)
        except NoResult as e:
            print(f"A1A2 NO RESULT: {e}", flush=True)
            return 3
        if a.mode == "check":
            print(line, flush=True)
            return 0
        cells.update({n: cell(root, runs, n, OWN[n][0]) for n in ARMS})
        reading = read_a1(cells)
        lines = ["A1: each walker alone in its own model (12,800 imagined s per row)", line, *table(cells),
                 *(f"{n}: {cells[n]['deterministic']['falls']} imagined falls, real {REAL_FALLS[n]} in {REAL_SECONDS} s: "
                   f"{100 * s:.1f} %" for n, s in reading["share_of_real_falls"].items()),
                 f"A1 READING: {reading['label']} ({reading['note']})"]
    write(a.out, a.mode, dict(settings=settings(), hashes=hashes, cells=cells, reading=reading), lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
