#!/usr/bin/env python3
"""T29 (#25) six-pair confirmation: does keeping the RWM-U disagreement penalty during one online adaptation step improve
nominal retention without a x0.30 cost? DRAFT 19 Dec 2026 (design: Charbel, decisions-log 2026-12-19 13:10); never run.
Protocol and frozen rule: CoGaR/t29_confirm/PROTOCOL.md; scorer analysis/go2_t29_score.py (rule_sha256()).

Six paired blocks, one existing first-round Mixed world model each (T28's three Mixed refits r1M-r3M and T32 round 1's
r1M-r3M, recalibrated): in block k, ON_k (uncertainty_penalty_weight -1.0: e1_train.py --penalty-weight sets
environment_config.uncertainty_penalty_weight, train.py passes it to the env, envs/base.py:262-265 adds weight x u x
step_dt (0.02 s, configs/base_cfg.py) to the imagined reward, u = std over ensemble heads summed over state dims,
rsl_rl_rwm 6b4eaf6ed352 system_dynamics.py:126) and OFF_k (0.0: the term is zero) both PPO from unchanged H24A (c9602925006d) with its saved Adam state and learning rate (T28's registered
H24A optimizer: iteration 4298, 6000 Adam steps, lr 2.562891e-04, checked as T28 does), the block's model file, fresh PPO
seed s_k shared by ON_k and OFF_k, 300 updates, T16's reset bank and startup share, s2 reward contract. Every policy and
START (unchanged H24A) is evaluated on fresh seeds 92 + 93 at x0.30 and nominal, 10 s commands, 32 envs x 10,000 steps,
the current evaluator: 12 trainings, (12 + 1) x 2 x 2 = 52 cells. No recording, refit or recalibration.
Execution: one launch of T32's launcher class T32Shadow (T28's stages, checks, status files and retries) with stages
  import_check -> preflight -> validate -> train -> match -> eval -> report -> verdict
  validate  the six checkpoints (inventory): each bound by sha256 to its launch's recorded retrain output, that launch
            complete with the stage done, refit from H24 on T16's normalizer by the registered seed, recalibrated (a stop
            weight chosen), gate e3_after passed; T28's folder also bound to the pinned T28 verify.json; six different
            model files, draws, refit data and (launch, refit seed) pairs. A missing or unbound checkpoint refuses the
            launch: no substitute.
  match     per block, from run_args.json: ON vs OFF differ only in the penalty weight and the run identity (T32's
            off_match_problems); before the first policy update the two imagined rollouts are equal (first logged
            iteration of the wandb offline run: every Imagination/* value except the penalty term, relative tolerance
            1e-3, exact equality recorded); the realized penalty per lane (weight, mean disagreement u per step, weight x
            u x step_dt, the logged episode penalty: ON <= 0 everywhere with a negative mean, OFF exactly 0).
  verdict   analysis/go2_t29_score.py on the validated report (rule pinned by sha256 in the settings).
Modes (no GPU code at import time or in a dry run):
  --dry-run        the plan (blocks, lanes, seeds, runs, penalties, cells, counts, GPU estimate) -> plan.json + plan.txt in
                   a fresh folder; reads no checkpoint.
  --validate-only  the checkpoint inventory (workstation files): prints it and "T29 INVENTORY sha256 <hex>"; exit 0 ok, 2
                   refused; writes inventory.json into --out (fresh) when given.
  real             refuses (exit 2, nothing written) unless the T28 record (T32's lock: verify.json + sha256 + recipe M
                   passes), a non-placeholder --approval and --inventory-sha256 equal to the inventory computed now are
                   all given; exit 0 complete (verdict written), 1 not complete (resume with --resume [--retry stage]).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

MB = Path(__file__).resolve().parent
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_t32_launch as t32  # noqa: E402  (T28 / T23 / T19 / T18 launchers: stdlib only at import)
from go2_t32_launch import t18, t23, t28  # noqa: E402
from go2_d8_launch import AN_REL, MB_REL, StageError, sha256  # noqa: E402
import go2_t29_score as score  # noqa: E402

CODE = t32.CODE + [f"{MB_REL}/go2_t29_launch.py", f"{AN_REL}/go2_t29_score.py"]
TESTS = [f"{AN_REL}/tests/{t}" for t in ("test_go2_t29_launch.py", "test_go2_t29_score.py")] + t32.TESTS
PPO_SEEDS = (2901, 2902, 2903, 2904, 2905, 2906)    # fresh: not in any launcher's reserved set nor T32's 9101-9203
EVAL_SEEDS = (92, 93)                               # fresh: not 42-51, 60-63, 70-71, 80-81 (T28), 90-91 (T32)
RUN_BASE = 6401                                     # ON_k = 6401 + 2 (k - 1), OFF_k = ON_k + 1: 6401-6412
PENALTY = dict(ON=-1.0, OFF=0.0)
STEP_DT = 0.02                                      # Go2 imagination step (T32: weight -1.0 = 0.02 x u per step)
ROLLOUT_RTOL = 1e-3       # flags a different model / seed / start (>= 1e-2), not GPU last-bit noise or one flipped stop
H24A_PREFIX, H24_PREFIX, NORM_PREFIX = "c9602925006d", "7393a4f2b1d6", "379d11fc16f5"
T28_RUN = "/workspace/wt/t28/logs/p2/t28_retention_1215_1733"
T32_RUN = "/workspace/wt/t32/logs/p2/t32_repeated_1218_1531"
T28_VERIFY = "/workspace/wt/t28/logs/p2/t28_verify_1218_084208/verify.json"
T28_VERIFY_SHA = "c99230c202ad58f501c05e6197d0ec893d362381989261be0fc8e13ceea355d8"
# block -> the launch folder that refit and recalibrated the model, and its refit (round) name; T32's top = protocol folder
SOURCES = tuple(dict(block=k, source="T28 Mixed", launch=T28_RUN, refit=f"{k}M") for k in (1, 2, 3)) + \
    tuple(dict(block=3 + k, source="T32 round 1 Mixed", launch=f"{T32_RUN}/r1", top=T32_RUN, refit=f"{k}M") for k in (1, 2, 3))
# measured wall seconds / units: T32's r1_off on the shared GPU (19 Dec) and T28's lightly loaded run (go2_t32_launch)
T32_MEASURED = dict(lane=(1486.7, 3), cell=(2387.4, 12))
STAGES = (("import_check", "cpu"), ("preflight", "cpu"), ("validate", "cpu"), ("train", "gpu"), ("match", "cpu"),
          ("eval", "gpu"), ("report", "cpu"), ("verdict", "cpu"))


# ---------------------------------------------------------------- the plan (pure: no file is read or written)
def used_by_t32():
    """The seeds and run IDs T32 actually used (its defaults; launched with them and --traces on)."""
    P = t32.plan(t32.config(out="/t32"))
    s = P["settings"]
    flat = lambda k: {x for row in s[k] for x in row}
    rec = set().union(*(flat(k) for k in t32.REC_KINDS.values())) | flat("trace_seeds")
    return dict(ppo=flat("ppo_seeds"), rec=rec, eval=set(s["eval_seeds"]), runs=set(P["runs"].values()))


def check_plan(ppo=PPO_SEEDS, ev=EVAL_SEEDS, runs=None):
    u = used_by_t32()
    runs = runs or [RUN_BASE + i for i in range(2 * len(ppo))]
    p = []
    if len(set(ppo)) != len(ppo) or set(ppo) & (t32.RESERVED_PPO_SEEDS | u["ppo"]):
        p.append(f"PPO seeds {list(ppo)} repeat or reuse {sorted(set(ppo) & (t32.RESERVED_PPO_SEEDS | u['ppo']))}")
    if len(ev) != 2 or len(set(ev)) != 2 or set(ev) & (t32.EVAL_USED | t32.RESERVED_SEEDS | u["eval"] | u["rec"]):
        p.append(f"evaluation seeds {list(ev)}: one pair of new seeds needed")
    if len(set(runs)) != len(runs) or set(runs) & (t32.RESERVED_RUNS | u["runs"]):
        p.append(f"run IDs {list(runs)} repeat or reuse {sorted(set(runs) & (t32.RESERVED_RUNS | u['runs']))}")
    if p:
        raise StageError("; ".join(p))


def plan(out):
    check_plan()
    out = Path(out)
    cell = lambda tag: [str(out / "eval" / f"f{round(f * 100):03d}" / f"{tag}_cmd10_s{s}") for f in (0.30, 1.0) for s in EVAL_SEEDS]
    blocks = []
    for i, src in enumerate(SOURCES):
        seed = PPO_SEEDS[i]
        tags = {a: f"{a}{seed}" for a in PENALTY}
        blocks.append(dict(block=src["block"], seed=seed, source=src["source"], launch=src["launch"], refit=src["refit"],
                           model=str(Path(src["launch"]) / "retrain" / f"r{src['refit']}" / "run" / "t19u_wm.pt"), tags=tags,
                           runs={tags["ON"]: RUN_BASE + 2 * i, tags["OFF"]: RUN_BASE + 2 * i + 1}, penalty=dict(PENALTY),
                           cells={t: cell(t) for t in tags.values()}))
    P = dict(protocol="T29 six-pair penalty ON/OFF confirmation (#25), draft 19 Dec 2026", out=str(out), blocks=blocks,
             start_cells=cell("START"), eval_seeds=list(EVAL_SEEDS), ppo_seeds=list(PPO_SEEDS), ppo_iterations=300,
             start_optimizer=dict(iteration=t28.START_OPTIMIZER[0], adam_steps=min(t28.START_OPTIMIZER[1]), lr=t28.START_OPTIMIZER[2]),
             rule_sha256=score.rule_sha256())
    n = dict(trainings=sum(len(b["tags"]) for b in blocks), cells=len(P["start_cells"]) + sum(len(c) for b in blocks for c in b["cells"].values()))
    P["counts"] = dict(n, start_cells=len(P["start_cells"]), blocks=len(blocks))
    P["budget"] = budget(n)
    return P


def budget(n):
    """GPU hours for n trainings and cells at three rates: T32's r1_off on the shared GPU, T28's lightly loaded run and
    the planning rates (go2_t23_launch.RATE, low-high). GPU stages only."""
    per = lambda m: {k: s / u for k, (s, u) in m.items()}
    h = lambda r: (n["trainings"] * r["lane"] + n["cells"] * r["cell"]) / 3600
    m32, m28 = per(T32_MEASURED), per({k: t32.T28_MEASURED[k] for k in ("lane", "cell")})
    R = t23.RATE
    return dict(t32_shared_h=h(m32), t28_measured_h=h(m28), planned_low_h=h(dict(lane=R["lane"][0], cell=R["cell"][0])),
                planned_high_h=h(dict(lane=R["lane"][1], cell=R["cell"][1])), t32_per_unit_s=m32, t28_per_unit_s=m28,
                note="GPU stages only: queue time and CPU stages (validate, match, report: minutes) not included")


def plan_text(P):
    L = [f"T29 plan ({P['protocol']}); out {P['out']}", f"rule sha256 {P['rule_sha256']} (go2_t29_score.rule_sha256)",
         f"start: unchanged H24A ({H24A_PREFIX}), restored Adam state + lr (iteration {P['start_optimizer']['iteration']}, "
         f"Adam steps {P['start_optimizer']['adam_steps']}, lr {P['start_optimizer']['lr']}); {P['ppo_iterations']} PPO updates; "
         f"T16 reset bank and startup share; eval seeds {'+'.join(map(str, P['eval_seeds']))}, x0.30 and nominal, 10 s commands, "
         "32 envs x 10,000 steps (12,800 s per policy and friction)",
         f"START cells: {', '.join(P['start_cells'])}"]
    for b in P["blocks"]:
        L.append(f"block {b['block']} ({b['source']} refit {b['refit']}): PPO seed {b['seed']}; model {b['model']} "
                 "(sha256 bound by the inventory on the workstation)")
        for a, t in b["tags"].items():
            L.append(f"  lane {t} run {b['runs'][t]} penalty weight {b['penalty'][a]:g}: cells {', '.join(b['cells'][t])}")
    c, g = P["counts"], P["budget"]
    L.append(f"COUNTS: {c['blocks']} blocks, {c['trainings']} trainings, {c['cells']} evaluation cells ({c['start_cells']} START)")
    L.append(f"GPU estimate: T32 r1_off rates on the shared GPU {g['t32_shared_h']:.2f} h (lane {g['t32_per_unit_s']['lane']:.1f} s, "
             f"cell {g['t32_per_unit_s']['cell']:.1f} s); T28's lightly loaded rates {g['t28_measured_h']:.2f} h (lane "
             f"{g['t28_per_unit_s']['lane']:.1f} s, cell {g['t28_per_unit_s']['cell']:.1f} s); planning rates "
             f"{g['planned_low_h']:.1f}-{g['planned_high_h']:.1f} h; {g['note']}")
    return "\n".join(L)


# ---------------------------------------------------------------- the checkpoint inventory (workstation files)
def _json(p):
    return json.loads(Path(p).read_text())


def source_record(src, h24=H24_PREFIX, norm=NORM_PREFIX, start=H24A_PREFIX):
    """(problems, record) for one checkpoint: bound to its launch's recorded retrain output and its refit's record."""
    f, r, k = Path(src["launch"]), src["refit"], int(src["refit"].rstrip("SM"))
    rec = dict(block=src["block"], source=src["source"], launch=str(f), refit=r)
    rel = dict(model=f"retrain/r{r}/run/t19u_wm.pt", option1=f"retrain/r{r}/run/option1.json", pilot=f"refit/r{r}/wm.pt.pilot.json")
    try:
        man, st = _json(f / "launch_manifest.json"), {s: _json(f / "status" / f"{s}.json") for s in ("refit", "retrain", "e3_after")}
        pilot, opt1, comp = _json(f / rel["pilot"]), _json(f / rel["option1"]), _json(f / "completion.json")
        data = _json(f / "prepare" / f"r{r}" / "data" / "manifest.json")
        top = _json(Path(src["top"]) / "completion.json") if src.get("top") else None
        sha = sha256(f / rel["model"])
    except (OSError, ValueError) as e:
        return [f"block {src['block']} ({src['source']} r{r}): {e!r}"], rec
    p, inp = [], man.get("inputs", {})
    for s, x in st.items():
        if x.get("state") != "done":
            p.append(f"stage {s} is {x.get('state')}")
    outs = st["retrain"].get("outputs", {})
    if outs.get(rel["model"]) != sha:
        p.append(f"{rel['model']} sha256 {sha[:12]} is not the retrain stage's recorded output ({str(outs.get(rel['model']))[:12]})")
    if outs.get(rel["option1"]) != sha256(f / rel["option1"]):
        p.append(f"{rel['option1']} is not the retrain stage's recorded output")
    if st["refit"].get("outputs", {}).get(rel["pilot"]) != sha256(f / rel["pilot"]):
        p.append(f"{rel['pilot']} is not the refit stage's recorded output")
    for c, what in ((comp, f / "completion.json"), (top, Path(src.get("top") or ".") / "completion.json")):
        if c is not None and not (c.get("complete") is True and c.get("problems") == []):
            p.append(f"{what} does not record a complete launch")
    want = dict(start_policy=start, h24_model=h24, t16_norm=norm)
    p += [f"input {n} {str(inp.get(n, {}).get('sha256'))[:12]} is not {w}" for n, w in want.items()
          if not str(inp.get(n, {}).get("sha256", "")).startswith(w)]
    seeds = man.get("settings", {}).get("refit_seeds") or []
    seed = seeds[k - 1] if len(seeds) >= k else None
    for key, w in (("init_sha256", inp.get("h24_model", {}).get("sha256")), ("norm_sha256", inp.get("t16_norm", {}).get("sha256")),
                   ("seed", seed), ("event_weight", None)):
        if pilot.get(key) != w or w is None and key != "event_weight":
            p.append(f"refit record {key} = {pilot.get(key)!r}, expected {w!r} (first-round refit of H24 on T16's normalizer)")
    if not isinstance(opt1.get("chosen_w"), (int, float)) or isinstance(opt1.get("chosen_w"), bool):
        p.append(f"no stop weight chosen ({opt1.get('chosen_w')!r}): the model was not recalibrated")
    src_sha = {t: (data.get("sources", {}).get(t) or {}).get("sha256") for t in ("o1", "o2")}
    if None in src_sha.values():
        p.append("the refit data manifest names no fresh sources o1 / o2")
    rec.update(path=str(f / rel["model"]), sha256=sha, refit_seed=seed, init_sha256=pilot.get("init_sha256"),
               norm_sha256=pilot.get("norm_sha256"), draws_sha256=pilot.get("draws_sha256"), chosen_w=opt1.get("chosen_w"),
               o1_sha256=src_sha["o1"], o2_sha256=src_sha["o2"], launch_manifest_sha256=sha256(f / "launch_manifest.json"),
               retrain_status_sha256=sha256(f / "status" / "retrain.json"))
    return [f"block {src['block']} ({src['source']} r{r}): {x}" for x in p], rec


def inventory(sources=SOURCES, t28_verified=T28_VERIFY, t28_sha=T28_VERIFY_SHA, t28_root=t32.T28_ROOT, **kw):
    """(problems, records, digest): the six checkpoints, each bound to its run's records, and six separate refits. The
    T28 launch is also bound to the T28 verifier's verify.json (t28_sha). digest = sha256 of records + the T28 record."""
    p, recs = [], []
    for s in sources:
        q, r = source_record(s, **kw)
        p += q
        recs.append(r)
    t28rec = None
    if any(s["source"].startswith("T28") for s in sources):
        if not Path(t28_verified).is_file() or sha256(t28_verified) != t28_sha:
            p.append(f"T28 verify.json {t28_verified} is missing or not {t28_sha[:12]}")
        else:
            q, t28rec = t32.t28_evidence(t28_verified, t28_root, "M")
            p += [f"T28 record: {x}" for x in q]
            runs = {str(Path(s["launch"]).resolve()) for s in sources if s["source"].startswith("T28")}
            if t28rec and runs != {str(Path(t28rec["run"]).resolve())}:
                p.append(f"T28 sources {sorted(runs)} are not the verified launch {t28rec['run']}")
    for key in ("sha256", "draws_sha256", "o1_sha256", "o2_sha256"):
        vals = [r.get(key) for r in recs if r.get(key) is not None]
        if len(set(vals)) != len(vals):
            p.append(f"not six separate refits: two blocks share {key}")
    pairs = [(r["launch"], r.get("refit_seed")) for r in recs]
    if len(set(pairs)) != len(pairs):
        p.append("not six separate refits: two blocks share a launch and refit seed")
    if len(recs) != len(SOURCES):
        p.append(f"{len(recs)} checkpoints, {len(SOURCES)} planned")
    digest = hashlib.sha256(json.dumps(dict(records=recs, t28=t28rec), sort_keys=True).encode()).hexdigest()
    return p, recs, (None if p else digest)


# ---------------------------------------------------------------- rollout equality and realized penalty (wandb)
def wandb_rows(run_dir):
    """Every history record of a wandb offline run as {key: value} (wandb's own reader, as go2_t32_launch.wandb_lrs;
    workstation only)."""
    files = sorted(Path(run_dir).glob("run-*.wandb"))
    if len(files) != 1:
        raise StageError(f"{run_dir}: {len(files)} run-*.wandb files, expected 1")
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore
    ds, rows = datastore.DataStore(), []
    ds.open_for_scan(str(files[0]))
    while (d := ds.scan_data()) is not None:
        r = pb.Record()
        r.ParseFromString(d)
        if r.WhichOneof("record_type") == "history":
            rows.append({(i.key or "/".join(i.nested_key)): json.loads(i.value_json) for i in r.history.item})
    return rows


U_KEY, PEN_KEY = "Imagination/epistemic_uncertainty", "Imagination/uncertainty"


def rollout_keys(row):
    """Values of the first logged update that come from the imagined rollout before any policy update: every numeric
    Imagination/* value (means over all imagination envs) except the penalty term. Train/mean_episode_length (a deque of
    the last 100 finished episodes) is too sensitive to a single flipped stop to compare."""
    return {k: v for k, v in row.items() if k.startswith("Imagination/") and k != PEN_KEY
            and isinstance(v, (int, float)) and not isinstance(v, bool)}


def first_rollout_problems(on_rows, off_rows, rtol=ROLLOUT_RTOL):
    """(problems, record): ON and OFF see the same imagined rollout before their first update."""
    if not on_rows or not off_rows:
        return ["no logged update"], {}
    # wandb's first history record can be a lone Data/num_terminations row (T29 launch 19 Dec): use the first update's
    first = lambda rows: next((r for r in rows if U_KEY in r), rows[0])
    a, b = rollout_keys(first(on_rows)), rollout_keys(first(off_rows))
    p = [] if set(a) == set(b) else [f"first-update keys differ: {sorted(set(a) ^ set(b))}"]
    if U_KEY not in a:
        p.append(f"no {U_KEY} in the first logged update")
    diff = {}
    for k in sorted(set(a) & set(b)):
        x, y = float(a[k]), float(b[k])
        diff[k] = abs(x - y) / max(abs(x), abs(y), 1e-12)
        if not abs(x - y) <= rtol * max(abs(x), abs(y)) + 1e-12:
            p.append(f"{k}: ON {x!r} vs OFF {y!r} before the first update")
    return p, dict(keys=sorted(diff), max_rel_diff=max(diff.values(), default=None), exact=all(v == 0 for v in diff.values()))


def realized_penalty(rows, weight, updates, step_dt=STEP_DT):
    """(problems, record): the penalty each lane actually paid, from its per-update log."""
    num = lambda key: [float(r[key]) for r in rows if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
    u, pen = num(U_KEY), num(PEN_KEY)                  # a non-scalar value is not counted: the update count check names it
    p = [] if len(u) == updates else [f"{len(u)} logged {U_KEY} values for {updates} updates"]
    if len(pen) != updates:
        p.append(f"{len(pen)} logged {PEN_KEY} values for {updates} updates")
    # Ignore unrelated history entries. Each training update logs both scalars together.
    if sum(U_KEY in row or PEN_KEY in row for row in rows) != updates:
        p.append("expected one paired disagreement and penalty record per update")
    if not all(math.isfinite(x) for x in u + pen):
        p.append("non-finite disagreement or penalty")
    if not u or min(u) <= 0:
        p.append("disagreement u is not positive")
    if not pen:
        p.append(f"no logged {PEN_KEY} (episode penalty)")
    elif weight == 0 and any(x != 0 for x in pen):
        p.append(f"penalty OFF but a logged episode penalty is non-zero (max |x| {max(map(abs, pen))!r})")
    elif weight < 0 and not (all(x <= 0 for x in pen) and sum(pen) < 0):
        # an update before any imagined episode ended logs 0 (extras["log"] still holds the start reset)
        p.append("penalty ON but the logged episode penalty is positive somewhere or never negative")
    mean = lambda x: sum(x) / len(x) if x else None
    return p, dict(weight=weight, step_dt=step_dt, updates=len(u), u_mean=mean(u), u_first=u[0] if u else None,
                   u_last=u[-1] if u else None, penalty_per_step_mean=weight * mean(u) * step_dt if u else None,
                   logged_episode_penalty_mean=mean(pen), logged_episode_penalty_n=len(pen))


# ---------------------------------------------------------------- the launch: T32's frozen-side launcher, twelve lanes
class T29Confirm(t32.T32Shadow):
    """One launch, twelve lanes (ON_k, OFF_k for six blocks), each in its block's model; START evaluated."""
    STAGES = STAGES
    FREE = ()
    WITH_START, REFIT = True, False
    LABEL = "T29 six-pair penalty ON/OFF confirmation (#25)"
    PROTOCOL = "T29 six-pair penalty ON/OFF confirmation (#25): T32's launcher, twelve lanes, one model per block"

    @classmethod
    def tables(cls):
        return dict(super().tables(), code=CODE, approves="T29 confirmation launch approved")

    @classmethod
    def init(cls, out, lock, paths, settings, root=".", rsl_root=None):
        p = lock_problems(lock, settings, launched=True) if lock is not None else []
        if p:
            raise StageError("T29 lock: " + "; ".join(p))
        return super().init(out, lock, paths, settings, root=root, rsl_root=rsl_root)

    def check_approval(self):
        p = lock_problems(self.manifest["approval"] or {}, self.manifest["settings"], launched=True)
        if p:
            raise StageError("T29 lock: " + "; ".join(p))

    def T(self):
        return self.S("t29")

    def blocks(self):                  # one T28 "block" per lane; round 1 everywhere (no refit: T28's round = refit)
        return [dict(seed=x["seed"], F=x["F"], S=None, M=None, round=1) for x in self.S("lanes")]

    def models(self):
        return {p[a]: p["model"] for p in self.T()["pairs"] for a in PENALTY}

    def guard(self):
        super().guard()
        for p in self.T()["pairs"]:
            if sha256(p["model"]) != p["model_sha256"]:
                raise StageError(f"block {p['block']}: {p['model']} is not the validated checkpoint ({p['model_sha256'][:12]})")

    def commands(self):
        c = super().commands()
        c["preflight"] = [[self.py(), "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS]]
        pen, runs = self.T()["penalties"], self.S("runs")
        for cmd, arm in zip(c["train"], self.arms()):
            if cmd[cmd.index("paper_warm") + 1] != str(runs[arm]):
                raise StageError(f"train command order: {arm} is not run {runs[arm]}")
            cmd[cmd.index("--penalty-weight") + 1] = str(float(pen[arm]))
        return {k: v for k, v in c.items() if k in dict(self.STAGES)}

    def stage_validate(self):
        t = self.T()
        p, recs, digest = inventory(t["sources"], **t["t28"])
        j = self.out / "validate" / "inventory.json"
        j.write_text(json.dumps(dict(ok=not p and digest == t["inventory_sha256"], problems=p, records=recs, digest=digest), indent=1))
        if p or digest != t["inventory_sha256"]:
            raise StageError("checkpoint inventory: " + ("; ".join(p) or f"digest {digest} is not the launch's {t['inventory_sha256']}"))
        return [j], f"6 checkpoints bound to their runs' records, six separate refits (inventory {digest[:12]})"

    def history(self, arm):
        text = t32.ANSI.sub("", (self.out / "train" / f"{arm}.log").read_text(errors="replace"))
        runs = sorted(set(t32.WANDB_SYNC.findall(text)))
        if len(runs) != 1:
            raise StageError(f"{arm}: the log names {len(runs)} wandb offline runs, expected 1")
        return wandb_rows(runs[0] if Path(runs[0]).is_absolute() else self.root / runs[0])

    def training_head(self):
        return self.manifest["head"]

    def stage_match(self):
        outs, pen, rollout, bad = [], {}, {}, []
        for p in self.T()["pairs"]:
            on, off = p["ON"], p["OFF"]
            ra = {a: json.loads((Path(json.loads((self.out / "train" / f"{a}.json").read_text())["run_dir"]) / "run_args.json").read_text())
                  for a in (on, off)}
            expect = dict(head=self.training_head(), seed=p["seed"], task="go2_flat", mode="paper_warm",
                          init_policy_sha256=self.manifest["inputs"]["start_policy"]["sha256"],
                          startup_resets_sha256=sha256(self.bank(1)[1]), startup_reset_share=self._q(),
                          max_iterations=self.S("ppo_iterations"), wm_sha256=p["model_sha256"], penalty_on=PENALTY["ON"],
                          penalty_off=PENALTY["OFF"], rsl_rl_commit=self.manifest["rsl_rl_rwm"]["head"])
            q = t32.off_match_problems(ra[on], ra[off], expect)
            rows = {a: self.history(a) for a in (on, off)}
            r, rollout[p["block"]] = first_rollout_problems(rows[on], rows[off])
            q += [f"rollout before the first update: {x}" for x in r]
            for a, w in ((on, PENALTY["ON"]), (off, PENALTY["OFF"])):
                r, pen[a] = realized_penalty(rows[a], w, self.S("ppo_iterations"))
                q += [f"{a} realized penalty: {x}" for x in r]
            ej, log = self.out / "match" / f"expect_{off}.json", self.out / "match" / f"pair_{off}.log"
            ej.write_text(json.dumps(expect, indent=1))
            log.write_text("".join(f"[t29-match] {x}\n" for x in q) + f"MATCH: {not q}\n")
            outs += [ej, log]
            bad += [f"{on} vs {off} ({log})"] * bool(q)
        j = self.out / "match" / "penalty.json"
        j.write_text(json.dumps(dict(ok=not bad, rollout_before_first_update=rollout, realized_penalty=pen), indent=1))
        if bad:
            raise StageError("lanes differ beyond the penalty, or the rollout / penalty check failed: " + ", ".join(bad))
        return outs + [j], (f"{len(self.T()['pairs'])} pairs differ only in the penalty weight and the run identity; equal "
                            "rollouts before the first update; ON paid the penalty, OFF none")

    def pipeline_checks(self):
        ok = lambda p, f: t18._file_ok(self.out / p, f)
        return dict(checkpoints_validated=ok("validate/inventory.json", lambda x: json.loads(x)["ok"]),
                    run_args_match=all(ok(f"match/pair_{p['OFF']}.log", lambda x: "MATCH: True" in x) for p in self.T()["pairs"]),
                    rollout_and_penalty=ok("match/penalty.json", lambda x: json.loads(x)["ok"]))

    def stage_report(self):
        outs, note = super().stage_report()
        p = self.out / "report" / "report.json"
        rep = json.loads(p.read_text())
        rep.update(pairs=self.T()["pairs"], inventory_sha256=self.T()["inventory_sha256"],
                   match=json.loads((self.out / "match" / "penalty.json").read_text()))
        p.write_text(json.dumps(rep, indent=1, default=float))
        return outs, note

    def stage_verdict(self):
        if score.rule_sha256() != self.T()["rule_sha256"]:
            raise StageError(f"the scorer's rule {score.rule_sha256()[:12]} is not the launch's {self.T()['rule_sha256'][:12]}")
        v = score.launch_verdict(self.out)
        p = self.out / "verdict" / "verdict.json"
        p.write_text(json.dumps(v, indent=1, default=float))
        p.with_suffix(".txt").write_text(score.text(v))
        return [p, p.with_suffix(".txt")], v["label"]


def lock_problems(lock, settings, launched=False):
    """T32's lock (T28 verify.json + sha256 + recipe M passes, a real approval; launched: also the T28 record taken at
    launch, unchanged) and the inventory digest the launch binds."""
    p = t32.launch_lock_problems(lock, "M") if launched else t32.lock_problems(lock)
    inv = lock.get("inventory_sha256")
    if not inv:
        p.append("--inventory-sha256 <the inventory digest printed by --validate-only in the preflight> is missing")
    elif inv != (settings.get("t29") or {}).get("inventory_sha256"):
        p.append(f"--inventory-sha256 {inv} is not the inventory computed now ({(settings.get('t29') or {}).get('inventory_sha256')})")
    return p


def launch_settings(P, records, digest, sources=SOURCES, t28_args=None):
    """The launch's settings: T28's fixed parts (T18 init merges them), the twelve lanes, the pairs with their validated
    model and sha256, the penalties, the inventory and the pinned rule."""
    rec = {r["block"]: r for r in records}
    pairs = [dict(block=b["block"], seed=b["seed"], ON=b["tags"]["ON"], OFF=b["tags"]["OFF"], source=b["source"],
                  model=rec[b["block"]]["path"], model_sha256=rec[b["block"]]["sha256"]) for b in P["blocks"]]
    lanes = [dict(block=b["block"], seed=b["seed"], F=b["tags"][a], U=None) for b in P["blocks"] for a in PENALTY]
    so = P["start_optimizer"]
    return dict(t32=dict(round=1, chain="T29"), recipe="M", lanes=lanes, runs={t: r for b in P["blocks"] for t, r in b["runs"].items()},
                ppo_seeds=list(P["ppo_seeds"]), eval_seeds=list(P["eval_seeds"]), eval_frictions=[0.30, 1.0], friction=0.30,
                eval_envs=32, eval_steps=10000, ppo_iterations=P["ppo_iterations"], shadow=False,
                start_optimizer=[so["iteration"], so["adam_steps"], so["lr"]], cal_degenerate="stop", prev_calibration=None,
                prior_held_out={}, penalty_weight=PENALTY["ON"],
                t29=dict(pairs=pairs, penalties={b["tags"][a]: w for b in P["blocks"] for a, w in b["penalty"].items()},
                         sources=[dict(s) for s in sources], t28=dict(t28_args or {}), inventory_sha256=digest,
                         rule_sha256=P["rule_sha256"]))


def completion(L):
    """T32's sub-launch completion (every stage done with unchanged outputs, 52 validated cells) and the verdict."""
    problems = t32.round_completion(L)
    try:
        out = json.loads((L.out / "verdict" / "verdict.json").read_text())["outcome"]
        if out not in score.OUTCOMES:
            problems.append(f"outcome {out} is not a T29 outcome")
    except (OSError, ValueError, KeyError) as e:
        out = None
        problems.append(f"no readable verdict ({e!r})")
    (L.out / "completion.json").write_text(json.dumps(dict(complete=not problems, problems=problems, outcome=out,
                                                           stopped_early=None), indent=1))
    return problems


# ---------------------------------------------------------------- command line
# ---------------------------------------------------------------- adopt the stopped 19 Dec launch's trained lanes
ADOPT_HEAD = "0a3f86137ea1c6d0d657257869f1def88921eb75"     # the approved launch whose match check read history row 0
ADOPT_LINE = "[t29-match] rollout before the first update: no Imagination/epistemic_uncertainty in the first logged update"


def adopt_problems(src, man, out):
    """[] when src is the stopped 0a3f861 launch with these settings and inputs: train done with unchanged outputs, every
    pair's match log holding only the row-0 failure, and no eval / report / verdict stage ever started."""
    src, out = Path(src), Path(out)
    try:
        sm = json.loads((src / "launch_manifest.json").read_text())
        tr = json.loads((src / "status" / "train.json").read_text())
        ma = json.loads((src / "status" / "match.json").read_text())
    except (OSError, ValueError) as e:
        return [f"{src}: unreadable launch records ({e!r})"]
    p = [] if sm.get("head") == ADOPT_HEAD else [f"{src} ran at {str(sm.get('head'))[:12]}, not {ADOPT_HEAD[:12]}"]
    norm = lambda s, o: json.dumps({k: v for k, v in s.items() if k != "adopt"}, sort_keys=True).replace(str(o), "<out>")
    if norm(sm["settings"], src) != norm(man["settings"], out):
        p.append("the stopped launch's settings differ from this launch's (seeds, runs, models, evaluation)")
    if {k: v["sha256"] for k, v in sm["inputs"].items()} != {k: v["sha256"] for k, v in man["inputs"].items()}:
        p.append("the stopped launch's inputs differ from this launch's")
    if tr.get("state") != "done" or tr.get("head") != ADOPT_HEAD:
        p.append(f"train stage is {tr.get('state')} at {str(tr.get('head'))[:12]}")
    p += [f"{rel} changed since the train stage" for rel, d in (tr.get("outputs") or {}).items() if sha256(src / rel) != d]
    if ma.get("state") != "error":
        p.append(f"match stage is {ma.get('state')}, not the recorded error")
    for log in sorted((src / "match").glob("pair_*.log")) or [src / "match" / "pair_*.log"]:
        if not log.is_file() or log.read_text().splitlines() != [ADOPT_LINE, "MATCH: False"]:
            p.append(f"{log.name}: not exactly the row-0 failure")
    if len(list((src / "match").glob("pair_*.log"))) != len(man["settings"]["t29"]["pairs"]):
        p.append("not one match log per pair")
    p += [f"stage {n} was started in {src}" for n in ("eval", "report", "verdict") if (src / "status" / f"{n}.json").exists()]
    return p


class T29Adopt(T29Confirm):
    """T29 with the trained lanes of the stopped 19 Dec launch (same seeds, runs and models; nothing evaluated) adopted
    instead of retrained; then the corrected match check, the 52 cells and the frozen verdict."""
    STAGES = tuple((n, "cpu" if n == "train" else k) for n, k in STAGES)
    LABEL = "T29 six-pair confirmation (#25), trained lanes adopted from the stopped 19 Dec launch"

    @classmethod
    def tables(cls):
        t = super().tables()
        check = t["check"]
        return dict(t, check=lambda s, root=".": check(dict(s, runs={}), root))   # the adopted runs exist by design

    def training_head(self):
        # The original run_args describe training. Evaluation stays on the new manifest HEAD.
        if self.S("adopt").get("head") != ADOPT_HEAD:
            raise StageError("adopt: training commit differs from the pinned source")
        return ADOPT_HEAD

    def stage_train(self):
        src = Path(self.S("adopt")["out"])
        p = adopt_problems(src, self.manifest, self.out)
        if p:
            raise StageError("adopt: " + "; ".join(p))
        outs = []
        for arm in self.arms():
            for ext in ("json", "log"):
                dst = self.out / "train" / f"{arm}.{ext}"
                dst.write_bytes((src / "train" / f"{arm}.{ext}").read_bytes())
                outs.append(dst)
            t18.trained_policy(self, arm)                  # the final policy re-derived from its log, re-hashed
        return outs, f"adopted {len(self.arms())} trained lanes from {src} (HEAD {ADOPT_HEAD[:7]}; nothing was evaluated)"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--t28-verified", default=T28_VERIFY)
    p.add_argument("--t28-sha256", default=T28_VERIFY_SHA)
    p.add_argument("--t28-root", default=t32.T28_ROOT)
    p.add_argument("--approval", default=None)
    p.add_argument("--inventory-sha256", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry", default=None)
    p.add_argument("--start-policy", default=None, help="H24A's policy file (default T18's registered path)")
    p.add_argument("--rsl-root", default=None)
    p.add_argument("--adopt", type=Path, default=None, help="the stopped 19 Dec launch folder whose trained lanes to adopt")
    a = p.parse_args(argv)
    cls = T29Adopt if a.adopt else T29Confirm
    t28_args = dict(t28_verified=str(Path(a.t28_verified).resolve()), t28_sha=a.t28_sha256.strip().lower(),
                    t28_root=str(Path(a.t28_root).resolve()))
    try:
        if a.dry_run:
            out = a.out or Path(tempfile.mkdtemp(prefix="t29_dry_")) / "plan"
            if out.exists():
                raise StageError(f"{out} exists: the dry run writes only to a fresh folder")
            P = plan(out)
            out.mkdir(parents=True)
            (out / "plan.json").write_text(json.dumps(P, indent=1))
            (out / "plan.txt").write_text(plan_text(P) + "\n")
            print("[t29] DRY RUN: nothing runs; no checkpoint is read\n" + plan_text(P) + f"\n[t29] plan written to {out}")
            return 0
        if a.validate_only:
            if a.out and a.out.exists():
                raise StageError(f"{a.out} exists")
            q, recs, digest = inventory(**t28_args)
            print(json.dumps(recs, indent=1))
            if a.out:
                a.out.mkdir(parents=True)
                (a.out / "inventory.json").write_text(json.dumps(dict(ok=not q, problems=q, records=recs, digest=digest), indent=1))
            print("".join(f"[t29] PROBLEM {x}\n" for x in q) + (f"T29 INVENTORY sha256 {digest}" if not q else "[t29] INVENTORY REFUSED"))
            return 0 if not q else 2
        lock = dict(t28_verified=t28_args["t28_verified"], t28_sha256=a.t28_sha256, t28_root=t28_args["t28_root"], recipe="M",
                    approval=a.approval, inventory_sha256=a.inventory_sha256)
        q, recs, digest = inventory(**t28_args)
        out = a.out or Path("logs/p2") / time.strftime("t29_adopt_%m%d_%H%M" if a.adopt else "t29_confirm_%m%d_%H%M", time.gmtime())
        P = plan(out)
        s = launch_settings(P, recs, digest, t28_args=t28_args) if not q else dict(t29={})
        if a.adopt:
            s["adopt"] = dict(out=str(a.adopt), head=ADOPT_HEAD)
        problems = q + lock_problems(lock, s)
        if problems:
            print("[t29] REFUSED (real mode is locked): " + "; ".join(problems))
            return 2
        lock.update(t28_sha256=t28_args["t28_sha"], t28=t32.t28_evidence(lock["t28_verified"], lock["t28_root"], "M")[1])
        if a.resume:
            L = cls(out, root=".")
            m = L.manifest
            if json.dumps({k: v for k, v in m["settings"].items() if k in s}, sort_keys=True) != json.dumps(s, sort_keys=True) or \
                    any((m["approval"] or {}).get(k) != lock.get(k) for k in ("t28_sha256", "t28_root", "recipe", "t28", "inventory_sha256")):
                raise StageError("--resume: the settings, the inventory or the T28 record differ from the launch's")
        else:
            if out.exists():
                raise StageError(f"{out} exists: T29 starts in a fresh folder (or --resume it)")
            cls.init(out, lock, dict(start_policy=a.start_policy) if a.start_policy else {}, s, root=".", rsl_root=a.rsl_root)
            (out / "plan.json").write_text(json.dumps(P, indent=1))
            (out / "plan.txt").write_text(plan_text(P) + "\n")
            L = cls(out, root=".")
        res = L.run(retry=a.retry)
        problems = completion(L)
        v = out / "verdict" / "verdict.txt"
        print((v.read_text() if v.is_file() else "") + f"[t29] run {res}; " + ("COMPLETE" if not problems else "NOT COMPLETE: " + "; ".join(problems)))
        return 0 if not problems else 1
    except StageError as e:
        print(f"[t29] ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
