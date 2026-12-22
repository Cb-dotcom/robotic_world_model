"""T37 launcher (CPU, synthetic, no Isaac Sim, no torch): the fresh-training plan (6 blocks, 12 trainings, nothing
adopted; 52 spawn + 26 standard cells, 1 smoke, 26 traces), seed and run reservations, the spawn-cell reader (2.0 s
episodes, first 100 completed episodes per env, the 50-step window edge, every refusal), the smoke check, the trace
movement summary, the launch's stages and commands, the real-mode lock, the verdict stage and completion."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
for p in (str(MB), str(MB / "analysis"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_d8_score as sc  # noqa: E402
import go2_t19_launch as t19  # noqa: E402
import go2_t28_launch as t28  # noqa: E402
import go2_t37_launch as L  # noqa: E402
import test_go2_t18_launch as h  # noqa: E402
import test_go2_t29_launch as h29  # noqa: E402
import test_go2_t32_launch as h32  # noqa: E402
import test_go2_t37_score as hs  # noqa: E402

FIELDS = ["env", "start", "length", "counted_steps", "fall", "censored", "mean_speed_act", "steps_since_cmd_change", "cmd_speed_end"]


@pytest.fixture(autouse=True)
def no_prefixes(monkeypatch):
    monkeypatch.setattr(t28, "INPUTS", {k: (v[0], None) for k, v in t28.INPUTS.items()})
    monkeypatch.setattr(t19, "INPUTS", {k: (v[0], None) for k, v in t19.INPUTS.items()})
    monkeypatch.delenv("D8_PYTHONPATH", raising=False)


# ---------------------------------------------------------------- the plan
def test_dry_run_plans_a_fresh_training_replication(tmp_path, capsys):
    out = tmp_path / "dry"
    assert L.main(["--dry-run", "--out", str(out)]) == 0
    P = json.loads((out / "plan.json").read_text())
    assert P["counts"] == dict(blocks=6, trainings=12, cells=26, start_cells=2, spawn_cells=52, smoke_cells=1, traces=26)
    assert P["adopted"] is False and "adopt" not in json.dumps(P).replace('"adopted": false', "")
    assert [b["seed"] for b in P["blocks"]] == list(L.PPO_SEEDS) and P["eval_seeds"] == [162] and P["spawn_seeds"] == [160, 161]
    assert [r for b in P["blocks"] for r in b["runs"].values()] == list(range(6701, 6713))
    assert all(b["penalty"] == dict(ON=-1.0, OFF=0.0) for b in P["blocks"]) and P["ppo_iterations"] == 300
    assert P["start_optimizer"] == dict(iteration=4298, adam_steps=6000, lr="2.562891e-04")
    assert P["rule_sha256"] == L.score.PINNED_RULE_SHA256 and P["override"] == "env.episode_length_s=2.0"
    assert P["blocks"][0]["model"] == f"{L.t29.T28_RUN}/retrain/r1M/run/t19u_wm.pt"            # T29's six models
    assert P["blocks"][5]["model"] == f"{L.t29.T32_RUN}/r1/retrain/r3M/run/t19u_wm.pt"
    assert all("/eval_spawn/f" in c and "_cmd10_ep2_s16" in c for cs in P["spawn_cells"].values() for c in cs)
    assert sorted(x["seed"] for x in P["traces"]) == list(range(3711, 3724)) + list(range(3731, 3744))
    g = P["budget"]
    assert g["units"] == dict(lane=12, cell=79, record=26)
    assert abs(g["light_h"] - (12 * 2577 / 9 + 79 * 4452 / 40 + 26 * 937 / 12) / 3600) < 1e-9
    shared_rec = 937 / 12 * (2387.4 / 12) / (4452 / 40)
    assert abs(g["shared_h"] - (12 * 1486.7 / 3 + 79 * 2387.4 / 12 + 26 * shared_rec) / 3600) < 1e-9
    assert "COUNTS: 6 blocks, 12 trainings, 52 spawn cells, 26 standard cells (2 START), 1 smoke cell, 26 traces" in capsys.readouterr().out
    assert L.main(["--dry-run", "--out", str(out)]) == 2


def test_the_class_trains_fresh_lanes():
    assert not issubclass(L.T37Replication, L.t29.T29Adopt) and issubclass(L.T37Replication, L.t29.T29Confirm)
    k = dict(L.T37Replication.STAGES)
    assert [n for n, _ in L.T37Replication.STAGES] == ["import_check", "preflight", "validate", "smoke", "train", "match",
                                                       "eval_spawn", "eval", "traces", "report", "verdict"]
    assert k["train"] == k["smoke"] == k["eval_spawn"] == k["eval"] == k["traces"] == "gpu" and k["match"] == "cpu"


def test_seeds_and_runs_are_new():
    L.check_plan()
    for kw, match in ((dict(ppo=(2901,) + L.PPO_SEEDS[1:]), "PPO seeds"), (dict(ppo=(9401,) + L.PPO_SEEDS[1:]), "PPO seeds"),
                      (dict(ppo=(3601,) + L.PPO_SEEDS[1:]), "PPO seeds"), (dict(ppo=(9101,) + L.PPO_SEEDS[1:]), "PPO seeds"),
                      (dict(ppo=(1000,) + L.PPO_SEEDS[1:]), "PPO seeds"), (dict(ppo=(3701,) * 6), "PPO seeds"),
                      (dict(ev=(92, 160, 161, 163)), "evaluation"), (dict(ev=(94, 160, 161, 163)), "evaluation"),
                      (dict(ev=(120, 160, 161, 163)), "evaluation"), (dict(ev=(90, 160, 161, 163)), "evaluation"),
                      (dict(ev=(162, 162, 161, 163)), "evaluation"), (dict(ev=(3711, 160, 161, 163)), "evaluation"),
                      (dict(traces=[3051] + list(range(3712, 3737))), "evaluation"), (dict(traces=[3101]), "evaluation"),
                      (dict(traces=[3701]), "evaluation"),
                      (dict(runs=list(range(6401, 6413))), "run IDs"), (dict(runs=list(range(6501, 6513))), "run IDs"),
                      (dict(runs=list(range(6601, 6613))), "run IDs"), (dict(runs=list(range(6201, 6213))), "run IDs"),
                      (dict(runs=[6701] * 12), "run IDs")):
        with pytest.raises(L.StageError, match=match):
            L.check_plan(**kw)


# ---------------------------------------------------------------- spawn cells, smoke, traces
def write_spawn(folder, envs=2, steps=300, falls=None, seed=160, friction=1.0, eps_s=2.0, length=100, ckpt=None):
    """A synthetic 2.0 s evaluator cell: per env, the leading fall lengths in falls[env], then length-step time-outs."""
    folder.mkdir(parents=True, exist_ok=True)
    rows, n_falls = [], 0
    for env in range(envs):
        t, q = 0, list((falls or {}).get(env, []))
        while t < steps:
            n, fall = (q.pop(0), True) if q else (length, False)
            cens = t + n > steps
            if cens:
                n, fall = steps - t, False
            rows.append(dict(env=env, start=t, length=n, counted_steps=n - 1, fall=fall, censored=cens, mean_speed_act=1.0,
                             steps_since_cmd_change=n, cmd_speed_end=1.0))
            n_falls += fall
            t += n
    with open(folder / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    ck = ckpt or folder / "policy.pt"
    if not ckpt:
        ck.write_bytes(b"policy")
    (folder / "episodes_summary.json").write_text(json.dumps(dict(
        checkpoint=str(ck), task=sc.TASK, num_envs=envs, num_steps=steps, seed=seed, std=0.5, cmd_resample_s=10.0, step_dt=0.02,
        episode_length_s=eps_s, command_resampling_time_range_s=[10.0, 10.0], push_robot=dict(enabled=False),
        friction_shift=None if friction == 1.0 else dict(factor=friction, verified=True),
        summary=dict(falls=n_falls, counted_steps=sum(r["counted_steps"] for r in rows), speed_act_per_step=1.0, speed_ratio=0.9,
                     track_per_step=0.8, exposure_s=envs * steps * 0.02))))
    (folder / "eval.log").write_text("[eval_ep] wrote\n" if friction == 1.0 else "[friction] verified in the simulator\n")
    return folder


def test_spawn_cell_counts_the_first_100_completed_episodes_and_the_window_edge(tmp_path):
    c = L.spawn_cell(write_spawn(tmp_path / "c", falls={0: [50, 51]}), 160, 1.0, 2, 300)
    assert c["starts"] == 6 and c["start_falls"] == 1 and c["falls_51_100"] == 1          # step 50 counts, 51 does not
    assert c["falls"] == 2 and c["episode_length_s"] == 2.0 and c["max_length"] == 100 and c["nonfall_not_100"] == 0
    assert "lengths" not in c and json.dumps(c)                                            # JSON-safe record
    c = L.spawn_cell(write_spawn(tmp_path / "x", falls={1: [5, 5, 5]}, friction=0.3), 160, 0.3, 2, 300)
    assert c["starts"] == 6 and c["start_falls"] == 3        # env 1: 3 falls then 3 time-outs; only the first 3 count


@pytest.mark.parametrize("kw, match", [(dict(eps_s=20.0), "override did not apply"), (dict(length=99), "not 100 steps"),
                                       (dict(length=150), "an episode of 150 steps .* fewer than 3"),
                                       (dict(seed=161), "seed = 161")])
def test_spawn_cell_refusals(tmp_path, kw, match):
    with pytest.raises(sc.CellInvalid, match=match):
        L.spawn_cell(write_spawn(tmp_path / "c", **kw), 160, 1.0, 2, 300)


def test_smoke_check(tmp_path):
    sha = L.sha256(write_spawn(tmp_path / "ok", envs=32, steps=300, falls={3: [20]}, seed=163) / "policy.pt")
    p, c = L.smoke_problems(tmp_path / "ok", 163, 32, 300, sha)
    assert p == [] and c["starts"] == 96 and c["start_falls"] == 1
    assert "not START" in L.smoke_problems(tmp_path / "ok", 163, 32, 300, "0" * 64)[0][0]
    write_spawn(tmp_path / "bad", envs=32, steps=300, seed=163, eps_s=20.0, length=300)
    p, c = L.smoke_problems(tmp_path / "bad", 163, 32, 300, sha)
    assert c is None and "override did not apply" in p[0]


def test_trace_movement_reads_steps_1_to_50(tmp_path):
    T, N = 120, 2
    step = np.tile((np.arange(T) % 100 + 1)[:, None], (1, N))
    ns = np.zeros((T, N, 45), np.float32)
    ns[..., 0] = np.where(step <= 50, 0.5, 1.0)                   # half speed along x in the first second
    cmd = np.zeros((T, N, 3), np.float32)
    cmd[..., 0] = 1.0
    cmd[:, 1, :2] = [0.0, 2.0]                                    # env 1 commanded along y: no progress along it
    np.savez(tmp_path / "t.npz", episode_step=step, next_state=ns, command=cmd)
    m = L.trace_movement(tmp_path / "t.npz")
    assert m["rows_50"] == 2 * 70 and m["starts"] == 4
    assert abs(m["progress_ratio_50"] - 70 * 0.5 / (70 * 1.0 + 70 * 2.0)) < 1e-9
    assert abs(m["speed_ratio_50"] - 140 * 0.5 / 210) < 1e-9


# ---------------------------------------------------------------- the launch
def repo(tmp_path, monkeypatch):
    root, paths = h32.repo(tmp_path, monkeypatch)
    for rel in set(L.CODE) - set(L.t32.CODE):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# {rel}\n")
    subprocess.run(h.GIT + ["add", "-A"], cwd=root, check=True)
    subprocess.run(h.GIT + ["commit", "-qm", "t37"], cwd=root, check=True)
    return root, paths


def launch(tmp_path, monkeypatch):
    root, paths = repo(tmp_path, monkeypatch)
    srcs, t = h29.fake_sources(tmp_path)
    p, recs, digest = L.t29.inventory(srcs, **t)
    assert p == []
    P = L.plan(root / "t37")
    L.T37Replication.init(root / "t37", None, paths, L.launch_settings(P, recs, digest, t), root=root, rsl_root=root.parent / "rsl_rl_rwm")
    return L.T37Replication(root / "t37", root=root), P, root, paths


def arg(c, flag):
    return c[c.index(flag) + 1]


def test_launch_commands(tmp_path, monkeypatch):
    lc, P, root, paths = launch(tmp_path, monkeypatch)
    assert lc.arms() == tuple(t for k in L.PPO_SEEDS for t in (f"ON{k}", f"OFF{k}")) and not lc.manifest["gpu_allowed"]
    c = lc.commands()
    assert set(c) <= {n for n, _ in lc.STAGES} and {"preflight", "smoke", "train", "eval_spawn", "eval", "traces"} <= set(c)
    assert any("test_go2_t37_launch.py" in x for x in c["preflight"][0]) and any("test_go2_t29_launch.py" in x for x in c["preflight"][0])
    for k, (on, off) in enumerate(zip(c["train"][::2], c["train"][1::2])):
        assert arg(on, "--penalty-weight") == "-1.0" and arg(off, "--penalty-weight") == "0.0" and "--init-policy-optimizer" in on
        assert arg(on, "--seed") == arg(off, "--seed") == str(3701 + k)
        assert (arg(on, "paper_warm"), arg(off, "paper_warm")) == (str(6701 + 2 * k), str(6702 + 2 * k))
    (sm,) = c["smoke"]
    assert sm[-1] == "env.episode_length_s=2.0" and arg(sm, "--seed") == "163" and arg(sm, "--num_steps") == "300"
    assert arg(sm, "--checkpoint") == paths["start_policy"] and arg(sm, "--friction-scale") == "1.0"
    assert len(c["eval_spawn"]) == 52 and all(x[-1] == "env.episode_length_s=2.0" for x in c["eval_spawn"])
    assert {arg(x, "--seed") for x in c["eval_spawn"]} == {"160", "161"} and {arg(x, "--num_steps") for x in c["eval_spawn"]} == {"10000"}
    assert all("/eval_spawn/" in arg(x, "--out_csv") for x in c["eval_spawn"])
    assert len(c["eval"]) == 26 and {arg(x, "--seed") for x in c["eval"]} == {"162"} and all("episode_length" not in " ".join(x) for x in c["eval"])
    assert len(c["traces"]) == 26 and {arg(x, "--num_envs") for x in c["traces"]} == {"64"} and {arg(x, "--num_steps") for x in c["traces"]} == {"5000"}
    assert sorted(int(arg(x, "--seed")) for x in c["traces"]) == sorted(x["seed"] for x in P["traces"])
    assert sum(arg(x, "--checkpoint") == paths["start_policy"] for x in c["traces"]) == 2


def test_real_mode_lock_and_inventory(tmp_path, capsys, monkeypatch):
    recs = [dict(block=b, path=f"/m/{b}.pt", sha256=f"{b}" * 64) for b in range(1, 7)]
    monkeypatch.setattr(L.t29, "inventory", lambda *a, **k: ([], recs, L.INVENTORY_SHA))
    monkeypatch.setattr(L.T37Replication, "init", classmethod(lambda *a, **k: pytest.fail("a launch was initialized")))
    assert L.main(h29.real(tmp_path, "--inventory-sha256", L.INVENTORY_SHA)) == 2
    assert capsys.readouterr().out.strip() == "[t37] REFUSED (real mode is locked): --approval is missing or empty"
    assert L.main(["--validate-only"]) == 0 and capsys.readouterr().out.strip().endswith(f"T37 INVENTORY sha256 {L.INVENTORY_SHA}")
    monkeypatch.setattr(L.t29, "inventory", lambda *a, **k: ([], recs, "e" * 64))     # a different (valid) inventory
    assert L.main(["--validate-only"]) == 2 and "is not T29's validated" in capsys.readouterr().out
    assert L.main(h29.real(tmp_path, "--approval", "2026-12-23 T37 replication launch approved", "--inventory-sha256", "e" * 64)) == 2
    assert "is not T29's validated" in capsys.readouterr().out and not (tmp_path / "real").exists()


def test_verdict_stage_and_completion(tmp_path, monkeypatch):
    lc, P, root, _ = launch(tmp_path, monkeypatch)
    spawn, standard, traces, _ = hs.inputs()
    for d in ("report", "verdict"):
        (lc.out / d).mkdir()
    rep = dict(spawn=spawn, policies=standard, traces=traces, validated_cells=[{}] * 26, spawn_cells=[{}] * 52)
    (lc.out / "report" / "report.json").write_text(json.dumps(rep))
    outs, note = lc.stage_verdict()
    v = json.loads((lc.out / "verdict" / "verdict.json").read_text())
    assert v["outcome"] == "REPLICATED" and note == v["label"] and v["rule_sha256"] == lc.X()["rule_sha256"]
    for n, _ in lc.STAGES:
        lc.status_path(n).write_text(json.dumps(dict(state="done", outputs={})))
    assert L.completion(lc) == [] and json.loads((lc.out / "completion.json").read_text())["outcome"] == "REPLICATED"
    (lc.out / "report" / "report.json").write_text(json.dumps(dict(rep, spawn_cells=[{}] * 50)))
    assert L.completion(lc) == ["report validated 50 spawn cells, not 52"]
    monkeypatch.setattr(L.score, "rule_sha256", lambda: "0" * 64)
    with pytest.raises(L.StageError, match="is not the launch's"):
        lc.stage_verdict()


def test_verdict_stage_refuses_an_unpinned_rule(tmp_path, monkeypatch):
    lc, P, root, _ = launch(tmp_path, monkeypatch)
    spawn, standard, traces, _ = hs.inputs()
    for d in ("report", "verdict"):
        (lc.out / d).mkdir()
    (lc.out / "report" / "report.json").write_text(json.dumps(dict(spawn=spawn, policies=standard, traces=traces)))
    monkeypatch.setattr(L.score, "PINNED_RULE_SHA256", "1" * 64)
    with pytest.raises(L.StageError, match="verdict refused: .*not the pinned"):
        lc.stage_verdict()


# ---------------------------------------------------------------- the T37 stages with a fake evaluator and recorder
def small(lc, envs=2, steps=300, rec_envs=2, rec_steps=120):
    m = json.loads((lc.out / "launch_manifest.json").read_text())
    m["settings"].update(eval_envs=envs, eval_steps=steps, envs_record=rec_envs, batch_steps=rec_steps)
    (lc.out / "launch_manifest.json").write_text(json.dumps(m))
    return L.T37Replication(lc.out, root=lc.root)


def fake_policies(lc, monkeypatch):
    pol = {"START": (lc.inp("start_policy"), lc.manifest["inputs"]["start_policy"]["sha256"])}
    for t in lc.arms():
        f = lc.root / "pol" / f"{t}.pt"
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(t.encode())
        pol[t] = (str(f), L.sha256(f))
    monkeypatch.setattr(lc, "policies", lambda: pol)
    return pol


def fake_runner(lc, apply_override=True, falls=None):
    lc.gpu_free_mb = lambda: 10 ** 6                              # never wait for the (absent) GPU
    def run(cmd, log, gpu):
        a = lambda flag: cmd[cmd.index(flag) + 1]
        f = float(a("--friction-scale"))
        Path(log).write_text("[friction] verified in the simulator\n" if f != 1.0 else "done\n")
        if "--out_csv" in cmd:
            spawn = cmd[-1] == L.OVERRIDE and apply_override
            write_spawn(Path(a("--out_csv")).parent, envs=int(a("--num_envs")), steps=int(a("--num_steps")), seed=int(a("--seed")),
                        friction=f, eps_s=2.0 if spawn else 20.0, length=100 if spawn else 1000, ckpt=Path(a("--checkpoint")),
                        falls=falls)
            return 0
        T, N = int(a("--num_steps")), int(a("--num_envs"))
        step = np.tile((np.arange(T) % 100 + 1)[:, None], (1, N))
        done = step == 100
        ns = np.zeros((T, N, 45), np.float32)
        ns[..., 0] = 0.6
        cmd_ = np.zeros((T, N, 3), np.float32)
        cmd_[..., 0] = 1.0
        meta = dict(num_envs=N, num_steps=T, step_dt=0.02, seed=int(a("--seed")), command_resampling_s=[10.0, 10.0],
                    friction_shift=None if f == 1.0 else dict(factor=f, verified=True), checkpoint_sha256=L.sha256(a("--checkpoint")))
        np.savez(a("--out"), metadata=np.array(json.dumps(meta)), episode_step=step, next_state=ns, command=cmd_, done=done,
                 time_out=done, terminated=done)
        return 0
    return run


def recorded(lc, stage, outs):
    lc._write_status(stage, dict(stage=stage, state="done", wall_s=1.0, note="", outputs={
        str(Path(p).resolve().relative_to(lc.out.resolve())): L.sha256(p) for p in outs}))


def test_smoke_spawn_traces_and_report_parts(tmp_path, monkeypatch):
    lc, P, root, paths = launch(tmp_path, monkeypatch)
    lc = small(lc)
    pol = fake_policies(lc, monkeypatch)
    lc.runner = fake_runner(lc, falls={0: [50, 51]})
    for d in ("smoke", "eval_spawn", "traces"):
        (lc.out / d).mkdir()
    outs, note = lc.stage_smoke()
    sm = json.loads((lc.out / "smoke" / "smoke.json").read_text())
    assert sm["ok"] and sm["cell"]["starts"] == 6 and "override applied" in note
    outs, note = lc.stage_eval_spawn()
    assert len(list((lc.out / "eval_spawn").glob("*/*/episodes.csv"))) == 52 and "52 spawn cells" in note
    recorded(lc, "eval_spawn", outs)
    want = {t: sha for t, (_, sha) in pol.items()}
    pooled, cells = lc.spawn_report(want)
    assert len(cells) == 52 and len(pooled) == 26
    x = pooled["OFF3703@1"]
    assert (x["starts"], x["start_falls"], x["falls_51_100"], x["episode_length_s"], x["max_length"]) == (12, 2, 2, [2.0], 100)
    assert L.score.spawn_valid(x)
    outs, note = lc.stage_traces()
    man = json.loads((lc.out / "traces" / "lanes.json").read_text())
    assert len(man["lanes"]) == 24 and len(man["start"]) == 2 and man["norm"]["sha256"] == lc.manifest["inputs"]["t16_norm"]["sha256"]
    lane = next(l for l in man["lanes"] if l["name"] == "ON3702_f100")
    assert (lane["block"], lane["arm"], lane["friction"]) == (2, "ON", 1.0) and lane["reference_model"]["name"] == "H24"
    assert lane["model"]["sha256"] == lc.S("t29")["pairs"][1]["model_sha256"]
    tr = lc.trace_report(want)
    assert len(tr) == 26 and abs(tr["OFF3706@0.3"]["progress_ratio_50"] - 0.6) < 1e-6 and tr["START@1"]["seed"] == 3731
    # a spawn file changed after the stage, a wrong policy, a 20 s cell under eval_spawn
    csvf = lc.out / "eval_spawn" / "f100" / "ON3701_cmd10_ep2_s160" / "episodes.csv"
    with pytest.raises(L.StageError, match="not ON3702's policy"):
        lc.spawn_report(dict(want, ON3702="0" * 64))
    summ = csvf.with_name("episodes_summary.json")
    summ.write_text(json.dumps(dict(json.loads(summ.read_text()), edited=True)))
    with pytest.raises(L.StageError, match="is not the file the eval_spawn stage recorded"):
        lc.spawn_report(want)
    summ.write_text(summ.read_text().replace('"episode_length_s": 2.0', '"episode_length_s": 20.0'))
    with pytest.raises(L.StageError, match="override did not apply"):
        lc.spawn_report(want)


def test_smoke_stops_the_launch_when_the_override_is_ignored(tmp_path, monkeypatch):
    lc, P, root, paths = launch(tmp_path, monkeypatch)
    lc.runner = fake_runner(lc, apply_override=False)
    (lc.out / "smoke").mkdir()
    with pytest.raises(L.StageError, match="smoke: .*override did not apply"):
        lc.stage_smoke()
    assert json.loads((lc.out / "smoke" / "smoke.json").read_text())["ok"] is False


def test_standard_cells_must_be_20s_and_give_phases(tmp_path, monkeypatch):
    lc, P, root, paths = launch(tmp_path, monkeypatch)
    want = {t: "x" for t in ("START",) + lc.arms()}
    for t in want:
        for f in lc.S("eval_frictions"):
            write_spawn(lc.cell(t, f, 162), envs=1, steps=2000, eps_s=20.0, length=1000, falls={0: [50, 51, 600]}, seed=162)
    ph = lc.standard_report(want)
    assert len(ph) == 26 and ph["ON3701@1"] == {"1-50": 1, "51-500": 1, "501-1000": 1}
    s = lc.cell("OFF3702", 1.0, 162) / "episodes_summary.json"
    s.write_text(s.read_text().replace('"episode_length_s": 20.0', '"episode_length_s": 2.0'))
    with pytest.raises(L.StageError, match="not 20.0"):
        lc.standard_report(want)
