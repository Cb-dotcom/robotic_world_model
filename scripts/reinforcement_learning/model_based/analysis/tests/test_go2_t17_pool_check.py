"""T17 pool check on a synthetic T16 launch folder: a clean folder passes; each kind of defect fails its own check."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np

AN = Path(__file__).resolve().parents[1]
for p in (str(AN.parent), str(AN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_d8_prepare as d8p  # noqa: E402
import go2_t16_launch as t16  # noqa: E402
import go2_t17_pool_check as pc  # noqa: E402
from pre_reset_transitions import SCHEMA, sha256  # noqa: E402

HEAD = "7ef4bf0" + "0" * 33
T, N = 120, 3


def trace(seed, meta=None, width=45):
    """Pre-reset trace: falls / time-outs, joined transitions, env 0 starts at the default reset row."""
    g = np.random.default_rng(seed)
    state = g.normal(0, .3, (T, N, width)).astype(np.float32)
    nxt = np.empty_like(state)
    nxt[:-1], nxt[-1] = state[1:], state[-1]
    done, term = np.zeros((T, N), bool), np.zeros((T, N), bool)
    for t, n in ((40, 0), (70, 2)):
        done[t, n] = term[t, n] = True
    done[59, 1] = True
    for t, n in zip(*np.nonzero(done)):
        nxt[t, n] = g.normal(0, .3, width)
    prev = g.normal(0, .5, (T, N, 12)).astype(np.float32)
    state[0, 0], prev[0, 0] = 0, 0
    state[0, 0, 8] = -1.0                                   # the default standing reset row (identical in every trace)
    step = np.zeros((T, N), np.int64)
    for n in range(N):
        k = 1
        for t in range(T):
            step[t, n], k = k, 1 if done[t, n] else k + 1
    m = {"schema": SCHEMA, "verified_terminal_rows": int(done.sum()), "robot": "go2", **(meta or {})}
    return dict(state=state, next_state=nxt, action=g.normal(0, .5, (T, N, 12)).astype(np.float32),
                command=g.uniform(-1, 1, (T, N, 3)).astype(np.float32), done=done, terminated=term,
                time_out=done & ~term, contact=(g.random((T, N, 8)) < .5).astype(np.float32),
                termination_observation=term[..., None].astype(np.float32), previous_action=prev, episode_step=step,
                metadata=np.array(json.dumps(m)))


def save(path, tr):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **tr)
    return path


def build(tmp, monkeypatch, seeds=None, edit=None):
    """A finished T16 launch (5 recordings: 2 stages x 2 frictions + stage-2 probe) under tmp/root."""
    root, out = tmp / "root", tmp / "root" / "logs" / "t16"
    S = dict(t16.SETTINGS, stage_iterations=[50, 3999], envs_record=N, record_steps=T, probe_steps=T, probe_stages=[2],
             **(seeds or {}))
    ck = {}
    for k, it in enumerate(S["stage_iterations"], 1):
        p = root / "ck" / f"model_{it}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([k]) * 64)
        ck[k] = dict(k=k, iteration=it, path=f"ck/model_{it}.pt", sha256=sha256(p))
    monkeypatch.setitem(t16.INPUTS, "s2_policy", (None, ck[2]["sha256"][:8]))
    (out / "list_checkpoints").mkdir(parents=True)
    (out / "list_checkpoints" / "stages.json").write_text(json.dumps(dict(stages=list(ck.values()))))
    sources, outputs = {}, {}
    for i, (tag, k, f, seed, steps, kind) in enumerate(t16.recordings(S)):
        meta = dict(task=t16.TASK, seed=seed, num_envs=N, num_steps=steps, checkpoint_sha256=ck[k]["sha256"],
                    git_commit=HEAD, friction_shift=None if f == 1.0 else {"scale": f}, step_dt=0.02)
        tr = trace(100 + i, meta)
        if edit:
            edit(tag, tr)
        p = save(out / "record" / f"{tag}.npz", tr)
        c = d8p.probe_counts(tr)                            # the probe-counts file format of go2_d8_prepare
        (out / "record" / f"{tag}_counts.json").write_text(json.dumps(dict(
            counts=c, minimum=d8p.probe_minimum(c), probe_sha256=sha256(p))))
        if kind == "fit":                                    # the E22 split as the T16 prepare writes it
            eps = d8p.prep.episodes(tr["done"])
            held = [dict(env=n, first=s_, last=e, kind="fall" if tr["terminated"][e, n] and not tr["time_out"][e, n]
                         else "time_out" if f_ else "unfinished")
                    for i_, (n, s_, e, f_) in enumerate(eps) if i_ in d8p.prep.withheld_set(eps, 0.1, 101)]
            (out / "prepare" / "data" / tag).mkdir(parents=True)
            (out / "prepare" / "data" / tag / "withheld.json").write_text(json.dumps(held))
            outputs[f"{tag}_withheld_sha256"] = sha256(out / "prepare" / "data" / tag / "withheld.json")
            sources[tag] = dict(sha256=sha256(p), checkpoint_sha256=ck[k]["sha256"],
                                counts=dict(withheld=len(held), withheld_falls=sum(h["kind"] == "fall" for h in held)))
    (out / "prepare" / "data" / "manifest.json").write_text(json.dumps(dict(sources=sources, split_check_ok=True, outputs=outputs)))
    r0 = save(root / "r0" / "round0.npz", trace(7))
    wh = root / "r0" / "withheld.json"
    wh.write_text(json.dumps([dict(env=0, first=0, last=40), dict(env=1, first=60, last=T - 1)]))
    inputs = dict(round0=dict(path="r0/round0.npz", sha256=sha256(r0)), r0_withheld=dict(path="r0/withheld.json", sha256=sha256(wh)),
                  s2_policy=dict(path=ck[2]["path"], sha256=ck[2]["sha256"]))
    (out / "launch_manifest.json").write_text(json.dumps(dict(head=HEAD, settings=S, inputs=inputs)))
    (out / "status").mkdir()
    for stage, files in (("list_checkpoints", ["list_checkpoints/stages.json"]), ("prepare", ["prepare/data/manifest.json"]),
                         ("record", sorted(str(p.relative_to(out)) for p in (out / "record").iterdir()))):
        (out / "status" / f"{stage}.json").write_text(json.dumps(dict(
            state="done", head=HEAD, outputs={f: sha256(out / f) for f in files})))
    return root, out


def start_data(folder, tr):
    """A minimal fitted-data folder holding every row of `tr` (segments + reset states)."""
    (folder / "segments").mkdir(parents=True)
    (folder / "start_data").mkdir()
    rows = np.concatenate([d8p.prep.rows_of(tr, n, 0, T - 1) for n in range(N)])
    np.savetxt(folder / "segments" / "s0.csv", rows, delimiter=",", fmt="%.9g")
    np.savetxt(folder / "start_data" / "state_action_data_0.csv", rows[:5], delimiter=",", fmt="%.9g")
    np.savez(folder / "reset_states.npz", state=tr["state"][0], previous_action=tr["previous_action"][0])
    return folder


def failed(res):
    return sorted(k for k, c in res["checks"].items() if not c["ok"])


def test_clean_pool_passes_and_reports_the_census(tmp_path, monkeypatch):
    root, out = build(tmp_path, monkeypatch)
    sd = start_data(tmp_path / "d6b", trace(5))
    other = save(tmp_path / "anymal.npz", trace(6, dict(robot="anymal_d")))
    narrow = save(tmp_path / "narrow.npz", trace(8, width=48))
    res = pc.check_pool(out, root, forbid=[("A", str(other)), ("W", str(narrow))], start_model=str(root / "ck/model_50.pt"),
                        start_data=str(sd))
    assert res["ok"], failed(res)
    c = res["checks"]
    assert set(c["counts"]["census"]) == {"f100k1", "f030k1", "f100k2", "f030k2", "p2"}
    assert c["counts"]["census"]["f030k2"]["withheld"] == 1 and "withheld" not in c["counts"]["census"]["p2"]
    assert c["seeds"]["seeds"] == [501, 502, 601, 602, 702]
    # the default reset row is in every trace, as a reset row only: exempt, as in the T16 split check
    assert set(c["round0"]["shared_rows"].values()) == {0} and c["start"]["pool_rows_in_start_data"] == 0
    assert c["forbid"]["files"]["W"]["shared_rows"] is None and c["forbid"]["files"]["A"]["shared_rows"] == 0


def test_changed_recording_fails_files(tmp_path, monkeypatch):
    root, out = build(tmp_path, monkeypatch)
    p = out / "record" / "f030k1.npz"
    tr = dict(np.load(p))
    tr["command"] = tr["command"] + 1                       # still a valid trace; only the stored hash catches it
    save(p, tr)
    res = pc.check_pool(out, root)
    assert failed(res) == ["counts", "files", "prepare"] and res["checks"]["prepare"]["problems"] == ["f030k1"]
    assert res["checks"]["files"]["sha_mismatch_or_unstored"] == ["record/f030k1.npz"]


def test_metadata_counts_and_policy_defects(tmp_path, monkeypatch):
    def edit(tag, tr):
        if tag == "f100k2":
            m = json.loads(str(tr["metadata"]))
            tr["metadata"] = np.array(json.dumps(dict(m, git_commit="other", friction_shift={"scale": 1.0})))
    root, out = build(tmp_path, monkeypatch, edit=edit)
    cj = json.loads((out / "record" / "p2_counts.json").read_text())
    (out / "record" / "p2_counts.json").write_text(json.dumps(dict(cj, counts=dict(cj["counts"], time_outs=-1))))
    (root / "ck" / "model_50.pt").write_bytes(b"retrained")
    res = pc.check_pool(out, root)
    assert {"metadata", "counts", "policy"} <= set(failed(res))
    assert "git_commit" in res["checks"]["metadata"]["problems"][0] and "shifted" in res["checks"]["metadata"]["problems"][0]
    assert res["checks"]["counts"]["mismatch"] == ["p2"]


def test_reserved_evaluation_seed_fails(tmp_path, monkeypatch):
    root, out = build(tmp_path, monkeypatch, seeds=dict(probe_seed_base=42))     # p2 -> seed 44
    res = pc.check_pool(out, root)
    assert failed(res) == ["seeds"] and res["checks"]["seeds"]["collisions"] == [44]


def test_round0_withheld_rows_in_the_pool_fail(tmp_path, monkeypatch):
    root, out = build(tmp_path, monkeypatch)
    shutil.copyfile(out / "record" / "f030k2.npz", root / "r0" / "round0.npz")    # a pool recording posing as round 0
    m = json.loads((out / "launch_manifest.json").read_text())
    m["inputs"]["round0"]["sha256"] = sha256(root / "r0" / "round0.npz")
    (out / "launch_manifest.json").write_text(json.dumps(m))
    res = pc.check_pool(out, root)
    assert failed(res) == ["round0"] and res["checks"]["round0"]["shared_rows"]["f030k2"] > 0


def test_forbidden_file_and_start_data_overlap_fail(tmp_path, monkeypatch):
    root, out = build(tmp_path, monkeypatch)
    pool = dict(np.load(out / "record" / "f100k1.npz"))
    copy = save(tmp_path / "copy.npz", dict(pool, extra=np.zeros(1)))           # other bytes, same rows
    sd = start_data(tmp_path / "d6b", pool)
    res = pc.check_pool(out, root, forbid=[("same", str(out / "record" / "p2.npz")), ("copy", str(copy))],
                        start_model=str(root / "ck/model_50.pt"), start_model_sha="ffff", start_data=str(sd))
    assert failed(res) == ["forbid", "start"]
    f = res["checks"]["forbid"]["files"]
    assert f["same"]["same_file"] and f["copy"]["shared_rows"] == T * N and not f["copy"]["same_file"]
    assert res["checks"]["start"]["pool_rows_in_start_data"] > 0


def test_cli_writes_a_fresh_folder_and_exit_codes(tmp_path, monkeypatch, capsys):
    root, out = build(tmp_path, monkeypatch)
    dest = tmp_path / "check"
    assert pc.main(["--t16-out", str(out), "--root", str(root), "--out", str(dest)]) == 0
    assert json.loads((dest / "pool_check.json").read_text())["ok"]
    assert "POOL CHECK: PASS" in capsys.readouterr().out
    assert pc.main(["--t16-out", str(out), "--root", str(root), "--out", str(dest)]) == 2      # never overwrites
    (out / "record" / "p2.npz").write_bytes(b"x")
    assert pc.main(["--t16-out", str(out), "--root", str(root), "--out", str(tmp_path / "c2")]) == 2
