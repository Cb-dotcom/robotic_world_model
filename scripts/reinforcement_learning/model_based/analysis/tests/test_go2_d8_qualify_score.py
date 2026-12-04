"""D8 qualification scorer and cell runner: the six-cell Stage 1, held-out seeds, policy hashes, friction records
(a verified shift and the evaluator's no-shift record), F8 optional, and the runner's archive / fresh-folder guards."""
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import go2_d8_qualify_score as q  # noqa: E402
import go2_d8_score as sc  # noqa: E402
from pre_reset_transitions import sha256  # noqa: E402
from test_go2_d8_score import write_cell  # noqa: E402

ENVS, STEPS = 4, 2000
FALLS = dict(U8=3, D7=6, S2=4)


def policies(tmp_path, tags=("U8", "D7", "S2", "F8")):
    d = tmp_path / "ck"
    d.mkdir(exist_ok=True)
    for t in tags:
        (d / f"{t}.pt").write_bytes(f"policy {t}".encode())
    return {t: d / f"{t}.pt" for t in tags}


def cell(d, tag, seed, n_falls, ck, friction=0.3, cmd=10, record="auto", log="auto", **kw):
    f = d / f"{tag}_cmd{cmd}_s{seed}"
    n = write_cell(f, envs=ENVS, steps=STEPS, n_falls=n_falls, seed=seed, cmd=cmd, friction=friction,
               seed_data=sum(map(ord, tag)) + seed, **kw)                   # deterministic (no str hash)
    s = json.loads((f / "episodes_summary.json").read_text())
    s["checkpoint"] = str(ck)
    if record == "auto" and friction == 1.0:
        s["friction_shift"] = None                      # eval_episode_stats.py with --friction-scale 1.0
    elif record == "drop":
        del s["friction_shift"]
    (f / "episodes_summary.json").write_text(json.dumps(s))
    if log == "auto":
        log = "[eval_ep] wrote\n" if friction == 1.0 else "[friction] verified in the simulator: {...}\n"
    (f / "eval.log").write_text(log)
    return n


def stage(tmp_path, seeds=(44, 45), friction=0.3, falls=None, tags=("U8", "D7", "S2"), **kw):
    ck = policies(tmp_path)
    d = tmp_path / "out" / "eval"
    stage.falls = {t: sum(cell(d, t, s, (falls or FALLS).get(t, 5), ck[t], friction=friction, **kw.get(t, {}))
                          for s in seeds) for t in tags}
    return d, {t: sha256(p) for t, p in ck.items()}


def test_stage1_six_cells_accepted_and_labelled(tmp_path):
    d, exp = stage(tmp_path)
    assert sorted(p.name for p in d.iterdir()) == sorted(f"{t}_cmd10_s{s}" for t in ("U8", "D7", "S2") for s in (44, 45))
    p = q.score(d, 0.3, 10, [44, 45], {t: exp[t][:8] for t in ("U8", "D7", "S2")}, ENVS, STEPS)
    assert set(p) == {"U8", "D7", "S2"}                                  # F8 not required
    u, d7, s2 = (stage.falls[t] for t in ("U8", "D7", "S2"))
    assert (p["U8"]["falls"], p["D7"]["falls"], p["S2"]["falls"]) == (u, d7, s2) and u <= 1.25 * s2 + 3
    assert p["U8"]["checkpoint_sha256"] == exp["U8"]
    r = q.readout(p)
    assert r["bars"]["fall_bar"] == 1.25 * s2 + 3 and r["u8_holds"] and r["u8_result"] == "U8 HOLDS"
    assert r["u8_vs_d7"]["falls_ratio"] == u / d7 and r["u8_vs_d7"]["u8_le_080_d7"] == (u <= 0.8 * d7)
    out = tmp_path / "q.json"
    args = ["--cells", str(d), "--friction", "0.3", "--cmd", "10", "--seeds", "44", "45", "--envs", str(ENVS),
            "--steps", str(STEPS), "--out", str(out)] + [f"--expect-ckpt={t}={exp[t]}" for t in ("U8", "D7", "S2")]
    assert q.main(args) == 0
    txt = out.with_suffix(".txt").read_text()
    assert "DEVELOPMENT EVIDENCE" in txt and "friction x0.3, 10 s commands, seeds 44 + 45" in txt and "U8 HOLDS" in txt
    assert json.loads(out.read_text())["readout"]["u8_holds"] is True
    with pytest.raises(FileExistsError):                                 # never overwritten
        q.main(args)


def test_u8_does_not_hold_on_movement_or_falls(tmp_path):
    d, exp = stage(tmp_path, falls=dict(U8=9, D7=6, S2=1), U8=dict(speed=0.75))
    p = q.score(d, 0.3, 10, [44, 45], exp, ENVS, STEPS)
    r = q.readout(p)
    assert p["U8"]["falls"] > 1.25 * p["S2"]["falls"] + 3
    assert not r["u8_holds"] and r["u8_result"] == \
        f"U8 DOES NOT HOLD (movement not kept; falls {p['U8']['falls']} > {1.25 * p['S2']['falls'] + 3:g})"


@pytest.mark.parametrize("seeds", [[42, 43], [43, 44], [44, 44], []])
def test_d8_seeds_refused(tmp_path, seeds):
    d, exp = stage(tmp_path, seeds=[s for s in set(seeds)] or (44,))
    with pytest.raises(sc.CellInvalid):
        q.score(d, 0.3, 10, seeds, exp, ENVS, STEPS)


def test_d8_seeds_refused_by_main(tmp_path, capsys):
    d, exp = stage(tmp_path, seeds=(42, 43))
    args = ["--cells", str(d), "--friction", "0.3", "--cmd", "10", "--seeds", "42", "43", "--envs", str(ENVS),
            "--steps", str(STEPS), "--out", str(tmp_path / "q.json")] + [f"--expect-ckpt={t}={exp[t]}" for t in exp]
    assert q.main(args) == 3 and "not held out" in capsys.readouterr().out and not (tmp_path / "q.json").exists()


def test_wrong_or_missing_policy_hash_refused(tmp_path):
    d, exp = stage(tmp_path)
    with pytest.raises(sc.CellInvalid, match="U8 checkpoint sha256"):
        q.score(d, 0.3, 10, [44, 45], dict(exp, U8=exp["D7"]), ENVS, STEPS)
    with pytest.raises(sc.CellInvalid, match="no expected policy sha256 for D7"):
        q.score(d, 0.3, 10, [44, 45], {t: exp[t] for t in ("U8", "S2")}, ENVS, STEPS)
    Path(json.loads((d / "U8_cmd10_s45" / "episodes_summary.json").read_text())["checkpoint"]).write_bytes(b"changed")
    with pytest.raises(sc.CellInvalid, match="U8 checkpoint sha256"):
        q.score(d, 0.3, 10, [44, 45], exp, ENVS, STEPS)


def test_same_file_for_two_policies_refused(tmp_path):
    d, exp = stage(tmp_path)
    ck = json.loads((d / "U8_cmd10_s44" / "episodes_summary.json").read_text())["checkpoint"]
    for s in (44, 45):
        f = d / f"D7_cmd10_s{s}" / "episodes_summary.json"
        f.write_text(json.dumps(dict(json.loads(f.read_text()), checkpoint=ck)))
    with pytest.raises(sc.CellInvalid):
        q.score(d, 0.3, 10, [44, 45], dict(exp, D7=exp["U8"]), ENVS, STEPS)


@pytest.mark.parametrize("made, scored, kw, match", [
    (0.3, 0.5, {}, "not a verified x0.5"),                              # shift at another factor
    (1.0, 0.3, {}, "no friction read-back"),                            # no-shift cells scored as x0.30
    (0.3, 1.0, {}, "expected null"),                                    # shifted cells scored as nominal
    (1.0, 1.0, dict(record="drop"), "expected null"),                   # no record at all is not "no shift"
    (1.0, 1.0, dict(log="[friction] ground friction x0.3\n"), "reports a friction shift"),
    (0.3, 0.3, dict(log="[eval_ep] wrote\n"), "no friction read-back"),
])
def test_friction_record_must_match_condition(tmp_path, made, scored, kw, match):
    d, exp = stage(tmp_path, friction=made, **{t: kw for t in ("U8", "D7", "S2")})
    with pytest.raises(sc.CellInvalid, match=match):
        q.score(d, scored, 10, [44, 45], exp, ENVS, STEPS)


def test_nominal_friction_condition(tmp_path):
    d, exp = stage(tmp_path, friction=1.0)
    read = sc.read_cell
    p = q.score(d, 1.0, 10, [44, 45], exp, ENVS, STEPS)
    assert sc.read_cell is read                                         # the frozen scorer is left as it was
    assert all(c["friction_record"] is None for c in p["U8"]["per_seed"])
    assert q.condition_name(1.0, 10, [44, 45]).startswith("nominal friction (no shift)")
    assert q.readout(p)["u8_holds"]


def test_f8_optional_but_complete_and_hashed(tmp_path):
    d, exp = stage(tmp_path, tags=("U8", "D7", "S2", "F8"), falls=dict(FALLS, F8=50))
    p = q.score(d, 0.3, 10, [44, 45], exp, ENVS, STEPS)
    assert "F8" in p and "F8" in q.readout(p)["movement"]
    with pytest.raises(sc.CellInvalid, match="F8"):
        q.score(d, 0.3, 10, [44, 45], {t: exp[t] for t in ("U8", "D7", "S2")}, ENVS, STEPS)
    for f in (d / "F8_cmd10_s45").iterdir():
        f.unlink()
    (d / "F8_cmd10_s45").rmdir()
    with pytest.raises(sc.CellInvalid, match="F8_cmd10_s45"):
        q.score(d, 0.3, 10, [44, 45], exp, ENVS, STEPS)               # one F8 seed alone is not reported


# ---------------------------------------------------------------- cell runner
import go2_d8_launch as L  # noqa: E402
import go2_d8_qualify_cells as R  # noqa: E402


def archive(tmp_path):
    ck = policies(tmp_path, ("D7", "S2", "F8"))
    a = tmp_path / "archive"
    (a / "u8_run").mkdir(parents=True)
    (a / "scored" / "train").mkdir(parents=True)
    (a / "u8_run" / "policy_299.pt").write_bytes(b"u8 policy")
    (a / "scored" / "launch_manifest.json").write_text(json.dumps(dict(inputs=dict(
        d7_policy=dict(path=str(ck["D7"]), sha256=sha256(ck["D7"])), s2_policy=dict(path=str(ck["S2"]), sha256=sha256(ck["S2"]))))))
    (a / "scored" / "train" / "F8.json").write_text(json.dumps(dict(policy=str(ck["F8"]), policy_sha256=sha256(ck["F8"]))))
    files = ["u8_run/policy_299.pt", "scored/launch_manifest.json", "scored/train/F8.json"]
    (a / "MANIFEST.sha256").write_text("".join(f"{sha256(a / r)}  {r}\n" for r in files))
    return a, sha256(a / "MANIFEST.sha256"), dict(U8=sha256(a / "u8_run/policy_299.pt"),
                                                  **{t: sha256(p) for t, p in ck.items()})


def fake_runner(calls):
    def run(cmd, log, gpu):
        calls.append((cmd, gpu, dict(R.os.environ).get("WANDB_MODE")))
        cell = Path(cmd[cmd.index("--out_csv") + 1]).parent
        fr = float(cmd[cmd.index("--friction-scale") + 1])
        Path(log).write_text("[eval_ep] ok\n" if fr == 1.0 else "[friction] verified in the simulator: {}\n")
        (cell / "episodes_summary.json").write_text("{}")
        return 0
    return run


def test_runner_writes_new_cells_with_the_d8_eval_invocation(tmp_path, monkeypatch):
    a, digest, h = archive(tmp_path)
    monkeypatch.setattr(R, "PREFIX", {t: v[:8] for t, v in h.items()})
    calls = []
    out = tmp_path / "d8q"
    cells = R.run_cells(a, digest, out, 0.3, 10, [44, 45], ["U8", "D7", "S2"], runner=fake_runner(calls),
                        gpu_free_mb=lambda: 10 ** 6)
    assert [c.name for c in cells] == [f"{t}_cmd10_s{s}" for t in ("U8", "D7", "S2") for s in (44, 45)]
    assert all(gpu and wandb == "offline" for _, gpu, wandb in calls) and all((c / "eval.log").is_file() for c in cells)
    py = calls[0][0][0]
    assert calls[0][0] == [str(x) for x in L.eval_cmd(py, a / "u8_run/policy_299.pt", 44, 10, 0.3,
                                                       out / "eval/U8_cmd10_s44/episodes.csv", 32, 10000)]
    assert "--num_envs 32 --num_steps 10000 --seed 44 --std .5 --cmd_resample_s 10 --friction-scale 0.3" in " ".join(calls[0][0])
    assert json.loads((out / "policies.json").read_text())["policies"]["U8"]["sha256"] == h["U8"]
    with pytest.raises(R.Refused, match="exists"):                    # never into an existing folder
        R.run_cells(a, digest, out, 0.3, 10, [44, 45], ["U8", "D7", "S2"], runner=fake_runner([]))
    R.run_cells(a, digest, tmp_path / "nominal", 1.0, 10, [44, 45], ["U8", "D7", "S2"], runner=fake_runner(calls),
                gpu_free_mb=lambda: 10 ** 6)


def test_runner_refuses_bad_inputs(tmp_path, monkeypatch):
    a, digest, h = archive(tmp_path)
    monkeypatch.setattr(R, "PREFIX", {t: v[:8] for t, v in h.items()})
    ok = dict(runner=fake_runner([]), gpu_free_mb=lambda: 10 ** 6)
    with pytest.raises(R.Refused, match="64-hex"):
        R.run_cells(a, digest[:8], tmp_path / "o1", 0.3, 10, [44, 45], ["U8", "D7", "S2"], **ok)
    with pytest.raises(R.Refused, match="MANIFEST"):
        R.run_cells(a, "0" * 64, tmp_path / "o2", 0.3, 10, [44, 45], ["U8", "D7", "S2"], **ok)
    with pytest.raises(sc.CellInvalid, match="not held out"):
        R.run_cells(a, digest, tmp_path / "o3", 0.3, 10, [42, 43], ["U8", "D7", "S2"], **ok)
    with pytest.raises(R.Refused, match="required"):
        R.run_cells(a, digest, tmp_path / "o4", 0.3, 10, [44, 45], ["U8", "D7"], **ok)
    monkeypatch.setattr(R, "PREFIX", dict({t: v[:8] for t, v in h.items()}, U8="b2309f04"))
    with pytest.raises(R.Refused, match="prefix"):
        R.run_cells(a, digest, tmp_path / "o5", 0.3, 10, [44, 45], ["U8", "D7", "S2"], **ok)
    monkeypatch.setattr(R, "PREFIX", {t: v[:8] for t, v in h.items()})
    (a / "u8_run" / "policy_299.pt").chmod(0o644)
    (a / "u8_run" / "policy_299.pt").write_bytes(b"other")
    with pytest.raises(R.Refused, match="changed since the archive"):
        R.run_cells(a, digest, tmp_path / "o6", 0.3, 10, [44, 45], ["U8", "D7", "S2"], **ok)
    assert not any((tmp_path / f"o{i}").exists() for i in range(1, 7))


def test_archive_relative_policy_paths_resolve_against_policy_root(tmp_path, monkeypatch):
    """The scored launch recorded D7 / S2 / F8 relative to its main checkout; a worktree must not resolve them itself."""
    a, digest, h = archive(tmp_path)
    monkeypatch.setattr(R, "PREFIX", {t: v[:8] for t, v in h.items()})
    man = json.loads((a / "scored" / "launch_manifest.json").read_text())
    for k in ("d7_policy", "s2_policy"):
        man["inputs"][k]["path"] = str(Path(man["inputs"][k]["path"]).relative_to(tmp_path))
    (a / "scored" / "launch_manifest.json").write_text(json.dumps(man))
    files = ["u8_run/policy_299.pt", "scored/launch_manifest.json", "scored/train/F8.json"]
    (a / "MANIFEST.sha256").write_text("".join(f"{sha256(a / r)}  {r}\n" for r in files))
    digest = sha256(a / "MANIFEST.sha256")
    pol = R.archive_policies(a, digest, policy_root=tmp_path)
    assert pol["D7"][0] == tmp_path / man["inputs"]["d7_policy"]["path"] and pol["D7"][0].is_file()
    assert pol["F8"][0].is_absolute()                                   # absolute records are kept as they are
    ok = dict(runner=fake_runner([]), gpu_free_mb=lambda: 10 ** 6)
    with pytest.raises(R.Refused, match="D7 policy"):                   # resolved against the wrong checkout
        R.run_cells(a, digest, tmp_path / "w", 0.3, 10, [44, 45], ["U8", "D7", "S2"], policy_root=tmp_path / "wt", **ok)
    calls = []
    R.run_cells(a, digest, tmp_path / "r", 0.3, 10, [44, 45], ["U8", "D7", "S2"], policy_root=tmp_path,
                runner=fake_runner(calls), gpu_free_mb=lambda: 10 ** 6)
    d7 = [c for c, _, _ in calls if "D7_cmd10_s44" in " ".join(c)][0]
    assert d7[d7.index("--checkpoint") + 1] == str(tmp_path / man["inputs"]["d7_policy"]["path"])


# ---------------------------------------------------------------- T16 lanes at nominal friction (decision 4 Dec 09:56)
def test_candidates_scored_against_saved_s2_cells(tmp_path):
    """T16 lanes in a new folder, S2 from the saved Stage 2 nominal cells; s2 bars; a failing lane is reported."""
    ck = policies(tmp_path, ("S2", "T16A", "T16B"))
    ref, new = tmp_path / "stage2" / "eval", tmp_path / "t16n" / "eval"
    s2 = sum(cell(ref, "S2", s, 1, ck["S2"], friction=1.0) for s in (44, 45))
    a = sum(cell(new, "T16A", s, 2, ck["T16A"], friction=1.0) for s in (44, 45))
    cell(new, "T16B", 44, 20, ck["T16B"], friction=1.0, speed=0.7)
    cell(new, "T16B", 45, 20, ck["T16B"], friction=1.0, speed=0.7)
    exp = {t: sha256(p) for t, p in ck.items()}
    p = q.score(new, 1.0, 10, [44, 45], exp, ENVS, STEPS, candidates=["T16A", "T16B"], ref_cells=ref)
    assert set(p) == {"T16A", "T16B", "S2"} and p["S2"]["falls"] == s2 and p["T16A"]["falls"] == a
    r = q.readout_candidates(p, ["T16A", "T16B"])
    assert r["bars"]["fall_bar"] == 1.25 * s2 + 3
    assert r["candidates"]["T16A"]["passes"] is (a <= 1.25 * s2 + 3 and r["candidates"]["T16A"]["kept"])
    assert not r["candidates"]["T16B"]["passes"] and "DOES NOT PASS" in r["candidates"]["T16B"]["result"]
    with pytest.raises(sc.CellInvalid, match="S2_cmd10_s44"):           # S2 is read from the reference folder only
        q.score(new, 1.0, 10, [44, 45], exp, ENVS, STEPS, candidates=["T16A", "T16B"])
    with pytest.raises(sc.CellInvalid, match="candidates"):
        q.score(new, 1.0, 10, [44, 45], exp, ENVS, STEPS, candidates=["U8"], ref_cells=ref)
    with pytest.raises(sc.CellInvalid, match="no friction read-back|expected null"):   # x0.30 reference refused
        q.score(new, 0.3, 10, [44, 45], exp, ENVS, STEPS, candidates=["T16A", "T16B"], ref_cells=ref)
    out = tmp_path / "n.json"
    args = ["--cells", str(new), "--ref-cells", str(ref), "--candidates", "T16A", "T16B", "--friction", "1.0",
            "--cmd", "10", "--seeds", "44", "45", "--envs", str(ENVS), "--steps", str(STEPS), "--out", str(out)] + \
        [f"--expect-ckpt={t}={exp[t]}" for t in ("T16A", "T16B", "S2")]
    assert q.main(args) == 0
    txt = out.with_suffix(".txt").read_text()
    assert "T16 nominal-friction check" in txt and "nominal friction (no shift)" in txt and "T16B DOES NOT PASS" in txt
    assert json.loads(out.read_text())["readout"]["candidates"]["T16B"]["passes"] is False


def test_runner_extra_checkpoints_without_archive(tmp_path):
    ck = policies(tmp_path, ("T16A",))
    h = sha256(ck["T16A"])
    calls, ok = [], dict(gpu_free_mb=lambda: 10 ** 6)
    cells = R.run_cells(None, None, tmp_path / "n", 1.0, 10, [44, 45], [], runner=fake_runner(calls),
                        extra=dict(T16A=(ck["T16A"], h)), **ok)
    assert [c.name for c in cells] == ["T16A_cmd10_s44", "T16A_cmd10_s45"]
    assert calls[0][0][calls[0][0].index("--checkpoint") + 1] == str(ck["T16A"])
    assert "--friction-scale 1.0" in " ".join(calls[0][0])
    rec = json.loads((tmp_path / "n" / "policies.json").read_text())
    assert rec["archive"] is None and rec["policies"]["T16A"]["sha256"] == h
    with pytest.raises(R.Refused, match="64-hex"):
        R.run_cells(None, None, tmp_path / "e1", 1.0, 10, [44, 45], [], extra=dict(T16A=(ck["T16A"], h[:12])), **ok)
    with pytest.raises(R.Refused, match="sha256 !="):
        R.run_cells(None, None, tmp_path / "e2", 1.0, 10, [44, 45], [], extra=dict(T16A=(ck["T16A"], "0" * 64)), **ok)
    with pytest.raises(R.Refused, match="archive tag"):
        R.run_cells(None, None, tmp_path / "e3", 1.0, 10, [44, 45], [], extra=dict(U8=(ck["T16A"], h)), **ok)
    with pytest.raises(R.Refused, match="nothing to evaluate"):
        R.run_cells(None, None, tmp_path / "e4", 1.0, 10, [44, 45], [], **ok)
    with pytest.raises(sc.CellInvalid, match="not held out"):
        R.run_cells(None, None, tmp_path / "e5", 1.0, 10, [42, 43], [], extra=dict(T16A=(ck["T16A"], h)), **ok)
    assert not any((tmp_path / f"e{i}").exists() for i in range(1, 6))
    assert R.main(["--out", str(tmp_path / "m"), "--friction", "1.0", "--cmd", "10", "--seeds", "44", "45"]) == 2
