"""Model 3a (23 Dec 2026): the spread fall label, the unchanged default, drawn stops, and the launcher's arm (CPU, made-up data)."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch

from test_go2_stop_retrain import MB, _option1_inputs, restore_go2_class, st  # noqa: F401  (sets sys.path)
from test_go2_t25_fit_pair import write_segments
import go2_drawn_stops as ds
import test_go2_step_c_trainer as tc
from test_go2_step_c_trainer import pool  # noqa: F401

OLD, N = "e69441f", 64
FITS = MB / "step_c_fits.sh"


def test_label_of_each_row(tmp_path, monkeypatch):
    """Through training_set: long fall, short fall, time-out, recovery, long fall again; row 0 is never a target."""
    write_segments(tmp_path / "s", [(200, "fall"), (20, "fall"), (150, "walk"), (150, "rec@100"), (65, "fall"), (64, "fall")])
    monkeypatch.setattr(st, "features", lambda sd, S, A, device: torch.zeros(len(S) - 1, 1))
    norm = dict(state_mean=np.zeros(45), state_std=np.ones(45), action_mean=np.zeros(12), action_std=np.ones(12))
    Y = st.training_set(None, tmp_path / "s", norm, "cpu", N)[1]
    a, b, c, d, e, f = torch.split(Y, [199, 19, 149, 149, 64, 63])
    assert (a[:-64] == 0).all() and (a[-64:] == 1 / 64).all() and a.sum() == 1
    assert (b == 1 / 64).all() and (c == 0).all() and (d == 0).all()          # a short fall gives less than 1 in total
    assert (e == 1 / 64).all() and (f == 1 / 64).all()
    old = st.training_set(None, tmp_path / "s", norm, "cpu")[1]
    assert old.sum() == 4 and set(old.tolist()) == {0.0, 1.0}
    with pytest.raises(ValueError, match="not one episode"):
        st.spread_label(np.array([0, 1, 0, 0, 1.0]), N)


def test_default_equals_the_old_script(tmp_path, monkeypatch):
    show = subprocess.run(["git", "-C", str(MB), "show", f"{OLD}:./analysis/go2_stop_retrain.py"], capture_output=True, text=True)
    if show.returncode:
        pytest.skip(f"commit {OLD} is not in this repository")
    (tmp_path / "old_retrain.py").write_text(show.stdout)
    spec = importlib.util.spec_from_file_location("old_retrain", tmp_path / "old_retrain.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    args, recs, states = _option1_inputs(tmp_path), [], []
    for name, mod in (("old", old), ("new", st)):
        monkeypatch.setattr(mod, "FALSE_STOP_MAX", 1.0)
        recs.append(mod.run(*args, tmp_path / name, steps=20, weights=(1.0, 100.0)))
        states.append(torch.load(recs[-1]["model"], weights_only=False))
    a, b = (s["system_dynamics_state_dict"] for s in states)
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a) and states[0]["provenance"] == states[1]["provenance"]
    same = set(recs[0]) - {"wall_s", "analysis_sha256", "model", "model_sha256"}
    assert set(recs[0]) == set(recs[1]) and all(recs[0][k] == recs[1][k] for k in same)


def test_spread_retrain_changes_only_stop_layers_and_prints_both_ways(tmp_path, monkeypatch, capsys):
    wm, norm, seg, cal = _option1_inputs(tmp_path)
    monkeypatch.setattr(st, "FALSE_STOP_MAX", 1.0)
    one = st.run(wm, norm, seg, cal, tmp_path / "one", steps=20, weights=(1.0,))
    rec = st.run(wm, norm, seg, cal, tmp_path / "3a", steps=20, lookahead=N)
    assert [c["w"] for c in rec["candidates"]] == [1.0] and rec["label_lookahead"] == N
    assert rec["training_positive_rows"] > one["training_positive_rows"]
    s0, s1, s2 = (torch.load(p, weights_only=False)["system_dynamics_state_dict"] for p in (wm, one["model"], rec["model"]))
    changed = {k for k in s0 if not torch.equal(s0[k], s2[k])}
    assert changed and all("termination_layers" in k for k in changed)
    assert any(not torch.equal(s1[k], s2[k]) for k in changed)                 # the label has an effect here
    capsys.readouterr()
    assert ds.main(["--wm", one["model"], rec["model"], "--norm", str(norm), "--recording", str(cal)]) == 0
    text = capsys.readouterr().out
    assert text.count("above 50 %") == 2 and text.count("  drawn  ") == 2 and text.count("weight removed") == 2
    assert "spread over 1 row(s)" in text and "spread over 64 row(s)" in text


def test_loss_learns_the_spread_rate():
    """w = 1 learns the target itself; w = 30 learns 30 times the odds, and unweight takes it out again."""
    layers = torch.nn.Sequential(torch.nn.Linear(1, 1))
    F, Y = torch.ones(1000, 1), torch.full((1000,), 1 / 64)
    p = {w: float(torch.sigmoid(st.train(layers, F, Y, w, seed=0, steps=1500, batch=8, lr=0.02)(F[:1]))) for w in (1.0, 30.0)}
    assert p[1.0] == pytest.approx(1 / 64, rel=0.05)
    assert p[30.0] > 0.3 and ds.unweight(p[30.0], 30.0) == pytest.approx(1 / 64, rel=0.05)


def test_drawn_stops():
    P = np.full((4000, 64), 1 / 64)
    a = ds.drawn(P)
    assert np.array_equal(a, ds.drawn(P)) and not np.array_equal(a, ds.drawn(P, 1))
    assert a.any(-1).mean() == pytest.approx(1 - (1 - 1 / 64) ** 64, abs=0.03) and a.sum(-1).mean() == pytest.approx(1, abs=0.05)
    assert ds.drawn(np.ones(5)).all() and not ds.drawn(np.array([0, np.nan])).any()
    fall = np.concatenate([np.zeros((5, 40)), np.full((5, 64), 1 / 64)], 1)
    r = ds.count([("fall", fall)] * 400 + [("time_out", np.zeros((5, 300)))] * 10)
    assert r["above 50 %"]["last_64"] == 0 and r["drawn"]["last_64"] == pytest.approx(0.635, abs=0.04)
    assert r["drawn"]["stops_per_fall"] == pytest.approx(1) and r["drawn"]["earlier"] == r["drawn"]["false_stop"] == 0
    assert r["drawn"] == r["drawn, weight removed"]                            # w = 1
    sure = ds.count([("fall", np.concatenate([np.zeros((5, 100)), np.ones((5, 1))], 1)), ("time_out", np.zeros((5, 9)))], 30.0)
    assert all(v["last_11"] == 1 and v["false_stop"] == 0 for v in sure.values())


def test_sealed_path_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="refused"):
        ds.main(["--wm", str(tmp_path / "m.pt"), "--norm", str(tmp_path / "n.npz"), "--recording", str(tmp_path / "t15_rec.npz")])


def _bash(body, here=MB, **env):
    """The launcher's own functions (the text between its input checks and its modes), without its input checks."""
    text = FITS.read_text()
    funcs = text[text.index("\nrun() {"):text.index('\nif [ "$MODE" = check ]')]
    arm = text[text.index("\narm() {"):text.index('\n[ "$(arm closed)"')]
    return subprocess.run(["bash", "-c", f"set -euo pipefail\n{arm}\n{funcs}\n{body}"], capture_output=True, text=True,
                          env=dict(os.environ, HERE=str(here), **env))


def test_launcher_arm(tmp_path):
    opts = lambda a: subprocess.run(["bash", str(FITS), "options", a], capture_output=True, text=True, check=True).stdout
    assert opts("3a") == opts("closed") and "ARMS=${ARMS:-today mixed closed 3w}" in FITS.read_text()
    old = subprocess.run(["git", "-C", str(MB), "show", "48c7dee:./step_c_fits.sh"], capture_output=True, text=True, check=True).stdout
    (tmp_path / "old.sh").write_text(old)
    for a in ("today", "mixed", "closed", "3w", "4", "5", "today_eq", "startup24"):
        assert subprocess.run(["bash", str(tmp_path / "old.sh"), "options", a], capture_output=True, text=True).stdout == opts(a)


def test_launcher_copies_closed_and_the_table_checks_it(pool, tmp_path):
    """run() and table() of the launcher itself, on two real tiny fits."""
    out = tmp_path / "out"
    for arm in ("mixed", "closed"):
        (out / f"{arm}_s7").mkdir(parents=True)
        tc.fit(pool, out / f"{arm}_s7", tc.options(arm))
        (out / f"{arm}_s7" / "fit.log").write_text("log")
    (out / "3a_s7").mkdir()
    env = dict(PY=tc.sys.executable, POOL=str(pool), R1=str(tmp_path / "none"), NORM="x", CAL="x")
    r = _bash(f'pool_of() {{ echo "$POOL"; }}\nrun 3a 7 "{out}/3a_s7"\ntable "{out}"', **env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "3 arm(s) matched" in r.stdout and (out / "3a_s7/wm.pt").read_bytes() == (out / "closed_s7/wm.pt").read_bytes()
    (out / "3a_s8").mkdir()
    r = _bash(f'run 3a 8 "{out}/3a_s8"', **env)
    assert r.returncode == 1 and "needs the finished fit of closed with seed 8" in r.stdout
    (out / "3a_s8").rmdir()
    for arm, n in (("3a", 64), ("closed", 1), ("closed", 64)):                 # the last one is wrong
        (out / f"{arm}_s7/stop").mkdir(exist_ok=True)
        (out / f"{arm}_s7/stop/option1.json").write_text(json.dumps({} if n == 1 else dict(label_lookahead=n)))
        r = _bash(f'table "{out}"', **env)
        assert (r.returncode == 0) == ((arm, n) != ("closed", 64)), r.stdout + r.stderr
    (out / "closed_s7/stop/option1.json").write_text("{}")
    p = json.loads((out / "3a_s7/wm.pt.pilot.json").read_text())
    (out / "3a_s7/wm.pt.pilot.json").write_text(json.dumps(dict(p, draws_sha256="other")))
    r = _bash(f'table "{out}"', **env)
    assert r.returncode == 1 and "3a does not hold the fit of closed" in r.stderr


def test_launcher_stop_step(tmp_path):
    """stop_layers() of the launcher for closed and 3a: calibration, reload check, both counts."""
    wm, norm, seg, cal = _option1_inputs(tmp_path)
    here = tmp_path / "code"                                                   # the same scripts, with 20 steps instead of 2000
    (here / "analysis").mkdir(parents=True)
    for f in (*MB.glob("*.py"), *MB.glob("analysis/*.py")):
        shutil.copy(f, here / f.relative_to(MB))
    shutil.copytree(MB / "envs", here / "envs")
    shutil.copytree(MB / "configs", here / "configs")
    code = (here / "analysis/go2_stop_retrain.py").read_text()
    assert "STEPS, BATCH, LR, LAST = 2000," in code
    (here / "analysis/go2_stop_retrain.py").write_text(code.replace("LAST = 2000,", "LAST = 20,"))
    r = []
    for arm in ("closed", "3a"):
        d = tmp_path / arm
        d.mkdir()
        (d / "wm.pt").write_bytes(Path(wm).read_bytes())
        r.append(_bash(f'pool_of() {{ echo "$POOL"; }}\nstop_layers {arm} "{d}" || {{ cat "{d}/stop.log"; exit 1; }}', here=here, PY=tc.sys.executable,
                       POOL=str(Path(seg).parent), NORM=str(norm), CAL=str(cal), DEVICE="cpu"))
    assert r[1].returncode == 0, r[1].stdout + r[1].stderr
    assert "RELOAD OK" in r[1].stdout and "spread over 64 row(s)" in r[1].stdout and "above 50 %" in r[1].stdout
    assert json.loads((tmp_path / "3a/stop/option1.json").read_text())["label_lookahead"] == 64
    if r[0].returncode == 0:                                                   # made-up falls: closed may find no weight
        assert "spread over 1 row(s)" in r[0].stdout
    assert "label_lookahead" not in json.loads((tmp_path / "closed/stop/option1.json").read_text())
