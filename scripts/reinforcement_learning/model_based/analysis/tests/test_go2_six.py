"""go2_six.py on made-up records (CPU): who the walkers are, the check of a short recording, the recipe of a sister, the plan of a pair, the reading with the guard against the sister before practice."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]
import go2_six as g  # noqa: E402


def t20(ws, **change):
    root = ws / "wt/t20"
    (root / g.T20 / "train").mkdir(parents=True)
    for tag, w in g.SISTERS.items():
        torch.save(dict(tag=tag, iter=4598, optimizer_state_dict=dict(state={} if change.get("none") == tag else {0: dict(step=torch.tensor(90.))}, param_groups=[dict(lr=1e-3)])), root / f"{tag}.pt")
        (root / g.T20 / "train" / f"{tag}.json").write_text(json.dumps(dict(w, run=str(w["run"]), policy=f"{tag}.pt", policy_sha256="0" * 64 if change.get("other") == tag else g.sha(root / f"{tag}.pt"))))
    return g.main(["walkers", "--ws", str(ws), "--out", str(ws / "out")])


def test_walkers(tmp_path):
    assert t20(tmp_path) == 0
    assert (tmp_path / "out/minutes.txt").read_text().splitlines()[3].split()[:2] == ["OFF2001", "7734"]
    (tmp_path / "wt/again").symlink_to(tmp_path / "wt/t20")                             # the same files through a second worktree
    assert g.main(["walkers", "--ws", str(tmp_path), "--out", str(tmp_path / "out")]) == 0


@pytest.mark.parametrize("change", [dict(none="ON2002"), dict(other="OFF2003")])
def test_a_sister_without_optimizer_or_with_another_file_stops(tmp_path, change):
    assert t20(tmp_path, **change) == 1


def minute(tmp, monkeypatch, **change):
    out = tmp / "out"
    d = out / "minutes/ON2001"
    d.mkdir(parents=True)
    (tmp / "w.pt").write_text("w")
    h = g.sha(tmp / "w.pt")
    (out / "walkers.json").write_text(json.dumps(dict(ON2001=dict(policy=str(tmp / "w.pt"), sha256=h))))
    meta = dict(git_commit=g.COLLECTOR + "a", checkpoint_sha256=h, friction_shift=dict(factor=.3, verified=True))
    fell = np.zeros((40, 3), bool)
    fell[20, 0] = True
    np.savez(d / "trace.npz", metadata=json.dumps(meta), terminated=fell, time_out=np.zeros_like(fell))
    head = dict(seed=7731, num_envs=16, num_steps=2000, arm="random", policy_sha256=h, condition=dict(friction_scale=.3, side_load=None), plan=dict(schedule=dict(commands="hard", times=g.TIMES)), code_sha256=g.CHOOSER + "b") | change
    monkeypatch.setattr(g.L, "read_log", lambda p: (head, dict(trace_sha256=g.sha(d / "trace.npz")), dict(age=np.array([100, 300])), None))
    monkeypatch.setattr(g.D.P, "read", lambda p: [("a", "fall"), ("b", "recovery"), ("c", "recovery"), ("d", "calm")])
    monkeypatch.setattr(g.D, "kind", lambda r: r)
    return g.main(["minute", "--out", str(out), "--name", "ON2001"]), d


def test_her_minutes(tmp_path, monkeypatch):
    code, d = minute(tmp_path, monkeypatch)
    x = json.loads((d / "summary.json").read_text())
    assert code == 0 and (x["falls"], x["usable_falls"], x["near_falls"], x["calm"]) == (1, 1, 2, 1) and x["robot_minutes"] == pytest.approx(10.67, abs=.01)


@pytest.mark.parametrize("change", [dict(seed=7732), dict(arm="spread"), dict(code_sha256="cb217744cb41"), dict(num_envs=256), dict(policy_sha256="x"), dict(plan=dict(schedule=dict(commands="gentle", times=g.TIMES))), dict(condition=dict(friction_scale=1., side_load=None))])
def test_other_minutes_do_not_count(tmp_path, monkeypatch, change):
    code, d = minute(tmp_path, monkeypatch, **change)
    assert code == 1 and not (d / "summary.json").exists()


@pytest.mark.parametrize("kinds, arm", [("fall recovery calm", "fd"), ("recovery calm", "fr"), ("calm", "fo"), ("fall calm", None)])
def test_recipe(tmp_path, capsys, kinds, arm):
    d = tmp_path / "pools/s8552"
    d.mkdir(parents=True)
    (d / "first_day.json").write_text(json.dumps(dict(episodes={f"e{i}": k for i, k in enumerate(kinds.split())})))
    code, out = g.main(["arm", "--out", str(tmp_path), "--pair", "2"]), capsys.readouterr().out
    assert (code, out.strip()) == (0, arm) if arm else code == 1 and "advisor decides" in out


def ready(tmp, monkeypatch, k=1):
    """everything before the training of pair k"""
    monkeypatch.setattr(g.LA, "inputs", lambda *a: None)
    p2, tag = tmp / "p2", g.PAIR[k]["tag"]
    t16, out = p2 / "t16_1203/prepare/data", tmp / "out"
    for d in (t16, p2 / "t16_horizon_1205_1533/h24", out / f"pools/s{8550 + k}", out / f"fits/fd_s{8550 + k}/stop"):
        d.mkdir(parents=True)
    (t16 / "manifest.json").write_text(json.dumps(dict(startup_reset_share=g.gp.SHARE)))
    (p2 / "t16_horizon_1205_1533/h24/wm.pt").write_text("h24")
    (out / f"pools/s{8550 + k}/first_day.json").write_text(json.dumps(dict(episodes=dict(a="fall", b="recovery"))))
    s = out / f"fits/fd_s{8550 + k}/stop"
    (s / "wm_stop.pt").write_text("own")
    (s / "reload_ok").touch()
    (s / "option1.json").write_text(json.dumps(dict(model_sha256=g.sha(s / "wm_stop.pt"))))
    (tmp / "w.pt").write_text("w")
    (out / "walkers.json").write_text(json.dumps({tag: dict(policy=str(tmp / "w.pt"), sha256=g.sha(tmp / "w.pt"))}))
    return out, ["--out", str(out), "--pair", str(k)], ["--t16-data", str(t16), "--start-data", "x", "--asset", "x", "--pose-ref", "x"]


def train(out, k, **odd):
    for t in json.loads((out / f"p{k}/list.json").read_text())["trainings"]:
        d = out / f"p{k}/x_{t['run']}"
        d.mkdir()
        (d / "p.pt").write_text(t["name"])
        (d / "run_args.json").write_text(json.dumps(dict(run_num=t["run"], seed=t["ppo_seed"], git=dict(dirty=False, commit="c"), world_model_checkpoint=dict(sha256=t["model_sha256"]), **(odd if t["arm"] == "own" else {}))))
        (out / f"p{k}/trained").mkdir(exist_ok=True)
        (out / f"p{k}/trained/{t['name']}.json").write_text(json.dumps(dict(t, policy=str(d / "p.pt"), policy_sha256=g.sha(d / "p.pt"), run_dir=str(d))))


def test_a_pair(tmp_path, monkeypatch, capsys):
    out, base, more = ready(tmp_path, monkeypatch, 2)
    assert g.main(["plan", *base, *more]) == g.main(["plan", *base, *more]) == 0
    capsys.readouterr()
    assert g.main(["jobs", *base]) == 0
    rows = [x.split() for x in capsys.readouterr().out.splitlines()]
    assert [r[:3] for r in rows] == [["own_ON2002", "85322", "8532"], ["h24_ON2002", "85321", "8532"]] and {r[4] for r in rows} == {str(tmp_path / "w.pt")} and rows[0][3].endswith("fd_s8552/stop/wm_stop.pt")
    train(out, 2)
    assert g.main(["same", *base]) == 0 and g.main(["tests", *base]) == 0
    r = json.loads((out / "p2/tests/list.json").read_text())["recordings"]
    assert len(r) == 12 and {x["seed"] for x in r} == {8541, 8542, 8543, 8544} and {x["group"] for x in r} == {"before", "h24", "own"} and {x["kind"] for x in r} == {"hard"}


def test_trainings_that_also_differ_elsewhere(tmp_path, monkeypatch, capsys):
    out, base, more = ready(tmp_path, monkeypatch)
    g.main(["plan", *base, *more])
    train(out, 1, penalty=0)
    assert g.main(["same", *base]) == 1 and "penalty" in capsys.readouterr().out


def reading(tmp, falls, slow=(), gone=False):
    """falls {group: [six walkers, x0.30]}; 20 falls in both recordings together on the normal floor"""
    for k, p in g.PAIR.items():
        d = tmp / "minutes" / p["tag"]
        d.mkdir(parents=True)
        (d / "trace.npz").write_text("m")
        (d / "summary.json").write_text(json.dumps(dict(tag=p["tag"], falls=12, usable_falls=11, near_falls=25, trace_sha256=g.sha(d / "trace.npz"))))
        rec = []
        for a in ("before", "h24", "own"):
            n = f"{a}_{p['tag']}"
            for kind, floor, s in g.PLAN:
                r = dict(name=f"{n}_{kind}_{floor}_s{s}", walker=n, group=a, pair=k, kind=kind, floor=floor, seed=s)
                rec.append(r)
                f = tmp / f"p{k}/tests" / r["name"]
                f.mkdir(parents=True)
                n_f = falls[a][k - 1] if floor == g.E.SLIP else 10
                (f / "summary.json").write_text(json.dumps(dict(r, falls=n_f, seconds=10240., tracking=.7, speed_ratio=.5 if n in slow and floor == g.E.NORMAL else .8, speed_error=.3, changes=800, fall_within_1500ms=.1)))
        (tmp / f"p{k}/tests/list.json").write_text(json.dumps(dict(recordings=rec)))
        (tmp / f"p{k}/list.json").write_text(json.dumps(dict(trainings=[dict(arm="own", recipe="fd")])))
    if gone:
        (tmp / "p6/tests" / rec[-1]["name"] / "summary.json").unlink()
    code = g.main(["read", "--out", str(tmp)])
    return (code, "") if code else (json.loads((tmp / "six.json").read_text())["readings"], (tmp / "six.txt").read_text())


def test_safer(tmp_path):
    R, t = reading(tmp_path, dict(before=[90] * 6, h24=[40] * 6, own=[10, 10, 10, 10, 10, 45]))
    assert R["own_h24"]["result"] == "safer" and R["sentence"].endswith("compared with practice in the model without them, and fewer in 5 of 6.") and "ON2001 | 12 | 11 | 25 | fd | 180, 80, 20 | 20, 20, 20" in t


def test_two_pairs_lost_to_the_guard(tmp_path):
    R, t = reading(tmp_path, dict(before=[90] * 6, h24=[40] * 6, own=[10] * 6), slow=("own_ON2001", "h24_OFF2002"))
    assert R["own_h24"]["result"] == "not decided" and "sentence" not in R and t.count("GUARD MISSED") == 2 and "before practice" in t


def test_one_pair_lost(tmp_path):
    R, _ = reading(tmp_path, dict(before=[90] * 6, h24=[40] * 6, own=[10] * 6), slow=("own_ON2001",))
    assert R["own_h24"]["result"] == "safer" and "five of six start walkers" in R["sentence"] and "fewer in 5 of 5" in R["sentence"]


@pytest.mark.parametrize("own, word", [([21] * 6, "not shown"), ([10, 10, 10, 10, 41, 41], "not shown"), ([100] * 6, "less safe")])
def test_other_words(tmp_path, own, word):
    assert reading(tmp_path, dict(before=[90] * 6, h24=[40] * 6, own=own))[0]["own_h24"]["result"] == word


def test_nothing_is_read_before_all_are_there(tmp_path):
    assert reading(tmp_path, dict(before=[90] * 6, h24=[40] * 6, own=[10] * 6), gone=True)[0] == 1 and not (tmp_path / "six.json").exists()
