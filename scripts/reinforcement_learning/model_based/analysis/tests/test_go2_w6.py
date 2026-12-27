"""W6 on small invented data (CPU): who gives how many falls, the two pools, what must stop them, the draws, the fit script, the jobs and the reading."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from test_go2_own_data_pool import P, SHA, night, recording  # noqa: F401
from test_go2_step_c_trainer import MB, pool  # noqa: F401
import go2_w6 as w6  # noqa: E402

NEW = {"START": SHA["START"], **{w: f"{i + 1}" * 64 for i, w in enumerate(w6.COUSINS)}}


def rec(path, walker, seed, falls):
    SHA[walker] = NEW[walker]
    recording(path / "trace.npz", walker, seed, falls=falls)


@pytest.fixture(scope="module")
def made(night, tmp_path_factory):  # noqa: F811
    d, was = tmp_path_factory.mktemp("w6"), P.OLD_FILES
    P.OLD_FILES = 4
    for k, s in enumerate(w6.START_SEEDS):
        rec(d / f"start/START_r{k + 1}", "START", s, .08)
    listed = {}
    for w, seeds in w6.COUSINS.items():
        for k, s in enumerate(seeds):
            tag = f"{w}_r{k + 1}"
            rec(d / "cousins" / tag, w, s, {"ON8202": .01}.get(w, .06))
            (d / "cousins" / tag / "summary.json").write_text(json.dumps(dict(trace_sha256=P.sha256(d / "cousins" / tag / "trace.npz"))))
            listed[tag] = dict(checkpoint_sha256=NEW[w])
    (d / "cousins/list.json").write_text(json.dumps(dict(use="training: x", walkers=listed)))
    (d / "sisters.json").write_text(json.dumps(dict(walkers={f"S{k}_r{r}": dict(walker=f"S{k}", checkpoint_sha256=f"{k}a" * 32) for k in range(6) for r in (1, 2)})))
    assert make(d, night, d / "pools") == 0
    yield d
    P.OLD_FILES = was


def make(d, night, out, sisters="sisters.json"):  # noqa: F811
    return w6.main(["make", "--start", str(d / "start"), "--cousins", str(d / "cousins"), "--sisters", str(d / sisters), "--old", str(night / "old"), "--out", str(out)])


def test_share_of_the_falls():
    assert w6.share_out(dict(START=77, ON8201=20, ON8202=5, OFF8203=17)) == (dict(START=35, ON8201=20, ON8202=5, OFF8203=17), 77)
    assert w6.share_out(dict(START=40, ON8201=27, ON8202=7, OFF8203=23)) == (dict(START=11, ON8201=11, ON8202=7, OFF8203=11), 40)
    with pytest.raises(ValueError, match="20 needed"):
        w6.share_out(dict(START=15, ON8201=27, ON8202=7, OFF8203=23))


def test_pools(made, capsys):
    assert w6.main(["check", "--out", str(made / "pools")]) == 0 and "W6 POOLS OK" in capsys.readouterr().out
    a, b = (json.loads((made / "pools" / arm / "new.json").read_text()) for arm in w6.ARMS)
    fell = {f.stem for f in (made / "pools/parts").glob("*.csv") if np.loadtxt(f, delimiter=",")[-1, -1] > .5}
    fa, fb = set(a["tilted"]) & fell, set(b["tilted"]) & fell
    assert a["calm"] == b["calm"] and set(a["tilted"]) - fa == set(b["tilted"]) - fb and len(fa) == len(fb) >= 20
    assert all(n.startswith("START") for n in [*a["calm"], *a["tilted"], *(set(b["tilted"]) - fb)])
    assert {n for n in fb if n.startswith("START")} < fa and {n.split("s8")[0] for n in fb} == {"START", *w6.COUSINS}
    m = json.loads((made / "pools/w6b/manifest.json").read_text())
    assert "o1" not in m["sources"] and "o1_env0" not in json.loads((made / "pools/w6b/startup.json").read_text())["segments"]


def test_what_must_stop_it(made, night, tmp_path, capsys):  # noqa: F811
    x = json.loads((made / "sisters.json").read_text())
    x["walkers"]["S0_r1"]["checkpoint_sha256"] = x["walkers"]["S0_r2"]["checkpoint_sha256"] = NEW["ON8201"]
    (made / "bad.json").write_text(json.dumps(x))
    assert make(made, night, tmp_path / "p", "bad.json") == 1 and "a sister is in the training list" in capsys.readouterr().out

    def broken(change, rehash=True):
        d = tmp_path / change.__name__
        shutil.copytree(made / "pools", d, symlinks=True)
        change(d)
        if rehash:
            p = json.loads((d / "family.json").read_text())
            (d / "family.json").write_text(json.dumps(dict(p, files=w6.digests(d))))
        assert w6.main(["check", "--out", str(d)]) == 1
        return capsys.readouterr().out

    def changed(d):
        (d / "w6a/new.json").write_bytes((d / "w6b/new.json").read_bytes())

    def swapped(d):
        changed(d)

    def fewer(d):
        n = json.loads((d / "w6b/new.json").read_text())
        (d / "w6b/new.json").write_text(json.dumps(dict(n, tilted=n["tilted"][:-1])))
    assert "a file of the pools changed" in broken(changed, False)
    assert "falls:" in broken(swapped) and "w6b: other files than planned" in broken(fewer)


def test_draws(made, pool, tmp_path, capsys, monkeypatch):  # noqa: F811
    import go2_family_draws as fd
    monkeypatch.setattr(fd, "LIMIT", 0.5)
    real = fd.draw
    monkeypatch.setattr(fd, "draw", lambda *a: real(*a[:-1], 20))
    fam = fd.fam
    assert w6.main(["draws", "--family", str(made / "pools"), "--seed", "7621", "--h24", str(pool / "init.pt"), "--norm", str(pool / "norm.npz"), "--arms", "w6a w6b", "--out", str(tmp_path / "d")]) == 0
    fd.fam = fam
    s = json.loads((tmp_path / "d/shares.json").read_text())
    assert s["ok"] and s["arms"] == "w6a w6b" and s["family_sha256"] == P.sha256(made / "pools/family.json"), capsys.readouterr().out


@pytest.mark.parametrize("d, said", [((.10, .15, .30), "carry over to a new one"), ((.09, .30, .30), "not decided"), ((.04, .05, .05), "they do not carry over"),
                                     ((.05, .05, .05), "not decided"), ((-.1, .0, .1), "they do not carry over")])
def test_reading(d, said):
    v = lambda x: np.full(5, x)
    kept = dict(w6a={s: dict(A=v(.5), B=v(.3), C=v(.0)) for s in w6.SEEDS}, w6b={s: dict(A=v(.5 + x), B=v(.3 + x), C=v(1.)) for s, x in zip(w6.SEEDS, d)})
    T, diff = w6.reading(kept, dict(A=10, B=30, C=9))                       # C has too few falls: it must not count
    assert T[-1].endswith(said) and "2 sisters" in T[0] and [round(x[0], 3) for x in diff.values()] == list(d)
    del kept["w6b"][w6.SEEDS[2]]
    assert w6.reading(kept, dict(A=10, B=30, C=9))[0][-1].startswith("NO READING YET")


def test_fit_script_knows_the_arms():
    opts = lambda x: subprocess.run(["bash", str(MB / "step_c_fits.sh"), "options", x], env=dict(os.environ, NEW="x"), capture_output=True, text=True, check=True).stdout
    assert opts("w6a") == opts("w6b") == opts("e5")


# ----------------------------------------------------------------------------- the jobs, with stand-ins for every program

SHIM = r'''#!%s
import json, os, sys
from pathlib import Path
a, D = sys.argv[1:], Path(os.environ["STAND"])
if a[0] == "-c":
    print("mbrl=" + str(Path(os.environ["CODE"]) / "source/mbrl/mbrl/__init__.py")); sys.exit()
with open(D / "calls", "a") as f:
    f.write(json.dumps([os.environ.get("CUDA_VISIBLE_DEVICES"), Path(a[0]).name, *a[1:]]) + "\n")
o = Path(a[a.index("--out") + 1])
if (D / "break").exists(): sys.exit(1)
if "go2_branch_record" in a[0]:
    o.mkdir(); (o / "result.json").write_text('{"complete": true}')
elif a[1] == "list":
    o.mkdir(exist_ok=True); (o / "jobs.txt").write_text("".join(f"START_r{k} {8230 + k} {a[a.index('--policy') + 1]}\n" for k in (1, 2)))
elif a[1] == "make":
    o.mkdir(); (o / "family.json").write_text("{}")
elif a[1] == "draws":
    o.mkdir(); (o / "shares.json").write_text('{"ok": true}')
elif a[1] == "read":
    o.mkdir(); (o / "w6.txt").write_text("READING\n")
'''
FIT = '''echo "$ARMS $SEEDS $LOCK|$OTHER|$OWN|$BASE|$APPROVED|$1" >> $STAND/fits; d=$OUT/${ARMS}_s$SEEDS; [ ! -e $d ] || [ -f $d/wm.pt.pilot.json ] || exit 1; [ ! -e $d/stop ] || exit 1
mkdir -p $d; echo x > $d/wm.pt.pilot.json; [ ! -e $STAND/cut ] || exit 1; mkdir $d/stop; touch $d/stop/reload_ok $d/stop/wm_stop.pt\n'''


@pytest.fixture
def jobs(tmp_path):
    ws, code = tmp_path / "ws", tmp_path / "ws/wt/w6"
    mb = code / "scripts/reinforcement_learning/model_based"
    mb.mkdir(parents=True)
    shutil.copy(MB / "go2_w6_jobs.sh", mb)
    (mb / "step_c_fits.sh").write_text(FIT)
    rsl = ws / "Uncertainty-Aware-Robotic-World-Model-Go2/upstream/rsl_rl_rwm"
    rsl.mkdir(parents=True)
    git = lambda d, *a: subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()
    (rsl / "x").write_text("x")
    git(rsl, "init", "-q"), git(rsl, "add", "-A"), git(rsl, "commit", "-qm", "x")
    f = mb / "go2_w6_jobs.sh"
    f.write_text(f.read_text().replace("6b4eaf6ed352", git(rsl, "rev-parse", "--short=12", "HEAD")))
    (code / ".gitignore").write_text("logs/\n")
    git(code, "init", "-q"), git(code, "add", "-A"), git(code, "commit", "-qm", "x")
    policy = ws / "wt/t16h/logs/offline/go2_flat/2026-12-05_21-09-17_5011/policy_4298.pt"
    policy.parent.mkdir(parents=True)
    policy.write_text("x")
    for n in ("sisters_rec_1", "sisters_rec_2"):
        (ws / "wt/sisters2/logs/p2" / n).mkdir(parents=True)
    (ws / "wt/sisters2/logs/p2/sisters_rec_2/list.json").write_text("{}")               # the first start was refused: a folder without a list
    py = tmp_path / "python"
    py.write_text(SHIM % sys.executable)
    py.chmod(0o755)

    def run(*a, **k):
        env = {**os.environ, "WS": str(ws), "PY": str(py), "STAND": str(tmp_path), "CODE": str(code), "QUEUE_JOB": "x", "WAIT37": "0.2", **k}
        r = subprocess.run(["bash", str(f), *a], env=env, capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr
    run.d, run.out, run.ws = tmp_path, code / "logs/p2", ws
    run.calls = lambda: [json.loads(x) for x in (tmp_path / "calls").read_text().splitlines()]
    return run


def test_jobs_in_order_and_again(jobs):
    assert jobs("read", QUEUE_JOB="")[0] == 2 and jobs("fit", "w6a", "7601")[0] == 2 and jobs("fit", "", "")[0] == 2 and jobs("fit", "w6a", "7621")[0] == 1
    assert jobs("start_rec")[0] == 0 and jobs("start_rec")[0] == 0
    r = [c for c in jobs.calls() if c[1] == "go2_branch_record.py"]
    assert len(r) == 2 and r[0][0] == "0" and [c[c.index("--seed") + 1] for c in r] == ["8231", "8232"] and "level" in r[0]
    assert jobs("pools")[0] == 0 and jobs("pools")[0] == 0
    c = [c for c in jobs.calls() if c[1] == "go2_w6.py" and c[2] in ("make", "draws")]
    assert [x[2] for x in c] == ["make", "draws", "draws", "draws"] and all(x[0] == "" for x in c) and c[0][c[0].index("--sisters") + 1].endswith("sisters_rec_2/list.json")
    assert c[0][c[0].index("--sisters") + 2] == "--old"
    (jobs.d / "cut").write_text("")
    assert jobs("fit", "w6a", "7621")[0] == 1                                            # cut between the fit and its stop calibration
    (jobs.out / "w6_fits/w6a_s7621/stop").mkdir()
    (jobs.d / "cut").unlink()
    rc, text = jobs("fit", "w6a", "7621")
    assert rc == 0 and list(jobs.out.glob("w6_cut_stop_w6a_7621_*")), text
    (jobs.out / "w6_fits/w6b_s7621").mkdir()                                             # cut in the middle of a fit
    assert jobs("fit", "w6b", "7621")[0] == 0 and list(jobs.out.glob("w6_cut_w6b_7621_*"))
    n = len((jobs.d / "fits").read_text().splitlines())
    assert jobs("fit", "w6b", "7621")[0] == 0 and len((jobs.d / "fits").read_text().splitlines()) == n
    line = (jobs.d / "fits").read_text().splitlines()[-1]
    assert "w6_gpu.lock|[n]o such job|" in line and line.endswith("|fit") and str(jobs.ws) + "|" in line
    rc, text = jobs("read")
    c = jobs.calls()[-1]
    assert rc == 0 and [x.split("/")[-1] for x in c[c.index("--sisters") + 1:c.index("--h24")]] == ["sisters_rec_2", "sisters_rec_more"]
    assert jobs("read") == (0, "READING\n")


def test_a_cut_recording_and_t37_first(jobs):
    (jobs.out / "w6_start/START_r1").mkdir(parents=True)
    log = jobs.ws / "wt/t37/logs/p2/t37_replication_1/queue.log"
    log.parent.mkdir(parents=True)
    log.write_text("x [t32] waiting for 8 GiB GPU before eval_spawn/x\n")
    p = subprocess.Popen(["bash", "-c", f"sleep 2; echo 'x running' >> {log}"])
    rc, text = jobs("start_rec")
    p.wait()
    assert rc == 0 and "T37 waits for memory and goes first" in text and list((jobs.out / "w6_start").glob("START_r1.unfinished_*"))


def test_read_the_whole_way(made, pool, tmp_path, capsys, monkeypatch):  # noqa: F811
    """Real readout functions, invented sisters, six copies of one small model: every difference is 0, so 'they do not carry over'."""
    monkeypatch.setattr(w6, "RECORDINGS", 3)
    walkers = json.loads((made / "sisters.json").read_text())["walkers"]
    for base, tags in (("one", ("S0_r1", "S1_r1")), ("two", ("S0_r2",))):
        for k, tag in enumerate(tags):
            d = tmp_path / base / tag
            NEW[tag] = walkers[tag]["checkpoint_sha256"]
            rec(d, tag, 100 + k, .1 if tag[1] == "0" else .02)
            (d / "summary.json").write_text(json.dumps(dict(trace_sha256=P.sha256(d / "trace.npz"))))
        (tmp_path / base / "list.json").write_text(json.dumps(dict(walkers=walkers)))
    for arm in w6.ARMS:
        for s in w6.SEEDS:
            d = tmp_path / f"fits/{arm}_s{s}"
            (d / "stop").mkdir(parents=True)
            (d / "stop/reload_ok").touch()
            shutil.copy(pool / "init.pt", d / "stop/wm_stop.pt")
            (d / "wm.pt.pilot.json").write_text(json.dumps(dict(new_segments_sha256=P.sha256(made / "pools" / arm / "new.json"))))
    args = ["read", "--fits", str(tmp_path / "fits"), "--family", str(made / "pools"), "--h24", str(pool / "init.pt"), "--norm", str(pool / "norm.npz"), "--out", str(tmp_path / "out"), "--sisters"]
    assert w6.main([*args, str(tmp_path / "one")]) == 1 and "2 of 3 recordings" in capsys.readouterr().out
    assert w6.main([*args, str(tmp_path / "one"), str(tmp_path / "two")]) == 0
    text, r = (tmp_path / "out/w6.txt").read_text(), json.loads((tmp_path / "out/w6.json").read_text())
    assert "S1 " in text and "does not count" in text and "mean of 1 sisters" in text and r["reading"][-1].endswith("they do not carry over"), text
    assert r["usable"]["S0"] >= 10 > r["usable"]["S1"]
    (tmp_path / "fits/w6b_s7622/stop/reload_ok").unlink()
    assert w6.main([*args, str(tmp_path / "one"), str(tmp_path / "two"), "--out", str(tmp_path / "out2")]) == 1 and "w6b_s7622 is not finished" in capsys.readouterr().out
