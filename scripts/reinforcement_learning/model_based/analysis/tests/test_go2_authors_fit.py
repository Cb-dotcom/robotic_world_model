"""go2_authors_fit.py on made-up rows (processor). The authors' package has the same name as ours, so everything with their code runs in its own process.  AUTHORS_RSL = their rsl_rl_rwm at 611be01"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

MB = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(MB), str(MB / "analysis")]
import go2_authors_fit as g  # noqa: E402

RSL = os.environ.get("AUTHORS_RSL", "/mnt/UbuntuData/go2_sprint/authors_now/rsl_rl_rwm")
theirs = pytest.mark.skipif(not Path(RSL, "rsl_rl/extensions/recurrent_dynamics.py").is_file(), reason="the authors' code is not here")


def rows(n, fall, seed):
    r = np.random.default_rng(seed)
    x = np.zeros((n, 66), np.float32)
    x[:, :57] = np.cumsum(r.normal(0, .02, (n, 57)), 0)
    x[:, 8] -= 1
    x[:, 57:65] = r.random((n, 8)) > .5
    x[-1, 65] = fall
    return x


def test_transitions():
    a, b = rows(5, 1, 0), rows(3, 0, 1)
    s, u, n, y, d = g.transitions([a, rows(1, 0, 2), b])
    assert len(s) == 6 and d.tolist() == [False, False, False, True, False, True] and y[:, -1].tolist() == [0, 0, 0, 1, 0, 0]
    assert (s[1] == a[1, :45]).all() and (u[1] == a[2, 45:57]).all() and (n[1] == a[2, :45]).all() and (s[4] == b[0, :45]).all()


def env(rsl=RSL):
    return {**os.environ, "PYTHONPATH": f"{rsl}:{MB}:{os.environ.get('PYTHONPATH', '')}", "CUDA_VISIBLE_DEVICES": ""}        # the container's own packages stay on the path, behind theirs


def run(code, *args):
    r = subprocess.run([sys.executable, "-c", code, *map(str, args)], env=env(), capture_output=True, text=True, cwd="/")
    assert r.returncode == 0, r.stderr[-1500:]
    return r.stdout


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("a")
    s, u, n, y, e = g.transitions([rows(60 + 7 * k, k % 2, k) for k in range(8)])
    np.savez(d / "d.npz", state=s, actions=u, next_state=n, labels=y, dones=e, digest="made up")
    out = run("import sys, go2_authors_fit as g; sys.exit(g.main(sys.argv[1:]))", "fit", "--data", d / "d.npz", "--rsl", RSL, "--out", d / "f", "--device", "cpu", "--seed", 1, "--updates", 40, "--batch", 64)
    assert "FIT OK" in out
    return d


@theirs
def test_the_replay_is_the_one_their_own_way_gives(made):
    run("""
import sys, numpy as np, torch, go2_authors_fit as g
z = dict(np.load(sys.argv[1])); dyn = g.dynamics(z, sys.argv[2], 64, "cpu"); a = dyn.storage
from rsl_rl.storage import ReplayBuffer
b = ReplayBuffer(1, len(z["state"]), min_steps_per_env=40)
for k in range(len(z["state"])): b.add_transition(a.transitions[k])
assert all(torch.equal(a.transitions[k], b.transitions[k]) for k in a.transitions.keys()) and (a.num_steps, a.step) == (b.num_steps, b.step) and a._num_steps_tensor == b._num_steps_tensor and a._step_tensor == b._step_tensor
w, v = a.sample_sequence(4000, ("state", "next_state", "labels"), 71, 31)
m = v[:, 1:] & v[:, :-1]
assert torch.equal(w["next_state"][:, :-1][m], w["state"][:, 1:][m]), "a window crosses the end of an episode"
assert (w["labels"][..., -1] * v).sum(1).max() == 1 and v[:, 31].all()
""", made / "d.npz", RSL)


@theirs
def test_it_learns_and_keeps_its_stages(made):
    r = json.loads((made / "f/record.json").read_text())
    assert r["log"][-1][1] < r["log"][0][1] and (made / "f/model_10.pt").exists() and (made / "f/model_20.pt").exists() and not (made / "f/state.pt").exists() and r["parts"][-1] == "world_model_label_loss"


@theirs
def test_our_format_gives_the_same_forecast(made):
    norm = dict(state_mean=np.linspace(-.5, .5, 45), state_std=np.linspace(.1, 3, 45), action_mean=np.linspace(-1, 1, 12), action_std=np.linspace(.3, 2, 12))
    np.savez(made / "n.npz", **norm)
    assert g.main(["export", "--fit", str(made / "f"), "--norm", str(made / "n.npz"), "--out", str(made / "ours.pt")]) == 0
    x = np.random.default_rng(3).normal(0, .5, (20, 40, 57)).astype(np.float32)
    np.save(made / "x.npy", x)
    run("""
import sys, numpy as np, torch
from rsl_rl.extensions.recurrent_dynamics import RecurrentWorldModel
import go2_authors_fit as g
m = RecurrentWorldModel(45, 12, 9, state_mean=g.MEAN, state_std=g.STD); m.load_state_dict(torch.load(sys.argv[1], weights_only=True)["world_model_state_dict"])
x = torch.from_numpy(np.load(sys.argv[2])); s, a, out = m.normalize_state(x[:, :32, :45]), m.normalize_actions(x[:, 1:, 45:]), []
h = m.encode_history(s[:, :31], a[:, :31]); q = s[:, 31]
with torch.no_grad():
    for k in range(31, 39):
        mean, std, lab, h = m(q[:, None], a[:, k:k + 1], h); q = mean[0]; out.append(torch.cat((m.denormalize_state(q), std[0] * m.state_std, lab[0]), 1))
np.save(sys.argv[3], torch.stack(out).numpy())
""", made / "f/model_40.pt", made / "x.npy", made / "y.npy")
    import torch
    import go2_g0_replay as rp
    sd, H, n, _ = rp.load_model(made / "ours.pt", made / "n.npz", "cpu")
    s, a, want = torch.from_numpy((x[..., :45] - n["state_mean"]) / n["state_std"]).float(), torch.from_numpy((x[..., 45:] - n["action_mean"]) / n["action_std"]).float(), np.load(made / "y.npy")
    sd.reset()
    xs, xa = s[:, :32], a[:, 1:33]
    with torch.no_grad():
        for k in range(8):
            base, aux = sd.state_base(xs, xa), sd.auxiliary_base(xs, xa)
            mean, std = sd.state_heads[k % 5](base, xs)
            _, con, stop = sd.auxiliary_heads[k % 5](aux, xs)
            got = np.concatenate((mean.numpy() * n["state_std"] + n["state_mean"], std.numpy() * n["state_std"], con.numpy(), stop.numpy()), 1)
            assert np.abs(got - want[k]).max() < 2e-4 * max(1, np.abs(want[k]).max()), k
            xs, xa = mean[:, None], a[:, 33 + k:34 + k]


FIT = "import sys, go2_authors_fit as g; sys.exit(g.main(sys.argv[1:]))"


@theirs
def test_stopped_and_continued_is_the_same_model(made):
    import torch
    line = ["fit", "--data", made / "d.npz", "--rsl", RSL, "--out", made / "h", "--device", "cpu", "--seed", 1, "--updates", 40, "--batch", 64, "--save", 15]
    run("""
import sys, go2_authors_fit as g, numpy as np
real, n = np.isfinite, [0]
def cut(x):
    n[0] += 1
    if n[0] == 36: raise KeyboardInterrupt
    return real(x)
g.np.isfinite = cut
try: g.main(sys.argv[1:])
except KeyboardInterrupt: pass
""", *line)
    assert (made / "h/state.pt").exists() and not (made / "h/record.json").exists()
    assert "GOES ON after update 30" in run(FIT, *line)
    a, b = (torch.load(made / f"{d}/model_40.pt", weights_only=True)["world_model_state_dict"] for d in "fh")
    assert all(torch.equal(a[k], b[k]) for k in a) and json.loads((made / "f/record.json").read_text())["log"] == json.loads((made / "h/record.json").read_text())["log"]


@theirs
def test_changed_code_of_the_authors_is_refused(made, tmp_path):
    import shutil
    shutil.copytree(Path(RSL, "rsl_rl"), tmp_path / "rsl_rl")
    f = tmp_path / "rsl_rl/extensions/recurrent_dynamics.py"
    f.write_text(f.read_text().replace("torch.randn_like(mean)", "0 * torch.randn_like(mean)"))
    r = subprocess.run([sys.executable, "-c", FIT, *map(str, ["fit", "--data", made / "d.npz", "--rsl", tmp_path, "--out", tmp_path / "o", "--device", "cpu", "--seed", 1, "--updates", 4, "--batch", 8])],
                       env=env(tmp_path), capture_output=True, text=True, cwd="/")
    assert r.returncode == 1 and "not the authors' code" in r.stdout


@theirs
def test_too_slow_stops_after_200_updates(made):
    r = subprocess.run([sys.executable, "-c", FIT, *map(str, ["fit", "--data", made / "d.npz", "--rsl", RSL, "--out", made / "s", "--device", "cpu", "--seed", 1, "--updates", 400, "--batch", 2, "--max-hours", 0])],
                       env=env(), capture_output=True, text=True, cwd="/")
    assert r.returncode == 3 and "TOO SLOW" in r.stdout


def test_the_stop_calibration_takes_only_the_old_files(tmp_path, monkeypatch):
    import go2_first_day as fd
    (tmp_path / "p/segments").mkdir(parents=True)
    names = [f"f030k{i}_e" for i in range(3)]
    for n in (*names, "STARTs1_e"):
        np.savetxt(tmp_path / f"p/segments/{n}.csv", rows(5, 0, 1), delimiter=",")
    (tmp_path / "p/segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(f"{n},5,5,1" for n in (*names, "STARTs1_e"))]) + "\n")
    (tmp_path / "p/startup.json").write_text("{}")
    (tmp_path / "p/new.json").write_text(json.dumps(dict(calm=["STARTs1_e"], tilted=[])))
    monkeypatch.setattr(fd.P, "OLD_FILES", 3), monkeypatch.setattr(g, "OLD_FILES", 3)
    monkeypatch.setattr(fd, "OLD_DIGEST", fd.old_part(tmp_path / "p")[1])
    with pytest.raises(ValueError, match="not exactly"):
        g.only_old(tmp_path / "p")                                                # START stands in the folder
    assert g.main(["oldpool", "--pool", str(tmp_path / "p"), "--out", str(tmp_path / "o")]) == 0
    assert g.counts(tmp_path / "o") == (12, 0)
    (tmp_path / "o/segments/STARTs1_e.csv").write_text("1\n")
    with pytest.raises(ValueError, match="not exactly"):
        g.only_old(tmp_path / "o")
