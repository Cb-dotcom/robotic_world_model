#!/usr/bin/env python3
"""The authors' current training recipe on our old data (orders 17.92 B, RULE-authors-recipe.md).

Their code trains: RecurrentDynamics.compute_loss and RecurrentWorldModel of rsl_rl_rwm 611be01 (--rsl), checked by hash before every fit. Here stand only the data, the update loop of
MBPOPPO._update_world_model (Adam, gradient clip 1.0) and the way back into our model format. Phase 1 of their ANYmal-D task: 40,000 updates of 5,000 windows, 32 rows of
history, 8 steps, learning rate 1e-3, one model; the stop output learns "fall within 64 steps" along the model's own forecasts.

  data    --pool DIR --out NEW.npz               our segments (66 columns) as transitions, H24's old 2,660 files only. A row holds the state and the action that led to it, as in their files
  fit     --data NPZ --rsl DIR --seed N --out DIR --device cpu|cuda:0 [--updates N --batch N]      saves everything every 2,000 updates; the same line goes on from there.
                                                 Update 200 says how long the fit takes; over --max-hours (6) it stops: exit 3, the advisor is asked
  export  --fit DIR --norm NPZ --out NEW.pt [--at N]   the same model in our format and with our normalizer; no number of a forecast changes (test). --at 10000 or 20000: an earlier stage
  oldpool --pool DIR --out NEW                   a folder with exactly the 2,660 old files, for the stop calibration
  stop    --wm PT --pool OLDPOOL --norm NPZ --calibration NPZ --out NEW --device D      our stop calibration (go2_stop_retrain.py); any other folder is refused
Exit: 0 done, 1 a rule failed or an error, 3 too slow.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import types

import numpy as np

COMMIT, OLD_FILES = "611be01", 2660
THEIRS = {"rsl_rl/extensions/recurrent_dynamics.py": "ee4c2de6f5aa", "rsl_rl/storage/replay_buffer.py": "9763cc0f4979", "rsl_rl/modules/mlp.py": "5d502ea4ab0b"}
S, A, LABELS = 45, 12, 9
# Their numbers for ANYmal D, rwm_lite/config/anymal_d.py 02346bc. Only the torques are Go2's: mean of H24's old calm rows (tilt under 10 degrees); spread 15 N m x 3.6 / 20,
# the calm torque spreads of Go2 and of ANYmal D (the authors' two files of falls, 24 and 17 N m), so a torque error weighs the same as in their training.
MEAN = [0.0] * 8 + [-1.0] + [0.0] * 24 + [-2.5, 2.3, -1.7, 1.9, -1.5, -1.6, -0.7, -0.5, 5.5, 5.5, 3.9, 4.0]
STD = [0.5, 0.5, 0.1, 0.3, 0.3, 0.5, 0.02, 0.02, 0.04] + [0.15] * 12 + [1.0] * 4 + [1.5] * 4 + [2.5] * 4 + [2.7] * 12
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()


def need(ok, why):
    if not ok:
        raise ValueError(why)


def transitions(segments):
    """Rows [n, 66] of whole episodes -> (state, action, next, labels, done). The action of the next row led to the next state. Nothing crosses the end of an episode."""
    parts = [(x[:-1, :S], x[1:, S:S + A], x[1:, :S], x[1:, S + A:], np.arange(1, len(x)) == len(x) - 1) for x in segments if len(x) > 1]
    return [np.concatenate(p) for p in zip(*parts)]


def data(a):
    import pandas as pd
    import go2_first_day as fd
    rows, digest = fd.old_part(a.pool)
    need(digest == fd.OLD_DIGEST and len(rows) == OLD_FILES, f"not the pinned old files: {digest}")
    segs = [pd.read_csv(Path(a.pool) / "segments" / f"{r[0]}.csv", header=None, dtype=np.float32).values for r in rows]
    need(not any((x[:-1, -1] > 0.5).any() for x in segs), "a fall before the end of an episode")
    s, u, n, y, d = transitions(segs)
    need(not Path(a.out).exists(), f"{a.out} exists")
    np.savez(a.out, state=s, actions=u, next_state=n, labels=y, dones=d, digest=digest)
    print(f"DATA OK {sha(a.out)[:12]}: {len(s)} transitions, {int(d.sum())} episodes, {int((y[:, -1] > 0.5).sum())} falls")


def dynamics(z, rsl, batch, device):
    """their RecurrentDynamics with our transitions in its replay"""
    import torch
    from tensordict import TensorDict
    need({n: sha(Path(rsl) / n)[:12] for n in THEIRS} == THEIRS, f"{rsl}: not the authors' code of {COMMIT}")
    sys.path.insert(0, str(rsl))
    import rsl_rl
    need(Path(rsl_rl.__file__).is_relative_to(Path(rsl).resolve()), f"rsl_rl is {rsl_rl.__file__}, not the authors' version")
    from rsl_rl.extensions.recurrent_dynamics import RecurrentDynamics

    def label_targets(labels):                                                   # VelocityTrackingTask.label_targets, word for word
        termination = labels[..., -1].amax(dim=-1, keepdim=True) / labels.shape[-2]
        return torch.cat((labels[..., 0, :-1], termination), dim=-1)

    def label_loss(logits, labels):                                              # VelocityTrackingTask.label_loss, word for word
        errors = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        return errors[..., :-1].mean(dim=-1) + errors[..., -1]
    task = types.SimpleNamespace(num_labels=LABELS, label_targets=label_targets, label_loss=label_loss)
    N = len(z["state"])
    dyn = RecurrentDynamics(task, {}, torch.zeros(1, S), A, dict(class_name="rsl_rl.extensions.recurrent_dynamics:RecurrentWorldModel", state_mean=MEAN, state_std=STD),
                            history_length=32, window_length=8, label_lookahead=64, batch_size=batch, replay_buffer_capacity=N, device=device)
    t = TensorDict({k: torch.from_numpy(z[k]).to(device) for k in ("state", "actions", "next_state", "labels", "dones")}, batch_size=[N])
    t["window_break"] = torch.zeros_like(t["dones"])
    b = dyn.storage                                                              # one robot, all rows at once: add_transition for each row gives the same buffer (test)
    b._initialize_storage(t[:1])
    for k, v in t.items():
        b.transitions[k].copy_(v[:, None])
    b.num_steps, b.step = N, 0
    b._num_steps_tensor.fill_(N)
    return dyn


def fit(a):
    import torch
    out, cuda = Path(a.out), a.device != "cpu"
    state, plan = out / "state.pt", dict(seed=a.seed, updates=a.updates, batch=a.batch, lr=1e-3, data_sha256=sha(a.data), theirs={n: sha(Path(a.rsl) / n) for n in THEIRS}, script_sha256=sha(__file__))
    need(not (out / "record.json").exists() and (not out.exists() or state.exists()), f"{out} is finished, or it has no saved state")
    with np.load(a.data) as f:
        z = {k: f[k] for k in f.files}
    torch.manual_seed(a.seed)
    dyn = dynamics(z, a.rsl, a.batch, a.device)
    m = dyn.world_model
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=0.0)
    done, spent, log = 0, 0.0, []
    if state.exists():
        x = torch.load(state, map_location="cpu", weights_only=False)
        need(x["plan"] == plan, "the saved state belongs to another plan")
        m.load_state_dict(x["model"]), opt.load_state_dict(x["optimizer"]), torch.set_rng_state(x["rng"])
        if cuda:
            torch.cuda.set_rng_state(x["cuda"])
        done, spent, log = x["done"], x["seconds"], x["log"]
        print(f"GOES ON after update {done}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for k in range(done + 1, a.updates + 1):
        loss, parts = dyn.compute_loss()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if k % max(a.updates // 400, 1) == 0 or k == a.updates:
            log.append([k, *(round(float(v), 5) for v in parts.values())])
            need(np.isfinite(log[-1]).all(), f"the loss is not finite at update {k}")
            print(*log[-1], f"{(time.time() - t0) / (k - done):.3f} s/update", flush=True)
        if k == done + 200:
            hours = (spent + (time.time() - t0) / 200 * (a.updates - done)) / 3600
            print(f"TIME: {hours:.1f} h for this fit at the present speed", flush=True)
            if hours > a.max_hours:
                print(f"TOO SLOW: over {a.max_hours:g} h. Nothing is lost up to the last saved state; the advisor decides")
                return 3
        if k in (a.updates // 4, a.updates // 2, a.updates):
            torch.save(dict(world_model_state_dict=m.state_dict(), iter=k), out / f"model_{k}.pt")
        if k % a.save == 0 and k < a.updates:
            torch.save(dict(plan=plan, model=m.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if cuda else None, done=k, seconds=spent + time.time() - t0, log=log), out / "state.tmp")
            (out / "state.tmp").replace(state)
    (out / "record.json").write_text(json.dumps(dict(plan, digest=str(z["digest"]), seconds=spent + time.time() - t0, models={k: sha(out / f"model_{k}.pt") for k in (a.updates // 4, a.updates // 2, a.updates)},
                                                     peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else None, parts=list(parts), log=log), indent=1))
    state.unlink(missing_ok=True)
    print(f"FIT OK {out}")


def to_ours(w, norm):
    """their weights -> our state dict. Another normalizer is an affine map of inputs and outputs, so it goes into the first and the last layers without a loss."""
    import torch
    w = {k: v.double().cpu() for k, v in w.items()}
    T = lambda x: torch.as_tensor(np.asarray(x)).double().reshape(-1)
    sm, ss, am, as_ = (T(norm[k]) for k in ("state_mean", "state_std", "action_mean", "action_std"))
    need(not any(k.startswith("mean_heads.1.") for k in w), "one model expected")
    scale = torch.cat((ss / w["state_std"], as_ / w["action_std"]))
    shift = torch.cat(((sm - w["state_mean"]) / w["state_std"], (am - w["action_mean"]) / w["action_std"]))
    rnn = {k: v for k, v in w.items() if k.startswith("rnn.")}
    rnn["rnn.bias_ih_l0"] = rnn["rnn.bias_ih_l0"] + rnn["rnn.weight_ih_l0"] @ shift
    rnn["rnn.weight_ih_l0"] = rnn["rnn.weight_ih_l0"] * scale
    back, c = w["state_std"] / ss, torch.log(w["state_std"] / ss)
    out = {f"{b}_base.memory.{k}": v for b in ("state", "auxiliary") for k, v in rnn.items()}
    for i in range(5):                                                           # our format holds five heads: five times the same one, so the mean of the heads is the model
        h, x = f"state_heads.{i}.", f"auxiliary_heads.{i}."
        out.update({h + "state_min_logstd": w["min_logstd"][0] + c, h + "state_log_delta_logstd": w["log_delta_logstd"][0],
                    **{f"{h}state_mean_layers.0.{p}": w[f"mean_heads.0.0.{p}"] for p in ("weight", "bias")}, **{f"{h}state_logstd_layers.0.{p}": w[f"logstd_heads.0.0.{p}"] for p in ("weight", "bias")},
                    h + "state_mean_layers.2.weight": w["mean_heads.0.2.weight"] * back[:, None], h + "state_mean_layers.2.bias": w["mean_heads.0.2.bias"] * back,
                    h + "state_logstd_layers.2.weight": w["logstd_heads.0.2.weight"], h + "state_logstd_layers.2.bias": w["logstd_heads.0.2.bias"] + c,
                    **{f"{x}{n}_layers.0.{p}": w[f"label_heads.0.0.{p}"] for n in ("contact", "termination") for p in ("weight", "bias")},
                    **{f"{x}{n}_layers.2.{p}": w[f"label_heads.0.2.{p}"][r] for n, r in (("contact", slice(0, 8)), ("termination", slice(8, 9))) for p in ("weight", "bias")}})
    return {k: v.float().clone() for k, v in out.items()}


def export(a):
    import torch
    rec = json.loads((Path(a.fit) / "record.json").read_text())
    at = a.at or rec["updates"]
    f = Path(a.fit) / f"model_{at}.pt"
    need(rec["models"].get(str(at)) == sha(f) and not Path(a.out).exists(), f"{f} is not the recorded model, or {a.out} exists")
    with np.load(a.norm) as z:
        norm = {k: np.asarray(z[k], np.float32).reshape(-1) for k in ("state_mean", "state_std", "action_mean", "action_std")}
    w = torch.load(f, map_location="cpu", weights_only=True)["world_model_state_dict"]
    torch.save(dict(system_dynamics_state_dict=to_ours(w, norm), iter=at, normalized=True, **{k: torch.from_numpy(v) for k, v in norm.items()}, authors_recipe=sha(f)), a.out)
    print(f"EXPORT OK {sha(a.out)[:12]}")


def only_old(pool):
    """the folder holds the pinned old files and nothing else"""
    import go2_first_day as fd
    rows, digest = fd.old_part(pool)
    files = {f.stem for f in (Path(pool) / "segments").glob("*.csv")} - {"manifest"}
    need(digest == fd.OLD_DIGEST and len(fd.listing(pool)) == len(rows) == OLD_FILES and files == {r[0] for r in rows}, f"{pool}: not exactly the {OLD_FILES} old files")


def oldpool(a):
    import go2_first_day as fd
    out, rows = Path(a.out), fd.old_part(a.pool)[0]
    (out / "segments").mkdir(parents=True)
    for n, *_ in rows:
        (out / "segments" / f"{n}.csv").symlink_to((Path(a.pool) / "segments" / f"{n}.csv").resolve())
    (out / "segments/manifest.csv").write_text("\n".join(["name,steps,rows,num_envs", *(",".join(r) for r in rows)]) + "\n")
    (out / "startup.json").write_bytes((Path(a.pool) / "startup.json").read_bytes())
    (out / "new.json").write_text(json.dumps(dict(calm=[], tilted=[])))
    only_old(out)
    print(f"OLD POOL OK {out}")


def counts(pool):
    """(rows that the stop calibration must read, falls among them), counted in the files; the digest pins their bytes"""
    import go2_first_day as fd
    rows = fd.old_part(pool)[0]
    ends = [(Path(pool) / "segments" / f"{r[0]}.csv").read_bytes()[-64:].rstrip().rsplit(b",", 1)[-1] for r in rows]
    return sum(int(r[2]) - 1 for r in rows), sum(float(x) > 0.5 for x in ends)


def stop(a):
    only_old(a.pool)
    import go2_stop_retrain as sr
    r = sr.run(Path(a.wm), Path(a.norm), Path(a.pool) / "segments", Path(a.calibration), Path(a.out), a.device, model_name="wm_stop.pt")
    need(r["calibration_sha256"].startswith("62e204297c5c") and (r["training_rows"], r["training_positive_rows"]) == counts(a.pool) and r["chosen_w"] is not None, "the stop calibration failed or read other rows")
    print(f"STOP OK {r['model_sha256'][:12]}, weight {r['chosen_w']:g}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    modes = dict(data=(data, ("pool", "out")), fit=(fit, ("data", "rsl", "out", "device")), export=(export, ("fit", "norm", "out")), oldpool=(oldpool, ("pool", "out")), stop=(stop, ("wm", "pool", "norm", "calibration", "out", "device")))
    for mode, (_, names) in modes.items():
        s = sub.add_parser(mode)
        for n in names:
            s.add_argument(f"--{n}", required=True)
        if mode == "fit":
            s.add_argument("--seed", type=int, required=True)
            s.add_argument("--updates", type=int, default=40_000)
            s.add_argument("--batch", type=int, default=5_000)
            s.add_argument("--save", type=int, default=2_000)
            s.add_argument("--max-hours", type=float, default=6.0)
        if mode == "export":
            s.add_argument("--at", type=int, default=0)
    a = p.parse_args(argv)
    try:
        return modes[a.mode][0](a) or 0
    except (ValueError, KeyError, OSError) as e:
        print(f"AUTHORS FIT STOP: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
