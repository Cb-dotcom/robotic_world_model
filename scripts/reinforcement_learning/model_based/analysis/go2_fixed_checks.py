#!/usr/bin/env python3
"""The two fixed parts of every model readout (orders 17.22 E). CPU only; writes only --out (a new file).

CALM TEST     256 calm moments of a recording on x0.30 (tilt under 10 degrees; the next 50 real rows stay under 45 degrees, no reset): the recorded actions
              are replayed in the model for 50 steps. Share in which the model passes 45 degrees, mean of the heads. The simulator has none, by the choice.
              LIMIT: a model that passes 45 degrees in more than H24 + 5 points for START, 7101 or s2 is not used for practice. Other walkers: printed.
COMMAND TEST  every command change of at least 1.2 m/s in START's four recordings 7361 to 7364: START walks alone in the model for 75 steps, new command
              held, with the task's sensor noise. Share with a fall (over 60 degrees or the model's own stop) beside START's real falls within 75 steps.
              Development recordings of the first practice test's STARTs; no verdict. Beside it (orders 17.30): only a tilt over 60 degrees, for all moments,
              for those where START really fell, and for all others.
Both follow the advisor's own checks of 26 December (seed 77 for the calm moments, 1506 for the noise).

Usage: go2_fixed_checks.py --model H24=PT --model NAME=PT ... --norm NPZ --tools DIR --root G --out NEW.json
Exit: 0 all models keep the calm limit; 1 error; 4 a model misses it (named).
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_start_own_falls as so  # noqa: E402
sm, st, p3 = so.sm, so.st, so.p3

CALM = {"START": "recordings_1224/START_x0.30_seed7308_test", "7101": None, "s2": None, "7102": "recordings_1224/7102_x0.30_last",
        "7103": "recordings_1224/7103_x0.30_last", "7104": "recordings_1224/7104_x0.30_last"}      # None: the test recording of own_data_pools
VOTE, MORE, STEPS, H = ("START", "7101", "s2"), 0.05, 50, 32
JUMP, AFTER = 1.2, 75


def tilt(s):
    return np.degrees(np.arccos(np.clip(-s[..., 8] / np.linalg.norm(s[..., 6:9], axis=-1), -1, 1)))


def calm_moments(z):
    """(states [n, 32, 45], actions [n, 32 + 49, 12]) of at most 256 robots, one moment each."""
    S, A, done = z["state"], z["action"], z["done"]
    t, g, q = tilt(S), np.random.default_rng(77), []
    for e in range(S.shape[1]):
        for r in g.permutation(np.arange(40, len(S) - 60))[:40]:
            if t[r, e] < 10 and not done[r - 32:r + STEPS + 1, e].any() and t[r:r + STEPS + 1, e].max() < 45:
                q.append((r, e))
                break
    return np.stack([S[r - 31:r + 1, e] for r, e in q]), np.stack([A[r - 31:r + STEPS, e] for r, e in q])


def replay(sd, norm, S, A):
    """Highest tilt of every head and moment [5, n] with the recorded actions."""
    import torch
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    sm_, ss, am, as_ = (T(norm[k]) for k in ("state_mean", "state_std", "action_mean", "action_std"))
    S, A, out = T(S), T(A), []
    with torch.no_grad():
        for head in sd.state_heads:
            x, hs, mx = torch.cat([(S - sm_) / ss, (A[:, :H] - am) / as_], 2), None, np.zeros(len(S))
            for k in range(STEPS):
                y, hs = sd.state_base.memory.rnn(x, hs)
                s = head(y[:, -1], x[:, -1:, :45])[0] * ss + sm_
                mx = np.maximum(mx, tilt(s.numpy()))
                if k < STEPS - 1:
                    x = torch.cat([(s - sm_) / ss, (A[:, H + k] - am) / as_], 1)[:, None]
            out.append(mx)
    return np.stack(out)


def changes(z, name):
    """The moments right after a hard command change, with the 32 rows before, and whether START really fell within 75 steps."""
    c, done, fell, left = z["command"][..., :2].astype(float), z["done"], z["terminated"] & ~z["time_out"], z["sim_time_left"]
    hard = np.zeros_like(done)
    hard[1:] = (np.linalg.norm(c[1:] - c[:-1], axis=-1) >= JUMP - 1e-6) & ~done[:-1]
    q = [(t, e) for t, e in zip(*np.nonzero(hard)) if t >= H and t + 10 < len(done) and not done[t - H:t, e].any() and left[t, e] > (AFTER + 3) * .02]
    real = []
    for t, e in q:
        end = np.flatnonzero(done[t:t + AFTER, e])
        real.append(bool(len(end) and fell[t + end[0], e]))
    r = sm.rows_of(z, [("change", int(e), int(t), 0) for t, e in q], name)
    return {k: r[k] for k in ("hist_state", "hist_action", "command", "start_row", "env")}, np.array(real), np.array([f"{name}/{e}" for _, e in q])


def alone(sd, norm, m, act, L):
    """Shares of the heads [n] in which START falls, and in which it tilts over 60 degrees; closed loop as in go2_same_moments.in_model, 75 steps, one draw of the noise."""
    sc = lambda x, k: ((x - norm[f"{k}_mean"]) / norm[f"{k}_std"]).astype(np.float32)
    S, A, cmd = sc(m["hist_state"], "state"), sc(m["hist_action"], "action").copy(), m["command"][:, :3].astype(np.float64)
    f = sm.noisy(act, norm, np.random.default_rng(1506))
    A[:, H] = f(S[:, H - 1], A[:, H - 1], cmd.astype(np.float32))
    eps = [NS(S=s, A=a, L=H + sm.GATE, feat=np.repeat(c[None], H + 1, 0)) for s, a, c in zip(S, A, cmd)]
    X, _, _, stop = st.roll(sd, L, f, eps, [(i, H) for i in range(len(S))], AFTER)
    n, E = len(S), len(sd.state_heads)
    over = L.q.tilt_deg(st.raw(X, norm)[..., 6:9]).reshape(n, E, AFTER) > sm.OVER
    return (over | (stop.reshape(n, E, AFTER) > 0)).any(-1).mean(1), over.any(-1).mean(1)


def missed(calm):
    """{model: {walker: share}} -> the models over the limit, in words"""
    return [f"{n}: {w} {100 * x[w]:.1f} %, H24 {100 * calm['H24'][w]:.1f} %" for n, x in calm.items() if n != "H24" for w in VOTE if x[w] > calm["H24"][w] + MORE + 1e-9]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True)
    for x in ("--norm", "--tools", "--root", "--out"):
        p.add_argument(x, required=True)
    a = p.parse_args(argv)
    paths, G = dict(x.split("=", 1) for x in a.model), Path(a.root)
    if "H24" not in paths or Path(a.out).exists():
        raise SystemExit("H24 is needed" if "H24" not in paths else f"{a.out} exists")
    import torch
    import go2_own_data_pool as P
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    L = sm.t33.load_opt(a.tools).lib(str(HERE.parent))
    M = {}
    for n, path in paths.items():
        sd, hist, norm, _ = L.rp.load_model(path, a.norm, "cpu")
        if hist != H:
            raise SystemExit(f"{path}: history {hist}")
        M[n] = sd, norm
    pools = json.loads((G / "own_data_pools/pools.json").read_text())
    calm, count, T = {n: {} for n in M}, {}, []
    for w, d in CALM.items():
        f = G / d / "trace.npz" if d else next(r["path"] for r in pools["test"] if r["checkpoint_sha256"][:12] == P.WALKERS[w] and abs(r["floor"] - P.FLOOR) < 1e-6)
        with np.load(f, allow_pickle=False) as z:
            S, A = calm_moments({k: z[k] for k in ("state", "action", "done")})
        count[w] = len(S)
        for n, (sd, norm) in M.items():
            calm[n][w] = float((replay(sd, norm, S, A) > 45).mean())
    T.append("CALM TEST, recorded actions from calm moments, 50 steps: share in which the model passes 45 degrees, % (simulator 0)")
    T.append("model | " + " | ".join(f"{w} ({count[w]})" for w in CALM))
    T += [f"{n} | " + " | ".join(f"{100 * x[w]:.1f}" for w in CALM) for n, x in calm.items()]
    bad = missed(calm)
    T += [f"CALM LIMIT MISSED, not used for practice: {x}" for x in bad] or ["CALM LIMIT (H24 + 5 points for START, 7101, s2): met by every model"]
    parts, act, run = [], None, G / "night6_practice_1226_161456"
    for s in range(7361, 7365):
        with np.load(run / f"tests/START_x0.30_seed{s}/trace.npz", allow_pickle=False) as z:
            parts.append(changes(z, str(s)))
            if s == 7361:
                meta, rows = json.loads(str(z["metadata"])), {k: z[k][600:632] for k in ("policy_observation", "action", "state", "previous_action", "command")}
    if not meta["checkpoint_sha256"].startswith(so.START):
        raise SystemExit("the recordings are not START's")
    act = st.tc.make_policy("START", rows, meta, next(iter(M.values()))[1], True, "elu")[0]
    m = {k: np.concatenate([x[0][k] for x in parts]) for k in parts[0][0]}
    real, cl = np.concatenate([x[1] for x in parts]), np.concatenate([x[2] for x in parts])
    f = lambda v: f"{100 * v['p']:.2f} [{100 * v['ci'][0]:.2f}, {100 * v['ci'][1]:.2f}]"
    A = {n: alone(sd, norm, m, act, L) for n, (sd, norm) in M.items()}
    r = p3.shares({"simulator": real, **{n: x[0] for n, x in A.items()}}, cl)
    split = {n: dict(all=float(x.mean()), really_fell=float(x[real].mean()), others=float(x[~real].mean())) for n, (_, x) in A.items()}
    T.append(f"COMMAND TEST, START alone after {len(real)} command changes of 1.2 m/s or more, falls within 1.5 s, % [95 %, whole robots]; no verdict")
    T += [f"{n} | {f(v)}" for n, v in r.items()]
    T.append(f"TILT OVER 60 DEGREES ONLY, %: all moments | the {int(real.sum())} where START really fell | all others; no verdict")
    T += [f"{n} | " + " | ".join(f"{100 * x:.2f}" for x in v.values()) for n, v in split.items()]
    print("\n".join(T))
    Path(a.out).write_text(json.dumps(dict(models={n: dict(path=x, sha256=st.sha(x)) for n, x in paths.items()}, calm=calm, calm_moments=count, calm_missed=bad, commands=r, tilt_only=split, changes=int(len(real)),
                                           tool_sha256=st.sha(__file__)), indent=1))
    return 4 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
