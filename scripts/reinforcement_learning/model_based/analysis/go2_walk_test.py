#!/usr/bin/env python3
"""T13 walk test (#13, 30 Nov 2026): s2 closed loop inside each Go2 world model vs the same s2 run in physics.
Reported only; NOT a D8 gate (A4 §3 rules frozen 25 Nov 01:02). Read-only, CPU; trains nothing.

Physics reference: saved pre-reset recordings of s2 (`--physics name=npz`, or `--withheld name=npz:withheld.json` for
only the listed episodes). Episodes: finished episodes that began at a physical reset (episode_step 1 at the first row).
Imagined copy, one per (episode, head); head h drives its own copy, as model_ids in imagination:
  start  the recorder's pre-action reset state (torque block 0 N m by default: D6b's convention), zero GRU memory,
         the recorded previous action;
  step m (physics row first + m): command = the recorded command of that row; observation = imagination's own
         observation of the imagined state PLUS the recorded observation noise of that row (recorded observation minus
         the noise-free observation of the recorded state; zero if the recorder had no noise), so both arms see the
         same commands and the same noise draws; action = s2 (deterministic, clipped as recorded); next state,
         contacts and stop = head h's prediction (stop: sigmoid > 0.5, as imagination).
  A copy runs for its physics episode's length and ends at its first stop, as an imagined episode does.
Physics arm: the recording through the same code (recorded states, actions, contacts; ends at the recorded end).
Reward (both arms): imagination's s2-contract reward code (envs/go2_flat.py), foot timers from zero at the reset;
the simulator's recorded reward (`reward`) is shown for the physics arm as a reference.
Known answer (tests): a model that returns the true next state reproduces the physics arm exactly.

Measured per model and source (imagined copies pooled over heads):
  return per episode and per second; track_per_step exp(-|cmd_xy - v_xy|^2 / 0.25); speed_ratio sum|v_xy| / sum|cmd_xy|;
  base-velocity drift = mean (imagined - physics) of vx, vy and yaw rate, and the v_xy RMSE at fixed steps;
  foot slide (the feet_slide term, unweighted, mean per step); stops per 1000 s of imagined time vs physics falls per
  1000 s; stop share on physics time-out and fall episodes; first divergence step; mean ensemble disagreement.
Fixed before any run (constants below; also written in the output header):
  divergence   first step at which |v_xy imagined - physics| > 0.25 m/s or |tilt imagined - tilt physics| > 5 deg
               (the Q1b / Q4 bars), or the imagined copy stops while physics goes on (a stop at a physics fall's
               terminal step is agreement);
  "s2 walks"   speed_ratio >= 0.80 and track_per_step >= physics - 0.030 (the movement bars) and stop share on
               physics time-out episodes <= 0.10 (the Q3 bar). Descriptive only. The same bars are applied to the
               physics arm and printed with it (at 0.30 friction s2 itself misses the 0.80 speed bar: D3 row, 0.651).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MB = HERE.parent
for p in (str(HERE), str(MB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from c0_battery import forward_all  # noqa: E402
from go2_d2_qualify import tilt_deg  # noqa: E402
from pre_reset_transitions import sha256, validate_trace  # noqa: E402

DIVERGE = dict(vxy_m_s=0.25, tilt_deg=5.0)
WALK = dict(speed_ratio_min=0.80, track_margin=0.030, false_stop_max=0.10)
RMSE_STEPS = (25, 50, 100, 250, 500, 1000)
TRACK_STD = 0.5
NORM_KEYS = ("state_mean", "state_std", "action_mean", "action_std")
IDENT = dict(state_mean=np.zeros(45, np.float32), state_std=np.ones(45, np.float32),
             action_mean=np.zeros(12, np.float32), action_std=np.ones(12, np.float32))
TORQUE = slice(33, 45)


# ----------------------------------------------------------------------------- inputs
def load_trace(path):
    with np.load(path, allow_pickle=False) as z:
        meta = validate_trace(z)
        tr = {k: z[k] for k in z.files if k != "metadata"}
    for k in ("previous_action", "episode_step", "policy_observation", "contact", "command"):
        if k not in tr:
            raise ValueError(f"{path}: the recording has no '{k}' field")
    return tr, meta


def start_episodes(tr, only=None):
    """[(env, first, length, is_fall)]: finished episodes that began at a physical reset."""
    import go2_round0_prepare as prep
    out = []
    for n, s, e, fin in prep.episodes(tr["done"]):
        if fin and int(tr["episode_step"][s, n]) == 1 and (only is None or (n, s) in only):
            out.append((n, s, e - s + 1, bool(tr["terminated"][e, n] and not tr["time_out"][e, n])))
    return out


def episode_arrays(tr, eps, reset_torque="zero"):
    """Padded [n, Lmax, ...] arrays of the episodes (rows past an episode's end repeat its last row; masked later)."""
    envs, first, L = (np.array(x) for x in list(zip(*eps))[:3])
    Lmax = int(L.max())
    rows = np.minimum(first[:, None] + np.arange(Lmax), (first + L - 1)[:, None])
    envs = envs[:, None]
    d = {k: tr[k][rows, envs].astype(np.float32) for k in ("state", "next_state", "action", "previous_action", "command",
                                                           "contact", "policy_observation")}
    d["reward"] = tr["reward"][rows, envs].astype(np.float32) if "reward" in tr else None
    d["reset"] = d["state"][:, 0].copy()
    if reset_torque == "zero":
        d["reset"][:, TORQUE] = 0.0
    elif reset_torque != "recorded":
        raise ValueError("reset_torque must be zero or recorded")
    d["L"], d["fall"], d["Lmax"] = L, np.array([f for *_, f in eps]), Lmax
    return d


def load_model(path):
    from replay_wm_events import load_wm_cfg
    sd, _, norm, src = load_wm_cfg(str(path), "go2_flat", "cpu")
    if src != "checkpoint":
        raise ValueError(f"{path}: the checkpoint carries no normalizer")
    if sd.architecture_config["type"] != "rnn" or sd.prediction_type != "single":
        raise ValueError("expected the go2_flat GRU model with single-step prediction")
    return sd, norm


def reward_env(B, dt, asset_trace):
    """Imagination's Go2 env without a model: observation and s2-contract reward code only (a subclass, so the
    contract's class settings never leak into Go2FlatEnv)."""
    from configs.go2_flat_cfg import apply_s2_reward_contract, s2_reward_term_weights
    from envs.go2_flat import Go2FlatEnv
    from go2_study import asset_constants
    from policy_loop import _Denormalizer
    pos, lim, _ = asset_constants(asset_trace)
    cls = apply_s2_reward_contract(type("WalkTestGo2Env", (Go2FlatEnv,), {}), pos, lim)
    env = cls.__new__(cls)
    env._num_envs, env.device, env._step_dt, env.observation_noise = B, "cpu", float(dt), False
    env.dataset = _Denormalizer(IDENT)                       # the walk test feeds raw units
    env._init_additional_imagination_attributes()
    return env, s2_reward_term_weights()


def observe(env, state, prev, cmd):
    """Imagination's noise-free policy observation; it also sets the previous joint velocity and action that the
    reward terms of the same step read."""
    env.base_velocity = cmd
    return env.get_imagination_observation(state[:, None], prev[:, None])["policy"]


def reward(env, weights, dt, action, nxt, contacts):
    """Imagination's per-step reward (sum of weight x term x dt) and the unweighted feet_slide term."""
    env._compute_imagination_reward_terms(env._parse_imagination_states(nxt), action, None, contacts)
    t = env.imagination_reward_per_step
    return sum(float(w) * t[k] for k, w in weights.items()) * dt, t["feet_slide"]


# ----------------------------------------------------------------------------- the two arms
@torch.no_grad()
def physics_arm(d, policy, asset_trace, dt):
    """Arrays of the recording through the walk-test code; also the recorded observation noise and the policy error."""
    n, Lmax = len(d["L"]), d["Lmax"]
    env, w = reward_env(n, dt, asset_trace)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    out = dict(v=d["next_state"][..., 0:6], grav=d["next_state"][..., 6:9], r=np.zeros((n, Lmax), np.float32),
               slide=np.zeros((n, Lmax), np.float32), noise=np.zeros((n, Lmax, 48), np.float32))
    act_err = np.zeros(n, np.float32)
    for m in range(Lmax):
        obs = observe(env, T(d["state"][:, m]), T(d["previous_action"][:, m]), T(d["command"][:, m]))
        out["noise"][:, m] = d["policy_observation"][:, m] - obs.numpy()
        err = (policy(T(d["policy_observation"][:, m])) - T(d["action"][:, m])).abs().max(-1).values.numpy()
        act_err = np.where(m < d["L"], np.maximum(act_err, err), act_err)
        c = T(d["contact"][:, m])
        r, slide = reward(env, w, dt, T(d["action"][:, m]), T(d["next_state"][:, m]),
                          {"thigh_contact": c[:, :4], "foot_contact": c[:, 4:]})
        out["r"][:, m], out["slide"][:, m] = r.numpy(), slide.numpy()
    out["alive"] = np.arange(Lmax)[None] < d["L"][:, None]
    out["stop"] = np.zeros((n, Lmax), bool)
    out["stop"][np.arange(n), d["L"] - 1] = d["fall"]
    out["max_policy_action_error"] = float(act_err.max())
    return out


@torch.no_grad()
def imagined_arm(sd, norm, d, noise, policy, asset_trace, dt):
    """One copy per (episode, head), episode-major: copy b = episode b // E driven by head b % E."""
    E, n, Lmax = len(sd.state_heads), len(d["L"]), d["Lmax"]
    B = n * E
    env, w = reward_env(B, dt, asset_trace)
    rep = lambda a: torch.from_numpy(np.ascontiguousarray(np.repeat(a, E, axis=0)))
    nt = {k: torch.from_numpy(norm[k]) for k in NORM_KEYS}
    drive, cols = torch.arange(E).repeat(n), torch.arange(B)
    x, prev = rep(d["reset"]), rep(d["previous_action"][:, 0])
    xn = (x - nt["state_mean"]) / nt["state_std"]
    cmd, nz = rep(d["command"]), rep(noise)
    out = dict(v=np.zeros((B, Lmax, 6), np.float32), grav=np.zeros((B, Lmax, 3), np.float32),
               r=np.zeros((B, Lmax), np.float32), slide=np.zeros((B, Lmax), np.float32),
               p=np.zeros((B, Lmax), np.float32), u=np.zeros((B, Lmax), np.float32))
    sd.reset()
    for m in range(Lmax):
        a = policy(observe(env, x, prev, cmd[:, m]) + nz[:, m])
        an = (a - nt["action_mean"]) / nt["action_std"]
        means, contacts, terms, _ = forward_all(sd, xn[:, None], an[:, None])
        own = means[drive, cols]
        nxt = own * nt["state_std"] + nt["state_mean"]
        r, slide = reward(env, w, dt, a, nxt, env._parse_contacts(contacts[drive, cols]))
        out["v"][:, m], out["grav"][:, m] = nxt[:, 0:6].numpy(), nxt[:, 6:9].numpy()
        out["r"][:, m], out["slide"][:, m] = r.numpy(), slide.numpy()
        out["p"][:, m] = torch.sigmoid(terms[drive, cols].reshape(B)).numpy()
        out["u"][:, m] = means.std(dim=0).sum(-1).numpy()          # the library's epistemic uncertainty
        x, xn, prev = nxt, own, a
    sd.reset()
    L = np.repeat(d["L"], E)
    stop = (out["p"] > 0.5) & (np.arange(Lmax)[None] < L[:, None])
    first = np.where(stop.any(1), stop.argmax(1), Lmax)
    out["alive"] = (np.arange(Lmax)[None] < L[:, None]) & (np.arange(Lmax)[None] <= first[:, None])
    out["stop"] = stop & out["alive"]
    return out


# ----------------------------------------------------------------------------- statistics
def arm_stats(a, cmd, dt, fall):
    """cmd [B, Lmax, 3]; fall [B] (physics outcome of each copy's episode)."""
    al = a["alive"]
    v_xy = np.linalg.norm(a["v"][..., 0:2], axis=-1)
    c_xy = np.linalg.norm(cmd[..., 0:2], axis=-1)
    track = np.exp(-np.sum((cmd[..., 0:2] - a["v"][..., 0:2]) ** 2, -1) / TRACK_STD ** 2)
    seconds = float(al.sum() * dt)
    stopped = a["stop"].any(1)
    to = ~fall
    return dict(copies=int(len(al)), seconds=seconds, return_per_episode=float((a["r"] * al).sum(1).mean()),
                return_per_s=float((a["r"] * al).sum() / seconds), track_per_step=float(track[al].mean()),
                speed_ratio=float(v_xy[al].sum() / c_xy[al].sum()), speed_per_step=float(v_xy[al].mean()),
                feet_slide_per_step=float(a["slide"][al].mean()), stops=int(stopped.sum()),
                stops_per_1000s=1000.0 * float(stopped.sum()) / seconds,
                stop_share_time_out=float(stopped[to].mean()) if to.any() else float("nan"),
                stop_share_fall=float(stopped[fall].mean()) if fall.any() else float("nan"),
                mean_disagreement=float(a["u"][al].mean()) if "u" in a else None)


def compare(im, ph, E, d):
    """Imagined copy vs its physics episode on the imagined copy's alive steps: drift, RMSE, first divergence."""
    rp = lambda x: np.repeat(x, E, axis=0)
    al = im["alive"]
    dv = im["v"] - rp(ph["v"])
    exy = np.linalg.norm(dv[..., 0:2], axis=-1)
    etilt = np.abs(tilt_deg(im["grav"]) - tilt_deg(rp(ph["grav"])))
    L = np.repeat(d["L"], E)
    last = np.arange(al.shape[1])[None] == (L - 1)[:, None]
    bad_state = ((exy > DIVERGE["vxy_m_s"]) | (etilt > DIVERGE["tilt_deg"])) & al
    bad_stop = im["stop"] & ~(last & np.repeat(d["fall"], E)[:, None])   # a stop where physics goes on
    bad = bad_state | bad_stop
    div = np.where(bad.any(1), bad.argmax(1) + 1, 0)            # 1-based step; 0 = never within the alive steps
    by_stop = (div > 0) & ~bad_state[np.arange(len(div)), np.maximum(div - 1, 0)]
    rmse, share = {}, {}
    for k in RMSE_STEPS:
        ok = al[:, k - 1] if k <= al.shape[1] else np.zeros(len(al), bool)
        rmse[k] = float(np.sqrt(np.mean(exy[ok, k - 1] ** 2))) if ok.any() else float("nan")
        long = L >= k                                            # copies whose physics episode reaches step k
        share[k] = float(((div > 0) & (div <= k))[long].mean()) if long.any() else float("nan")
    return dict(drift_mean=dict(vx=float(dv[..., 0][al].mean()), vy=float(dv[..., 1][al].mean()),
                                yaw_rate=float(dv[..., 5][al].mean())),
                vxy_rmse_at_step={str(k): v for k, v in rmse.items()},
                diverged_by_step={str(k): v for k, v in share.items()},
                diverged=float((div > 0).mean()), median_divergence_step=float(np.median(div[div > 0])) if (div > 0).any() else None,
                diverged_by_stop=float(by_stop.mean()),
                divergence_steps=div.tolist())


def walks(im, ph):
    checks = dict(speed_ratio=im["speed_ratio"] >= WALK["speed_ratio_min"],
                  track=im["track_per_step"] >= ph["track_per_step"] - WALK["track_margin"],
                  false_stops=not (im["stop_share_time_out"] > WALK["false_stop_max"]))
    return dict(checks={k: bool(v) for k, v in checks.items()}, walks=bool(all(checks.values())))


def norm_digest(norm):
    return hashlib.sha256(b"".join(np.ascontiguousarray(norm[k], np.float32).tobytes() for k in NORM_KEYS)).hexdigest()


# ----------------------------------------------------------------------------- run
def run(models, sources, asset_trace, out, policy_path=None, reset_torque="zero"):
    from policy_loop import ObservationBuilder, PolicyMismatch, policy_checks, resolve_policy
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    t_all = time.time()
    report = dict(protocol="T13 walk test (#13): s2 closed loop in each Go2 world model vs physics; reported only, not a "
                           "D8 gate", fixed_before_run=dict(divergence=DIVERGE, walks=WALK, rmse_steps=RMSE_STEPS,
                                                             reset_torque=reset_torque, stop_threshold=0.5),
                  asset_trace=str(asset_trace), asset_trace_sha256=sha256(asset_trace), models={}, sources={},
                  results={}, analysis_sha256=sha256(__file__))
    loaded = {}
    for name, path in models.items():
        sd, norm = load_model(path)
        loaded[name] = (sd, norm)
        report["models"][name] = dict(path=str(path), sha256=sha256(path), heads=len(sd.state_heads),
                                      normalizer_sha256=norm_digest(norm))
    policy_sha = None
    for src, (path, only) in sources.items():
        tr, meta = load_trace(path)
        policy = resolve_policy("s2", meta, {"s2": policy_path} if policy_path else {})
        if policy_sha not in (None, policy.sha256):
            raise PolicyMismatch(f"{src}: another policy ({policy.sha256[:12]}) than the first source ({policy_sha[:12]})")
        policy_sha = policy.sha256
        checks = policy_checks("s2", tr, meta, policy, ObservationBuilder("go2_flat", IDENT), IDENT)
        eps = start_episodes(tr, only)
        if not eps:
            raise ValueError(f"{src}: no finished episode that began at a physical reset")
        dt = float(meta.get("step_dt", 0.02))
        d = episode_arrays(tr, eps, reset_torque)
        t0 = time.time()
        ph = physics_arm(d, policy, asset_trace, dt)
        ph_stats = arm_stats(ph, d["command"], dt, d["fall"])
        if d["reward"] is not None:
            ph_stats["simulator_return_per_episode"] = float((d["reward"] * ph["alive"]).sum(1).mean())
        ph_stats["max_policy_action_error"] = ph["max_policy_action_error"]
        ph_stats["verdict"] = walks(ph_stats, ph_stats)          # the same bars applied to physics itself
        report["sources"][src] = dict(path=str(path), sha256=sha256(path), episodes=len(eps), falls=int(d["fall"].sum()),
                                      friction=(meta.get("friction_shift") or {}).get("factor"), step_dt=dt,
                                      restricted_to_withheld=only is not None, policy=policy.describe(),
                                      policy_checks=checks, physics=ph_stats, physics_wall_s=time.time() - t0)
        res = report["results"][src] = {}
        for name, (sd, norm) in loaded.items():
            t0 = time.time()
            E = len(sd.state_heads)
            im = imagined_arm(sd, norm, d, ph["noise"], policy, asset_trace, dt)
            st = arm_stats(im, np.repeat(d["command"], E, axis=0), dt, np.repeat(d["fall"], E))
            heads = np.arange(len(im["alive"])) % E
            st["stop_share_by_head"] = [float(im["stop"][heads == h].any(1).mean()) for h in range(E)]
            res[name] = dict(imagined=st, versus_physics=compare(im, ph, E, d), verdict=walks(st, ph_stats),
                             copies=int(len(im["alive"])), steps=int(d["Lmax"]), wall_s=time.time() - t0)
            print(f"[walk] {src} / {name}: {res[name]['wall_s']:.1f} s ({len(im['alive'])} copies x {d['Lmax']} steps)",
                  flush=True)
    report["wall_s"] = time.time() - t_all
    (out / "walk_test.json").write_text(json.dumps(report, indent=1, default=float))
    t = text(report)
    (out / "walk_test.txt").write_text(t)
    print(t, end="", flush=True)
    return report


def text(rep):
    fx = rep["fixed_before_run"]
    L = ["T13 walk test: s2 closed loop in each Go2 world model vs the same s2 episodes in physics (reported only; not a "
         "D8 gate)",
         f"fixed before the run: divergence = first step with |v_xy err| > {fx['divergence']['vxy_m_s']} m/s or |tilt err| > "
         f"{fx['divergence']['tilt_deg']} deg; s2 walks = speed_ratio >= {fx['walks']['speed_ratio_min']}, track >= physics "
         f"- {fx['walks']['track_margin']}, stop share on time-out episodes <= {fx['walks']['false_stop_max']}; reset-row "
         f"torque {fx['reset_torque']}; stop p > {fx['stop_threshold']}",
         "models: " + "; ".join(f"{k} {v['sha256'][:12]} ({v['heads']} heads)" for k, v in rep["models"].items())]
    rows = [("return_per_episode", "{:.3f}"), ("return_per_s", "{:.4f}"), ("track_per_step", "{:.4f}"),
            ("speed_ratio", "{:.4f}"), ("feet_slide_per_step", "{:.4f}"), ("stops_per_1000s", "{:.2f}"),
            ("stop_share_time_out", "{:.3f}"), ("stop_share_fall", "{:.3f}"), ("mean_disagreement", "{:.4f}")]
    fmt = lambda f, v: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)
    for src, s in rep["sources"].items():
        ph = s["physics"]
        L.append(f"[{src}] {s['path']} ({s['sha256'][:12]}), friction {s['friction']}, {s['episodes']} episodes from a "
                 f"reset ({s['falls']} falls), {ph['seconds']:.0f} s; policy {s['policy']['sha256'][:12]}, max action "
                 f"error {ph['max_policy_action_error']:.1e}; simulator return per episode "
                 f"{fmt('{:.3f}', ph.get('simulator_return_per_episode'))}")
        names = list(rep["results"][src])
        L.append(f"  {'metric':22s} | {'physics':>9s} | " + " | ".join(f"{n:>9s}" for n in names))
        for k, f in rows:
            L.append(f"  {k:22s} | {fmt(f, ph.get(k)):>9s} | " +
                     " | ".join(f"{fmt(f, rep['results'][src][n]['imagined'].get(k)):>9s}" for n in names))
        for n in names:
            r = rep["results"][src][n]
            c, im = r["versus_physics"], r["imagined"]
            L.append(f"  {n}: drift vx {c['drift_mean']['vx']:+.3f} vy {c['drift_mean']['vy']:+.3f} m/s, yaw "
                     f"{c['drift_mean']['yaw_rate']:+.3f} rad/s; v_xy RMSE at " +
                     ", ".join(f"{k}: {fmt('{:.3f}', v)}" for k, v in c["vxy_rmse_at_step"].items()) +
                     f"; diverged {c['diverged']:.3f} (by a stop {c['diverged_by_stop']:.3f}; median step {fmt('{:.0f}', c['median_divergence_step'])}; by "
                     + ", ".join(f"{k}: {fmt('{:.2f}', v)}" for k, v in c["diverged_by_step"].items()) +
                     f"); stop share by head {' '.join(f'{x:.2f}' for x in im['stop_share_by_head'])}")
        for n, v in [("physics", ph["verdict"])] + [(n, rep["results"][src][n]["verdict"]) for n in names]:
            miss = [k for k, ok in v["checks"].items() if not ok]
            L.append(f"  s2 walks in {n} ({src}): {'YES' if v['walks'] else 'NO (' + ', '.join(miss) + ')'}")
    L.append(f"wall {rep['wall_s']:.0f} s")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wm", action="append", required=True, help="name=checkpoint (repeat per model)")
    p.add_argument("--physics", action="append", default=[], help="name=recording (all its reset episodes)")
    p.add_argument("--withheld", action="append", default=[], help="name=recording:withheld.json (listed episodes only)")
    p.add_argument("--asset-trace", type=Path, required=True, help="E16 trace (asset constants of the s2 contract)")
    p.add_argument("--policy", type=Path, default=None, help="s2 checkpoint (default: the recording's metadata)")
    p.add_argument("--reset-torque", choices=("zero", "recorded"), default="zero")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    models = dict(s.split("=", 1) for s in a.wm)
    sources = {k: (Path(v), None) for k, v in (s.split("=", 1) for s in a.physics)}
    for s in a.withheld:
        name, rest = s.split("=", 1)
        trace, held = rest.split(":", 1)
        sources[name] = (Path(trace), {(h["env"], h["first"]) for h in json.loads(Path(held).read_text())})
    if not sources:
        raise SystemExit("at least one --physics or --withheld source")
    run(models, sources, a.asset_trace, a.out, a.policy, a.reset_torque)
    return 0


if __name__ == "__main__":
    sys.exit(main())
