#!/usr/bin/env python3
"""T15 (#15) development follow-ups F-a and F-b (scope draft 2 Dec, section 5). Exploratory, DEV SPLIT ONLY.

Both read only traces that a T15 dev run already read (sha256 in its replay_dev.json `read` with split dev), only the
episodes whose hashed split is dev (same seed as that run), and refuse --split other than dev. They never build a
fresh or calibration row, never open a frozen config or a ledger, and never reserve the one-shot fresh read.
Loaders, rollouts and the rollout cache are uncertainty_replay's (same cache key: a rerun loads them).

F-a  signed head errors around command changes (recorded actions: the true next states belong to them).
     Event = a row c where the recorded x / y velocity command changes (differs from row c - 1) inside a dev episode
     (the yaw-rate command is left out: under heading control it changes every step, not only at a resample),
     with 31 history rows before c + min(OFFSETS) and H rows after c + max(OFFSETS). Groups, decided on recorded data:
       fall      the episode ends in a fall (terminated, not timed out) within FOLLOW rows after c;
       near_fall no fall within FOLLOW rows after c, all FOLLOW rows observed, and within rows c .. c + FOLLOW the
                 recorded tilt reaches NEAR_TILT_DEG or the recorded tilt rate reaches NEAR_RATE_DEG_S (it recovers:
                 the robot is still up FOLLOW rows later);
       nonfall   the other fully observed events; matched_nonfall = for each fall event (random order, seed 0) the
                 unused non-fall event of the same source with the nearest command-change size |delta command|.
     Scoring rows t = c + offset (OFFSETS). Per head-driven path (and the ensemble-mean path), step 1 / 4 / 8, the
     signed error prediction - recorded: tilt (deg), rotation |ang vel| (rad/s), velocity |lin vel| (m/s).
F-b  second-most-unstable of the five head-driven 8-step forecasts. Per path p and row: instability
     u_p = max over steps 1..8 of max(tilt / tilt_deg, tilt rate / rate_deg_s) with the dev run's rule (the cue/h8
     definition). Scores on the same dev grid rows (policy actions as the dev run): second_path/h8 (2nd largest u over
     the head paths), worst_path/h8, mean_of_paths/h8, mean_rule/h8 and cue/h8 (ensemble-mean path), tilt_now,
     stock/h8. Common false-alarm budget: every score is thresholded on the pooled DEV surviving units at the dev
     run's target rate (exploratory: thresholds and readout on the same dev units).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import uncertainty_replay as ur  # noqa: E402
from pre_reset_transitions import gather  # noqa: E402

FOLLOW = 100              # rows after a command change: one ANYmal command period (resampled every 100-120 steps)
OFFSETS = (-8, 0, 8)      # scoring rows relative to the command change
NEAR_TILT_DEG = 20.0      # near-fall: two thirds of the 30 deg instability tilt ...
NEAR_RATE_DEG_S = 120.0   # ... or a recorded tilt rate of 120 deg/s (about 2 rad/s roll / pitch)
GROUPS = ("fall", "matched_nonfall", "near_fall")
ERR_COMPS = ("tilt", "rotation", "velocity")


# ---------------------------------------------------------------- dev-only guard
def dev_inputs(wm, traces, dev_dir, split="dev"):
    """Refuse anything but the dev split of traces the dev run read; -> dev report, model, stats, branch, data."""
    if split != "dev":
        raise SystemExit(f"[t15 follow-up] REFUSED: split {split!r}: the follow-ups read the dev split only")
    rep = json.loads((Path(dev_dir) / "replay_dev.json").read_text())
    if rep.get("kind") != "t15 dev":
        raise SystemExit(f"[t15 follow-up] REFUSED: {dev_dir} is not a T15 dev run")
    wm_path = wm.split(":")[0]
    if ur.model_sha(wm_path) != rep["model"]["sha256"] or rep["model"]["branch"]["kind"] != "shared":
        raise SystemExit("[t15 follow-up] REFUSED: not the dev run's shared checkpoint")
    dev_read = {r["sha256"] for r in rep["read"] if "dev" in r["splits"]}
    model, stats, desc, data = ur.load_inputs(wm, traces, "shared")
    bad = [n for n, tr in data.items() if tr["_sha"] not in dev_read]
    if bad:
        raise SystemExit(f"[t15 follow-up] REFUSED: {bad} not read by this dev run (a new recording stays unread)")
    return rep, model, stats, desc, data


def base_key(rep, desc):
    return dict(version=ur.CACHE_VERSION, model=rep["model"]["sha256"], branch=desc, horizon=ur.H, history=ur.HISTORY)


# ---------------------------------------------------------------- F-a
def fa_events(tr, sha, split_seed=0):
    """Command-change events of dev episodes. -> list of dict(n, c, episode, group, dcmd, peak_tilt, peak_rate)."""
    st = tr["state"]
    tilt, rate = ur.tilt_deg(st[..., 6:9].astype(np.float64)), ur.tilt_rate(st[..., 6:9].astype(np.float64),
                                                                            st[..., 3:6].astype(np.float64))
    out = []
    for n, k, s, e, outcome in ur.episodes(tr):
        if ur.split_of(sha, n, k, split_seed) != "dev":
            continue
        cmd = tr["command"][s:e + 1, n, :2]                     # x / y velocity commands only
        for c in s + 1 + np.flatnonzero((cmd[1:] != cmd[:-1]).any(-1)):
            if c + min(OFFSETS) - (ur.HISTORY - 1) < s or c + max(OFFSETS) + ur.H - 1 > e:
                continue
            if outcome == "fall" and e - c <= FOLLOW:
                group = "fall"
            elif c + FOLLOW <= e:
                w = slice(c, c + FOLLOW + 1)
                near = tilt[w, n].max() >= NEAR_TILT_DEG or rate[w, n].max() >= NEAR_RATE_DEG_S
                group = "near_fall" if near else "nonfall"
            else:
                continue                                                # follow-up not observed
            out.append(dict(n=int(n), c=int(c), episode=f"{n}/{k}", group=group,
                            dcmd=float(np.linalg.norm(tr["command"][c, n, :2] - tr["command"][c - 1, n, :2])),
                            peak_tilt=float(tilt[c:c + FOLLOW + 1, n].max()), peak_rate=float(rate[c:c + FOLLOW + 1, n].max())))
    return out


def match_nonfalls(events, seed=0):
    """Each fall event gets the unused non-fall event with the nearest |delta command| (falls in random order)."""
    falls = [i for i, x in enumerate(events) if x["group"] == "fall"]
    pool = [i for i, x in enumerate(events) if x["group"] == "nonfall"]
    for i in np.random.default_rng(seed).permutation(falls):
        if not pool:
            break
        j = min(pool, key=lambda q: abs(events[q]["dcmd"] - events[i]["dcmd"]))
        pool.remove(j)
        events[j] = dict(events[j], group="matched_nonfall", matched_to=events[i]["c"])
    return events


def signed_errors(ro, tr, o, stats):
    """Signed error prediction - recorded, per path (0: mean, 1 + h: head h), step: {comp: [H, P, W]}."""
    sm, ss = (np.asarray(stats[k], np.float64) for k in ("state_mean", "state_std"))
    phys = ro["fed"] * ss + sm                                              # [H, P, W, 45]
    y = gather(tr["next_state"], o, 0, ur.H).astype(np.float64).transpose(1, 0, 2)[:, None]   # [H, 1, W, 45]
    return dict(tilt=ur.tilt_deg(phys[..., 6:9]) - ur.tilt_deg(y[..., 6:9]),
                rotation=np.linalg.norm(phys[..., 3:6], axis=-1) - np.linalg.norm(y[..., 3:6], axis=-1),
                velocity=np.linalg.norm(phys[..., 0:3], axis=-1) - np.linalg.norm(y[..., 0:3], axis=-1))


def _boot_ci(x, n_boot=2000, seed=0):
    # shortcut: events are resampled, not episodes (several events can share an episode); upgrade if a claim rests on it
    if len(x) < 2:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def fa_readout(model, stats, data, split_seed, cache, key, n_boot=2000):
    res = {}
    for name, tr in data.items():
        ev = match_nonfalls(fa_events(tr, tr["_sha"], split_seed))
        keep = [x for x in ev if x["group"] in GROUPS]
        res[name] = dict(events={g: sum(x["group"] == g for x in ev) for g in (*GROUPS, "nonfall")}, offsets={})
        if not keep:
            continue
        grp = np.array([x["group"] for x in keep])
        for off in OFFSETS:
            o = np.array([(x["c"] + off, x["n"]) for x in keep], np.int64)
            ro = ur.rollouts(model, stats, tr, f"{name} F-a off {off:+d}", o, "recorded", None, cache, key)
            err = signed_errors(ro, tr, o, stats)
            cell = {}
            for g in GROUPS:
                sel = grp == g
                if not sel.any():
                    continue
                for h in ur.STEPS:
                    for comp in ERR_COMPS:
                        e = err[comp][h - 1][:, sel]                       # [P, events]
                        heads = e[1:]
                        cell[f"{g}/h{h}/{comp}"] = dict(
                            n=int(sel.sum()), signed_head_mean=float(heads.mean()), ci=_boot_ci(heads.mean(0), n_boot),
                            signed_per_head=heads.mean(1).tolist(), signed_mean_path=float(e[0].mean()),
                            abs_head_mean=float(np.abs(heads).mean()), head_sd=float(heads.std(0, ddof=1).mean()))
            res[name]["offsets"][off] = cell
        res[name]["near_fall_rule"] = dict(tilt_deg=NEAR_TILT_DEG, rate_deg_s=NEAR_RATE_DEG_S, follow_rows=FOLLOW)
    return res


def run_fa(wm, traces, dev_dir, out, cache, split="dev", n_boot=2000):
    rep, model, stats, desc, data = dev_inputs(wm, traces, dev_dir, split)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    res = dict(kind="t15 F-a (dev only, exploratory)", dev_report_sha256=ur.sha256(Path(dev_dir) / "replay_dev.json"),
               traces={n: tr["_sha"] for n, tr in data.items()}, offsets=list(OFFSETS), follow=FOLLOW,
               near_fall=dict(tilt_deg=NEAR_TILT_DEG, rate_deg_s=NEAR_RATE_DEG_S),
               sources=fa_readout(model, stats, data, rep["settings"]["split_seed"], cache, base_key(rep, desc), n_boot),
               code_sha256=ur.sha256(__file__))
    (out / "followup_fa.json").write_text(json.dumps(ur._safe(res), indent=1))
    L = [f"T15 F-a signed head errors around command changes (dev split, recorded actions; prediction - recorded) | "
         f"near-fall: tilt >= {NEAR_TILT_DEG} deg or tilt rate >= {NEAR_RATE_DEG_S} deg/s within {FOLLOW} rows, no fall"]
    for src, r in res["sources"].items():
        L.append(f"{src}: events {json.dumps(r['events'])}")
        for off, cell in r["offsets"].items():
            for k, v in cell.items():
                L.append(f"  off {off:+d} {k:28s} n {v['n']:4d} heads {ur._f(v['signed_head_mean'])} "
                         f"[{ur._f(v['ci'][0])}, {ur._f(v['ci'][1])}] mean path {ur._f(v['signed_mean_path'])} "
                         f"|err| {ur._f(v['abs_head_mean'])} head sd {ur._f(v['head_sd'])}")
    text = "\n".join(L) + "\n"
    (out / "followup_fa.txt").write_text(text)
    print(text, flush=True)
    return res


# ---------------------------------------------------------------- F-b
FB_SCORES = ("second_path/h8", "worst_path/h8", "mean_of_paths/h8", "mean_rule/h8", "cue/h8", "tilt_now", "stock/h8")


def fb_scores(d, rule):
    """{score: [W]} on the same rows; see the module docstring."""
    u = np.maximum(d["tilt"][:ur.H] / rule["tilt_deg"], d["rate"][:ur.H] / rule["rate_deg_s"]).max(0)   # [P, W]
    paths = np.sort(u[1:], 0)
    return {"second_path/h8": paths[-2], "worst_path/h8": paths[-1], "mean_of_paths/h8": u[1:].mean(0),
            "mean_rule/h8": ur.unstable(d["tilt"][ur.H - 1, 0], d["rate"][ur.H - 1, 0], rule).astype(float),
            "cue/h8": u[0], "tilt_now": d["tilt_now"], "stock/h8": d["stock"][:ur.H].mean(0)}


def run_fb(wm, traces, dev_dir, out, cache, policies=None, split="dev"):
    rep, model, stats, desc, data = dev_inputs(wm, traces, dev_dir, split)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    st = rep["settings"]
    pols = {n: ur.policy_for(n, tr, stats, policies or {}, rep["seed"]) for n, tr in data.items()} if st["actions"] == "policy" else {}
    rows, d = ur.grid_scores(model, stats, data, ("dev",), st, pols, cache, base_key(rep, desc))
    if d is None:
        raise SystemExit("[t15 follow-up] no dev row")
    assert set(np.unique(rows["split"])) == {"dev"}, "F-b read a row outside the dev split"
    rows["stride"] = st["stride"]
    scores = fb_scores(d, rep["params"]["rule"])
    U = ur.units(rows, rep["unit"])
    thr = {k: ur.threshold_at_fa(ur.unit_max(v, U)[~U["pos"]], rep["target_fa"]) for k, v in scores.items()}
    tab, _, _ = ur.table(scores, rows, rep["unit"], thr, list(FB_SCORES), rep["n_boot"], rep["seed"])
    rows_sha = hashlib.sha256(np.ascontiguousarray(np.column_stack([rows["t"], rows["n"]]), np.int64).tobytes()).hexdigest()
    res = dict(kind="t15 F-b (dev only, exploratory)", unit=rep["unit"], target_fa=rep["target_fa"], settings=st,
               budget="thresholds on the pooled dev surviving units at the dev run's target rate (same units as the readout)",
               rule=rep["params"]["rule"], thresholds=thr, table=tab, rows_sha256=rows_sha,
               dev_report_sha256=ur.sha256(Path(dev_dir) / "replay_dev.json"),
               policies={n: p[2] for n, p in pols.items()} or None, code_sha256=ur.sha256(__file__))
    (out / "followup_fb.json").write_text(json.dumps(ur._safe(res), indent=1))
    text = ur.report_text(res)
    (out / "followup_fb.txt").write_text(text)
    print(text, flush=True)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fa", "fb"):
        s = sub.add_parser(name)
        s.add_argument("--wm", required=True, help="the dev run's shared checkpoint")
        s.add_argument("--trace", action="append", required=True, metavar="NAME=PATH")
        s.add_argument("--dev", type=Path, required=True, help="the T15 dev run directory (replay_dev.json)")
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--cache", type=Path, required=True)
        s.add_argument("--split", default="dev", help="dev only; anything else is refused")
        if name == "fb":
            s.add_argument("--policy", action="append", default=[], metavar="NAME=PATH")
    a = p.parse_args(argv)
    traces = [tuple(x.split("=", 1)) for x in a.trace]
    if a.cmd == "fa":
        run_fa(a.wm, traces, a.dev, a.out, a.cache, a.split)
    else:
        run_fb(a.wm, traces, a.dev, a.out, a.cache, dict(x.split("=", 1) for x in a.policy), a.split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
