#!/usr/bin/env python3
"""Control walker: s2 plus 300 updates in the SIMULATOR. Does the world model H24 lean on it as on START (s2 plus 300 updates INSIDE H24)? CPU.

check  a finished training: it began with s2's weights and action noise and a new optimizer, and made 300 updates.
read   H24 on recordings of START, s2 and the control walkers 7201-7203 (floor x0.30). Walkers with other names are printed only.
  LEAN   one step from 32 recorded rows: tilt of the heads' mean state minus the real next tilt, degrees per step, for an input tilt of
         10-20 and 20-30 deg. Tipping or coming back is taken from the INPUT row only: its gravity turned by its own rotation speed.
  L      mean of the tipping lean of the two bands.    PLACE = (L - L of s2) / (L of START - L of s2): 0 = like s2, 1 = like START.
  KEPT   share of the real tilt change up to 10 rows before the fall that H24 shows after 8 own steps with the recorded actions
         (mean tilt of the five heads; falls with >= 52 rows).
  MATCHED  pairs of one fall of the walker and one of START (each used once, best total match) that differ by at most 0.2 m/s in
         horizontal speed and 3 deg in tilt, both 25 rows (0.5 s) before the fall row.
  PULL   go2_upright_pull.py, unchanged.
  Intervals: 95 %, 2,000 resamples of whole episodes (matched: of pairs).
READING (written before any control walker existed)
  A walker is LIKE START if its place is >= 2/3 with the lower bound above 1/2, LIKE S2 if <= 1/3 with the upper bound under 1/2.
  NOT DECIDED for a walker with under 50 falls with >= 52 rows, or if START has under 50, or if START's L is not below s2's (interval).
  3 of 3 like START: 300 updates anywhere make a walker unknown to H24. 3 of 3 like s2: practice inside the model makes it. Else not decided.

Usage: go2_control_walker.py check --s2 PT --run DIR
       go2_control_walker.py read --h24 PT --norm NPZ --walker "START=a.npz,b.npz" --walker "s2=..." --walker "7201=..." ... --out NEW.json
Exit: 0 done, 1 a failure or a wrong input.
"""
import argparse
import glob
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_upright_pull as up  # noqa: E402

CONTROL, FLOOR, MIN_FALLS, H = ("7201", "7202", "7203"), 0.3, 50, up.H
POLICY = {"START": "c9602925006d", "s2": "bb9d12414f46"}
BANDS, OWN, LEAD, MIN_ROWS, HALF_S, BOOT = ((10, 20), (20, 30)), 8, 10, 52, 25, 2000
SPEED_GAP, TILT_GAP = 0.2, 3.0
UPDATES, STEPS_PER_UPDATE = 300, 20                       # 5 epochs x 4 mini-batches


def need(ok, text):
    if not ok:
        raise SystemExit(f"control walker: {text}")


# ----------------------------------------------------------------------------- check

def check(s2, run):
    import torch
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    a, b, c = load(s2), load(Path(run) / "model_start.pt"), load(Path(run) / f"model_{3999 + UPDATES - 1}.pt")
    m = [x["model_state_dict"] for x in (a, b, c)]
    need(m[0].keys() == m[1].keys() and all(torch.equal(m[0][k], m[1][k]) for k in m[0]), "the weights at update 0 are not s2's")
    need(not b["optimizer_state_dict"]["state"] and b["optimizer_state_dict"]["param_groups"][0]["lr"] == 1e-3, "the optimizer at update 0 is not new")
    steps = {float(v["step"]) for v in c["optimizer_state_dict"]["state"].values()}
    need(b["iter"] == 3999 and c["iter"] == 3999 + UPDATES - 1 and steps == {UPDATES * STEPS_PER_UPDATE}, f"not {UPDATES} updates: optimizer steps {steps}")
    need(all(torch.isfinite(v).all() for v in m[2].values()) and not torch.equal(m[1]["actor.0.weight"], m[2]["actor.0.weight"]), "nothing was learned")
    print(f"CHECK OK: s2's weights, new optimizer, {UPDATES} updates; action noise {m[1]['std'].mean():.3f} at the start, {m[2]['std'].mean():.3f} at the end")


# ----------------------------------------------------------------------------- model

def own_steps(sd, norm, S, A, k):
    """Every head alone, k own steps from the 32 rows S with the recorded actions A [n, 32 + k - 1, 12] -> [heads, n, 45], raw units."""
    import torch
    scaled = lambda x, key: torch.from_numpy(((x - norm[f"{key}_mean"]) / norm[f"{key}_std"]).astype(np.float32))
    out = []
    for c in range(0, len(S), 2048):
        s, a, P = scaled(S[c:c + 2048], "state"), scaled(A[c:c + 2048], "action"), []
        with torch.no_grad():
            y0, h0 = sd.state_base.memory.rnn(torch.cat([s, a[:, :H]], -1))
            for head in sd.state_heads:
                y, h, x = y0[:, -1], h0, s[:, -1:]
                for j in range(k):
                    x = head(y, x)[0][:, None]
                    if j + 1 < k:
                        y, h = sd.state_base.memory.rnn(torch.cat([x, a[:, H + j:H + j + 1]], -1), h)
                        y = y[:, -1]
                P.append(x[:, 0].numpy() * norm["state_std"] + norm["state_mean"])
        out.append(np.stack(P))
    return np.concatenate(out, 1)


def lean_rows(eps):
    """(episode, row) of every input row with 10 to 30 deg and 32 rows of history."""
    t = [up.tilt(e[0]) for e in eps]
    return [(i, j) for i, x in enumerate(t) for j in np.flatnonzero((x >= BANDS[0][0]) & (x < BANDS[-1][1])) if j >= H - 1]


def measure(sd, norm, eps):
    """dict: lean [episodes, bands, (tipping, back), (sum, rows)]; falls [n, (episode, model change, real change, speed, tilt 0.5 s before)]."""
    lean, falls, X = np.zeros((len(eps), 2, 2, 2)), [], lean_rows(eps)
    if X:
        cut = lambda k: np.stack([eps[i][k][j - H + 1:j + 1] for i, j in X])
        S, N = cut(0), np.stack([eps[i][2][j] for i, j in X])
        err = up.tilt(own_steps(sd, norm, S, cut(1), 1).mean(0)) - up.tilt(N)
        band, back = (up.tilt(S[:, -1]) >= BANDS[1][0]).astype(int), (up.tipping(S[:, -1]) <= 0).astype(int)
        e = np.array([i for i, _ in X])
        np.add.at(lean, (e, band, back, 0), err)
        np.add.at(lean, (e, band, back, 1), 1)
    F = [(i, len(x[0]) - 1 - LEAD - OWN) for i, x in enumerate(eps) if x[3] and len(x[0]) >= MIN_ROWS]
    if F:
        S = np.stack([eps[i][0][s - H + 1:s + 1] for i, s in F])
        A = np.stack([eps[i][1][s - H + 1:s + OWN] for i, s in F])
        real = np.stack([eps[i][0][s + OWN] for i, s in F])
        before = np.stack([eps[i][0][len(eps[i][0]) - 1 - HALF_S] for i, _ in F])
        t0 = up.tilt(S[:, -1])
        falls = np.c_[[i for i, _ in F], up.tilt(own_steps(sd, norm, S, A, OWN)).mean(0) - t0, up.tilt(real) - t0,
                      np.linalg.norm(before[:, :2], axis=1), up.tilt(before)]
    return dict(lean=lean, falls=np.reshape(falls, (-1, 5)), all_falls=sum(x[3] for x in eps))


# ----------------------------------------------------------------------------- numbers: the value first, then the resamples

def weights(n, rng):
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), BOOT)]) if n else np.zeros((BOOT + 1, 0))


def ratio(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return a / b


def lean_boot(lean, rng):
    """[1 + resamples, bands, (tipping, back)], degrees per step."""
    x = lean[lean[..., 1].sum((1, 2)) > 0]
    s = np.tensordot(weights(len(x), rng), x, 1)
    return ratio(s[..., 0], s[..., 1])


def kept_boot(falls, w):
    return ratio(w @ falls[:, 1], w @ falls[:, 2])


def match(a, b):
    """Indices of the pairs (a fall of a, a fall of b)."""
    from scipy.optimize import linear_sum_assignment
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    d = np.abs(a[:, None, 3:5] - b[None, :, 3:5]) / (SPEED_GAP, TILT_GAP)
    cost = np.where((d <= 1).all(-1), (d ** 2).sum(-1), 1e3)
    i, j = linear_sum_assignment(cost)
    ok = cost[i, j] < 1e3
    return i[ok], j[ok]


def iv(v, f="+.2f"):
    if not np.isfinite(v[0]):
        return "no rows"
    return "{:{f}} [{:{f}}, {:{f}}]".format(v[0], *np.nanpercentile(v[1:], [2.5, 97.5]), f=f)


def label(place):
    lo, hi = np.nanpercentile(place[1:], [2.5, 97.5])
    return "LIKE START" if place[0] >= 2 / 3 and lo > 0.5 else "LIKE S2" if place[0] <= 1 / 3 and hi < 0.5 else "NOT DECIDED"


def reading(labels):
    if len(labels) == len(CONTROL) and set(labels) == {"LIKE START"}:
        return "300 UPDATES ANYWHERE MAKE A WALKER UNKNOWN TO H24"
    if len(labels) == len(CONTROL) and set(labels) == {"LIKE S2"}:
        return "PRACTICE INSIDE THE MODEL MAKES THE LEAN"
    return "NOT DECIDED"


# ----------------------------------------------------------------------------- read

def about(path, name):
    """Checks one recording and returns its line of facts; segment files (.csv) carry none."""
    if not path.endswith(".npz"):
        return None
    with np.load(path, allow_pickle=False) as z:
        meta, c, v, done = json.loads(str(z["metadata"])), z["command"][..., :2], z["state"][..., :2], z["done"]
        falls = int((z["terminated"] & ~z["time_out"]).sum())
    floor = float((meta.get("friction_shift") or {}).get("factor") or 1.0)
    if name in (*POLICY, *CONTROL):
        need(abs(floor - FLOOR) < 1e-6, f"{path}: floor x{floor}, but {name} is read on x{FLOOR}")
    need(str(meta["checkpoint_sha256"]).startswith(POLICY.get(name, "")), f"{path}: not the policy of {name}")
    return dict(path=path, checkpoint=meta["checkpoint_sha256"], floor=floor, seconds=done.size * meta["step_dt"], falls=falls,
                speed_ratio=float(np.linalg.norm(v, axis=-1).sum() / np.linalg.norm(c, axis=-1).sum()))


def load(sd, norm, name, source):
    """All recordings of one walker, one file at a time."""
    parts, starts, facts, seen = [], [], [], set()
    for pattern in source.split(","):
        files = sorted(glob.glob(pattern))
        need(files, f"no file: {pattern}")
        groups = files if files[0].endswith(".npz") else [pattern]
        for f in groups:
            need(os.path.realpath(f) not in seen, f"{f} is given twice")
            seen.add(os.path.realpath(f))
            eps = up.episodes(f)
            facts.append(about(f, name))
            parts.append(measure(sd, norm, eps))
            starts.append(up.starts(eps))
    facts = [x for x in facts if x]
    need(len({x["checkpoint"] for x in facts}) <= 1, f"{name}: recordings of different policies")
    n = np.cumsum([0] + [len(p["lean"]) for p in parts])
    falls = np.concatenate([p["falls"] + [k, 0, 0, 0, 0] for p, k in zip(parts, n)])
    kinds = {k for s in starts for k in s}
    return dict(lean=np.concatenate([p["lean"] for p in parts]), falls=falls, all_falls=sum(p["all_falls"] for p in parts), facts=facts,
                starts={k: tuple(np.concatenate(x) for x in zip(*(s[k] for s in starts if k in s))) for k in kinds})


def read(D, sd, norm):
    """D {walker: load()} -> (text lines, results)."""
    T, R = ["CONTROL WALKER: H24 on recordings of each walker. [95 %, whole episodes]"], {}
    rng = np.random.default_rng(0)
    for w, d in D.items():
        f = d["facts"]
        T.append(f"  {w:14s} {len(f) or 'segment'} recording(s), " + (f"x{f[0]['floor']:.2f}, {sum(x['seconds'] for x in f):.0f} s, "
                 f"speed ratio {np.mean([x['speed_ratio'] for x in f]):.2f}, " if f else "") + f"falls {d['all_falls']}, with >= {MIN_ROWS} rows {len(d['falls'])}")
        R[w] = dict(falls=len(d["falls"]), facts=f, lean=lean_boot(d["lean"], rng), kept=kept_boot(d["falls"], weights(len(d["falls"]), rng)))
    for k, name in enumerate(("TIPPING", "COMING BACK")):
        T.append(f"LEAN, {name}: tilt change, model minus real, deg per step: rows, 10-20 deg | rows, 20-30 deg")
        T += [f"  {w:14s} " + " | ".join(f"{int(d['lean'][:, b, k, 1].sum()):6d} {iv(R[w]['lean'][:, b, k])}" for b in (0, 1)) for w, d in D.items()]
    T.append("KEPT 8 own steps, 10 rows before the fall")
    T += [f"  {w:14s} {R[w]['falls']:5d} falls {iv(R[w]['kept'], '.2f')}" for w in D]
    S = D["START"]
    T.append(f"MATCHED with START's falls (speed within {SPEED_GAP} m/s, tilt within {TILT_GAP:.0f} deg, 0.5 s before): kept of the walker, of START, difference | tipping lean 10-20, 20-30 in these episodes: walker; START")
    for w, d in D.items():
        if w != "START":
            i, j = match(d["falls"], S["falls"])
            a, b, x = d["falls"][i], S["falls"][j], weights(len(i), rng)
            ka, kb = kept_boot(a, x), kept_boot(b, x)
            R[w].update(pairs=len(i), matched=(ka, kb))
            le = ["  ".join(f"{v:+.2f}" for v in lean_boot(q["lean"][r[:, 0].astype(int)], rng)[0, :, 0]) for q, r in ((d, a), (S, b))]
            T.append(f"  {w:14s} {len(i):4d} pairs " + ("" if not len(i) else f"{iv(ka, '.2f')}  {iv(kb, '.2f')}  {iv(ka - kb)} | {'; '.join(le)}") + (" (under 50 pairs)" if len(i) < MIN_FALLS else ""))
    L = {w: R[w]["lean"][:, :, 0].mean(1) for w in D}
    gap = L["START"] - L["s2"]
    ready = R["START"]["falls"] >= MIN_FALLS and np.nanpercentile(gap[1:], 97.5) < 0
    T.append(f"PLACE between s2 (0) and START (1), from L = mean tipping lean of both bands; START {iv(L['START'])}, s2 {iv(L['s2'])}, difference {iv(gap)}")
    labels = []
    for w in D:
        if w not in POLICY:
            p = R[w]["place"] = ratio(L[w] - L["s2"], gap)
            R[w]["label"] = label(p) if ready and R[w]["falls"] >= MIN_FALLS else "NOT DECIDED"
            why = "" if R[w]["falls"] >= MIN_FALLS else f" (under {MIN_FALLS} falls)"
            T.append(f"  {w:14s} L {iv(L[w])}, place {iv(p, '.2f')}: " + (R[w]["label"] + why if w in CONTROL else "printed only"))
            if w in CONTROL:
                labels.append(R[w]["label"])
    if not ready:
        T.append(f"  START has {R['START']['falls']} falls ({MIN_FALLS} needed) or does not lean more than s2: no walker can be placed")
    R["reading"] = reading(labels)
    T.append(f"READING: {R['reading']} ({len(labels)} of {len(CONTROL)} control walkers read)")
    print("\n".join(T), flush=True)
    R["pull"] = up.print_table({w: d["starts"] for w, d in D.items()}, {"H24": (sd, norm)})
    return T, R


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="mode", required=True)
    c, r = s.add_parser("check"), s.add_parser("read")
    c.add_argument("--s2", required=True)
    c.add_argument("--run", required=True)
    for k in ("--h24", "--norm", "--out"):
        r.add_argument(k, required=True)
    r.add_argument("--walker", action="append", required=True, help="name=recordings")
    a = p.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.mode == "check":
        return check(a.s2, a.run)
    walkers = dict(x.split("=", 1) for x in a.walker)
    need(set(POLICY) <= set(walkers) and len(walkers) == len(a.walker), "give START and s2, and every walker once")
    need(not Path(a.out).exists(), f"{a.out} exists")
    import torch
    import go2_g0_replay as rp
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
    sd, hist, norm, _ = rp.load_model(a.h24, a.norm, "cpu")
    need(hist == H, f"history {hist}")
    _, R = read({w: load(sd, norm, w, src) for w, src in walkers.items()}, sd, norm)
    small = lambda v: small(list(v)) if isinstance(v, tuple) else [small(x) for x in v] if isinstance(v, list) else \
        {str(k): small(x) for k, x in v.items()} if isinstance(v, dict) else \
        [v[0].tolist(), *np.nanpercentile(v[1:], [2.5, 97.5], axis=0).tolist()] if isinstance(v, np.ndarray) else v
    Path(a.out).write_text(json.dumps(small(R), indent=1))


if __name__ == "__main__":
    main()
