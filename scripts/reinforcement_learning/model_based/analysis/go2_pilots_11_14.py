#!/usr/bin/env python3
"""Pilots 11 to 14 (orders 17.13, 17.14) on all unused START falls: where does H24 lose a real fall, and does it pull the body upright?
CPU, read only; writes only --out (a new folder). DESCRIPTIVE. The definitions and readings are those of the laptop pilots, which had 11 START falls.

INPUT    H24, 32 recorded rows (state, action), then the recorded actions and the model's own states; five copies, one per head. Step = 0.02 s.
CASES    fall      starts 18 rows before the fall row, 16 own steps; episodes with >= 51 rows; one case per fall
         calm      every 40th row of an episode, tilt < 10 deg from 10 rows before to 16 after, not in the last 60 rows before a fall; 400 drawn
         recovery  first row of an episode with tilt 8 to 14 deg and tipping > 30 deg/s that is not in the last 70 rows before a fall
P11      missing tilt = real - model. free: the model feeds itself. single: every step from the real state, errors added up. Then one group of
         real values is given back at every own step.
P12      error per group of values against the same walker's calm error at that step. Driver test: some groups stay real.
P13      tipping speed (tilt turned by the own rotation speed) and speed of the standing feet over the ground, real and model.
P14      model minus real tipping speed at own steps 1, 2 and 4 in recoveries (at most 600, drawn).
WALKERS  START new = the unused recordings without the one that gave the laptop's 11 falls; START all = with it; s2; UR6001, UR6003 (normal floor).
INTERVALS 95 %, 1,000 resamples of cases. A fall or recovery case is one per episode, so this IS a resample of whole episodes (checked).
STOP     START must have FALLS finished falls with >= 82 rows and RECOVERIES recoveries in the definition of go2_first_step.py.

Usage (the wrapper go2_pilots_11_14.sh sets the paths): go2_pilots_11_14.py --out NEW
Exit: 0 done; 1 a failure; 2 refused. Nothing is written unless it is 0.
"""
import argparse, json, os, sys, time                                          # noqa: E401
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_first_step as fs                                                   # noqa: E402  (hides the GPU)
st, need, tilt = fs.st, fs.need, fs.tilt

H, K, DT, DEG = fs.H, 16, fs.DT, 57.2958
FALLS, RECOVERIES, SEEN = 220, 148, "78ff2b46da9a"                            # SEEN: the recording of the laptop's START falls
SHOW11, SHOW = [0, 1, 3, 5, 7, 9, 11, 13, 15], [0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15]
BACK = {"joint angles": range(9, 21), "joint speeds": range(21, 33), "torques": range(33, 45), "all leg values": range(9, 45), "forward/side speed": range(0, 3),
        "rotation speed": range(3, 6), "tilt": range(6, 9), "rotation speed + tilt": range(3, 9)}
GROUPS = {"tipping: roll/pitch speed (deg/s)": ([3, 4], DEG), "turning: yaw speed (deg/s)": ([5], DEG), "tilt vector (deg)": ([6, 7, 8], DEG),
          "forward/side speed (m/s)": ([0, 1], 1), "up/down speed (m/s)": ([2], 1), "joint angles (deg)": (range(9, 21), DEG),
          "joint speeds (rad/s)": (range(21, 33), 1), "motor torques (Nm)": (range(33, 45), 1)}
DRIVER = {"model feeds itself": (), "legs and speeds real, rotation+tilt own": [*range(0, 3), *range(9, 45)], "rotation+tilt real, the rest own": range(3, 9),
          "joints real (angle+speed), rest own": range(9, 33), "torques real, rest own": range(33, 45)}
BODY = ("tipping: roll/pitch speed (deg/s)", "joint angles (deg)", "motor torques (Nm)")


# ----------------------------------------------------------------------------- cases

def episodes(tr, name):
    """Every episode with >= 34 rows, also the unfinished last ones: S state, N next state, A the action between them, C contacts."""
    import go2_round0_prepare as prep
    return [SimpleNamespace(S=tr["state"][a:b + 1, n], N=tr["next_state"][a:b + 1, n], A=tr["action"][a:b + 1, n], C=tr["contact"][a:b + 1, n],
                            fall=bool(end and tr["terminated"][b, n] and not tr["time_out"][b, n]), cluster=f"{name}/{n}/{a}")
            for n, a, b, end in prep.episodes(tr["done"]) if b - a + 1 >= 34]


def tipping(s):
    """Speed of the tilt (deg/s) that the rotation speed of the same row makes."""
    q = np.asarray(s, np.float64).copy()
    q[..., 6:9] = fs.turn(q[..., 6:9], q[..., 3:6])
    return (tilt(q) - tilt(s)) / DT


def find(eps):
    """{kind: [(episode, last recorded row)]} of one recording."""
    out = dict(fall=[], calm=[], recovery=[])
    for i, e in enumerate(eps):
        n, t = len(e.S), tilt(e.S)
        if e.fall and n >= H + 19:
            out["fall"].append((i, n - 19))
        out["calm"] += [(i, j) for j in range(H, n - (K + (60 if e.fall else 1)), 40) if (t[j - 10:j + K] < 10).all()]
        end = n - (70 if e.fall else K + 1)
        j = np.flatnonzero((t >= 8) & (t <= 14) & (tipping(e.S) > 30))
        j = j[(j >= H) & (j < end)]
        out["recovery"] += [(i, int(j[0]))] if len(j) else []
    return out


def cut(e, j):
    return e.S[j - H + 1:j + 1].copy(), e.A[j - H + 1:j + K + 1].copy(), e.N[j:j + K].copy(), e.C[j:j + K].astype(np.float32), e.cluster


def collect(loaders):
    """loaders: one callable per recording -> its episodes. -> {kind: [S, A, N, C, episodes]}; falls and recoveries are all kept.
    The calm windows are drawn over all recordings, so the recordings are read twice and never held together."""
    kept, calm = dict(fall=[], recovery=[]), []
    for r, get in enumerate(loaders):
        eps = get()
        at = find(eps)
        for k in kept:
            kept[k] += [cut(eps[i], j) for i, j in at[k]]
        calm += [(r, i, j) for i, j in at["calm"]]
        del eps
    calm = [calm[i] for i in np.random.default_rng(0).permutation(len(calm))[:400]]
    got = {}
    for r in sorted({c[0] for c in calm}):
        eps = loaders[r]()
        got.update({c: cut(eps[c[1]], c[2]) for c in calm if c[0] == r})
        del eps
    kept["calm"] = [got[c] for c in calm]
    out = {k: [np.stack(x) for x in zip(*v)] for k, v in kept.items() if v}
    for k in ("fall", "recovery"):
        need(k not in out or len(set(out[k][4])) == len(out[k][4]), f"two {k} cases in one episode")
    return out


# ----------------------------------------------------------------------------- the model

def free(sd, norm, S, A, N, back=()):
    """Own steps with the columns `back` replaced by the real values before the next step -> predictions [5, n, K, 45], raw, contact chances [5, n, K, 8]."""
    import torch
    E, base, con, back = len(sd.state_heads), fs.make_heads(sd, norm), [], list(back)
    s, a = fs.scaled(S, A, norm)
    real = np.repeat(fs.scaled(N, A, norm)[0], E, 0)
    pick = np.tile(np.arange(E), len(S)), np.arange(len(S) * E)

    def heads(xs, xa):
        if con and back:
            xs = xs.copy()
            xs[:, 0, back] = real[:, len(con) - 1][:, back]
        with torch.no_grad():
            x, u = (torch.from_numpy(np.ascontiguousarray(v)) for v in (xs, xa))
            y = sd.auxiliary_base(x, u)
            con.append(torch.stack([torch.sigmoid(h(y, x)[1]) for h in sd.auxiliary_heads]).numpy()[pick])
        return base(xs, xa)
    eps = [SimpleNamespace(S=x, A=np.vstack([y[:1], y]), feat=np.zeros((H + 1, 4))) for x, y in zip(s, a)]      # the roll wants A[j] = the action that leads to row j
    X = st.tc.closed_roll(sd, heads, None, eps, [(i, H) for i in range(len(eps))], K, H)[0] * norm["state_std"] + norm["state_mean"]
    need(np.isfinite(X).all(), "non-finite prediction", ValueError)
    return X.swapaxes(0, 1), np.stack(con, 1).reshape(len(S), E, K, 8).swapaxes(0, 1)


def ci(v, rng):
    return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)], [2.5, 97.5])


line = lambda v, show, f: " ".join(f % v[k] for k in show)


def head(show):
    return " ".join("%5d" % (k + 1) for k in show)


# ----------------------------------------------------------------------------- the four pilots: each returns (lines, numbers)

def p11(sd, norm, name, d):
    S, A, N, *_ = d["fall"]
    t0, R = tilt(S[:, -1]), tilt(N)
    grow = np.diff(np.c_[t0, R], axis=1)
    f = tilt(free(sd, norm, S, A, N)[0]).mean(0)
    one = tilt(free(sd, norm, S, A, N, range(45))[0]).mean(0) - np.c_[t0, R[:, :-1]]
    s, r = np.cumsum(grow - one, 1), np.random.default_rng(1)
    b = np.percentile([(R - f)[r.integers(0, len(R), len(R)), 15].mean() for _ in range(1000)], [2.5, 97.5])
    back = {g: (R - tilt(free(sd, norm, S, A, N, c)[0]).mean(0)).mean(0)[[7, 15]] for g, c in BACK.items()}
    row = lambda v: line(v.mean(0), SHOW11, "%5.1f")
    T = [f"P11 {name}: {len(R)} falls, tilt at the start {t0.mean():.1f} deg".ljust(60) + "own step " + head(SHOW11),
         "  real tilt".ljust(69) + row(R), "  model tilt".ljust(69) + row(f), "  MISSING, model feeds itself".ljust(69) + row(R - f) + "   [%.1f, %.1f]" % tuple(b),
         "  missing, single errors added".ljust(69) + row(s), "  missing after 8 / 16 steps, real values given back: " + " | ".join("%s %.1f / %.1f" % (g, *v) for g, v in back.items())]
    return T, dict(falls=len(R), start=t0.mean(), real=R.mean(0), model=f.mean(0), missing=(R - f).mean(0), ci16=b, single=s.mean(0), back=back)


def error(P, N, group):
    """Size of the error per own step, over copies, cases and columns; group = (columns, factor)."""
    return group[1] * np.sqrt(((P - N[None])[..., list(group[0])] ** 2).mean((0, 1, 3)))


def p12(sd, norm, name, d):
    (S, A, N, Cn, _), (Sc, Ac, Nc, Cc, _) = d["fall"], d["calm"]
    (pf, kf), (pc, kc) = free(sd, norm, S, A, N), free(sd, norm, Sc, Ac, Nc)
    T, J = [f"P12 {name}: {len(S)} falls, {len(Sc)} calm windows".ljust(52) + head(SHOW) + "   | wrong from step"], dict(calm=len(Sc), groups={})
    for g, x in GROUPS.items():
        a, b = error(pf, N, x), error(pc, Nc, x)
        bad = next((k + 1 for k in range(K) if (a[k:] / b[k:] >= 2).all()), None)
        J["groups"][g] = dict(error=a, calm=b, wrong_from=bad)
        T += [f"  {g:34s} error".ljust(52) + line(a, SHOW, "%5.2f"), "".ljust(37) + "times normal   " + line(a / b, SHOW, "%5.1f") + "   | " + str(bad or "never")]
    feet = lambda c: (c[..., 4:8] > .5).sum(-1)
    right = lambda k, c: ((k[..., 4:8] > .5) == (c[None, ..., 4:8] > .5)).mean((0, 1, 3))
    # motor formula: torque = a action + b angle + c speed + d per joint, fitted on the calm real rows
    given = lambda a: a[:, H - 1:H - 1 + K]
    X = lambda s, a, j: np.stack([a[..., j], s[..., 9 + j], s[..., 21 + j], np.ones(a.shape[:-1])], -1)
    res = []
    for j in range(12):
        w = np.linalg.lstsq(X(Nc, given(Ac), j).reshape(-1, 4), Nc[..., 33 + j].reshape(-1), rcond=None)[0]
        res.append([np.abs(X(N, given(A), j) @ w - N[..., 33 + j]).mean(0), np.abs(X(pf, np.broadcast_to(given(A), (len(pf), *given(A).shape)), j) @ w - pf[..., 33 + j]).mean((0, 1))])
    motor = np.array(res).mean(0)
    pairs = [("tilt, real / model (deg)", tilt(N).mean(0), tilt(pf).mean((0, 1)), "%5.0f"), ("tipping speed, real / model (deg/s)", tipping(N).mean(0), tipping(pf).mean((0, 1)), "%5.0f"),
             ("feet on the ground, real / model", feet(Cn).mean(0), feet(kf).mean((0, 1)), "%5.2f"), ("feet judged right, falls / calm", right(kf, Cn), right(kc, Cc), "%5.2f"),
             ("torque against motor formula, real / model", *motor, "%5.2f")]
    for n, a, b, f in pairs:
        T += [f"  {n}".ljust(52) + line(a, SHOW, f), "".ljust(52) + line(b, SHOW, f)]
        J[n] = [a, b]
    T.append("  DRIVER TEST at step 8 / 16: error of rotation (deg/s) | joint angles (deg) | torques (Nm) | missing tilt (deg)")
    J["driver"] = {}
    for n, b in DRIVER.items():
        p = free(sd, norm, S, A, N, b)[0] if b else pf
        J["driver"][n] = [error(p, N, GROUPS[g])[[7, 15]] for g in BODY] + [(tilt(N)[None] - tilt(p)).mean((0, 1))[[7, 15]]]
    J["driver"]["(calm windows, model feeds itself)"] = [error(pc, Nc, GROUPS[g])[[7, 15]] for g in BODY]
    T += [f"     {n:42s} " + " | ".join("%6.1f %6.1f" % tuple(x) for x in v) for n, v in J["driver"].items()]
    return T, J


def foot_speed(s):
    """Horizontal speed of every foot over the ground (m/s) from one state row [..., 45] -> [..., 4]."""
    import torch
    from envs.go2_kinematics import foot_horizontal_speed
    x = torch.from_numpy(np.asarray(s, np.float64).reshape(-1, 45))
    return foot_horizontal_speed(x[:, 0:3], x[:, 3:6], x[:, 6:9], x[:, 9:21], x[:, 21:33], base_com_offset=(0., 0., 0.)).numpy().reshape(*np.shape(s)[:-1], 4)


def foot_check(tr):
    """The foot speed against the simulator's own positions, first 600 rows of 64 robots."""
    import torch
    from envs.go2_kinematics import foot_positions_and_velocities
    p, s = tr["sim_root_pose"][:600, :64].astype(np.float64), tr["state"][:600, :64]
    q = torch.from_numpy(s[..., 9:21].reshape(-1, 12).astype(np.float64))
    r = foot_positions_and_velocities(q, q)[0].numpy().reshape(*s.shape[:2], 4, 3)
    w, x, y, z = (p[..., i] for i in (3, 4, 5, 6))
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*w.shape, 3, 3)
    at = p[..., None, :3] + np.einsum("...ij,...fj->...fi", R, r)
    seen, made = np.linalg.norm((at[2:] - at[:-2])[..., :2], axis=-1) / (2 * DT), foot_speed(s)[1:-1]
    ok = seen < 3                                                             # a reset moves the robot
    on = ok & (tr["contact"][1:len(s) - 1, :64, 4:8] > .5)
    f = lambda m: (np.corrcoef(made[m], seen[m])[0, 1], made[m].mean(), seen[m].mean())
    return "P13 foot speed, formula against simulator positions: correlation %.3f, mean %.3f / %.3f m/s | standing feet only: %.3f, %.3f / %.3f" % (*f(ok), *f(on))


def p13(sd, norm, name, case, rng):
    S, A, N, C, _ = case
    P, Q = free(sd, norm, S, A, N)
    tn, tp = tipping(N), tipping(P)
    d, on, down = tp.mean(0) - tn, C[..., 4:8] > .5, Q[..., 4:8] > .5
    b1, b4 = ci(d[:, 0], rng), ci(d[:, 3], rng)
    part = lambda v, m: (v * m).sum((0, 2)) / m.sum((0, 2)).clip(1)           # mean over the feet that stand, per own step
    real, sp = part(foot_speed(N), on), foot_speed(P)
    same, own = np.mean([part(v, on) for v in sp], 0), np.mean([part(v, m) for v, m in zip(sp, down)], 0)
    slower = 1 - same[:6].mean() / real[:6].mean()
    j = dict(cases=len(S), start=tilt(S[:, -1]).mean(), forward=S[:, -1, 0].mean(), tilt=[tilt(N).mean(0), tilt(P).mean((0, 1))], tipping=[tn.mean(0), tp.mean((0, 1))],
             step1=[d[:, 0].mean(), *b1], step4=[d[:, 3].mean(), *b4], slower4=int((d[:, 3] < 0).sum()), feet=[real, same, own], feet_slower_1_to_6=slower,
             top=np.median(tilt(N).max(1)))
    T = [f"P13 {name}: {len(S)} cases, start tilt {j['start']:.1f} deg, forward speed {j['forward']:.2f} m/s".ljust(92) + head(SHOW)]
    rows = (("tilt real", j["tilt"][0], "%5.0f"), ("tilt model", j["tilt"][1], "%5.0f"), ("tipping speed real (deg/s)", j["tipping"][0], "%5.0f"), ("tipping speed model", j["tipping"][1], "%5.0f"),
            ("speed of standing feet, real (m/s)", real, "%5.2f"), ("speed of standing feet, model, same feet", same, "%5.2f"), ("speed of standing feet, model, feet the model puts down", own, "%5.2f"))
    T += [f"  {n}".ljust(92) + line(v, SHOW, f) for n, v, f in rows]
    T.insert(5, "  model minus real: step 1 %.0f [%.0f, %.0f], step 4 %.0f [%.0f, %.0f] deg/s; model slower at step 4 in %d of %d" % (*j["step1"], *j["step4"], j["slower4"], len(d)))
    T.append(f"  standing feet slower in the model, steps 1-6: {100 * slower:.0f} % | highest real tilt, median {j['top']:.0f} deg")
    return T, j


def p14(sd, norm, name, case, rng):
    i = rng.permutation(len(case[0]))[:600]
    S, A, N = (x[i] for x in case[:3])
    d = tipping(free(sd, norm, S, A, N)[0]).mean(0) - tipping(N)
    j = dict(cases=len(S), real1=tipping(N)[:, 0].mean(), **{f"step{k + 1}": [d[:, k].mean(), *ci(d[:, k], rng)] for k in (0, 1, 3)})
    return [f"P14 {name:14s} {len(S):4d} recoveries, real tipping at step 1 {j['real1']:4.0f} deg/s | model minus real: " +
            " | ".join("step %d %.1f [%.1f, %.1f]" % (k, *j[f"step{k}"]) for k in (1, 2, 4))], j


def run(sd, norm, data, order13, order14, say=lambda *_: None):
    """data {walker: cases}. -> ({walker: {pilot: lines}}, {walker: {pilot: numbers}}). Walkers in the draws of P13 and P14 follow the given orders."""
    T, J = {w: {} for w in data}, {w: {} for w in data}

    def put(w, key, x):
        T[w][key], J[w][key] = x
    for w, d in data.items():
        for key, f in (("p11", p11), ("p12", p12)):
            put(w, key, f(sd, norm, w, d))
        say(f"  {w}: P11 and P12 done")
    r = np.random.default_rng(1)
    for w in order13:
        c = data[w]["fall"]
        put(w, "p13", p13(sd, norm, f"{w} falls", c, r))
        t = tilt(c[0][:, -1])
        t = (t >= 6) & (t <= 15)
        if not w.startswith("START") and t.any():
            put(w, "p13_same_tilt", p13(sd, norm, f"{w} falls, start tilt 6 to 15", [x[t] for x in c], r))
    for w in order13:
        if w.startswith("START"):
            put(w, "p13_recovery", p13(sd, norm, f"{w}, tilting but it really recovers", data[w]["recovery"], r))
    say("  P13 done")
    r = np.random.default_rng(1)
    for w in order14:
        if "recovery" in data[w]:
            put(w, "p14", p14(sd, norm, w, data[w]["recovery"], r))
    say("  P14 done")
    return T, J


# ----------------------------------------------------------------------------- readings and text

def readings(J, start="START new", known="s2"):
    a, b = J[start], J[known]
    slow = [x["p13"]["feet_slower_1_to_6"] for x in (a, b)]
    s, k = a["p14"]["step1"], b["p14"]["step1"]
    free_, single = a["p11"]["missing"][15], a["p11"]["single"][15]
    return [f"READINGS for {start} against {known} (rules of the pilots)",
            f"  P11 missing after 16 steps: free {free_:.1f}, single errors added {single:.1f} deg ({100 * single / free_:.0f} %). Rule: free much larger than single -> the growth comes from the feedback (no limit was fixed)",
            f"  P12 wrong from step ({start} / {known}): " + ", ".join(f"{g.split(' (')[0]} {x['wrong_from'] or 'never'} / {b['p12']['groups'][g]['wrong_from'] or 'never'}" for g, x in a["p12"]["groups"].items()),
            f"  P13 standing feet slower in steps 1-6: {100 * slow[0]:.0f} % against {100 * slow[1]:.0f} % -> {'FALSE GRIP' if slow[0] >= .3 > slow[1] else 'NOT FROM GRIP'}",
            f"  P14 pull at step 1: {s[0]:.1f} [{s[1]:.1f}, {s[2]:.1f}] against {k[0]:.1f} [{k[1]:.1f}, {k[2]:.1f}] deg/s -> {'SPECIAL TO START' if s[2] < 0 and s[2] < k[1] else 'NOT SPECIAL TO START'}"]


def summary(J):
    T = ["SUMMARY: falls | tilt missing after 8, 16 [95 %], single errors 16 | pull at step 1 in falls (deg/s) | in recoveries (cases) | standing feet slower, steps 1-6"]
    f = lambda v: "%.1f [%.1f, %.1f]" % tuple(v)
    for w, j in J.items():
        T.append(f"  {w:10s} {j['p11']['falls']:4d} | {j['p11']['missing'][7]:.1f}, {f([j['p11']['missing'][15], *j['p11']['ci16']])}, {j['p11']['single'][15]:.1f} | {f(j['p13']['step1'])} | " +
                 (f"{f(j['p14']['step1'])} ({j['p14']['cases']})" if "p14" in j else "none") + f" | {100 * j['p13']['feet_slower_1_to_6']:.0f} %")
    return T


def plain(x):
    """numpy -> json."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    return float(x) if isinstance(x, np.floating) else x


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--out", required=True, help="new folder")
    a = pa.parse_args(argv)
    t0, out = time.time(), Path(a.out)
    say = lambda x: print(f"{x}, {time.time() - t0:.0f} s", flush=True)
    try:
        import torch
        import go2_d2_qualify, go2_g0_replay                                  # noqa: E401
        L = SimpleNamespace(q=go2_d2_qualify, rp=go2_g0_replay)
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        need(not Path(st.allowed(out)).exists(), f"{out} exists")
        models, inp, recs = fs.bind()
        say(f"bound {len(recs)} recordings")
        sd, h, norm, _ = L.rp.load_model(models["H24"]["path"], str(inp["t16_norm"][0]), "cpu")
        need(h == H, f"history {h}")
        of = {w: [x for x in recs if x["walker"] == w] for w in fs.WALKERS}
        seen = [x for x in of["START"] if x["sha256"].startswith(SEEN)]
        # count first: other falls than expected = another set of recordings
        win, check = fs.Windows(), None
        for x in of["START"]:
            tr = fs.load(x, L, ("sim_root_pose",))
            win.add(fs.episodes(tr, x["name"]))
            check = check or (foot_check(tr) if "sim_root_pose" in tr else None)
        c = win.counts
        need((c["falls"] - c["short_falls"], c["recoveries"]) == (FALLS, RECOVERIES), f"START has {c}, expected {FALLS} falls with >= {fs.MIN_FALL} rows and {RECOVERIES} recoveries")
        del win
        say(f"START counted: {c}")
        sets = {"START new": [x for x in of["START"] if x not in seen], "s2": of["s2"], "UR6001": of["UR6001"], "UR6003": of["UR6003"]}
        if seen:
            sets["START all"] = of["START"]
        data = {}
        for w, xs in sets.items():
            data[w] = collect([lambda x=x: episodes(fs.load(x, L), x["name"]) for x in xs])
            need("fall" in data[w] and "calm" in data[w], f"{w}: no fall or no calm window")
            say(f"  {w}: {len(xs)} recordings, " + ", ".join(f"{len(v[0])} {k}" for k, v in data[w].items()))
        T, J = run(sd, norm, data, list(data), ["s2", *(w for w in data if w != "s2")], say)
        top = ["PILOTS 11 TO 14, H24 (orders 17.13, 17.14). DESCRIPTIVE. Definitions and limits: docstring and rule page. [95 %, whole episodes]",
               f"START: {len(of['START'])} recordings, falls {c['falls']}, with >= {fs.MIN_FALL} rows {c['falls'] - c['short_falls']}, recoveries {c['recoveries']}",
               "The recording of the laptop's 11 falls " + (f"IS one of them ({seen[0]['name']}, {SEEN}); START new = without it" if seen else f"({SEEN}) is NOT one of them; START new = all"),
               check or "P13 foot speed: these recordings have no simulator positions; checked on the laptop only"]
        end = summary(J) + readings(J)
        flat = lambda d: [x for v in d.values() for x in v]
        driver = next(i for i, x in enumerate(T["s2"]["p12"]) if "DRIVER" in x)
        short = top + flat(T["START new"]) + flat(dict(T["s2"], p12=T["s2"]["p12"][:1] + T["s2"]["p12"][driver:])) + end      # the other walkers: only in the summary
        out.mkdir(parents=True)
        (out / "pilots.json").write_text(json.dumps(plain(dict(label="DESCRIPTIVE", tool_sha256=st.sha(__file__), recordings=recs, counts=c, model=models["H24"]["sha256"], results=J, wall_s=time.time() - t0)), indent=1))
        (out / "pilots.txt").write_text("\n".join(top + [x for d in T.values() for x in flat(d)] + end) + "\n")
        (out / "pilots_short.txt").write_text("\n".join(short) + "\n")
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = 2 if type(e).__name__ in ("Refuse", "Bad", "Gate") else 1
        print(f"pilots: {'REFUSED' if code == 2 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"pilots: OK ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
