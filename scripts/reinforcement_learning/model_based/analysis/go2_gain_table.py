#!/usr/bin/env python3
"""Orders 17.14 F: the gain table. In which windows of START does START's own data repair the model, and does an uncertainty signal read
in H24 find these windows? CPU, read only; writes only --out (a new folder). Every rule below was fixed before a real gain was read.

MODELS   go2_fresh_data.bind, unchanged: H24, Old 1-6 (old data only), Mixed 1-6 (old data + START), in six pairs of equal settings.
WINDOWS  START x0.30, only recordings that no Old and no Mixed model trained on or set its stop output with (go2_fresh_data.recordings,
         by sha256; the whole recording is out, also when only a slice of it was used). Finished episodes from a physical reset.
         MAIN (17.21 G, row 111): the live collector chooses WHEN to give a new command. So: every recorded command change with the last row
         before it >= 50 rows after the start and >= 110 after the change before; at most 600 per recording, drawn once. The signal is read in
         that last row, the gain in the 75 rows (1.5 s) after the change; an episode that ends sooner counts with the rows it has.
         CALM, second table, no verdict: start rows 50, 75, 100, ... with 8 more rows, at least 110 after a change; at most 2,000 per recording.
GAIN     |tilt error| (deg) of the model's own steps on the recorded actions, Old b minus Mixed b, mean of the six pairs. MAIN: mean over the rows
         after the change. CALM: after 8 steps (go2_signal_tests.errors).
         The same for the horizontal speed error is printed without a verdict.
SIGNALS  one step of H24 at the start row (32 recorded rows, the action taken now), as the collector reads them. Frozen list of 17.14 E:
           small models   H24 against the mean of four small models trained here on the old data (walkers 3 to 6 of T16's pool, x0.30)
           mirror check   H24 against its own answer on the mirrored input
           four together  these two, weight noise 0.04 and the geometry check; logistic weights fitted on s2 only (recordings 913, 914)
           five heads     REFERENCE only: PPO's disagreement, the collector's signal of today
           surprise       (17.20 H1) |tilt error| of H24 now, after repeating the last 8 real steps by itself. A measured error, not a guess.
                          Same bar as the others, but never the signal of the arm "unsure": if it wins, it becomes a fifth arm
         Definitions, seeds and training settings are those of the first race of these signals; the test compares the numbers.
CHOSEN   the quarter of the windows with the highest value among windows with a similar command (nine groups: forward and sideways speed
         cut at -1/3 and 1/3 m/s). A quarter = the collector's chance of 0.25; the groups stand for its ranking inside one command.
SHARE    gain in the chosen windows / gain in all windows. A blind choice has 0.25.

PART 1   share of the signal minus share of motion (T15's cue) and of tilt, each chosen in the same way.
           BETTER THAN MOTION AND TILT  >= +0.05 over both, both lower bounds > 0, and higher than both in all six pairs
           NOT SHOWN                    an upper bound < +0.05: a useful advantage over motion or tilt is unlikely
           NOT DECIDED                  anything else
PART 2   each chosen window against up to 5 nearest windows of other episodes with the same tilt, tilt speed and command (chosen or not:
         this is what a random choice with the same motion would collect). Same = tilt within 0.5 deg or 5 %, tilt speed (signed)
         within 3 deg/s or 10 %, each of the three command values within 0.5. Extra share = 0.25 x (difference of the means) / mean gain.
           match good enough  >= 80 % of the chosen windows have a partner, these hold 80 to 120 % of the gain of all chosen windows, and
                              every mean differs by at most 0.10 standard deviations of the chosen windows; otherwise NOT DECIDED
           HIGHER THAN RANDOM >= +0.05, lower bound > 0, higher in all six pairs; NOT SHOWN upper bound < +0.05; otherwise NOT DECIDED
         Only part 2 counts for uncertainty.
BOTH     NOT DECIDED if the mean gain itself has its lower 95 % bound <= 0 or fewer than 20 episodes: then there is nothing to rank.
NAMED    the signal for the arm "unsure": the largest share among those that are better in part 1; if none is, the largest mean gain in the
         chosen windows among the three candidates. The reference is never named; the text says if it was higher.
INTERVALS 2,000 resamples of whole episodes, choice and partners held fixed. Three candidates and surprise are read, so the verdicts use 98.75 % intervals
         (0.05 / 4). The two parts are two questions and are not corrected for each other.

LIMITS   Both groups start from H24; the intervals hold for the choice of episodes, not for chance in training (only the six pairs show it).
         The Mixed pools were collected without a choice. The table says where START's data helped, not that MORE rows from there help more.

Usage (the wrapper go2_gain_table.sh sets the paths): go2_gain_table.py --out NEW
Exit: 0 done; 1 a failure; 2 refused. Nothing is written unless it is 0.
"""
import argparse, copy, hashlib, json, os, sys, time                           # noqa: E401
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_first_step as fs                                                   # noqa: E402  (hides the GPU)
import go2_signal_command as sc                                               # noqa: E402
fd, st, t33, need, tilt = fs.fd, fs.st, fs.t33, fs.need, fs.tilt

SEGMENTS = fs.T23 + "/prepare/r1/data/segments"                               # T16's pool under the same names; o1 (START) is not read
SEGMENTS_SHA = "59dcea395e0b15712e0cb81db4ba50adee9c56d2883f1f2edce604573f7524a7"
OLD_WALKERS = ("f030k3", "f030k4", "f030k5", "f030k6")
FIRST, EVERY, AFTER_CHANGE, STEPS, CAP, BATCH = 50, 25, 110, 8, 2000, 1024
AFTER, CHANGES = 75, 600
QUARTER, BAR, MIN_EP, PARTNERS, COVER, BALANCE, TILTED = 0.25, 0.05, 20, 5, 0.80, 0.10, 10.0
SAME = dict(tilt=(0.5, 0.05), rate=(3.0, 0.1), forward=(0.5, 0), sideways=(0.5, 0), turn=(0.5, 0))        # at least, share of the value
FOUR = ("small models", "weight noise", "mirror check", "geometry check")
CANDIDATES, REFERENCE, SURPRISE, SIMPLE = ("small models", "mirror check", "four together"), "five heads", "surprise", ("motion", "tilt")
LEVEL = 100 * (1 - 0.05 / (len(CANDIDATES) + 1))
PART = [3, 4, 6, 7, 8]                                                        # roll and pitch speed, gravity direction


# ----------------------------------------------------------------------------- signals

PAIR = np.array([1, 0, 3, 2])                                                 # left leg <-> right leg; hips change the sign
LEGS, SIGN = np.concatenate([PAIR, 4 + PAIR, 8 + PAIR]), np.array([-1] * 4 + [1] * 8, np.float32)


def mirror(s):
    out = s.copy()
    out[..., [1, 3, 5, 7]] *= -1
    for a in (9, 21, 33):
        out[..., a:a + 12] = s[..., a:a + 12][..., LEGS] * SIGN
    return out


def logistic(X, y, l2=30.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    b = np.zeros(Z.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
        b += np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(b)), Z.T @ (y - p) - l2 * b)
    return lambda X: np.c_[np.ones(len(X)), np.clip((X - mu) / sd, -5, 5)] @ b


class Signals:
    """The frozen signals of H24. old, s2: lists of episodes (S, A, N), raw units; N[k] follows state S[k] and action A[k]."""

    def __init__(self, sd, L, norm, old, s2):
        import torch
        self.sd, self.L, self.torch = sd, L, torch
        self.sm, self.ss, self.am, self.as_ = (np.asarray(norm[k], np.float32) for k in ("state_mean", "state_std", "action_mean", "action_std"))
        self.noisy = []
        for c in range(5):
            m, g = copy.deepcopy(sd), torch.Generator().manual_seed(100 + c)
            rnn = m.state_base.memory.rnn
            rnn.load_state_dict({k: v + 0.04 * v.std() * torch.randn(v.shape, generator=g) for k, v in rnn.state_dict().items()})
            self.noisy.append(m)
        rng = np.random.default_rng(5)
        rows = [windows(old, 10, 45, 14000, rng), windows(old, 0, 10, 10000, rng, 7)]
        rows = [np.concatenate(x) for x in zip(*rows)]
        self.nets = [self.small(*rows, seed) for seed in range(4)]
        S, A, N = windows(s2, 10, 45, 6000, rng)
        four, heads = self.read(S, A)
        m, s0 = heads.mean(1), S[:, -1]
        wrong = self.size(m - N)
        z, a, before = (s0 - self.sm) / self.ss, (A[:, -1] - self.am) / self.as_, (S[:, -4] - self.sm) / self.ss
        turned = s0[:, 6:9] + np.cross(s0[:, 6:9], s0[:, 3:6]) * fs.DT
        rate, log = tilt(np.c_[s0[:, :6], turned]) - tilt(s0), lambda v: np.log(v + 1e-6)
        motion = np.c_[z, a, before[:, 3:9], np.abs(z), np.abs(a), tilt(s0), rate, np.abs(rate), log(np.linalg.norm(z[:, 3:5], axis=1)),
                       log(np.linalg.norm(z[:, 21:33], axis=1)), log(self.size(m - s0))]
        self.s2 = four
        self.fit = logistic(np.c_[motion, self.log4(four)], wrong >= np.quantile(wrong, 0.8))
        self.motion_mean = motion.mean(0)

    log4 = staticmethod(lambda four: np.stack([np.log(four[k] + 1e-6) for k in FOUR], 1))

    def size(self, x):
        return ((x / self.ss)[..., PART] ** 2).sum(-1)

    def heads(self, sd, S, A):
        """Normalized one-step answer of every head [5, n, 45]."""
        t = self.torch
        with t.no_grad():
            x, a = (t.from_numpy(((v - m) / s).astype(np.float32)) for v, m, s in ((S, self.sm, self.ss), (A, self.am, self.as_)))
            sd.reset()
            base = sd.state_base(x, a)
            sd.reset()
            return t.stack([h(base, x)[0] for h in sd.state_heads])

    def predict(self, sd, S, A):
        return self.heads(sd, S, A).numpy().transpose(1, 0, 2) * self.ss + self.sm

    def small(self, S, A, N, seed):
        t = self.torch
        t.manual_seed(seed)

        def inputs(S, A):
            return t.from_numpy(np.concatenate([((S[:, -8:] - self.sm) / self.ss).reshape(len(S), -1), ((A[:, -8:] - self.am) / self.as_).reshape(len(S), -1)], 1).astype(np.float32))
        X, y = inputs(S, A), (N - S[:, -1])[:, PART]
        sd = y[:len(y) // 2].std(0)
        Y = t.from_numpy((y / sd).astype(np.float32))
        net = t.nn.Sequential(t.nn.Linear(X.shape[1], 256), t.nn.ELU(), t.nn.Linear(256, 256), t.nn.ELU(), t.nn.Linear(256, 5))
        opt, n = t.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2), 1500
        lr, g = t.optim.lr_scheduler.CosineAnnealingLR(opt, n), t.Generator().manual_seed(seed)
        for _ in range(n):
            ix = t.randint(len(X), (1024,), generator=g)
            loss = ((net(X[ix]) - Y[ix]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            lr.step()

        def answer(S, A):
            with t.no_grad():
                d = net(inputs(S, A)).numpy() * sd
            out = S[:, -1].copy()
            out[:, PART] += d
            return out
        return answer

    def read(self, S, A):
        """({the four signals: [n]}, H24's one-step answers [n, 5, 45]) for windows S [n, 32, 45], A [n, 32, 12], raw units."""
        got, answers = {k: [] for k in FOUR}, []
        for c in range(0, len(S), 4096):
            s, a = S[c:c + 4096], A[c:c + 4096]
            P = self.predict(self.sd, s, a)
            m, now = P.mean(1), s[:, -1]
            noisy = np.stack([self.predict(x, s, a)[:, k] for k, x in enumerate(self.noisy)], 1)
            geometry = fs.turn(now[:, 6:9], (now[:, 3:6] + m[:, 3:6]) / 2)
            for k, v in zip(FOUR, (self.size(m - np.stack([f(s, a) for f in self.nets], 1).mean(1)), self.size(noisy - noisy.mean(1, keepdims=True)).mean(1),
                                   self.size(m - mirror(self.predict(self.sd, mirror(s), a[..., LEGS] * SIGN).mean(1))), np.linalg.norm(m[:, 6:9] - geometry, axis=1))):
                got[k].append(v)
            answers.append(P)
        return {k: np.concatenate(v).astype(np.float64) for k, v in got.items()}, np.concatenate(answers)

    def __call__(self, S, A):
        four, P = self.read(S, A)
        heads = self.L.gc.ppo_spread(self.torch.from_numpy((P.transpose(1, 0, 2) - self.sm) / self.ss)).numpy()
        both = self.fit(np.c_[np.tile(self.motion_mean, (len(S), 1)), self.log4(four)])
        return {"small models": four["small models"], "mirror check": four["mirror check"], "four together": both, REFERENCE: heads}


def windows(eps, low, high, cap, rng, every=1):
    """Up to cap windows of 32 rows whose last state has low <= tilt < high: S, A [n, 32, .] and the next state."""
    at = [(k, j) for k, (S, _, _) in enumerate(eps) for j in np.flatnonzero((tilt(S) >= low) & (tilt(S) < high))[::every] if j >= 31]
    need(at, "no window for the small models or the weights")
    at = [at[i] for i in rng.permutation(len(at))[:cap]]
    return (*(np.stack([eps[k][q][j - 31:j + 1] for k, j in at]).astype(np.float32) for q in (0, 1)), np.stack([eps[k][2][j] for k, j in at]))


def old_episodes(folder, want):
    """Training segments of walkers 3 to 6 on x0.30, robots 0..: rows [state 45, action 12, ...], the reset row first."""
    files, h, out = [p for w in OLD_WALKERS for p in sorted(Path(st.allowed(folder)).glob(f"{w}_env0*"))], hashlib.sha256(), []
    for p in files:
        h.update(f"{p.name} {st.sha(p)}\n".encode())
    need(files and h.hexdigest() == want, f"{folder}: the {len(files)} segments of the old walkers are not the expected ones ({h.hexdigest()[:12]})")
    for p in files:
        x = np.loadtxt(p, delimiter=",", dtype=np.float32)
        if len(x) >= 35:
            out.append((x[:-1, :45], x[1:, 45:57], x[1:, :45]))
    return out


def trace_episodes(tr):
    import go2_round0_prepare as prep
    return [tuple(tr[k][a:b + 1, n] for k in ("state", "action", "next_state")) for n, a, b, _ in prep.episodes(tr["done"]) if b - a + 1 >= 34]


# ----------------------------------------------------------------------------- one recording

def longer(e):
    """The episode with AFTER repeated last rows, so that a roll may pass its end; those rows are never scored."""
    e = copy.copy(e)
    e.S, e.A, e.feat = (np.concatenate([v, np.repeat(v[-1:], AFTER, 0)]) for v in (e.S, e.A, e.feat))
    return e


def errors_after(X, eps, s, norm, tilt_deg):
    """Mean |tilt error| (deg) and speed error (m/s) of the mean of the copies over the rows that the episode really has."""
    e = np.stack([st.errors(X, eps, s, norm, tilt_deg, h) for h in range(1, AFTER + 1)], 2)
    real = np.arange(AFTER) < np.array([eps[i].L - j for i, j in s])[:, None]
    return (e * real).sum(2) / real.sum(1)


def rows_of(name, tr, h24, models, signals, norm, L, rng, changes):
    """Columns of the drawn windows of one recording: before every command change, or calm windows. models: {name: model}, without H24."""
    eps, has_cmd = L.gc.episodes_of(tr, norm, name)
    need(has_cmd and "episode_step" in tr, f"{name}: no command or no age recorded")
    fresh = [i for i, e in enumerate(eps) if int(tr["episode_step"][e.first, e.env]) == 1]
    times = {i: sc.command_times(eps[i].feat[:, :3]) for i in fresh}
    may = lambda i, j: j >= FIRST and (times[i][1][j] == j or times[i][1][j] >= AFTER_CHANGE)              # the collector may act here
    s = [(i, int(c) - 1) for i in fresh for c in times[i][0]] if changes else [(i, j) for i in fresh for j in range(FIRST, eps[i].L - STEPS + 1, EVERY)]
    s = [x for x in s if may(*x)]
    if not s:
        return None
    s = [s[k] for k in np.sort(rng.permutation(len(s))[:CHANGES if changes else CAP])]
    cut = lambda f: np.stack([f(eps[i], j) for i, j in s])
    S = (cut(lambda e, j: e.S[j - 32:j]) * norm["state_std"] + norm["state_mean"]).astype(np.float32)
    A = (cut(lambda e, j: e.A[j - 31:j + 1]) * norm["action_std"] + norm["action_mean"]).astype(np.float32)
    now, cmd = S[:, -1].astype(np.float64), cut(lambda e, j: e.feat[j, :3])

    def error(sd, eps, s, steps, score):
        heads = fs.make_heads(sd, norm)
        got = [score(st.tc.closed_roll(sd, heads, None, eps, s[c:c + BATCH], steps, fs.H)[0], eps, s[c:c + BATCH]) for c in range(0, len(s), BATCH)]
        return [np.concatenate(v) for v in zip(*got)]
    at = lambda X, eps, s: st.errors(X, eps, s, norm, L.q.tilt_deg, STEPS)
    d = dict(cluster=np.array([eps[i].cluster for i, _ in s], object), age=np.array([j for _, j in s]), since=np.array([times[i][1][j] for i, j in s]), tilt=tilt(now),
             rate=st.sel.tilt_rate(now[:, 6:9], now[:, 3:6]), motion=st.sel.cue(now), forward=cmd[:, 0], sideways=cmd[:, 1], turn=cmd[:, 2], **signals(S, A))
    d[SURPRISE] = error(h24, eps, [(i, j - STEPS) for i, j in s], STEPS, at)[0]
    d["falls"] = np.array([changes and eps[i].kind == "fall" and eps[i].L - j - 1 <= AFTER for i, j in s])
    go, eps = [(i, j + changes) for i, j in s], [longer(e) for e in eps] if changes else eps
    for m, sd in models.items():
        d[f"tilt {m}"], d[f"speed {m}"] = error(sd, eps, go, AFTER if changes else STEPS, (lambda X, e, s: errors_after(X, e, s, norm, L.q.tilt_deg)) if changes else at)
    need(all(np.isfinite(v).all() for k, v in d.items() if k != "cluster"), f"{name}: a number is not finite", ValueError)
    return d


# ----------------------------------------------------------------------------- choice, partners, numbers

def groups(d):
    cut = lambda v: np.digitize(v, (-1 / 3, 1 / 3))
    return 3 * cut(d["forward"]) + cut(d["sideways"])


def chosen(v, group):
    """The highest quarter inside each command group."""
    out = np.zeros(len(v), bool)
    for g in np.unique(group):
        i = np.flatnonzero(group == g)
        out[i[np.argsort(-v[i], kind="stable")[:round(QUARTER * len(i))]]] = True
    return out


def partners(d, pick):
    """(weights of the chosen windows that have a partner, weights of the partners, what the match is worth)."""
    import torch
    X, inv = np.column_stack([d[k] for k in SAME]), np.unique(d["cluster"].astype(str), return_inverse=True)[1]
    width = np.column_stack([np.maximum(least, share * np.abs(d[k])) for k, (least, share) in SAME.items()])
    i, a, b = np.flatnonzero(pick), np.zeros(len(pick)), np.zeros(len(pick))
    T, W, ep = torch.from_numpy(X.astype(np.float32)), torch.from_numpy(width.astype(np.float32)), torch.from_numpy(inv)
    for c in range(0, len(i), 256):
        q = i[c:c + 256]
        far = torch.zeros(len(q), len(X))
        for k in range(len(SAME)):                                            # one column at a time: memory
            far = torch.maximum(far, (T[q, k][:, None] - T[None, :, k]).abs() / W[q, k][:, None])
        far[ep[q][:, None] == ep[None]] = np.inf
        dist, who = far.topk(min(PARTNERS, len(X)), largest=False)
        ok = (dist <= 1).numpy()
        n = ok.sum(1)
        a[q[n > 0]] = 1
        np.add.at(b, who.numpy()[ok], np.repeat(1 / np.maximum(n, 1), n))
    steep, off = pick & (d["tilt"] >= TILTED), {}
    if a.any():
        for k, v in zip(SAME, X.T):
            off[k] = float((a @ v - b @ v) / a.sum() / max(v[a > 0].std(), 1e-9))
    return a, b, dict(covered=float(a.sum() / pick.sum()), tilted=int(steep.sum()), covered_tilted=int(a[steep].sum()), off=off)


def interval(b, level):
    return [float(x) for x in np.percentile(b, [(100 - level) / 2, (100 + level) / 2])]


class Table:
    """Gain numbers of a set of windows; every number is (value, resamples of whole episodes)."""

    def __init__(self, cluster, G):
        self.boot, self.G, self.g = fs.Boot(cluster), G, G.mean(1)
        self.all = self.boot.ratio(self.g, 1.0)

    def mean(self, w):
        return self.boot.ratio(w * self.g, w)

    def share(self, w):
        return self.boot.ratio(w * self.g, self.g)

    def extra(self, a, b):
        """Windows a against windows b (weights): difference of the mean gains, as a share of the whole gain for a quarter of the windows."""
        pairs = (a @ self.G) / a.sum() - (b @ self.G) / b.sum()
        x = QUARTER * (self.mean(a) - self.mean(b)) / self.all
        return dict(v=float(x[0]), ci=interval(x[1:], LEVEL), pairs=int((pairs > 0).sum()))


def verdict(xs, word, usable=True):
    """xs: the comparisons that must all hold."""
    if not usable:
        return "NOT DECIDED"
    if all(x["v"] >= BAR - 1e-9 and x["ci"][0] > 0 and x["pairs"] == 6 for x in xs):
        return word
    return "NOT SHOWN" if any(x["ci"][1] < BAR for x in xs) else "NOT DECIDED"


def score(d, what="tilt"):
    """Both parts on the windows d."""
    G = np.column_stack([d[f"{what} Old {b}"] - d[f"{what} Mixed {b}"] for b in fd.BLOCKS])
    t, group, both = Table(d["cluster"], G), groups(d), (*CANDIDATES, SURPRISE, REFERENCE)
    ci, n = interval(t.all[1:], 95), len(set(d["cluster"]))
    can = ci[0] > 0 and n >= MIN_EP
    pick = {k: chosen(d[k], group).astype(float) for k in (*SIMPLE, *both)}
    out = dict(windows=len(G), episodes=n, falls=int(d["falls"].sum()), gain=dict(v=float(t.all[0]), ci=ci, pairs=G.mean(0).tolist()), can_rank=bool(can), signals={},
               share={k: dict(v=float(x[0]), ci=interval(x[1:], 95), mean=float(t.mean(w)[0])) for k, w in pick.items() for x in [t.share(w)]})
    for k in both:
        over = {q: t.extra(pick[k], pick[q]) for q in SIMPLE}
        a, b, m = partners(d, pick[k] > 0)
        same, m["gain"] = t.extra(a, b) if a.any() else None, float(a @ t.g / (pick[k] @ t.g))
        m["good"] = bool(same and m["covered"] >= COVER and abs(m["gain"] - 1) <= 1 - COVER and max(map(abs, m["off"].values())) <= BALANCE)
        out["signals"][k] = dict(over=over, match=m, same=same, shared_with_motion=float(pick[k] @ pick["motion"] / pick[k].sum()),
                                 part1=verdict(over.values(), "BETTER THAN MOTION AND TILT", can),
                                 part2=verdict([same], "HIGHER THAN RANDOM", can and m["good"]))
    won = [k for k in (*CANDIDATES, SURPRISE) if out["signals"][k]["part1"].startswith("BETTER")]
    out.update(won=won, named=max([k for k in won if k != SURPRISE] or CANDIDATES, key=lambda k: out["share"][k]["mean"]))
    return out


# ----------------------------------------------------------------------------- text

iv = lambda x, f="{:+.2f}": (f + " [" + f + ", " + f + "]").format(x["v"], *x["ci"])


def part1(r, verdicts=True):
    g = r["gain"]
    T = [f"  {r['windows']} windows, {r['episodes']} episodes, {r['falls']} falls inside; mean gain {iv(g, '{:+.4f}')}; pairs " + " ".join(f"{v:+.4f}" for v in g["pairs"]),
         "  a blind choice has a share of 0.25; " + "; ".join(f"{k} {iv(r['share'][k], '{:.2f}')}" for k in SIMPLE)]
    for k, x in r["signals"].items():
        T.append(f"  {k:14s} share {iv(r['share'][k], '{:.2f}')} | minus motion {iv(x['over']['motion'])} ({x['over']['motion']['pairs']}/6) | minus tilt "
                 f"{iv(x['over']['tilt'])} ({x['over']['tilt']['pairs']}/6)" + (f" | {'reference' if k == REFERENCE else x['part1']}" if verdicts else ""))
    return T


def text(res, recs, falls):
    used, main_ = [x for x in recs if not x["left_out"]], res["main"]
    T = ["GAIN TABLE (orders 17.14 F, 17.21 G). START x0.30. Rules fixed before the run (docstring). Gain = error of the old-data model minus its Mixed partner",
         f"USED {len(used)} recordings that no compared model used, {falls} falls; LEFT OUT {len(recs) - len(used)} (see the json)",
         f"[ ] = 95 % for shares and mean gains, {LEVEL:.1f} % for differences (three candidates and surprise); (n/6) = pairs with a higher gain",
         "PART 1, MAIN: signal in the last row before a command change, tilt error (deg) in the 1.5 s after it. Share of the gain in the chosen quarter", *part1(main_),
         "PART 2, MAIN: the chosen windows against random ones with the same tilt, tilt speed and command. Extra share (0 = no difference)"]
    if not main_["can_rank"]:
        T.append("  NOTHING TO RANK: the mean gain is not surely above 0, or there are too few episodes")
    for k, x in main_["signals"].items():
        m, s = x["match"], x["same"]
        T.append(f"  {k:14s} " + (f"{iv(s)} ({s['pairs']}/6)" if s else "no partner") + f" | {'reference' if k == REFERENCE else x['part2']} | match "
                 f"{'good' if m['good'] else 'NOT GOOD ENOUGH'}: {m['covered']:.2f} have a partner ({m['covered_tilted']} of {m['tilted']} above {TILTED:.0f} deg), with {m['gain']:.2f} of the gain; "
                 "off (SD) " + " ".join(f"{q} {v:+.2f}" for q, v in m["off"].items()) + f" | {x['shared_with_motion']:.2f} also chosen by motion")
    T += ["NO VERDICT, CALM: windows without a command change, tilt error after 8 steps", *part1(res["calm"], False), "NO VERDICT: main windows, error of the horizontal speed (m/s)", *part1(res["speed"], False)]
    n, best = main_["named"], main_["share"]
    T.append("LIMIT: the intervals cover the choice of episodes, not chance in training. Three candidates and surprise were read; the differences are corrected for that.")
    if best[REFERENCE]["mean"] > best[n]["mean"]:
        T.append("NOTE: the reference (five heads) has a higher mean gain than the named signal.")
    T.append("PART 1: " + "; ".join(f"{k} {main_['signals'][k]['part1']}" for k in (*CANDIDATES, SURPRISE)))
    T.append("PART 2 (this counts for uncertainty): " + "; ".join(f"{k} {main_['signals'][k]['part2']}" for k in (*CANDIDATES, SURPRISE)))
    T.append(f"SURPRISE as a fifth arm of the live test: {'YES' if SURPRISE in main_['won'] else 'no'}")
    return T + [f"NAMED FOR THE ARM UNSURE: {n} ({'won part 1' if n in main_['won'] else 'no signal won part 1; this one has the highest mean gain'})"]


# ----------------------------------------------------------------------------- main

def bind():
    """(models, shared inputs, START recordings, [the two s2 recordings])."""
    models, inp = fd.bind()
    recs, s2 = fd.recordings(models), []
    for w, name, p, h in fs.s2_and_ur(inp):
        if w == "s2":
            need(p.is_file() and st.sha(p) == h, f"{p} is not the recorded file")
            s2.append(dict(name=name, path=str(p), sha256=h))
    return models, inp, recs, s2


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--out", required=True, help="new folder")
    a = pa.parse_args(argv)
    t0, out = time.time(), Path(a.out)
    try:
        import torch
        import go2_c0_check, go2_d2_qualify, go2_g0_replay                    # noqa: E401
        L = SimpleNamespace(q=go2_d2_qualify, rp=go2_g0_replay, gc=go2_c0_check)
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        need(not Path(st.allowed(out)).exists(), f"{out} exists")
        models, inp, recs, s2 = bind()
        used = [x for x in recs if not x["left_out"]]
        need(used, "no START recording is free of the compared models")
        print(f"{len(models)} models bound, {len(used)} of {len(recs)} recordings can be used, {time.time() - t0:.0f} s", flush=True)
        sds = {}
        for n, m in models.items():
            sds[n], h, norm, _ = L.rp.load_model(m["path"], str(inp["t16_norm"][0]), "cpu")
            need(h == fs.H, f"{n}: history {h}")
        load = lambda x: L.q.load(st.allowed(x["path"]))
        h24 = sds.pop("H24")
        signals = Signals(h24, L, norm, old_episodes(SEGMENTS, SEGMENTS_SHA), [e for x in s2 for e in trace_episodes(load(x)[0])])
        print(f"signals ready, {time.time() - t0:.0f} s", flush=True)
        parts, rng = dict(changes=[], calm=[]), np.random.default_rng(t33.SEED)
        for x in used:
            tr, meta = load(x)
            need(abs(float(meta["step_dt"]) - fs.DT) < 1e-9, f"{x['name']}: another time step")
            for kind, got in parts.items():
                d = rows_of(x["name"], tr, h24, sds, signals, norm, L, rng, kind == "changes")
                got += [d] if d else []
                print(f"  {x['name']}: {len(d['age']) if d else 0} {kind}, {time.time() - t0:.0f} s", flush=True)
        need(all(parts.values()), "no command change or no calm window")
        d, calm = ({k: np.concatenate([p[k] for p in v]) for k in v[0]} for v in parts.values())
        res = dict(main=score(d), calm=score(calm), speed=score(d, "speed"))
        T = text(res, recs, sum(x["falls"] for x in used))
        out.mkdir(parents=True)
        for n, v in (("rows", d), ("rows_calm", calm)):
            np.savez_compressed(out / f"{n}.npz", **dict(v, cluster=v["cluster"].astype(str)))
        (out / "gain_table.json").write_text(json.dumps(dict(
            tool_sha256=st.sha(__file__), recordings=recs, s2=s2, segments_sha256=SEGMENTS_SHA, results=res, wall_s=time.time() - t0,
            limits=dict(bar=BAR, quarter=QUARTER, level=LEVEL, same=SAME, partners=PARTNERS, cover=COVER, balance=BALANCE, every=EVERY, cap=CAP, after=AFTER, changes=CHANGES),
            models={n: {k: v for k, v in m.items() if k != "manifest"} for n, m in models.items()}), indent=1, default=float))
        (out / "gain_table.txt").write_text("\n".join(T) + "\n")
        print("\n".join(T))
    except Exception as e:                                                    # the pinned tools have their own Refuse / Bad / Gate
        code = 2 if type(e).__name__ in ("Refuse", "Bad", "Gate") else 1
        print(f"gain table: {'REFUSED' if code == 2 else 'FAIL: ' + type(e).__name__}: {e}")
        return code
    print(f"gain table: OK ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
