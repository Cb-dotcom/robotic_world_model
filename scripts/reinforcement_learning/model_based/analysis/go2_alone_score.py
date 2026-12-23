#!/usr/bin/env python3
"""Second score for the model comparison (job 4): the policy acts alone inside each world model, from real starts. Does the
model stop where the simulator falls, and does it leave calm walking alone? CPU, read only; writes only --out (a new folder).

Closed loop: go2_t33_causal_ranking.closed_roll, unchanged (head h drives copy h, memory carried, the policy of the recording
acts on the imagined state, the command of the start is held). Stop: go2_t38_spawn_mechanism.stop_rule on the driving head =
the runner's rule (envs/go2_flat.py: sigmoid(logit).round()); the first stop of a copy counts, as in the runner.

Starts, all from recordings without pushes:
  reset    every physical reset with >= 250 recorded steps left in the recording, so that early falls and survivors have the same
           chance to be seen. Start state as T38 R2b: torque 0, zero memory, first recorded action, then the policy alone.
           The simulator's fall = the recorded one, at step L of the episode.
  calm     one per time-out episode, drawn by seed: 32 recorded rows of history, tilt below 20 deg (T24's limit) from the first
           history row until 25 rows after the window (T24 / C0 survival rule). An episode cut by the end of the recording counts
           as a time-out. Every stop here is a false stop.
Per model and horizon (50 steps = 1 s, 250 steps = 5 s), over the copies (5 heads x draws):
  shown    of the starts that fall in the simulator within the horizon: mean share of copies that stop within it
  rate     imagined falls / simulator falls over ALL reset starts (a model may fall on the wrong starts: shown is stricter)
  false    calm starts: mean share of copies that stop within the horizon
NOT ENOUGH below 60 real falls or 6 policies that fell. CONTINUE: shown >= 0.25 and false <= 0.02. The unit is the start; copies of
one start are not independent. Intervals resample whole policies (2,000, seed 0).
--sample NAME (or all): that model draws its next state (mean + predicted spread x noise) with --draws futures per head. Without
it the next state is the mean and every further draw would be the same, so one is made.

Open points (the orders leave them open; simplest reading taken):
  - "in the first 1 s and 5 s" gives two verdicts here. The orders do not say which one decides.
  - "shows a quarter of the falls" is read as `shown`; `rate` is printed beside it.
  - "calm walking" is defined above. The verdict uses the measured share; the upper limit is printed and does not decide.
  - The best model is chosen on the same data it is scored on, so its number is a little too good.
  - The simulator's policy sees observation noise, the imagined one does not (as T33 / T38).
  - A policy whose other recordings were used in training is allowed, but named. The recording itself is refused.

Usage: go2_alone_score.py --norm go2_norm.npz --model NAME=wm.pt ... --recording NAME=trace.npz ... --trained-on manifest.json ...
           --out NEW [--sample NAME ...] [--draws 8] [--policy NAME=policy.pt ...]
--trained-on: the prepare manifests of every fit (their "sources" name the recordings and policies used).
Exit: 0 done; 1 a model gave non-finite values or a failure; 2 refused.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                       # before anything can import torch
import argparse, json, math, sys                                              # noqa: E402,E401
from pathlib import Path                                                      # noqa: E402

import numpy as np                                                            # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import go2_t38_spawn_mechanism as t38                                         # noqa: E402
tc, t33 = t38.tc, t38.t33
Refuse, need = t33.Refuse, t33.need

H, CHUNK, STRIDE, SURVIVE, TILT_CALM = 32, 128, 5, 25, 20.0                   # STRIDE, SURVIVE: go2_c0_check; TILT_CALM: T24
HORIZONS = {"1 s": 50, "5 s": 250}
LAST = max(HORIZONS.values())
MIN_FALLS, MIN_POLICIES, SHOWN, FALSE = 60, 6, 0.25, 0.02


# ----------------------------------------------------------------------------- shared with go2_moments.py

def allowed(p):
    for x in (p, Path(p).resolve()):
        t38.allowed(x, "input")
    return str(p)


def pairs(items, what):
    out = {}
    for s in items:
        name, _, path = s.partition("=")
        need(name and path and name not in out, f"--{what} wants a new NAME=PATH, not {s!r}")
        out[name] = allowed(path)
    return out


def trained_text(files, policies=False):
    """What the fits were made from: 'sources' of a prepare manifest (its probes were not fitted), else the whole file.
    policies: every file must also name the policies, or a policy seen in training would pass unnoticed."""
    need(files, "no --trained-on file")
    out = []
    for f in files:
        j = json.loads(Path(allowed(f)).read_text())
        out.append(json.dumps(j["sources"] if isinstance(j, dict) and "sources" in j else j))
        need(not policies or "checkpoint_sha256" in out[-1], f"{f} names no policy (checkpoint_sha256); give the json files beside "
                                                            "its training recordings instead")
    text = " ".join(out)
    need('sha256' in text, "the --trained-on files name no sha256")
    return text


def load_models(items, norm_path, sample):
    """{name: (model, draws from its spread?)} and the shared normalizer."""
    import go2_g0_replay as rp
    paths, out, norm = pairs(items, "model"), {}, None
    need(set(sample) <= {*paths, "all"}, f"--sample {sorted(sample)}: not a --model name")
    for name, p in paths.items():
        sd, h, norm, _ = rp.load_model(p, allowed(norm_path), "cpu")
        need(h == H and len(sd.state_heads) > 1, f"{name}: needs history {H} and more than one head")
        draw = name in sample or "all" in sample
        need(not draw or all(x.output_std for x in sd.state_heads), f"{name}: no predicted spread to draw from")
        out[name] = (sd, draw)
    need(out, "no --model")
    return out, norm


def make_heads(sd, gen=None):
    """closed_roll's heads for t38.Stash: (means, disagreement, stop logits). With a generator the returned 'means' are draws from
    each head's Gaussian, so the loop feeds a draw back; the disagreement is always the one of the means."""
    import torch
    from go2_c0_check import ppo_spread

    def heads(xs, xa):
        with torch.no_grad():
            s, a = (torch.from_numpy(np.ascontiguousarray(v)) for v in (xs, xa))
            base, aux = sd.state_base(s, a), sd.auxiliary_base(s, a)
            mean, std = (torch.stack(v) for v in zip(*[h(base, s) for h in sd.state_heads]))
            logits = torch.stack([h(aux, s)[2] for h in sd.auxiliary_heads]).squeeze(-1)
            nxt = mean if gen is None else mean + std * torch.randn(mean.shape, generator=gen)
            return nxt.numpy(), ppo_spread(mean).numpy().astype(np.float64), logits.numpy()
    return heads


def roll(sd, act, eps, starts, last, norm, hist, gen=None, draws=1):
    """The policy alone from every start (episode, first imagined row), `hist` recorded rows of memory.
    -> tilt (deg), disagreement, driving-head stop logit, each [starts, draws x heads, last]."""
    from go2_d2_qualify import tilt_deg
    E, draws, G = len(sd.state_heads), draws if gen is not None else 1, t38.GRAV
    out = [np.empty((len(starts), draws * E, last)) for _ in range(3)]
    for c in range(0, len(starts), CHUNK):
        st = [s for s in starts[c:c + CHUNK] for _ in range(draws)]
        stash = t38.Stash(make_heads(sd, gen))
        X, U = tc.closed_roll(sd, stash, act, eps, st, last, hist)
        drive, cols = np.tile(np.arange(E), len(st)), np.arange(len(st) * E)
        LG = np.stack([g[drive, cols] for g in stash.logits], -1)
        for o, v in zip(out, (tilt_deg(X[..., G] * norm["state_std"][G] + norm["state_mean"][G]), U, LG)):
            o[c:c + CHUNK] = v.reshape(-1, draws * E, last)
    return out


def first_stop(LG):
    """Step (from 1) of the first stop of every copy, 0 = none."""
    stop = t38.stop_rule(LG)
    return np.where(stop.any(-1), stop.argmax(-1) + 1, 0)


# ----------------------------------------------------------------------------- starts

def calm_start(tilt, last, rng, hist=H):
    """First imagined row j of one calm window of an episode, or None. tilt[r] = tilt after step r of the episode."""
    ok = [j for j in range(hist, len(tilt) - last - SURVIVE + 1, STRIDE) if (tilt[j - hist:j + last + SURVIVE] < TILT_CALM).all()]
    return int(rng.choice(ok)) if ok else None


def starts_of(tr, norm, name, rng):
    """Reset starts and calm starts of one recording, and what was left out."""
    import go2_c0_check as gc
    from go2_d2_qualify import tilt_deg
    T = len(tr["done"])
    cut = ~tr["done"][-1]
    tr = dict(tr, done=tr["done"].copy(), time_out=tr["time_out"].copy())      # the end of the recording closes an episode
    tr["done"][-1], tr["time_out"][-1] = True, tr["time_out"][-1] | cut
    eps, has_cmd = gc.episodes_of(tr, norm, name)
    need(has_cmd, f"{name}: no recorded command")
    calm = []
    for i, e in enumerate(eps):
        if e.kind == "time_out":
            G = t38.GRAV
            j = calm_start(tilt_deg(e.S[:, G] * norm["state_std"][G] + norm["state_mean"][G]), LAST, rng)
            if j is not None:
                calm.append((i, j))
    fresh, c = t38.spawn_episodes(tr, eps, norm)
    keep = [e for e in fresh if e.first + LAST <= T]
    return keep, eps, calm, dict(c, too_near_the_end=len(fresh) - len(keep), reset_starts=len(keep), calm_starts=len(calm))


# ----------------------------------------------------------------------------- numbers

def upper(x, n, level=0.95):
    """One-sided exact (Clopper-Pearson) upper limit of a share, x events in n independent starts."""
    if x >= n:
        return 1.0
    logc = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in range(x + 1)]
    lo, hi = x / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(math.exp(a + k * math.log(p) + (n - k) * math.log1p(-p)) for k, a in enumerate(logc)) if 0 < p < 1 else p == 0
        lo, hi = (p, hi) if cdf > 1 - level else (lo, p)
    return hi


def boot_mean(v, cl):
    """Resampled means of v over whole clusters."""
    D, inv = t33.draw(cl, np.random.default_rng(t33.SEED))
    n = D @ np.bincount(inv, minlength=D.shape[1])
    with np.errstate(invalid="ignore"):
        return (D @ np.bincount(inv, v, D.shape[1])) / n


def false_limit(share, pol):
    """How well the false-stop share is known: starts as independent units, then corrected for starts of one policy being alike."""
    n, x, P = len(share), int(math.ceil(share.sum() - 1e-9)), len(set(pol))
    k = 0                                                                     # how many stops still leave the limit at 2 % or less
    while upper(k, n) <= FALSE:
        k += 1
    out = dict(starts=n, policies=P, stops=float(share.sum()), upper=upper(x, n), upper_if_none=upper(0, n),
               needed_with_zero=math.ceil(math.log(0.05) / math.log(1 - FALSE)), most_stops_allowed=k - 1 if k else None,
               policies_only_if_none=1 - 0.05 ** (1 / P))
    p = share.mean()
    if 0 < p < 1 and P > 1:
        out["design_effect"] = max(1.0, float(boot_mean(share, pol).var() / (p * (1 - p) / n)))
        m = max(1, int(n / out["design_effect"]))
        out["upper_clustered"] = upper(min(m, math.ceil(p * m)), m)
    return out


def score(reset, calm, h):
    """reset: fall (real fall step, 0 none), stop [n, copies], policy, changed; calm: stop, policy."""
    hit = lambda s: ((s > 0) & (s <= h)).mean(1)
    real = (reset["fall"] > 0) & (reset["fall"] <= h)
    im, pol = hit(reset["stop"]), reset["policy"]
    r = dict(starts=len(real), falls=int(real.sum()), policies=len(set(pol)), policies_with_falls=len(set(pol[real])),
             falls_after_a_new_command=int((real & reset["changed"]).sum()), real_rate=float(real.mean()) if len(real) else None,
             imagined_rate=float(im.mean()) if len(real) else None, calm_starts=len(calm["stop"]))
    if real.any():
        r.update(shown=float(im[real].mean()), shown_ci=t33.ci(boot_mean(im[real], pol[real])), rate_ratio=float(im.mean() / real.mean()))
    if len(calm["stop"]):
        f = hit(calm["stop"])
        r.update(false=float(f.mean()), limit=false_limit(f, calm["policy"]))
    if r["falls"] < MIN_FALLS or r["policies_with_falls"] < MIN_POLICIES or not r["calm_starts"]:
        r["verdict"] = (f"NOT ENOUGH ({r['falls']} falls of {MIN_FALLS}, {r['policies_with_falls']} policies that fell of {MIN_POLICIES}, "
                        f"{r['calm_starts']} calm starts)")
    else:
        bad = [t for ok, t in ((r["shown"] >= SHOWN, "shows too few falls"), (r["false"] <= FALSE, "too many false stops")) if not ok]
        r["verdict"] = "CONTINUE" if not bad else "STOP: " + ", ".join(bad)
    return r


def best(res, h):
    """The model with the most falls shown among those within the false-stop limit."""
    ok = {n: x["all"][h] for n, x in res.items() if not x["non_finite"] and not x["all"][h]["verdict"].startswith("NOT ENOUGH")
          and x["all"][h]["false"] <= FALSE}
    return max(ok, key=lambda n: ok[n]["shown"]) if ok else None


# ----------------------------------------------------------------------------- run

def run(models, norm, recordings, policies, trained, draws, seed):
    import torch
    import go2_d2_qualify as q
    rows, info = {n: dict(reset=[], calm=[], bad=0) for n in models}, {}
    gens = {n: torch.Generator().manual_seed(seed) if draw else None for n, (_, draw) in models.items()}
    for k, (name, path) in enumerate(recordings.items()):
        tr, meta = q.load(path)
        need(meta.get("push_enabled") is False, f"{name}: the recording has pushes, or does not say")
        need(t38.sha(path) not in trained, f"{name}: a model was trained on this recording")
        meta["checkpoint"] = allowed(policies.get(name) or meta["checkpoint"])
        psha = meta["checkpoint_sha256"]
        act, _ = tc.make_policy(name, tr, meta, norm, "command" in tr, "elu")
        keep, eps, calm, c = starts_of(tr, norm, name, np.random.default_rng([seed, k]))
        floor = float((meta.get("friction_shift") or {}).get("factor") or 1.0)
        info[name] = dict(c, sha256=t38.sha(path), policy=psha[:12], friction=floor, policy_seen_in_training=psha in trained)
        del tr
        X = [t38.Ext(e, min(e.L, 2)) for e in keep]                           # nothing after the first recorded row is read
        fall = np.array([e.L if e.kind == "fall" else 0 for e in keep], int)
        changed = np.array([(np.abs(np.diff(e.feat[:LAST, :2], axis=0)) > 1e-6).any() for e in keep], bool)
        tag = lambda n: dict(policy=np.full(n, psha[:12], object), floor=np.full(n, floor))
        for m, (sd, _) in models.items():
            for kind, ep, st, hist, extra in (("reset", X, [(i, 1) for i in range(len(X))], 1, dict(fall=fall, changed=changed)),
                                              ("calm", eps, calm, H, {})):
                if not st:
                    continue
                tilt, U, LG = roll(sd, act, ep, st, LAST, norm, hist, gens[m], draws)
                stop = first_stop(LG)
                alive = np.arange(1, LAST + 1) <= np.where(stop, stop, LAST)[..., None]
                rows[m]["bad"] += int((~(np.isfinite(tilt) & np.isfinite(U) & np.isfinite(LG)) & alive).sum())
                rows[m][kind].append(dict(stop=stop, **tag(len(st)), **extra))
        print(f"  {name}: {len(X)} reset starts, {(fall > 0).sum()} falls, {len(calm)} calm starts", flush=True)
    need(len({x["sha256"] for x in info.values()}) == len(info), "the same recording was given twice")
    res = {}
    for m, r in rows.items():
        need(r["reset"], "no reset start in any recording")
        cat = lambda v: {k: np.concatenate([x[k] for x in v]) for k in v[0]}
        reset = cat(r["reset"])
        calm = cat(r["calm"]) if r["calm"] else dict(stop=np.zeros((0, 1)), policy=np.array([], object), floor=np.array([]))
        parts = {"all": lambda x: np.ones(len(x["stop"]), bool)}
        parts.update({f"x{f:g}": (lambda x, f=f: x["floor"] == f) for f in np.unique(reset["floor"])})
        cut = lambda x, w: {k: v[w(x)] for k, v in x.items()}
        res[m] = dict(non_finite=r["bad"], **{p: {h: score(cut(reset, w), cut(calm, w), s) for h, s in HORIZONS.items()}
                                              for p, w in parts.items()})
    return res, info


def text(res, info, models, draws):
    pc = lambda v: "n/a" if v is None else f"{100 * v:.1f} %"
    L = ["THE POLICY ALONE IN THE MODEL: real falls shown and false stops (limits: docstring)"]
    seen = [n for n, x in info.items() if x["policy_seen_in_training"]]
    if seen:
        L.append(f"NOTE: a model trained on other recordings of the policy of: {', '.join(seen)}")
    for m, x in res.items():
        L.append(f"== {m}: next state {'DRAWN, ' + str(draws) + ' futures per head' if models[m][1] else 'MEAN'}"
                 + (f"; NON-FINITE in {x['non_finite']} copy-steps: INVALID" if x["non_finite"] else ""))
        for part in (p for p in x if p != "non_finite"):
            for h, r in x[part].items():
                ci = r.get("shown_ci") or (None, None)
                L.append(f"  {part:5s} {h}: {r['falls']} falls of {r['starts']} starts ({r['policies_with_falls']} of {r['policies']} policies fell, "
                         f"{r['falls_after_a_new_command']} after a new command); shown {pc(r.get('shown'))} [{pc(ci[0])}, {pc(ci[1])}]; imagined / real rate "
                         + (f"{r['rate_ratio']:.2f}" if "rate_ratio" in r else "n/a") + f"; false stops {pc(r.get('false'))}"
                         + (f" -> {'INVALID' if x['non_finite'] else r['verdict']}" if part == "all" else ""))
        for h, r in x["all"].items():
            if "limit" in r:
                f = r["limit"]
                L.append(f"  false-stop limit {h}: {f['stops']:.1f} stops in {f['starts']} calm starts. The true share can be up to {pc(f['upper'])} "
                         f"(95 %, one side, if starts are independent)" + (f", {pc(f['upper_clustered'])} with starts of one policy alike"
                         if "upper_clustered" in f else "") + f". With no stop at all it would be {pc(f['upper_if_none'])}; if only the "
                         f"{f['policies']} policies count as independent, {pc(f['policies_only_if_none'])}. To show {pc(FALSE)}: at least "
                         f"{f['needed_with_zero']} independent starts without a stop"
                         + (f"; here at most {f['most_stops_allowed']}." if f["most_stops_allowed"] is not None else "; this set is too small."))
    for h in HORIZONS:
        b = best(res, h)
        any_ = next(iter(res.values()))["all"][h]
        L.append(f"BEST MODEL within the false-stop limit, {h}: " + (f"{b} -> {res[b]['all'][h]['verdict']}" if b else
                 any_["verdict"] if any_["verdict"].startswith("NOT ENOUGH") else "none -> STOP"))
    return "\n".join(L) + "\n"


def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    pa.add_argument("--norm", required=True)
    for f in ("model", "recording"):
        pa.add_argument(f"--{f}", action="append", required=True, metavar="NAME=PATH")
    pa.add_argument("--policy", action="append", default=[], metavar="NAME=PATH", help="policy file of a recording, if it moved")
    pa.add_argument("--trained-on", nargs="+", required=True)
    pa.add_argument("--sample", nargs="+", default=[], metavar="NAME")
    pa.add_argument("--draws", type=int, default=8)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--out", type=Path, required=True)
    a = pa.parse_args(argv)
    try:
        need(not a.out.exists(), f"{a.out} exists")
        allowed(a.out)
        need(a.draws >= 1, "--draws must be 1 or more")
        rec, pol = pairs(a.recording, "recording"), pairs(a.policy, "policy")
        need(set(pol) <= set(rec), "--policy names a recording that is not given")
        models, norm = load_models(a.model, a.norm, a.sample)
        res, info = run(models, norm, rec, pol, trained_text(a.trained_on), a.draws, a.seed)
    except (Refuse, tc.Infeasible) as e:
        print(f"ALONE: REFUSED: {e}")
        return 2
    t = text(res, info, models, a.draws)
    a.out.mkdir(parents=True)
    (a.out / "alone.json").write_text(json.dumps(dict(
        results=res, recordings=info, models={n: dict(path=p, sha256=t38.sha(p), sampled=models[n][1]) for n, p in pairs(a.model, "model").items()},
        norm_sha256=t38.sha(a.norm), draws=a.draws, seed=a.seed, tool_sha256=t38.sha(__file__)), indent=1, default=float))
    (a.out / "alone.txt").write_text(t)
    print(t, end="")
    return 1 if any(x["non_finite"] for x in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
