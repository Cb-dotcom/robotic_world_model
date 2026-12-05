#!/usr/bin/env python3
"""T16 late-stop replay (5 Dec 2026, #16). Exploratory, read-only, CPU; trains nothing, changes no input.

T16's qualifier (go2_d2_qualify.py) failed Q1c: warm-rollout survival to step 100 on the round-0 withheld nominal s2
episodes was 0.937 (< 0.95, mean of 5 heads). Every head survives to step 50; heads 1 and 4 (1-based) carry most
stops. The fitted model before the stop-layer retrain already missed (0.940), so the question is:
at a head's first stop, had its predicted motion drifted into a fall-like state, or does its stop head fire on
walking states?

A. Rebuild the qualifier's warm rollouts exactly (same episodes and starts, K 100, H recorded steps of history,
   recorded s2 actions) and require the survival to match the saved d2_qualify.json.
B. At the first stop of each chosen head on each start: the steps before it - tilt, roll/pitch rate |w_xy|,
   base velocity xy, stop probability - for the stopping head, the recorded rows, and the heads of the same start
   that survive all K steps.
C. Forced replay: the same warm history, then the RECORDED state at every step (recorded actions as before),
   memory carried from the warm start. Same rows, every head's stop probability.
   Self-check: step 1 has identical inputs in B and C, so its stop probabilities must match.

Reading, fixed before the run (per first-stop event of a chosen head, stop at step m):
  stop_head : on recorded states the same head stops at some step <= m + 5  (the stop persists on walking states)
  drift     : not stop_head, and the head's mean error over steps m-5..m-1 is > 5 deg tilt or > 0.40 m/s base
              velocity xy (the Q1b step-50 bars)   (motion error grew and recorded states remove the stop)
  unclear   : neither.
Pooled over the chosen heads, a class with >= 2/3 of the events dominates; otherwise the result is "mixed".
T16 stays a failed qualification whatever this shows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
MB = HERE.parent
for p in (str(HERE), str(MB)):
    if p not in sys.path:
        sys.path.insert(0, p)

GROUPS = dict(v=slice(0, 3), omega=slice(3, 6), g=slice(6, 9), q=slice(9, 21), qdot=slice(21, 33), tau=slice(33, 45))
HORIZONS = ((1, 10), (11, 25), (26, 50), (51, 100))
TILT_BAR, VXY_BAR, PERSIST, PRE = 5.0, 0.40, 5, 5


def tilt_deg(g):
    g = np.asarray(g, np.float64)
    return np.degrees(np.arccos(np.clip(-g[..., 2] / np.maximum(np.linalg.norm(g, axis=-1), 1e-9), -1.0, 1.0)))


def first_stop(stop):
    """stop [n, E, K] bool -> first stop step (1-based) [n, E]; K + 1 if none."""
    return np.where(stop.any(-1), stop.argmax(-1) + 1, stop.shape[-1] + 1)


def motion(raw):
    """raw states [..., 45] -> dict of tilt (deg), |w_xy| (rad/s), velocity xy [..., 2]."""
    return dict(tilt=tilt_deg(raw[..., GROUPS["g"]]), wxy=np.linalg.norm(raw[..., 3:5], axis=-1), vxy=raw[..., 0:2])


def classify(forced_stop, tilt_err, vxy_err):
    if forced_stop:
        return "stop_head"
    if tilt_err > TILT_BAR or vxy_err > VXY_BAR:
        return "drift"
    return "unclear"


def analyse(P, Pf, PRn, RECn, norm, heads, window=20):
    """Pure numpy part.

    P, Pf  [n, E, K]      stop probabilities: own-prediction rollout (B) and forced replay (C)
    PRn    [n, E, K, 45]  driving head's predicted state at each step (normalized); step k predicts row j0 + k - 1
    RECn   [n, K, 45]     recorded rows j0 .. j0 + K - 1 (normalized)
    heads  0-based head indices to explain
    """
    n, E, K = P.shape
    sd, mu = norm["state_std"], norm["state_mean"]
    pr, rec = PRn * sd + mu, RECn * sd + mu
    Mp, Mr = motion(pr), motion(rec)
    tilt_err = np.abs(Mp["tilt"] - Mr["tilt"][:, None])                                    # [n, E, K]
    vxy_err = np.linalg.norm(Mp["vxy"] - Mr["vxy"][:, None], axis=-1)
    wxy_err = np.abs(Mp["wxy"] - Mr["wxy"][:, None])
    comp = {g: np.sqrt(((PRn[..., s] - RECn[:, None, :, s]) ** 2).mean(-1)) for g, s in GROUPS.items()}
    f, ff = first_stop(P > 0.5), first_stop(Pf > 0.5)
    survive = f > K                                                                         # [n, E]
    nanmean = lambda a: float(np.nanmean(a)) if np.size(a) and not np.all(np.isnan(a)) else float("nan")

    events = []
    for h in heads:
        for s in np.flatnonzero(f[:, h] <= K):
            m = int(f[s, h])
            pre = slice(max(0, m - 1 - PRE), m - 1)                                       # steps m-5 .. m-1
            win = slice(max(0, m - 1 - window), m)                                         # steps m-W .. m
            alive = np.flatnonzero(survive[s])
            ev = dict(start=int(s), head=h + 1, stop_step=m, surviving_heads=[int(a) + 1 for a in alive],
                      forced_first_stop=int(ff[s, h]) if ff[s, h] <= K else None,
                      forced_stop=bool(ff[s, h] <= min(m + PERSIST, K)),
                      pre_tilt_err=nanmean(tilt_err[s, h, pre]), pre_vxy_err=nanmean(vxy_err[s, h, pre]),
                      pre_wxy_err=nanmean(wxy_err[s, h, pre]),
                      pre_tilt_err_alive=nanmean(tilt_err[s, alive][:, pre]) if len(alive) else float("nan"),
                      pre_vxy_err_alive=nanmean(vxy_err[s, alive][:, pre]) if len(alive) else float("nan"),
                      pre_wxy_err_alive=nanmean(wxy_err[s, alive][:, pre]) if len(alive) else float("nan"),
                      tilt_pred_at_stop=float(Mp["tilt"][s, h, m - 1]), tilt_rec_at_stop=float(Mr["tilt"][s, m - 1]),
                      wxy_pred_at_stop=float(Mp["wxy"][s, h, m - 1]), wxy_rec_at_stop=float(Mr["wxy"][s, m - 1]),
                      p_forced_at_stop=float(Pf[s, h, m - 1]), p_forced_max_to_stop=float(Pf[s, h, :m].max()),
                      pre_comp={g: nanmean(c[s, h, pre]) for g, c in comp.items()},
                      pre_comp_alive={g: (nanmean(c[s, alive][:, pre]) if len(alive) else float("nan"))
                                      for g, c in comp.items()},
                      trace=dict(steps=list(range(win.start + 1, win.stop + 1)),
                                 tilt_pred=Mp["tilt"][s, h, win].round(3).tolist(),
                                 tilt_rec=Mr["tilt"][s, win].round(3).tolist(),
                                 tilt_alive=(Mp["tilt"][s, alive][:, win].mean(0).round(3).tolist() if len(alive) else None),
                                 wxy_pred=Mp["wxy"][s, h, win].round(4).tolist(), wxy_rec=Mr["wxy"][s, win].round(4).tolist(),
                                 vxy_err=vxy_err[s, h, win].round(4).tolist(),
                                 vxy_err_alive=(vxy_err[s, alive][:, win].mean(0).round(4).tolist() if len(alive) else None),
                                 p=P[s, h, win].round(4).tolist(), p_forced=Pf[s, h, win].round(4).tolist(),
                                 p_alive=(P[s, alive][:, win].max(0).round(4).tolist() if len(alive) else None)))
            ev["class"] = classify(ev["forced_stop"], ev["pre_tilt_err"], ev["pre_vxy_err"])
            events.append(ev)

    def horizon_table(mask_stopped):
        """Normalized RMSE per state group and horizon bin: stopped copies (steps before their stop) vs surviving."""
        out = {}
        steps = np.arange(1, K + 1)
        before = steps[None, None, :] < f[..., None]                                         # [n, E, K]
        for a, b in HORIZONS:
            if b > K:
                continue
            inbin = (steps >= a) & (steps <= b)
            ms = mask_stopped[..., None] & before & inbin
            ma = survive[..., None] & inbin
            out[f"{a}-{b}"] = {g: dict(stopped=nanmean(np.where(ms, c, np.nan)), surviving=nanmean(np.where(ma, c, np.nan)),
                                       n_stopped_copies=int(ms.any(-1).sum()))
                               for g, c in comp.items()}
        return out

    chosen = np.zeros((n, E), bool)
    chosen[:, heads] = True
    counts = {c: sum(e["class"] == c for e in events) for c in ("stop_head", "drift", "unclear")}
    total = len(events)
    dom = next((c for c, k in counts.items() if total and k >= 2 * total / 3), "mixed" if total else None)
    med = lambda key: float(np.nanmedian([e[key] for e in events])) if events else float("nan")
    per_head = {}
    for h in heads:
        eh = [e for e in events if e["head"] == h + 1]
        per_head[str(h + 1)] = dict(events=len(eh), **{c: sum(e["class"] == c for e in eh) for c in counts},
                                    stop_step_quartiles=(np.percentile([e["stop_step"] for e in eh], [25, 50, 75]).tolist()
                                                         if eh else None))
    summary = dict(
        starts=n, heads=E, K=K, chosen_heads=[h + 1 for h in heads],
        rollout_survival_K=[float(x) for x in survive.mean(0)],
        forced_survival_K=[float(x) for x in (ff > K).mean(0)],
        events=total, classes=counts, dominant=dom, per_head=per_head,
        median_pre=dict(tilt_err=med("pre_tilt_err"), tilt_err_alive=med("pre_tilt_err_alive"),
                        vxy_err=med("pre_vxy_err"), vxy_err_alive=med("pre_vxy_err_alive"),
                        wxy_err=med("pre_wxy_err"), wxy_err_alive=med("pre_wxy_err_alive"),
                        tilt_pred_at_stop=med("tilt_pred_at_stop"), tilt_rec_at_stop=med("tilt_rec_at_stop"),
                        wxy_pred_at_stop=med("wxy_pred_at_stop"), wxy_rec_at_stop=med("wxy_rec_at_stop"),
                        p_forced_at_stop=med("p_forced_at_stop")),
        median_pre_comp={g: dict(stopping=float(np.nanmedian([e["pre_comp"][g] for e in events])) if events else float("nan"),
                                 surviving=float(np.nanmedian([e["pre_comp_alive"][g] for e in events])) if events else float("nan"))
                         for g in GROUPS},
        horizons=horizon_table(chosen & ~survive))
    return summary, events


def text(summary, meta):
    s, m = summary, summary["median_pre"]
    L = [f"T16 late-stop replay (exploratory; reading fixed in the script). model {meta['wm_name']} ({meta['wm_sha256'][:12]})",
         f"reproduced qualifier survival to {s['K']}: {meta['repro']}; step-1 self-check (rollout == forced): {meta['step1']}",
         f"starts {s['starts']}; rollout survival to {s['K']} per head " + ", ".join(f"{x:.3f}" for x in s["rollout_survival_K"]),
         "forced replay (recorded states) survival per head " + ", ".join(f"{x:.3f}" for x in s["forced_survival_K"]),
         f"first-stop events of heads {s['chosen_heads']}: {s['events']}; classes {s['classes']} -> dominant: {s['dominant']}"]
    for h, d in s["per_head"].items():
        L.append(f"  head {h}: {d['events']} events (stop_head {d['stop_head']}, drift {d['drift']}, unclear {d['unclear']}); "
                 f"stop step quartiles {d['stop_step_quartiles']}")
    L += ["median over steps m-5..m-1, stopping head vs surviving heads of the same start:",
          f"  tilt error {m['tilt_err']:.2f} vs {m['tilt_err_alive']:.2f} deg; vxy error {m['vxy_err']:.3f} vs "
          f"{m['vxy_err_alive']:.3f} m/s; |w_xy| error {m['wxy_err']:.3f} vs {m['wxy_err_alive']:.3f} rad/s",
          f"  at the stop step: predicted tilt {m['tilt_pred_at_stop']:.2f} deg (recorded {m['tilt_rec_at_stop']:.2f}); "
          f"predicted |w_xy| {m['wxy_pred_at_stop']:.3f} (recorded {m['wxy_rec_at_stop']:.3f}); forced p {m['p_forced_at_stop']:.3f}",
          "  normalized RMSE by state group (stopping / surviving): " +
          ", ".join(f"{g} {d['stopping']:.2f}/{d['surviving']:.2f}" for g, d in s["median_pre_comp"].items()),
          "normalized RMSE by horizon, stopped copies (before their stop) / surviving copies:"]
    for b, d in s["horizons"].items():
        L.append(f"  steps {b}: " + ", ".join(f"{g} {x['stopped']:.2f}/{x['surviving']:.2f}" for g, x in d.items()))
    return "\n".join(L) + "\n"


def run(wm, norm_path, round0, r0_withheld, saved_qualify, out, heads=(0, 3), K=100, start_every=50, window=20,
        device="cpu"):
    import torch
    import go2_g0_replay as rp
    from go2_d2_qualify import load
    from pre_reset_transitions import sha256

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    torch.set_num_threads(8)
    sd, H, norm, _ = rp.load_model(wm, norm_path, device)
    tr0, _ = load(round0)
    held = rp.heldout(tr0, r0_withheld, 0.1, 101)
    walk = [rp.Episode(tr0, h, norm) for h in held if h["kind"] != "fall"]
    starts = [(i, j) for i, ep in enumerate(walk) for j in range(H, ep.L - K + 1, start_every)]
    P, _, kept = rp.rollouts(sd, walk, starts, K, H, "warm", device, keep=tuple(range(1, K + 1)))

    saved = json.loads(Path(saved_qualify).read_text())["results"]["walking"]["warm_rollouts"]
    got = rp.survival(P > 0.5, rp.SURVIVAL_AT)
    if saved["starts"] != len(starts) or any(not np.allclose(got[k], saved["survival"][k], atol=1e-9) for k in saved["survival"]):
        raise SystemExit(f"rollouts do not reproduce {saved_qualify}: {got.get(str(K))} vs {saved['survival'].get(str(K))}")

    E, n = len(sd.state_heads), len(starts)
    rep = lambda a: torch.from_numpy(np.repeat(a, E, axis=0)).to(device)
    drive, cols = torch.arange(E, device=device).repeat(n), torch.arange(n * E, device=device)
    Pf = np.empty((n, E, K), np.float32)
    with torch.no_grad():
        xs = rep(np.stack([walk[i].S[j - H:j] for i, j in starts]))
        xa = rep(np.stack([walk[i].A[j - H + 1:j + 1] for i, j in starts]))
        sd.reset()
        for k in range(K):
            _, logits = rp.all_heads(sd, xs, xa)
            Pf[:, :, k] = torch.sigmoid(logits[drive, cols]).view(n, E).cpu().numpy()
            if k + 1 < K:                                          # recorded row j0 + k, recorded action j0 + k + 1
                xs = rep(np.stack([walk[i].S[j + k:j + k + 1] for i, j in starts]))
                xa = rep(np.stack([walk[i].A[j + k + 1:j + k + 2] for i, j in starts]))
        sd.reset()
    step1 = float(np.abs(Pf[:, :, 0] - P[:, :, 0]).max())
    if step1 > 1e-5:
        raise SystemExit(f"step-1 self-check failed: max |p_rollout - p_forced| {step1:.2e}")

    PRn = np.stack([kept[k] for k in range(1, K + 1)], axis=2)                                 # [n, E, K, 45]
    RECn = np.stack([np.stack([walk[i].S[j + k] for k in range(K)]) for i, j in starts])        # [n, K, 45]
    summary, events = analyse(P, Pf, PRn, RECn, norm, list(heads), window)
    meta = dict(wm_name=Path(wm).name, wm_sha256=sha256(wm), normalizer_sha256=sha256(norm_path), round0_sha256=sha256(round0),
                saved_qualify=str(saved_qualify), repro=f"yes ({np.mean(got[str(K)]):.4f})", step1=f"max diff {step1:.1e}",
                episodes=len(walk), H=H, start_every=start_every, analysis_sha256=sha256(__file__))
    txt = text(summary, meta)
    (out / "late_stops.json").write_text(json.dumps(dict(meta=meta, summary=summary, events=events,
                                                         wall_s=time.time() - t0), indent=1, default=float))
    (out / "late_stops.txt").write_text(txt)
    print(txt, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wm", type=Path, required=True)
    p.add_argument("--norm", type=Path, required=True)
    p.add_argument("--round0", type=Path, required=True)
    p.add_argument("--r0-withheld", type=Path, required=True)
    p.add_argument("--saved-qualify", type=Path, required=True, help="the qualifier's d2_qualify.json for this model")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--heads", type=int, nargs="+", default=[1, 4], help="1-based heads to explain")
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    run(a.wm, a.norm, a.round0, a.r0_withheld, a.saved_qualify, a.out, heads=[h - 1 for h in a.heads],
        window=a.window, device=a.device)


if __name__ == "__main__":
    main()
