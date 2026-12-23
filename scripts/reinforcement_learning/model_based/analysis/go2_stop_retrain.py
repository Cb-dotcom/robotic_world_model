#!/usr/bin/env python3
"""A4 option 1 (Charbel, 22 Nov 2026): retrain ONLY the stop (termination) layers of the D2 model.

Frozen: both GRU trunks, the state heads, the contact heads. Each head's termination MLP (256 -> 128 -> 1) is
fine-tuned from its current weights on the features of its own frozen auxiliary trunk, teacher forced with memory
from the start of each training segment (the D2 training data: data/segments; never the probes or the calibration
recording). Loss: BCE with logits and pos_weight w; Adam lr 1e-3; 2000 steps of 4096 rows sampled uniformly; seed =
head index (all fixed before the run).
Candidates w in (1, 10, 30, 100). Selection on the independent calibration recording (0.30 friction, seed 914):
detection = share of (fall, head) pairs with a stop (logit > 0) in the last 11 rows; false stops = share of
(surviving episode, head) pairs with a stop on any row; memory from the episode start. Rule (A4 §3): the candidate
with the highest detection among those with false stops <= 0.10 (tie: the smaller w). None -> option 1 fails.
The chosen layers are written into a copy of the D2 checkpoint; Q1-Q3 then run ONCE on the fresh probe (seed 913)
with the unchanged qualifier.

--label-lookahead N (model 3a of job 4, 23 Dec 2026; default 1 = the label, draws and numbers above)
  The fall label is spread: each of the last N rows of an episode that ends in a fall gets target 1/N, every other row 0, so
  the targets of one long fall still add up to 1. An episode with n < N rows has n targets of 1/N (row 0 is never a target).
  Why here and not in the trainer: go2_t16_horizon_pilot.py freezes the stop branch and does not run it, so a label option
  there would change nothing. This script is the only place of the pipeline where a stop label reaches a weight.
  With N > 1 the only candidate is w = 1: a weight w multiplies the predicted odds by w, and the expected number of drawn
  stops would no longer be the number of falls. A stop above 0.5 is then practically impossible (the target is 1/N), so
  such a model is only useful with drawn stops (go2_drawn_stops.py).
  Source of the rule (read, reimplemented, no code copied):
    github.com/leggedrobotics/robotic_world_model, tag v2.0 (1a603a12451e), read at 7def2036ef1a:
      tasks/velocity/rwm.py label_targets; label_lookahead=64 in the ANYmal D config, 1 in the G1 config
    github.com/leggedrobotics/rsl_rl_rwm, tag rwm-v2.0, read at 611be01fd379: recurrent_dynamics.py compute_loss (labels after
      an episode end count as 0), mbpo_ppo.py _imagine (the stop is drawn from the probability)
    Licence: robotic_world_model BSD-3-Clause, (c) 2026 Chenhao Li; rsl_rl_rwm (c) 2026 ETH Zurich and NVIDIA, see its LICENSE.
  Difference that stays: they train memory and label layers together on 8-step forecasts; here the memory is frozen and only
  the last layers learn, on recorded states.
Open point: w = 1 for N > 1 is the simplest reading of their rule, not part of the order.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MB = HERE.parent
for p in (str(HERE), str(MB)):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_g0_replay as rp  # noqa: E402
from go2_d2_qualify import probe_episodes  # noqa: E402
from pre_reset_transitions import sha256, validate_trace  # noqa: E402

WEIGHTS = (1.0, 10.0, 30.0, 100.0)
STEPS, BATCH, LR, LAST = 2000, 4096, 1e-3, 11
DETECT_MIN_NOTE, FALSE_STOP_MAX = 0.5, 0.10


@torch.no_grad()
def features(sd, S, A, device):
    """Auxiliary-trunk features [L-1, hidden] for target rows 1..L-1 (memory from row 0)."""
    x = torch.cat([torch.from_numpy(S[:-1]), torch.from_numpy(A[1:])], dim=-1).unsqueeze(0).to(device)
    out, _ = sd.auxiliary_base.memory.rnn(x)
    return out[0]


def spread_label(y, n):
    """Fall label of one episode (0/1 per row) spread over the last n rows, the fall row included: 1/n each."""
    if (y[:-1] > 0.5).any():
        raise ValueError("a fall before the last row: the segment is not one episode")
    out = np.zeros(len(y), np.float32)
    if y[-1] > 0.5:
        out[-n:] = 1.0 / n
    return out


def training_set(sd, seg_root, norm, device, lookahead=1):
    from fit_world_model_go2_pilot_segments import read_segments
    segs, _, _ = read_segments(seg_root, 45, 12, 0, 8, 1)
    F, Y = [], []
    for name, _, data, envs in segs:
        if len(data) < 2:
            continue
        S = ((data[:, :45] - norm["state_mean"]) / norm["state_std"]).astype(np.float32)
        A = ((data[:, 45:57] - norm["action_mean"]) / norm["action_std"]).astype(np.float32)
        F.append(features(sd, S, A, device))
        if lookahead > 1 and envs != 1:
            raise ValueError(f"{name}: a spread label needs one episode per segment")
        y = data[:, -1] > 0.5 if lookahead == 1 else spread_label(data[:, -1], lookahead)
        Y.append(torch.from_numpy(y[1:].astype(np.float32)).to(device))
    return torch.cat(F), torch.cat(Y)


def train(layers, F, Y, w, seed, steps=STEPS, batch=BATCH, lr=LR):
    layers = copy.deepcopy(layers).train()
    for p in layers.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(layers.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(w), device=F.device))
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(F), (batch,), generator=g).to(F.device)
        loss = loss_fn(layers(F[idx]).squeeze(-1), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return layers.eval()


@torch.no_grad()
def score(layer_sets, eps, sd, device):
    """layer_sets: per head; returns detection and false-stop shares (mean over pairs) and per head."""
    det, fs = [], []
    for ep in eps:
        if ep.L < 2:
            continue
        f = features(sd, ep.S, ep.A, device)
        lg = torch.stack([L(f).squeeze(-1) for L in layer_sets]).cpu().numpy()      # [E, L-1] for rows 1..L-1
        if ep.kind == "fall":
            det.append((lg[:, max(0, lg.shape[1] - LAST):] > 0).any(1))
        elif ep.kind == "time_out":
            fs.append((lg > 0).any(1))
    det, fs = np.array(det), np.array(fs)
    return dict(detection=float(det.mean()), false_stop=float(fs.mean()), falls=int(len(det)), surviving=int(len(fs)),
                detection_per_head=[float(x) for x in det.mean(0)], false_stop_per_head=[float(x) for x in fs.mean(0)])


def choose(results):
    ok = [(r["detection"], -r["w"], r) for r in results if r["false_stop"] <= FALSE_STOP_MAX]
    return max(ok, key=lambda t: (t[0], t[1]))[2] if ok else None


def write_checkpoint(wm, out, layer_sets, w, provenance):
    ck = torch.load(wm, map_location="cpu", weights_only=False)
    sdict = ck["system_dynamics_state_dict"]
    for h, L in enumerate(layer_sets):
        new = {f"auxiliary_heads.{h}.termination_layers.{k}": v.detach().cpu() for k, v in L.state_dict().items()}
        missing = [k for k in new if k not in sdict]
        if missing:
            raise KeyError(f"checkpoint lacks {missing[:2]}")
        sdict.update(new)
    ck["provenance"] = dict(ck.get("provenance", {}), **provenance, stop_retrain_pos_weight=float(w))
    with Path(out).open("xb") as f:
        torch.save(ck, f)


def run(wm, norm_path, seg_root, calibration, out, device="cpu", steps=STEPS, weights=WEIGHTS, model_name="d2s_wm_seed2.pt",
        lookahead=1):
    if lookahead < 1:
        raise ValueError("lookahead must be at least 1")
    if lookahead > 1:
        weights = (1.0,)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    torch.manual_seed(0)
    sd, H, norm, _ = rp.load_model(wm, norm_path, device)
    for p in sd.parameters():
        p.requires_grad_(False)
    F, Y = training_set(sd, seg_root, norm, device, lookahead)
    with np.load(calibration, allow_pickle=False) as z:
        meta = validate_trace(z)
        tr = {k: z[k] for k in z.files if k != "metadata"}
    cal = probe_episodes(tr, norm)
    heads = [h.termination_layers for h in sd.auxiliary_heads]
    results, trained = [], {}
    base = score(heads, cal, sd, device)
    for w in weights:
        sets = [train(L, F, Y, w, seed=h, steps=steps) for h, L in enumerate(heads)]
        r = dict(w=w, **score(sets, cal, sd, device))
        results.append(r)
        trained[w] = sets
        print(f"[option1] w={w:g}: detection {r['detection']:.3f}, false stops {r['false_stop']:.3f} "
              f"({r['falls']} falls, {r['surviving']} surviving; calibration seed 914)", flush=True)
    best = choose(results)
    rec = dict(protocol="A4 option 1: stop-layer retraining on the frozen auxiliary trunk", wm_sha256=sha256(wm),
               calibration_sha256=sha256(calibration), calibration_friction=(meta.get("friction_shift") or {}).get("factor"),
               training_rows=int(len(Y)), training_positive_rows=int((Y > 0).sum().item()), steps=steps, batch=BATCH, lr=LR,
               unchanged_model_on_calibration=base, candidates=results, chosen_w=None if best is None else best["w"],
               analysis_sha256=sha256(__file__))
    if lookahead > 1:
        rec["label_lookahead"] = lookahead
    if best is not None:
        path = out / model_name
        write_checkpoint(wm, path, trained[best["w"]], best["w"],
                         dict(stop_retrain="A4 option 1 (22 Nov 2026)", stop_retrain_from_sha256=sha256(wm),
                              stop_retrain_calibration_sha256=sha256(calibration),
                              **({"stop_retrain_label_lookahead": lookahead} if lookahead > 1 else {})))
        rec["model"], rec["model_sha256"] = str(path), sha256(path)
    rec["wall_s"] = time.time() - t0
    (out / "option1.json").write_text(json.dumps(rec, indent=1, default=float))
    print(f"[option1] unchanged model on the calibration set: detection {base['detection']:.3f}, false stops "
          f"{base['false_stop']:.3f}", flush=True)
    print(f"[option1] chosen w: {rec['chosen_w']} -> " + ("model written" if best else "NO CANDIDATE (option 1 fails)"),
          flush=True)
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wm", type=Path, required=True)
    p.add_argument("--norm", type=Path, required=True)
    p.add_argument("--segments", type=Path, required=True, help="the D2 training segments (data/segments)")
    p.add_argument("--calibration", type=Path, required=True, help="the independent calibration recording (seed 914)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--model-name", default="d2s_wm_seed2.pt", help="file name of the retrained model in --out")
    p.add_argument("--label-lookahead", type=int, default=1, help="spread each fall label over this many rows (3a: 64)")
    a = p.parse_args(argv)
    rec = run(a.wm, a.norm, a.segments, a.calibration, a.out, a.device, model_name=a.model_name, lookahead=a.label_lookahead)
    return 0 if rec["chosen_w"] is not None else 6


if __name__ == "__main__":
    sys.exit(main())
