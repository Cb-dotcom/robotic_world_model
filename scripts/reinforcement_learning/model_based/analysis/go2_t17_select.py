#!/usr/bin/env python3
"""T17 (#17) selection writer: which pool data does each arm add to D6b's training data? CPU; no GPU stage.

Pool = the E22 training episodes (not withheld) of the T16 fit recordings, after go2_t17_pool_check.py PASS.
Unit = one BLOCK: B consecutive rows of one episode as the T16 / D6b preparation writes it (a physical reset row with
0 N m torque in front of an episode that starts at a reset, then next_state | action | contact | end flag rows), cut
from the episode's first row with stride B (no overlap; the rest of the episode is not a candidate). The fitter takes
every stride-1 window of a segment, so one block = B - seq_len + 1 complete windows (B = 80: 41), with no termination
before a block's last row. Equal blocks per arm => equal windows per arm, exactly.

Arms (selection only; the fit is identical):
  uniform      K blocks uniformly without replacement, numpy default_rng(seed)
  curriculum   top K by difficulty d = max over the block's rows of max(tilt / 30 deg, tilt rate / 17.47 deg/s),
               recorded states, model-free (T15's current tilt + rotation cue and its calibrated scales)
  uncertainty  top K by D6b's disagreement (stock; or the #10 fixed perturbation with --perturb-scale): teacher forced from the block's first row (zero memory), the std over
               the five heads of each predicted normalized state (unbiased, as the library), mean over the 45 dims, mean
               over the predicted rows that have >= 32 rows of history (rows H..B-1 of the block)
Ties: the lower candidate index first (stable). Selected blocks go to ONE multi-env segment file t17_sel.csv
(steps = B, num_envs = K) next to symlinks of every D6b segment; startup.json = D6b's unchanged (selected blocks are
standard windows), so the startup sampling is the same in every arm.

Subcommands:
  candidates   --t16-out --pool-check --block B --out DIR         -> candidates.npz + candidates.json
  disagreement --candidates DIR --wm D6b --norm D2 --out FILE.npz  (torch)
  select       --candidates DIR --arm A --k K --seed S [--disagreement FILE] --base-data D6B_DATA --out DIR
  compare      SELECTION_DIR ... --out FILE.json                   Jaccard of block sets and composition per arm
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

AN = Path(__file__).resolve().parent
for p in (str(AN.parent), str(AN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import go2_d8_prepare as d8p  # noqa: E402
import go2_round0_prepare as prep  # noqa: E402
import go2_startup_prepare as sp  # noqa: E402
import go2_t16_launch as t16  # noqa: E402
from pre_reset_transitions import sha256, validate_trace  # noqa: E402

TILT_DEG, RATE_DEG_S = 30.0, 17.47        # T15's shared cue rule (decisions-log 3 Dec; t15-replay fae6d2d)
ARMS = ("uniform", "curriculum", "uncertainty")
E22 = dict(frac=0.1, seed=101)
CAND_KEYS = ("rec", "env", "first", "offset", "stage", "friction", "startup", "fall", "to_end", "difficulty")


# ---------------------------------------------------------------- physics (as t15-replay uncertainty_replay /
# uncertainty_followups; shortcut: copied because that branch is not merged here, move to one module when it is)
def tilt_deg(g):
    return np.degrees(np.arctan2(np.linalg.norm(g[..., :2], axis=-1), -g[..., 2]))


def tilt_rate(g, w, dt=1e-3):
    """d tilt / dt (deg/s) when the body turns with angular velocity w (body frame): g_dot = g x w."""
    return (tilt_deg(g + dt * np.cross(g, w)) - tilt_deg(g)) / dt


def kin_gravity(g, w, t):
    """Body-frame gravity after t s at constant body angular velocity w (Rodrigues)."""
    wn = np.linalg.norm(w, axis=-1, keepdims=True)
    k, th = -w / np.maximum(wn, 1e-12), wn * t
    return g * np.cos(th) + np.cross(k, g) * np.sin(th) + k * (k * g).sum(-1, keepdims=True) * (1 - np.cos(th))


def cue(states):
    """T15's cue_now on physical states [..., 45]: max(tilt / 30 deg, tilt rate / 17.47 deg/s)."""
    s = np.asarray(states, np.float64)
    return np.maximum(tilt_deg(s[..., 6:9]) / TILT_DEG, np.abs(tilt_rate(s[..., 6:9], s[..., 3:6])) / RATE_DEG_S)


# ---------------------------------------------------------------- pool
def pool_recordings(t16_out, pool_check):
    """[(tag, stage k, friction, path, withheld [(env, first, last)])] of the fit recordings, after the pool check
    PASS: each file's sha256 must equal the checked one and each withheld list must follow the E22 rule."""
    t16_out = Path(t16_out)
    pc = json.loads(Path(pool_check).read_text())
    if not pc.get("ok"):
        raise ValueError(f"{pool_check}: the pool check did not pass")
    man = json.loads((t16_out / "launch_manifest.json").read_text())
    if man["head"] != pc["t16_head"]:
        raise ValueError("the pool check was run on another T16 launch")
    checked = pc["checks"]["files"]["recordings"]
    pm_path = t16_out / "prepare" / "data" / "manifest.json"
    if json.loads((t16_out / "status" / "prepare.json").read_text())["outputs"].get(
            "prepare/data/manifest.json") != sha256(pm_path):
        raise ValueError(f"{pm_path} differs from the T16 prepare record")
    pm_out = json.loads(pm_path.read_text()).get("outputs", {})
    out = []
    for tag, k, f, _, _, kind in t16.recordings(man["settings"]):
        if kind != "fit":
            continue
        path = t16_out / "record" / f"{tag}.npz"
        if sha256(path) != checked[tag]:
            raise ValueError(f"{path} differs from the checked recording")
        wpath = t16_out / "prepare" / "data" / tag / "withheld.json"
        if pm_out.get(f"{tag}_withheld_sha256") != sha256(wpath):
            raise ValueError(f"{wpath} differs from the T16 prepare manifest")
        held = [(d["env"], d["first"], d["last"]) for d in json.loads(wpath.read_text())]
        out.append((tag, k, f, path, held))
    return out


def load_trace(path):
    with np.load(path, allow_pickle=False) as z:
        validate_trace(z)
        return {k: z[k] for k in z.files if k != "metadata"}


def check_e22(trace, held):
    eps = prep.episodes(trace["done"])
    want = sorted((eps[i][0], eps[i][1], eps[i][2]) for i in prep.withheld_set(eps, E22["frac"], E22["seed"]))
    if sorted(held) != want:
        raise ValueError("withheld.json does not follow the E22 rule on this recording")


def episode_rows(trace, n, s, e):
    """(rows, has_reset): the rows the T16 preparation writes for this episode (reset torque 'zero')."""
    rows = prep.rows_of(trace, n, s, e)
    has_reset = int(trace["episode_step"][s, n]) == 1
    if has_reset:
        rows = np.concatenate([sp.reset_row(trace, n, s, "zero")[None], rows], axis=0)
    return rows.astype(np.float32), has_reset


def training_episodes(trace, held):
    held = set(held)
    term, tout = trace["terminated"], trace["time_out"]
    for n, s, e, finished in prep.episodes(trace["done"]):
        if (n, s, e) not in held:
            yield n, s, e, bool(finished and term[e, n] and not tout[e, n])


def candidates(t16_out, pool_check, block):
    seq = prep.seq_len_from_config()
    if block < seq:
        raise ValueError(f"block {block} < seq_len {seq}")
    cols = {k: [] for k in CAND_KEYS}
    recs = []
    for i, (tag, k, f, path, held) in enumerate(pool_recordings(t16_out, pool_check)):
        tr = load_trace(path)
        check_e22(tr, held)
        recs.append(dict(tag=tag, stage=k, friction=f, path=str(path), sha256=sha256(path)))
        for n, s, e, fall in training_episodes(tr, held):
            rows, has_reset = episode_rows(tr, n, s, e)
            for off in range(0, len(rows) - block + 1, block):
                b = rows[off:off + block]
                for key, v in zip(CAND_KEYS, (i, n, s, off, k, f, has_reset and off == 0, fall,
                                              len(rows) - off - block, float(cue(b[:, :45]).max()))):
                    cols[key].append(v)
    dtypes = dict(rec=np.int16, env=np.int16, first=np.int32, offset=np.int32, stage=np.int16, friction=np.float32,
                  startup=bool, fall=bool, to_end=np.int32, difficulty=np.float64)
    return {k: np.asarray(v, dtypes[k]) for k, v in cols.items()}, dict(
        block=block, seq_len=seq, windows_per_block=block - seq + 1, recordings=recs, count=len(cols["rec"]),
        rule="E22 training episodes of the T16 fit recordings; blocks of B rows from each episode's first prepared "
             "row, stride B; reset rows at 0 N m", pool_check_sha256=sha256(pool_check))


def block_rows(cand, meta, idx):
    """[len(idx), B, 66] rows of the given candidates, in the order given (one recording in memory at a time)."""
    B = meta["block"]
    out = np.empty((len(idx), B, prep.STATE + prep.ACTION + prep.CONTACT + prep.TERM), np.float32)
    idx = np.asarray(idx)
    for r, rec in enumerate(meta["recordings"]):
        pos = np.flatnonzero(cand["rec"][idx] == r)
        if not len(pos):
            continue
        if sha256(rec["path"]) != rec["sha256"]:
            raise ValueError(f"{rec['path']} changed since the candidates were listed")
        tr = load_trace(rec["path"])
        ends = {(n, s): e for n, s, e, _ in prep.episodes(tr["done"])}
        for p in pos:
            c = idx[p]
            n, s, off = int(cand["env"][c]), int(cand["first"][c]), int(cand["offset"][c])
            rows, _ = episode_rows(tr, n, s, ends[(n, s)])
            out[p] = rows[off:off + B]
    return out


def block_id(cand, meta, c):
    return f"{meta['recordings'][cand['rec'][c]]['tag']}:{cand['env'][c]}:{cand['first'][c]}:{cand['offset'][c]}"


# ---------------------------------------------------------------- scores and selection
def spread_score(means, history):
    """means [E, n, T, 45]: prediction for row t + 1 of each block at index t. Mean over rows >= history (index
    history - 1 on) of the mean over dims of the std over heads (ddof 1, as the library's epistemic output)."""
    return means[:, :, history - 1:].std(axis=0, ddof=1).mean(-1).mean(-1)


def disagreement(cand, meta, wm, norm_path, device="cpu", batch=256, perturb_scale=None, member_seed=1000):
    """D6b's disagreement per candidate (torch; the model and its normalizer as go2_g0_replay.load_model).
    perturb_scale None: stock (the spread of D6b's five heads). Else the #10 fixed perturbation: member m = D6b with
    its state-trunk GRU weights shifted (go2_t10_perturb_check.perturbed, seed member_seed + m) and read through head
    m; the spread is over the members. Same rows and averaging as stock."""
    import go2_g0_replay as rp
    sd, H, norm, _ = rp.load_model(wm, norm_path, device)
    sd.eval()
    E, n = len(sd.state_heads), len(cand["rec"])
    members = None
    if perturb_scale is not None:
        import go2_t10_perturb_check as pk
        members = [pk.perturbed(sd, perturb_scale, m, member_seed) for m in range(E)]

    def means(S_, A_):
        if members is None:
            return head_means(sd, S_, A_, device)
        return np.concatenate([head_means(mm, S_, A_, device, only=m) for m, mm in enumerate(members)])
    u = np.empty(n, np.float64)
    order = np.argsort(cand["rec"], kind="stable")        # one recording at a time
    for b0 in range(0, n, batch * 16):
        idx = order[b0:b0 + batch * 16]
        rows = block_rows(cand, meta, idx)
        S = (rows[..., :45] - norm["state_mean"]) / norm["state_std"]
        A = (rows[..., 45:57] - norm["action_mean"]) / norm["action_std"]
        for c0 in range(0, len(idx), batch):
            u[idx[c0:c0 + batch]] = spread_score(means(S[c0:c0 + batch], A[c0:c0 + batch]), H)
    return u, dict(wm=str(wm), wm_sha256=sha256(wm), norm_sha256=sha256(norm_path), heads=E, history=H,
                   score="stock" if perturb_scale is None else "perturbed", perturb_scale=perturb_scale,
                   member_seed=None if perturb_scale is None else member_seed)


def head_means(sd, S, A, device, only=None):
    """Teacher forced, zero memory at row 0: [E, n, T - 1, 45], index t = the prediction of row t + 1 from states
    0..t and actions 1..t + 1 (the fitter's pairing; go2_g0_replay.episode_context, batched)."""
    import torch
    with torch.no_grad():
        xs = torch.from_numpy(np.ascontiguousarray(S[:, :-1], np.float32)).to(device)
        x = torch.cat([xs, torch.from_numpy(np.ascontiguousarray(A[:, 1:], np.float32)).to(device)], dim=-1)
        base, _ = sd.state_base.memory.rnn(x)
        n, T1 = xs.shape[:2]
        flat, xs3 = base.reshape(n * T1, -1), xs.reshape(n * T1, 1, -1)
        heads = sd.state_heads if only is None else [sd.state_heads[only]]      # only: one head (a #10 member)
        means = torch.stack([h(flat, xs3)[0] for h in heads])
        return means.reshape(len(heads), n, T1, -1).cpu().numpy()


def select(cand, arm, k, seed=None, unc=None):
    n = len(cand["rec"])
    if not 0 < k <= n:
        raise ValueError(f"k = {k} with {n} candidates")
    if arm == "uniform":
        if seed is None:
            raise ValueError("the uniform arm needs a seed")
        idx = np.random.default_rng(seed).choice(n, size=k, replace=False)
    elif arm == "curriculum":
        idx = np.argsort(-cand["difficulty"], kind="stable")[:k]
    elif arm == "uncertainty":
        if unc is None or len(unc) != n or not np.all(np.isfinite(unc)):
            raise ValueError("the uncertainty arm needs one finite disagreement per candidate")
        idx = np.argsort(-np.asarray(unc), kind="stable")[:k]
    else:
        raise ValueError(f"arm must be one of {ARMS}")
    return np.sort(idx)


def composition(cand, idx, unc=None):
    idx = np.asarray(idx)
    pre_fall = cand["fall"][idx] & (cand["to_end"][idx] <= 50)
    c = dict(blocks=int(len(idx)), startup_share=float(cand["startup"][idx].mean()),
             fall_episode_share=float(cand["fall"][idx].mean()), pre_fall_50_share=float(pre_fall.mean()),
             shifted_share=float((cand["friction"][idx] < 1.0).mean()), mean_difficulty=float(cand["difficulty"][idx].mean()),
             by_stage={str(int(s)): int((cand["stage"][idx] == s).sum()) for s in np.unique(cand["stage"])})
    if unc is not None:
        c["mean_disagreement"] = float(np.asarray(unc)[idx].mean())
    return c


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


# ---------------------------------------------------------------- writing one arm's fit data
def _manifest(seg_dir):
    lines = (Path(seg_dir) / "manifest.csv").read_text().splitlines()
    if lines[0] != "name,steps,rows,num_envs":
        raise ValueError(f"{seg_dir}/manifest.csv: unexpected header {lines[0]!r}")
    return [l.split(",") for l in lines[1:] if l.strip()]


def split_proof(rows, held_groups):
    """Rows found in held-out groups [(label, trace, episodes)]; the default reset row is exempt only when neither side
    holds it as a recorded transition (the T16 split-check rule)."""
    keys = d8p._keys(rows.reshape(-1, rows.shape[-1]))
    res = {}
    for label, tr, eps in held_groups:
        k = d8p.excluded_keys(tr, eps)
        rec_default = any(d8p.DEFAULT_RESET_KEY in d8p._keys(prep.rows_of(tr, n, s, e)) for n, s, e in eps)
        res[label] = dict(episodes=len(eps), rows_checked=len(k),
                          found=len((k & keys) - (set() if rec_default else {d8p.DEFAULT_RESET_KEY})))
    return res


def write_selection(cand, meta, idx, base_data, out, info, held_groups):
    """out/segments: symlinks to every base (D6b) segment + t17_sel.csv (steps B, num_envs K); out/startup.json =
    base's; out/selection.json. Refuses an existing out, a name collision, or any held-out row in the selection."""
    out, base = Path(out), Path(base_data).resolve()
    if out.exists():
        raise FileExistsError(f"{out} exists")
    rows = block_rows(cand, meta, idx)
    if (rows[:, :-1, -1] > 0.5).any():
        raise ValueError("a block holds an episode end before its last row")
    proof = split_proof(rows, held_groups)
    if any(g["found"] for g in proof.values()):
        raise ValueError(f"held-out rows in the selection: {proof}")
    base_rows = _manifest(base / "segments")
    if any(r[0] == "t17_sel" for r in base_rows):
        raise ValueError("segment name collision: t17_sel")
    seg = out / "segments"
    seg.mkdir(parents=True)
    for name, *_ in base_rows:
        os.symlink(base / "segments" / f"{name}.csv", seg / f"{name}.csv")
    K, B = rows.shape[:2]
    np.savetxt(seg / "t17_sel.csv", rows.reshape(K * B, -1), delimiter=",", fmt="%.9g")
    (seg / "manifest.csv").write_text("name,steps,rows,num_envs\n" + "".join(f"{','.join(r)}\n" for r in base_rows) +
                                      f"t17_sel,{B},{K * B},{K}\n")
    (out / "startup.json").write_bytes((base / "startup.json").read_bytes())
    seq = meta["seq_len"]
    base_windows = sum(max(0, int(s) - seq + 1) * int(ne) for _, s, _, ne in base_rows)
    ids = [block_id(cand, meta, c) for c in idx]
    blocks = [dict(id=i, sha256=hashlib.sha256(r.tobytes()).hexdigest()) for i, r in zip(ids, rows)]
    sel = dict(info, block=B, k=K, windows=K * meta["windows_per_block"], base_windows_upper_bound=base_windows,
               selected_window_share=K * meta["windows_per_block"] / max(K * meta["windows_per_block"] + base_windows, 1),
               base_data=str(base), base_segments_manifest_sha256=sha256(base / "segments" / "manifest.csv"),
               base_startup_sha256=sha256(base / "startup.json"), t17_sel_sha256=sha256(seg / "t17_sel.csv"),
               set_sha256=hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(), split_proof=proof,
               code_sha256=sha256(__file__), blocks=blocks)
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    return sel


def held_groups_for(meta, round0=None, r0_withheld=None):
    """The #17 scoring episodes (withheld episodes of every fit recording) and, if given, round 0's withheld ones;
    a generator, so one recording is in memory at a time."""
    for rec in meta["recordings"]:
        held = [(d["env"], d["first"], d["last"]) for d in json.loads(
            (Path(rec["path"]).parents[1] / "prepare" / "data" / rec["tag"] / "withheld.json").read_text())]
        yield f"{rec['tag']}_withheld", load_trace(rec["path"]), held
    if round0:
        yield "round0_withheld", d8p.load(round0), d8p.withheld_episodes(r0_withheld)


# ---------------------------------------------------------------- CLI
def _load_cands(d):
    d = Path(d)
    with np.load(d / "candidates.npz") as z:
        cand = {k: z[k] for k in CAND_KEYS}
    meta = json.loads((d / "candidates.json").read_text())
    if meta["candidates_sha256"] != sha256(d / "candidates.npz"):
        raise ValueError("candidates.npz differs from candidates.json")
    return cand, meta


def _load_unc(path, cmeta):
    with np.load(path, allow_pickle=False) as z:
        u, info = z["disagreement"], json.loads(str(z["info"]))
    if info["candidates_sha256"] != cmeta["candidates_sha256"]:
        raise ValueError(f"{path} was computed on other candidates")
    return u, info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--t16-out", type=Path, required=True)
    c.add_argument("--pool-check", type=Path, required=True)
    c.add_argument("--block", type=int, default=80)
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("disagreement")
    d.add_argument("--candidates", type=Path, required=True)
    d.add_argument("--wm", type=Path, required=True)
    d.add_argument("--norm", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--perturb-scale", type=float, default=None, help="#10 fixed perturbation scale (default: stock)")
    s = sub.add_parser("select")
    s.add_argument("--candidates", type=Path, required=True)
    s.add_argument("--arm", choices=ARMS, required=True)
    s.add_argument("--k", type=int, required=True)
    s.add_argument("--seed", type=int, default=None, help="the paired fit seed (the uniform draw uses it)")
    s.add_argument("--disagreement", type=Path, default=None)
    s.add_argument("--base-data", type=Path, required=True, help="D6b's data folder (segments/, startup.json)")
    s.add_argument("--round0", type=Path, default=None)
    s.add_argument("--r0-withheld", type=Path, default=None)
    s.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("compare")
    m.add_argument("selections", nargs="+", type=Path)
    m.add_argument("--candidates", type=Path, required=True)
    m.add_argument("--disagreement", type=Path, default=None)
    m.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists():
        print(f"t17select: ERROR: {a.out} exists")
        return 2
    if a.cmd == "candidates":
        cand, meta = candidates(a.t16_out, a.pool_check, a.block)
        a.out.mkdir(parents=True)
        np.savez(a.out / "candidates.npz", **cand)
        meta["candidates_sha256"] = sha256(a.out / "candidates.npz")
        (a.out / "candidates.json").write_text(json.dumps(meta, indent=1))
        print(f"t17select: {meta['count']} candidate blocks of {a.block} rows ({meta['windows_per_block']} windows each) "
              f"from {len(meta['recordings'])} recordings; {json.dumps(composition(cand, np.arange(meta['count'])))}")
        return 0
    cand, meta = _load_cands(a.candidates)
    if a.cmd == "disagreement":
        u, info = disagreement(cand, meta, a.wm, a.norm, perturb_scale=a.perturb_scale)
        info["candidates_sha256"] = meta["candidates_sha256"]
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, disagreement=u, info=np.array(json.dumps(info)))
        print(f"t17select: disagreement of {len(u)} blocks; median {np.median(u):.4g}, p90 {np.percentile(u, 90):.4g}")
        return 0
    unc, uinfo = _load_unc(a.disagreement, meta) if a.disagreement else (None, None)
    if a.cmd == "select":
        idx = select(cand, a.arm, a.k, a.seed, unc)
        info = dict(protocol="T17 (#17) selection", arm=a.arm, seed=a.seed, candidates_sha256=meta["candidates_sha256"],
                    disagreement=uinfo, composition=composition(cand, idx, unc))
        groups = held_groups_for(meta, a.round0, a.r0_withheld)
        sel = write_selection(cand, meta, idx, a.base_data, a.out, info, groups)
        print(f"t17select: {a.arm} seed {a.seed}: {sel['k']} blocks = {sel['windows']} windows "
              f"({sel['selected_window_share']:.3f} of the fit windows); set {sel['set_sha256'][:12]}; "
              f"held-out rows found {sum(g['found'] for g in sel['split_proof'].values())}")
        return 0
    sels = {}
    for d_ in a.selections:
        s_ = json.loads((d_ / "selection.json").read_text())
        if s_["candidates_sha256"] != meta["candidates_sha256"]:
            raise SystemExit(f"{d_}: other candidates")
        sels[d_.name] = s_
    pos = {block_id(cand, meta, c): c for c in range(len(cand["rec"]))}
    names = sorted(sels)
    J = {f"{x}|{y}": jaccard([b["id"] for b in sels[x]["blocks"]], [b["id"] for b in sels[y]["blocks"]])
         for i, x in enumerate(names) for y in names[i + 1:]}
    comp = {n_: composition(cand, [pos[b["id"]] for b in sels[n_]["blocks"]], unc) for n_ in names}
    res = dict(jaccard=J, composition=comp, arms={n_: sels[n_]["arm"] for n_ in names},
               set_sha256={n_: sels[n_]["set_sha256"] for n_ in names})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for k_, v in J.items():
        print(f"t17select: jaccard {k_} {v:.3f}")
    for n_, c_ in comp.items():
        print(f"t17select: {n_} {json.dumps(c_)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
