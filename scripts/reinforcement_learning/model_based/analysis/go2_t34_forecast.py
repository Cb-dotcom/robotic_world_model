#!/usr/bin/env python3
"""Rule 1 (forecast readout) of REGISTRATION-before-T34-results.REGISTERED.md (23 Dec 2026, REGISTRATION_SHA below).
CPU only, read only; writes only --out (a new folder): windows.json (before any model is loaded), forecast.json, forecast.txt.

Question: does the fresh-data model (C, Mixed refit) predict START's x0.30 walking better than the old-data model (B)?
Per block: the block's x0.30 probe.npz; finished episodes that end by time-out; windows start at episode rows j = 32, 82,
132, ... while j + 50 <= L; rows j-32..j-1 are the recorded history; every head runs on its own predictions with the
recorded actions (go2_g0_replay.rollouts, warm); step 50 predicts row j + 49. Value = sqrt(mean over window x head pairs of
(predicted - recorded tilt)^2), deg. d = ln(B) - ln(C) over the six blocks, paired t against 2.571.

Files are bound to the T34 launch folder by sha256: launch_manifest.json (commit, pinned inventory), prepare/bind.json and
pool_audit.json (recorded prepare outputs), status/retrain.json (B's final models), and per C launch the split check and
option1.json. Each probe must be recorded as absent from B's and C's fitting data and must not be a stop calibration.
An audit hook refuses any open or listing of the launch's eval, report or verdict files (also their status records).

Exit: 0 all 18 values and the test; 1 PARTIAL (or an unexpected failure); 2 refused.
"""
import os

THREADS = 4                                                                    # T34 trains on the same machine
os.environ["CUDA_VISIBLE_DEVICES"] = ""                                        # before anything can import torch
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = str(THREADS)
import argparse, hashlib, json, math, sys, time                                # noqa: E402
from pathlib import Path                                                       # noqa: E402
from types import SimpleNamespace                                              # noqa: E402

import numpy as np                                                             # noqa: E402

HERE = Path(__file__).absolute().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import go2_t34_launch as t34                                                   # noqa: E402  (stdlib only at import)
from go2_t34_score import paired                                               # noqa: E402
from pre_reset_transitions import sha256                                       # noqa: E402

REGISTRATION_SHA = "b67aeb2d1af385f2dee21212afc44afc56079cf0faa6f035f154896377c9aeec"
LAUNCH = "/workspace/wt/t34/logs/p2/t34_control_1222_1226"
HEAD = "e69441fe716fdc5c0ea55177c826be25c9c97fcd"
INVENTORY = "1ee545e7144b39c5c9fc9ede17282336445eb00c229d986babb6fc8a69a2e59e"
H, STRIDE, K, T_CRIT, CHUNK = 32, 50, 50, 2.571, 256
FRICTION, ENVS, STEPS = 0.3, 64, 5000
BLOCKS, MODELS = (1, 2, 3, 4, 5, 6), ("B", "C", "original")
GRAV = slice(6, 9)
NAMES = dict(B="old-data refit", C="fresh-data refit")
SENTENCE = ("On slippery ground, in episodes without a fall, the {0} predicts the starting policy's body tilt one second "
            "ahead better than the {1}.")
LIMIT = "this result is expected, because C was fitted on the same policy and floor. It says nothing about falls."
LABEL = ("exploratory (the B and C models existed when the rule was registered; at 08:48:28 UTC on 23 December 2026 no T34 "
         "fall had been counted and no forecast value of rule 1 existed)")


class Refuse(Exception):
    pass


def need(ok, text):
    if not ok:
        raise Refuse(text)


# ----------------------------------------------------------------------------- the launch's results stay closed
_launches = set()                                                              # launch folders under guard (abs and real path)


def _guard(event, args):
    if not _launches or event not in ("open", "os.listdir", "os.scandir") or not isinstance(args[0], (str, os.PathLike)):
        return
    for p in {os.path.abspath(args[0]), os.path.realpath(args[0])}:
        for root in _launches:
            if p.startswith(root + os.sep):
                names = {x.split(".")[0] for x in p[len(root) + 1:].split(os.sep)}
                if names & {"eval", "report", "verdict", "completion"}:
                    raise Refuse(f"{p} belongs to the launch's eval, report or verdict: never opened by rule 1")


sys.addaudithook(_guard)


# ----------------------------------------------------------------------------- binding
def _json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError) as e:
        raise Refuse(f"{p}: {e!r}")


def bound(path, want, what):
    need(Path(path).is_file(), f"{what}: no file {path}")
    got = sha256(path)
    need(isinstance(want, str) and got == want, f"{what}: {path} has sha256 {got}, recorded {want}")
    return dict(path=str(path), sha256=got)


def stage_json(launch, stage, rel, what):
    """A JSON file that a finished stage of a launch recorded as its output, byte for byte."""
    st = _json(launch / "status" / f"{stage}.json")
    need(st.get("state") == "done", f"{what}: stage {stage} of {launch} is {st.get('state')}")
    bound(launch / rel, (st.get("outputs") or {}).get(rel), what)
    return _json(launch / rel)


def not_fitted(check, probe_sha, what):
    """The row check of a fitting pool covered this probe (all its rows, by hash) and found none."""
    g = [x for x in check["groups"].values() if x.get("sha256") == probe_sha]
    need(g and all(x["found_in_outputs"] == 0 and x["rows_checked"] > 0 for x in g),
         f"{what}: the probe is not recorded as absent from the fitting data, so the rule's premise fails ({g})")


def bind(launch):
    """Every model, probe and the normalizer, hashed against the launch's records. Any problem refuses."""
    man = _json(launch / "launch_manifest.json")
    root, inp = launch.parents[2], man["inputs"]                               # <worktree>/logs/p2/<launch>
    need(man["head"] == HEAD, f"launch commit {man['head']}, expected {HEAD}")
    bj = stage_json(launch, "prepare", "prepare/bind.json", "bind.json")
    need(bj["ok"] is True and bj["inventory_sha256"] == man["settings"]["inventory_sha256"] == INVENTORY,
         f"inventory {bj['inventory_sha256']} is not the pinned {INVENTORY}")
    pool = stage_json(launch, "prepare", "prepare/pool/pool_audit.json", "pool_audit.json")
    need(pool["ok"] is True and pool["fresh_rows_found"] == 0, f"B's pool audit: {pool.get('problems')}")
    recs = bj["records"]
    need([r["block"] for r in recs] == list(BLOCKS), f"blocks {[r['block'] for r in recs]}: wants {list(BLOCKS)}, each once")

    def given(name):
        need(name in inp, f"the launch has no input {name}")
        prefix = t34.INPUTS[name][1]
        need(not prefix or inp[name]["sha256"].startswith(prefix), f"{name}: {inp[name]['sha256']} is not {prefix}")
        return bound(root / inp[name]["path"], inp[name]["sha256"], name)      # an absolute path replaces root
    norm, original = given("t16_norm"), given("h24_model")
    st = _json(launch / "status" / "retrain.json")
    need(st.get("state") == "done", f"stage retrain is {st.get('state')}: not all six B models exist")
    out = []
    for r, c in zip(recs, t34.C_BLOCKS):
        k, cl = r["block"], Path(c["launch"])
        need(c["block"] == k and r["launch"] == str(cl), f"block {k}: launch {r['launch']}, registered {cl}")
        probe, C = given(f"c{k}_probe"), given(f"c{k}_model")
        need(probe["sha256"] == r["fresh"]["probe"] and C["sha256"] == r["model_sha256"], f"block {k}: bind.json names other files")
        rel = f"retrain/r{k}B/run/t19u_wm.pt"
        B = bound(launch / rel, (st.get("outputs") or {}).get(rel), f"block {k} model B")
        # the premise "no B or C model was fitted on it", from the launches' own row checks and calibration records
        not_fitted(pool, probe["sha256"], f"block {k} B")
        arch = f"r{c['round']}M"
        not_fitted(stage_json(cl, "prepare", f"prepare/{arch}/data/split_check.json", f"block {k} C split check"), probe["sha256"],
                   f"block {k} C")
        for m, o in (("B", stage_json(launch, "retrain", f"retrain/r{k}B/run/option1.json", f"block {k} B option1")),
                     ("C", stage_json(cl, "retrain", f"retrain/{arch}/run/option1.json", f"block {k} C option1"))):
            need(o.get("calibration_sha256") not in (None, probe["sha256"]), f"block {k} {m}: stop calibration on the probe")
            need(o.get("chosen_w") is not None, f"block {k} {m}: no stop weight chosen, so not the final model")
        out.append(dict(block=k, source=r["source"], probe=probe, models=dict(B=B, C=C, original=original)))
    for what, v in (("probe", [b["probe"]["sha256"] for b in out]),
                    ("model", [original["sha256"]] + [b["models"][m]["sha256"] for b in out for m in "BC"])):
        need(len(set(v)) == len(v), f"two blocks share a {what}")
    return dict(norm=norm, blocks=out, start_sha256=inp["start_policy"]["sha256"], pythonpath=man["pythonpath"])


# ----------------------------------------------------------------------------- windows, values, test
def lib(pythonpath):
    """The torch-dependent project modules, on the launch's recorded PYTHONPATH (tests replace torch)."""
    sys.path[:0] = [p for p in pythonpath.split(":") if p and p not in sys.path]
    import torch
    import go2_d2_qualify as q
    import go2_g0_replay as rp
    torch.set_num_threads(THREADS)
    return SimpleNamespace(q=q, rp=rp)


def windows(b, L, norm, start_sha):
    """(time-out episodes, [(episode index, start row j)], counts) of one block's probe."""
    tr, meta = L.q.load(b["probe"]["path"])
    fs = meta.get("friction_shift") or {}
    got = (fs.get("factor"), fs.get("verified"), meta.get("num_envs"), meta.get("num_steps"), meta.get("checkpoint_sha256"))
    need(got == (FRICTION, True, ENVS, STEPS, start_sha), f"block {b['block']}: not a verified x{FRICTION} probe of START: {got}")
    eps = L.q.probe_episodes(tr, norm)
    keep = [e for e in eps if e.kind == "time_out"]
    starts = [(i, j) for i, e in enumerate(keep) for j in range(H, e.L - K + 1, STRIDE)]
    return keep, starts, dict(episodes=len(eps), falls=len(eps) - len(keep), time_outs=len(keep), windows=len(starts),
                              ended_by_both_flags=int((tr["terminated"] & tr["time_out"]).sum()))


def value(L, model, norm_path, eps, starts):
    """RMSE (deg) of the tilt at step K over all window x head pairs."""
    sd, hist, norm, _ = L.rp.load_model(model["path"], norm_path, "cpu")
    if hist != H:
        raise ValueError(f"history {hist}, the rule uses {H}")
    tilt = lambda x: L.q.tilt_deg(x[..., GRAV] * norm["state_std"][GRAV] + norm["state_mean"][GRAV])
    sq = []
    for c in range(0, len(starts), CHUNK):
        st = starts[c:c + CHUNK]
        pred = L.rp.rollouts(sd, eps, st, K, H, "warm", "cpu", keep=(K,))[2][K]              # [n, heads, 45]
        true = np.stack([eps[i].S[j + K - 1] for i, j in st])
        sq.append((tilt(pred) - tilt(true)[:, None]) ** 2)
    sq = np.concatenate(sq)
    v = float(np.sqrt(sq.mean()))
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"value {v}")
    return v, sq.shape[1]


def decide(values):
    """The registered test. values {block: {B, C, original}} (None = missing)."""
    n = sum(values.get(k, {}).get(m) is not None for k in BLOCKS for m in MODELS)
    if n < len(BLOCKS) * len(MODELS):
        return dict(status="PARTIAL, DESCRIPTIVE ONLY", values_present=n, values_planned=len(BLOCKS) * len(MODELS))
    # T34's paired t without its falls-only parts: no + 0.5, no pooled-ratio condition; the registered quantile
    r = paired([values[k]["C"] for k in BLOCKS], [values[k]["B"] for k in BLOCKS],
               dict(paired=dict(continuity=0.0, pooled_ratio_max=math.inf, t975={"5": T_CRIT})))
    better = "C" if r["t"] > T_CRIT else "B" if r["t"] < -T_CRIT else None
    return dict(status="COMPLETE", d=r["d"], mean_d=r["mean_d"], sd_d=r["sd_d"], t=r["t"], t_crit=T_CRIT,
                decision=f"{better} predicts better" if better else "no decision",
                sentence=SENTENCE.format(NAMES[better], NAMES["B" if better == "C" else "C"]) if better else None)


def text(r):
    f = lambda v: "missing" if v is None else f"{v:.4f}"
    L = ["T34's own label comes first in any report; this script never reads it.",
         f"RULE 1, forecast readout; {LABEL}", f"registration sha256 {REGISTRATION_SHA[:12]}; launch {r['launch']}",
         f"RMSE of body tilt at step {K} (deg), all window x head pairs, x{FRICTION} probe, time-out episodes only"]
    for b in r["blocks"]:
        c, v = b["counts"], b["values"]
        L.append(f"  block {b['block']} ({b['source']}): B {f(v['B'])} | C {f(v['C'])} | original {f(v['original'])} | "
                 f"{c['windows']} windows x {b['heads'] or '?'} heads, {c['time_outs']} time-out episodes ({c['falls']} falls left out, "
                 f"{c['ended_by_both_flags']} ended by both flags)")
    L += [f"PROBLEM: {p}" for p in r["problems"]]
    t = r["test"]
    if t["status"] != "COMPLETE":
        L.append(f"{t['status']}: {t['values_present']} of {t['values_planned']} values; no test, no sentence")
    else:
        L += ["d = ln(B) - ln(C) per block: " + ", ".join(f"{x:+.4f}" for x in t["d"]),
              f"mean d {t['mean_d']:+.4f}, sd {t['sd_d']:.4f}, t {t['t']:.3f} (limit {T_CRIT}, 6 blocks)",
              f"DECISION: {t['decision']}" + ("" if t["sentence"] else " (this never means \"equal\")")]
        L += [f"SENTENCE: {t['sentence']}"] if t["sentence"] else []
    return "\n".join(L + [f"LIMIT: {LIMIT}"]) + "\n"


def run(launch, out):
    t0 = time.time()
    need(not out.exists(), f"{out} exists")
    roots = {os.path.abspath(launch), os.path.realpath(launch)}
    need(not any((p + os.sep).startswith(r + os.sep) for p in (os.path.abspath(out), os.path.realpath(out)) for r in roots),
         f"{out} is inside the launch folder")
    _launches.update(roots)
    B = bind(launch)
    print(f"[rule1] bound {len(B['blocks'])} blocks: 6 B, 6 C, the original model, 6 probes; no probe in any fitting data", flush=True)
    L = lib(B["pythonpath"])
    with np.load(B["norm"]["path"]) as z:
        norm = {k: np.asarray(z[k], np.float32).reshape(-1) for k in L.rp.NORM_KEYS}
    W = {b["block"]: windows(b, L, norm, B["start_sha256"]) for b in B["blocks"]}
    out.mkdir(parents=True)
    wj = json.dumps({k: [(eps[i].env, eps[i].first, j) for i, j in st] for k, (eps, st, _) in W.items()})
    (out / "windows.json").write_text(wj)                                      # [env, episode's first row, start row in it]
    print(f"[rule1] windows fixed before any model is loaded: {[len(w[1]) for w in W.values()]}", flush=True)
    problems, blocks = [], []
    for b in B["blocks"]:
        eps, starts, counts = W[b["block"]]
        vals, heads = dict.fromkeys(MODELS), set()
        for m in MODELS:
            try:
                if not starts:
                    raise ValueError("no window")
                vals[m], e = value(L, b["models"][m], B["norm"]["path"], eps, starts)
                heads.add(e)
            except Refuse:
                raise
            except Exception as e:                                             # a missing value is PARTIAL, never replaced
                problems.append(f"block {b['block']} {m}: {type(e).__name__}: {e}")
        blocks.append(dict(b, counts=counts, values=vals, heads=heads.pop() if len(heads) == 1 else None))
        print(f"[rule1] block {b['block']} done ({time.time() - t0:.0f} s)", flush=True)
    r = dict(rule="rule 1, forecast readout", label=LABEL, registration_sha256=REGISTRATION_SHA, launch=str(launch), blocks=blocks,
             problems=problems, test=decide({b["block"]: b["values"] for b in blocks}), limit=LIMIT, norm=B["norm"],
             windows_sha256=hashlib.sha256(wj.encode()).hexdigest(), tool_sha256=sha256(__file__), wall_s=time.time() - t0)
    (out / "forecast.json").write_text(json.dumps(r, indent=1))
    (out / "forecast.txt").write_text(text(r))
    print(text(r), end="", flush=True)
    return 0 if r["test"]["status"] == "COMPLETE" else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--launch", type=Path, default=Path(LAUNCH))
    p.add_argument("--out", type=Path, required=True, help="new folder, outside the launch")
    a = p.parse_args(argv)
    try:
        return run(a.launch.absolute(), a.out.absolute())
    except (Refuse, KeyError, TypeError, ValueError, OSError) as e:            # the others: a malformed record or recording
        print(f"[rule1] REFUSED: {type(e).__name__}: {e}", flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
