"""go2_t32_reconcile.py on a synthetic T32 output folder built from the real dry plan (go2_t32_launch.plan with the
decided settings), with completion.json, score/off.json and the costs written by the launcher's own functions
(go2_t32_launch.launch_cost, go2_t32_score.off_readout / readouts / cost_totals). Laptop: numpy + pytest, no torch.
Recording falls follow the totals reported for the real run: r1 84 (probe 30, batch 23, nominal 2, calibration 29),
r2_b1_U 4, r2_b1_F 7, r2_b2_U 4, r2_b2_F 11, r2_b3_U 1 (0-fall calibration: reuse-previous), r2_b3_F 20, traces 11 + 21."""
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

AN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AN), str(AN.parent)]
import go2_t32_launch as L  # noqa: E402
import go2_t32_score as score  # noqa: E402
import go2_t28_split as split  # noqa: E402
import go2_t32_reconcile as rc  # noqa: E402

h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
REC_FALLS = {"r1": {"probe": [10, 10, 10], "batch": [8, 8, 7], "nominal": [1, 1, 0], "calibration": [10, 10, 9]},
             "r2_b1_U": dict(probe=2, batch=1, nominal=0, calibration=1), "r2_b2_U": dict(probe=1, batch=1, nominal=1, calibration=1),
             "r2_b3_U": dict(probe=1, batch=0, nominal=0, calibration=0), "r2_b1_F": dict(probe=2, batch=2, nominal=1, calibration=2),
             "r2_b2_F": dict(probe=3, batch=3, nominal=2, calibration=3), "r2_b3_F": dict(probe=5, batch=5, nominal=5, calibration=5)}
TRACE_FALLS = {0.3: [2, 1, 1, 1, 1, 1, 2, 1, 1], 1.0: [3, 2, 2, 3, 2, 2, 3, 2, 2]}
# evaluation falls per block (k = 1..3) at x0.30 / nominal
EVAL = {"START": ([15], [4]), "U91": ([1, 1, 0], [2, 2, 2]), "F91": ([7, 6, 6], [3, 4, 3]), "OFF91": ([3, 2, 2], [12, 11, 11]),
        "U92": ([2, 2, 1], [1, 2, 1]), "C92": ([2, 2, 1], [1, 1, 0]), "F92": ([12, 11, 11], [2, 2, 2])}
LR2 = "2.000000e-04"


def put(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data) if isinstance(data, bytes) else p.write_text(data if isinstance(data, str) else json.dumps(data, indent=1))
    return p


def status(folder, stage, files, state="done"):
    outs = {os.path.relpath(Path(f).resolve(), Path(folder).resolve()): h(f) for f in files}
    put(Path(folder) / "status" / f"{stage}.json", dict(state=state, wall_s=1.0, outputs=outs))


def npz(path, falls, seed, pol_sha, friction, cols=None):
    T, N = 5000, 64
    term, tout, done = (np.zeros((T, N), bool) for _ in range(3))
    tout[999, :], done[999, :] = True, True                        # every env times out once: survivors
    for i in range(falls):                                          # falls in env columns `cols` (default 0, 1, ...)
        n = (cols or list(range(N)))[i]
        term[100 + i, n] = done[100 + i, n] = True
    meta = dict(num_envs=N, num_steps=T, step_dt=0.02, seed=seed, checkpoint_sha256=pol_sha,
                friction_shift=None if friction == 1.0 else dict(factor=friction, verified=True), command_resampling_s=[10, 10])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, terminated=term, time_out=tout, done=done, metadata=json.dumps(meta))
    return Path(path)


def entry(p, kind, block):
    with np.load(p) as z:
        m = json.loads(str(z["metadata"]))
        t, o, d = z["terminated"], z["time_out"], z["done"]
    fs = m["friction_shift"] or {}
    return dict(round=block, kind=kind, file=str(p), sha256=h(p), deployed_policy_sha256=m["checkpoint_sha256"], seed=m["seed"],
                friction=fs.get("factor"), friction_verified=bool(fs.get("verified")), envs=64, steps=5000, step_dt=0.02,
                env_steps=320000, exposure_s=6400.0, falls=int((t & ~o).sum()), time_outs=int(o.sum()), resets=int(d.sum()))


def build(tmp):
    run = Path("logs/p2/t32_run")
    P = L.plan(L.config(out=str(run)))
    put(run / "t32_manifest.json", dict(plan=P, lock={}))
    h24a, h24 = put(tmp / "h24a.pt", b"h24a"), put(tmp / "h24.pt", b"h24")
    bar = copy.deepcopy(L.t28.score.BAR)
    bar["t19"]["shifted_friction"] = 0.3
    put(run / "r1" / "bar.json", bar)
    pol, cells = {"H24A": h24a}, {}

    def manifest(name, **inputs):
        put(run / name / "launch_manifest.json", dict(inputs={k: dict(path=str(v), sha256=h(v)) for k, v in inputs.items()},
                                                      settings=dict(start_optimizer=[4597, 12000, LR2], prev_calibration=None)))

    def lane(name, tag, seed, start, model, pen, r):
        lp = put(run / name / "runs" / tag / f"policy_{4597 if r == 1 else 4896}.pt", tag.encode())
        rd = lp.parent
        put(rd / "run_args.json", dict(seed=seed, world_model_checkpoint=dict(sha256=h(model)), initial_policy_checkpoint=dict(sha256=h(start)),
                                       resolved_config=dict(environment_config=dict(uncertainty_penalty_weight=pen))))
        rec = put(run / name / "train" / f"{tag}.json", dict(policy=str(lp), policy_sha256=h(lp), run_dir=str(rd), world_model=str(model),
                                                              logged_iterations=300))
        it0, lr, st = (4298, "2.562891e-04", 6000) if r == 1 else (4597, LR2, 12000)
        put(rec.with_suffix(".log"), f"[t22] optimizer continued from {Path(start).resolve()}: learning rate {lr}, Adam steps [{st}]\n"
            + "".join(f"\x1b[1m Learning iteration {i}/{it0 + 300} \x1b[0m\n" for i in range(it0, it0 + 300)) + "x; saved optimizer\n")
        pol[tag] = lp
        return lp

    def evaluate(name, tag, falls_by_f):
        folder_cells = []
        for f, total in zip((0.3, 1.0), falls_by_f):
            for s, n in zip((90, 91), (total - total // 2, total // 2)):
                c = Path(run / name / "eval" / f"f{round(f * 100):03d}" / f"{tag}_cmd10_s{s}")
                rows = "env,length,fall,censored\n" + "".join(f"{i},50,True,False\n" for i in range(n)) + "0,10,False,True\n"
                csvp = put(c / "episodes.csv", rows)
                sp = put(c / "episodes_summary.json", dict(checkpoint=str(Path(pol[tag]).resolve()), seed=s, cmd_resample_s=10.0, summary=dict(
                    falls=n, exposure_s=6400.0, speed_ratio=0.9, track_per_step=0.91 if tag == "START" else 0.90,
                    episodes_completed=n, episodes_censored=1)))
                folder_cells.append(dict(tag=tag, friction=f, seed=s, folder=str(c), checkpoint_sha256=h(pol[tag]),
                                         episodes_summary_sha256=h(sp), episodes_csv_sha256=h(csvp), falls=n, exposure_s=6400.0))
        cells.setdefault(name, []).extend(folder_cells)

    def record(name, block, kinds, policy, seeds, folder_block):
        es, files = [], []
        for kind, n in kinds.items():
            fr = 1.0 if kind == "nominal" else 0.3
            p = npz(run / name / "record" / f"r{folder_block}" / f"{kind}.npz", n, seeds[kind], h(policy), fr)
            es.append(entry(p, kind, folder_block))
            files.append(p)
        return es, files

    def fit(name, b, r, init, cal_falls):
        k, f = b["block"], b["refit"]
        raw = {x["kind"]: Path(x["out"]) for x in b["recordings"] if x["chain"] == "U"}
        ids = split.select(k)
        sl = {}
        for role, src in (("shared", raw["batch"]), ("shift_rest", raw["batch"]), ("nominal_half", raw["nominal"])):
            p = put(run / name / "split" / f"r{k}" / f"{role}.npz", f"{role}{r}{k}".encode())
            sl[role] = dict(path=str(p), sha256=h(p), source_sha256=h(src), env_ids=ids[role])
        put(run / name / "split" / f"r{k}" / "provenance.json", dict(sources=dict(x030=dict(path=str(raw["batch"]), sha256=h(raw["batch"])),
                                                                                  nominal=dict(path=str(raw["nominal"]), sha256=h(raw["nominal"]))),
                                                                     env_ids=ids, slices=sl))
        fallsin = lambda src, cols: int(sum(1 for c in cols if np.load(src)["terminated"][:, c].any()))
        cnt = lambda src, cols: dict(falls=fallsin(src, cols), training_falls=fallsin(src, cols), withheld_falls=0)
        held = [x["out"] for bb in P["rounds"][0]["blocks"] for x in bb["recordings"] if x["kind"] in ("probe", "calibration")]
        if r == 2:
            held += [x["out"] for x in b["recordings"] if x["kind"] in ("probe", "calibration")]
        put(Path(f["data"]) / "manifest.json", dict(sources=dict(t16a=dict(sha256="a" * 64), o1=dict(path=sl["shared"]["path"], sha256=sl["shared"]["sha256"],
                                                                                                  counts=cnt(raw["batch"], ids["shared"])),
                                                                 o2=dict(path=sl["nominal_half"]["path"], sha256=sl["nominal_half"]["sha256"],
                                                                         counts=cnt(raw["nominal"], ids["nominal_half"]))),
                                                    probes=[dict(path=p) for p in held], split_check_ok=True))
        put(Path(f["data"]) / "split_check.json", dict(ok=True, groups={f"probe_{i}": dict(path=p, found_in_outputs=0) for i, p in enumerate(held)}))
        wm = put(f["out"], f"refit{r}{k}".encode())
        put(str(f["out"]) + ".pilot.json", dict(init_sha256=h(init), seed=f["seed"], aux_sha256="d" * 64))
        return put(f["recalibrated"], f"M{r}{k}".encode()), wm

    # ---- round 1 (one sub-launch, every block)
    manifest("r1", start_policy=h24a, h24_model=h24)
    es, files, models = [], [], {}
    for b in P["rounds"][0]["blocks"]:
        k = b["block"]
        seeds = {x["kind"]: x["seed"] for x in b["recordings"]}
        e, fl = record("r1", k, {kd: REC_FALLS["r1"][kd][k - 1] for kd in L.KINDS}, h24a, seeds, k)
        es += e
        files += fl
    put(run / "r1" / "record" / "collection_log.json", L.t19.collection_log(es))
    put(run / "r1" / "record" / "calibration_counts.json", {f"r{k}": dict(falls=REC_FALLS["r1"]["calibration"][k - 1], surviving=64) for k in (1, 2, 3)})
    status(run / "r1", "record", files + [run / "r1" / "record" / "collection_log.json"])
    wms = []
    for b in P["rounds"][0]["blocks"]:
        models[b["block"]], wm = fit("r1", b, 1, h24, None)
        wms.append(wm)
    status(run / "r1", "refit", wms)
    put(run / "r1" / "retrain" / "stop_settings.json", dict(chosen_w={f"r{k}M": 10 for k in (1, 2, 3)}))
    status(run / "r1", "retrain", [b["refit"]["recalibrated"] for b in P["rounds"][0]["blocks"]] + [run / "r1" / "retrain" / "stop_settings.json"])
    pol["START"] = h24a
    evaluate("r1", "START", (15, 4))
    for b in P["rounds"][0]["blocks"]:
        k, t = b["block"], b["tags"]
        lane("r1", t["U"], b["seed"], h24a, models[k], -1.0, 1)
        lane("r1", t["F"], b["seed"], h24a, h24, -1.0, 1)
        evaluate("r1", t["U"], (EVAL["U91"][0][k - 1], EVAL["U91"][1][k - 1]))
        evaluate("r1", t["F"], (EVAL["F91"][0][k - 1], EVAL["F91"][1][k - 1]))
    # ---- T29 OFF pilot
    manifest("r1_off", start_policy=h24a)
    offm = {}
    for x in P["side"][0]["lanes"]:
        k = x["block"]
        lane("r1_off", x["tag"], x["ppo_seed"], h24a, models[k], 0.0, 1)
        evaluate("r1_off", x["tag"], (EVAL["OFF91"][0][k - 1], EVAL["OFF91"][1][k - 1]))
        offm[x["tag"]] = [str(models[k]), h(models[k])]
    m = json.loads((run / "r1_off" / "launch_manifest.json").read_text())
    m["settings"]["off"] = dict(models=offm)
    put(run / "r1_off" / "launch_manifest.json", m)
    # ---- traces
    tes, tfiles = [], []
    cnt = {0.3: 0, 1.0: 0}
    for x in P["side"][1]["recordings"]:
        n = TRACE_FALLS[x["friction"]][cnt[x["friction"]]]
        cnt[x["friction"]] += 1
        p = npz(x["out"], n, x["seed"], h(pol[x["tag"]]), x["friction"])
        tes.append(dict(entry(p, f"trace x{x['friction']:g}", x["block"]), tag=x["tag"]))
        tfiles.append(p)
    put(run / "r1_traces" / "record" / "collection_log.json", L.t19.collection_log(tes))
    status(run / "r1_traces", "record", tfiles)
    # ---- round 2 (per block: U chain with C, F shadow)
    w1 = 10
    for b in P["rounds"][1]["blocks"]:
        k, t = b["block"], b["tags"]
        name, nf = f"r2_b{k}_U", f"r2_b{k}_F"
        u1, f1, m1 = pol[f"U910{k}"], pol[f"F910{k}"], models[k]
        manifest(name, start_policy=u1, h24_model=m1)
        manifest(nf, start_policy=f1)
        for chain, launch, p in (("U", name, u1), ("F shadow (counted, never fitted)", nf, f1)):
            seeds = {x["kind"]: x["seed"] for x in b["recordings"] if x["chain"] == chain}
            e, fl = record(launch, k, REC_FALLS[launch], p, seeds, k)
            put(run / launch / "record" / "collection_log.json", L.t19.collection_log(e))
            put(run / launch / "record" / "calibration_counts.json", {f"r{k}": dict(falls=REC_FALLS[launch]["calibration"], surviving=64)})
            status(run / launch, "record", fl)
        m2, wm = fit(name, b, 2, m1, REC_FALLS[name]["calibration"])
        status(run / name, "refit", [wm])
        reuse = REC_FALLS[name]["calibration"] == 0
        put(run / name / "retrain" / "stop_settings.json", dict(chosen_w={f"r{k}M": None if reuse else 12}))
        if reuse:
            put(run / name / "retrain" / "calibration_reuse.json", dict(
                calibration="reused", stop_branch_from=str(m1), dynamics_sha256=h(b["refit"]["out"]), model_sha256=h(m2),
                conditions=dict(stop_branch_kept=True)))
            mm = json.loads((run / name / "launch_manifest.json").read_text())
            mm["settings"]["prev_calibration"] = dict(chosen_w=w1, model_sha256=h(m1))
            put(run / name / "launch_manifest.json", mm)
        status(run / name, "retrain", [m2])
        models[f"2{k}"] = m2
        lane(name, t["U"], b["seed"], u1, m2, -1.0, 2)
        lane(name, t["C"], b["seed"], u1, m1, -1.0, 2)
        lane(nf, t["F"], b["seed"], f1, h24, -1.0, 2)
        for tag, key in ((t["U"], "U92"), (t["C"], "C92")):
            evaluate(name, tag, (EVAL[key][0][k - 1], EVAL[key][1][k - 1]))
        evaluate(nf, t["F"], (EVAL["F92"][0][k - 1], EVAL["F92"][1][k - 1]))
    # ---- reports, status of eval, costs, readouts, completion (the launcher's own functions)
    allpol = {}
    for name, cs in cells.items():
        pooled = {}
        for c in cs:
            key = f"{c['tag']}@{c['friction']:g}"
            x = pooled.setdefault(key, dict(falls=0, exposure_s=0.0, sp=[], tr=[]))
            s = json.loads(Path(c["folder"], "episodes_summary.json").read_text())["summary"]
            x["falls"] += s["falls"]
            x["exposure_s"] += s["exposure_s"]
            x["sp"].append(s["speed_ratio"])
            x["tr"].append(s["track_per_step"])
        pooled = {k: dict(falls=v["falls"], exposure_s=v["exposure_s"], speed_ratio=float(np.mean(v["sp"])), track_per_step=float(np.mean(v["tr"])))
                  for k, v in pooled.items()}
        allpol.update(pooled)
        train = {p.stem: dict(policy_sha256=json.loads(p.read_text())["policy_sha256"]) for p in (run / name / "train").glob("*.json")}
        rp = put(run / name / "report" / "report.json", dict(policies=pooled, validated_cells=cs, train=train))
        status(run / name, "eval", [Path(c["folder"]) / f for c in cs for f in ("episodes.csv", "episodes_summary.json")])
        status(run / name, "report", [rp])
    costs = {la: dict(round=1, state="done", **L.launch_cost(run / la)) for la in rc.CORE + ["r1_off", "r1_traces"]}
    b1 = bar["t19"]
    rows = lambda r: [dict(block=b["block"], seed=b["seed"], tags=b["tags"], status="complete", detail="", cost={}) for b in P["rounds"][r - 1]["blocks"]]
    rds = score.readouts(allpol, {1: rows(1), 2: rows(2)}, b1, "M", 3)
    off_rows = [dict(block=x["block"], seed=x["ppo_seed"], ON=x["pair"], OFF=x["tag"], status="complete", detail="", cost={}) for x in P["side"][0]["lanes"]]
    off = json.loads(json.dumps(score.off_readout(allpol, off_rows, b1), default=float))
    put(run / "score" / "off.json", off)
    put(run / "completion.json", json.loads(json.dumps(dict(complete=True, problems=[], final_round=2, costs=costs, off_pilot=off,
                                                            cost_totals=score.cost_totals(costs), readouts=rds), default=float)))
    return run, P


def rec(tmp, run, *extra):
    return rc.main(["--run", str(run), "--out", str(tmp / "o"), "--no-torch", *extra])


def result(tmp):
    return json.loads((tmp / "o" / "reconcile.json").read_text())


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run, P = build(tmp_path)
    monkeypatch.setattr(rc, "H24A_PREFIX", h(tmp_path / "h24a.pt")[:12])      # the real files' prefixes are pinned
    monkeypatch.setattr(rc, "H24_PREFIX", h(tmp_path / "h24.pt")[:12])
    return tmp_path, run, P


def test_reconciled_run_prints_every_table_and_traces_every_fall(built, capsys):
    tmp, run, P = built
    assert rec(tmp, run) == 0, result(tmp)["problems"]
    r = result(tmp)
    assert r["problems"] == [] and r["torch"] is False
    t = r["tables"]
    assert t["ONOFF"]["1"]["falls"] == [6, 34] and t["ONOFF"]["0.3"]["falls"] == [2, 7]
    assert t["R1"]["0.3"]["falls"] == [2, 19] and t["R2"]["0.3"]["falls"] == [5, 34] and t["R3"]["1"]["falls"] == [4, 2]
    th = t["thresholds"]
    assert th["1"]["fall_bar"] == pytest.approx(1.25 * 4 + 3) and th["0.3"]["track_min"] == pytest.approx(0.91 - 0.03)
    a = r["falls_audit"]
    assert a["core"] == 131 and a["diagnostic"] == 32 and a["traces_by_friction"] == {"trace x0.3": 11, "trace x1": 21}
    assert len(r["recordings"]["files"]) == 12 + 6 * 4 + 18 and r["recordings"]["evaluation"]["cells"] == 76
    cats = {f["launch"]: f["category"] for f in r["recordings"]["files"]}
    assert "shadow" in cats["r2_b1_F"] and "updated (U)" in cats["r2_b1_U"] and "shared round-1" in cats["r1"]
    assert len(r["fitting"]) == 6 and all(set(x["sources"]) == {"o1", "o2"} and x["sources"]["o1"]["streams"] == 32 for x in r["fitting"])
    cal = {(c["round"], c["block"]): c["mode"] for c in r["calibration"]}
    assert cal[(2, 3)].startswith("reuse-previous") and cal[(2, 1)] == "fresh"
    assert len(r["optimizer"]) == 18 and r["leakage"]["leaked"] == []
    assert r["archive"]["changed"] == [] and r["archive"]["files_checked"] > 100
    out = capsys.readouterr().out
    assert "RECONCILED" in out and "FALLS AUDIT: core 131" in out and "ONOFF x1: ON/OFF falls [6, 34]" in out
    assert rec(tmp, run) == 2                                                      # out exists


def test_a_recording_with_an_extra_fall_fails_loudly(built, capsys):
    tmp, run, P = built
    p = Path(P["rounds"][1]["blocks"][2]["recordings"][4]["out"])                  # r2_b3_F probe (shadow)
    os.chmod(p, 0o644)
    npz(p, 6, 3203, json.loads(str(np.load(p)["metadata"]))["checkpoint_sha256"], 0.3)
    assert rec(tmp, run) == 1
    pr = result(tmp)["problems"]
    assert any("r2_b3_F/record/r3/probe.npz: falls = log" in x for x in pr) and any("FALLS r2_b3_F: 21" in x for x in pr)
    assert any("archive: r2_b3_F/record/r3/probe.npz" in x for x in pr)
    assert "RECONCILIATION FAILED" in capsys.readouterr().out


def test_off_summary_mismatch_and_wrong_reported_totals(built, monkeypatch):
    tmp, run, P = built
    c = json.loads((run / "completion.json").read_text())
    c["off_pilot"]["frictions"]["1"]["falls_ON"] = 7
    (run / "completion.json").write_text(json.dumps(c))
    monkeypatch.setitem(rc.EXPECT, "R3", {"0.3": [5, 5], "1": [2, 4]})
    assert rec(tmp, run) == 1
    pr = result(tmp)["problems"]
    assert "completion.json off_pilot differs from score/off.json" in pr and any(x.startswith("R3 x1: U/C falls [4, 2], reported [2, 4]") for x in pr)


def test_a_probe_used_as_a_fitting_source_is_a_leak(built):
    tmp, run, P = built
    b = P["rounds"][1]["blocks"][0]
    probe = next(x["out"] for x in b["recordings"] if x["kind"] == "probe" and x["chain"] == "U")
    mp = Path(b["refit"]["data"]) / "manifest.json"
    m = json.loads(mp.read_text())
    m["sources"]["t16a"]["sha256"] = h(probe)
    mp.write_text(json.dumps(m))
    assert rec(tmp, run) == 1
    pr = result(tmp)["problems"]
    assert any(x.startswith("LEAK: ") and "r2_b1_U/record/r1/probe.npz" in x for x in pr)


def test_a_round_2_lane_with_another_learning_rate_or_iteration_count(built):
    tmp, run, P = built
    lp = run / "r2_b2_U" / "train" / "C9202.log"
    lp.write_text(lp.read_text().replace(f"learning rate {LR2}", "learning rate 1.000000e-04"))
    fp = run / "r2_b1_F" / "train" / "F9201.log"
    fp.write_text("\n".join(fp.read_text().splitlines()[:-2]) + "\nx; saved optimizer\n")       # 299 iterations
    assert rec(tmp, run) == 1
    pr = result(tmp)["problems"]
    assert any(x.startswith("C9202: optimizer restore") for x in pr) and any(x.startswith("U9202 and C9202 restored different") for x in pr)
    assert any(x.startswith("F9201: optimizer restore") for x in pr)


def test_a_policy_changed_after_its_evaluation(built):
    tmp, run, P = built
    rec_ = json.loads((run / "r1" / "train" / "U9102.json").read_text())
    Path(rec_["policy"]).write_bytes(b"other")
    assert rec(tmp, run) == 1
    pr = result(tmp)["problems"]
    assert any(x.startswith("lane U9102: train record = file") for x in pr) and any("checkpoint on disk" in x for x in pr)
