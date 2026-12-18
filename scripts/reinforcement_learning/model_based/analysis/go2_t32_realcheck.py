#!/usr/bin/env python3
"""T32 (#28) CPU check of two launcher paths on REAL workstation files. Read only; CPU only (CUDA hidden before torch is
imported); writes only a new --out folder (realcheck.json, realcheck.txt). Exit 0 OK, 1 problems, 2 refused.

(a) reuse-previous calibration fallback (--prev-model M_{r-1}, --new-model a real refit initialized from it, its fit
    record --new-pilot, default <new-model>.pilot.json): the stop-branch digest keys present in both checkpoints (printed);
    T32Chain.stage_retrain run as the launcher runs it in reuse-previous mode (round 2, a 0-fall calibration count, the
    refit copied into --out/launch/refit/r1S/), which must accept the pair; and go2_t32_launch.stop_branch_kept (the
    function stage_retrain calls) on the refit with one stop-branch tensor perturbed in memory, which must reject it.
(b) recorded learning rate vs the saved optimizer (--train-log, repeatable, and/or --train-log-glob; relative paths and
    the logs' run folders resolve against the current folder, so run it from the worktree that trained them): per log,
    go2_t32_launch.recorded_optimizer (the round >= 2 expectation: last logged iteration, restored Adam steps + 20 per
    update, the wandb offline run's last Loss/policy_learning_rate) against go2_t23_launch.adam_steps of the final policy
    the log's "Training completed. Policy saved to ..." line names, at %.6e. When recorded_optimizer refuses, each part
    it could not supply is compared directly where possible (last logged iteration, wandb last learning rate, restored
    steps + 20 per update) and the parts that could not run are named. A refusal for a missing [t22] restore line (logs
    from before T22) is reported as NOT RUN; any other refusal is a problem, as it would stop the protocol.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # before anything can import torch

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

MB = Path(__file__).resolve().parents[1]
for p in (str(MB), str(MB / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)
import go2_t32_launch as L  # noqa: E402  (stdlib at import; torch only inside the checks)

DONE = re.compile(r"^Training completed\. Policy saved to (\S+)\.$", re.M)


# ---------------------------------------------------------------- torch parts (mocked in the laptop tests)
def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def aux_keys(ckpt):
    import go2_t16_horizon_pilot as hp
    return sorted(k for k in ckpt["system_dynamics_state_dict"] if k.startswith(hp.AUX_PREFIXES))


def perturb(ckpt):
    """The checkpoint with its first floating stop-branch tensor + 1e-3 (a new dict and tensor; the file is untouched)."""
    sd = dict(ckpt["system_dynamics_state_dict"])
    k = next(k for k in aux_keys(ckpt) if sd[k].is_floating_point() and sd[k].numel())
    sd[k] = sd[k].clone() + 1e-3
    return dict(ckpt, system_dynamics_state_dict=sd), k


# ---------------------------------------------------------------- (a)
def check_reuse(prev, new, pilot, work, say, bad):
    say(f"== (a) reuse-previous on {prev} -> {new}")
    keys = {n: aux_keys(load(p)) for n, p in (("prev", prev), ("new", new))}
    for n, k in keys.items():
        say(f"  stop-branch digest keys in {n} ({len(k)}): {', '.join(k) or 'NONE'}")
        if not k:
            bad(f"{n} model has no stop-branch tensors ({n} = {prev if n == 'prev' else new})")
    if keys["prev"] != keys["new"]:
        bad(f"stop-branch keys differ: only in prev {sorted(set(keys['prev']) - set(keys['new']))}, only in new "
            f"{sorted(set(keys['new']) - set(keys['prev']))}")
    want, got = L.stop_branch_digest(prev), L.stop_branch_digest(new)
    say(f"  digests: prev {want[:12]}, new {got[:12]} ({'same' if want == got else 'DIFFERENT'})")
    if pilot.is_file():
        aux = json.loads(pilot.read_text()).get("aux_sha256")
        say(f"  fit record {pilot}: aux_sha256 {str(aux)[:12]}")
    else:
        aux = got
        say(f"  NOT RUN: fit record check ({pilot} missing; the refit's own digest stands in for aux_sha256)")
    # the launcher's own stage, in --out: a round-2 chained launch of block 1 with a 0-fall calibration count
    lc = object.__new__(L.T32Chain)
    lc.out = work
    # round r-1's stop calibration as the protocol records it (synthetic stop weight: realcheck has no round-1 retrain)
    pc = dict(model=str(prev), model_sha256=L.sha256(prev), chosen_w=1.0, stop_settings="(realcheck: synthetic)")
    lc.manifest = dict(settings=dict(t32=dict(round=2, chain="U"), cal_degenerate="reuse-previous", recipe="S",
                                     lanes=[dict(block=1, seed=0, F="C0", U="U0")], prev_calibration=pc),
                       inputs=dict(h24_model=dict(path=str(prev), sha256=pc["model_sha256"])))
    (work / "record").mkdir(parents=True)
    (work / "retrain").mkdir()
    (work / "record" / "calibration_counts.json").write_text(json.dumps(dict(r1=dict(
        file="(realcheck: no recording)", sha256=None, falls=0, surviving=1))))
    (work / "refit" / "r1S").mkdir(parents=True)
    shutil.copyfile(new, work / "refit" / "r1S" / "wm.pt")
    (work / "refit" / "r1S" / "wm.pt.pilot.json").write_text(json.dumps(dict(aux_sha256=aux)))
    try:
        outs, note = lc.stage_retrain()
        same = L.sha256(lc.round_model("1S")) == L.sha256(new)
        say(f"  stage_retrain (reuse-previous): ACCEPTED; M_r = the refit {'(same bytes)' if same else '(BYTES DIFFER)'}; {note}")
        if not same:
            bad("stage_retrain's M_r is not the refit's bytes")
    except L.StageError as e:
        bad(f"stage_retrain refused a pair that should keep the stop branch: {e}")
    changed, k = perturb(load(new))
    kept, _ = L.stop_branch_kept(prev, changed, aux)
    say(f"  stop_branch_kept with {k} perturbed in memory: {'ACCEPTED (WRONG)' if kept else 'rejected'}")
    if kept:
        bad(f"a refit with a changed stop-branch tensor ({k}) was accepted")
    return dict(prev=str(prev), new=str(new), keys=keys, prev_digest=want, new_digest=got, pilot_aux=aux,
                pilot_checked=pilot.is_file(), perturbed_key=k, perturbed_rejected=not kept)


# ---------------------------------------------------------------- (b)
def final_policy(text):
    """(final checkpoint, last logged iteration) of a training log, as go2_t18_launch.trained_policy finds it."""
    done = DONE.findall(text)
    its = re.findall(r"Learning iteration (\d+)/\d+", text)
    if len(done) != 1 or not its:
        raise L.StageError(f"{len(done)} completion lines, {len(its)} logged iterations")
    return Path(done[0]) / f"policy_{its[-1]}.pt", int(its[-1])


def check_log(log, say, bad):
    say(f"== (b) {log}")
    text = L.ANSI.sub("", log.read_text(errors="replace"))
    row, not_run = dict(log=str(log)), []
    try:
        pol, last = final_policy(text)
    except L.StageError as e:
        bad(f"{log}: no final policy ({e})")
        return dict(row, problem=str(e))
    if not pol.is_file():
        bad(f"{log}: the final policy {pol} is missing")
        return dict(row, policy=str(pol), problem="final policy missing")
    it, st, lr = L.t23.adam_steps(pol)
    ck = [it, sorted(st), f"{lr:.6e}"]
    row.update(policy=str(pol), checkpoint=ck)
    say(f"  checkpoint {pol}: iteration {it}, Adam steps {sorted(st)}, lr {lr:.6e}")
    try:
        rec = L.recorded_optimizer(log)
        row["recorded"] = rec
        same = dict(iteration=rec[0] == it, adam_steps={rec[1]} == st, lr=rec[2] == ck[2])
        row["compare"] = same
        say(f"  recorded_optimizer: iteration {rec[0]}, Adam steps {rec[1]}, lr {rec[2]} -> " +
            ", ".join(f"{k} {'equal' if v else 'DIFFERENT'}" for k, v in same.items()))
        for k, v in same.items():
            if not v:
                bad(f"{log}: recorded {k} differs from the checkpoint ({rec} vs {ck})")
        return row
    except L.StageError as e:
        restore = L.RESTORE_LINE.findall(text)
        row["recorded_optimizer_refused"] = str(e)
        say(f"  recorded_optimizer REFUSED: {e}")
        if restore:
            bad(f"{log}: recorded_optimizer refused a log with its restore line: {e}")
        else:
            not_run.append("recorded_optimizer (no [t22] optimizer-continued line: a pre-T22 log)")
    its = re.findall(r"Learning iteration (\d+)/\d+", text)
    same = dict(iteration=last == it)
    say(f"  direct: last logged iteration {last} vs checkpoint {it}: {'equal' if same['iteration'] else 'DIFFERENT'}")
    if len(restore) == 1:
        want = int(restore[0][2]) + L.t23.STEPS_PER_UPDATE * len(its)
        same["adam_steps"] = {want} == st
        say(f"  direct: restored {restore[0][2]} + 20 x {len(its)} = {want} vs checkpoint {sorted(st)}")
    else:
        not_run.append(f"Adam steps ({len(restore)} restore lines: the restored count is unknown)")
    runs = sorted(set(L.WANDB_SYNC.findall(text)))
    if len(runs) == 1:
        try:
            lrs = L.wandb_lrs(runs[0])
            say(f"  direct: wandb {runs[0]}: {len(lrs)} learning rates for {len(its)} logged iterations; last "
                f"{lrs[-1]:.6e} vs checkpoint {ck[2]}" if lrs else f"  wandb {runs[0]}: no learning rate logged")
            if lrs:
                same["lr"] = f"{lrs[-1]:.6e}" == ck[2]
                same["lr_per_update"] = len(lrs) == len(its)
            else:
                not_run.append("learning rate (the wandb run logged none)")
        except L.StageError as e:
            not_run.append(f"learning rate ({e})")
    else:
        not_run.append(f"learning rate (the log names {len(runs)} wandb offline runs)")
    for k, v in same.items():
        if not v:
            bad(f"{log}: direct {k} check failed (checkpoint {ck})")
    for x in not_run:
        say(f"  NOT RUN: {x}")
    return dict(row, compare=same, not_run=not_run)


# ---------------------------------------------------------------- command line
def main(argv=None):
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--out", required=True, type=Path, help="a new folder for realcheck.json / realcheck.txt")
    pa.add_argument("--prev-model", type=Path, help="(a) M_{r-1}: a real world-model checkpoint (H24, or a t19u_wm.pt)")
    pa.add_argument("--new-model", type=Path, help="(a) a real refit initialized from --prev-model (its wm.pt)")
    pa.add_argument("--new-pilot", type=Path, help="(a) the refit's fit record [<new-model>.pilot.json]")
    pa.add_argument("--train-log", type=Path, action="append", default=[], help="(b) a training log (repeatable)")
    pa.add_argument("--train-log-glob", action="append", default=[], help="(b) a glob of training logs (repeatable)")
    a = pa.parse_args(argv)
    refuse = []
    if a.out.exists():
        refuse.append(f"{a.out} exists")
    if (a.prev_model is None) != (a.new_model is None):
        refuse.append("--prev-model and --new-model go together")
    refuse += [f"{p}: no such file" for p in (a.prev_model, a.new_model) if p is not None and not p.is_file()]
    logs = list(a.train_log)
    for g in a.train_log_glob:
        hits = sorted(glob.glob(g))
        refuse += [] if hits else [f"--train-log-glob {g!r} matches nothing"]
        logs += [Path(x) for x in hits]
    refuse += [f"{p}: no such file" for p in a.train_log if not p.is_file()]
    if a.prev_model is None and not logs and not refuse:
        refuse.append("nothing to check: give --prev-model/--new-model and/or --train-log/--train-log-glob")
    if refuse:
        print("T32 REALCHECK: REFUSED: " + "; ".join(refuse))
        return 2
    lines, problems = [], []

    def say(s):
        lines.append(s)
        print(s, flush=True)

    def bad(s):
        problems.append(s)
        say(f"  PROBLEM: {s}")
    a.out.mkdir(parents=True)
    say(f"T32 realcheck (CPU, read only; CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']!r}); cwd {Path.cwd()}")
    rep = dict(reuse=None, logs=[])
    if a.prev_model is not None:
        try:
            rep["reuse"] = check_reuse(a.prev_model, a.new_model, a.new_pilot or Path(f"{a.new_model}.pilot.json"),
                                       a.out / "launch", say, bad)
        except (L.StageError, KeyError, StopIteration) as e:
            bad(f"(a) could not run: {type(e).__name__}: {e}")
    for log in dict.fromkeys(logs):
        try:
            rep["logs"].append(check_log(log, say, bad))
        except (L.StageError, KeyError, OSError) as e:
            bad(f"(b) {log}: could not run: {type(e).__name__}: {e}")
    say("T32 REALCHECK: OK" if not problems else f"T32 REALCHECK: PROBLEMS ({len(problems)})")
    for p in problems:
        say(f"  - {p}")
    (a.out / "realcheck.json").write_text(json.dumps(dict(rep, ok=not problems, problems=problems), indent=1, default=str))
    (a.out / "realcheck.txt").write_text("\n".join(lines) + "\n")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
