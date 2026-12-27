#!/usr/bin/env python3
"""Sprint E4: record one arm (none / random / motion / unsure) in the simulator. Design, weaknesses, signals and the match
table: model_based/analysis/go2_live_arms.py.

The recording is made by record_pre_reset_transitions.py, imported UNCHANGED: its hooks, its main loop, its file format. This
script only gives that loop an environment that sets the commands. Written beside --out X.npz: X.triggers.jsonl, one line per
check with the signal values, flushed to disk before the command changes.

  go2_live_collector.py --choose ARM ...: the arms choose which command comes (go2_live_choice.py); no plan, always the hard list, SIMULATOR ONLY.

  go2_live_collector.py --arm ARM --model wm.pt --normalizer norm.npz [--plan plan.json] <options of the recorder:
      --task --checkpoint --num_envs --num_steps --seed --friction-scale --headless --out>
Without --plan: only the arm random, no quota = the DEVELOPMENT recording for `go2_live_arms.py calibrate`; --commands chooses its
list (gentle or hard). With a plan the list is the plan's.
Done = the last line of the output is "[live] done"; the exit code of the simulator is not reliable.
"""
import argparse
import json
from pathlib import Path
import sys

pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
pa.add_argument("--arm", choices=("none", "random", "motion", "unsure"))
pa.add_argument("--choose", choices=("random", "jump", "tilt", "spread"))
pa.add_argument("--model", type=Path, required=True)
pa.add_argument("--normalizer", type=Path, required=True)
pa.add_argument("--plan", type=Path)
pa.add_argument("--commands", choices=("gentle", "hard"))
own, rest = pa.parse_known_args()
if (own.arm is None) == (own.choose is None) or own.choose and (own.plan or own.commands):
    pa.error("either --arm or --choose; --choose has no plan and no other list")
if own.arm and own.plan is None and own.arm != "random":
    pa.error("without --plan only the arm random (development recording) is allowed")
if own.plan and own.commands:
    pa.error("the plan names the command list; --commands is only for the development recording")
if any(x.startswith("--cmd_resample_s") for x in rest):
    pa.error("the collector sets the commands; --cmd_resample_s is not allowed")
# Whatever the simulator draws itself (resets, heading controller, standing robots) is overwritten after every step, before the
# policy, the recorder or the reward reads it. The long resampling time keeps the recording's metadata true.
sys.argv = [sys.argv[0], *rest, "--cmd_resample_s", "1000000"]
import record_pre_reset_transitions as rec  # noqa: E402  (starts the simulator)

import go2_live_arms as live  # noqa: E402
import go2_live_choice as choice  # noqa: E402


def side_load():
    """THE place for the side load (E2, side_load.py, built elsewhere). Called once, after the simulator started and before the
    environment exists. To plug it in: add its arguments to `pa` above; here wrap rec.gym.make (add_to on kwargs["cfg"] before,
    watch_resets after) and rec.buffer.save (put its report into the metadata); return the request, e.g. dict(load_kg=2.0,
    offset_m=0.10). The return value is part of `condition`: the plan and the match table refuse a mixture of loads."""
    return None


def main():
    a, real = rec.args, rec.rsl_runners
    for p in (own.model, own.normalizer, own.plan, a.checkpoint, a.out):
        p is None or live.allowed(p)
    live.need("Unitree-Go2" in a.task, "Go2 only")
    plan = json.loads(own.plan.read_text()) if own.plan else dict(schedule=choice.SCHEDULE if own.choose else dict(live.SCHEDULE, commands=own.commands or "gentle"))
    log, state, load = live.log_path(a.out), {}, side_load()

    def make_env(env, clip_actions=None):
        header = dict(arm=own.arm or own.choose, seed=a.seed, num_envs=a.num_envs, num_steps=a.num_steps,
                      plan=dict(schedule=plan["schedule"], quota=plan.get("quota")), plan_sha256=own.plan and live.sha256(own.plan),
                      policy_sha256=live.sha256(a.checkpoint), model_sha256=live.sha256(own.model),
                      normalizer_sha256=live.sha256(own.normalizer), code_sha256=live.sha256((choice if own.choose else live).__file__),
                      condition=dict(task=a.task, friction_scale=a.friction_scale, side_load=load))
        problems = live.plan_problems(plan, header) if own.plan else []
        live.need(not problems, "; ".join(problems))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        state["save"] = live.writer(log, header)
        state["header"] = header
        if own.choose:
            def policy(obs):                                                  # the walker that is recorded, clipped as in the simulator
                act = out.policy(dict(policy=obs))
                return act if clip_actions is None else act.clamp(-clip_actions, clip_actions)
            c = choice.Chooser(own.choose, a.seed, a.num_envs, choice.make_imagine(own.model, own.normalizer, policy, env.unwrapped.device), state["save"])
        else:
            c = live.Collector(own.arm, plan, a.seed, a.num_envs, live.make_signals(own.model, own.normalizer, env.unwrapped.device), state["save"])
        state["collector"] = c
        out = live.live_env(Wrapper, c, a.num_steps)(env, clip_actions=clip_actions)
        return out

    class Runners:                                                            # hands the policy to the environment
        def __getattr__(self, name):
            def build(env, *args, **kw):
                runner = getattr(real, name)(env, *args, **kw)
                get = runner.get_inference_policy

                def policy(*args, **kw):
                    live.need(not getattr(runner.alg.policy, "is_recurrent", False), "a policy with memory cannot be asked twice per step")
                    env.policy = get(*args, **kw)
                    return env.policy
                runner.get_inference_policy = policy
                return runner
            return build

    Wrapper, store = rec.RslRlVecEnvWrapper, rec.buffer.save
    rec.RslRlVecEnvWrapper, rec.rsl_runners = make_env, Runners()
    rec.buffer.save = lambda path, meta: store(path, dict(meta, live_arm=state["header"]))
    rec.main()
    end = state["collector"].end()
    state["save"](dict(end, trace_sha256=live.sha256(a.out)))
    print(f"[live] {own.arm or own.choose}: {end['changes']} changes, quota {end['quota']}, shortfall {end['shortfall']}; log {log}", flush=True)
    print("[live] done", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()                                                 # close() may end the process before Python prints it
        sys.stderr.flush()
        raise
    finally:
        rec.simulation_app.close()
