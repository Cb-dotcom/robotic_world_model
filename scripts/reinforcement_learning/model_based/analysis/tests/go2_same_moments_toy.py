"""go2_branch_toy.py (toy PhysX, real scripts) for test_go2_same_moments.py: walkers are files that policy_loop.Policy can read too (one linear layer),
episodes last 1,000 steps. Usage: go2_same_moments_toy.py SCRIPT <arguments of SCRIPT>; SCRIPT = go2_branch_record.py or go2_same_moments_sim.py.
TOY_BREAK as in go2_branch_toy.py. TOY_HANG=1: closing the environment or the simulator takes 20 minutes. TOY_ERROR=1: gym.make() fails."""
import os
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace as NS

import torch

HERE = Path(__file__).resolve().parent
RSL = HERE.parents[2] / "rsl_rl"


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Sequential(torch.nn.Linear(48, 12))

    def act_inference(self, obs):
        return self.actor(obs["policy"])

    def load_state_dict(self, sd, strict=True):
        return super().load_state_dict({k: v for k, v in sd.items() if k.startswith("actor.")}, strict)


def main():
    script, args, real, calls = sys.argv[1], sys.argv[2:], runpy.run_path, []

    def run_path(path, **k):
        calls.append(path)
        if len(calls) > 1:                                                     # go2_same_moments_sim.py starts go2_branch_record.py
            return real(path, **k)
        import gymnasium as gym
        import rsl_rl.runners
        make = gym.make

        def longer(task, cfg, render_mode):
            if os.environ.get("TOY_ERROR"):
                raise RuntimeError("made-up error")
            cfg.episode_length_s = 20.0
            env = make(task, cfg, render_mode)
            if os.environ.get("TOY_HANG"):
                env.close = lambda: time.sleep(1200)
            return env
        gym.make = longer
        if os.environ.get("TOY_HANG"):
            import isaaclab.app
            launch = isaaclab.app.AppLauncher

            def launcher(args):
                return NS(app=NS(close=lambda: time.sleep(1200)))
            launcher.add_app_launcher_args = launch.add_app_launcher_args
            isaaclab.app.AppLauncher = launcher
        runner = rsl_rl.runners.Runner

        def init(self, env, cfg, log_dir, device):
            self.alg = type("Alg", (), {})()
            self.alg.policy = Actor()
        runner.__init__, runner.get_inference_policy = init, lambda self, device: self.alg.policy.act_inference
        sys.argv = [str(RSL / script), *args]                                  # without the toy's own policy
        return real(str(RSL / script), **k)
    runpy.run_path = run_path
    sys.argv = [str(HERE / "go2_branch_toy.py"), *args]
    real(str(HERE / "go2_branch_toy.py"), run_name="__main__")


if __name__ == "__main__":
    main()
