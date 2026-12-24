"""Runs the real rsl_rl/train.py on the CPU without a simulator: the simulator's packages are empty stand-ins, the robots are a toy.
With CFG as the only argument it prints the resolved control settings as JSON instead. Started by test_go2_control_walker.py."""
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import runpy
import sys
import types


class Empty(type):
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return empty(name)

    def __call__(cls, *a, **k):
        return cls

    def __or__(cls, other):
        return cls
    __ror__ = __or__

    def __iter__(cls):
        return iter(())


def empty(name):
    return Empty(name, (), {})


class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("omni", "carb", "pxr", "isaacsim", "usdrt"):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__getattr__ = lambda name: getattr(empty("module"), name)
        return m

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, Finder())
TASK = "Template-Isaac-Velocity-Flat-Unitree-Go2-Start-Unitree-Control-v0"
if sys.argv[1:] == ["CFG"]:
    import mbrl.tasks  # noqa: F401
    from isaaclab_tasks.utils.hydra import register_task_to_hydra
    e, a = register_task_to_hydra(TASK, "rsl_rl_cfg_entry_point")
    r, c, o = e.rewards, e.commands.base_velocity, e.observations.policy
    terms = {k: v for k, v in vars(r).items() if v is not None and v.weight != 0}
    print("CFG " + json.dumps(dict(
        weights={k: v.weight for k, v in terms.items()}, thigh=r.undesired_contacts.params["sensor_cfg"].body_names,
        air=r.feet_air_time.params["threshold"], std=[r.track_lin_vel_xy_exp.params["std"], r.track_ang_vel_z_exp.params["std"]],
        command=dict(x=c.ranges.lin_vel_x, y=c.ranges.lin_vel_y, yaw=c.ranges.ang_vel_z, heading=c.heading_command, standing=c.rel_standing_envs, hold=c.resampling_time_range),
        push=[e.events.push_robot.interval_range_s, e.events.push_robot.params["velocity_range"]], events=[k for k, v in vars(e.events).items() if v is not None],
        startup_last=[k for k, v in vars(e.events).items() if v is not None and v.mode == "startup"][-1], floors=e.events.two_floors.params, robot_friction=[e.events.physics_material.params[k] for k in ("static_friction_range", "dynamic_friction_range")],
        episode_s=e.episode_length_s, dt=e.sim.dt * e.decimation, corruption=o.enable_corruption,
        noise={k: [v.noise.n_min, v.noise.n_max] for k, v in vars(o).items() if getattr(v, "noise", None)},
        curriculum=[k for k, v in vars(e.curriculum).items() if v is not None], done=[k for k, v in vars(e.terminations).items() if v is not None],
        agent={k: getattr(a, k) for k in ("num_steps_per_env", "max_iterations", "clip_actions", "class_name")}, ppo=vars(a.algorithm),
        num_envs=e.scene.num_envs), default=str))
    sys.stdout.flush()
    os._exit(0)

import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

torch.set_num_threads(1)
app = types.ModuleType("isaaclab.app")


class AppLauncher:
    app = types.SimpleNamespace(close=lambda: None)

    def __init__(self, args):
        pass

    @staticmethod
    def add_app_launcher_args(parser):
        parser.add_argument("--device", default=None)
        parser.add_argument("--headless", action="store_true")


app.AppLauncher = AppLauncher
sys.modules["isaaclab.app"] = app


class Toy:
    num_actions, max_episode_length, steps = 12, 655, 0

    def __init__(self, cfg):
        self.cfg, self.num_envs, self.device = cfg, cfg.scene.num_envs, "cpu"
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.unwrapped = self

    def get_observations(self):
        return TensorDict({"policy": torch.randn(self.num_envs, 48)}, batch_size=[self.num_envs])

    def step(self, action):
        self.steps += 1
        if self.steps == int(os.environ.get("TOY_BREAK", -1)):
            raise RuntimeError("toy simulator broke")
        self.episode_length_buf += 1
        out = self.episode_length_buf >= self.max_episode_length
        self.episode_length_buf[out] = 0
        return self.get_observations(), -action.square().sum(1), out.long(), {"time_outs": out}

    def close(self):
        if os.environ.get("TOY_BREAK"):
            __import__("time").sleep(3600)


import gymnasium  # noqa: E402
import isaaclab_rl.rsl_rl  # noqa: E402
gymnasium.make = lambda task, cfg, render_mode=None: Toy(cfg)
isaaclab_rl.rsl_rl.RslRlVecEnvWrapper = lambda env, clip_actions=None: env
train = Path(__file__).resolve().parents[3] / "rsl_rl" / "train.py"
sys.path.insert(0, str(train.parent))
sys.argv = [str(train), *sys.argv[1:]]
runpy.run_path(str(train), run_name="__main__")
