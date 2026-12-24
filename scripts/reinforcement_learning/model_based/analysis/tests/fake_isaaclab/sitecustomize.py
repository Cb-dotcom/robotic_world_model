"""A stand-in for Isaac Lab, only for test_go2_condition_run.py: put this folder first on PYTHONPATH.

The real recorder and the real fall test then run on a toy environment. Nothing here says anything about physics.
FAKE_BREAK=reset lets a reset overwrite the mass; FAKE_BREAK=curriculum switches a command curriculum on.
FAKE_BREAK=raise lets step 50 fail; with `hang` in FAKE_BREAK every close() hangs, as Isaac's did.
"""
import os
import sys
import types
from types import SimpleNamespace as NS

if os.environ.get("FAKE_ISAACLAB"):
    BREAK = os.environ.get("FAKE_BREAK") or ""

    def hang_or(end):
        import time
        return (lambda: time.sleep(1000)) if "hang" in BREAK else end

    def module(name, **content):
        m = sys.modules[name] = types.ModuleType(name)
        m.__path__ = []
        m.__dict__.update(content)
        return m

    class AppLauncher:
        def __init__(self, args):
            self.app = NS(close=hang_or(lambda: os._exit(0)))              # as the real one: hides the exit code of a crash

        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", default=None)
            parser.add_argument("--headless", action="store_true")

    class EventTermCfg:
        def __init__(self, func, mode, params):
            self.func, self.mode, self.params = func, mode, params

    class RecorderTerm:
        def __init__(self, env):
            self._env = env

    def add_base_mass(env, env_ids, low, high):
        import torch
        view = env.scene["robot"].root_physx_view
        m = view.get_masses()
        m[:, 0] = 6.9 + low + (high - low) * torch.rand(len(m))
        view.set_masses(m, torch.arange(len(m)))

    class View:
        """Keeps masses, centre-of-mass poses and principal inertias; set_inertias ignores what is off the diagonal."""
        def __init__(self, n):
            import torch
            self.m, self.c = torch.ones(n, 3), torch.zeros(n, 3, 3)
            self.m[:, 0], self.c[:, 0, 0] = 6.9, 0.02
            self.d = torch.tensor([0.1, 0.2, 0.3]).repeat(n, 3, 1)
            self.q = torch.tensor([0., 0.05, 0., 1.]).repeat(n, 3, 1)
            self.q /= self.q.norm(dim=-1, keepdim=True)

        def get_masses(self):
            return self.m.clone()

        def set_masses(self, v, ids):
            self.m[ids] = v[ids]

        def get_coms(self):
            import torch
            return torch.cat([self.c, self.q], -1)

        def set_coms(self, v, ids):
            self.c[ids], self.q[ids] = v[ids][..., :3], v[ids][..., 3:]

        def _axes(self):
            from scipy.spatial.transform import Rotation
            import torch
            return torch.tensor(Rotation.from_quat(self.q.reshape(-1, 4).numpy()).as_matrix(),
                                dtype=torch.float32).reshape(*self.m.shape, 3, 3)

        def get_inertias(self):
            import torch
            R = self._axes()
            return (R @ torch.diag_embed(self.d) @ R.mT).reshape(*self.m.shape, 9)

        def set_inertias(self, v, ids):
            import torch
            m = v[ids].reshape(-1, *self.m.shape[1:], 3, 3)
            self.d[ids] = torch.diagonal(m, dim1=-2, dim2=-1)

        def get_root_transforms(self):
            import torch
            return torch.tensor([0., 0, 0, 0, 0, 0, 1]).repeat(len(self.m), 1)

        def get_root_velocities(self):
            import torch
            return torch.zeros(len(self.m), 6)

    class ManagerBasedRLEnv:
        def __init__(self, cfg):
            import torch
            self.sim, self.physics_dt = NS(step=lambda render: None), 0.005
            self.cfg, self.num_envs, self.device = cfg, cfg.scene.num_envs, "cpu"
            n = self.num_envs
            torch.manual_seed(cfg.seed)
            self.step_dt, self.max_episode_length_s, self.max_episode_length = 0.02, 20.0, 1000
            self.common_step_counter, self.episode_length_buf = 0, torch.zeros(n, dtype=torch.long)
            view = View(n)
            data = NS(root_lin_vel_b=torch.zeros(n, 3), joint_acc=torch.zeros(n, 12),
                      default_joint_pos=torch.zeros(1, 12), soft_joint_pos_limits=torch.zeros(1, 12, 2))
            robot = NS(root_physx_view=view, data=data, joint_names=["j"] * 12,
                       find_bodies=lambda name: ([0], ["base"]))
            z4 = torch.zeros(n, 4)
            sensor = NS(data=NS(current_air_time=z4, last_air_time=z4, current_contact_time=z4, last_contact_time=z4),
                        body_names=["f"] * 4, find_bodies=lambda name: ([0, 1, 2, 3], ["f"] * 4))
            self.scene = dict(robot=robot, contact_forces=sensor)
            self.command = torch.rand(n, 3)
            self.command_manager = NS(get_command=lambda name: self.command, compute=lambda dt: None,
                                      get_term=lambda name: NS(cfg=cfg.commands.base_velocity))
            zero = torch.zeros(n, 12)
            self.action_manager = NS(action=zero, prev_action=zero, process_action=self._action)
            self.reward_manager = NS(active_terms=["alive"], _step_reward=torch.ones(n, 1), compute=lambda dt: torch.ones(n) * dt,
                                     get_term_cfg=lambda name: NS(weight=1.0, params={}))
            self.termination_manager = NS(active_terms=["base_contact", "time_out"], compute=self._terminate)
            self.observation_manager = NS(compute_group=lambda name: self._obs()[name])
            self.curriculum_manager = NS(active_terms=["lin_vel_cmd_levels"] if BREAK == "curriculum" else [])
            terms = [(k, t) for k, t in vars(cfg.events).items() if t is not None]

            def push(name):
                raise ValueError(name)
            self.event_manager = NS(active_terms={"startup": [k for k, t in terms if t.mode == "startup"]}, get_term_cfg=push)
            recorder = getattr(cfg, "recorders", None)
            r = recorder.transitions.class_type(self) if recorder else None
            self.recorder_manager = NS(record_pre_step=r.record_pre_step if r else lambda: None,
                                       record_post_step=r.record_post_step if r else lambda: None,
                                       record_pre_reset=r.record_pre_reset if r else lambda ids: None)
            for _, t in terms:
                if t.mode == "startup":
                    t.func(self, None, **t.params)
            self.obs_buf, self.extras = self._obs(), {}
            self.unwrapped = self

        def _action(self, a):
            self.action_manager.prev_action, self.action_manager.action = self.action_manager.action, a.clone()

        def _obs(self):
            import torch
            s = torch.full((self.num_envs, 45), float(self.common_step_counter))
            fell = getattr(self, "reset_terminated", torch.zeros(self.num_envs, dtype=torch.bool))
            return dict(policy=s, system_state=s, system_action=self.action_manager.action,
                        system_contact=torch.zeros(self.num_envs, 8), system_termination=fell.float()[:, None])

        def _terminate(self):
            import torch
            fall = torch.rand(self.num_envs) < 1e-3
            late = self.episode_length_buf >= self.max_episode_length
            return fall, late

        def _reset_idx(self, env_ids):
            self.episode_length_buf[env_ids] = 0
            if "reset" in BREAK and self.common_step_counter > 0:
                self.scene["robot"].root_physx_view.m[env_ids, 0] = 6.9
            self.extras["log"] = {"Episode_Reward/track_lin_vel_xy_exp": 0.5}

        def reset(self):
            import torch
            self._reset_idx(torch.arange(self.num_envs))

        def step(self, action):
            if "raise" in BREAK and self.common_step_counter == 50:
                raise ValueError("made-up failure at step 50")
            self.action_manager.process_action(action)
            self.recorder_manager.record_pre_step()
            self.episode_length_buf += 1
            self.common_step_counter += 1
            self.reset_terminated, self.reset_time_outs = self.termination_manager.compute()
            self.reset_buf = self.reset_terminated | self.reset_time_outs
            self.reward_buf = self.reward_manager.compute(self.step_dt)
            self.obs_buf = self._obs()
            self.recorder_manager.record_post_step()
            ids = self.reset_buf.nonzero().squeeze(-1)
            if len(ids):
                self.recorder_manager.record_pre_reset(ids)
                self._reset_idx(ids)
            self.command_manager.compute(dt=self.step_dt)
            return self.obs_buf, self.reward_buf, self.reset_buf, dict(self.extras, time_outs=self.reset_time_outs)

        def close(self):
            hang_or(lambda: None)()

    class Wrapper:
        def __init__(self, env, clip_actions=None):
            self.env, self.unwrapped = env, env.unwrapped
            env.reset()

        def __getattr__(self, name):
            return getattr(self.env, name)

        def get_observations(self):
            return self.unwrapped.obs_buf

    class Runner:
        def __init__(self, env, cfg, log_dir=None, device=None):
            import torch
            self.net = torch.nn.Linear(45, 12)
            self.alg = NS(policy=self.net)

        def get_inference_policy(self, device=None):
            return lambda obs: self.net(obs["policy"] * 0)

    def hydra_task_config(task, entry):
        def decorator(func):
            def wrapper():
                def run():
                    group = NS(enable_corruption=False)
                    names = ("policy", "system_state", "system_action", "system_contact", "system_termination")
                    cfg = NS(scene=NS(num_envs=1), sim=NS(device="cpu"), seed=0, commands=NS(base_velocity=NS(
                        resampling_time_range=(10.0, 10.0))), observations=NS(**{k: group for k in names}), events=NS(
                        push_robot=None, add_base_mass=EventTermCfg(add_base_mass, "startup", dict(low=-1.0, high=3.0))))
                    agent = NS(seed=0, class_name="Runner", clip_actions=None, device="cpu", resume=None, load_run=None,
                               load_checkpoint=None, run_name=None, logger=None, experiment_name=None, to_dict=dict)
                    func(cfg, agent)
                try:
                    run()
                except Exception:                                 # as hydra: print the error, then exit 1
                    import traceback
                    traceback.print_exc()
                    sys.exit(1)
            return wrapper
        return decorator

    module("isaaclab")
    module("isaaclab.app", AppLauncher=AppLauncher)
    module("isaaclab.envs", ManagerBasedRLEnv=ManagerBasedRLEnv, DirectMARLEnvCfg=int, DirectRLEnvCfg=int,
           ManagerBasedRLEnvCfg=int)
    module("isaaclab.utils")
    module("isaaclab.utils.assets", retrieve_file_path=lambda path: path)
    module("isaaclab.managers", EventTermCfg=EventTermCfg, RecorderTerm=RecorderTerm, RecorderTermCfg=NS)
    module("isaaclab.managers.recorder_manager", DatasetExportMode=NS(EXPORT_NONE=0), RecorderManagerBaseCfg=NS)
    module("isaaclab_rl")
    module("isaaclab_rl.rsl_rl", RslRlVecEnvWrapper=Wrapper)
    module("isaaclab_tasks")
    module("isaaclab_tasks.utils")
    module("isaaclab_tasks.utils.hydra", hydra_task_config=hydra_task_config)
    module("mbrl")
    module("mbrl.tasks")
    module("rsl_rl")
    module("rsl_rl.runners", Runner=Runner)
    module("gymnasium", make=lambda task, cfg=None, render_mode=None: ManagerBasedRLEnv(cfg))
