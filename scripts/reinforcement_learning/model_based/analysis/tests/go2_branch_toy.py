"""Run rsl_rl/go2_branch_record.py on the CPU without a simulator (used by test_go2_branch_record.py).

Real code: the script, its library, the recorder hooks of record_pre_reset_transitions.py and IsaacLab's own
ManagerBasedRLEnv.step, InteractiveScene.reset_to, Articulation writers and data, DCMotor, ContactSensor, action, command
and recorder managers and RslRlVecEnvWrapper. Toy: PhysX (an unstable box on four spring legs, deterministic), the
observation / reward / termination / event managers and the policy.
Usage: go2_branch_toy.py <arguments of go2_branch_record.py>;  TOY_BREAK=branches makes the last test fail,
TOY_BREAK=load lets a restore change the mass, TOY_BREAK=field:NAME restores a wrong value of that field; TOY_COMPARE=1 writes <out>_fields.json: the largest difference
per field between every replayed step without a start error and the recorded step.
"""
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace as NS

RSL = Path(__file__).resolve().parents[3] / "rsl_rl"


class Any(type):                                  # stands for every class or function of a missing module
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Any(name, (), {})

    def __call__(cls, *a, **k):
        return cls


class StubModule(ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Any(name, (), {})


class Stubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    TOP = {"omni", "pxr", "isaacsim", "carb", "usdrt", "isaaclab_tasks", "mbrl"}

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.TOP or name in ("isaaclab.app", "rsl_rl.runners"):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return StubModule(spec.name)

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, Stubs())

import torch  # noqa: E402
import isaaclab.envs as envs  # noqa: E402
from isaaclab.actuators import DCMotorCfg  # noqa: E402
from isaaclab.assets.articulation import articulation, articulation_data  # noqa: E402
from isaaclab.envs import mdp  # noqa: E402
from isaaclab.managers import ActionManager, CommandManager, RecorderManager  # noqa: E402
from isaaclab.scene.interactive_scene import InteractiveScene  # noqa: E402
from isaaclab.sensors.contact_sensor import contact_sensor  # noqa: E402
from isaaclab.utils import math as mu  # noqa: E402

BODIES = ["base", "FL_foot", "FR_foot", "RL_foot", "RR_foot"]
SENSOR_BODIES = ["FR_foot", "FL_foot", "RL_foot", "RR_foot", "base"]      # another order, as in the simulator
JOINTS = [f"{leg}_{j}_joint" for j in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
GROUND = NS(static_friction=1.0, dynamic_friction=1.0, friction_combine_mode="multiply")       # read back, no effect here
LEGS = torch.tensor([[0.2, 0.15, -0.3], [0.2, -0.15, -0.3], [-0.2, 0.15, -0.3], [-0.2, -0.15, -0.3]])


class Physics:
    """The articulation view and the contact view in one object; quaternions are xyzw as in PhysX."""

    def __init__(self, n):
        self.count = n
        self.shared_metatype = NS(link_count=5, dof_count=12, link_names=BODIES, dof_names=JOINTS, fixed_base=False)
        self.root = torch.zeros(n, 7)
        self.root[:, 6] = 1.0
        self.vel, self.q, self.qd = torch.zeros(n, 6), torch.zeros(n, 12), torch.zeros(n, 12)
        self.tau = torch.zeros(n, 12)
        self.com = torch.tensor([0.0, 0, 0, 0, 0, 0, 1]).repeat(n, 5, 1)
        self.inertia = torch.diag(torch.tensor([0.1, 0.2, 0.3])).reshape(9).repeat(n, 5, 1)
        self.mass = 6.0 + 0.1 * torch.arange(n)[:, None].repeat(1, 5)

    def get_root_transforms(self): return self.root
    def get_root_velocities(self): return self.vel.clone()
    def get_dof_positions(self): return self.q.clone()
    def get_dof_velocities(self): return self.qd.clone()
    def get_coms(self): return self.com.clone()
    def get_inertias(self): return self.inertia.clone()
    def set_masses(self, x, indices): self.mass[indices] = x[indices]
    def set_coms(self, x, indices): self.com[indices] = x[indices]
    def set_inertias(self, x, indices): self.inertia[indices] = x[indices]
    def get_link_accelerations(self): return torch.zeros(self.count, 5, 6)
    def get_masses(self): return self.mass.clone()
    def get_material_properties(self): return torch.ones(self.count, 5, 3)
    def set_root_transforms(self, x, indices): self.root[indices] = x[indices]
    def set_root_velocities(self, x, indices): self.vel[indices] = x[indices]
    def set_dof_positions(self, x, indices): self.q[indices] = x[indices]
    def set_dof_velocities(self, x, indices): self.qd[indices] = x[indices]
    def set_dof_actuation_forces(self, x, indices): self.tau[indices] = x[indices]

    def get_link_transforms(self):
        quat = mu.convert_quat(self.root[:, 3:], to="wxyz")
        legs = LEGS.repeat(self.count, 1, 1)
        legs[..., 2] -= 0.05 * self.q[:, 8:12]
        out = self.root[:, None].repeat(1, 5, 1)
        out[:, 1:, :3] += mu.quat_apply(quat[:, None].repeat(1, 4, 1), legs)
        return out

    def get_net_contact_forces(self, dt):         # in the sensor's body order
        low = self.get_link_transforms()[:, 1:, 2] < 0.02
        f = torch.zeros(self.count, 5, 3)
        f[:, [1, 0, 2, 3], 2] = 50.0 * low
        return f.view(-1, 3)

    def step(self, dt=0.005):
        quat = mu.convert_quat(self.root[:, 3:], to="wxyz")
        up = mu.quat_apply(quat, torch.tensor([0.0, 0, 1]).repeat(self.count, 1))
        lean = torch.cross(torch.tensor([0.0, 0, 1]).repeat(self.count, 1), up, dim=1)
        weight = torch.zeros(self.count, 3)       # of the body, at its centre of mass
        weight[:, 2] = -9.81 * self.mass[:, 0]
        turn = torch.cross(mu.quat_apply(quat, self.com[:, 0, :3]), weight, dim=1)
        legs = torch.stack([self.q[:, 0] - self.q[:, 1], self.q[:, 4] - self.q[:, 6], 0.1 * self.q[:, 3]], 1)
        self.qd = self.qd + dt * (self.tau - 0.2 * self.qd) / 0.05
        self.q = self.q + dt * self.qd
        self.vel[:, 3:] += dt * (30 * lean + 8.6 * mu.quat_apply(quat, legs) + turn - 1.0 * self.vel[:, 3:])
        self.vel[:, :3] = 0.9 * self.vel[:, :3] + 0.01 * self.qd[:, :3]
        w = self.vel[:, 3:]
        angle = w.norm(dim=1)
        quat = mu.quat_mul(mu.quat_from_angle_axis(angle * dt, w / angle.clamp_min(1e-12)[:, None]), quat)
        self.root[:, 3:] = mu.convert_quat(mu.normalize(quat), to="xyzw")
        self.root[:, :3] += dt * self.vel[:, :3]
        self.root[:, 2] = 0.3 * up[:, 2]


def make_robot(view):
    sim_view = NS(get_gravity=lambda: (0.0, 0.0, -9.81), update_articulations_kinematic=lambda: None)
    articulation_data.SimulationManager = NS(get_physics_sim_view=lambda: sim_view)
    r = object.__new__(articulation.Articulation)
    n = view.count
    r._root_physx_view, r._device, r._ALL_INDICES = view, "cpu", torch.arange(n)
    r._data = d = articulation_data.ArticulationData(view, "cpu")
    d.joint_names, d.body_names = JOINTS, BODIES
    r._external_force_b = torch.zeros(n, 5, 3)
    r._external_torque_b, r._external_wrench_positions_b = torch.zeros(n, 5, 3), torch.zeros(n, 5, 3)
    r._use_global_wrench_frame = r.has_external_wrench = r.uses_external_wrench_positions = r._has_implicit_actuators = False
    for k in ("joint_pos_target", "joint_vel_target", "joint_effort_target", "computed_torque", "applied_torque",
              "soft_joint_vel_limits", "default_joint_pos", "default_joint_vel"):
        setattr(d, k, torch.zeros(n, 12))
    r._joint_pos_target_sim, r._joint_vel_target_sim, r._joint_effort_target_sim = (torch.zeros(n, 12) for _ in range(3))
    d.joint_pos_limits = d.soft_joint_pos_limits = torch.tensor([-1.5, 1.5]).repeat(n, 12, 1)
    cfg = DCMotorCfg(joint_names_expr=[".*"], effort_limit=23.5, saturation_effort=23.5, velocity_limit=30.0, stiffness=25.0, damping=0.5)
    r.actuators = dict(legs=cfg.class_type(cfg, JOINTS, slice(None), n, "cpu", armature=torch.zeros(n, 12), friction=torch.zeros(n, 12)))
    r._debug_vis_handle = None
    r._clear_callbacks = lambda: None
    return r


def make_sensor(view):
    s = object.__new__(contact_sensor.ContactSensor)
    n = view.count
    s.cfg = NS(history_length=3, track_pose=False, track_contact_points=False, track_air_time=True, filter_prim_paths_expr=[],
               update_period=0.005, force_threshold=1.0)
    s._num_envs, s._num_bodies, s._device, s._is_visualizing, s._debug_vis_handle = n, 5, "cpu", False, None
    s._sim_physics_dt = 0.005
    s._contact_physx_view, s._body_physx_view = view, NS(prim_paths=[f"/World/envs/env_0/Robot/{b}" for b in SENSOR_BODIES])
    s._timestamp, s._timestamp_last_update, s._is_outdated = torch.zeros(n), torch.zeros(n), torch.ones(n, dtype=torch.bool)
    s._data = contact_sensor.ContactSensorData()
    s._data.net_forces_w, s._data.net_forces_w_history = torch.zeros(n, 5, 3), torch.zeros(n, 3, 5, 3)
    for k in ("last_air_time", "current_air_time", "last_contact_time", "current_contact_time"):
        setattr(s._data, k, torch.zeros(n, 5))
    s._clear_callbacks = lambda: None
    return s


class Toy:                                        # base of the toy managers
    def __init__(self, env): self.env = env
    def reset(self, env_ids=None): return {}
    def compute(self, **k): return None


class Observations(Toy):
    def compute_group(self, name):
        e = self.env
        d, term = e.scene["robot"].data, e.command_manager.get_command("base_velocity")
        if name == "system_state":
            return torch.cat([mdp.base_lin_vel(e), mdp.base_ang_vel(e), mdp.projected_gravity(e), d.joint_pos, d.joint_vel, d.applied_torque], 1)
        if name == "system_action":
            return mdp.last_action(e)
        if name == "system_contact":
            f = e.scene["contact_forces"].data.net_forces_w_history.norm(dim=-1).amax(1) > 1
            return torch.cat([f[:, :4], f[:, :4]], 1).float()
        if name == "system_termination":
            return Terminations.fallen(e)[:, None].float()
        clean = torch.cat([mdp.base_lin_vel(e), mdp.base_ang_vel(e), mdp.projected_gravity(e), term, d.joint_pos, d.joint_vel, mdp.last_action(e)], 1)
        return clean + 0.5 * (2 * torch.rand_like(clean) - 1)

    def compute(self, update_history=False):
        return {k: self.compute_group(k) for k in ("policy", "system_state", "system_action", "system_contact", "system_termination")}


class Terminations(Toy):
    active_terms = ["time_out", "plan_fall"]

    @staticmethod
    def fallen(e):
        d = e.scene["robot"].data
        return (d.root_pos_w[:, 2] < 0.15) | (d.projected_gravity_b[:, 2] > -0.5)

    def compute(self):
        self.terminated = self.fallen(self.env)
        self.time_outs = self.env.episode_length_buf >= self.env.max_episode_length
        return self.terminated | self.time_outs


class Rewards(Toy):
    active_terms = ["upright", "timer"]

    def compute(self, dt):
        feet = self.env.scene["contact_forces"].data.current_contact_time[:, :4].sum(1)
        self._step_reward = torch.stack([-self.env.scene["robot"].data.projected_gravity_b[:, 2], feet], 1)
        return self._step_reward.sum(1) * dt

    def get_term_cfg(self, name): return NS(weight=1.0, params=dict(std=0.5, cfg=self))


class Events(Toy):
    available_modes = ["reset"]

    @property
    def active_terms(self):
        return dict(startup=[k for k, t in vars(self.env.cfg.events).items() if getattr(t, "mode", "") == "startup"])

    def apply(self, mode, env_ids, global_env_step_count):
        r, n = self.env.scene["robot"], len(env_ids)
        yaw = 6.28 * torch.rand(n) - 3.14
        pose = torch.cat([torch.rand(n, 2), torch.full((n, 1), 0.3), mu.quat_from_euler_xyz(0 * yaw, 0 * yaw, yaw)], 1)
        r.write_root_pose_to_sim(pose, env_ids=env_ids)
        r.write_root_velocity_to_sim(torch.zeros(n, 6), env_ids=env_ids)
        r.write_joint_state_to_sim(torch.zeros(n, 12), torch.zeros(n, 12), env_ids=env_ids)


class ToyEnv(envs.ManagerBasedRLEnv):
    def __init__(self, cfg):
        n = cfg.scene.num_envs
        torch.manual_seed(cfg.seed)
        self.cfg, self.extras, self.common_step_counter, self._sim_step_counter = cfg, {}, 0, 0
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        view = Physics(n)
        self.view = view
        self.sim = NS(device="cpu", has_gui=lambda: False, has_rtx_sensors=lambda: False, is_playing=lambda: True,
                      forward=lambda: None, step=lambda render: view.step())
        s = self.scene = object.__new__(InteractiveScene)
        s.cfg, s._ALL_INDICES, s._terrain = NS(num_envs=n, lazy_sensor_update=True), torch.arange(n), None
        s._deformable_objects, s._rigid_objects, s._rigid_object_collections, s._surface_grippers, s._extras = {}, {}, {}, {}, {}
        s._articulations, s._sensors = dict(robot=make_robot(view)), dict(contact_forces=make_sensor(view))
        self.command_manager = CommandManager(NS(base_velocity=cfg.commands.base_velocity), self)
        self.recorder_manager = RecorderManager(cfg.recorders, self)
        self.action_manager = ActionManager(NS(joint_pos=mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.25)), self)
        self.observation_manager, self.termination_manager = Observations(self), Terminations(self)
        self.reward_manager, self.event_manager, self.curriculum_manager = Rewards(self), Events(self), Toy(self)
        for name in self.event_manager.active_terms["startup"]:
            term = getattr(cfg.events, name)
            term.func(self, None, **term.params)

    def close(self):
        pass


class Runner:
    def __init__(self, env, cfg, log_dir, device):
        self.alg = NS(policy=torch.nn.Linear(48, 12, bias=False))

    def get_inference_policy(self, device):
        policy = self.alg.policy                  # bound now, as act_inference of the real runner
        return lambda obs: policy(obs["policy"])


def config():
    ranges = mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=(-1, 1), lin_vel_y=(-1, 1), ang_vel_z=(-1, 1), heading=(-3.14, 3.14))
    command = mdp.UniformVelocityCommandCfg(asset_name="robot", heading_command=True, rel_standing_envs=0.02,
                                            ranges=ranges, resampling_time_range=(10.0, 10.0), debug_vis=False)
    return NS(seed=0, scene=NS(num_envs=1, terrain=NS(prim_path="/World/ground", physics_material=GROUND)), sim=NS(device="cpu", dt=0.005, render_interval=4), decimation=4, episode_length_s=6.0,
              events=NS(push_robot=1), commands=NS(base_velocity=command), is_finite_horizon=False, wait_for_textures=False,
              observations=NS(policy=NS(enable_corruption=True),
                              **{f"system_{k}": NS(enable_corruption=False) for k in ("state", "action", "contact", "termination")}))


def toy_policy(path):
    """Pushes the box back with the hips; the observation noise makes it fall now and then."""
    w = torch.zeros(12, 48)
    for joint, sign in ((0, 1), (1, -1)):
        w[joint, 7], w[joint, 3] = 7.0 * sign, -1.0 * sign         # roll: gravity y, rate x
    for joint, sign in ((4, 1), (6, -1)):
        w[joint, 6], w[joint, 4] = -7.0 * sign, -1.0 * sign        # pitch: gravity x, rate y
    w[3, 9], w[8, 10], w[9, 11] = 0.5, 0.5, 0.5
    torch.save(dict(model_state_dict=dict(weight=w)), path)


if __name__ == "__main__":
    import isaaclab.app
    import isaaclab_tasks.utils.hydra
    import rsl_rl.runners
    sys.path.insert(0, str(RSL))
    sys.path.insert(0, str(RSL.parent / "model_based" / "analysis"))

    def launcher(args):
        return NS(app=NS(close=lambda: None))
    launcher.add_app_launcher_args = lambda parser: (parser.add_argument("--headless", action="store_true"),
                                                     parser.add_argument("--device", default="cpu"))
    isaaclab.app.AppLauncher = launcher
    agent = NS(seed=0, device="cpu", clip_actions=None, class_name="Runner", to_dict=dict, resume=False, load_run=None,
               load_checkpoint=None, run_name="", logger="tensorboard")
    isaaclab_tasks.utils.hydra.hydra_task_config = lambda task, entry: lambda f: lambda: f(config(), agent)
    rsl_rl.runners.Runner = Runner
    import friction_shift
    friction_shift.read_materials = lambda: [("/World/ground/m", GROUND.static_friction, GROUND.dynamic_friction, "multiply")]
    import gymnasium as gym
    gym.make = lambda task, cfg, render_mode: ToyEnv(cfg)
    if os.environ.get("TOY_BREAK", "").startswith("field:"):
        import go2_branch_lib as lib
        full_restore, field = lib.restore, os.environ["TOY_BREAK"][6:]
        lib.restore = lambda base, snap, *a, **k: full_restore(base, dict(snap, **{field: snap[field] + 1}), *a, **k)
    if os.environ.get("TOY_BREAK") == "load":
        import go2_branch_lib as lib
        full_restore = lib.restore

        def restore_and_lose_the_load(base, *a, **k):
            full_restore(base, *a, **k)
            base.view.mass[3, 0] = 6.3
        lib.restore = restore_and_lose_the_load
    if os.environ.get("TOY_BREAK") == "branches":
        import go2_branch_lib as lib
        lib.branch_columns = lambda *a: 1 / 0
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    if os.environ.get("TOY_COMPARE"):
        import json
        import go2_branch_lib as lib
        run_round, worst = lib.run_round, {}

        def compared(env, rec, policy, trace, jobs, steps, feet, replay=False, sigma=None, **k):
            buf = run_round(env, rec, policy, trace, jobs, steps, feet, replay=replay, sigma=sigma, **k)
            for j in jobs if replay and not sigma else []:
                rows = slice(j["start"], j["fall"] + 1)
                for key, v in buf.data.items():
                    a, b = v[:j["fall"] + 1 - j["start"], j["env"]].astype(float), trace[key][rows, j["env"]].astype(float)
                    worst[key] = max(worst.get(key, 0.0), float(abs(a - b).max()))
            Path(f"{out}_fields.json").write_text(json.dumps(worst))
            return buf
        lib.run_round = compared
    if "--versions" not in sys.argv:
        policy = out.parent / f"{out.name}_policy.pt"
        toy_policy(policy)
        sys.argv += ["--checkpoint", str(policy)]
    runpy.run_path(str(RSL / "go2_branch_record.py"), run_name="__main__")
