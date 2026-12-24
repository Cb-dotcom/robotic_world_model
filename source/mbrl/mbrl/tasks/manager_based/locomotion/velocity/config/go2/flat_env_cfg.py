# SPDX-License-Identifier: BSD-3-Clause
# Go2 RWM env config — mirrors the ANYmal-D RWM config structure
# (mbrl.tasks.manager_based.locomotion.velocity.config.anymal_d.flat_env_cfg)
# but extends the upstream Isaac Lab Go2 rough env.

import math

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.envs.mdp.events import push_by_setting_velocity

from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import (
    UnitreeGo2RoughEnvCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ObservationsCfg,
    RewardsCfg,
)

from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip

import mbrl.tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import feet_slide as isaac_feet_slide
from mbrl.mbrl.envs.mdp.commands import UniformVelocityCommand_Visualize, SampleUniformVelocityCommand


# ---------------------------------------------------------------------------
# Rewards (mirror RewardsCfg_TRAIN from RWM ANYmal-D)
# ---------------------------------------------------------------------------
@configclass
class RewardsCfg_TRAIN(RewardsCfg):
    stand_still = RewTerm(
        func=mdp.joint_pos_stand_still,
        weight=-1.0,
        params={"command_name": "base_velocity", "threshold": 0.05},
    )
    feet_slide = RewTerm(
        func=isaac_feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )


# ---------------------------------------------------------------------------
# Base Flat env — mirror AnymalDFlatEnvCfg
#
# Paper-faithful reward weights from RWM paper Table S6 (ANYmal-D column),
# applied to Go2 as the closest morphological template (both are quadrupeds).
# This explicitly overrides EVERY reward weight to avoid silent inheritance
# from upstream Isaac Lab Go2 configs, which inflate tracking weights 1.5x
# and drive PPO to a degenerate scoot policy.
#
# Reference: Li, Krause, Hutter, "Robotic World Model" (arXiv:2501.10100), Table S6.
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2FlatEnvCfg(UnitreeGo2RoughEnvCfg):

    rewards: RewardsCfg_TRAIN = RewardsCfg_TRAIN()

    def __post_init__(self):
        # post init of parent (Go2 rough env)
        super().__post_init__()

        # Paper Table S6 (ANYmal-D column) — full explicit override.
        # Do NOT rely on upstream Go2 defaults for any of these.
        self.rewards.track_lin_vel_xy_exp.weight = 1.0      # paper w_vxy
        self.rewards.track_ang_vel_z_exp.weight = 0.5       # paper w_ωz
        self.rewards.lin_vel_z_l2.weight = -2.0             # paper w_vz
        self.rewards.ang_vel_xy_l2.weight = -0.05           # paper w_ωxy
        self.rewards.dof_torques_l2.weight = -2.5e-5        # paper w_qτ
        self.rewards.dof_acc_l2.weight = -2.5e-7            # paper w_q̈
        self.rewards.action_rate_l2.weight = -0.01          # paper w_ȧ
        self.rewards.feet_air_time.weight = 0.5             # paper w_fa
        # Go2 morphology calibration: lower swing-time threshold from 0.5s
        # (ANYmal-D default, ~50kg robot with slow natural cadence) to 0.25s,
        # which is achievable for Go2 (~15kg, faster cadence) during velocity
        # tracking. Without this, feet_air_time stays negative for any
        # reasonable gait on Go2. Paper precedent: G1 had w_fa = 0.0 because
        # the term was morphologically incompatible; our case is milder
        # (recalibrate, not remove).
        self.rewards.feet_air_time.params["threshold"] = 0.25
        self.rewards.flat_orientation_l2.weight = -5.0      # paper w_g
        self.rewards.dof_pos_limits.weight = 0.0            # not in paper, off
        self.rewards.stand_still.weight = -1.0              # paper w_c (collision proxy)

        # Flat terrain
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        # No height scanner (Open Item 5: strip for flat, matches ANYmal-D flat)
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None

        # No terrain curriculum
        self.curriculum.terrain_levels = None


# ---------------------------------------------------------------------------
# Init env — mirror AnymalDFlatEnvCfg_INIT
# (Init actually uses rough terrain for warm-up; upstream RWM convention.)
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2FlatEnvCfg_INIT(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Revert rewards to Init defaults
        self.rewards.flat_orientation_l2.weight = 0.0
        self.rewards.dof_torques_l2.weight = -1.0e-5
        self.rewards.feet_air_time.weight = 0.125

        # Revert to generated rough terrain, easy difficulty, no curriculum
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.terrain_generator.difficulty_range = (0.0, 0.0)
        self.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs"].proportion = 0.0
        self.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"].proportion = 0.0
        self.scene.terrain.terrain_generator.sub_terrains["boxes"].proportion = 0.0
        self.scene.terrain.terrain_generator.sub_terrains["random_rough"].proportion = 1.0
        self.scene.terrain.terrain_generator.sub_terrains["hf_pyramid_slope"].proportion = 0.0
        self.scene.terrain.terrain_generator.sub_terrains["hf_pyramid_slope_inv"].proportion = 0.0


# ---------------------------------------------------------------------------
# Pretrain observations — mirror ObservationsCfg_PRETRAIN
# Adds system_state (45), system_action (12), system_contact (8),
# system_termination (1) observation groups for the world-model heads.
# ---------------------------------------------------------------------------
@configclass
class ObservationsCfg_PRETRAIN(ObservationsCfg):

    @configclass
    class SystemStateCfg(ObsGroup):

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        joint_torque = ObsTerm(func=mdp.joint_effort)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemActionCfg(ObsGroup):

        pred_actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemExtensionCfg(ObsGroup):
        pass

    @configclass
    class SystemContactCfg(ObsGroup):

        # Go2 body names are lowercase: .*_thigh, .*_foot
        # ANYmal-D used ALL CAPS .*THIGH, .*FOOT — different convention.
        thigh_contact = ObsTerm(
            func=mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_thigh"),
                "threshold": 1.0,
            },
        )
        foot_contact = ObsTerm(
            func=mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "threshold": 1.0,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class SystemTerminationCfg(ObsGroup):

        # Go2 base body name is "base" (same as ANYmal-D)
        base_contact = ObsTerm(
            func=mdp.body_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
                "threshold": 1.0,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    system_state: SystemStateCfg = SystemStateCfg()
    system_action: SystemActionCfg = SystemActionCfg()
    # system_extension: SystemExtensionCfg = SystemExtensionCfg()
    system_contact: SystemContactCfg = SystemContactCfg()
    system_termination: SystemTerminationCfg = SystemTerminationCfg()


# ---------------------------------------------------------------------------
# Pretrain env — mirror AnymalDFlatEnvCfg_PRETRAIN
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2FlatEnvCfg_PRETRAIN(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Go2 reward fix: match stock Isaac Lab Go2 flat reward tuning.
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.flat_orientation_l2.weight = -2.5


    observations: ObservationsCfg_PRETRAIN = ObservationsCfg_PRETRAIN()


# ---------------------------------------------------------------------------
# Baseline env — flat terrain, RWM-style rewards, ONLY the policy
# observation group (no world-model groups). This is the comparison
# baseline against which RWM/RWM-U are reported.
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2FlatEnvCfg_BASELINE(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Go2 reward fix: match stock Isaac Lab Go2 flat reward tuning.
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.flat_orientation_l2.weight = -2.5

    # No observation override — keep only the default 'policy' group from
    # the parent ObservationsCfg. No system_* groups because there is no
    # world model in the baseline.
    pass

# ---------------------------------------------------------------------------
# Finetune env — mirror AnymalDFlatEnvCfg_FINETUNE: small real-env scene (10)
# + uniform commands; bulk of training is the 8192 imagined envs (runner cfg).
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2FlatEnvCfg_FINETUNE(UnitreeGo2FlatEnvCfg_PRETRAIN):
    def __post_init__(self):
        super().__post_init__()

        # Go2 reward fix: match stock Isaac Lab Go2 flat reward tuning.
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.flat_orientation_l2.weight = -2.5
        self.scene.num_envs = 10
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.commands.base_velocity.class_type = SampleUniformVelocityCommand

@configclass
class UnitreeGo2FlatEnvCfg_VISUALIZE(UnitreeGo2FlatEnvCfg_PRETRAIN):

    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for visualize
        self.scene.num_envs = 10
        self.scene.env_spacing = 2.5
        # disable randomization for visualize
        self.observations.policy.enable_corruption = False
        # remove random pushing event
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        # override commands
        self.commands.base_velocity.class_type = UniformVelocityCommand_Visualize
        self.commands.base_velocity.resampling_time_range = (2.0, 2.0)
        # override randomization
        self.events.reset_base.func = mdp.reset_root_state_uniform_visualize
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0), "yaw": (1.57, 1.57)},
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
        }
        self.events.reset_robot_joints.func = mdp.reset_joints_by_scale_visualize

# ---------------------------------------------------------------------------
# Broad pretrain env — Pretrain + re-enabled push_robot so the world-model
# training buffer contains near-fall and fall transitions (the termination
# head needs fall positives; the narrow fall-free buffer is the diagnosed
# coverage gap). Used ONLY for WM pretraining. The eval/benchmark task
# (Pretrain-v0) stays push-free, so every prior real-env number stays comparable.
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2FlatEnvCfg_PRETRAIN_BROAD(UnitreeGo2FlatEnvCfg_PRETRAIN):
    def __post_init__(self):
        super().__post_init__()
        # 2x upstream push amplitude (-0.5→-1.0), slightly more frequent:
        # tips a ~15 kg Go2 often enough to log falls while walking stays
        # dominant (~2 pushes / 20 s episode). THE knob to tune: too few
        # falls → raise to ±1.5; pretrain stops walking → drop to ±0.7.
        self.events.push_robot = EventTerm(
            func=push_by_setting_velocity,
            mode="interval",
            interval_range_s=(8.0, 12.0),
            params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
        )


# ---------------------------------------------------------------------------
# Start-policy envs (decision 14 Nov 2026, doubt E15): the Pretrain env (same 45-dim world-model
# contract and rewards) plus the plan v6 fall definition as a termination, and the same rule OR-ed
# into system_termination. The June walker fell at 0.2-0.3 m/s without any termination.
#   START        : policy observes base velocity (48-dim, as the June walker)
#   START_NOVEL  : no base velocity in the policy (45-dim); the critic keeps it (asymmetric)
# ---------------------------------------------------------------------------
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402


@configclass
class UnitreeGo2FlatEnvCfg_START(UnitreeGo2FlatEnvCfg_PRETRAIN):
    def __post_init__(self):
        super().__post_init__()
        self.terminations.plan_fall = DoneTerm(func=mdp.plan_fall)
        self.observations.system_termination.base_contact.func = mdp.base_contact_or_plan_fall


@configclass
class ObservationsCfg_START_NOVEL(ObservationsCfg_PRETRAIN):
    critic: ObservationsCfg.PolicyCfg = ObservationsCfg.PolicyCfg()


@configclass
class UnitreeGo2FlatEnvCfg_START_NOVEL(UnitreeGo2FlatEnvCfg_START):
    observations: ObservationsCfg_START_NOVEL = ObservationsCfg_START_NOVEL()

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.base_lin_vel = None
        self.observations.critic.height_scan = None
        self.observations.critic.enable_corruption = False


# ---------------------------------------------------------------------------
# Start-policy iteration 2 (14 Nov 2026 evening): Start-v0 + gait-quality terms.
# Start-v0 fixed the low-speed falls but shuffled (clearance 0.9-2.8 cm at 0.2-0.6 m/s, trot index
# 0.56-0.79 at 0.2-0.45 m/s). Added terms come from Isaac Lab's Spot flat task (Unitree's own Go2
# recipe already uses air_time_variance from it):
#   foot_clearance  spot foot_clearance_reward, target foot z 0.08 m, std 0.05, tanh_mult 2.0, w 0.5
#   gait            spot GaitReward, diagonal pairs FL+RR / FR+RL, std 0.1, max_err 0.2, w 1.0
#   air_time_var    spot air_time_variance_penalty, w -1.0
# Everything else = Start-v0 (fall termination and label, Pretrain rewards and contract).
# ---------------------------------------------------------------------------
from isaaclab.managers import RewardTermCfg  # noqa: E402
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot import mdp as spot_mdp  # noqa: E402


@configclass
class UnitreeGo2FlatEnvCfg_START_GAIT(UnitreeGo2FlatEnvCfg_START):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.foot_clearance = RewardTermCfg(
            func=spot_mdp.foot_clearance_reward, weight=0.5,
            params={"std": 0.05, "tanh_mult": 2.0, "target_height": 0.08,
                    "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")})
        self.rewards.gait = RewardTermCfg(
            func=spot_mdp.GaitReward, weight=1.0,
            params={"std": 0.1, "max_err": 0.2, "velocity_threshold": 0.5,
                    "synced_feet_pair_names": (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot")),
                    "asset_cfg": SceneEntityCfg("robot"), "sensor_cfg": SceneEntityCfg("contact_forces")})
        self.rewards.air_time_variance = RewardTermCfg(
            func=spot_mdp.air_time_variance_penalty, weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")})


# ---------------------------------------------------------------------------
# Start-policy iteration 3 (decision 15 Nov 2026, the last one): Start-v0 + three terms of Unitree's own Go2
# velocity task (unitree_rl_lab 4960b84, robots/go2/velocity_env_cfg.py), copied unchanged:
#   joint_pos       joint_position_penalty, w -0.7 (stand_still_scale 5.0, velocity_threshold 0.3)
#   dof_pos_limits  w -10.0 (was 0.0)
#   action_rate_l2  w -0.1  (was -0.01)
# No Spot clearance/gait terms. Reason: Start-Gait-v0 stood tall on straight legs (video, 15 Nov); our
# ANYmal-paper reward has no term that holds the leg posture. Everything else = Start-v0.
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2FlatEnvCfg_START_POSTURE(UnitreeGo2FlatEnvCfg_START):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.joint_pos = RewardTermCfg(
            func=mdp.joint_position_penalty, weight=-0.7,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "stand_still_scale": 5.0,
                    "velocity_threshold": 0.3})
        self.rewards.dof_pos_limits.weight = -10.0
        self.rewards.action_rate_l2.weight = -0.1


# ---------------------------------------------------------------------------
# Start-policy iteration 4 (decision 16 Nov 2026): Unitree's FULL Go2 velocity recipe (unitree_rl_lab 4960b84,
# robots/go2/velocity_env_cfg.py RewardsCfg + command curriculum), not a partial copy. Iteration 3 copied only
# three penalties and stood still. Every reward term and weight below is Unitree's.
# Kept from Start-v0 (deliberate, for the world-model contract and comparable evaluation): observations
# (policy sees base velocity), robot asset and actuators, events, plan v6 fall termination (+ base contact,
# instead of Unitree's 0.8 rad bad_orientation), heading-command mode, command LIMITS (= Start-v0 ranges, so
# the Start-v0 evaluation distribution is reachable), PPO runner (Baseline, actor 128x3).
# Deviation: undesired_contacts omits Unitree's "Head_.*" bodies (not confirmed in our Go2 asset).
# Not Unitree's: stand_still (ANYmal-paper collision proxy) removed; Unitree's joint_pos x5 covers standing.
# Evaluate and record this policy in the Start-v0 task (same observations; full command ranges).
# ---------------------------------------------------------------------------
from isaaclab.managers import CurriculumTermCfg as CurrTerm  # noqa: E402


@configclass
class UnitreeGo2FlatEnvCfg_START_UNITREE(UnitreeGo2FlatEnvCfg_START):
    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        # -- task
        r.track_lin_vel_xy_exp.weight = 1.5
        r.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.25)
        r.track_ang_vel_z_exp.weight = 0.75
        r.track_ang_vel_z_exp.params["std"] = math.sqrt(0.25)
        # -- base
        r.lin_vel_z_l2.weight = -2.0
        r.ang_vel_xy_l2.weight = -0.05
        r.joint_vel = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.001)
        r.dof_acc_l2.weight = -2.5e-7
        r.dof_torques_l2.weight = -2e-4
        r.action_rate_l2.weight = -0.1
        r.dof_pos_limits.weight = -10.0
        r.energy = RewardTermCfg(func=mdp.unitree_energy, weight=-2e-5)
        # -- robot
        r.flat_orientation_l2.weight = -2.5
        r.joint_pos = RewardTermCfg(
            func=mdp.joint_position_penalty, weight=-0.7,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "stand_still_scale": 5.0,
                    "velocity_threshold": 0.3})
        # -- feet
        r.feet_air_time.weight = 0.1
        r.feet_air_time.params["threshold"] = 0.5
        r.air_time_variance = RewardTermCfg(
            func=mdp.unitree_air_time_variance_penalty, weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")})
        r.feet_slide.weight = -0.1
        # -- other
        r.undesired_contacts = RewardTermCfg(
            func=mdp.undesired_contacts, weight=-1.0,
            params={"threshold": 1.0,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_hip", ".*_thigh", ".*_calf"])})
        r.stand_still = None
        # -- commands: Unitree's start ranges, standing share and curriculum; limits = the Start-v0 ranges
        cmd = self.commands.base_velocity
        limit_x, limit_y = tuple(cmd.ranges.lin_vel_x), tuple(cmd.ranges.lin_vel_y)
        cmd.rel_standing_envs = 0.1
        cmd.ranges.lin_vel_x = (-0.1, 0.1)
        cmd.ranges.lin_vel_y = (-0.1, 0.1)
        self.curriculum.lin_vel_cmd_levels = CurrTerm(
            func=mdp.unitree_lin_vel_cmd_levels,
            params={"reward_term_name": "track_lin_vel_xy_exp", "limit_lin_vel_x": limit_x, "limit_lin_vel_y": limit_y})


# ---------------------------------------------------------------------------
# E16 reward check (plan v6 §4 reward contract, 18 Nov 2026): s2's training rewards (START_UNITREE, every term
# and weight unchanged) on the full Start-v0 command ranges with the curriculum off, so that the recorded
# reward terms cover the commands imagination samples. Recording only; no training.
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2FlatEnvCfg_START_UNITREE_CHECK(UnitreeGo2FlatEnvCfg_START_UNITREE):
    def __post_init__(self):
        super().__post_init__()
        levels = self.curriculum.lin_vel_cmd_levels.params
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = tuple(levels["limit_lin_vel_x"])
        cmd.ranges.lin_vel_y = tuple(levels["limit_lin_vel_y"])
        self.curriculum.lin_vel_cmd_levels = None


# ---------------------------------------------------------------------------
# Control for a policy update inside the world model: the same update of the start policy s2 in the simulator.
# Rewards as in START_UNITREE_CHECK. Commands, pushes, floors and the rate of fresh starts follow the imagined
# environment (model_based/envs, configs/go2_flat_cfg.py); test_go2_control_walker.py compares the two.
# ---------------------------------------------------------------------------
@configclass
class UnitreeGo2FlatEnvCfg_START_UNITREE_CONTROL(UnitreeGo2FlatEnvCfg_START_UNITREE_CHECK):
    def __post_init__(self):
        super().__post_init__()
        cmd = self.commands.base_velocity
        cmd.resampling_time_range = (2.0, 2.38)            # 100 to 119 steps
        cmd.rel_standing_envs = 0.02
        cmd.heading_command = False                        # the turning speed itself is drawn
        cmd.ranges.heading = None
        self.events.push_robot = EventTerm(
            func=push_by_setting_velocity, mode="interval", interval_range_s=(0.96, 1.9),     # 48 to 95 steps
            params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}})
        # half of the model's training rows are from the x0.30 floor; must stay the last startup event
        self.events.two_floors = EventTerm(
            func=mdp.two_floors, mode="startup", params={"share": 0.5, "scale": 0.3, "nominal": (0.8, 0.6)})
        # imagination: 39.05 % of the 256-step episodes start from a reset state = one per 655.6 steps
        self.episode_length_s = 13.1
        # the model predicts thigh contacts only
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [".*_thigh"]
