"""Scratch SitStand: five episode types, low battery, HOME head and recovery."""

from copy import deepcopy
from dataclasses import dataclass, fields, replace
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
import torch
from mjlab.managers import EventTermCfg, RewardTermCfg, CurriculumTermCfg, SceneEntityCfg
from mjlab.viewer.viewer_config import ViewerConfig

from mjlab_microduck.tasks import MicroduckOnPolicyRunner, mdp
from mjlab_microduck.tasks.fine_tuning import WarmupPpoCfg
from mjlab_microduck.tasks.sitstand_finetune import (
    seated_or_fallen_start, RecoveryStartCommand, RecoveryStartCommandCfg,
)
from mjlab_microduck.tasks.xgoduck_rl_cfg import PrivateCheckpointRunnerCfg

START_FAMILIES = ("cycle", "seated", "belly", "back", "rolled")


class ScratchPostureCommand(RecoveryStartCommand):
    def __init__(self, cfg, env):
        if cfg.initial_stand_s <= 0 or cfg.sit_s <= 0 or cfg.initial_stand_s + cfg.sit_s >= env.cfg.episode_length_s:
            raise ValueError("The cycle needs positive Stand/Sit durations and time for a final Stand")
        super().__init__(cfg, env)

    def compute(self, dt):
        families = getattr(self._env_ref, "_scratch_start_family", None)
        cycle = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device) if families is None else families == 0
        age = self._env_ref.episode_length_buf * self._env_ref.step_dt
        phase = torch.where(age < self.cfg.initial_stand_s, 0,
                            torch.where(age < self.cfg.initial_stand_s + self.cfg.sit_s, 1, 2))
        self.cycle_phase = torch.where(cycle, phase, 0)
        if self.cfg.schedule_cycle:
            self.vel_command_b[:] = 0
            self.vel_command_b[cycle & (phase == 1), 0] = 1
            self.time_left[:] = 1e6  # Episode schedule replaces random command resampling.
        super().compute(dt)


@dataclass(kw_only=True)
class ScratchPostureCommandCfg(RecoveryStartCommandCfg):
    initial_stand_s: float = 3.
    sit_s: float = 4.
    schedule_cycle: bool = True
    class_type: type = ScratchPostureCommand

    def build(self, env):
        return ScratchPostureCommand(self, env)


def sample_battery(env, env_ids, voltage_range=(6.5, 8.0)):
    """One shared supply per robot, re-sampled per episode; BAM applies sag."""
    if env_ids is None or len(env_ids) == 0:
        return
    voltage = torch.empty((len(env_ids), 1), device=env.device).uniform_(*voltage_range)
    for actuator in env.scene["robot"].actuators:
        actuator.vin_tensor[env_ids] = voltage


def _support_vertices(env):
    """HOME collision hull in root coordinates, after live collision overrides."""
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
    data.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
    data.qpos[7:] = env.scene["robot"].data.default_joint_pos[0].cpu().numpy()
    mujoco.mj_forward(model, data)
    floors = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
    vertices = []
    for g in range(model.ngeom):
        if not (model.geom(g).name or "").endswith("_collision") or not any(
            model.geom_contype[g] & model.geom_conaffinity[f]
            or model.geom_contype[f] & model.geom_conaffinity[g] for f in floors
        ):
            continue
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError("Expected mesh-only robot collision geometry")
        mesh = model.geom_dataid[g]
        start = model.mesh_vertadr[mesh]
        points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        vertices.append(points @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    if not vertices:
        raise ValueError("Scratch starts require robot collision meshes and a flat floor")
    vertices = np.concatenate(vertices)
    # Only hull vertices can minimize floor distance; avoid N_env x N_mesh memory.
    return torch.tensor(vertices[ConvexHull(vertices).vertices], device=env.device, dtype=torch.float32)


def scratch_ground_start(env, env_ids, episode_probabilities=(.1, .2, .2, .3, .2),
                         rolled_angle_range=(math.pi/12, math.pi/2), **params):
    if env_ids is None or len(env_ids) == 0:
        return
    if len(rolled_angle_range) != 2 or not 0 < rolled_angle_range[0] <= rolled_angle_range[1] <= math.pi/2:
        raise ValueError("Rolled angle range must be positive and no more than 90 degrees")
    ids = env_ids.long()
    weights = torch.tensor(episode_probabilities, device=env.device, dtype=torch.float32)
    if weights.shape != (5,) or (weights < 0).any() or not torch.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Expected five finite nonnegative episode probabilities with positive total")
    families = torch.multinomial(weights, len(ids), replacement=True)
    if not hasattr(env, "_scratch_start_family"):
        env._scratch_start_family = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env._scratch_start_family[ids] = families
    for family in range(5):
        selected = ids[families == family]
        if not len(selected):
            continue
        options = dict(params, standing_prob=float(family == 0), sitting_prob=float(family == 1),
                       face_down_prob=float(family == 2), face_up_prob=float(family >= 3),
                       face_up_roll_max=0.)
        if family == 0:
            options["sitting_tilt_max"] = 0.  # Standing cycle starts at HOME, with random yaw.
        seated_or_fallen_start(env, selected, **options)
        if family == 4:
            # Exclude near-flat poses: independently sample 15–90° to either side.
            theta = torch.empty(len(selected), device=env.device).uniform_(*rolled_angle_range)
            theta *= torch.randint(0, 2, (len(selected),), device=env.device)*2 - 1
            c, s = torch.cos(theta/2), torch.sin(theta/2)
            w, x, y, z = env.sim.data.qpos[selected, 3:7].unbind(dim=1)
            env.sim.data.qpos[selected, 3:7] = torch.stack(
                [w*c-z*s, x*c+y*s, y*c-x*s, w*s+z*c], dim=1)
    home_ids = ids[families != 1]
    if len(home_ids):
        if not hasattr(env, "_scratch_support_vertices"):
            env._scratch_support_vertices = _support_vertices(env)
        env.sim.data.qpos[home_ids, 7:] = env.scene["robot"].data.default_joint_pos[home_ids]
        env.sim.data.qvel[home_ids] = 0
        w, x, y, z = env.sim.data.qpos[home_ids, 3:7].unbind(dim=1)
        world_z = torch.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], dim=1)
        lowest = (world_z @ env._scratch_support_vertices.T).amin(dim=1)
        env.sim.data.qpos[home_ids, 2] = .001 - lowest


def head_home_tracking(env, std=.5, fine_std=.12, fine_weight=.5, recovery_scale=.5):
    coarse = mdp.head_pose_tracking(env, std=std)
    fine = mdp.head_pose_tracking(env, std=std, fine_std=fine_std, fine_weight=fine_weight)
    robot = env.scene["robot"]
    q = robot.data.root_link_quat_w
    cos_tilt = 1 - 2*(q[:, 1].square() + q[:, 2].square())
    tilt_gate = ((cos_tilt - math.cos(math.radians(35))) /
                 (math.cos(math.radians(15)) - math.cos(math.radians(35)))).clamp(0, 1)
    command = env.command_manager.get_term("twist")
    target_z = torch.where(command.command[:, 0] > .5, command._sit_z, command._stand_z)
    z = robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    gate = tilt_gate * (1 - (z - target_z).abs() / .02).clamp(0, 1)
    joint = env._head_pose_neck_ids
    backlash = env._head_pose_bl_ids
    mask = env._head_pose_bl_mask
    error = robot.data.joint_pos[:, joint] + robot.data.joint_pos[:, backlash]*mask - robot.data.default_joint_pos[:, joint]
    velocity = robot.data.joint_vel[:, joint] + robot.data.joint_vel[:, backlash]*mask
    env.extras["log"]["Metrics/head_home_rmse_rad"] = error.square().mean().sqrt()
    env.extras["log"]["Metrics/head_velocity_rms_rad_s"] = velocity.square().mean().sqrt()
    env.extras["log"]["Metrics/base_supply_v"] = robot.actuators[0].vin_tensor.mean()
    env.extras["log"]["Metrics/base_supply_min_v"] = robot.actuators[0].vin_tensor.min()
    env.extras["log"]["Metrics/base_supply_max_v"] = robot.actuators[0].vin_tensor.max()
    head_action_acceleration(env)  # Log from the first rollout, before its penalty ramps up.
    # Training telemetry is a current-episode latch, not held-out success rate.
    if not hasattr(env, "_scratch_stand_hold"):
        env._scratch_stand_hold = torch.zeros(env.num_envs, device=env.device)
        env._scratch_ever_stood = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._scratch_cycle_stages = torch.zeros((env.num_envs, 3), dtype=torch.bool, device=env.device)
        env._scratch_metric_phase = command.cycle_phase.clone()
    fresh = env.episode_length_buf <= 1
    env._scratch_stand_hold[fresh] = 0
    env._scratch_ever_stood[fresh] = False
    env._scratch_cycle_stages[fresh] = False
    changed = env._scratch_metric_phase != command.cycle_phase
    env._scratch_stand_hold[changed] = 0
    env._scratch_metric_phase = command.cycle_phase.clone()
    feet = env.scene["feet_ground_contact"].data.found.reshape(env.num_envs, -1).bool().all(dim=1)
    sitting = command.command[:, 0] > .5
    stable = ((cos_tilt > math.cos(math.radians(15)))
              & (z > target_z - .015) & (~sitting | (z < target_z + .015)) & feet
              & (robot.data.root_link_lin_vel_w.norm(dim=1) < .1)
              & (robot.data.root_link_ang_vel_w.norm(dim=1) < .5))
    env._scratch_stand_hold = torch.where(stable, env._scratch_stand_hold + env.step_dt, 0.)
    held = env._scratch_stand_hold >= 1.
    env._scratch_ever_stood |= held & ~sitting
    cycle = env._scratch_start_family == 0
    completed_phase = (held & cycle & (sitting == (command.cycle_phase == 1))).nonzero().flatten()
    env._scratch_cycle_stages[completed_phase, command.cycle_phase[completed_phase]] = True
    env.extras["log"]["Metrics/stand_sit_stand_complete"] = (
        (cycle & env._scratch_cycle_stages.all(dim=1)).sum() / cycle.sum().clamp_min(1))
    for i, name in enumerate(START_FAMILIES):
        members = env._scratch_start_family == i
        env.extras["log"][f"Metrics/ever_stable_stand/{name}"] = (
            (members & env._scratch_ever_stood).sum() / members.sum().clamp_min(1))
    return torch.lerp(recovery_scale*coarse, fine, gate)


def head_action_acceleration(env):
    manager = env.action_manager
    delta = (manager.action - 2*manager.prev_action + manager.prev_prev_action)[:, 5:9]
    # A second difference needs three actual actions, not reset-padding zeros.
    valid = manager.get_term("joint_pos").history_steps >= 3
    energy = delta.square() * valid[:, None]
    env.extras["log"]["Metrics/head_action_acceleration_rms"] = (
        energy.sum() / (4 * valid.sum().clamp_min(1))).sqrt()
    return energy.sum(dim=1)


def update_action_rate_curriculum(env, env_ids):
    """Refresh the next control step's weight without waiting for a reset."""
    term = env.curriculum_manager.get_term_cfg("action_rate_weight")
    weight = term.func(env, env_ids, **term.params)
    env.extras["log"]["Curriculum/action_rate_weight"] = weight[0]


def configure_scratch_env(cfg):
    cfg.viewer.width, cfg.viewer.height, cfg.viewer.max_extra_envs = 640, 480, 0
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = .65, -20., 135.
    cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_BODY
    cfg.viewer.entity_name, cfg.viewer.body_name = "robot", "trunk_base"
    cfg.viewer.lookat = (0., 0., .05)
    head = cfg.commands["head_pose"]
    head.ranges = tuple((0., 0.) for _ in range(4))
    cfg.curriculum.pop("head_pose_range", None)
    cfg.events.pop("push_robot", None)
    cfg.curriculum.pop("push_magnitude", None)
    cfg.curriculum["action_rate_weight"].params["interpolate"] = True
    cfg.events["smooth_action_rate"] = EventTermCfg(func=update_action_rate_curriculum, mode="step")
    command = cfg.commands["twist"]
    cfg.commands["twist"] = ScratchPostureCommandCfg(**{
        f.name: getattr(command, f.name) for f in fields(command) if f.name != "class_type"})
    cfg.events["set_ground_state"].func = scratch_ground_start
    start = cfg.events["set_ground_state"]
    start.params = {key: value for key, value in start.params.items()
                    if key not in ("face_down_prob", "face_up_prob", "sitting_prob", "standing_prob")}
    start.params["episode_probabilities"] = (.1, .2, .2, .3, .2)
    start.params["rolled_angle_range"] = (math.pi/12, math.pi/2)
    cfg.events["battery_supply"] = EventTermCfg(func=sample_battery, mode="reset", params={"voltage_range": (6.5, 8.0)})
    robot = cfg.scene.entities["robot"]
    robot.articulation.actuators = tuple(replace(a, vin_range=(6.5, 8.0)) for a in robot.articulation.actuators)
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(func=head_home_tracking, weight=1.5,
        params={"std": .5, "fine_std": .12, "fine_weight": .5, "recovery_scale": .5})
    cfg.rewards["head_action_acceleration"] = RewardTermCfg(func=head_action_acceleration, weight=0.)
    # Pays the back→belly roll that cos(tilt) terms cannot see (Δ=2 per full roll).
    cfg.rewards["belly_roll_progress"] = RewardTermCfg(func=mdp.belly_roll_progress, weight=2.,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "gate_z_below": 0., "gate_tilt_above_deg": 40.})
    cfg.curriculum["head_smoothness"] = CurriculumTermCfg(func=mdp.reward_weight, params={
        "reward_name": "head_action_acceleration", "weight_stages": [
            {"step": 0, "weight": 0.}, {"step": 100*24, "weight": -.01},
            {"step": 500*24, "weight": -.05}]})
    return cfg


class SitStandScratchRunner(MicroduckOnPolicyRunner):
    def save(self, path, infos=None):
        self.current_learning_iteration = self.alg.completed_updates
        path = str(Path(path).with_name(f"model_scratch_{self.alg.completed_updates}.pt"))
        super().save(path, {**(infos or {}), "kind": "sitstand_scratch"})

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        checkpoint = torch.load(path, weights_only=True, map_location=map_location or self.device)
        if load_cfg == {"actor": True}:
            self.alg.actor.load_state_dict(checkpoint["actor_state_dict"], strict=strict)
            return checkpoint.get("infos")
        if load_cfg is not None or (checkpoint.get("infos") or {}).get("kind") != "sitstand_scratch":
            raise ValueError("Resume requires a complete scratch-training checkpoint")
        self.alg.load(checkpoint, strict=strict)
        self.current_learning_iteration = self.alg.completed_updates
        self.env.unwrapped.common_step_counter = checkpoint["infos"]["env_state"]["common_step_counter"]
        update_action_rate_curriculum(self.env.unwrapped, None)
        return checkpoint["infos"]

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        self.current_learning_iteration = self.alg.completed_updates
        return super().learn(num_learning_iterations, init_at_random_ep_len=False)


@dataclass
class ScratchPpoCfg(WarmupPpoCfg):
    warmup_iterations: int = 50
    critic_learning_rate: float = 2e-4
    freeze_actor_normalization: bool = False


def scratch_rl_cfg(base):
    cfg = PrivateCheckpointRunnerCfg(**{f.name: deepcopy(getattr(base, f.name)) for f in fields(base)})
    cfg.algorithm = ScratchPpoCfg(**{f.name: deepcopy(getattr(base.algorithm, f.name)) for f in fields(base.algorithm)})
    cfg.algorithm.class_name = "mjlab_microduck.tasks.fine_tuning:WarmupPPO"
    cfg.algorithm.learning_rate, cfg.algorithm.schedule = 1e-4, "fixed"
    cfg.algorithm.entropy_coef = .003
    cfg.actor.distribution_cfg["init_std"] = .35
    cfg.max_iterations, cfg.save_interval = 2000, 100
    cfg.experiment_name, cfg.run_name = "xgoduck_sitstand_scratch", "scratch_home_head_low_voltage"
    return cfg
