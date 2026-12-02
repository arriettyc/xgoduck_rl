"""Scratch SitStand: episode battery variation, HOME head and rolled-back starts."""

from copy import deepcopy
from dataclasses import dataclass, fields, replace
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
import torch
from mjlab.managers import EventTermCfg, RewardTermCfg, CurriculumTermCfg
from mjlab.viewer.viewer_config import ViewerConfig

from mjlab_microduck.tasks import MicroduckOnPolicyRunner, mdp
from mjlab_microduck.tasks.fine_tuning import WarmupPpoCfg
from mjlab_microduck.tasks.sitstand_finetune import seated_or_fallen_start
from mjlab_microduck.tasks.xgoduck_rl_cfg import PrivateCheckpointRunnerCfg


def sample_battery(env, env_ids, voltage_range=(6.5, 8.0)):
    """One shared supply per robot, re-sampled per episode; BAM applies sag."""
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


def scratch_ground_start(env, env_ids, flat_back_fraction=.5, **params):
    seated_or_fallen_start(env, env_ids, **params)
    ids = env_ids.long()
    back = env._finetune_start_family[ids] == 2
    flat = back & (torch.rand(len(ids), device=env.device) < flat_back_fraction)
    if not hasattr(env, "_scratch_start_family"):
        env._scratch_start_family = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    # 0 seated, 1 belly, 2 flat back, 3 partially rolled back (either side).
    env._scratch_start_family[ids] = env._finetune_start_family[ids]
    env._scratch_start_family[ids[back & ~flat]] = 3
    if flat.any():
        yaw = torch.rand(int(flat.sum()), device=env.device) * 2 * math.pi - math.pi
        c, s = torch.cos(yaw / 2) / math.sqrt(2), torch.sin(yaw / 2) / math.sqrt(2)
        env.sim.data.qpos[ids[flat], 3:7] = torch.stack([c, s, -c, s], dim=1)
    fallen = ids[env._finetune_fallen_start[ids]]
    if len(fallen):
        if not hasattr(env, "_scratch_support_vertices"):
            env._scratch_support_vertices = _support_vertices(env)
        w, x, y, z = env.sim.data.qpos[fallen, 3:7].unbind(dim=1)
        world_z = torch.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], dim=1)
        lowest = (world_z @ env._scratch_support_vertices.T).amin(dim=1)
        env.sim.data.qpos[fallen, 2] = .001 - lowest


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
    fresh = env.episode_length_buf <= 1
    env._scratch_stand_hold[fresh] = 0
    env._scratch_ever_stood[fresh] = False
    feet = env.scene["feet_ground_contact"].data.found.reshape(env.num_envs, -1).bool().all(dim=1)
    stable = ((command.command[:, 0] < .5) & (cos_tilt > math.cos(math.radians(15)))
              & (z > command._stand_z - .015) & feet
              & (robot.data.root_link_lin_vel_w.norm(dim=1) < .1)
              & (robot.data.root_link_ang_vel_w.norm(dim=1) < .5))
    env._scratch_stand_hold = torch.where(stable, env._scratch_stand_hold + env.step_dt, 0.)
    env._scratch_ever_stood |= env._scratch_stand_hold >= 1.
    for i, name in enumerate(("seated", "belly", "back", "rolled")):
        members = env._scratch_start_family == i
        env.extras["log"][f"Metrics/ever_stable_stand/{name}"] = (
            (members & env._scratch_ever_stood).sum() / members.sum().clamp_min(1))
    return torch.lerp(recovery_scale*coarse, fine, gate)


def head_action_acceleration(env):
    manager = env.action_manager
    delta = (manager.action - 2*manager.prev_action + manager.prev_prev_action)[:, 5:9]
    env.extras["log"]["Metrics/head_action_acceleration_rms"] = delta.square().mean().sqrt()
    return delta.square().sum(dim=1)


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
    cfg.events["set_ground_state"].func = scratch_ground_start
    cfg.events["set_ground_state"].params.update(face_up_roll_max=math.pi/2, flat_back_fraction=.5)
    cfg.events["battery_supply"] = EventTermCfg(func=sample_battery, mode="reset", params={"voltage_range": (6.5, 8.0)})
    robot = cfg.scene.entities["robot"]
    robot.articulation.actuators = tuple(replace(a, vin_range=(6.5, 8.0)) for a in robot.articulation.actuators)
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(func=head_home_tracking, weight=1.5,
        params={"std": .5, "fine_std": .12, "fine_weight": .5, "recovery_scale": .5})
    cfg.rewards["head_action_acceleration"] = RewardTermCfg(func=head_action_acceleration, weight=0.)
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
