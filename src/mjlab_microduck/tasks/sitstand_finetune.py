"""Seated/fallen episode starts and installed-runtime action filtering."""

from dataclasses import dataclass, fields
import math

import mujoco
import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

from mjlab_microduck.robot.xgoduck_com import load_runtime_profile
from mjlab_microduck.tasks import mdp


class RuntimeFilteredPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        profile = load_runtime_profile()
        if self.target_names != profile["joint_order"] or cfg.clip is not None:
            raise ValueError("Runtime filtering requires the installed joint order and unclipped actions")
        self.filtered = torch.zeros_like(self._raw_actions)
        self.history_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.alpha = torch.tensor([
            profile["action_alpha_head"] if name.startswith(("head_", "neck_"))
            else profile["action_alpha_leg"] for name in self.target_names
        ], device=env.device)

    def process_actions(self, actions):
        super().process_actions(actions)
        # Keep raw actions for PPO/history; only the physical target is filtered.
        self.filtered.mul_(self.alpha).add_(self._raw_actions * (1 - self.alpha))
        self._processed_actions = self.filtered * self._scale + self._offset
        self.history_steps.add_(1)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.filtered[slice(None) if env_ids is None else env_ids] = 0
        self.history_steps[slice(None) if env_ids is None else env_ids] = 0


@dataclass(kw_only=True)
class RuntimeFilteredPositionActionCfg(JointPositionActionCfg):
    def build(self, env):
        return RuntimeFilteredPositionAction(self, env)


class RecoveryStartCommand(mdp.SitStandCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._was_sitting = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        fallen = getattr(self._env_ref, "_finetune_fallen_start", None)
        if fallen is not None:
            self.vel_command_b[env_ids[fallen[env_ids]]] = 0

    def compute(self, dt):
        # New episodes first request Stand. Fallen-start episodes keep that goal;
        # seated-start episodes subsequently exercise ordinary Sit/Stand commands.
        fresh = self._env_ref.episode_length_buf <= 1
        fallen = getattr(self._env_ref, "_finetune_fallen_start", fresh)
        self.vel_command_b[fresh | fallen] = 0
        super().compute(dt)
        sitting = self.vel_command_b[:, 0] > .5
        entering_sit = sitting & ~self._was_sitting
        if entering_sit.any():
            # Command computation precedes observation creation: the first Sit
            # observation sees zero action history, and its target starts fresh.
            self._env_ref.action_manager.reset(entering_sit.nonzero().flatten())
        self._was_sitting[:] = sitting


@dataclass(kw_only=True)
class RecoveryStartCommandCfg(mdp.SitStandCommandCfg):
    class_type: type = RecoveryStartCommand

    def build(self, env):
        return RecoveryStartCommand(self, env)


def seated_or_fallen_start(env, env_ids, **params):
    mdp.set_random_ground_state(env, env_ids, **params)
    if env_ids is None or len(env_ids) == 0:
        return
    ids = env_ids.long()
    q = env.sim.data.qpos[ids, 3:7]
    fallen = (1 - 2 * (q[:, 1].square() + q[:, 2].square())) < 0.5
    if not hasattr(env, "_finetune_fallen_start"):
        env._finetune_fallen_start = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._finetune_start_family = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env._finetune_fallen_start[ids] = fallen
    # R20 distinguishes belly-down from back-down, independent of yaw.
    belly = 2 * (q[:, 1] * q[:, 3] - q[:, 0] * q[:, 2]) < 0
    env._finetune_start_family[ids] = torch.where(fallen, torch.where(belly, 1, 2), 0)
    fallen_ids = ids[fallen]
    if len(fallen_ids):
        if not hasattr(env, "_finetune_fallen_heights"):
            env._finetune_fallen_heights = torch.tensor(_fallen_floor_heights(env), device=env.device)
        robot = env.scene["robot"]
        env.sim.data.qpos[fallen_ids, 7:] = robot.data.default_joint_pos[fallen_ids]
        env.sim.data.qvel[fallen_ids] = 0
        env.sim.data.qpos[fallen_ids, 2] = env._finetune_fallen_heights[(~belly[fallen]).long()]


def _fallen_floor_heights(env):
    """Place HOME-joint lying poses 1 mm above the lowest collision vertex.

    These are ground-adjacent starts, not pre-settled static equilibria. Avoid
    the stock prone reset's 20–25 cm drop; normal physics settles the contacts.
    """
    # Use the live model, after EntityCfg collision overrides. Compute once on
    # first fallen reset, not during task registration or unrelated task imports.
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    home = env.sim.data.qpos[0].cpu().numpy().copy()
    home[7:] = env.scene["robot"].data.default_joint_pos[0].cpu().numpy()
    floors = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
    if not floors:
        raise ValueError("Fine-tuning fallen starts require a flat plane")
    colliders = [g for g in range(model.ngeom)
                 if (model.geom(g).name or "").endswith("_collision") and any(
                     (model.geom_contype[g] & model.geom_conaffinity[f])
                     or (model.geom_contype[f] & model.geom_conaffinity[g]) for f in floors)]
    if not colliders:
        raise ValueError("No robot collision geoms interact with the floor")
    heights = []
    for pitch in (math.pi / 2, -math.pi / 2):
        data.qpos[:] = home
        data.qpos[:3] = 0
        data.qpos[3:7] = [math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]
        mujoco.mj_forward(model, data)
        low = []
        for geom in colliders:
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError("Expected mesh-only robot collision geometry")
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            low.append((vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])[:, 2].min())
        heights.append(float(.001 - min(low)))
    return heights


def configure_fine_tune_env(cfg, *, play=False):
    if not play:
        cfg.scene.num_envs = 4096
    action = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = RuntimeFilteredPositionActionCfg(
        **{f.name: getattr(action, f.name) for f in fields(action)})
    command = cfg.commands["twist"]
    cfg.commands["twist"] = RecoveryStartCommandCfg(
        **{f.name: getattr(command, f.name) for f in fields(command) if f.name != "class_type"})
    start = cfg.events["set_ground_state"]
    start.func = seated_or_fallen_start
    start.params.update(face_down_prob=.25, face_up_prob=.25, sitting_prob=.5,
                        standing_prob=0.)
    return cfg
