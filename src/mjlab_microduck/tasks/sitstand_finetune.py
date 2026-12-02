"""Seated/fallen episode starts and installed-runtime action filtering."""

from dataclasses import dataclass, fields
import math

import mujoco
import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

from mjlab_microduck.robot.xgoduck_com import load_runtime_profile, runtime_home_keyframe
from mjlab_microduck.tasks import mdp


class RuntimeFilteredPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        profile = load_runtime_profile()
        if self.target_names != profile["joint_order"] or cfg.clip is not None:
            raise ValueError("Runtime filtering requires the installed joint order and unclipped actions")
        self.filtered = torch.zeros_like(self._raw_actions)
        self.alpha = torch.tensor([
            profile["action_alpha_head"] if name.startswith(("head_", "neck_"))
            else profile["action_alpha_leg"] for name in self.target_names
        ], device=env.device)

    def process_actions(self, actions):
        super().process_actions(actions)
        # Keep raw actions for PPO/history; only the physical target is filtered.
        self.filtered.mul_(self.alpha).add_(self._raw_actions * (1 - self.alpha))
        self._processed_actions = self.filtered * self._scale + self._offset

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.filtered[slice(None) if env_ids is None else env_ids] = 0


@dataclass(kw_only=True)
class RuntimeFilteredPositionActionCfg(JointPositionActionCfg):
    def build(self, env):
        return RuntimeFilteredPositionAction(self, env)


class RecoveryStartCommand(mdp.SitStandCommand):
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


@dataclass(kw_only=True)
class RecoveryStartCommandCfg(mdp.SitStandCommandCfg):
    class_type: type = RecoveryStartCommand

    def build(self, env):
        return RecoveryStartCommand(self, env)


def seated_or_fallen_start(env, env_ids, fallen_heights, **params):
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
        robot = env.scene["robot"]
        env.sim.data.qpos[fallen_ids, 7:] = robot.data.default_joint_pos[fallen_ids]
        env.sim.data.qvel[fallen_ids] = 0
        heights = torch.tensor(fallen_heights, device=env.device)
        env.sim.data.qpos[fallen_ids, 2] = heights[(~belly[fallen]).long()]


def _fallen_floor_heights(cfg):
    """Place HOME-joint lying poses 1 mm above the lowest collision vertex.

    These are ground-adjacent starts, not pre-settled static equilibria. Avoid
    the stock prone reset's 20–25 cm drop; normal physics settles the contacts.
    """
    spec = cfg.scene.entities["robot"].spec_fn()
    home, _ = runtime_home_keyframe(spec, load_runtime_profile())
    model = spec.compile()
    data = mujoco.MjData(model)
    heights = []
    for pitch in (math.pi / 2, -math.pi / 2):
        data.qpos[:] = home
        data.qpos[2] = 0
        data.qpos[3:7] = [math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]
        mujoco.mj_forward(model, data)
        low = []
        for geom in range(model.ngeom):
            if model.geom_bodyid[geom] == 0 or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError("Expected mesh-only robot collision geometry")
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            low.append((vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])[:, 2].min())
        heights.append(float(.001 - min(low)))
    return heights


def configure_fine_tune_env(cfg):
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
                        standing_prob=0., fallen_heights=_fallen_floor_heights(cfg))
    return cfg
