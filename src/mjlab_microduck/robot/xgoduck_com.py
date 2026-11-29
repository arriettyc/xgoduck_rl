"""Head-CoM variants in a documented torso reference frame.

Offsets move jaw_soft's inertial centre only, preserving its mass and inertia
about that centre. Torso axes are +X forward, +Y left, +Z up at the reference
head pose. Once assigned, the local offset moves naturally with the head.
"""

from __future__ import annotations

import mujoco
import numpy as np
import json
from pathlib import Path


HEAD_BODY = "jaw_soft"
HEAD_NECK_BODIES = ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")
REFERENCE_HEAD_JOINTS = {
    "neck_pitch": .3491, "head_pitch": .3491, "head_yaw": 0., "head_roll": 0.,
}
RUNTIME_PROFILE = Path(__file__).parent / "xgoduck" / "sitstand_runtime_profile.json"


def load_runtime_profile() -> dict:
    profile = json.loads(RUNTIME_PROFILE.read_text())
    if (len(profile["joint_order"]) != 14 or len(set(profile["joint_order"])) != 14
            or np.asarray(profile["home_deg"]).shape != (14,)
            or not np.isfinite(profile["home_deg"]).all()):
        raise ValueError("Runtime profile must contain 14 distinct joints and finite HOME angles")
    return profile


def runtime_home_keyframe(spec: mujoco.MjSpec, profile: dict):
    """Return qpos/ctrl with installed HOME and sole clearance of 1 mm."""
    model = spec.compile()
    data = mujoco.MjData(model)
    ctrl = np.deg2rad(profile["home_deg"])
    actuator_joints = [model.joint(int(model.actuator_trnid[i, 0])).name for i in range(model.nu)]
    if actuator_joints != profile["joint_order"]:
        raise ValueError("Model actuator joint order differs from installed runtime profile")
    for name, q in zip(profile["joint_order"], ctrl):
        data.qpos[model.joint(name).qposadr[0]] = q
    mujoco.mj_forward(model, data)
    lows = []
    for name in ("left_foot_collision", "right_foot_collision"):
        geom = model.geom(name).id
        mesh = model.geom_dataid[geom]
        vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
        world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        lows.append(world[:, 2].min())
    data.qpos[2] += .001 - min(lows)
    return data.qpos.copy(), ctrl


def reference_data(model: mujoco.MjModel) -> mujoco.MjData:
    """Head reference pose; group coordinates do not depend on the leg pose."""
    data = mujoco.MjData(model)
    for name, angle in REFERENCE_HEAD_JOINTS.items():
        data.qpos[model.joint(name).qposadr[0]] = angle
    mujoco.mj_forward(model, data)
    return data


def head_offset_local(spec: mujoco.MjSpec, offset_trunk_m) -> np.ndarray:
    """Convert a torso-frame displacement to jaw_soft's local body frame."""
    offset = np.asarray(offset_trunk_m, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Head-CoM offset must contain three finite metres")
    model = spec.compile()
    data = reference_data(model)
    torso = model.body("trunk_base").id
    head = model.body(HEAD_BODY).id
    return data.xmat[head].reshape(3, 3).T @ data.xmat[torso].reshape(3, 3) @ offset


def shift_head_com(spec: mujoco.MjSpec, offset_trunk_m) -> mujoco.MjSpec:
    """Apply an incremental head-body CoM offset in place; zero is a no-op."""
    local = head_offset_local(spec, offset_trunk_m)
    spec.body(HEAD_BODY).ipos = np.asarray(spec.body(HEAD_BODY).ipos) + local
    return spec


def describe_head_com(spec: mujoco.MjSpec) -> dict:
    model = spec.compile()
    data = reference_data(model)
    torso = model.body("trunk_base").id
    rotation = data.xmat[torso].reshape(3, 3)
    ids = [model.body(name).id for name in HEAD_NECK_BODIES]
    masses = model.body_mass[ids]
    centres = (data.xipos[ids] - data.xpos[torso]) @ rotation
    return {
        "total_mass_kg": float(model.body_mass.sum()),
        "head_neck_mass_kg": float(masses.sum()),
        "main_head_mass_kg": float(model.body(HEAD_BODY).mass[0]),
        "trunk_mass_kg": float(model.body("trunk_base").mass[0]),
        "main_head_com_local_m": model.body(HEAD_BODY).ipos.tolist(),
        "main_head_com_trunk_m": centres[-1].tolist(),
        "head_neck_com_trunk_m": np.average(centres, axis=0, weights=masses).tolist(),
        "main_head_inertia_about_com_kg_m2": model.body(HEAD_BODY).inertia.tolist(),
    }
