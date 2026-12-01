"""Apply measured supply and joint state to a diagnostic MuJoCo/BAM replay.

This does not identify new masses, inertias or motor constants, and does not
replace the production training model with a trajectory-driven actor.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import mujoco
from scipy.spatial.transform import Rotation


def load_profile(path):
    profile=json.loads(Path(path).read_text())
    if profile.get('kind')!='measured_native_mechanical_replay_profile':
        raise ValueError('Not a mechanical replay profile')
    lo,median,hi=profile['measured_stand_voltage_min_median_max_v']
    if not all(np.isfinite([lo,median,hi])) or not 0<lo<=median<=hi:
        raise ValueError('Invalid measured supply')
    native=Path(profile['capture'])/'native.jsonl'
    if hashlib.sha256(native.read_bytes()).hexdigest()!=profile['native_trace_sha256']:
        raise ValueError('Capture/provenance hash mismatch')
    return profile


def apply_measured_supply(cfg,profile,delay_steps=3):
    """Use loaded measured supply without adding a second modeled voltage sag."""
    lo,median,hi=profile['measured_stand_voltage_min_median_max_v']
    robot=cfg.scene.entities['robot']
    robot.articulation.actuators=tuple(replace(a,vin_range=(median,median),
        vin_drop_gain_range=(0.,0.),vin_min=lo,delay_min_lag=delay_steps,delay_max_lag=delay_steps)
        for a in robot.articulation.actuators)
    return cfg


def set_measured_joint_start(env,profile,joint_order,angles_motor,gravity=None):
    """Seed measured joints, with explicit unmeasured orientation hypotheses.

    Root height is geometric floor clearance, not a hardware position estimate.
    Latent backlash and root/joint velocities are initialized to zero.
    """
    model=env.sim.mj_model;data=mujoco.MjData(model)
    if not np.isclose(model.body_mass.sum(),profile['total_mass_kg']):
        raise ValueError('Mass calibration mismatch')
    motors=[10,11,12,13,14,20,21,22,23,24,30,31,32,33,34]
    policy=[10,11,12,13,14,30,31,32,33,20,21,22,23,24]
    angles_motor=np.asarray(angles_motor,dtype=float)
    if angles_motor.shape!=(15,) or not np.isfinite(angles_motor).all():
        raise ValueError('Expected 15 finite measured motor angles')
    if gravity is not None:
        g_array=np.asarray(gravity,dtype=float)
        if g_array.shape not in ((3,), (env.num_envs,3)) or not np.isfinite(g_array).all() or np.any(np.linalg.norm(g_array,axis=-1)<1e-6):
            raise ValueError('Invalid initial gravity hypothesis')
    measured=dict(zip(motors,angles_motor))
    origins=env.scene.terrain.env_origins.cpu().numpy()
    for world in range(env.num_envs):
        data.qpos[:]=model.qpos0;data.qpos[:3]=0;data.qpos[3:7]=[1,0,0,0]
        if gravity is not None:
            # Hypothesis only: measured filtered gravity treated as true body gravity.
            g = np.asarray(gravity)[world] if np.asarray(gravity).ndim == 2 else gravity
            quat=Rotation.align_vectors([[0,0,-1]],[g])[0].as_quat()
            data.qpos[3:7]=quat[[3,0,1,2]]
        for name,motor in zip(joint_order,policy):
            data.qpos[model.joint('robot/'+name).qposadr[0]]=np.deg2rad(measured[motor])
        mujoco.mj_forward(model,data)
        lows=[]
        for geom in range(model.ngeom):
            if model.geom_type[geom]!=mujoco.mjtGeom.mjGEOM_MESH or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):continue
            mesh=model.geom_dataid[geom]
            v=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
            lows.append((v@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom])[:,2].min())
        data.qpos[2]+=.001-min(lows);data.qpos[:2]+=origins[world,:2]
        env.sim.data.qpos[world]=torch.tensor(data.qpos,dtype=torch.float32,device=env.device)
    env.sim.data.qvel[:]=0
    env.sim.forward();env.scene.update(env.step_dt)
