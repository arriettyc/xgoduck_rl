"""Apply the installed HOME reference to an independent SitStand task config."""

from copy import deepcopy
import math

from mjlab_microduck.robot.xgoduck_com import load_runtime_profile, runtime_home_keyframe


def use_runtime_home(cfg):
    cfg = deepcopy(cfg)
    profile = load_runtime_profile()
    robot = cfg.scene.entities["robot"]
    qpos, _ = runtime_home_keyframe(robot.spec_fn(), profile)
    stand_z = float(qpos[2])
    robot.init_state.pos = (0., 0., stand_z)
    robot.init_state.joint_pos = {
        r"^passive_.*_backlash$": 0.,
        **{f"^{name}$": math.radians(q) for name, q in zip(profile["joint_order"], profile["home_deg"])},
    }
    for name in ("posture_height", "posture_height_sharp", "posture_height_l1",
                 "posture_stillness", "posture_composite"):
        cfg.rewards[name].params["stand_z"] = stand_z
    cfg.rewards["rise_bootstrap"].params["max_height"] = stand_z + .010
    cfg.rewards["upright_while_tall"].params["height_high"] = stand_z - .015
    cfg.commands["twist"].stand_z = stand_z
    cfg.events["reset_base"].params["pose_range"]["z"] = (stand_z-.005, stand_z+.005)
    cfg.events["set_ground_state"].params.update(
        standing_z_min=stand_z-.005, standing_z_max=stand_z+.005)
    if abs(1/(cfg.decimation*cfg.sim.mujoco.timestep)-profile["control_hz"]) > 1e-6:
        raise ValueError("Task rate differs from runtime profile")
    return cfg
