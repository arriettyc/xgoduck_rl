"""Paired head-CoM sweep with the existing SitStand policy and BAM physics.

All variants share one GPU scene. Each variant gets the same seeded reset
perturbations. Only jaw_soft's inertial position changes between variants.
No learning, hardware access, or sensor calibration is performed.
"""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from mjlab.managers.event_manager import requires_model_fields, RecomputeLevel
from mjlab_microduck.robot.xgoduck_com import head_offset_local, describe_head_com, HEAD_BODY
from mjlab_microduck.robot.xgoduck_constants import get_sitstand_spec
from mjlab_microduck.robot.xgoduck_mass_calibration import SITSTAND_MASS_CALIBRATION
from evaluate_sitstand import configure, OnnxPolicy, run_cycle, summarize


RUNTIME_PROFILE = SITSTAND_MASS_CALIBRATION.parent / "sitstand_runtime_profile.json"


@requires_model_fields("body_ipos", recompute=RecomputeLevel.set_const)
def assign_com_variants(env, env_ids, local_offsets, repeats):
    del env_ids
    model = env.sim.mj_model
    head = next(i for i in range(model.nbody) if model.body(i).name.endswith("/"+HEAD_BODY))
    offsets = torch.tensor(local_offsets, device=env.device, dtype=torch.float32)
    offsets = offsets.repeat_interleave(repeats, dim=0)
    if offsets.shape != (env.num_envs, 3):
        raise ValueError("Variant assignments do not match world count")
    baseline = env.sim.get_default_field("body_ipos")[head]
    env.sim.model.body_ipos[:, head] = baseline + offsets
    actual = env.sim.model.body_ipos[:, head].clone()
    torch.testing.assert_close(actual, baseline + offsets, atol=1e-7, rtol=1e-6)
    env._com_variant_assignments = actual.cpu().tolist()


def pair_resets(env, env_ids, repeats):
    """Repeat the first variant's local spawn states across variant groups."""
    if len(env_ids) != env.num_envs or env.num_envs % repeats:
        raise ValueError("Paired sweep expects whole-scene resets")
    groups = env.num_envs // repeats
    origins = env.scene.terrain.env_origins
    qpos = env.sim.data.qpos[:repeats].clone()
    qpos[:, :3] -= origins[:repeats]
    qpos = qpos.repeat(groups, 1)
    qpos[:, :3] += origins
    env.sim.data.qpos[:] = qpos
    env.sim.data.qvel[:] = env.sim.data.qvel[:repeats].clone().repeat(groups, 1)
    # Joint and orientation states are exactly paired; XY only differs by the
    # scene origins on a common plane. Minor float32 translation roundoff is OK.
    paired = env.sim.data.qpos[:, 3:].reshape(groups, repeats, -1)
    torch.testing.assert_close(paired, paired[:1].expand_as(paired), atol=0, rtol=0)
    env._paired_reset_max_joint_error = float((paired-paired[:1]).abs().max().item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--walking-onnx", type=Path)
    p.add_argument("--out", type=Path, default=Path("logs/evaluation/sitstand_com_1128"))
    p.add_argument("--grid-mm", type=float, nargs="+", default=[-10, -5, 0, 5, 10])
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--segment-s", type=float, default=6.)
    p.add_argument("--voltage-v", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.repeats < 1 or args.segment_s < 1 or args.voltage_v < 7.0:
        raise ValueError("Need repeats >= 1, segments >= 1 s, voltage >= 7 V")
    if not np.isfinite(args.grid_mm).all() or not np.isfinite(args.voltage_v):
        raise ValueError("Grid/voltage must be finite")
    grid = list(product(sorted(set(args.grid_mm + [0.])), repeat=2))
    args.num_envs = len(grid) * args.repeats
    args.out.mkdir(parents=True, exist_ok=True)
    runtime = json.loads(RUNTIME_PROFILE.read_text())
    nominal = get_sitstand_spec()
    description = describe_head_com(nominal)
    local = [head_offset_local(nominal, (x/1000, 0, z/1000)).tolist() for x, z in grid]
    cfg = configure(args, "calibrated")
    cfg.events["com_variants"] = EventTermCfg(
        func=assign_com_variants, mode="startup",
        params={"local_offsets": local, "repeats": args.repeats})
    cfg.events["pair_sweep_resets"] = EventTermCfg(
        func=pair_resets, mode="reset", params={"repeats": args.repeats})
    policy = OnnxPolicy(args.onnx)
    walking = OnnxPolicy(args.walking_onnx) if args.walking_onnx else None
    if policy.metadata.get("joint_names", "").split(",") != runtime["joint_order"]:
        raise ValueError("Policy joint order differs from runtime profile")
    report = {
        "policy_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
        "policy_metadata": policy.metadata,
        "walking_policy_sha256": hashlib.sha256(args.walking_onnx.read_bytes()).hexdigest() if walking else None,
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runtime_profile": runtime, "nominal": description,
        "settings": {"grid_mm": sorted(set(args.grid_mm+[0.])), "repeats": args.repeats,
                     "num_envs": args.num_envs, "seed": args.seed, "segment_s": args.segment_s,
                     "voltage_v": args.voltage_v, "sag_gain": .1, "foot_friction": .5,
                     "actuator_delay_ms": 15, "paired_resets": True,
                     "sensor_model": "ideal gravity with training observation delays; no noise"},
        "limitations": ["Experimental offsets are not measured CoM positions.",
                        "Main head shifts are defined in torso axes at the reference head pose.",
                        "Neck links stay separate; intrinsic inertia about each CoM is fixed.",
                        "Runtime action filtering/HOME/handoff are modeled; no MCU safety, IMU fusion, or preparation hold.",
                        "Firmware KD 10 mapping, battery CoM/inertia, and sensor alignment remain uncertain."],
        "variants": [],
    }
    ratio = description["main_head_mass_kg"] / description["head_neck_mass_kg"]
    for i, (x, z) in enumerate(grid):
        report["variants"].append({"index": i, "head_offset_trunk_mm": [x, 0., z],
                                   "head_offset_local_m": local[i],
                                   "combined_head_neck_com_shift_mm": [x*ratio, 0., z*ratio]})
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        report["actual_per_world_head_ipos_m"] = env._com_variant_assignments
        for initial in ("stand", "sit"):
            path = args.out / f"all_variants_{initial}.npz"
            run_cycle(env, policy, initial, "runtime", args.segment_s, args.seed, path,
                      walking, runtime["stand_handoff_s"], runtime["home_deg"])
            with np.load(path) as archive:
                traces = {key: archive[key] for key in archive.files}
            lengths = [round(2/env.step_dt), round(args.segment_s/env.step_dt), round(args.segment_s/env.step_dt)]
            flags = [int(initial=="sit"), int(initial!="sit"), int(initial=="sit")]
            for i, variant in enumerate(report["variants"]):
                trace = {key: value[:, i*args.repeats:(i+1)*args.repeats] for key, value in traces.items()}
                start = 0
                eligible = np.ones(args.repeats, dtype=bool)
                segments = {}
                for label, length, flag in zip(("initial_hold", "transition_1", "transition_2"), lengths, flags):
                    skip = round(.5/env.step_dt) if label=="initial_hold" else 0
                    segments[label], eligible = summarize(
                        trace, .085868 if flag else .139158, start+skip, start+length,
                        env.step_dt, eligible)
                    segments[label]["target"] = "sit" if flag else "stand"
                    start += length
                variant[initial+"_cycle"] = segments
            report["paired_reset_max_joint_error"] = env._paired_reset_max_joint_error
            (args.out / "summary.json").write_text(json.dumps(report, indent=2)+"\n")
            print(f"Completed {initial}-start cycle for {len(grid)} variants", flush=True)
    finally:
        env.close()
    for variant in report["variants"]:
        transitions = [variant[cycle][phase] for cycle in ("stand_cycle", "sit_cycle")
                       for phase in ("transition_1", "transition_2")]
        print(variant["head_offset_trunk_mm"], "success", sum(x["success_n"] for x in transitions),
              "/", 4*args.repeats, "backward falls", sum(x["backward_fall_n"] for x in transitions))
    print(f"Saved sweep: {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
