"""Offline nominal/V26 comparison at 6.6 V, with optional video/state recording."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from mjlab_microduck.robot.xgoduck_com import load_runtime_profile
from mjlab_microduck.tasks.xgoduck_sitstand_runtime_home import use_runtime_home
from evaluate_sitstand import configure, OnnxPolicy
from sitstand_hardware_candidate import HardwareSensorCandidate, V26_CONFIG
from view_sitstand_live import ManualPolicy, align_reset


def comparison_config():
    args = SimpleNamespace(seed=42, num_envs=2, segment_s=6., voltage_v=6.6)
    cfg = use_runtime_home(configure(args, "calibrated"))
    cfg.scene.env_spacing = .65
    cfg.episode_length_s = 1e9
    cfg.events["reset_robot_joints"].params.update(position_range=(0., 0.))
    robot = cfg.scene.entities["robot"]
    height = robot.init_state.pos[2]
    cfg.events["set_ground_state"].params.update(sitting_prob=0., standing_prob=1.,
        sitting_joint_noise_std=0., sitting_tilt_max=0., standing_z_min=height, standing_z_max=height)
    cfg.events["align"] = EventTermCfg(func=align_reset, mode="reset")
    robot.articulation.actuators = tuple(replace(a, vin_range=(6.6, 6.6),
        vin_drop_gain_range=(0., 0.), vin_min=6.6) for a in robot.articulation.actuators)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-dir", type=Path, help="Save V26 MP4, 50 Hz state trace, and summary here")
    recording_args = parser.parse_args()
    # Check isolation, source-time EMA exponent, and reset before physics.
    filt = HardwareSensorCandidate(1, .02)
    obs = np.zeros((2, 61), dtype=np.float32)
    filt.apply(obs)
    obs[:] = 1
    filt.apply(obs)
    np.testing.assert_array_equal(obs[0], np.ones(61))
    np.testing.assert_allclose(obs[1, :3], .75)
    np.testing.assert_allclose(obs[1, 20:34], .84)
    filt.reset()
    filt.apply(obs)
    np.testing.assert_allclose(filt.gyro, obs[1, :3])

    cfg = comparison_config()
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    recording = None
    try:
        base = Path("logs/evaluation/sitstand_1120_baseline/source")
        control = ManualPolicy(env, OnnxPolicy(base/"xgoduck_sitstand.onnx"),
            OnnxPolicy(base/"xgoduck_walk.onnx"), load_runtime_profile(), hardware_candidate_index=1)
        if recording_args.record_dir is not None:
            from sitstand_candidate_recording import CandidateRecording
            recording = CandidateRecording(env, control, recording_args.record_dir)
        report = {"worlds": ["V13", "V26"], "voltage_v": 6.6, "seed": 42,
                  "candidate": V26_CONFIG, "phases": {}}
        for phase, seconds in [("hold", 2), ("sit", 5), ("stand", 3)]:
            control.command(phase)
            peaks = np.zeros(2)
            metrics = {}
            for step in range(round(seconds/env.step_dt)):
                control.step(True)
                if recording is not None:
                    recording.capture(phase)
                gravity = control.robot.data.projected_gravity_b.cpu().numpy()
                tilt = np.rad2deg(np.arccos(np.clip(-gravity[:, 2], -1, 1)))
                q = np.rad2deg(control.robot.data.joint_pos[:, control.ids].cpu().numpy())
                if not np.isfinite(q).all():
                    raise RuntimeError("Nonfinite simulated joints")
                peaks = np.maximum(peaks, tilt)
                if phase == "stand" and step == 49:
                    metrics["at_1s_knees_deg"] = q[:, [3, 12]].tolist()
                    metrics["at_1s_tilt_deg"] = tilt.tolist()
            metrics.update(peak_tilt_deg=peaks.tolist(), final_knees_deg=q[:, [3, 12]].tolist())
            report["phases"][phase] = metrics
        # The nominal reference must actually sit and stand in this check.
        assert np.min(np.abs(report["phases"]["sit"]["final_knees_deg"][0])) > 60
        assert np.max(np.abs(report["phases"]["stand"]["at_1s_knees_deg"][0])) < 15
        # A passing numerical test is not evidence of matching a hardware failure.
        stand_metrics = report["phases"]["stand"]
        report["v26_stand_completed_at_1s"] = bool(
            np.max(np.abs(stand_metrics["at_1s_knees_deg"][1])) < 15
            and stand_metrics["at_1s_tilt_deg"][1] < 15)
        # This script has no validated hardware-trace fitting criterion.
        report["hardware_failure_reproduced"] = False
        report["conclusion"] = "Inspect the measured outputs; this sensor-filter candidate is not a failure-fitted dynamics model."
        if recording is not None:
            import hashlib
            report["policy_sha256"] = {name: hashlib.sha256((base/f"xgoduck_{name}.onnx").read_bytes()).hexdigest()
                                       for name in ("sitstand", "walk")}
            report["recording"] = {"frames": recording.frames, "fps": 25,
                "trace_samples": recording.samples, "policy_step_s": env.step_dt}
            (recording.directory/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
        print("V26_REPORT " + json.dumps(report), flush=True)
    finally:
        if recording is not None:
            recording.close()
        env.close()


if __name__ == "__main__":
    main()
