"""Record closed-loop SitStand policy motion using calibrated mjlab/BAM physics.

This reruns command sequences in simulation, not recorded hardware motor targets.
CPU MuJoCo only renders the GPU qpos; it never advances companion-PD dynamics.
"""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from mjlab_microduck.robot.xgoduck_com import load_runtime_profile
from mjlab_microduck.tasks.xgoduck_sitstand_runtime_home import use_runtime_home
from evaluate_sitstand import configure, OnnxPolicy, run_cycle


def fixed_heading(env, env_ids):
    # Remove reset yaw so side/oblique views stay comparable across recordings.
    env.sim.data.qpos[env_ids, 3:7] = 0.
    env.sim.data.qpos[env_ids, 3] = 1.


class Recorder:
    def __init__(self, env, out, initial, slow_factor):
        self.model = env.sim.mj_model
        self.data = mujoco.MjData(self.model)
        self.model.vis.global_.offwidth = 640
        self.model.vis.global_.offheight = 480
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.cameras = []
        origin = env.scene.terrain.env_origins[0].cpu().numpy()
        for azimuth in (90., 145.):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = origin + [0., 0., .12]
            cam.distance = .60
            cam.azimuth = azimuth
            cam.elevation = -12.
            self.cameras.append(cam)
        self.frames = 0
        self.qpos = []
        self.times = []
        self.controllers = []
        self.commands = []
        self.home_target_error = 0.
        self.home = np.deg2rad(load_runtime_profile()["home_deg"])
        self.paths = [out/f"{initial}_start_1x.mp4", out/f"{initial}_start_slow.mp4"]
        self.writers = []
        try:
            for path, fps in zip(self.paths, (1/env.step_dt, 1/env.step_dt/slow_factor)):
                self.writers.append(imageio.get_writer(path, fps=fps, macro_block_size=1,
                                                       codec="libx264", quality=8))
        except Exception:
            self.close()
            raise

    def capture(self, env, frame):
        self.data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
        self.data.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
        if self.frames == 0:
            for camera in self.cameras:
                camera.lookat[:2] = self.data.qpos[:2]
        mujoco.mj_forward(self.model, self.data)
        canvas = Image.new("RGB", (1280, 560), (245, 245, 245))
        for i, camera in enumerate(self.cameras):
            self.renderer.update_scene(self.data, camera=camera)
            canvas.paste(Image.fromarray(self.renderer.render()), (640*i, 80))
        values = frame["values"]
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 8), f"SIM {frame['time_s']:.2f}s | command: {frame['command']} | controller: {frame['controller']} | side / oblique", fill="black")
        draw.text((16, 30), f"height {values['height_m'][0]*1000:.1f} mm | pitch {values['pitch_deg'][0]:+.1f} deg | tilt {values['tilt_deg'][0]:.1f} deg | peak joint torque {values['torque_nm'][0]:.3f} Nm", fill="black")
        draw.text((16, 52), "Closed-loop ONNX + BAM/backlash | ideal gravity, no firmware recovery | no automatic reset", fill="black")
        pixels = np.asarray(canvas)
        for writer in self.writers:
            writer.append_data(pixels)
        self.qpos.append(self.data.qpos.copy())
        self.times.append(frame["time_s"])
        self.controllers.append(frame["controller"])
        self.commands.append(frame["command"])
        if frame["controller"] == "HOME hold":
            self.home_target_error = max(self.home_target_error,
                float(np.abs(values["joint_target_rad"][0]-self.home).max()))
        self.frames += 1

    def close(self):
        for writer in self.writers:
            writer.close()
        self.renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--walking-onnx", type=Path,
                        help="Reproduce stand-to-walking handoff after 1 s; omit to isolate SitStand")
    parser.add_argument("--out", type=Path, default=Path("logs/replay/sitstand_1130"))
    parser.add_argument("--initial", nargs="+", choices=("stand", "sit"), default=["stand", "sit"])
    parser.add_argument("--segment-s", type=float, default=6.)
    parser.add_argument("--slow-factor", type=float, default=4.)
    parser.add_argument("--voltage-v", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not np.isfinite([args.segment_s, args.slow_factor, args.voltage_v]).all() or (
        args.segment_s < 2 or args.slow_factor < 1 or args.voltage_v < 7):
        parser.error("Need finite segments >=2 s, slow factor >=1, voltage >=7 V")
    args.num_envs = 1
    args.out.mkdir(parents=True, exist_ok=True)
    runtime = load_runtime_profile()
    cfg = use_runtime_home(configure(args, "calibrated"))
    cfg.events["reset_robot_joints"].params.update(position_range=(0., 0.))
    cfg.events["set_ground_state"].params.update(
        sitting_joint_noise_std=0., sitting_tilt_max=0.,
        standing_z_min=cfg.scene.entities["robot"].init_state.pos[2],
        standing_z_max=cfg.scene.entities["robot"].init_state.pos[2])
    cfg.events["fixed_replay_heading"] = EventTermCfg(func=fixed_heading, mode="reset")
    policy = OnnxPolicy(args.onnx)
    walking = OnnxPolicy(args.walking_onnx) if args.walking_onnx else None
    for candidate in (policy, walking):
        if candidate and candidate.metadata.get("joint_names", "").split(",") != runtime["joint_order"]:
            raise ValueError("Policy joint order differs from installed runtime profile")
    report = {
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "policy_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
        "walking_policy_sha256": hashlib.sha256(args.walking_onnx.read_bytes()).hexdigest() if walking else None,
        "runtime_profile": runtime, "voltage_v": args.voltage_v, "seed": args.seed,
        "segment_s": args.segment_s, "slow_factor": args.slow_factor,
        "nominal_mass_kg": .870, "head_neck_mass_kg": .275,
        "physics": "mjlab GPU + BAM/backlash; CPU renderer receives qpos only",
        "limitations": ["Command-sequence replay, not measured hardware motor-target replay.",
            "Ideal gravity; no firmware IMU fusion, recovery, safety gates, or preparation hold.",
            "KD mapping, battery inertia, head CoM, and mounting rotation remain uncertain.",
            "Standing starts at installed HOME; seated starts use an artificial seated reset.",
            "No randomization of reset joints/tilt; this is one nominal demonstration, not a robustness test."],
        "cycles": {},
    }
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        for initial in dict.fromkeys(args.initial):
            recorder = Recorder(env, args.out, initial, args.slow_factor)
            try:
                segments = run_cycle(env, policy, initial, "runtime", args.segment_s, args.seed,
                    args.out/f"{initial}_telemetry.npz", walking, runtime["stand_handoff_s"],
                    runtime["home_deg"], initial_hold_home=True, frame_callback=recorder.capture)
            finally:
                recorder.close()
            if recorder.home_target_error > 1e-6:
                raise AssertionError("HOME hold did not command the installed pose")
            np.savez_compressed(args.out/f"{initial}_render_states.npz",
                time_s=recorder.times, qpos=recorder.qpos,
                controller=recorder.controllers, command=recorder.commands)
            report["cycles"][initial] = {"segments": segments,
                "frames": recorder.frames, "home_hold_max_target_error_rad": recorder.home_target_error,
                "videos": [str(p) for p in recorder.paths]}
            (args.out/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
            print(f"Recorded {initial}-start cycle: {recorder.frames} frames", flush=True)
    finally:
        env.close()
    print(f"Replay videos, traces and summary: {args.out.resolve()}")


if __name__ == "__main__":
    main()
