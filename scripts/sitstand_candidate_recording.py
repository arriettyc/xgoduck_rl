"""Offscreen recording of actual GPU-simulated V26 states (no CPU rollout)."""

import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw


class CandidateRecording:
    def __init__(self, env, control, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.control = control
        self.env = env
        self.index = 1  # V26 in the nominal/V26 offline comparison.
        self.origin = env.scene.terrain.env_origins[self.index].cpu().numpy()
        self.model = env.sim.mj_model
        self.data = mujoco.MjData(self.model)
        self.model.vis.global_.offwidth = max(640, self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(480, self.model.vis.global_.offheight)
        for geom in range(self.model.ngeom):
            body = self.model.body(int(self.model.geom_bodyid[geom])).name or ""
            name = body.split("/")[-1]
            self.model.geom_matid[geom] = -1
            color = (.16, .17, .18, 1.)
            if name in ("trunk_base", "upper_leg_left", "upper_leg_right", "jaw_soft"):
                color = (.92, .89, .82, 1.)
            elif name in ("ankle_left", "ankle_right"):
                color = (.96, .94, .20, 1.)
            if self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
                color = (.14, .27, .43, 1.)
                self.model.geom_group[geom] = 5
            self.model.geom_rgba[geom] = color
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[[2, 5]] = 1
        self.cameras = []
        for azimuth in (90., 135.):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0., 0., .14]
            cam.distance, cam.azimuth, cam.elevation = .65, azimuth, -12.
            self.cameras.append(cam)
        self.writer = imageio.get_writer(self.directory/"v26_sitstand.mp4", fps=25,
            codec="libx264", quality=8, macro_block_size=1)
        self.trace = (self.directory/"v26_trace.jsonl").open("w")
        self.samples = self.frames = 0

    def capture(self, requested_phase):
        c = self.control
        q = c.robot.data.joint_pos[self.index, c.ids].cpu().numpy()
        targets = c.robot.data.joint_pos_target[self.index, c.ids].cpu().numpy()
        gravity = c.robot.data.projected_gravity_b[self.index].cpu().numpy()
        qpos = self.env.sim.data.qpos[self.index].cpu().numpy().copy()
        self.capture_state({"time_s": c.sim_time, "requested_phase": requested_phase,
            "active_phase": c.phase, "phase_elapsed_s": c.elapsed,
            "joint_deg": np.rad2deg(q).tolist(), "target_deg": np.rad2deg(targets).tolist(),
            "gravity": gravity.tolist(), "tilt_deg": float(np.rad2deg(np.arccos(np.clip(-gravity[2], -1, 1)))),
            "qpos": qpos.tolist(), "previous_raw_action": c.previous[self.index].tolist(),
            "filtered_action": c.filtered[self.index].tolist()})

    def capture_state(self, sample):
        """Render a saved GPU state without rerunning or altering its dynamics."""
        self.trace.write(json.dumps(sample)+"\n")
        self.samples += 1
        if self.samples % 2:
            return
        # Render this exact GPU state; mj_forward computes geometry only.
        self.data.qpos[:] = sample["qpos"]
        self.data.qpos[:2] -= self.origin[:2]
        mujoco.mj_forward(self.model, self.data)
        images = []
        for camera in self.cameras:
            self.renderer.update_scene(self.data, camera=camera, scene_option=self.option)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False
            images.append(self.renderer.render().copy())
        image = Image.fromarray(np.concatenate(images, axis=1))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 1280, 58), fill=(15, 20, 30))
        draw.text((12, 8), f"Microduck V26 | 6.6 V fixed | t={sample['time_s']:.2f}s | {sample['active_phase'].upper()} ({sample['phase_elapsed_s']:.2f}s)", fill="white")
        draw.text((12, 30), "Sensor-filter candidate; not a hardware-failure fit.  Side view (left) / oblique view (right)", fill=(244, 239, 50))
        self.writer.append_data(np.asarray(image))
        self.frames += 1

    def close(self):
        self.trace.close()
        self.writer.close()
        self.renderer.close()
