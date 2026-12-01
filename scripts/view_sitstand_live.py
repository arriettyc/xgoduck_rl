"""Manual local Sit/Stand simulation: no robot connection or motion recording."""

import argparse
from dataclasses import replace
import math
from pathlib import Path
import queue
import time

import mujoco
import numpy as np
import torch
import viser
from mjviser import ViserMujocoScene

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from mjlab_microduck.robot.xgoduck_com import load_runtime_profile
from mjlab_microduck.tasks.xgoduck_sitstand_runtime_home import use_runtime_home
from mjlab_microduck.tasks import mdp
from evaluate_sitstand import configure, OnnxPolicy
from sitstand_view_style import style_duck, style_environment


def align_reset(env, env_ids):
    env.sim.data.qpos[env_ids, :2] = env.scene.terrain.env_origins[env_ids, :2]
    env.sim.data.qpos[env_ids, 3:7] = 0.
    env.sim.data.qpos[env_ids, 3] = 1.


class ManualPolicy:
    def __init__(self, env, sitstand, walking, profile):
        self.env, self.sitstand, self.walking = env, sitstand, walking
        self.profile = profile
        self.robot = env.scene["robot"]
        self.ids = mdp._servo_joint_ids(env, self.robot)
        self.home = np.deg2rad(np.asarray(profile["home_deg"], dtype=np.float32))
        self.sim_home = self.robot.data.default_joint_pos[:, self.ids].cpu().numpy()
        self.alpha = np.full((1, 14), profile["action_alpha_leg"], dtype=np.float32)
        self.alpha[:, 5:9] = profile["action_alpha_head"]
        self.reset()

    def reset(self):
        self.env.reset(seed=42)
        self.phase = "hold"
        self.elapsed = self.sim_time = 0.
        self.previous = np.zeros((1,14), dtype=np.float32)
        self.filtered = self.previous.copy()

    def command(self, action):
        if action == "stand":
            if self.phase != "sit":
                return False
            # Installed runtime explicitly preserves history and EMA on stand.
            self.phase, self.elapsed = "stand", 0.
        else:
            self.phase, self.elapsed = action, 0.
            self.previous.fill(0.)
            self.filtered.fill(0.)
        return True

    def step(self, handoff):
        if self.phase == "stand" and handoff and self.elapsed+1e-8 >= self.profile["stand_handoff_s"]:
            self.command("walk")
        flag = int(self.phase == "sit")
        self.env.command_manager.get_term("twist").vel_command_b[:] = 0.
        self.env.command_manager.get_term("twist").vel_command_b[:, 0] = flag
        if self.phase == "hold":
            self.previous.fill(0.)
            self.filtered.fill(0.)
        else:
            obs = self.env.observation_manager.compute()["actor"].cpu().numpy().copy()
            obs[:, 6:20] += self.sim_home-self.home
            obs[:, 34:48] = self.previous
            obs[:, 48:51] = [flag, 0., 0.]
            obs[:, 51:61] = 0.
            model = self.walking if self.phase == "walk" else self.sitstand
            raw = model(obs)
            if not np.isfinite(raw).all():
                raise RuntimeError("Nonfinite policy output")
            self.previous[:] = raw
            self.filtered *= self.alpha
            self.filtered += raw*(1-self.alpha)
        applied = self.filtered+self.home-self.sim_home
        with torch.no_grad():
            self.env.step(torch.as_tensor(applied, device=self.env.device))
        self.elapsed += self.env.step_dt
        self.sim_time += self.env.step_dt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("logs/evaluation/sitstand_1120_baseline/source")
    parser.add_argument("--onnx", type=Path, default=base/"xgoduck_sitstand.onnx")
    parser.add_argument("--walking-onnx", type=Path, default=base/"xgoduck_walk.onnx")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--voltage-v", type=float,
                        help="Use this fixed servo supply voltage (no sag); omitted keeps 7.5 V nominal with the existing sag model")
    args = parser.parse_args()
    fixed_voltage = args.voltage_v is not None
    if fixed_voltage and (not math.isfinite(args.voltage_v) or args.voltage_v <= 0):
        parser.error("Voltage must be positive and finite")
    args.num_envs, args.seed, args.segment_s = 1, 42, 6.
    if not fixed_voltage:args.voltage_v = 7.5
    profile = load_runtime_profile()
    cfg = use_runtime_home(configure(args, "calibrated"))
    if fixed_voltage:
        robot = cfg.scene.entities["robot"]
        robot.articulation.actuators = tuple(replace(act,
            vin_range=(args.voltage_v,args.voltage_v), vin_drop_gain_range=(0.,0.),
            vin_min=args.voltage_v) for act in robot.articulation.actuators)
    cfg.episode_length_s = 1e9
    cfg.events["reset_robot_joints"].params.update(position_range=(0.,0.))
    height = cfg.scene.entities["robot"].init_state.pos[2]
    cfg.events["set_ground_state"].params.update(sitting_prob=0., standing_prob=1.,
        sitting_joint_noise_std=0., sitting_tilt_max=0., standing_z_min=height, standing_z_max=height)
    cfg.events["manual_reset_heading"] = EventTermCfg(func=align_reset, mode="reset")
    env = ManagerBasedRlEnv(cfg, device=args.device)
    server = None
    try:
        sitstand, walking = OnnxPolicy(args.onnx), OnnxPolicy(args.walking_onnx)
        for model in (sitstand, walking):
            if model.metadata.get("joint_names", "").split(",") != profile["joint_order"]:
                raise ValueError("Policy joint order differs from runtime profile")
        control = ManualPolicy(env, sitstand, walking, profile)
        # Warm physics kernels with HOLD only, then return to a fresh paused pose.
        control.step(True)
        if fixed_voltage:
            for actuator in control.robot.actuators:
                actual = torch.as_tensor(actuator._bam_model.actuator.vin)
                torch.testing.assert_close(actual, torch.full_like(actual,args.voltage_v), atol=1e-6, rtol=0)
            print(f"Verified effective BAM supply: {args.voltage_v:g} V fixed (sag disabled; no higher clamp)",flush=True)
        control.reset()
        model, data = env.sim.mj_model, mujoco.MjData(env.sim.mj_model)
        if not np.isclose(model.body_mass.sum(),.870):
            raise RuntimeError("Viewport did not load the calibrated 870 g model")
        data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(model, data)
        server = viser.ViserServer(host=args.host, port=args.port, label="XgoDuck manual simulation")
        server.scene.set_up_direction("+z")
        scene = ViserMujocoScene(server, model, num_envs=1)
        scene.camera_tracking_enabled = False
        style_environment(server, scene, model)
        handles = style_duck(server, model, data)
        operations = queue.SimpleQueue()
        server.gui.add_markdown("## Manual Sit / Stand\n**SIMULATION ONLY · Not recording**")
        play = server.gui.add_checkbox("Run simulation", initial_value=False)
        sit = server.gui.add_button("Sit")
        stand = server.gui.add_button("Stand", disabled=True)
        hold = server.gui.add_button("Hold default pose")
        reset = server.gui.add_button("Reset upright")
        step = server.gui.add_button("Step 20 ms")
        speed = server.gui.add_dropdown("Speed", ("0.25x", "0.5x", "1x"), initial_value="1x")
        handoff = server.gui.add_checkbox("Walking handoff after 1 s", initial_value=True)
        view = server.gui.add_dropdown("View", ("Oblique", "Side", "Front"), initial_value="Oblique")
        status = server.gui.add_markdown("")
        supply = f"{args.voltage_v:g} V {'fixed supply' if fixed_voltage else 'nominal'}"
        server.gui.add_markdown(f"Calibrated nominal model · 870 g total · 275 g head/neck · {supply}\n\nDrag to orbit; scroll to zoom. Reset after a fall. Ideal IMU; automatic recovery is not modeled. Hardware-failure dynamics have not yet been fitted.")
        for button, action in [(sit,"sit"),(stand,"stand"),(hold,"hold"),(reset,"reset"),(step,"step")]:
            button.on_click(lambda _event, action=action: operations.put(action))

        def set_camera(client):
            client.camera.up_direction = (0.,0.,1.)
            client.camera.look_at = (0.,0.,.13)
            client.camera.position = {"Oblique":(.45,-.55,.28),"Side":(0.,-.65,.18),"Front":(.65,0.,.18)}[view.value]
        server.on_client_connect(set_camera)
        @view.on_update
        def _(_event):
            for client in server.get_clients().values():set_camera(client)

        next_step = time.monotonic()
        last_render = 0.
        print(f"Manual simulator ready at http://{args.host}:{server.get_port()} (paused; not recording)",flush=True)
        while True:
            force_render = False
            while not operations.empty():
                action = operations.get_nowait()
                if action == "reset":
                    play.value = False
                    control.reset()
                elif action == "step":
                    play.value = False
                    control.step(handoff.value)
                elif control.command(action):
                    play.value = True
                force_render = True
            now = time.monotonic()
            if play.value and now >= next_step:
                try:
                    control.step(handoff.value)
                except Exception:
                    play.value = False
                    raise
                next_step = now+env.step_dt/float(speed.value[:-1])
            elif not play.value:
                next_step = now
            if force_render or now-last_render >= .05:
                data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                data.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
                mujoco.mj_forward(model, data)
                with server.atomic():
                    scene.update_from_mjdata(data)
                    for body_id, handle in handles:
                        handle.position, handle.wxyz = data.xpos[body_id], data.xquat[body_id]
                    sit.disabled = control.phase in ("sit", "stand")
                    stand.disabled = control.phase != "sit"
                    gravity = control.robot.data.projected_gravity_b[0].cpu().numpy()
                    tilt = np.rad2deg(np.arccos(np.clip(-gravity[2],-1,1)))
                    status.content = f"**{control.phase.upper()} · {control.sim_time:.2f} simulated s**\n\nTilt: {tilt:.1f}° · {'Running' if play.value else 'Paused'}"
                last_render = now
            time.sleep(.002)
    except KeyboardInterrupt:
        pass
    finally:
        if server:server.stop()
        env.close()


if __name__ == "__main__":
    main()
