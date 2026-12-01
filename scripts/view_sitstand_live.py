"""Manual local Sit/Stand simulation: no robot connection or motion recording."""

import argparse
from dataclasses import replace
import math
from itertools import product
import hashlib
import json
from pathlib import Path
import queue
import time

import mujoco
import numpy as np
import torch
import viser
import viser.transforms as vtf
from mjviser import ViserMujocoScene

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from mjlab_microduck.robot.xgoduck_com import load_runtime_profile, head_offset_local, REFERENCE_HEAD_JOINTS
from mjlab_microduck.robot.xgoduck_constants import get_sitstand_spec
from mjlab_microduck.tasks.xgoduck_sitstand_runtime_home import use_runtime_home
from mjlab_microduck.tasks import mdp
from evaluate_sitstand import configure, OnnxPolicy
from sitstand_view_style import style_duck, style_environment
from sweep_sitstand_com import assign_com_variants
from sitstand_hardware_candidate import HardwareSensorCandidate, V26_CONFIG


def align_reset(env, env_ids):
    env.sim.data.qpos[env_ids, :2] = env.scene.terrain.env_origins[env_ids, :2]
    env.sim.data.qpos[env_ids, 3:7] = 0.
    env.sim.data.qpos[env_ids, 3] = 1.


class ManualPolicy:
    def __init__(self, env, sitstand, walking, profile, hardware_candidate_index=None):
        self.env, self.sitstand, self.walking = env, sitstand, walking
        self.profile = profile
        self.robot = env.scene["robot"]
        self.ids = mdp._servo_joint_ids(env, self.robot)
        self.home = np.deg2rad(np.asarray(profile["home_deg"], dtype=np.float32))
        self.sim_home = self.robot.data.default_joint_pos[:, self.ids].cpu().numpy()
        self.alpha = np.full((1, 14), profile["action_alpha_leg"], dtype=np.float32)
        self.alpha[:, 5:9] = profile["action_alpha_head"]
        self.hardware_candidate = (None if hardware_candidate_index is None else
            HardwareSensorCandidate(hardware_candidate_index, env.step_dt))
        self.reset()

    def reset(self):
        self.env.reset(seed=42)
        if self.hardware_candidate is not None:
            self.hardware_candidate.reset()
        self.phase = "hold"
        self.elapsed = self.sim_time = 0.
        self.previous = np.zeros((self.env.num_envs,14), dtype=np.float32)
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
        obs = self.env.observation_manager.compute()["actor"].cpu().numpy().copy()
        if self.hardware_candidate is not None:
            self.hardware_candidate.apply(obs)
        if self.phase == "hold":
            self.previous.fill(0.)
            self.filtered.fill(0.)
        else:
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
    parser.add_argument("--all-variants", action="store_true",
                        help="Compare V01–V25 head-CoM variants plus experimental hardware-filter candidate V26")
    parser.add_argument("--voltage-v", type=float,
                        help="Use this fixed servo supply voltage (no sag); omitted keeps 7.5 V nominal with the existing sag model")
    args = parser.parse_args()
    fixed_voltage = args.voltage_v is not None
    if fixed_voltage and (not math.isfinite(args.voltage_v) or args.voltage_v <= 0):
        parser.error("Voltage must be positive and finite")
    full_grid = list(product([-10,-5,0,5,10], repeat=2))
    grid = full_grid.copy() if args.all_variants else [(0,0)]
    variants = [{"id":f"V{full_grid.index((x,z))+1:02}","head_com_offset_trunk_mm":[x,0,z],
                 "nominal":x==z==0} for x,z in grid]
    if args.all_variants:
        grid.append((0,0))
        variants.append(dict(V26_CONFIG))
    args.num_envs, args.seed, args.segment_s = len(grid), 42, 6.
    if not fixed_voltage:args.voltage_v = 7.5
    profile = load_runtime_profile()
    cfg = use_runtime_home(configure(args, "calibrated"))
    if args.all_variants:
        cfg.scene.env_spacing = .65
        nominal = get_sitstand_spec()
        local = [head_offset_local(nominal,(x/1000,0,z/1000)).tolist() for x,z in grid]
        cfg.events["manual_com_variants"] = EventTermCfg(func=assign_com_variants, mode="startup",
            params={"local_offsets":local,"repeats":1})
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
        control = ManualPolicy(env, sitstand, walking, profile,
            hardware_candidate_index=25 if args.all_variants else None)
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
        if args.all_variants:
            assigned = np.asarray(env._com_variant_assignments)
            if assigned.shape != (26,3) or len(np.unique(assigned[:25],axis=0)) != 25:
                raise RuntimeError("All 25 physical head-CoM assignments must be distinct")
            head = model.body("robot/jaw_soft").id
            np.testing.assert_allclose(env.sim.model.body_ipos[:,head].cpu().numpy(), assigned,
                                       rtol=1e-6,atol=1e-7)
            joints = env.sim.data.qpos[:,3:].cpu().numpy()
            np.testing.assert_array_equal(joints, np.repeat(joints[:1],26,axis=0))
            print("Verified V01–V25 distinct CoMs, V26 nominal CoM + hardware sensor EMA candidate; matched initial poses",flush=True)
        data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(model, data)
        server = viser.ViserServer(host=args.host, port=args.port, label="Microduck manual simulation")
        server.scene.set_up_direction("+z")
        scene = ViserMujocoScene(server, model, num_envs=args.num_envs)
        scene.camera_tracking_enabled = False
        style_environment(server, scene, model)
        handles = style_duck(server, model, data, num_envs=args.num_envs)
        origins = env.scene.terrain.env_origins.cpu().numpy()
        operations = queue.SimpleQueue()
        server.gui.add_markdown("## Manual Sit / Stand\n**SIMULATION ONLY · Not recording**"+
            ("\n\nShared commands apply to all 26 variants. V26: experimental hardware sensor filters; failure not reproduced." if args.all_variants else ""))
        play = server.gui.add_checkbox("Run simulation", initial_value=False)
        sit = server.gui.add_button("Sit")
        stand = server.gui.add_button("Stand", disabled=True)
        hold = server.gui.add_button("Hold default pose")
        reset = server.gui.add_button("Reset upright")
        step = server.gui.add_button("Step 20 ms")
        speed = server.gui.add_dropdown("Speed", ("0.25x", "0.5x", "1x"), initial_value="1x")
        handoff = server.gui.add_checkbox("Walking handoff after 1 s", initial_value=True)
        labels = [f"{v['id']} | X {x:+d}, Z {z:+d} mm"+(" | NOMINAL" if v['nominal'] else "")
                  if v["id"] != "V26" else "V26 | HW sensor filters | UNFITTED"
                  for v,(x,z) in zip(variants,grid)]
        nominal_index = next(i for i,v in enumerate(variants) if v['nominal'])
        selected = server.gui.add_dropdown("Selected variant", tuple(labels), initial_value=labels[nominal_index])
        views = ("Overview", "Oblique", "Side", "Front") if args.all_variants else ("Oblique", "Side", "Front")
        view = server.gui.add_dropdown("View", views, initial_value=views[0])
        download = server.gui.add_button("Download selected configuration")
        status = server.gui.add_markdown("")
        supply = f"{args.voltage_v:g} V {'fixed supply' if fixed_voltage else 'nominal'}"
        server.gui.add_markdown(f"870 g total · 275 g head/neck · {supply}\n\nHead-body CoM offsets use torso axes at the reference pose. Geometry and masses are shared. V01–V25 use ideal sensors. V26 adds measured gyro/velocity smoothing at policy times; gravity remains ideal. Automatic recovery is not modeled. No variant is a verified hardware-failure fit.")
        tile_labels = []
        def tile_text(i, selected_index):
            v = variants[i];x, _, z = v['head_com_offset_trunk_mm']
            if v["id"] == "V26":
                return ("> " if i==selected_index else "")+"V26 HW filters (unfitted)"
            return ("> " if i==selected_index else "")+f"{v['id']}  X{x:+d} Z{z:+d} mm"+(" (nominal)" if v['nominal'] else "")
        if args.all_variants:
            for i,(v,(x,z)) in enumerate(zip(variants,grid)):
                tile_labels.append(server.scene.add_label(f"/variant_ids/{v['id']}",tile_text(i,nominal_index),
                    position=origins[i]+[0,-.23,.03],font_size_mode="screen",font_screen_scale=.8,
                    visible=False))
        def reveal_label(index):
            with server.atomic():
                for i, label in enumerate(tile_labels):
                    label.visible = i == index
                    label.text = tile_text(i, index)

        def select_duck(event):
            index = event.instance_index if args.all_variants else 0
            if index is not None and 0 <= index < len(variants):
                selected.value = labels[index]
                reveal_label(index)

        for _body_id, handle in handles:
            handle.on_click(select_duck)
        if args.all_variants:
            server.gui.add_markdown("Click a duck to show its ID. Only the selected duck's label is visible.")

        hashes = {"sitstand":hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
                  "walking":hashlib.sha256(args.walking_onnx.read_bytes()).hexdigest()}
        @download.on_click
        def _(event):
            variant = variants[labels.index(selected.value)]
            export = {**variant,"head_com_offset_trunk_m":[v/1000 for v in variant['head_com_offset_trunk_mm']],
                "offset_body":"jaw_soft",
                "reference_head_joint_rad":REFERENCE_HEAD_JOINTS,"total_mass_kg":.870,
                "head_neck_mass_kg":.275,"supply_voltage_v":args.voltage_v,
                "fixed_voltage":fixed_voltage,"policy_sha256":hashes,
                "runtime_profile":profile,
                "spec_factory":"mjlab_microduck.robot.xgoduck_constants.get_sitstand_variant_spec",
                "note":"Selected visual candidate only; no training or hardware-dynamics fit performed."}
            if variant["id"] == "V26":
                export["sensor_filter_factory"] = "scripts.sitstand_hardware_candidate.HardwareSensorCandidate"
                export["note"] = "Hardware-informed sensor-filter candidate only; failure not reproduced; not ready for training."
            if event.client is not None:
                event.client.send_file_download(f"xgoduck_{variant['id']}_configuration.json",
                    json.dumps(export,indent=2).encode())
        for button, action in [(sit,"sit"),(stand,"stand"),(hold,"hold"),(reset,"reset"),(step,"step")]:
            button.on_click(lambda _event, action=action: operations.put(action))

        def set_camera(client):
            client.camera.up_direction = (0.,0.,1.)
            if view.value == "Overview":
                centre = origins.mean(axis=0)
                client.camera.look_at = centre+[0,0,.10]
                client.camera.position = centre+[2.3,-3.1,3.5]
            else:
                origin = origins[labels.index(selected.value)]
                client.camera.look_at = origin+[0,0,.13]
                client.camera.position = origin+np.array({"Oblique":(.35,-.35,.26),"Side":(0.,-.45,.18),"Front":(.45,0.,.18)}[view.value])
        server.on_client_connect(set_camera)
        @view.on_update
        def _(_event):
            for client in server.get_clients().values():set_camera(client)
        @selected.on_update
        def _(_event):
            reveal_label(labels.index(selected.value))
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
                positions = env.sim.data.xpos.cpu().numpy()
                rotations = env.sim.data.xmat.cpu().numpy().reshape(args.num_envs,model.nbody,3,3)
                with server.atomic():
                    scene.update_from_arrays(positions,rotations)
                    for body_id, handle in handles:
                        quaternions = vtf.SO3.from_matrix(rotations[:,body_id]).wxyz
                        if args.num_envs == 1:
                            handle.position, handle.wxyz = positions[0,body_id], quaternions[0]
                        else:
                            handle.batched_positions, handle.batched_wxyzs = positions[:,body_id], quaternions
                    sit.disabled = control.phase in ("sit", "stand")
                    stand.disabled = control.phase != "sit"
                    index = labels.index(selected.value)
                    gravity = control.robot.data.projected_gravity_b[index].cpu().numpy()
                    tilt = np.rad2deg(np.arccos(np.clip(-gravity[2],-1,1)))
                    status.content = f"**{control.phase.upper()} · {control.sim_time:.2f} simulated s**\n\nSelected: **{variants[index]['id']}** · Tilt: {tilt:.1f}° · {'Running' if play.value else 'Paused'}"
                last_render = now
            time.sleep(.002)
    except KeyboardInterrupt:
        pass
    finally:
        if server:server.stop()
        env.close()


if __name__ == "__main__":
    main()
