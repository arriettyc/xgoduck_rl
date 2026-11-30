"""Orbit, pause, scrub and step recorded BAM SitStand motion in a browser.

No policy, training, hardware commands or physics integration run here.
MuJoCo forward kinematics positions the meshes from saved simulator qpos.
"""

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import viser
from mjviser import ViserMujocoScene

from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from sitstand_view_style import style_duck, style_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path, default=Path("logs/replay/sitstand_1130"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    report = json.loads((args.replay_dir/"summary.json").read_text())
    labels = {"stand": "Stand > Sit > Stand", "sit": "Sit > Stand > Sit"}
    records = {}
    for key in report["cycles"]:
        with np.load(args.replay_dir/f"{key}_render_states.npz") as archive:
            states = {name: archive[name].copy() for name in archive.files}
        with np.load(args.replay_dir/f"{key}_telemetry.npz") as archive:
            states["telemetry"] = {name: archive[name].copy() for name in archive.files}
        records[labels[key]] = states
    cfg = load_env_cfg("Mjlab-SitStand-Flat-XgoDuck-RuntimeHome", play=True)
    cfg.scene.num_envs = 1
    model = Scene(cfg.scene, device="cpu").compile()
    if any(r["qpos"].shape[1] != model.nq or not np.isfinite(r["qpos"]).all()
           for r in records.values()):
        raise ValueError("Replay state does not match the current model or contains nonfinite values")
    data = mujoco.MjData(model)
    server = viser.ViserServer(host=args.host, port=args.port, label="XgoDuck SitStand replay")
    server.scene.set_up_direction("+z")
    scene = ViserMujocoScene(server, model, num_envs=1)
    scene.camera_tracking_enabled = False
    style_environment(server, scene, model)
    data.qpos[:] = next(iter(records.values()))["qpos"][0]
    mujoco.mj_forward(model, data)
    duck_handles = style_duck(server, model, data)
    server.gui.add_markdown("## SitStand replay\nRecorded ONNX + BAM motion · **no hardware commands**")
    cycle = server.gui.add_dropdown("Sequence", tuple(records), initial_value=next(iter(records)))
    playing = server.gui.add_checkbox("Play", initial_value=False)
    speed = server.gui.add_dropdown("Speed", ("0.25x", "0.5x", "1x"), initial_value="0.25x")
    loop = server.gui.add_checkbox("Loop", initial_value=False)
    record = records[cycle.value]
    slider = server.gui.add_slider("Time (s)", min=float(record["time_s"][0]),
        max=float(record["time_s"][-1]), step=.02, initial_value=float(record["time_s"][0]))
    reset = server.gui.add_button("Restart")
    step = server.gui.add_button("Next frame (20 ms)")
    sit = server.gui.add_button("Jump to first command (2 s)")
    stand = server.gui.add_button("Jump to return command")
    camera = server.gui.add_dropdown("View", ("Oblique", "Side", "Front"), initial_value="Oblique")
    status = server.gui.add_markdown("")
    server.gui.add_markdown("Drag to orbit · scroll to zoom.\n\nIdeal gravity; firmware IMU/recovery and exact servo KD are not modeled.")

    def set_camera(client):
        client.camera.up_direction = (0., 0., 1.)
        client.camera.look_at = (0., 0., .13)
        client.camera.position = {"Side": (0., -.65, .18), "Oblique": (.45, -.55, .28),
                                  "Front": (.65, 0., .18)}[camera.value]

    server.on_client_connect(set_camera)

    @camera.on_update
    def _(_event):
        for client in server.get_clients().values():
            set_camera(client)

    def seek(t):
        playing.value = False
        slider.value = min(slider.max, max(slider.min, t))

    @slider.on_update
    def _(event):
        if event.client_id is not None:
            playing.value = False

    @cycle.on_update
    def _(_event):
        record = records[cycle.value]
        slider.max = float(record["time_s"][-1])
        seek(float(record["time_s"][0]))

    reset.on_click(lambda _event: seek(slider.min))
    step.on_click(lambda _event: seek(slider.value+.02))
    sit.on_click(lambda _event: seek(2.02))
    stand.on_click(lambda _event: seek(2.02+report["segment_s"]))
    print(f"Viewport ready: http://{args.host}:{server.get_port()} (paused)", flush=True)
    previous = time.monotonic()
    last_frame = None
    cursor = slider.value
    try:
        while True:
            now = time.monotonic()
            elapsed, previous = now-previous, now
            if playing.value:
                cursor += elapsed*float(speed.value[:-1])
                if cursor >= slider.max:
                    if loop.value:
                        cursor = slider.min
                    else:
                        cursor = slider.max
                        playing.value = False
                slider.value = round(cursor/.02)*.02
            else:
                cursor = slider.value
            record = records[cycle.value]
            idx = int(np.abs(record["time_s"]-slider.value).argmin())
            if last_frame != (cycle.value, idx):
                data.qpos[:] = record["qpos"][idx]
                # Center the initial XY location without hiding later translation.
                data.qpos[:2] -= record["qpos"][0, :2]
                mujoco.mj_forward(model, data)
                scene.update_from_mjdata(data)
                for body_id, handle in duck_handles:
                    handle.position = data.xpos[body_id]
                    handle.wxyz = data.xquat[body_id]
                t = record["telemetry"]
                status.content = (
                    f"**{record['time_s'][idx]:.2f} s · {record['command'][idx]} · {record['controller'][idx]}**\n\n"
                    f"Height: {t['height_m'][idx,0]*1000:.1f} mm  \n"
                    f"Pitch: {t['pitch_deg'][idx,0]:+.1f}° · Tilt: {t['tilt_deg'][idx,0]:.1f}°  \n"
                    f"Peak joint torque: {t['torque_nm'][idx,0]:.3f} Nm")
                last_frame = (cycle.value, idx)
            time.sleep(1/60)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
