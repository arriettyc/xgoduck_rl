# XgoDuck RL

Reinforcement-learning environments for training XgoDuck, a small biped whose geometry and inertia differ from MicroDuck. Policies are trained with PPO on [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp) and exported to ONNX.

## Acknowledgments

This repository is a downstream project based on [microduck_rl](https://github.com/pollen-robotics/microduck_rl) by [Pollen Robotics](https://github.com/pollen-robotics). Training runs on [mjlab](https://github.com/mujocolab/mjlab). Joint actuation uses [BAM](https://github.com/Rhoban/bam) (Better Actuator Models) from Rhoban.

Thank you to the authors of those projects.

## What is different

The task code follows the MicroDuck recipes, but the robot does not:

- The MJCF and meshes use the XgoDuck model (`src/mjlab_microduck/robot/xgoduck/`).
- Actuators are the HLS1910 BAM model in `src/mjlab_microduck/robot/xgoduck/params/1910_m6.json`, not the MicroDuck XL330.

SitStand loads a measured mass calibration from
`src/mjlab_microduck/robot/xgoduck/sitstand_mass_calibration.json`: 870 g total,
including 275 g head/neck. The trunk is provisionally 307 g with its existing
CoM; the measured 100 g battery is included in the total, not added separately.
This calibration is applied by `get_sitstand_spec()` after XML loading, so raw
XML viewers still show the legacy masses. Other tasks retain their baseline.
See [training_plan_1120.md](training_plan_1120.md) for assumptions and progress.

## Calibrated SitStand model

Build inspectable MuJoCo scenes and validate the calibrated model:

```bash
uv run python scripts/build_sitstand_models.py
uv run python scripts/validate_sitstand_mass.py -v
```

The build writes `model_variants/xgoduck_sitstand_1128/nominal_scene.xml`, a
manifest, and 24 experimental head-CoM variants. Every scene includes an
`installed_runtime_home` keyframe. Generated files are ignored; regenerate
them from the tracked code. The standalone XML uses companion position PD
for inspection. Policy simulation and training use **mjlab + BAM** instead.

Offsets span −10, −5, 0, +5, +10 mm in torso X (forward) and Z (up), defined
at the reference head pose. Only the main head body's inertial centre moves;
neck links and intrinsic inertias stay fixed. This moves the combined
275 g head/neck CoM by up to 6.68 mm per axis. These are hypotheses, not
measured CoM positions; zero offset remains the nominal model.

Reproduce the paired policy sweep with local copies of the runtime ONNX files:

```bash
uv run python scripts/sweep_sitstand_com.py \
  --onnx logs/evaluation/sitstand_1120_baseline/source/xgoduck_sitstand.onnx \
  --walking-onnx logs/evaluation/sitstand_1120_baseline/source/xgoduck_walk.onnx
```

The 2026-11-28 run passed 800/800 endpoint transitions across 25 variants,
with no falls. The hardware failure remains unexplained; this does not
identify the true CoM or establish transfer reliability. See the
[build report](reports/sitstand_model_build_1128.json) and
[kinematic preview](reports/sitstand_model_preview_1128.png).

`Mjlab-SitStand-Flat-XgoDuck-RuntimeHome` is a separate task using the installed
0.3.6 build's HOME angles and corresponding standing height. Its network
dimensions remain actor 61, critic 74, action 14. HOME changes observation
and action semantics, so checkpoint shape compatibility alone is insufficient.
Runtime action filtering and the one-second walking handoff are implemented
by the sweep wrapper; the training task does not yet implement them. Sensor
alignment/fusion, firmware KD behavior, and battery CoM/inertia remain open.

### Watch the SitStand command sequence

Record the unchanged runtime policies through calibrated BAM/backlash physics:

```bash
uv run python scripts/replay_sitstand.py \
  --onnx logs/evaluation/sitstand_1120_baseline/source/xgoduck_sitstand.onnx \
  --walking-onnx logs/evaluation/sitstand_1120_baseline/source/xgoduck_walk.onnx
uv run python scripts/view_sitstand_replay.py
```

Open `http://localhost:8080`. The 3D viewport starts paused at 0.25× speed;
play, scrub, step by 20 ms, switch sequences, or drag to orbit. For a remote
machine, forward port 8080, or explicitly pass `--host 0.0.0.0` to make the
viewport reachable on that machine's network. The viewport displays recorded
simulator states and does not run policy inference or command hardware.

The viewport uses a dark background, blue floor, and a cream/charcoal/lemon
robot palette based on the physical robot. Edit `scripts/sitstand_view_style.py`
to adjust these colors. Combined STL parts use approximate surface masks for
beak and foot accents. These are display meshes only; they do not change
training assets, mass, contacts, joints, or recorded replay positions.

The standing sequence holds installed HOME for 2 s, commands sit for 6 s,
then stand for 6 s. With `--walking-onnx`, stand hands off to walking idle after
1 s; omit that argument to isolate SitStand. A second sequence starts with an
artificial seated reset. Reset joint/tilt perturbations are disabled, and
heading is fixed to keep views comparable. Both sequences use installed HOME,
runtime action filtering, 7.5 V nominal, ideal gravity with observation delays,
and no automatic reset on a fall.

`logs/replay/sitstand_1130/` contains normal-speed and 4× slow-motion videos,
joint, torso, and contact telemetry, full qpos frames, and a summary. The renderer
copies GPU qpos into CPU MuJoCo for forward kinematics; companion XML PD never
advances the playback. Passive keyframe playback is unsuitable for testing
the learned SitStand flow.

Compare when the head/torso leans, when knees fold, foot motion, and the first
second of ascent against hardware. A visual difference identifies a transfer
question; visual agreement alone does not validate sensor or actuator fidelity.
Training remains pending. See [replay report](reports/sitstand_replay_1130.json).

## Install

You need a CUDA GPU, Python 3.12, and [uv](https://docs.astral.sh/uv/).

```bash
cd xgoduck_rl
uv sync
```

On ARM machines (DGX Spark / GB10, Jetson), the first `uv sync` downloads a large CUDA wheel and uv's default 30 s HTTP timeout can abort it. Set `UV_HTTP_TIMEOUT=600` for that first sync.

## Train

From the repository root:

```bash
uv run train Mjlab-Velocity-Flat-XgoDuck --env.scene.num-envs 4096
uv run train Mjlab-StandUp-Flat-XgoDuck --env.scene.num-envs 4096
uv run train Mjlab-Velocity-Swizzle-XgoDuck --env.scene.num-envs 4096
```

`uv run list-envs` prints every registered task. XgoDuck checkpoints and TensorBoard logs go under `logs/rsl_rl/<experiment>/`.

| Task | Terrain | Experiment directory |
|---|---|---|
| `Mjlab-Velocity-Flat-XgoDuck` | flat | `logs/rsl_rl/xgoduck_velocity/` |
| `Mjlab-Velocity-Rough-XgoDuck` | rough | `logs/rsl_rl/xgoduck_velocity/` |
| `Mjlab-StandUp-Flat-XgoDuck` | flat | `logs/rsl_rl/xgoduck_standup/` |
| `Mjlab-StandUp-Rough-XgoDuck` | rough | `logs/rsl_rl/xgoduck_standup/` |
| `Mjlab-RollerStandUp-Flat-XgoDuck` | flat | `logs/rsl_rl/xgoduck_roller_standup/` |
| `Mjlab-GroundPick-Flat-XgoDuck` | flat | `logs/rsl_rl/xgoduck_ground_pick/` |
| `Mjlab-GroundPick-Rough-XgoDuck` | rough | `logs/rsl_rl/xgoduck_ground_pick/` |
| `Mjlab-SitStand-Flat-XgoDuck` | flat | `logs/rsl_rl/xgoduck_sitstand/` |
| `Mjlab-SitStand-Flat-XgoDuck-RuntimeHome` | flat | `logs/rsl_rl/xgoduck_sitstand_runtime_home/` |
| `Mjlab-SitStand-Rough-XgoDuck` | rough | `logs/rsl_rl/xgoduck_sitstand/` |
| `Mjlab-BallKick-Flat-XgoDuck` | flat | `logs/rsl_rl/xgoduck_ball_kick_right/` |
| `Mjlab-BallKick-Left-Flat-XgoDuck` | flat | `logs/rsl_rl/xgoduck_ball_kick_left/` |
| `Mjlab-Roulade-Flat-XgoDuck` | flat | `logs/rsl_rl/xgoduck_roulade/` |
| `Mjlab-Velocity-Swizzle-XgoDuck` | flat | `logs/rsl_rl/xgoduck_velocity_swizzle/` |

## Play

`play` with no checkpoint flag loads the newest `model_*.pt` in that task's experiment directory:

```bash
uv run play Mjlab-Velocity-Flat-XgoDuck
uv run play Mjlab-Velocity-Swizzle-XgoDuck
```

Pass `--checkpoint-file path/to/model_XXXX.pt` to choose a specific checkpoint.

## ONNX

Export bakes observation normalization into the graph. Run it from the repository root and point it at a trained checkpoint:

```bash
uv run python scripts/export.py Mjlab-Velocity-Flat-XgoDuck \
    --checkpoint-file logs/rsl_rl/xgoduck_velocity/<run>/model_XXXX.pt \
    --onnx-file logs/rsl_rl/xgoduck_velocity/<run>/<run>.onnx
```

If you omit `--onnx-file`, the file is written to `output.onnx` in the current directory. `*.onnx` is gitignored. Keep the export next to the run that produced it, for example `logs/rsl_rl/xgoduck_velocity/<run>/<run>.onnx`.

## Repository contents

- `src/mjlab_microduck/`: training environments, robot assets, and actuator integration.
- `scripts/`: training workflows, playback, ONNX export, and policy inference tools.
- `vendor/bam/`: the pinned BAM runtime, including its upstream documentation and license.
- `pyproject.toml` and `uv.lock`: reproducible dependency configuration.

Training checkpoints, logs, recordings, and local validation tools are excluded from the source release. New training runs write to the ignored `logs/` directory by default. To play archived checkpoints, pass their path with `--checkpoint-file`.

## License

The code is licensed under Apache 2.0. See [LICENSE](LICENSE).
