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

## Install

You need a CUDA GPU, Python 3.12, and [uv](https://docs.astral.sh/uv/).

```bash
cd xgoduck_rl
uv sync
```

On ARM machines (DGX Spark / GB10, Jetson), the first `uv sync` downloads a large CUDA wheel and uv's default 30 s HTTP timeout can abort it. Set `UV_HTTP_TIMEOUT=600` for that first sync.

## Manual SitStand simulator

```bash
uv run python scripts/view_sitstand_live.py --host 0.0.0.0 --port 8082
```

Open `http://localhost:8082` (or the simulator machine's address). This is a
live MuJoCo/BAM simulation with manual **Sit** and **Stand** buttons, pause,
single-step, slow motion, camera controls, and **Reset upright**. It starts
paused in default HOLD. Sit starts simulation; Stand becomes available after
Sit. The walking handoff after one simulated second can be toggled. Falls do
not automatically reset the robot.

No robot connection or motion recording is used. It loads the calibrated
870 g model, installed HOME, runtime action filters, and nominal 7.5 V settings
with ideal IMU observations. Sit-to-stand preserves action history/filter state
as the installed runtime does; switching to walking resets them. The cream,
lemon, and charcoal palette is display-only. This viewport is not a replay of
the low-voltage hardware capture and does not establish transfer reliability.

Add `--voltage-v 6.6` for a fixed 6.6 V servo supply. This explicit override
disables the approximate sag model and sets its clamp to the requested
voltage, keeping the supply fixed. Initialization
verifies the effective BAM voltage after a HOLD-only step. Without the flag,
the existing 7.5 V nominal supply and sag settings remain in use. The model is
still the calibrated nominal mass model, not a dynamics fit to the recorded
hardware failure.

To keep the viewport alive after a terminal/tool session ends, launch it as a
supervised user service from the repository root:

```bash
systemd-run --user --unit=xgoduck-manual-viewport \
  --working-directory="$PWD" \
  --property=Restart=on-failure --property=RestartSec=3 \
  "$PWD/.venv/bin/python" "$PWD/scripts/view_sitstand_live.py" \
  --host 0.0.0.0 --port 8082
```

Manage an existing service with `systemctl --user status`, `restart`, or `stop`
followed by `xgoduck-manual-viewport`. This transient service survives the
launching session and restarts on failure; it is not installed for automatic
startup after a reboot. Avoid launching a second viewer on the same port.

### Compare 25 CoM variants and hardware candidate V26

```bash
uv run python scripts/view_sitstand_live.py \
  --host 0.0.0.0 --port 8083 --voltage-v 6.6 --all-variants
```

The viewport runs 26 independent physics worlds with the same initial
joint/orientation state and shared manual commands. For V01–V25, the main head body's CoM
is different in each world; masses, geometry, intrinsic inertia, policies,
filters, and voltage stay the same. Labels show stable IDs and torso X/Z
offsets in millimetres. **V13 is the nominal model**, including in single-model
mode. These are the same 25 offset combinations exported by the model builder.

| Head X / Z (mm) | −10 | −5 | 0 | +5 | +10 |
|---|---|---|---|---|---|
| −10 | V01 | V02 | V03 | V04 | V05 |
| −5 | V06 | V07 | V08 | V09 | V10 |
| 0 | V11 | V12 | **V13** | V14 | V15 |
| +5 | V16 | V17 | V18 | V19 | V20 |
| +10 | V21 | V22 | V23 | V24 | V25 |

ID labels start hidden. Click any part of a duck to select it and show only
its label; selecting another duck hides the previous label. The sidebar
**Selected variant** control also reveals that variant. Choose an
Oblique/Side/Front view to inspect it;
Overview shows all 26. Sit/Stand commands always apply to all variants for
comparison. **Download selected configuration** exports the ID, offset,
reference pose, mass targets, supply setting, runtime profile, and policy hashes
as JSON for later candidate selection. It does not record motion or start
training. Visual similarity alone does not establish a hardware dynamics fit.
**V26 is an experimental hardware sensor-filter candidate**, using V13's nominal
CoM and the measured gyro EMA (0.5) and joint-velocity EMA (0.4), referenced to
100 Hz. It evaluates those filters at 50 Hz policy times using source-time
exponent scaling, preserving history across Sit→Stand→Walk. Reset clears the
filter state. Gravity remains ideal; the runtime accelerometer correction and
complementary gravity estimator are not yet modeled. Physics, masses, and
actuator strength are unchanged. No fall trajectory or external force is imposed.

**V26 is not a verified hardware-failure patch and is not ready for training.**
The offline 6.6 V test still stands successfully. This isolates a known sensor
processing gap, but does not identify the cause of the failed hardware ascent.
Its downloaded configuration includes these limitations. Run the reproducible
summary-only check with:

```bash
uv run python scripts/check_sitstand_hardware_candidate.py
```

To record the same offline test (V26 side/oblique MP4 at 25 fps, state trace
at 50 Hz, and JSON summary), use:

```bash
uv run python scripts/check_sitstand_hardware_candidate.py \
  --record-dir logs/evaluation/v26_recorded_1130
```

The recording renders the actual GPU states using forward kinematics; it does
not run a separate CPU simulation. The 2026-11-30 recorded trial also stood
successfully; see `reports/sitstand_v26_recording_1130.json`.

Run repeated V26 trials without changing physics or voltage:

```bash
uv run python scripts/repeat_sitstand_v26.py --fresh-trials 5 --continuous-trials 15
```

This saves all 50 Hz traces and a per-trial summary. It renders a video from
the actual saved states of the first failed ascent or post-handoff tip; if no
failure occurs, it records the trial with the highest tilt and labels that
selection in the summary. Fresh resets use the same seed; continuous cycles
preserve physical state between commands. These are simulation repeatability
checks, not estimates of hardware failure probability. The 2026-11-30 run
completed all 20 ascents without a failure; maximum Stand tilt was 6.87°.
See `reports/sitstand_v26_repeated_1130.json`.

The running comparison service is `xgoduck-variants-viewport`.

## Charged hardware dynamics replay

The 2026-12-01 charged hardware capture includes a normal sit followed by a
failed stand at 7.7–7.9 V. Native inputs/actions/feedback have complete coverage
and verified policy parity. Raw files remain local; summaries and plots are in
[the capture report](reports/fullcharge_sitstand_1201.json) and
[the mechanical replay report](reports/fullcharge_mechanical_replay_1201.json).

```bash
PYTHONPATH=scripts uv run python scripts/analyze_fullcharge_sitstand.py
PYTHONPATH=scripts uv run python scripts/replay_native_mechanics.py
PYTHONPATH=scripts uv run python scripts/replay_native_mechanics.py \
  --segment stand --out logs/evaluation/mechanical_stand_replay_1201
```

The replay requires the original local native capture. It applies recorded
initial joints, board targets and measured loaded voltage to the existing
MuJoCo/BAM physics, with explicit initial-attitude hypotheses. No actor inference
is performed and post-DISARM data is excluded. The body motion still differs
from hardware, so this is not a fitted training model or a new viewport variant.
Mass, CoM, inertia and motor constants are unchanged; the 15 ms lag and friction
remain assumptions. Do not use the replay's imposed target trajectory as a
trainable recovery policy.

## Recovered SitStand training initializer

The installed 1250-derived ONNX actor can be reconstructed as a trainable
PyTorch network and paired with the public Microduck 2250 critic:

```bash
PYTHONPATH=scripts uv run python scripts/recover_sitstand_actor.py
```

This requires the local source ONNX, Microduck checkpoint bundle and native
capture referenced in `training_plan_1120.md`. It writes a local warm-start
checkpoint under `logs/warm_starts/`, verifies ONNX parity, actual target reset
observations, gradients and strict reload, and performs no training updates.
The script refuses to overwrite an existing checkpoint; use a new `--out`
directory when repeating it.

Load with `mjlab_microduck.actor_recovery.load_recovered_warm_start` on a new PPO
algorithm. This restores the recovered actor's frozen normalization and fresh
optimizer state; ordinary runner resume does not restore that normalization
rule. The borrowed critic requires value validation/refitting for the new task.
See [training plan](training_plan_1120.md) and
[validation report](reports/sitstand_actor_recovery_1130.json).

All XGO training tasks sample supply at **7.4–8.0 V**, with a modeled sag floor
of **6.0 V**. The effective voltage is `max(sampled_voltage - load_sag, 6.0)`;
the floor permits lower loaded voltages but does not itself sample a low battery
or modify hardware battery protection. Fixed-voltage diagnostic overrides keep
their explicitly requested supply settings.

## XGO logging and private model uploads

All 14 registered XGO task variants use **W&B for metrics/configuration**
and private HF model repository **`arriettyc/microduck` for checkpoints**.
This includes Velocity, Swizzle, StandUp, roller StandUp, GroundPick, SitStand
(including RuntimeHome), both BallKick directions and Roulade. Shared logging
defaults live in `tasks/xgoduck_rl_cfg.py`; both base XGO actuator configurations
use the **6.0 V** sag floor. Microduck reference recipes retain their settings.

Authenticate locally before training; credentials are not stored in the repo:

```bash
.venv/bin/wandb login
.venv/bin/hf auth login
```

At each checkpoint save (normally every 250 iterations plus the final save),
the runner uploads the full actor/critic/optimizer `.pt`, a matching fresh ONNX
export when available, `params/env.yaml`, `params/agent.yaml`, and a checksum /
normalization manifest. The HF layout is:

```text
runs/<experiment>/<run_directory>/model_<iteration>.pt
runs/<experiment>/<run_directory>/model_<iteration>.onnx
runs/<experiment>/<run_directory>/model_<iteration>.json
runs/<experiment>/<run_directory>/params/{env,agent}.yaml
```

`hf_model_repo="arriettyc/microduck"` enables this HF path. The inherited
`upload_model=False` flag deliberately keeps **W&B model-file uploads off**;
it does not disable HF uploading. CLI override: `--agent.hf-model-repo REPO_ID`.
Use `--agent.hf-model-repo None` to disable the HF path explicitly.

The runner checks private visibility and write access before training. It
refuses public repositories, and rechecks privacy before every upload. Failed
uploads retain immutable snapshots under the run's `.hf_upload_queue/` and
retry at the next save. A stale or incomplete ONNX is not uploaded as a new
checkpoint's export. Only the listed checkpoint/config files are staged;
private notes, hardware logs and other run files are not scanned or uploaded.

Retry pending snapshots without starting training:

```bash
.venv/bin/python -m mjlab_microduck.checkpoint_upload \
  --repo arriettyc/microduck --run-dir logs/rsl_rl/<experiment>/<run_directory>
```

The recovered-actor loader and planned critic-only warm-up remain separate
from this logging configuration; enabling uploads does not start training.

## Train

From the repository root:

```bash
uv run train Mjlab-Velocity-Flat-XgoDuck --env.scene.num-envs 4096
uv run train Mjlab-StandUp-Flat-XgoDuck --env.scene.num-envs 4096
uv run train Mjlab-Velocity-Swizzle-XgoDuck --env.scene.num-envs 4096
```

`uv run list-envs` prints every registered task. Local checkpoints and event logs go under `logs/rsl_rl/<experiment>/`; all XGO tasks also log metrics to W&B and upload model saves to the configured private HF repository.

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
