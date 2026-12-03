# XgoDuck SitStand training plan — created 2026-11-20, updated 2026-12-01

## Objective

Fine-tune the existing SitStand actor into **one policy** that retains upright hold, stand → sit, seated hold, and sit → stand, while extending **Stand** to recover from back-down, face-down, side-down, tangled/folded-leg, and varied-neck starting poses. Do not train a separate GetUp policy or 26 independently trained policies. Use the measured XgoDuck hardware model and physically plausible domain randomization to improve transfer without depending on exact reproduction of one recorded failure.

Keep the actor's existing 61-observation / 14-action interface and command encoding where possible: **0 = Stand/recover, 1 = Sit**. Mouth remains outside the 14-action policy. Fallen-pose episodes request Stand; normal upright episodes exercise both commands. Hardware deployment requires runtime recovery routing and timeout changes as well as a successful learned policy.

## Progress and next action

- [x] Review local SitStand configuration, robot physics, inference conventions, and upstream Microduck reference.
- [x] Record hardware measurements: **870 g total**, **275 g complete head + neck**, **100 g battery**.
- [x] Confirm intended head geometry and battery mounting position.
- [x] **1. Update and validate the nominal mass model** (provisional lumped trunk/battery allocation).
- [x] **2. Evaluate the bundled existing policy on the calibrated model** and audit the installed runtime.
- [x] Build calibrated MuJoCo scenes, installed-HOME task, and 25 head-CoM variants.
- [x] Capture the complete native failed ascent at 6.5–6.6 V; verify installed ONNX/input/action parity.
- [x] Capture a charged, untouched full sit→stand attempt (2026-12-01), verify native parity, and apply recorded state/targets/supply to an isolated mechanical replay. Stand still failed at 7.7–7.9 V; body-motion fit remains unresolved.
- [x] Add experimental V26 gyro/velocity filtering; record an offline test and 20 repeated tests at 6.6 V. **No failed ascent reproduced.**
- [x] Agree to extend the existing SitStand policy with fallen-pose recovery and simulated hardware domain randomization (2026-11-30).
- [x] Recheck public LuwuDynamics checkpoint availability (2026-11-30); no trainable XgoDuck checkpoint found in the checked source branch, tags, or releases.
- [x] Recover and verify the installed `model_1250.pt`-derived actor; borrow the Microduck `model_2250.pt` critic with a fresh Adam optimizer.
- [ ] **NEXT: implement recovery resets/rewards and the mixed curriculum, then validate/refit the borrowed critic before substantial actor updates.** Do not evaluate or select the newer ONNX as an initializer.
- [ ] Continue sim-to-hardware identification alongside task development, using the native trace to constrain actuator/sensor/contact uncertainty.
- [ ] **3. Implement physically valid fallen-pose resets, a mixed reset curriculum, and recovery-compatible termination rules.**
- [ ] **4. Fine-tune one shared SitStand/recovery policy on one GPU**, retaining normal SitStand episodes.
- [ ] **5. Add recovery rewards and monitor old-behavior regressions.**
- [ ] **6. Expand domain randomization, validate each pose family, and adapt runtime routing/handoff before hardware trials.**

**Current status:** actor reconstruction and the Microduck-critic warm-start checkpoint are complete and validated. Recovery-task implementation, critic refitting and PPO training have **not started**. V01–V25 are CoM sensitivity hypotheses; V26 adds partial sensor filtering to nominal physics. None is a verified hardware-failure fit. The repeated V26 check had 20/20 valid seated starts and successful ascents (5 fresh resets, 15 consecutive cycles), with maximum Stand tilt 6.87°; see [results](reports/sitstand_v26_repeated_1130.json).

**Updated training gate:** exact reproduction of the old failed ascent is no longer an absolute prerequisite for a simulation curriculum experiment. Before that experiment, require actor parity, valid reset states, plausible actuator/contact limits, runtime-aligned observation/action conventions, and a preserved nominal baseline. Continue fitting/validating against hardware data in parallel; simulator recovery success alone does not authorize deployment or establish transfer. The provisional trunk/battery CoM and inertia remain uncertain.

## 1. Update and validate the mass model

### Measurements and comparison

The final **275 g head + neck measurement supersedes the earlier 270 g head-only estimate**. Total robot mass includes the installed battery. Measurements are approximate.

| Quantity | Old simulator | Applied nominal calibration / measured target | Difference |
|---|---:|---:|---:|
| Complete robot | 790.9 g | 870 g | +79.1 g |
| Complete head + neck | 252.9 g | 275 g | +22.1 g (+8.74%) |
| Everything outside head + neck, including battery | 538.0 g | 595 g | +57.0 g |
| Battery | Existing contribution unresolved | 100 g | Do not add 100 g without checking existing inclusion |

Baseline model: `src/mjlab_microduck/robot/xgoduck/robot_allcollisions_backlash.xml`, selected by `get_sitstand_spec()` in `src/mjlab_microduck/robot/xgoduck_constants.py`.

### Applied head/neck allocation

The loader preserves the existing mass proportions, body-frame centers of mass, and geometry. Each head/neck body's mass and inertia tensor is multiplied by **275 / 252.9 ≈ 1.087386** for the current XML. This is an initial identification assumption; it does not establish the true component mass distribution or inertia.

| Model body | Old mass | Applied mass, approximately |
|---|---:|---:|
| `neck` | 45.312 g | 49.272 g |
| `neck_pitch` | 3.882 g | 4.221 g |
| `yaw_roll_motion` | 34.727 g | 37.761 g |
| `jaw_soft` | 168.979 g | 183.746 g |
| **Combined** | **252.900 g** | **275.000 g** |

The combined measured assembly is mapped to these four bodies for the initial calibration. Do not assign 275 g to `jaw_soft` alone.

### Trunk and battery allocation

The old trunk mass was **250 g**. After the head/neck correction alone, total mass would be **813 g**, leaving **57 g** to reach 870 g. The applied provisional calibration puts that residual into the trunk: **307 g**, with mass and inertia scaled by **1.228**. Trunk CoM remains `(-0.012276, -0.00001265566, -0.01955284246)` m in its body frame.

Inspection of the source CAD CSV, URDF, converter, and checked-in XML did not establish how much of the 100 g battery was already included. There is no separately named battery body in the reviewed model. Unchanged mounting position does not establish whether its mass is already represented correctly. No separate battery mass is added.

This is a **lumped residual-mass estimate**, keeping the other links unchanged. It matches total mass but does not identify the rear battery's contribution to trunk CoM and pitch inertia. Validate sensitivity to plausible rearward CoM/inertia changes before relying on it for transfer.

If representing the battery explicitly, subtract any existing battery contribution from the trunk before adding the measured battery at its mounting position. Combine inertias using the parallel-axis theorem where needed; avoid double counting.

### Implementation and completion checklist

- [x] Establish a single calibration source: `src/mjlab_microduck/robot/xgoduck/sitstand_mass_calibration.json`.
- [x] Set the combined head/neck mass to 275 g and scale its inertias consistently.
- [x] Explicitly document the provisional 307 g trunk/battery allocation; obtain 870 g total.
- [x] Reconcile generation logic through a post-load calibration: `convert_from_urdf.py` retains the 0.8 kg legacy baseline, while `get_sitstand_spec()` reapplies the measured group/total targets after loading generated XML. Regeneration cannot silently remove the calibration; different regenerated link masses will change the residual trunk budget and require revalidation.
- [x] Keep calibration scoped to SitStand; registered Walk, StandUp, and Roulade retain their 790.9 g baseline.
- [x] Compile registered Flat/Rough, train/play SitStand model factories and verify mass targets, valid inertias, and preserved geometry.
- [x] Record actual applied values and affected files here, then check off stage 1.

Implementation: `src/mjlab_microduck/robot/xgoduck_mass_calibration.py` reads the calibration file, scales full or diagonal inertia tensors with mass, and assigns the remaining mass to the trunk. `xgoduck_constants.py:get_sitstand_spec()` applies it. Shared XML is not rewritten; opening raw XML directly still shows baseline masses. The converter documentation and repository README explain this distinction.

Validation: `.venv/bin/python scripts/validate_sitstand_mass.py -v` (six checks passed as of 2026-11-28) checks measured totals; preserved link/geom/joint/site geometry and inertial CoM/axes; positive principal inertias and triangle inequalities; unchanged non-calibrated link masses; repeat application; diagonal/full tensor handling; invalid mass-budget rejection; registered task isolation; head-CoM frame conversion; and installed-HOME pose consistency. Existing startup mass randomization still produces variations around the nominal calibrated model.

## 2. Evaluate the existing checkpoint on the calibrated model

Identify the `.pt` checkpoint, exported ONNX, and actual hardware runtime revision. Keep an unchanged baseline checkpoint for comparisons.

Test standing hold, descent, seated hold, and ascent separately. Record completion time, backward pitch and pitch rate, joint targets versus encoder positions, supporting contacts, and actuator effort. On hardware, also record voltage under load and available current/load telemetry.

Check whether the corrected simulator reproduces the observed backward failure. Good joint tracking followed by tipping suggests balance/contact problems; large tracking error before tipping suggests actuator limitations or runtime mismatch.

Before using `scripts/infer_policy.py` as a deployment rehearsal, correct its Microduck defaults for XgoDuck: model, HOME offsets, and actuator assumptions. Verify the actual hardware runtime independently:

- 50 Hz policy execution and action scale 1.0.
- 61D actor observations with correct joint order/signs, gravity convention, and previous-action semantics.
- Posture flag 0 = stand and 1 = sit; initially zero head/body commands.
- HOME offsets consistent with the XgoDuck training model.
- Firmware gains, voltage, delay, and action filtering consistent with training assumptions.
- ONNX export includes observation normalization.

**Completion gate:** a reproducible baseline for all four behaviors, with failure mode and runtime consistency documented.

### Completed baseline evaluation — 2026-11-20

**Policy identification.** The local `model_0.pt` and `model_4.pt` are from a five-iteration smoke run and are not the trained baseline. Instead, evaluated `python/xgoduck_sitstand.onnx` bundled with runtime **v0.3.6**, commit `30925cd1f8e5e78c5bbbf97efb89cf2f61182aee`. Its metadata identifies a SitStand training run ending in `model_1250.pt`. The exact training recipe and corresponding trainable `.pt` are not available locally. The model installed on the physical duck has not been hash-verified; the bundled default is the candidate baseline.

SitStand ONNX SHA-256: `0edc351836a1c7e78728bac37d69f1108d0ee14277f5f85da6fe7ade988f949d`.

**Method.** `scripts/evaluate_sitstand.py` runs the original fixed-batch ONNX in the registered task's BAM/backlash physics, without training. For each configuration, 32 seeded resets start standing and 32 start seated. Each rollout holds its initial posture for 2 s, commands the opposite posture for 6 s, then commands the initial posture for 6 s. Tests retain training observation delays, use ideal projected gravity without observation noise/misalignment, and fix nominal voltage to 7.7 V, sag gain to 0.1, actuator delay to 15 ms, and foot friction to 0.5. Reset perturbations are small: ±0.01 rad standing joint offsets, 0.01 rad Gaussian seated noise, and ±2° pitch/roll. Head commands stay at HOME; pushes and mass/CoM randomization are disabled. Seeds are paired across configurations, so variants are not independent statistical samples.

**Success criterion.** Reach the target height within 12 mm, tilt within 15°, and root linear speed below 0.05 m/s continuously for 0.5 s; satisfy those conditions for at least 80% of the final second; remain finite; and avoid backward pitch below −45° or tilt above 60°. A transition must start from a valid held posture. Initial holds ignore the first 0.5 s of spawn settling. This is an endpoint/fall criterion, **not a gentleness criterion**.

| Configuration | Stand hold | Sit hold | Descents | Ascents | Backward falls |
|---|---:|---:|---:|---:|---:|
| Legacy mass, unfiltered | 32/32 | 32/32 | 64/64 | 64/64 | 0 |
| Legacy mass, runtime action path | 32/32 | 32/32 | 64/64 | 64/64 | 0 |
| Calibrated mass, unfiltered | 32/32 | 32/32 | 64/64 | 64/64 | 0 |
| Calibrated mass, runtime action path | 32/32 | 32/32 | 64/64 | 64/64 | 0 |
| Legacy mass, runtime action path + 1 s stand-to-walk handoff | 32/32 | 32/32 | 64/64 | 64/64 | 0 |
| Calibrated mass, runtime action path + 1 s stand-to-walk handoff | 32/32 | 32/32 | 64/64 | 64/64 | 0 |

There are **384 rollouts and 768 transitions** across the six configurations. This small nominal test is not the 1,000-trial randomized acceptance test in stage 6. Maximum backward pitch across all rollouts was approximately 4.81°, well below the backward-fall threshold.

For the calibrated runtime-action-path stand→sit→stand cycle, median verified arrival times were **1.56 s for sitting** and **1.05 s for standing**. With the 1 s walking-policy handoff, they were **1.54 s** and **1.09 s**. These times include the required 0.5 s of continuous endpoint stability.

**Gentleness finding.** In the calibrated runtime-action-path cycle, peak sampled descent speed was approximately **0.542 m/s**, and rise speed **0.337 m/s**. The current training code's thresholds are 0.05 m/s down and 0.08 m/s up, implemented as reward penalties rather than enforced speed limits. The bundled policy exceeds both thresholds despite passing the endpoint test. Sampled peak motor torque reached approximately **0.978 Nm** during ascent. This is simulated actuator force, not a measured electrical or thermal overload. Height-derived speed and pitch-rate diagnostics use 50 Hz finite differences; they do not capture substep peaks.

**Runtime source audit.** v0.3.6 uses 50 Hz inference, a 61D actor observation, action scale 1.0, and the expected joint mapping and posture flags. Its HOME differs from training by small rounded offsets (notably zero knees versus ±0.0049 rad). It feeds the previous raw action into observations, then applies EMA with old-value weights **0.35 for legs / 0.45 for head** before sending targets. The baseline's “runtime action path” reproduces this HOME/action/history math, not its full sensing pipeline.

The runtime ends the stand phase after **1 s** and switches to its walking policy. The handoff experiment uses the bundled `xgoduck_walk.onnx`, resets policy action history on switching, and starts standing trials on walking idle. It also succeeds under these nominal conditions, so the timeout alone is **not established as the hardware failure's cause**. Its 0.2 s action-preparation hold, full MCU safety/recovery logic, and sensor fusion are not replayed.

Runtime source references, pinned to the inspected release:

- [Controller: policy selection, 50 Hz control, and stand timeout](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/blob/30925cd1f8e5e78c5bbbf97efb89cf2f61182aee/python/controller.py)
- [Policy: raw action history and EMA](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/blob/30925cd1f8e5e78c5bbbf97efb89cf2f61182aee/python/policy.py)
- [Observation layout, HOME, and IMU filtering constants](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/blob/30925cd1f8e5e78c5bbbf97efb89cf2f61182aee/python/rl_core.py)

**Artifacts.** [Machine-readable summary](reports/sitstand_1120_summary.json) includes model provenance, settings, limitations, and all 36 segment summaries. [Comparison plot](reports/sitstand_1120_baseline.png) shows the nominal height, pitch, and sampled actuator torque. Local raw per-step/per-joint traces are in `logs/evaluation/sitstand_1120_baseline/*.npz` and `logs/evaluation/sitstand_1120_handoff/*.npz` (ignored by Git). Copies of the two release ONNX files are retained under `logs/evaluation/sitstand_1120_baseline/source/` (also ignored).

Reproduce from the repository root, using the pinned release models:

```bash
git clone --depth 1 --branch v0.3.6 https://github.com/LuwuDynamics/xgoduck_runtime_arduino.git /tmp/xgoduck-runtime-v036
.venv/bin/python scripts/evaluate_sitstand.py --onnx /tmp/xgoduck-runtime-v036/python/xgoduck_sitstand.onnx --num-envs 32 --out logs/evaluation/sitstand_1120_baseline
.venv/bin/python scripts/evaluate_sitstand.py --onnx /tmp/xgoduck-runtime-v036/python/xgoduck_sitstand.onnx --walking-onnx /tmp/xgoduck-runtime-v036/python/xgoduck_walk.onnx --filters runtime --num-envs 32 --out logs/evaluation/sitstand_1120_handoff
```

### 2b. Remaining diagnostic work before fine-tuning

- [x] Record the Arduino agent's read-only hardware report on 2026-11-26: installed ONNX hash matches the evaluated artifact; all 15 servos online; KP 5 / KD 10; runtime action scale/filter defaults; approximately 7.5 V at rest; shadow mode with torque off. This is user-supplied evidence, not a direct connection from this workspace.
- [x] Resolve runtime version ambiguity: installed build commit `3f9db11c376030d234c5b1299862211e87b590f1` changes knee/ankle HOME relative to the earlier tag commit. Test the installed HOME offline at 7.5 V alongside a paired tag-HOME reference.
- [ ] Validate firmware D behavior and the HLS1910 identification conditions. KP 5 matches simulation, but the current BAM voltage controller has no explicit mapping for firmware KD 10; its `kd_scale` scales electrical back-EMF and is not the servo D register. Do not change hardware gains based on the register value alone.
- [ ] Verify loaded voltage/sag, calibration accuracy, live resolved HOME, and runtime timing under the actual transition. Rest voltage and a cumulative missed-loop count do not establish dynamic behavior.
- [ ] Compare hardware target versus measured encoder trajectories, pitch/rate, and voltage/load through descent and ascent. Determine whether joint tracking fails before or after backward tipping.
- [ ] Replay runtime IMU/velocity filtering against simulation or recorded sensor data. The nominal evaluation's ideal gravity and training observation delays do not reproduce the full runtime sensor pipeline.
- [ ] Sweep plausible rearward trunk CoM and pitch inertia around the provisional calibration to test whether the unmeasured rear mass distribution explains tipping. Keep this diagnostic sweep separate from the nominal production model.
- [ ] Use measured failures and sensitivity tests to constrain model changes, with speed/impact metrics as well as endpoint success. Under the updated recovery plan, continue identification alongside curriculum development rather than requiring an exact failure reproduction first. PPO requires a trainable actor: obtain a matching `.pt` or reconstruct the ONNX actor with verified parity, deliberate critic initialization and fresh optimizer state (stage 4); the exported ONNX is not itself a resumable PPO checkpoint.

The calibrated mass change alone **did not reproduce the hardware failure**. Do not conclude that mass/CoM calibration is physically complete or that reward tuning is already sufficient. Revisit stage 3 targets using these diagnostics rather than assuming the inherited target necessarily makes the learned policy fall.

#### Hardware evidence and HOME comparison — 2026-11-26

The installed ONNX SHA-256 is the same as our tested v0.3.6 artifact. However,
the installed runtime's source commit is newer than the previously inspected
version tag. Its `DEFAULT_DEG`, inherited by SitStand's `HOME_DEG`, differs:

| Joint | Previously simulated tag | Installed build |
|---|---:|---:|
| Left knee | 0° | −2° |
| Right knee | 0° | +2° |
| Left ankle | +22° | +20° |
| Right ankle | −22° | −20° |

This reference affects both relative joint observations and absolute servo
targets; confirming the ONNX hash does not confirm identical closed-loop
behavior. [Pinned source comparison](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/compare/30925cd1f8e5e78c5bbbf97efb89cf2f61182aee...3f9db11c376030d234c5b1299862211e87b590f1).

Added evaluator options `--runtime-home-deg` (14 values in policy order) and
`--voltage-v`. At 7.5 V, calibrated mass, runtime action smoothing, and the 1 s
walking-policy handoff, both the tag HOME and installed HOME passed all 16
standing-start and 16 seated-start cycles: **128 transitions total, no backward
falls** across the two conditions. Worst backward pitch increased from 4.40°
to 6.00° with installed HOME. This is a verified mismatch, **not an established
cause of the physical fall**. Ideal gravity and training observation delays
remain in these tests; actual firmware D response and IMU correction are not
replayed.

The read-only IMU snapshot was taken with the robot tilted, so it cannot verify
upright alignment. Raw acceleration magnitude was approximately 8.72 m/s²;
after additive correction it was 10.78 m/s². The stored +2.174 m/s² X correction
is substantial, but that alone cannot distinguish a real sensor bias from a
tilted calibration reference. The inspected calibration code estimates an
additive offset to make the calibration pose read `[0, 0, -9.8]`; it does not
estimate a general mounting rotation. Preserve the calibration file and collect
stationary measurements with the torso independently verified upright and at
additional supported orientations before deciding whether to recalibrate.

The existing 4 Hz status logger is insufficient to establish the ordering of
tracking error, voltage sag, and tipping during a roughly 1 s transition.
Prepare timestamped feedback logging at 50–100 Hz without overloading control,
preferably at the receive callback. Preserve unique MCU timestamps and report
command/IMU age and missed-loop increments over a known interval. Hardware
motion, gain changes, and recalibration remain separate actions; none were
performed here.

[Hardware evidence and paired simulation summary](reports/sitstand_hardware_check_1126.json).
Raw local traces are in `logs/evaluation/sitstand_1126_tag_home_75v/` and
`logs/evaluation/sitstand_1126_installed_home_75v/`.

#### Direct back-down plate recording — 2026-11-26

Read `/api/version` and `/api/status` directly at the user-provided LAN endpoint.
Captured 100 snapshots at 20 Hz over approximately 5 s, with 100 distinct MCU
sequence numbers. Every snapshot remained in `off` mode with torque disabled;
inference count did not increase, calibration remained identical, and joint
angles did not vary. All requests were GETs. The app's background command count
continued increasing; no control or configuration endpoint was called.

The user described the pose as back-down on a horizontal calibration plate.
The filtered gravity mean was approximately `[-0.9986, 0.0209, 0.0484]`, which is
qualitatively consistent with back-down. No independent torso angle was supplied.

| Stationary pose | Raw acceleration magnitude | Corrected magnitude |
|---|---:|---:|
| Earlier standing hold (user-provided) | 9.709 m/s² | 9.776 m/s² |
| Back-down plate (direct capture) | 10.942 m/s² | 8.754 m/s² |

A pure mounting rotation preserves vector magnitude; it cannot explain the
orientation-dependent norm change. The current additive correction does not
produce a consistent approximately 1 g reading across these stationary poses.
This supports further bias/scale/mounting investigation, not an immediate
calibration change or a unique diagnosis. It does not prove that the torso in
the earlier standing capture was physically tilted 13°.

Acceleration was stable; one gyro-X sample reached approximately 8.02°/s after
correction, so retain the raw data rather than treating every gyro sample as a
perfectly motionless reference. Rest voltage was 7.9–8.0 V, higher than in the
earlier hold recording. Torqueless joint targets are retained values, not
evidence of active position tracking on the plate.

[Direct capture summary](reports/sitstand_plate_capture_1126.json). Full local
snapshots are retained under the raw-log directory recorded in that summary.
Next: establish independent torso orientation and collect additional known
stationary orientations to separate sensor offset/scale from mounting rotation.
Do not apply the standing calibration routine in this lying pose.

### First MuJoCo build and head-CoM sweep — 2026-11-28

- [x] Export and reload-compile the nominal scene plus 24 head-CoM variants.
- [x] Preserve measured mass totals: 870 g total, 275 g head/neck, provisional 307 g trunk.
- [x] Record the installed build's HOME and add an independent runtime-HOME task.
- [x] Validate physical invariants and run a two-world GPU task smoke check.
- [x] Evaluate the unchanged runtime policy with paired resets across the CoM grid.
- [ ] Identify observation/actuator/trunk-inertia effects sufficiently to explain or bound the hardware failure.

`get_sitstand_variant_spec()` applies an explicit inertial-position offset after
the existing mass calibration. The shifted body is `jaw_soft` (183.746 g under
the proportional calibration); other head/neck bodies remain separate.
Offsets are defined in torso axes at head joints 0.3491, 0.3491, 0, 0 rad:
X forward, Y left, Z up. The 5×5 X/Z grid spans ±10 mm, equivalent to ±6.682 mm
of combined head/neck CoM shift. Intrinsic inertia about the shifted CoM stays
fixed; this is a sensitivity experiment, not an identified internal mass model.

The builder exports XML with an installed-HOME keyframe and 1 mm sole clearance.
These XML files retain companion position PD for inspection. The GPU sweep
uses the actual mjlab/BAM/backlash task, not the XML's companion controller.
The separate `Mjlab-SitStand-Flat-XgoDuck-RuntimeHome` task sets the installed
HOME reference and its approximately 139.447 mm standing root height. Existing
task registrations retain their previous HOME. Actor/critic/action sizes stay
61/74/14, but a changed HOME alters checkpoint input/output meaning. The new
training task does not yet implement runtime action EMA or walking handoff.

The paired sweep used 8 seeded reset perturbations per variant, both standing
and seated starts, 2 s initial holds, and two 6 s transition segments per
rollout: **400 rollouts, 800/800 successful endpoint transitions, zero falls**.
Settings: 7.5 V nominal, 0.1 sag gain, 15 ms actuator delay, 0.5 foot friction,
runtime action EMA (legs 0.35/head 0.45), installed HOME, and a walking-policy
handoff after 1 s of stand. Every variant had exactly matched initial joint
and orientation perturbations. The model still uses ideal projected gravity
with observation delays, not firmware sensor fusion.

Across transitions the worst backward pitch was 9.52°, peak actuator torque
0.944 Nm, descent speed 0.560 m/s, and ascent speed 0.335 m/s. Endpoint success
does not establish gentle motion or verified servo load margins. All variants
passed, so none is selected as the robot's true CoM; zero remains the baseline.

The four stationary orientations support a candidate accelerometer additive
correction of approximately `[1.11669, 0.11237, -0.32665]` m/s², fitted to a
9.80860 m/s² sphere. A separate forward-tilt capture gives 9.83277 m/s² with
that candidate (about 0.25% above the fitted radius). It remains unapplied.
These measurements constrain bias but do not independently identify mounting
rotation or scale; this build does not claim a calibrated firmware IMU model.

Reproduction commands are in [README.md](README.md#calibrated-sitstand-model).
See [build and sweep report](reports/sitstand_model_build_1128.json) and
[kinematic preview](reports/sitstand_model_preview_1128.png). Generated models
are local in `model_variants/xgoduck_sitstand_1128/`; full sweep traces are in
`logs/evaluation/sitstand_com_1128/`. No training or hardware changes occurred.

## 3. Establish valid seated and fallen-pose starting states

### Physical failure captured — 2026-11-30

Historical diagnostic status (before the updated recovery-training decision above): training remained paused. A user-authorized sit-then-stand test on runtime
0.3.6 captured 391 unique MCU snapshots at approximately 37 Hz through the
status API. The user confirms the robot was untouched until tipping/catch.
Sit settled enough to initiate stand in this attempt. Stand failed, and the
recorder sent torque-off when filtered tilt reached 45°. The capture ended
with `mode: off`, `enabled: false`. No gains, calibration, filters, or policy
files were changed, and no repeat motion was commanded.

Relative to the stand request, the first observed stand-policy phase was at
0.238 s, walking handoff at 1.254 s, and protective abort at 1.491 s. These
are HTTP response-time observations, not native event timestamps. At the end
of the stand phase the measured knees remained around +72.8°/−72.4°, with
targets around +76.9°/−76.7°. The simulator extends both knee targets and
measured positions toward standing within roughly 0.5 s. Thus target-flow
divergence predates the walking handoff; this is not established as a simple
failure to track an otherwise identical rising trajectory. Walking took over
while the hardware was still folded, followed by large target changes and
tipping. This timing does not establish the unique root cause.

The existing IMU correction remained loaded. Hardware bus voltage was about
7.3 V initially and 7.1 V during stand, while the comparison simulation used
7.5 V nominal. Exact policy input tensors, raw 14-action outputs, inference
input-frame IDs, and installed policy hashes were not available through the
captured status API. SSH authentication was unavailable, so native logging
could not be enabled. Data after torque-off/catch must not be fitted as
powered actuator dynamics.

Next: verify the installed policy hash and capture exact 61-element actor
inputs, raw 14-action outputs, previous-action history, command flags, and
input MCU frame IDs at native inference rate. Check offline ONNX parity,
then reproduce the measured seated joint state and orientation uncertainty
in simulation. Replay sent targets through BAM to assess actuator/load
response after resolving input/state differences. Validate any parameter fit
against another attempt; do not change inertia merely to manufacture a fall.

Evidence: [failure report](reports/sitstand_hardware_failure_1130.json) and
[hardware/simulation comparison](reports/sitstand_hardware_failure_1130.png).
Raw local data is in `logs/hardware/sitstand_1130_attempt1/`. The recorder
`scripts/capture_sitstand_hardware.py` defaults to read-only capture; its
`--execute` flag explicitly enables the guarded one-cycle test.

**SSH follow-up, 2026-11-30:** authenticated access now works. Installed
SitStand and walking files match the simulator copies, respectively SHA-256
`0edc351836a1c7e78728bac37d69f1108d0ee14277f5f85da6fe7ade988f949d`
and `1fc079512fe3fe23e274e7a9d8c9ad007e88439f0385ecf20c9596e57886249f`.
The actual controller, policy adapter, observation builder, and wire source
were copied and hash-pinned for a logging-only overlay. It captures exact
actor61/raw14 tensors, filtered actions, feedback IDs/timestamps, and commands.
Five collector tests, seven existing mocked controller tests, command-byte
equivalence, and exact float32 ONNX parity passed offline. Python 3.13 compile
and an isolated collector smoke test passed on the board.

The candidate, diff, hash manifest, and original controller backup are staged
at `/home/arduino/native-policy-trace-1130/`. The running app was not modified
or restarted, no motion commands were sent, and torque remained off. Next is
controlled activation through an app restart, then torque-off logging/timing
validation before operator repositioning/readiness and another physical trial.
See the [preparation report](reports/sitstand_native_logging_1130.json) and
[logging instructions](scripts/runtime_native_diagnostics/README.md).

**Activation follow-up, 2026-11-30:** the user approved installation and app
restart. Only the Python container was restarted; firmware, policy files,
calibration, and observation/action settings remained unchanged. The app
resumed shadow inference with torque disabled. An initial trace reported two
events lost on brief producer-lock contention; it was preserved and rejected
for complete parity. The collector now retains events through a short RAM-only
enqueue critical section. Six collector tests and seven existing mocked
controller tests passed, along with exact offline command/ONNX parity.

The corrected eight-second native trace contains 801 feedback events, 385
inferences, and 385 DISARM submissions with zero recorder losses. Every native
feedback sample had torque disabled. Exact observation reconstruction, raw
previous-action history, action filtering, and target conversion passed. The
recorded inputs reproduce the installed GetUp ONNX outputs within 3.58e-7.
GetUp was selected because the robot remained in its tripped pose; this is not
yet a native SitStand motion test.

Feedback remained near 100 Hz. Inference counter rates measured approximately
48.85 Hz before, 47.98 Hz during, and 49.44 Hz after recording. This is one short
comparison; timing overhead is not assumed zero. No motor-enabling or motion
action requests were sent. Native recording is now inactive and the app remains
in shadow mode with torque off. Next is operator repositioning/readiness, then
a separate authorized SitStand trial with native logging and timing monitoring.
See [activation report](reports/sitstand_native_activation_1130.json).

**First powered native-capture attempt, 2026-11-30:** the operator placed the
robot in default standing HOLD and confirms it was untouched. A sit/stand
sequence was sent, but the robot stayed standing: this is not a successful
seated-to-standing test. Native SitStand input used the correct `[1,0,0]` sit
command and its recorded outputs matched offline ONNX within 8.95e-8. The
captured 189 sit-policy inferences commanded near-standing knee angles.
Voltage was 6.9 V, lower than the earlier 7.3 V baseline.

The native recorder was armed too early. Its 30-second window covered the
baseline and most of sit but expired before stand; no native stand tensor was
captured. The HTTP stand phase therefore starts from standing, not seated.
Native expiry/serialization occurred during the physical sequence, coinciding
with much worse control timing (112 missed loops in the approximately 5 s
stand window). Do not fit dynamics or compare ascent success from this attempt.

The capture coordinator now arms and starts the bounded child capture in one
uninterrupted process, checks native/HTTP frame coverage, and never retries
motion automatically. A read-only check captured all 115 HTTP frames with zero
drops. Four mocked control-flow tests cover no-sit withholding, fall disarm,
read-only behavior, and rejecting an unpowered initial state. The motion
recorder now guards its baseline and requires measured seated knees before
stand; if still standing, it restores HOLD rather than calling that an ascent.
The robot was returned to default HOLD with torque on; no further physical
cycle was sent. Next, investigate the captured sit-state/observation difference
offline before another physical attempt. See the
[attempt and coverage report](reports/sitstand_native_attempt2_1130.json).

**Operator follow-up and scope, 2026-11-30:** the user reports two failed sit
attempts followed by a successful third attempt and suspects low battery,
mentioning a later approximately 6.4 V condition. Our captured no-sit attempt
read 6.9 V on the servo bus; the earlier failed-ascent attempt started near
7.3 V. These are different conditions, not a controlled voltage comparison.
Low voltage is a plausible contributor, not an established sole cause.

Per the user's instruction, **do not apply mechanical or geometry changes to
fix sit**. Keep the existing sit behavior/target as the baseline and defer the
seated-pose sweep below. Prioritize the failed stand. Before another powered
comparison, charge with the normal charger and record bus voltage under load
alongside native policy/feedback data. Only request stand after a genuine,
settled sit. Preserve voltage context when reproducing the starting state in
simulation; do not fit mass/inertia to the incomplete low-voltage no-sit trial.

**Complete native failed ascent, 2026-11-30:** the user requested a stand-only
test starting already seated at approximately 6.6 V and confirms the robot was
untouched until tipping/catch. The coordinator armed immediately before the
guarded three-second seated baseline and sent exactly one stand request, no
sit request. Bus voltage ranged from 6.5 to 6.6 V. The runtime reported normal
battery-protection state; protections were not disabled or changed.

The capture has 796 native feedback events, 281 inference events including
49 stand-policy frames, and zero recorder drops. Every one of the 211 HTTP
frames is covered by native feedback. Exact observation, previous-action,
filter, and target checks passed; offline ONNX maximum error was 2.39e-7.
During stand, the actual command was `[0,0,0]` but knees remained near
+72.4°/−73.2° with targets near +77.0°/−75.7°. Walking took over 1.006 s
after the first native stand inference; the guard's first DISARM submission
was at 1.298 s. The capture ended with mode off and torque disabled. Exclude
the passive collapse/catch after disarm from powered-dynamics fitting.

The measured seated joints were broadly close to the prior simulated seated
state (knee differences about 4°), but hardware filtered IMU pitch was about
−11.5° versus approximately −0.9° ideal simulated pitch. Frame/alignment and
physical orientation are not independently identified, so this does not justify
applying an IMU offset. A further confirmed mismatch is that installed runtime
preserves raw previous actions and EMA state on sit-to-stand; the simulation
cycle wrapper resets them at command segments with walking handoff enabled.
The later manual viewport and repeated V26 tests preserve this history correctly; the older cycle wrapper remains a distinct baseline. Continue comparing state/observations before fitting mass/inertia.
Single-input ONNX counterfactuals still propose folded knees after zeroing
history, so history reset alone is not established as the cause.

The recorder now supports `--execute --stand-only` with measured-seat,
settling, health, and battery-protection checks. Seven mocked control-flow
checks validate the execution paths. No mechanics, gains, calibration, policy
files, or runtime filter/history behavior were modified. This single low-voltage
trial does not establish low battery as the sole failure cause. Evidence:
[native failure report](reports/native_failed_stand_66v_1130.json) and
[timeline](reports/native_failed_stand_66v_1130.png). Raw data remains local in
`logs/hardware/native_stand_only_66v_1130/`.

The task currently retains Microduck's seated joint targets while retargeting trunk heights. Validate these against the calibrated XgoDuck model rather than assuming the inherited pose transfers.

Sweep nearby hip pitch, knee, ankle, and modest head/neck configurations using HLS1910 dynamics. Evaluate settled tilt and pitch rate, supporting contacts, actuator effort, and ability to initiate standing. Other body contacts may legitimately support sitting; do not require CoM over the feet throughout the entire motion.

A prior kinematic check found modeled CoM about 13 mm behind the rear-most foot mesh at the inherited seated target. This is a diagnostic clue, not proof of instability: it did not evaluate dynamic settling or the full active support polygon.

Investigate weight transfer before deep folding on descent and before leg extension on ascent. Do not prescribe a fixed lean direction or magnitude without checking the calibrated model.

After selecting a pose, remeasure settled seated height and update pose rewards, composite rewards, reset targets, and command height targets consistently.

### Charged hardware capture and measured-input replay — 2026-12-01

The user charged the battery and confirmed the robot was upright, clear of support and untouched until tipping/catch. One guarded full cycle was recorded: **sit completed normally; stand failed**. Installed SitStand and Walk hashes match the prior baseline. Native coverage has 1,320 feedback events, 458 inferences (47 Stand) and 634 commands, zero recorder drops, and all 357 HTTP snapshots covered. All 458 inference input/history/EMA/target checks passed; ONNX maximum absolute error was 2.38e-7.

During Stand, servo voltage readings were **7.7–7.9 V**, knees remained approximately **+72.5°/−73.9°**, and board targets remained **+76.5°/−76.3°**. Native walking handoff was 1.038 s and first DISARM submission 1.351 s after first Stand inference. The robot ended mode off, torque disabled. The failure therefore persists at charged voltage; low battery is not a sufficient explanation. Timing remains a confound: the HTTP window reported 25 missed control loops, despite zero native recorder drops. Do not fit post-DISARM collapse/catch or assume the logger has no timing impact.

Applied data to the simulator through a separate, auditable profile and replay:

- `robot/xgoduck/sitstand_hardware_fullcharge_1201.json` records measured seated joints, supply range, actor history, source hash and explicit unidentified properties.
- `robot/hardware_replay.py` applies measured loaded supply without counting voltage sag twice and seeds recorded joint positions. Mass, CoM, inertia, contact/friction/backlash and BAM motor constants remain unchanged.
- `scripts/replay_native_mechanics.py` feeds actual board-reported targets through the BAM physics, comparing measured supply against a 6.6 V reference, and level-body versus filtered-gravity-as-body initial-orientation hypotheses. No actor inference or action EMA is added to targets that are already filtered. It preserves the assumed 15 ms model delay, samples targets/supply at 50 Hz and excludes post-DISARM samples.

Full-cycle replay had roughly 2.37–2.46° aggregate encoder RMSE before handoff, but the simulated body tipped during descent, unlike the operator-confirmed normal hardware sit. Stand-only replay likewise does not validate the body motion. **This is measured-input application, not an identified mechanical fit or a closed-loop failure-reproducing policy model.** Do not promote it into the training model merely because recorded folded targets prevent ascent. IMU attitude/torso alignment and actual contact/body motion need independent constraints; joint tracking alone does not identify inertia or actuator strength.

Evidence: [capture report](reports/fullcharge_sitstand_1201.json), [mechanical replay report](reports/fullcharge_mechanical_replay_1201.json), [full-cycle comparison](reports/fullcharge_mechanical_replay_1201.png), [stand-only comparison](reports/fullcharge_mechanical_stand_replay_1201.png). Raw data is local under `logs/hardware/native_fullcharge_sitstand_1201/`; simulation traces are in `logs/evaluation/mechanical_replay_1201/` and `logs/evaluation/mechanical_stand_replay_1201/`. No recovery training, hardware calibration/gain/mechanical change, or additional motion was performed.

### Fallen-pose curriculum — planned, not implemented

1. Preserve easy episodes: default standing, seated hold, normal descent/ascent, then moderately tipped seated poses.
2. Add settled left-side and right-side poses, then back-down and face-down poses. Keep distinct pose-family labels and evaluation sets.
3. Expand to plausible folded/asymmetric legs and varied neck pitch/yaw/roll, including combinations. Sample within mechanical limits; do not interpret “twisted neck” as self-intersection or joint-limit violation.
4. Generate reset states through short physical settling rollouts rather than placing intersecting meshes below the floor. Validate contacts, finite state, penetration tolerance, root height, and joint limits; record the settling actuation convention. Initialize policy/filter/action-history state consistently after settling.

Current user-approved starting states are seated and already fallen, without resetting an episode simply because the robot falls. Start with 50% seated / 25% belly-down / 25% back-down. Fallen-start episodes request Stand throughout; seated-start episodes first request Stand, then exercise ordinary Sit/Stand command changes. This supersedes the earlier staged 80/20 mixture proposal. The exact fractions remain experiment settings, not validated optima.

Audit inherited termination conditions before training. A low torso, large tilt, or normal body-floor contact must not immediately terminate an intended fallen reset. Retain joint limits and invalid-state checks, and terminate timed-out or physically unacceptable recovery attempts. Treat legitimate body contacts during recovery separately from excessive impact or exploiting joint hard stops.

**Completion gate:** each reset family settles into valid, reachable configurations; fallen states survive initialization; nominal SitStand behavior remains evaluable; no pose requires impossible actuator strength or artificial support.

## 4. Fine-tune one SitStand policy with recovery capability

### Offline checkpoint compatibility comparison — 2026-11-23

**Scope:** public upstream Microduck SitStand `model_2250.pt` from bundle
`microduck_sitstand/vfhxgrum_2250`, compared with the current registered
`Mjlab-SitStand-Flat-XgoDuck` task. This is not LuwuDynamics' missing XgoDuck
`model_1250.pt`. This historical compatibility comparison performed network inference and environment construction/reset
only, with no physics stepping, training, or robot access.

**Result: both actor and critic are tensor-compatible and load strictly.**
The actor's outputs match the bundle's verified reference ONNX over 258 test
inputs (256 deterministic synthetic observations and two current XgoDuck reset
observations), with maximum absolute error **2.98e-7**. All normalizer buffers
and learned exploration standard deviations load without key/shape migration.
This verifies loading/inference compatibility, not policy performance or critic
accuracy on XgoDuck.

| Item | Public Microduck checkpoint | Current XgoDuck task | Assessment |
|---|---|---|---|
| Actor | 61 → 512 → 256 → 128 → 14 | Same | Strict loading passes |
| Critic | 74 → 512 → 256 → 128 → 1 | Same | Strict loading passes |
| Activation | ELU | ELU | Matches |
| Input normalization | Separate actor/critic mean, variance, std, count | Same buffers | All buffers load |
| Exploration | Gaussian, 14 learned std parameters | Same parameter layout | Loads |
| Actor observation slots | Angular velocity, projected gravity, joint position, joint velocity, previous action, twist, head command, body padding | Same ordered slots | Dimensions/order match |
| Critic observation slots | Base linear velocity plus actor-like features and foot air/contact/force features | Same ordered slots | Dimensions/order match; physical distributions differ |
| Joint/action order | 5 left leg, 4 head/neck, 5 right leg | Same resolved action and observation selections | Matches, excluding mouth |
| Action convention | Radian offsets from HOME, scale 1.0 | Same convention | HOME itself differs |
| Posture command | 0 = stand, 1 = sit; 2 s reward-target ramp | Same | Encoding matches |
| Policy rate | 50 Hz | 50 Hz | Matches |
| Joint feedback | Plain joint-relative position/velocity | Encoder-through-backlash position/velocity | Adaptation needed for ±1.5° gear play |
| Servo physics | XL330 BAM, firmware gain 200 | HLS1910 identification (`sts3215`), firmware gain 5 | Different hardware models; gain values are not directly comparable stiffness ratios |
| Training voltage/delay | 6.5–8.2 V; 15–30 ms actuator delay | 7.4–8.0 V; 0–30 ms delay | Different training distributions |
| Reward height targets | Stand 0.115 m; sit 0.060 m | Stand 0.139158 m; sit 0.085868 m | Different task/value targets |
| Optimizer | Adam state is present | Adam supported | Reset state for cross-robot warm start |
| Saved progress | Iteration 2250; curriculum counter 54048 | New XgoDuck adaptation run | Restart deliberately |

The critic order was reconstructed from the exact pinned SitStand source and
the same pinned mjlab 1.3.0 base factory; the bundle's W&B YAML alphabetizes
mapping keys and must not be treated as observation order. The actor order was
also verified against the reference ONNX metadata. The checker resolves target
term dimensions, action selections, and observation joint selections from the
actual environment.

Important HOME differences (radians; only materially different joints shown):

| Joint | Microduck HOME | XgoDuck HOME | XgoDuck minus Microduck |
|---|---:|---:|---:|
| Left hip pitch | −0.457900 | −0.383972 | +4.236° |
| Right hip pitch | +0.457900 | +0.383972 | −4.236° |
| Left ankle | +0.453000 | +0.383972 | −3.955° |
| Right ankle | −0.453000 | −0.383972 | +3.955° |

Since HOME affects both relative joint observations and absolute action targets,
loading unchanged weights into XgoDuck reinterprets the pose reference. That can
be an intentional adaptation starting point, but it does not preserve the
source policy's absolute target trajectory. If exact absolute-target parity is
desired for a comparison adapter, use `q_rel_source = q_rel_target + HOME_target
− HOME_source` and `action_target = action_source + HOME_source − HOME_target`
at scale 1.0; preserve previous *source* action in the source policy's history.

**Safe warm-start procedure for option 3:** load this matched actor/critic pair
and their normalizers; create a fresh optimizer; explicitly reset iteration and
curriculum progress; evaluate on XgoDuck before updating weights; refit/validate
the critic for XgoDuck returns before substantial actor updates. The public
critic is usable as an initialization, not assumed correct for another robot or
for a separately recovered XgoDuck actor. Do not mix its optimizer state into a
different actor. In the installed runner, the saved environment counter is
restored separately from the iteration-loading flag, so a custom warm-start
must reset that counter explicitly as well.

Files and reproducibility:

- [Compatibility report](reports/sitstand_checkpoint_compatibility.json): strict
  load, numerical parity, observation layouts, HOME values, source/target
  configurations, hashes, package versions, and limitations.
- `scripts/check_sitstand_checkpoint_compatibility.py`: reproducible checker;
  uses `torch.load(weights_only=True)` and `yaml.safe_load`.
- Local bundle: `logs/checkpoint_compatibility/microduck_sitstand_vfhxgrum_2250/`.
  Includes the downloaded full `model_2250.pt`, reference ONNX, resolved training
  YAML, source snapshots, and provenance. Model files remain ignored by Git.
- Public [bundle repository](https://huggingface.co/pollen-robotics/microduck-training),
  Hub revision `64d28ce092253c509b51031ec7ccb53790a00d0d`, training code commit
  `77ffadf439d6c91128fb6da2be7da6a3a46e326e`.
- Verified checkpoint SHA-256:
  `94a9519a9192c27b363d7dac6aa95f7b707d298e337a06e0bac9d4bf68a65d28`.

```bash
.venv/bin/python scripts/check_sitstand_checkpoint_compatibility.py --bundle-dir logs/checkpoint_compatibility/microduck_sitstand_vfhxgrum_2250
```

### Latest public XgoDuck checkpoint check — 2026-11-30

Checked [LuwuDynamics/xgoduck_rl](https://github.com/LuwuDynamics/xgoduck_rl), the source repository configured as this checkout's `upstream`, using the GitHub API and README:

| Checked source | Result |
|---|---|
| Default branch | `main`, commit `a4c78aacd5eaa724cf246fe12d24bfe1e837fa50` (2026-11-09 UTC) |
| Recursive current source tree | No `.pt` / `.pth` checkpoint or checkpoint download bundle found; tree response was not truncated |
| Published branches | `main` only |
| Tags | None |
| GitHub releases/assets | None |
| README | Explicitly excludes training checkpoints/logs from the source release; `logs/rsl_rl/.../model_*.pt` examples describe locally produced files |

Pinned [README/source](https://github.com/LuwuDynamics/xgoduck_rl/tree/a4c78aacd5eaa724cf246fe12d24bfe1e837fa50), [branches](https://github.com/LuwuDynamics/xgoduck_rl/branches), [tags](https://github.com/LuwuDynamics/xgoduck_rl/tags), and [releases](https://github.com/LuwuDynamics/xgoduck_rl/releases). This is a check of these public locations on this date, not proof that no author-held/private or separately hosted checkpoint exists. The runtime ONNX metadata's `model_1250.pt` filename is not a public checkpoint download. No new XgoDuck training checkpoint was downloaded or loaded.

### Runtime repository follow-up — 2026-11-30

Checked [LuwuDynamics/xgoduck_runtime_arduino](https://github.com/LuwuDynamics/xgoduck_runtime_arduino), default branch `master`, revision `c6457d288dd3a9b2869747665000f0164d61cc0c`. Latest release is [v0.3.9](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/releases/tag/v0.3.9), published 2026-11-26 UTC. Inspected all distinct current branch trees, release asset listings, and the latest `xgoduck_ai.zip` App Lab source package (408 entries, 42,237,839 bytes; official SHA-256 verified). No `.pt` / `.pth` / `.safetensors` training checkpoint was found in those trees or source ZIP, and no standalone training checkpoint is listed among releases. The large ARD/offline-installer internals were not inspected; this is not a claim about all archive internals or private checkpoints.

**A newer SitStand actor is public**, and must not be confused with the installed actor used for our failure trace and V26 tests:

| Actor | ONNX metadata training checkpoint | ONNX SHA-256 |
|---|---|---|
| Installed v0.3.6 / evaluated baseline | `model_1250.pt`, run dated 2026-10-29 | `0edc351836a1c7e78728bac37d69f1108d0ee14277f5f85da6fe7ade988f949d` |
| Latest v0.3.9 | `model_2999.pt`, run dated 2026-11-18 | `d0d98b675841be8d6eb0bf3b3155c61687390adb7f234f7f0bae063c771b5d59` |

The latest ONNX graph and learned MLP parameters differ; this is not merely a filename or metadata change. Its recorded HOME includes knees −2°/+2° and ankles +20°/−20°, consistent with the installed runtime HOME we measured. Packaged ONNX bytes match the current repository file. The `model_2999.pt` reference is a training-machine path inside ONNX metadata, not a downloadable trainable checkpoint. No critic/optimizer state was found. See [availability and ONNX comparison report](reports/runtime_checkpoint_availability_1130.json).

**User decision superseding the earlier proposed A/B test:** do **not** evaluate the newer ONNX. Use the installed v0.3.6 / `model_1250.pt`-derived actor as the fixed initializer. The latest export is provenance information only; it is not the selected warm start. No latest-actor rollout/performance evaluation has been performed.

### Selected initializer: the model_1250-derived XgoDuck SitStand actor

- [x] Reconstruct the installed v0.3.6 ONNX actor in a differentiable PyTorch module, including normalization and activation semantics. Preserve installed HOME, joint order, observation slots, action scale, and previous **raw** action semantics. Pin ONNX SHA-256 `0edc351836a1c7e78728bac37d69f1108d0ee14277f5f85da6fe7ade988f949d`.
- [x] Verify the reconstructed actor versus that original ONNX on saved native inference inputs, nominal simulated observations, and sampled fallen-pose observations. Record maximum error and tolerance; do not begin PPO updates until parity passes. Existing ONNX/native parity does not itself verify this new reconstruction.
- [x] Save a new trainable warm-start checkpoint with provenance: source ONNX hash, graph/module mapping, normalization, task configuration, and HOME. Label it **recovered actor from model_1250 export**, not the original `model_1250.pt`. Actor reconstruction does not recover the original critic, optimizer, exploration distribution, or training state.
- [x] Per the user's choice, initialize the **74-input critic from public Microduck `model_2250.pt`**, including its own normalizer, and create a **fresh Adam optimizer**. Verify strict loading, observation ordering, finite values/gradients and safe checkpoint reload. No donor actor or optimizer state is transferred.
- [ ] Validate/refit that borrowed critic against returns from the expanded XgoDuck task before substantial actor updates. Similar network shapes do not establish correct value estimates for another robot, actor or reward/task distribution.
- [x] Initialize a fresh exploration standard deviation of **0.2 rad per action** (an explicit initial choice, not recovered from ONNX). Preserve the recovered actor normalizer frozen; any later normalization adaptation requires an explicit behavioral-drift check. Save iteration/additional-iteration counters at zero; future training must also start environment/curriculum counters at zero.

### Completed actor recovery and borrowed-critic checkpoint — 2026-11-30

Artifact: `logs/warm_starts/sitstand1250_microduckcritic_1130/recovered_actor1250_microduckcritic2250.pt` (ignored by Git), SHA-256 `8ec51d094883d9999aa3df81d3f3942367fcb1fe3033b8f3d41c93f967818944`. The matching JSON provenance sits alongside it. The source Microduck checkpoint hash is `94a9519a9192c27b363d7dac6aa95f7b707d298e337a06e0bac9d4bf68a65d28`.

| Validation inputs | Count | Maximum absolute actor-output difference versus installed ONNX |
|---|---:|---:|
| Synthetic inputs including varied fallen gravity orientations | 1,024 | 1.19e-6 |
| Captured native failed-stand inference inputs | 281 | 2.38e-7 |
| Actual calibrated installed-HOME simulator reset observations | 2 | 9.69e-8 |

All 1,307 inputs passed `rtol=1e-4`, `atol=1e-5`. Strict actor/critic checkpoint reload, nonzero finite MLP gradients, frozen actor-normalization behavior, unchanged donor critic tensors and empty optimizer state passed. No optimizer update, physics rollout, newer-ONNX evaluation or hardware action was performed. Critic fit for the expanded task is **not validated**. See [recovery report](reports/sitstand_actor_recovery_1130.json).

Reproduce into a new output directory (existing checkpoint files are not overwritten):

```bash
PYTHONPATH=scripts .venv/bin/python scripts/recover_sitstand_actor.py \
  --out logs/warm_starts/sitstand1250_microduckcritic_recheck
```

**Loading requirement:** use `mjlab_microduck.actor_recovery.load_recovered_warm_start(algorithm, checkpoint_path)` on a freshly constructed PPO algorithm. It uses weights-only loading, strict actor/critic loading, a fresh optimizer state, and explicitly restores frozen actor normalization. Standard runner resume is not the selected loading path. The ONNX stores the normalization mean and effective divisor, but not original sample counts or exploration statistics: reconstructed `_std = divisor - eps`, `_var = _std²`, count zero, with updates disabled. The normalizer's freeze flag is not a state-dict tensor, so omitting this loader would silently discard that protection.

### Additional training budget and requested comparison

Interpret “1700-ish steps” as **additional PPO training iterations**, since `model_1250.pt` and `model_2999.pt` use iteration labels, not individual physics timesteps. The initial target is **1,749 additional PPO iterations** (1250 → 2999 in source-relative labeling), with intermediate evaluation every 100–250 iterations. One iteration contains many parallel-environment rollout steps and optimizer minibatch updates; report actual environment transitions and wall time too.

For an actor-only warm start, the new adaptation run begins at iteration/curriculum zero. Record `source_iteration=1250` and `additional_iterations` separately; do not set the new curriculum counter to 1250 or label recovered weights as an original checkpoint. Save intermediate checkpoints and stop to diagnose nonfinite updates or major ordinary-SitStand regression instead of running out the budget blindly.

The requested endpoint comparison is our fine-tuned model versus the **actual trainable `model_2999.pt`**, if it becomes available. That comparison is currently blocked by the missing original checkpoint. Do not silently substitute evaluation of the newer ONNX, which the user declined. Meanwhile compare our checkpoints against the unchanged **1250-derived baseline** on paired ordinary SitStand and held-out recovery pose families. Report that the 2999 comparison is pending, not completed. Similar iteration labels alone do not establish matched training conditions, especially with the expanded recovery curriculum, borrowed critic and fresh optimizer.

### Logging and private checkpoint storage — configured 2026-12-01

All 14 registered XGO task variants now use `logger="wandb"` through shared
`tasks/xgoduck_rl_cfg.py` defaults. Model saves go to private HF repo
`arriettyc/microduck` through `hf_model_repo`; the W&B-specific
`upload_model` stays false so model binaries are not sent to both services.
The normal save interval remains 250 iterations, plus final save. Each HF
checkpoint includes the full actor/critic/optimizer `.pt`, fresh valid matching
ONNX when export succeeds, configs, and a checksum/normalization manifest under
`runs/<experiment>/<run_directory>/`.

Authenticated HF access, private visibility and write permission were verified
on 2026-12-01. Configuration, CLI and syntax checks passed. No remote checkpoint
upload or training run was performed during setup.
Failures retain snapshots locally and retry on the next save; the explicit
retry command and authentication instructions are documented in the README.
Private `my_notes.md` and raw hardware logs are excluded from the upload set.

### One-GPU training experiment

Use an isolated experiment configuration derived from the existing calibrated, installed-HOME **SitStand** task. The resulting **single actor** serves Sit, Stand, and fallen recovery. A separate training configuration/run name is allowed for reproducibility; a separate deployed GetUp network is not the selected approach.

| Setting | Initial experiment |
|---|---|
| Policy interface | Existing actor 61 → 14; retain critic 74 inputs initially, verify actual configured layouts |
| Terrain | Flat initially |
| Servo voltage | Startup 7.4–8.0 V, modeled sag floor 6.0 V; explicit low-voltage evaluation is configured separately |
| GPU/job count | One PPO training job / one shared actor, with many parallel simulation environments |
| Capacity check | 64 environments for integration smoke, then 4,096 for the first training run. Existing 4,096-environment profiling peaked at approximately 16.2 GiB on the 48 GiB GPU; recheck with fallen contacts and video enabled. |
| Episode mixture | 50% seated / 25% belly-down / 25% back-down; no reset on falling. Seated starts subsequently exercise normal Sit/Stand command changes; fallen starts keep Stand. |
| Head/neck | HOME in preserved baseline episodes; varied physically valid neck states in recovery episodes |
| Disturbances | Disabled initially; add later after unassisted recovery works |
| Physical randomization | Narrow, plausible uncertainty first; expand through stage 6 |
| PPO learning rate | Joint actor/critic Adam: LR 0 → 5e-5 over the first 100 PPO iterations, then hold. Fixed schedule, one shared optimizer; no critic-only phase. |
| Exploration | Initialize a fresh, modest distribution; initial entropy-coefficient proposal 0.003, review observed actions |
| Actor preservation | Track KL/output drift and behavior metrics on nominal states; consider reference-policy regularization there, not imitation of the old actor on fallen states |
| Episode length | Allow several seconds for recovery and sustained standing; determine from measured recovery trajectories rather than the runtime's current 1 s timeout |
| Training budget | Initial target: 1,749 additional PPO iterations after parity, critic initialization and smoke checks |
| Evaluation | Fixed per-pose-family held-out set every 100–250 iterations against the 1250-derived baseline, plus nominal regression and walking handoff checks; no newer-ONNX evaluation |
| Video | Enable `--video True --video-length 500 --video-interval 2400`: approximately 10-second clips every 100 PPO iterations at 50 Hz / 24 rollout steps. This CLI requires explicit boolean values. Also record fixed per-family evaluation episodes; one randomly selected training environment cannot establish recovery coverage. |

Randomized environments feed the **same policy update**. Do not train one network per V01–V26 or give each variant a different deployment actor. The 26 variants are diagnostic evaluation cases, not automatically the training distribution. V26's filter constants must be integrated explicitly if selected; a viewport variant does not silently change the training task.

**Completion gate:** trainable actor parity, finite smoke run, learned recovery progress across curriculum families, retained ordinary SitStand performance, and no persistent actuator overload or hard-stop exploitation. No training run is performed by this document update.

### Final readiness review — 2026-12-01

**User clarification:** warm up the fresh optimizer, not the critic separately.
Train actor and critic together from the start. Keep existing reward weights;
consider changing them only after observing learning. Start seated or already
fallen, and do not reset on falls. These decisions supersede the previous review's
critic-only warm-up and staged recovery/reward implementation requirements.

- [x] Recovered actor and borrowed critic artifacts exist; earlier strict-loading
  and actor-parity checks passed. Use only the installed 1250-derived actor.
- [x] Calibrated SitStand masses and installed-runtime HOME are available.
- [x] Fall termination remains disabled: resolved terminations are time limit,
  terrain bounds and invalid state.
- [x] W&B logging and private Hugging Face destination are configured. Rechecked
  private/write access to `arriettyc/microduck` without uploading a checkpoint.
- [x] W&B authentication passed a read-only API check. Headless GPU video smoke
  passed with 64 environments, 50 recorded frames and finite rewards; MP4 saved
  locally under `logs/evaluation/readiness_1201/videos/`. This was default-pose
  stepping, with zero optimizer updates; it does not validate recovery training.
- [x] Prior 4,096-environment memory profiling supports the requested starting
  batch size. With 24 rollout steps, each iteration collects 98,304 transitions.
- [x] Added `Mjlab-SitStand-Flat-XgoDuck-FineTune`, derived from calibrated
  RuntimeHome. Its runner invokes `load_recovered_warm_start`, preserves frozen
  actor normalization and starts adaptation counters at zero. Warm-start loading
  occurs lazily in `learn()` (or explicitly for baseline evaluation), so playing a
  downloaded checkpoint does not require the original local warm-start file.
  Play keeps its one-environment default; 4,096 is a training-only default.
- [x] Implemented fresh shared Adam LR warm-up in `WarmupPPO`: update 0 uses zero
  LR while accumulating moments; update 99 reaches 5e-5. Both networks and
  exploration parameters train together; actor normalization stays frozen.
  Log sampled rollout policy KL and critic explained variance even with fixed LR.
- [x] Set adaptation defaults: entropy `0.003`, 4,096 environments, 24 rollout
  steps, 1,749 total iterations including optimizer warm-up, checkpoints every
  100 iterations. Earlier critic-only/additional-50 proposals are withdrawn.
- [x] Added seated / belly / back initial states and Stand command handling.
  Lying poses use HOME joints, random yaw and ground-adjacent collision-vertex
  clearance rather than the stock 20–25 cm drop. They settle through normal
  physics; they are not claimed to be pre-settled static equilibria. No fall
  termination or new fall-triggered episode reset was added. Floor heights are
  computed lazily from the live model after collision overrides, using geoms
  whose collision masks interact with the plane, and cached per environment.
- [x] Kept all reward definitions/weights and inherited reward-weight curricula.
  Existing height, upright, rise-bootstrap and posture rewards are active. Their
  availability does not prove they are sufficient for back/belly recovery.
- [x] Audited filtering: applied installed 50 Hz action EMA (legs 0.35 / head
  0.45) to targets while keeping raw actions in history; clear EMA and action
  history per episode and on entering Sit, preserve them when Stand begins.
  Existing observation noise, delay,
  encoder bias and IMU alignment randomization remain. Exact hardware 100 Hz
  gyro/velocity filtering and accelerometer/complementary-gravity processing
  remain a simulation gap; V26 is not inherited or claimed as a fitted model.
- [x] Save/restore completed updates, Adam moments, schedule, actor-normalizer
  freeze and environment step counter using weights-only loading. Resume starts
  at the next update. New simulations reset physical state and RNG is not
  restored: resume is training-state continuity, not identical trajectory replay.
- [x] Real GPU integration smoke passed at 64 and 4,096 environments with video:
  first zero-LR update preserved weights and initialized Adam; later updates
  changed both networks; actor normalization stayed unchanged; safe resume
  continued at update 2. Three updates per successful smoke, local TensorBoard
  and checkpoint/video output only, without W&B runs or HF uploads. Results:
  `logs/evaluation/finetune_readiness_1201/passed64/` and `passed4096/`.
- [x] Tested the actual launch script through the standard training CLI for two
  local-only updates at 64 environments, including config files, PT/ONNX saves
  and video. The script sets EGL before Python imports MuJoCo and passes the
  required explicit `--video True`. Final CLI smoke:
  `logs/rsl_rl/xgoduck_sitstand_finetune/2026-12-01_20-06-19_cli_checked/`.
- [x] Established fixed-seed unchanged-actor baselines with separate family
  counts. After the PR review fixes, Stand-only: seated 441/482, belly-down
  100/259, back-down 0/283.
  Separate all-seated Stand 3 s → Sit 4 s → Stand 4 s evaluation: initial Stand
  933/1024, Sit 917/1024, final Stand 928/1024, all three phases 902/1024.
  Success requires at least 1 s continuous foot contact, tilt <15°, goal height,
  linear speed <0.1 m/s and angular speed <0.5 rad/s. Any termination fails the
  sample. Current results are local in
  `logs/evaluation/finetune_review_1201/baseline.json` and `ordinary.json`;
  no parameters were updated. Earlier baseline files are retained as historical
  captures; use the reviewed settings and current results for future comparisons.
- [x] PR review regression checks passed at 64 and 4,096 environments: playback
  constructor and actor loading with a deliberately nonexistent warm-start path,
  one-environment play defaults, actual Sit command resampling clearing history
  before the first observation, Stand preserving it, and independent MuJoCo
  collision-distance checks on both fallen starts. Height calculation now uses
  the already-compiled live model and performs no new task-import spec compile.
  Results: `logs/evaluation/finetune_review_1201/checked64/` and `passed4096/`.
- [ ] During training, compare intermediate checkpoints with these exact seeds
  and settings, recording per-family evaluation videos, impact/effort and
  joint-limit behavior. Do not treat three-update smoke results as learned
  recovery, or a successful height-only pose as a stable stand.

Warm-up counts are **PPO iterations**, not individual optimizer minibatch steps.
The 100 warm-up iterations are included in 1,749 total joint-training iterations.
At 4,096 × 24, warm-up collects 9,830,400 transitions. Adam accumulates moments
from the first iteration even though its initial LR is zero; both networks begin
changing on the next iteration. Borrowed critic accuracy must still be monitored.

The video wrapper renders a selected environment, rather than all 4,096 worlds.
Training MP4s are saved under the run's `videos/train/` directory; the installed
W&B logger discovers and uploads completed MP4 files. These clips can span
episode boundaries, so fixed-start evaluation clips remain necessary.

Launch from the repository root (long training has not been started):

```bash
bash scripts/train_sitstand_finetune.sh
```

The script enables video and uses the registered 4,096-environment defaults,
W&B metrics and private HF checkpoint uploads. Additional CLI arguments override
defaults. For a full training-state resume, add `--agent.resume` plus explicit
`--agent.load-run` / `--agent.load-checkpoint` (`--agent.resume True`); the standard trainer interprets
`--agent.max-iterations` as **additional** iterations on resume, so set the
remaining budget rather than blindly adding another 1,749.

Checkpoint filenames use `model_1250_<completed_updates>.pt`, per the user's
naming preference: the source actor is 1250-derived, and the second number is
the count of completed adaptation updates, including the initial zero-LR update.
For example, `model_1250_100.pt` contains 100 updates and has 1,649 remaining
toward the 1,749-update budget; the final file is `model_1250_1749.pt`. The
checkpoint's `iter` and `optimizer_warmup.completed_updates` fields use that same
completed-update count for new saves. Older `model_N.pt` artifacts used N+1
updates; their explicit warm-up counter remains authoritative for resume.

Reproduce checks with `MUJOCO_GL=egl .venv/bin/python
scripts/validate_sitstand_finetune.py --num-envs 64` (or 4096), and evaluate the
unchanged initializer with `.venv/bin/python scripts/evaluate_sitstand_finetune.py`.
Evaluation has its own fixed seed and Stand-only commands; it reports each start
family separately and does not update parameters. A trained checkpoint can be
selected explicitly with `--checkpoint`, which requires an explicit `--out` to
protect the baseline. Stand-only and ordinary-cycle baseline outputs have
different default filenames. Ordinary-cycle family success counts include only
Stand-phase holds; Sit-phase success is reported separately.
Use `--ordinary-cycle --out <path>` for the ordinary transition regression test.

### Completed 100-iteration trial — 2026-12-01

Ran `bash scripts/train_sitstand_finetune.sh --agent.max-iterations 100
--agent.run-name sitstand_trial100` with 4,096 environments: 9,830,400 transitions.
The run completed, and W&B has metrics at every step 0–99 plus one video:
[trial run](https://wandb.ai/mlcoding/mjlab_microduck/runs/puhkmjar).
The shared Adam LR reached 5e-5 on the last update.

The process started before the naming change and saved `model_99.pt`. Published
the same trained state as `model_1250_100.pt`, updating only the progress/source
metadata to the requested convention. Downloaded the private HF copy and checked
actor and critic tensors, all 17 Adam parameter states (2,000 minibatch steps
each), frozen actor-normalizer metadata and 100 completed warm-up updates.
Matching ONNX, configuration files and checksum metadata were uploaded too.

Local run: `logs/rsl_rl/xgoduck_sitstand_finetune/2026-12-01_20-46-45_sitstand_trial100/`.
Private HF prefix: `arriettyc/microduck/runs/xgoduck_sitstand_finetune/2026-12-01_20-46-45_sitstand_trial100/`.
Download verification: `logs/evaluation/sitstand_trial100_verification/result.json`.
New filename saves and resume passed a separate local-only three-update GPU
integration check. No further adaptation run has started; inspect this trial's
W&B curves and video before choosing the next budget.

### 2,000-update review and next experiment proposal — 2026-12-02

Reviewed all 2,000 history rows and the saved configuration of
[run j9993byj](https://wandb.ai/mlcoding/mjlab_microduck/runs/j9993byj).
This run started from the recovered 1250 actor (`resume=False`), not from scratch
or the preceding 1,000-update checkpoint. New deterministic evaluations used
seed 1201 and the existing narrow initial randomization. These are nominal
simulation tests, not low-voltage or hardware acceptance tests.

| Checkpoint | Seated → Stand | Belly → Stand | Back → Stand |
|---|---:|---:|---:|
| Recovered initializer, reviewed baseline | 441/482 | 100/259 | 0/283 |
| Same-run update 1,001 | 481/482 | 259/259 | 0/283 |
| Same-run update 2,000 | 482/482 | 259/259 | 0/283 |

Update 2,000 completed all ordinary Stand→Sit→Stand phases in 998/1024 tests.
All samples in these new evaluations had zero terminations. Evidence is local:
`logs/evaluation/review_trial2000_1202/` contains full history/config/summary,
window means, `mid_families.json`, `final_families.json`, `final_ordinary.json`.

Optimizer indicators were stable: critic explained variance averaged about
0.996 and KL about 0.0069 over updates 1500–1999, with zero logged NaN-state
terminations. These metrics do not establish recovery success. Learned action
standard deviation declined from about 0.194 in the first 100 updates to 0.088
in the last 100. Insufficient exploration for flat-back recovery is a hypothesis,
not an identified cause. Global action-acceleration metrics do not isolate head
shaking; training videos also contain stochastic exploration actions.

The inherited head-command curriculum widens neck/head pitch to ±0.72 rad and
yaw to ±0.91 rad at update 1,500, and widens further at 2,000. Therefore the
current head tracking reward does not mean staying at HOME. Startup supply is
sampled only from 7.4–8.0 V; the 6.0 V sag clamp does not itself sample low-battery
starting voltages. Mean reward changes across these simultaneous curricula are
not a controlled measurement of policy regression.

The configuration changes below are implemented in the dedicated Scratch task.
Only short local validation runs have been performed; the new training experiment
and behavior comparisons remain pending.

- [x] Add a separate scratch experiment: random actor/critic, fresh Adam, both
  observation normalizers learning, no recovered loader, and filenames labelled
  scratch. Initial LR proposal: 50-iteration joint ramp to actor 1e-4 / critic
  2e-4. Keep the existing run as a control, not a scratch result.
- [x] Freeze head command deltas at zero and remove head-command range widening.
  The physical HOME target remains neck/head pitch +20°/+20°, yaw/roll 0°/0°.
- [x] Increase upright head tracking from weight 0.75 to a provisional 1.5, with
  a broad 0.5-rad Gaussian plus a fine 0.12-rad component (50/50). Keep weaker
  centering during recovery so head assistance remains possible.
- [x] Add a targeted head/neck second-action-difference penalty, initially ramped
  from zero toward -0.05. Compute from action-manager history so Sit resets and
  Stand carry-over remain correct. Log actual output-joint velocities, position
  error and reversal/acceleration metrics; tune magnitude from their measured
  reward contribution rather than indiscriminately increasing all-joint costs.
- [x] Sample plausible low-battery supplies explicitly, initially 6.5–8.0 V with
  balanced low/mid/high coverage. Use one robot-wide supply per environment and
  retain current-dependent sag. Keep the 6.0 V simulated sag floor distinct from
  initial supply and real firmware protections. Validate separately at 6.5,
  7.0, 7.5 and 8.0 V without altering physical safety thresholds.
- [x] Improve back/side starting-pose coverage, including partially rolled back
  starts and then flatter back starts. Preserve seated/belly regression coverage
  and the rule that falling does not automatically reset an episode.
- [ ] Compare isolated changes: head target/centering, then head smoothness, then
  low-voltage distribution; evaluate every 250 updates by pose family and voltage.
  Track head HOME error, output velocity, action acceleration, time to stable
  stand, joint limits and ordinary SitStand regression. Do not select by total
  reward alone or claim scratch initialization solves the back-down failure.

Implementation is based on remote main `1e508c6` (merged PR #17), with the
existing FineTune task retained as a control. Registered task:
`Mjlab-SitStand-Flat-XgoDuck-Scratch`. Defaults: 4,096 training environments, one
play environment, 2,000 initial training iterations, 50-iteration joint optimizer
warm-up, actor/critic LR 1e-4/2e-4, entropy 0.003, fresh exploration std 0.35.
Actor and critic normalizers both learn from their new observations; no recovered
actor or donor critic is loaded. Saved files are `model_scratch_<updates>.pt`.
W&B metrics and private HF checkpoint/export uploads use the existing shared
configuration; scratch and fine-tuning runs have separate log/upload prefixes.

Per the updated user instruction, episodes now sample these five types:

| Episode type | Probability | Command flow |
|---|---:|---|
| Standing at HOME | 10% | Stand → Sit → Stand |
| Seated | 20% | Stand throughout |
| Belly-down | 20% | Stand throughout |
| Flat back | 30% | Stand throughout |
| Partially rolled back toward either side | 20% | Stand throughout |

The standing cycle uses 3 seconds Stand, 4 seconds Sit and 5 seconds Stand within
the 12-second episode. It is deterministic rather than randomly resampling Sit
commands. Seated starts no longer resample Sit: their task is seated→Stand only.
Only the standing cycle clears EMA/history when entering Sit; returning to Stand
preserves it. Probabilities describe independent draws per episode, not exact
quotas in a finite reset batch. The FineTune control's original sampling remains.

Rolled starts sample 15°–90° toward either side, excluding near-flat poses so the
rolled family is distinct from exact flat-back starts. HOME-joint starting poses use exact support heights
from a cached convex hull of the live floor-collision meshes. Independent MuJoCo
distance queries verify approximately 1 mm initial clearance, including standing
starts, which use HOME joints without initial torso tilt noise. These starts
still settle through normal physics and do not reset automatically on falling.
Velocity pushes are disabled for initial discovery; other inherited physical
randomization and regularization curricula remain, except that Scratch's
all-joint action-rate weight now interpolates linearly between its existing
anchors: (0, -0.1), (500, -0.2), (750, -0.4), (1000, -0.6), (1250, -0.8),
(1500, -1.0). It holds the first/last values outside that range. For example,
iteration 250 uses -0.15 and 625 uses -0.3. A step event refreshes the weight
after every control step for the next reward; reset updates and checkpoint loads
use the same schedule and completed environment-step counter. This removes
reset-only stair steps. FineTune's original schedule is retained as the control;
the separate head-acceleration and torque-rate stage schedules are unchanged.

BAM's default voltage range is startup-only; the new reset event explicitly
resamples one shared base supply per robot each episode, uniformly over 6.5–8.0 V.
Load-dependent sag and its 6.0 V floor remain active. Head centering smoothly
strengthens from the coarse 0.75 reward to a maximum 1.5 near the upright goal
height; it stays weaker during recovery. Extra head acceleration cost is zero
initially, -0.01 after 100 iterations and -0.05 after 500. The second-difference
penalty is masked until three actual actions are recorded after an episode or
Sit reset; padded zero history must not penalize the first two actions. Stand
preserves the history-ready counter along with the raw actions and EMA.
New metrics include
head HOME error, output-joint velocity through backlash, raw-action acceleration,
base-voltage coverage, per-start-family current-episode stable-stand latches, and
a full-cycle completion metric requiring stable initial Stand, Sit and final
Stand. Those latches are training telemetry, not held-out episode success rates.

Training clips use a closer single-robot camera at 640×480, with 10-second clips
every 100 PPO iterations. Launch when ready:

```bash
bash scripts/train_sitstand_scratch.sh
```

Evaluate a saved checkpoint by starting pose and base voltage; load-dependent sag
remains active, so `--voltage` fixes base supply rather than loaded bus voltage:

```bash
.venv/bin/python scripts/evaluate_sitstand_finetune.py \
  --task Mjlab-SitStand-Flat-XgoDuck-Scratch \
  --checkpoint /path/to/model_scratch_2000.pt \
  --start-family back --voltage 6.5 --out /tmp/scratch-back-6p5.json
```

Repeat for `seated`, `belly`, `back`, `rolled` and 6.5/7.0/7.5/8.0 V. Use
`--start-family cycle` or `--ordinary-cycle` for standing-start Stand→Sit→Stand
regression; supply a distinct output path. The evaluator controls commands
explicitly and labels its command mode; mixed Stand-only evaluation is distinct
from full-cycle evaluation.
Custom voltage, starting-family, seed or environment-count settings require an
explicit `--out`, as do trained checkpoints, to protect the reviewed baselines.
Conflicting ordinary-cycle/start-family combinations are rejected for both
tasks. Reports record requested and effective families separately: FineTune's
ordinary cycle starts seated; Scratch's starts standing.
Evaluation also reports HOME-angle RMSE and actual head-joint velocity while
the robot meets the stable goal criteria. Compare available checkpoints around
250-iteration intervals, or stop the first run at 250 to produce that exact final
checkpoint. Do not infer success from a three-update smoke checkpoint.

Validation: real three-update GPU smoke passed at 128 and 4,096 environments,
covering both learning networks/normalizers, partial voltage reset, starting-pose
start families, nonpenetrating rolled starts, head reward gating, two-group Adam
and safe resume. The actual launcher passed two offline CLI iterations with
YAML/PT/ONNX/video output. FineTune's regression checks also passed. Evidence:
`logs/evaluation/sitstand_scratch_validation_1202/`,
`logs/evaluation/scratch_control_regression_1202/`, and
`logs/evaluation/sitstand_scratch_eval_1202/`. No scratch experiment has been
launched with W&B or remote uploads enabled.

Five-way sampling revision validation: actual environment steps at 3 s and 7 s
verified that only cycle episodes switch commands, the first Sit observation has
zero action history, and Stand preserves the filter/history. The 4,096-world
batch contained 365 cycle / 808 seated / 853 belly / 1,242 flat-back / 828 rolled
starts, consistent with the requested probabilities. Initial HOME-state floor
clearance, optimizer resume and ONNX parity passed again. Evidence:
`logs/evaluation/sitstand_episode_mix_1202/checked4096/`.

PR #18 review regression checks cover seven rejected custom CLI combinations
without changing either existing baseline's checksum, matching default output
names, empty/None reset selections, disjoint flat/rolled angles, and exact head
acceleration values after full and partial history resets. First/second actions
are masked; the third sample uses its true second difference. Evidence is local
under `logs/evaluation/pr18_review_1202/`.

Smooth-action-rate validation passed at the anchors, midpoints and endpoint clamp,
and across two actual simulator steps around the 500-iteration boundary without
an episode reset. Weights were -0.1999917 → -0.2000000 → -0.2000333; the measured
reward contribution matched the coefficient used before each step. Resume restored
the interpolated value after intentionally perturbing the live weight. Evidence:
`logs/evaluation/smooth_action_rate_1202/128/`.

## 5. Recovery rewards and preservation of ordinary SitStand

Initial run: retain current SitStand rewards and weights, per the user's decision.
The recommendations below are later adjustments if measured recovery learning
stalls; ordinary seated-to-standing shaping is not yet validated for back/belly starts.

- Under **Stand**, reward progress toward upright torso orientation and standing height, then stable supporting-foot contact, low base velocity and a sustained balanced endpoint. Permit intermediate body contacts and non-monotonic height/orientation when needed for rolling or weight transfer; do not demand full-height standing immediately from the floor.
- Apply tight default-pose tracking primarily near the standing endpoint. Do not force every joint through the old straight-line SitStand transition throughout recovery.
- Preserve **Sit** rewards and ordinary descent/ascent coverage. Check that rewards for recovery do not make the policy refuse sitting or stand up without a Stand command.
- Penalize excessive joint velocity, violent impacts, excessive effort, and persistent pressure against joint hard stops. Introduce smoothing/effort penalties gradually enough to avoid preventing initial recovery. Monitor contact impulses at physics resolution where available.
- Use phase-aware success shaping or a latched stable-standing bonus to avoid reward farming by bobbing/rolling. Require a sustained endpoint (initial proposal: 1 s with tilt below 15°, low base speed, appropriate height and supporting feet; validate height thresholds for the calibrated model).
- Verify reward signs, scale contributions and termination interactions. Monitor each pose family, seated retention, command compliance, time to stand, impacts and effort separately from aggregate reward.

Curriculum/phase bookkeeping may be privileged training state, but must not quietly add unavailable actor inputs or require a second deployed policy.

## 6. Domain randomization, evaluation, and hardware deployment

### Randomize simulated hardware properties

“Hardware domain randomization” means varying hardware properties **inside simulation**, not randomly changing servo registers or calibration on the physical duck. Center nominal mass accounting on 870 g total / 275 g head+neck, and use measured traces to bound uncertainty. The battery's 100 g is already part of total mass; do not add it again.

| Randomized property | Constraints and rollout |
|---|---|
| Mass, head/trunk CoM, inertia | Start narrow around the calibrated model; keep inertias positive and consistent with mass/shape changes. Explain total-mass changes or hold total fixed through explicit mass accounting. Neck/head assembly uncertainty is not the same as assigning its mass to one link. |
| Motor response and voltage | Use plausible HLS1910 response/strength uncertainty and loaded supply variation, including 6.5–6.6 V evaluation. Voltage and torque-speed limits must remain physically coupled through BAM; do not independently stack arbitrary voltage and strength weakening to force a fall. Firmware KD mapping remains unresolved. |
| Delay, backlash, joint friction | Center on measured timing and modeled gear play; widen after sensitivity checks. A chosen randomization range is an assumption until measured/validated. |
| Foot/body contact friction | Include representative floors and realistic body contacts; prevent unrealistic sticky head/body support or hard-stop bracing from dominating recovery. |
| Sensors | Gyro/velocity filtering, observation latency, noise and plausible IMU bias/misalignment. Include the full complementary gravity-estimator/accelerometer-correction path when implemented. V26 currently omits that path and approximates EMA at 50 Hz. |
| Starting states | Side/back/belly orientation, plausible leg configurations, neck poses and small residual velocities, with physical settling and separate coverage counts. |

Increase randomization gradually; do not let extreme sampled robots hide lack of progress on the measured nominal model. Head-CoM V01–V25 remain sensitivity cases, and V26 remains a partial filtering case, not a hardware-fitted model. Keep fitting actuator/observation/contact assumptions to the recorded native ascent and validate changes against held-out hardware data when available.

### Evaluation and acceptance

Maintain fixed validation splits separate from curriculum training resets. Report ordinary stand hold, descent, sit hold, ascent, back-down recovery, face-down recovery, both side recoveries, and folded/asymmetric-leg/neck combinations separately. Measure stable success, time to stand, peak tilt/rate, impacts, tracking error, actuator effort, limit contacts and walking handoff. Do not hide a failed pose family behind an aggregate score.

Proposed simulation targets, subject to validated physical thresholds:

- Retain at least 99% ordinary SitStand transition success over 1,000 randomized evaluation trials, and no material regression against the unchanged installed actor on paired nominal cases.
- Target at least 95% recovery success **within each** major pose family over at least 200 held-out starts per family, with sustained stable standing and recorded randomization settings. These are goals, not achieved results.
- Validate low-voltage, delayed/weak-response and uncertain-CoM slices separately; distinguish incomplete recovery from a post-handoff walking failure.
- Verify exported ONNX against the trained actor and evaluate the exported closed-loop action/filter path. Save model/config hashes and per-family results.

### Runtime changes required before hardware tests

The current runtime routes fallen poses to a separate GetUp model, restricts ordinary SitStand entry while recovery is active, and ends Stand after about 1 s. Replacing the ONNX file alone cannot enable this plan.

- [ ] Route permitted fallen **Stand/recovery** inference to the fine-tuned SitStand actor, rather than the old separate GetUp actor. Audit entry gates, policy/history resets and current fall handling.
- [ ] Replace the fixed 1 s Stand handoff with validated stable-standing detection and a bounded recovery timeout. Allow the learned recovery enough time, then hand off to the existing walking policy only when stable.
- [ ] Separate expected fallen starting states from emergency faults. Preserve torque/communication/voltage protection and operator abort; do not globally disable safety checks to bypass recovery gating.
- [ ] Test command/history/filter semantics and runtime routing in shadow/offline playback before operator-supervised powered tests.

Hardware acceptance remains a distinct gate: begin with controlled supported attempts at adequate charge, then test each recoverable pose family with operator readiness. Record native dynamics and loaded voltage, stop on excessive load/impact, and assess ordinary SitStand regression. The earlier target of twenty consecutive ordinary sit↔stand cycles remains a proposed regression check, **not** a substitute for recovery-family validation. This plan update does not command hardware or deploy a policy.

## Completion log

| Date | Completed work | Next action |
|---|---|---|
| 2026-11-20 | Reviewed configuration and upstream reference; recorded final mass measurements; verified mass calibration is still pending; created this plan. | Apply and validate stage 1 mass calibration, documenting trunk/battery assumptions. |
| 2026-11-20 | Applied and validated SitStand-only calibration: 870 g total, 275 g head/neck, provisional 307 g trunk; scaled inertias and retained geometry/CoM positions. | Stage 2: identify the tested checkpoint/runtime and evaluate both holds and both transitions on the calibrated model. |
| 2026-11-20 | Evaluated the v0.3.6 bundled SitStand ONNX across six nominal mass/action/handoff configurations: 384 rollouts, 768 successful endpoint transitions, no backward falls. Recorded excessive transition speeds and remaining runtime/CoM uncertainties. | Stage 2b: identify the physical mismatch and define gentleness criteria before fine-tuning. |
| 2026-11-23 | Downloaded and hash-verified public Microduck SitStand `model_2250.pt`; actor and critic strictly load into current XgoDuck networks; actor matches reference ONNX within 2.98e-7 over 258 inputs. Documented HOME, backlash, physics, and resume-state differences. | Hardware mismatch investigation remains postponed; choose warm-start strategy after the pending diagnostics. |
| 2026-11-28 | Built 25 compiled calibrated scenes and a separate installed-HOME task; six invariant tests and GPU smoke passed; paired BAM sweep passed 800/800 transitions without falls. | Investigate sensor observations and trunk/battery CoM/inertia; retain nominal head CoM until evidence distinguishes variants. |
| 2026-11-30 | Captured an untouched physical attempt: sit settled; stand remained folded before the walking handoff and tipped afterward. Protective abort ended with torque off. | Capture native actor inputs/actions and verify policy identity before fitting dynamics or training. |
| 2026-11-30 | Activated native logging with user approval; corrected contention losses; validated 801 feedback events and 385 actual shadow inferences against feedback/filter math and ONNX with torque off. | Operator readiness, then a native-logged physical SitStand attempt; monitor timing effects. |
| 2026-11-30 | Powered attempt stayed standing under sit; native sit command/output parity verified. Disclosed native expiry before stand and control-timing degradation; fixed capture coordination and added a measured-seat gate. | Investigate the sit-state difference offline; do not fit ascent dynamics from this incomplete attempt. |
| 2026-11-30 | Captured a complete, untouched failed ascent from seated at 6.5–6.6 V: zero drops, full native coverage, exact stand-command/output parity; identified preserved runtime action history versus reset simulation history. | Align replay semantics and reproduce recorded state/observations offline before physics fitting or training. |
| 2026-11-30 | Recorded complete native failed ascent at 6.5–6.6 V; added V26 partial sensor filtering and recorded 20 repeated simulation ascents with no failures (maximum Stand tilt 6.87°). | Retain hardware trace for identification; do not label V26 a failure-fitted model. |
| 2026-11-30 | Updated the objective to fine-tune one existing SitStand actor for ordinary sitting/standing plus varied fallen-pose recovery, with one-GPU shared-policy training and simulated hardware domain randomization. Rechecked LuwuDynamics main/branches/tags/releases; no public trainable XgoDuck checkpoint found there. | Recover and verify the installed XgoDuck ONNX actor; initialize/refit a critic; implement reset curriculum and recovery rewards before a training smoke test. |
| 2026-11-30 | Rechecked runtime master/branches/releases and checksum-verified v0.3.9 source ZIP: no trainable checkpoint found in checked trees/source ZIP; identified newer SitStand ONNX referencing `model_2999.pt`, with changed MLP weights and installed-HOME-compatible metadata. | Compare old/new actors offline before choosing the actor to reconstruct; no policy replacement or latest-actor performance claim yet. |
| 2026-11-30 | User selected the 1250-derived actor exclusively and declined newer-ONNX evaluation. Planned approximately 1,749 additional PPO iterations; original 1250/2999 trainable checkpoints remain unavailable. | Reconstruct and verify the installed actor; implement recovery curriculum and train with fresh critic/optimizer state. Compare against the unchanged 1250-derived baseline; actual 2999 checkpoint comparison awaits its release. |
| 2026-11-30 | Recovered the installed 1250-derived actor from ONNX and borrowed the public Microduck 2250 critic; saved a trainable checkpoint with fresh Adam/exploration and frozen recovered actor normalization. All 1,307 actor parity inputs, strict safe reload, gradient and optimizer-state checks passed. | Implement recovery resets/rewards/curriculum, then validate/refit the borrowed critic before actor fine-tuning. No training iterations performed. |
| 2026-12-01 | Recorded one charged untouched sit→stand cycle: normal sit, failed stand at 7.7–7.9 V; native recording complete and parity verified. Applied measured initial joints, board targets and loaded supply to isolated MuJoCo/BAM replays; joint tracking is close but body motion differs, including a simulated tip during descent. Robot ended torque off. | Preserve the diagnostic profile and recordings; constrain body/contact/actuator uncertainty before calling mechanics fitted. Continue the single-policy recovery-task plan without claiming that this replay is a trained or failure-calibrated model. |
| 2026-12-01 | Configured SitStand W&B metrics and automatic private HF checkpoint uploads to `arriettyc/microduck`; verified authenticated private/write access and configuration/CLI checks. No model files uploaded or training started. | Implement the agreed recovery curriculum and critic-only warm-up, then start the controlled training smoke run with checkpoint uploads enabled. |
| 2026-12-01 | User clarified optimizer warm-up with joint actor/critic training, seated and already-fallen starts, no reset on falling, and unchanged reward weights. Implemented the fine-tuning task/loader, shared Adam ramp, action EMA, safe resume and video launch script. Real-update smoke checks passed at 64/4096 environments and via the standard CLI; unchanged-actor ordinary/recovery baselines recorded. | Review the initial experiment settings, then launch the 1,749-iteration run. Track per-family recovery and ordinary SitStand regression; exact hardware IMU processing remains a simulation gap. No long training run or remote checkpoint upload performed. |
| 2026-12-01 | Changed the XGO SitStand modeled voltage-sag floor from 7.0 V to 6.0 V in resolved train/play configurations; initial sampling remains 7.4–8.0 V. Other XGO task families and explicit fixed-voltage replays retain their settings. | Evaluate low-voltage slices deliberately; lowering the floor alone does not sample 6.0 V batteries or calibrate physical dynamics. |
| 2026-12-01 | Extended W&B metrics, private HF model uploads to `arriettyc/microduck`, and the 6.0 V sag floor to all 14 XGO policy variants. Consolidated logging defaults and removed the SitStand-only floor override; verified train/play configs and sampled unchanged Microduck reference settings. | Use these defaults for the planned controlled training runs; no training or remote model upload was started. |
