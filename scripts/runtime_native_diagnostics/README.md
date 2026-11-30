# Native SitStand diagnostics for runtime 0.3.6

This is a logging-only overlay for installed runtime commit
`3f9db11c376030d234c5b1299862211e87b590f1`. The preparer requires exact
controller, policy, observation-builder, and wire hashes. It writes a candidate
controller and diff; it does not deploy or restart anything.

```bash
.venv/bin/python scripts/prepare_native_policy_trace.py \
  --source logs/hardware/sitstand_native_1130/source/python \
  --out logs/hardware/sitstand_native_1130/candidate
```

The capture hooks record:

- Feedback at the existing receive callback: immutable MCU packet, sequence,
  MCU sample/IMU timestamps, filtered sensor state, retained targets, and voltage.
- Inference under the existing policy lock: the exact float32 actor61 input,
  raw14 output, filtered action, HOME, scale/alphas, selected policy, command
  phase, action-history reset, generation, and input feedback frame IDs.
- Command submission after Bridge notification: sequence, mode, targets,
  generation, and feedback reference. Inference and submission are separate
  events: a stop/generation change can discard an inference before submission.
- Direct disarms through the existing immediate-disarm method.

The actor input includes raw previous actions in `[34:48]`, the actual twist
command in `[48:51]`, head command in `[51:55]`, and body-command zeros in
`[55:61]`. Arrays are copied before idle warming can reuse the policy buffer.
MCU time and host monotonic time are different clocks; align using IDs rather
than directly subtracting them. The MCU's echoed command sequence/targets
provide evidence of acceptance beyond host submission.

The collector is disabled by default. A worker checks its control file at
5 Hz. Producers use a bounded queue and do not serialize or write files.
Only a short in-memory critical section protects enqueue/activation; brief
producer contention does not discard events. Capture is bounded to 30 seconds
and 8,192 events. Record data stays in RAM
and is serialized by the worker after stop/expiry; metadata/control files may
be read or written during capture. Queue/contention/capacity drops are counted.
Reject a trace for policy parity if events are missing or the recorder reports
an error. Actual timing overhead on the running control loop remains to be
measured before another powered trial.

## Offline validation

Copy the original runtime's top-level Python files and
`tools/test-web-control.py` into a local validation runtime, then overlay the
two candidate files under its `python/` directory. No firmware or robot is used.

```bash
.venv/bin/python scripts/validate_native_policy_trace.py \
  --runtime-root logs/hardware/sitstand_native_1130/validation_runtime \
  --onnx logs/evaluation/sitstand_1120_baseline/source/xgoduck_sitstand.onnx
```

This checks collector opt-in/expiry, float32 preservation, loss reporting,
seven existing mocked controller behaviors, unchanged command bytes with
logging enabled, exact ONNX parity, action history, and input-frame identity.

## Deployment and capture sequence

Preparation staged the candidate at `/home/arduino/native-policy-trace-1130/`.
The stage includes `controller.py.original`, candidate files, diff, and a hash
manifest. The user subsequently authorized activation; the overlay is now
installed and the Python app has been restarted, with torque disabled.
See [activation evidence](../../reports/sitstand_native_activation_1130.json).
The helper module contains no robot-control API calls.

Activation requires replacing the app's controller and adding
`native_policy_trace.py` beside it, followed by an application restart. Before
activation, verify torque is off, compare installed source hashes with the
manifest, stop the app, retain the backup, and copy the two files. Do not
change ONNX files, calibration, gains, filters, or the MCU sketch. The controller
initializes in shadow mode; verify torque remains disabled after restart.
Rollback restores `controller.py.original` and removes the helper, followed
by the same stopped-app restart procedure.

Once installed, SSH into the board and use the installed helper:

```bash
cd /home/arduino/ArduinoApps/xgo-duck-0-3-6
python3 python/native_policy_trace.py start --seconds 30
python3 python/native_policy_trace.py status
python3 python/native_policy_trace.py stop
```

These commands control logging only. Wait for `active: true` before a test,
and for a completed file path and zero drops afterward. Control/state/output
files are under `data/native_policy_trace/` (or the app's `DUCK_DATA_DIR`).
Do not restart the app before the collector finishes: its RAM buffer is not
persisted if the process exits unexpectedly. Start with torque-off/shadow
validation and timing checks. A new physical trial requires the operator to
reposition the robot and confirm readiness; no motion is part of preparation.

## Validate a recorded trace

```bash
.venv/bin/python scripts/validate_native_policy_log.py \
  --trace logs/hardware/sitstand_native_1130/shadow-trace.jsonl \
  --policy-dir logs/hardware/sitstand_native_1130/source/python \
  --out logs/hardware/sitstand_native_1130/parity.json
```

The verifier rejects reported losses, reconstructs observation fields from
their exact feedback frame, checks raw previous-action history, action EMA and
HOME/scale conversion, then executes the selected ONNX offline. Small ARM/x86
CPU numerical differences are allowed and the actual maximum error is recorded.
It reports command modes and how many command sequences appear in MCU feedback.
Boundary commands may not yet have an echo inside the capture window.

The torque-off activation test captured 801 feedback events, 385 inferences,
and 385 DISARM commands with zero recorder drops. All consumed feedback frames,
action history, filters, and targets matched; offline ONNX maximum error was
3.58e-7. The fallen robot selected GetUp in shadow mode, so this verifies the
collector and runtime math, not SitStand ascent. Observed inference counter
rates were approximately 48.85 Hz before, 47.98 Hz during, and 49.44 Hz after
recording; feedback stayed near 100 Hz. This short comparison does not establish
zero overhead or uniquely attribute timing variation to the collector.

## Coordinate a physical capture

Use the coordinator instead of arming the 30-second recorder in a separate
interactive step. It starts the child recorder immediately, stops/copies the
native file afterward, and verifies that every HTTP feedback frame is present
in the native trace. A failed coverage check must not be treated as a complete
physical trial. Do not start another recording if one is already active.

```bash
python3 scripts/capture_native_sitstand.py \
  --base-url http://192.168.4.93:9527 \
  --ssh arduino@192.168.4.93 \
  --identity ~/.ssh/id_ed25519 \
  --known-hosts /tmp/xgoduck-1130-known-hosts \
  --out logs/hardware/native-readonly-check
```

The default above sends no mode or motion requests. With operator readiness
and explicit authorization, add `--execute --from-hold` for an already enabled,
upright default HOLD. The baseline is guarded. Stand is only requested after
the measured knees are seated (+45° left/−45° right minimum flexion) and the
pose settles. If the robot stays upright with extended knees, the recorder
withholds stand and restores standing HOLD. Falls/unsafe states disarm.
`scripts/validate_hardware_capture_flow.py` checks these decisions with mocked
HTTP/time and does not contact a robot.

The 2026-11-30 attempt after activation stayed standing throughout sit, as
confirmed by the operator. Its captured SitStand command was correctly `[1,0,0]`
and ONNX parity passed, but native capture had been armed too early and expired
before stand. It is not a valid native ascent trial or a dynamics-fitting set.
Native expiry/serialization also coincided with degraded control timing. The
coordinator addresses that scheduling mistake; a read-only check covered all
115 HTTP frames with zero recorder drops. No repeat physical test was run.
See [attempt report](../../reports/sitstand_native_attempt2_1130.json).

For an operator-ready robot already in a settled, enabled policy SIT, use
`--execute --stand-only` instead of `--execute --from-hold`. This records a
three-second seated baseline and sends one stand request without sending sit
or changing mode. It requires measured knee flexion, low angular motion,
healthy feedback, and normal battery-protection state. It does not override
low-battery protections or intentionally discharge the battery.

A user-authorized stand-only trial at 6.5–6.6 V captured the complete failed
ascent, with zero recorder drops and all 211 HTTP frames covered natively.
There were 49 native stand inferences with the correct `[0,0,0]` command.
Targets stayed folded through that phase, then walking took over after
approximately 1.006 s. The fall guard disarmed at approximately 1.298 s from
the first stand inference. The operator confirms no support until tipping/catch.
See [failed-ascent evidence](../../reports/native_failed_stand_66v_1130.json)
and [native timeline](../../reports/native_failed_stand_66v_1130.png).

The trace also confirms a replay-semantic difference: runtime preserves raw
action history/filter state for sit-to-stand (`policy_needs_reset = name !=
'stand'`), whereas the current simulation cycle wrapper resets both at command
segment changes when walking handoff is enabled. This must be aligned/tested
offline before using prior simulated successes as runtime-equivalent evidence.
Zeroing history in a single captured actor input still proposes folded knees,
so the mismatch alone is not established as the cause. No runtime history,
mechanics, calibration, gains, or policy parameters were changed by this trial.
