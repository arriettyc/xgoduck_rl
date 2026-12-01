"""Repeated unchanged V26 tests; save every trace and video of first failure/worst trial."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.robot.xgoduck_com import load_runtime_profile
from check_sitstand_hardware_candidate import comparison_config
from evaluate_sitstand import OnnxPolicy
from view_sitstand_live import ManualPolicy
from sitstand_candidate_recording import CandidateRecording
from sitstand_hardware_candidate import V26_CONFIG


def sample(control, requested, start):
    robot, index = control.robot, 1
    g = robot.data.projected_gravity_b[index].cpu().numpy()
    return {"time_s": control.sim_time-start, "requested_phase": requested,
        "active_phase": control.phase, "phase_elapsed_s": control.elapsed,
        "joint_deg": np.rad2deg(robot.data.joint_pos[index, control.ids].cpu().numpy()).tolist(),
        "target_deg": np.rad2deg(robot.data.joint_pos_target[index, control.ids].cpu().numpy()).tolist(),
        "gravity": g.tolist(), "tilt_deg": float(np.rad2deg(np.arccos(np.clip(-g[2], -1, 1)))),
        "qpos": control.env.sim.data.qpos[index].cpu().numpy().tolist(),
        "previous_raw_action": control.previous[index].tolist(),
        "filtered_action": control.filtered[index].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-trials", type=int, default=5)
    parser.add_argument("--continuous-trials", type=int, default=15)
    parser.add_argument("--output", type=Path, default=Path("logs/evaluation/v26_repeated_1130"))
    args = parser.parse_args()
    if args.fresh_trials < 1 or args.continuous_trials < 1:
        parser.error("Each trial count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    env = ManagerBasedRlEnv(comparison_config(), device="cuda:0")
    try:
        base = Path("logs/evaluation/sitstand_1120_baseline/source")
        control = ManualPolicy(env, OnnxPolicy(base/"xgoduck_sitstand.onnx"),
            OnnxPolicy(base/"xgoduck_walk.onnx"), load_runtime_profile(), hardware_candidate_index=1)
        results = []
        chosen_rows, chosen_result = None, None
        for trial in range(args.fresh_trials+args.continuous_trials):
            fresh = trial < args.fresh_trials
            reset = fresh or trial == args.fresh_trials
            if reset:
                control.reset()
            start = control.sim_time
            rows = []
            phases = ([("hold", 2)] if reset else [])+[("sit", 5), ("stand", 3)]
            seated = deadline = None
            for phase, seconds in phases:
                if not control.command(phase):
                    raise RuntimeError("Rejected simulation command")
                for step in range(round(seconds/env.step_dt)):
                    control.step(True)
                    row = sample(control, phase, start)
                    if not np.isfinite(row["qpos"]).all():
                        raise RuntimeError(f"Nonfinite physics in trial {trial+1}")
                    rows.append(row)
                    if phase == "stand" and step == 49:
                        deadline = row
                if phase == "sit":
                    seated = rows[-1]
            valid_sit = min(abs(seated["joint_deg"][i]) for i in (3,12)) > 60 and seated["tilt_deg"] < 15
            completed = max(abs(deadline["joint_deg"][i]) for i in (3,12)) < 15 and deadline["tilt_deg"] < 15
            stand_rows = [r for r in rows if r["requested_phase"] == "stand"]
            peak_stand = max(r["tilt_deg"] for r in stand_rows if r["active_phase"] == "stand")
            peak_after = max(r["tilt_deg"] for r in stand_rows if r["active_phase"] == "walk")
            result = {"trial": trial+1, "regime": "fresh_reset" if fresh else "continuous_cycle",
                "reset_before_trial": reset, "valid_seated_start": bool(valid_sit),
                "knees_at_1s_deg": [deadline["joint_deg"][i] for i in (3,12)],
                "tilt_at_1s_deg": deadline["tilt_deg"], "completed_at_1s": bool(completed),
                "peak_stand_tilt_deg": peak_stand, "peak_handoff_tilt_deg": peak_after,
                "ascent_failure": bool(valid_sit and (not completed or peak_stand > 45)),
                "post_handoff_tip": bool(peak_after > 45), "samples": len(rows)}
            results.append(result)
            trace = args.output/f"trial_{trial+1:02}_trace.jsonl"
            trace.write_text("".join(json.dumps(r)+"\n" for r in rows))
            # Preserve the original failing states; never rerun to invent a video.
            failed = result["ascent_failure"] or result["post_handoff_tip"]
            chosen_failed = chosen_result is not None and (chosen_result["ascent_failure"] or chosen_result["post_handoff_tip"])
            if chosen_result is None or (not chosen_failed and (failed or
                    max(peak_stand,peak_after) > max(chosen_result["peak_stand_tilt_deg"],chosen_result["peak_handoff_tilt_deg"]))):
                chosen_rows, chosen_result = rows, result
            print("V26_TRIAL "+json.dumps(result), flush=True)
        report = {"candidate": V26_CONFIG, "voltage_v": 6.6, "seed_on_reset": 42,
            "fresh_trials": args.fresh_trials, "continuous_trials": args.continuous_trials,
            "note": "No physics, voltage, policy, or sensor parameter changes between trials. Same-state resets are not independent hardware reliability trials. Continuous cycles preserve physical state and sensor history; Sit resets actor/target history as in the viewport.",
            "criteria": {"valid_seated_start": "Both |knees| > 60 deg, tilt < 15 deg",
                "completed_at_1s": "Both |knees| < 15 deg, tilt < 15 deg",
                "ascent_failure": "Valid seated start AND (incomplete at 1 s OR tilt > 45 deg during Stand)",
                "post_handoff_tip": "Tilt > 45 deg in the two-second walking handoff window"},
            "valid_seated_trials": sum(r["valid_seated_start"] for r in results),
            "ascent_failures": sum(r["ascent_failure"] for r in results),
            "post_handoff_tips": sum(r["post_handoff_tip"] for r in results),
            "selected_recording_trial": chosen_result["trial"],
            "recording_reason": "first failure" if chosen_result["ascent_failure"] or chosen_result["post_handoff_tip"] else "highest tilt; no failure found",
            "policy_sha256": {name: hashlib.sha256((base/f"xgoduck_{name}.onnx").read_bytes()).hexdigest() for name in ("sitstand", "walk")},
            "trials": results}
        (args.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        recording = CandidateRecording(env, control, args.output/"selected_trial")
        try:
            for row in chosen_rows:
                recording.capture_state(row)
        finally:
            recording.close()
        print("V26_REPEATED_RESULT "+json.dumps({k:v for k,v in report.items() if k != "trials"}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
