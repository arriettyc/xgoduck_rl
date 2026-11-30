"""Check native tensors against feedback, action history, filters, and ONNX.

Offline only. A clean trace verifies runtime math, not physical model accuracy.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


POLICY_INDEX = [0, 1, 2, 3, 4, 10, 11, 12, 13, 5, 6, 7, 8, 9]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines()]
    assert rows[0]["kind"] == "metadata" and rows[-1]["kind"] == "footer"
    footer = rows[-1]
    assert footer["dropped_events"] == 0, "Recorder losses invalidate complete parity checking"
    assert footer["events"] == len(rows)-2
    feedback = {r["feedback"]["seq"]: r for r in rows if r["kind"] == "feedback"}
    inference = [r for r in rows if r["kind"] == "inference"]
    assert inference, "No actual policy inference was recorded"
    sessions = {}
    policy_hashes = {}
    previous = None
    max_error = 0.
    feedback_matches = history_checks = filter_checks = target_checks = 0
    for r in inference:
        obs = np.asarray(r["observation"], dtype=np.float32)
        raw = np.asarray(r["raw_action"], dtype=np.float32)
        filtered = np.asarray(r["filtered_action"], dtype=np.float32)
        home = np.asarray(r["home_deg"], dtype=np.float32)
        assert obs.shape == (61,) and raw.shape == filtered.shape == home.shape == (14,)
        assert all(np.isfinite(a).all() for a in (obs, raw, filtered, home))
        name = r["policy"]
        if name not in sessions:
            path = args.policy_dir/name
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sessions[name] = ort.InferenceSession(str(path), sess_options=options,
                providers=["CPUExecutionProvider"])
            policy_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            expected_hash = rows[0].get("sha256", {}).get(name)
            if expected_hash:
                assert policy_hashes[name] == expected_hash, "Policy hash mismatch"
        session = sessions[name]
        expected_raw = session.run(None, {session.get_inputs()[0].name:obs[None]})[0][0]
        max_error = max(max_error, float(np.abs(expected_raw-raw).max()))
        # ARM/x86 CPU inference can differ slightly; store the actual error.
        np.testing.assert_allclose(raw, expected_raw, atol=1e-5, rtol=1e-5)
        f = feedback.get(r["input_mcu_seq"])
        if f is not None:
            packet, state = f["feedback"], f["filtered"]
            assert packet["sample_us"] == r["input_mcu_sample_us"]
            assert packet["imu_us"] == r["input_imu_us"]
            np.testing.assert_array_equal(obs[:3], np.asarray(state["gyro_rad"], dtype=np.float32))
            np.testing.assert_array_equal(obs[3:6], np.asarray(state["grav"], dtype=np.float32))
            angles = np.asarray(state["angles_deg"], dtype=np.float32)[POLICY_INDEX]
            vels = np.asarray(state["vels_deg"], dtype=np.float32)[POLICY_INDEX]
            np.testing.assert_array_equal(obs[6:20], np.deg2rad(angles-home))
            np.testing.assert_array_equal(obs[20:34], np.deg2rad(vels))
            feedback_matches += 1
        else:
            # A window may begin after reception of its first consumed frame.
            assert r is inference[0], "Consumed feedback missing inside capture window"
        np.testing.assert_array_equal(obs[55:61], np.zeros(6, dtype=np.float32))
        if name == "xgoduck_sitstand.onnx":
            expected_command = [float(r["sitstand_phase"] == "sit"), 0., 0.]
            np.testing.assert_array_equal(obs[48:51], np.asarray(expected_command, dtype=np.float32))
        prior_filter = None
        if r["reset_action_history"]:
            np.testing.assert_array_equal(obs[34:48], np.zeros(14,dtype=np.float32))
            prior_filter = np.zeros(14, dtype=np.float32)
            history_checks += 1
        elif previous is not None and previous["policy"] == name:
            np.testing.assert_array_equal(obs[34:48], np.asarray(previous["raw_action"],dtype=np.float32))
            prior_filter = np.asarray(previous["filtered_action"],dtype=np.float32)
            history_checks += 1
        if prior_filter is not None:
            expected_filter = prior_filter.copy()
            for sl, alpha in ((slice(0,5),r["alpha_leg"]), (slice(5,9),r["alpha_head"]),
                              (slice(9,14),r["alpha_leg"])):
                expected_filter[sl] *= alpha
                expected_filter[sl] += raw[sl]*(1-alpha)
            np.testing.assert_array_equal(filtered, expected_filter)
            filter_checks += 1
        expected_target = home+np.rad2deg(r["action_scale"]*filtered)
        actual_target = np.asarray(r["target_deg"],dtype=np.float32)[POLICY_INDEX]
        np.testing.assert_array_equal(actual_target, expected_target)
        target_checks += 1
        previous = r
    assert feedback_matches >= len(inference)-1
    timestamps = [r["host_monotonic_ns"] for r in rows[1:-1]]
    assert all(a <= b for a,b in zip(timestamps,timestamps[1:])), "Event clock order is inconsistent"
    commands = [r for r in rows if r["kind"] == "command"]
    echoes = {r["feedback"]["command_seq"] for r in rows if r["kind"] == "feedback"}
    result = {"trace":str(args.trace),"trace_sha256":hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "counts":dict(Counter(r["kind"] for r in rows)),"dropped_events":0,
        "policy_sha256":policy_hashes,"policy_onnx_max_abs_error":max_error,
        "matched_feedback_inputs":feedback_matches,"previous_action_checks":history_checks,
        "action_filter_checks":filter_checks,"action_target_checks":target_checks,
        "command_modes":dict(Counter(str(r["command_mode"]) for r in commands)),
        "commands_echoed_in_feedback":sum(r["command_seq"] in echoes for r in commands),
        "verdict":"Native policy/observation/filter math checks passed; physical dynamics not validated."}
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
