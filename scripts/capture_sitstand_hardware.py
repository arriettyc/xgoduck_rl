"""Timestamp status telemetry; --execute explicitly permits one sit/stand cycle.

No gains, calibration, policy files, or filters are changed. During an executed
cycle a fall/recovery abort sends torque-off and cancels the remaining actions.
HTTP snapshots are not synchronized native policy/feedback records.
"""

import argparse
from collections import deque
import http.client
import json
import math
from pathlib import Path
import statistics
import time
from urllib.parse import urlsplit


def tilt(status):
    gravity = status.get("gravity", [])
    if len(gravity) != 3 or not all(math.isfinite(v) for v in gravity):
        return math.inf
    norm = math.sqrt(sum(v*v for v in gravity))
    return math.degrees(math.acos(max(-1., min(1., -gravity[2]/norm)))) if norm else math.inf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--from-hold", action="store_true",
                        help="With --execute, switch an already torque-on upright HOLD to policy before baseline")
    parser.add_argument("--stand-only", action="store_true",
                        help="With --execute, start from an already settled policy SIT; do not send sit")
    parser.add_argument("--hz", type=float, default=50.)
    args = parser.parse_args()
    if args.from_hold and not args.execute:
        parser.error("--from-hold requires --execute")
    if args.stand_only and (not args.execute or args.from_hold):
        parser.error("--stand-only requires --execute and cannot use --from-hold")
    if not 1 <= args.hz <= 100:
        parser.error("Sampling rate must be between 1 and 100 Hz")
    url = urlsplit(args.base_url)
    if url.scheme != "http" or not url.hostname:
        parser.error("Expected an http robot API URL")
    args.out.mkdir(parents=True, exist_ok=False)
    status_file = (args.out/"status.jsonl").open("w")
    events_file = (args.out/"events.jsonl").open("w")
    connection = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=1.)
    rows = []
    recent = deque()
    motion_started = False
    aborted = False
    restored_hold = False
    stage = "baseline"
    started = time.monotonic()

    def event(name, **details):
        row = {"event": name, "host_monotonic_ns": time.monotonic_ns(),
               "host_wall_ns": time.time_ns(), **details}
        events_file.write(json.dumps(row)+"\n")
        events_file.flush()
        print(json.dumps(row), flush=True)

    def request(method, path, body=None):
        sent = time.monotonic_ns()
        connection.request(method, url.path.rstrip("/")+path,
            body=json.dumps(body) if body is not None else None,
            headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        data = json.loads(response.read())
        received = time.monotonic_ns()
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}: {data}")
        return data, sent, received

    def post(path, payload):
        event("command_request", path=path, payload=payload)
        data, sent, received = request("POST", path, payload)
        event("command_response", path=path, payload=payload, response=data,
              request_start_ns=sent, response_end_ns=received)

    def stop(reason):
        nonlocal aborted
        aborted = True
        event("abort", reason=reason)
        if args.execute:
            # Separate connection works even if the telemetry socket failed.
            emergency = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=2.)
            try:
                emergency.request("POST", url.path.rstrip("/")+"/api/mode",
                    body=json.dumps({"mode": "off"}), headers={"Content-Type": "application/json"})
                response = emergency.getresponse()
                event("torque_off_response", http_status=response.status,
                      response=response.read().decode())
            except Exception as exc:
                event("torque_off_failed", error=str(exc))
            finally:
                emergency.close()

    def capture(seconds, guarded=False):
        deadline = time.monotonic()+seconds
        next_tick = time.monotonic()
        while time.monotonic() < deadline:
            data, sent, received = request("GET", "/api/status")
            row = {"stage": stage, "request_start_ns": sent, "response_end_ns": received,
                   "host_wall_ns": time.time_ns(), "status": data}
            rows.append(row)
            status_file.write(json.dumps(row, separators=(",", ":"))+"\n")
            recent.append(row)
            while recent and received-recent[0]["response_end_ns"] > 1_000_000_000:
                recent.popleft()
            if guarded:
                reason = None
                if tilt(data) >= 45:
                    reason = "Filtered torso tilt reached 45 degrees"
                elif data.get("recovery", {}).get("phase") == "getup":
                    reason = "Runtime entered automatic getup"
                elif data.get("fault_hold") or data.get("last_error"):
                    reason = "Runtime fault/error"
                elif not data.get("enabled") or not data.get("imu_ok"):
                    reason = "Torque disabled or IMU unavailable"
                elif data.get("missing_joint_ids") or data.get("feedback_age_ms", math.inf) > 250:
                    reason = "Joint feedback missing/stale"
                if reason:
                    stop(reason)
                    return False
            next_tick += 1/args.hz
            delay = next_tick-time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()
        return True

    try:
        version, _, _ = request("GET", "/api/version")
        event("start", version=version, target_hz=args.hz, execute=args.execute)
        if args.from_hold:
            current, _, _ = request("GET", "/api/status")
            assert (current.get("mode") == "hold" and current.get("enabled")
                and current.get("control_ready") and current.get("full_robot_ready")
                and current.get("imu_ok") and not current.get("fault_hold")
                and not current.get("last_error") and tilt(current) < 15
                and all(abs(v) < 1e-6 for v in current.get("command", [1]))), "Need steady, upright, already-enabled HOLD"
            motion_started = True
            post("/api/mode", {"mode": "policy"})
        capture(3., guarded=args.execute)
        first, latest = rows[0]["status"], rows[-1]["status"]
        elapsed = (rows[-1]["response_end_ns"]-rows[0]["response_end_ns"])/1e9
        unique_rate = len({r["status"].get("mcu_seq") for r in rows})/elapsed
        event("baseline_quality", unique_feedback_hz=unique_rate,
              missed_loops_delta=latest["loop_missed"]-first["loop_missed"])
        if args.execute and not aborted:
            ready = (latest.get("mode") == "policy" and latest.get("enabled")
                and latest.get("control_ready") and latest.get("imu_ok")
                and latest.get("full_robot_ready") and not latest.get("missing_joint_ids")
                and not latest.get("fault_hold") and not latest.get("last_error")
                and latest.get("recovery", {}).get("phase") == "walk"
                and latest.get("sitstand", {}).get("phase") == ("sit" if args.stand_only else "idle")
                and max(tilt(r["status"]) for r in recent) < (25 if args.stand_only else 15)
                and latest.get("battery", {}).get("phase", "normal") == "normal"
                and not latest.get("battery", {}).get("low", False)
                and all(abs(v) < 1e-6 for v in latest.get("command", [1]))
                and unique_rate >= 25
                and latest["loop_missed"]-first["loop_missed"] <= 15)
            if args.stand_only:
                ready = ready and all(
                    dict(zip(r["status"]["motors"], r["status"]["angles"])).get(13, 0.) > 45
                    and dict(zip(r["status"]["motors"], r["status"]["angles"])).get(23, 0.) < -45
                    and math.sqrt(sum(v*v for v in r["status"]["gyro_corrected"])) < 20
                    for r in recent)
            if not ready:
                event("preflight_rejected", message="Readiness or logging-quality check failed; no motion sent")
            elif args.stand_only:
                motion_started = True
                stage = "stand"
                post("/api/sitstand", {"action": "stand"})
                capture(5., guarded=True)
            else:
                motion_started = True
                stage = "sit"
                post("/api/sitstand", {"action": "sit"})
                if capture(5., guarded=True):
                    last = rows[-1]["status"]
                    stable = (last.get("sitstand", {}).get("phase") == "sit"
                              and max(tilt(r["status"]) for r in recent) < 25
                              and max(math.sqrt(sum(v*v for v in r["status"]["gyro_corrected"]))
                                      for r in recent) < 20)
                    measured = dict(zip(last.get("motors", []), last.get("angles", [])))
                    seated = measured.get(13, 0.) > 45 and measured.get(23, 0.) < -45
                    if stable and seated:
                        stage = "stand"
                        post("/api/sitstand", {"action": "stand"})
                        capture(5., guarded=True)
                    else:
                        still_standing = (tilt(last) < 15 and abs(measured.get(13, 90.)) < 20
                                          and abs(measured.get(23, 90.)) < 20)
                        if still_standing:
                            aborted = True
                            event("sit_not_reached", reason="Measured knees stayed extended; stand withheld; restoring standing HOLD")
                            post("/api/mode", {"mode": "hold"})
                            restored_hold = True
                        else:
                            stop("Measured seated state did not settle; stand command withheld")
        if aborted:
            stage = "after_abort"
            capture(1., guarded=restored_hold)
    except Exception as exc:
        event("exception", error=str(exc))
        if motion_started and not aborted:
            stop("Recording/control request failed during motion")
    finally:
        connection.close()
        status_file.close()
        events_file.close()
        summary = {"target_hz": args.hz, "execute_requested": args.execute,
            "stand_only": args.stand_only,
            "motion_started": motion_started, "aborted": aborted, "samples": len(rows),
            "elapsed_s": time.monotonic()-started,
            "limitations": ["HTTP snapshots, not native inference/feedback event logging.",
                "Exact actor observation, raw ONNX action, and policy input frame IDs unavailable.",
                "No physical video or support-contact sensor is captured."]}
        if len(rows) > 1:
            duration = (rows[-1]["response_end_ns"]-rows[0]["response_end_ns"])/1e9
            summary.update(unique_mcu_frames=len({r["status"].get("mcu_seq") for r in rows}),
                sample_hz=(len(rows)-1)/duration,
                unique_feedback_hz=len({r["status"].get("mcu_seq") for r in rows})/duration,
                median_http_roundtrip_ms=statistics.median((r["response_end_ns"]-r["request_start_ns"])/1e6 for r in rows),
                peak_filtered_tilt_deg=max(tilt(r["status"]) for r in rows),
                final_mode=rows[-1]["status"].get("mode"),
                final_enabled=rows[-1]["status"].get("enabled"))
        (args.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
