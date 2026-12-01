"""Exercise capture/control decisions with simulated HTTP and time; no hardware."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import capture_sitstand_hardware as capture


class Clock:
    def __init__(self): self.t = 1000.
    def monotonic(self): return self.t
    def monotonic_ns(self): return round(self.t*1e9)
    def sleep(self, seconds): self.t += max(0., seconds)


class Robot:
    def __init__(self, clock, *, sits=False, falls=False, mode="hold", phase="idle", battery_phase="normal"):
        self.clock, self.sits, self.falls = clock, sits, falls
        self.mode, self.phase, self.seq = mode, phase, 0
        self.battery_phase = battery_phase
        self.posts = []

    def status(self):
        self.seq += 1
        angles = [0.]*15
        if self.sits and self.phase == "sit":angles[3], angles[8] = 75., -75.
        falling = self.falls and self.phase == "stand"
        return dict(mode=self.mode, enabled=self.mode!="off", control_ready=True,
            full_robot_ready=True, imu_ok=True, fault_hold=False, last_error="",
            command=[0.,0.,0.], gravity=[.9,0.,-.4] if falling else [0.,0.,-1.],
            gyro_corrected=[0.,0.,0.], missing_joint_ids=[], feedback_age_ms=1.,
            recovery={"phase":"walk"}, sitstand={"phase":self.phase}, loop_missed=0,
            battery={"phase":self.battery_phase,"low":self.battery_phase!="normal"},
            mcu_seq=self.seq, motors=[10,11,12,13,14,20,21,22,23,24,30,31,32,33,34], angles=angles)

    def connection(self, *_args, **_kwargs):
        robot = self
        class Connection:
            def request(self, method, path, body=None, **_kw):
                robot.clock.t += .002
                if method == "GET":
                    self.data = {"version":"0.3.6"} if path.endswith("version") else robot.status()
                else:
                    payload = json.loads(body);robot.posts.append((path,payload))
                    if path.endswith("/mode"):
                        robot.mode = payload["mode"]
                        if robot.mode == "off":robot.phase = "idle"
                    else:robot.phase = payload["action"]
                    self.data = {"ok":True}
            def getresponse(self):
                data = self.data
                class Response:
                    status = 200
                    def read(self):return json.dumps(data).encode()
                return Response()
            def close(self):pass
        return Connection()


class CaptureFlowTest(unittest.TestCase):
    def run_case(self, *, execute=True, stand_only=False, **kwargs):
        clock = Clock();robot = Robot(clock, **kwargs)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"run"
            argv = ["capture", "--base-url", "http://fake", "--out", str(output)]
            if execute:argv += ["--execute", "--stand-only" if stand_only else "--from-hold"]
            with patch("sys.argv",argv), patch.object(capture.http.client,"HTTPConnection",robot.connection), \
                 patch.object(capture.time,"monotonic",clock.monotonic), \
                 patch.object(capture.time,"monotonic_ns",clock.monotonic_ns), \
                 patch.object(capture.time,"sleep",clock.sleep), redirect_stdout(io.StringIO()):
                capture.main()
            summary = json.loads((output/"summary.json").read_text())
        return robot, summary

    def test_no_sit_withholds_stand_and_restores_hold(self):
        robot, summary = self.run_case()
        self.assertEqual(robot.posts, [("/api/mode",{"mode":"policy"}),
            ("/api/sitstand",{"action":"sit"}), ("/api/mode",{"mode":"hold"})])
        self.assertTrue(summary["aborted"])
        self.assertEqual(summary["final_mode"], "hold")

    def test_seated_attempt_stands_and_fall_disarms(self):
        robot, summary = self.run_case(sits=True, falls=True)
        self.assertIn(("/api/sitstand",{"action":"stand"}),robot.posts)
        self.assertEqual(robot.posts[-1],("/api/mode",{"mode":"off"}))
        self.assertEqual(summary["final_mode"],"off")
        self.assertFalse(summary["final_enabled"])

    def test_read_only_sends_no_posts(self):
        robot, _ = self.run_case(execute=False)
        self.assertEqual(robot.posts, [])

    def test_from_hold_rejects_disabled_robot_without_enabling(self):
        robot, summary = self.run_case(mode="off")
        self.assertEqual(robot.posts, [])
        self.assertFalse(summary["motion_started"])

    def test_stand_only_sends_one_stand_and_no_sit(self):
        robot, summary = self.run_case(stand_only=True, mode="policy", phase="sit", sits=True, falls=True)
        self.assertEqual(robot.posts, [("/api/sitstand", {"action":"stand"}),
            ("/api/mode", {"mode":"off"})])
        self.assertTrue(summary["stand_only"])

    def test_stand_only_rejects_extended_knees(self):
        robot, summary = self.run_case(stand_only=True, mode="policy", phase="sit")
        self.assertEqual(robot.posts, [])
        self.assertFalse(summary["motion_started"])

    def test_stand_only_does_not_bypass_battery_warning(self):
        robot, summary = self.run_case(stand_only=True, mode="policy", phase="sit",
            sits=True, battery_phase="warning")
        self.assertEqual(robot.posts, [])
        self.assertFalse(summary["motion_started"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
