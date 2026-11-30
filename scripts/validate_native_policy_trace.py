"""Offline diagnostics validation; all robot/Bridge I/O is mocked."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from runtime_native_diagnostics.native_policy_trace import NativePolicyTrace, atomic_json


def wait_until(predicate):
    deadline = time.monotonic()+3
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("Timed out waiting for recorder")


class CollectorTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.recorder = NativePolicyTrace(self.path)

    def tearDown(self):
        self.recorder.close()
        self.temp.cleanup()

    def start(self, seconds=5):
        atomic_json(self.path/"control.json", {"op": "start", "request_id": "test", "seconds": seconds})
        wait_until(lambda: self.recorder.active)

    def stop(self):
        atomic_json(self.path/"control.json", {"op": "stop", "request_id": "stop"})
        wait_until(lambda: (self.path/"test.jsonl").exists())
        return [json.loads(line) for line in (self.path/"test.jsonl").read_text().splitlines()]

    def test_disabled_by_default(self):
        self.recorder.emit("inference", {"observation": np.zeros(61)})
        time.sleep(.05)
        self.assertFalse(self.recorder.active)
        self.assertFalse(list(self.path.iterdir()))

    def test_float32_roundtrip_and_no_record_file_during_capture(self):
        self.start()
        original = np.random.default_rng(42).normal(size=61).astype(np.float32)
        self.recorder.emit("inference", {"observation": original.copy(), "raw_action": np.zeros(14, dtype=np.float32)})
        wait_until(lambda: len(self.recorder._records) == 1)
        self.assertFalse(list(self.path.glob("*.jsonl")))
        records = self.stop()
        np.testing.assert_array_equal(np.asarray(records[1]["observation"],dtype=np.float32), original)
        self.assertEqual(records[-1]["events"], 1)
        self.assertEqual(records[-1]["dropped_events"], 0)

    def test_brief_memory_contention_preserves_event(self):
        self.start()
        self.recorder._gate.acquire()
        producer = threading.Thread(target=lambda: self.recorder.emit("sample", {"value": 1}))
        try:
            producer.start()
            time.sleep(.01)
        finally:
            self.recorder._gate.release()
        producer.join(timeout=1)
        self.assertFalse(producer.is_alive())
        records = self.stop()
        self.assertEqual(records[1]["value"], 1)
        self.assertEqual(records[-1]["dropped_events"], 0)

    def test_concurrent_producers_preserve_both_streams(self):
        self.start()
        barrier = threading.Barrier(3)
        def produce(kind):
            barrier.wait()
            for i in range(400):
                self.recorder.emit(kind, {"index": i})
        threads = [threading.Thread(target=produce, args=(kind,)) for kind in ("feedback", "inference")]
        for thread in threads:thread.start()
        barrier.wait()
        for thread in threads:thread.join(timeout=1)
        records = self.stop()
        self.assertEqual(records[-1]["events"], 800)
        self.assertEqual(records[-1]["dropped_events"], 0)
        for kind in ("feedback", "inference"):
            self.assertEqual([r["index"] for r in records if r["kind"] == kind], list(range(400)))

    def test_recording_expires_without_control_or_motion_calls(self):
        self.start(seconds=1)
        wait_until(lambda: (self.path/"test.jsonl").exists())
        self.assertFalse(self.recorder.active)
        records = [json.loads(s) for s in (self.path/"test.jsonl").read_text().splitlines()]
        self.assertEqual(records[-1]["reason"], "duration")

    def test_repeated_start_preserves_active_recording(self):
        self.start()
        self.recorder.emit("sample", {"value": 1})
        atomic_json(self.path/"control.json", {"op": "start", "request_id": "second", "seconds": 5})
        wait_until(lambda: json.loads((self.path/"status.json").read_text()).get("rejected_request_id") == "second")
        self.assertTrue(self.recorder.active)
        self.assertEqual(self.recorder.session, "test")
        records = self.stop()
        self.assertEqual(records[1]["value"], 1)


def load_fixture(root):
    sys.path.insert(0, str(root/"python"))
    spec = importlib.util.spec_from_file_location("runtime_web_control_fixture", root/"tools/test-web-control.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_instrumented_policy(fixture, onnx):
    from policy import Policy
    # The upstream fixture compiles its Controller into an isolated globals map.
    globals_map = fixture.Controller.step.__globals__
    before = globals_map["NATIVE_TRACE"]
    try:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            recorder = NativePolicyTrace(path)
            try:
                cases = []
                for _ in range(2):
                    fixture_case = fixture.WebControlTest()
                    fixture_case.setUp()
                    c = fixture_case.c
                    c.mode = "policy"
                    c.sitstand_phase, c.sitstand_until = "stand", time.monotonic()+100
                    c.policy_needs_reset = True
                    c.feedback.seq = 42
                    policy = Policy()
                    ok, message = policy.load(onnx)
                    if not ok:
                        raise AssertionError(message)
                    c.sitstand_policy = policy
                    cases.append(c)
                globals_map["NATIVE_TRACE"] = SimpleNamespace(active=False)
                cases[0].rx_time = time.monotonic()
                cases[0].step()
                atomic_json(path/"control.json", {"op": "start", "request_id": "parity", "seconds": 5})
                wait_until(lambda: recorder.active)
                globals_map["NATIVE_TRACE"] = recorder
                cases[1].rx_time = time.monotonic()
                cases[1].step()
                atomic_json(path/"control.json", {"op": "stop", "request_id": "stop"})
                wait_until(lambda: (path/"parity.jsonl").exists())
                assert cases[0].bridge.notify.call_args == cases[1].bridge.notify.call_args, "Logging altered command bytes"
                rows = [json.loads(s) for s in (path/"parity.jsonl").read_text().splitlines()]
                inference = next(r for r in rows if r["kind"] == "inference")
                command = next(r for r in rows if r["kind"] == "command")
                assert inference["input_mcu_seq"] == command["feedback_seq"] == 42
                obs = np.asarray(inference["observation"], dtype=np.float32)
                assert obs.shape == (61,) and obs[48] == 0.
                policy = cases[1].sitstand_policy
                raw = policy.session.run(policy._outputs, {policy.in_name:obs.reshape(1,61)})[0][0]
                np.testing.assert_array_equal(raw, np.asarray(inference["raw_action"], dtype=np.float32))
                np.testing.assert_array_equal(obs[34:48], np.zeros(14,dtype=np.float32))
                assert rows[-1]["dropped_events"] == 0
                print("PASS: logging preserves command bytes; exact obs/action float32 ONNX parity and MCU frame identity.")
            finally:
                recorder.close()
    finally:
        globals_map["NATIVE_TRACE"] = before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root",type=Path,required=True)
    parser.add_argument("--onnx",type=Path,required=True)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CollectorTest))
    if not result.wasSuccessful():
        raise SystemExit(1)
    fixture = load_fixture(args.runtime_root.resolve())
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(fixture.WebControlTest))
    if not result.wasSuccessful():
        raise SystemExit(1)
    test_instrumented_policy(fixture,args.onnx.resolve())


if __name__ == "__main__":
    main()
