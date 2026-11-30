"""Bounded, opt-in runtime diagnostics. Contains no robot-control calls.

Install alongside controller.py. A worker watches data/native_policy_trace/
control.json. Records stay in RAM while active; JSON is written after stop.
CLI start/stop changes the recorder only, never torque, mode, or policy.
"""

import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
import uuid


def atomic_json(path, value):
    temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False)+"\n")
    temporary.replace(path)


def encode(value):
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(type(value).__name__)


class NativePolicyTrace:
    def __init__(self, directory, *, runtime_dir=None, capacity=8192):
        self.directory = Path(directory)
        self.runtime_dir = Path(runtime_dir or Path(__file__).parent)
        self.capacity = capacity
        self.active = False
        self.dropped = 0
        self.session = None
        self.last_error = None
        self._gate = threading.Lock()
        self._queue = queue.Queue(maxsize=1024)
        self._shutdown = threading.Event()
        self._seen = None
        self._records = []
        self._thread = threading.Thread(target=self._run, name="native-policy-trace", daemon=True)
        self._thread.start()

    def emit(self, kind, payload):
        """Producers never wait for queue space, file I/O, or JSON encoding."""
        if not self.active:
            return
        # Only the tiny in-memory enqueue/activation section is serialized.
        # Brief producer contention must not discard otherwise healthy frames.
        self._gate.acquire()
        try:
            if self.active:
                self._queue.put_nowait((self.session, time.monotonic_ns(), kind, payload))
        except Exception:
            self.dropped += 1
        finally:
            self._gate.release()

    def _status(self, **extra):
        atomic_json(self.directory/"status.json", {
            "active": self.active, "session": self.session,
            "buffered_events": len(self._records), "dropped_events": self.dropped,
            "last_error": self.last_error, **extra})

    def _start(self, request):
        if self.active:
            raise ValueError("A recording is already active; stop it before starting another")
        session = request["request_id"]
        if not isinstance(session, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session):
            raise ValueError("Invalid recording ID")
        seconds = float(request.get("seconds", 30.))
        if not math.isfinite(seconds) or not 1 <= seconds <= 30:
            raise ValueError("Duration must be 1–30 seconds")
        if (self.directory/(session+".jsonl")).exists():
            raise ValueError("Recording already exists; use a new ID")
        hashes = {}
        for name in ("controller.py", "policy.py", "rl_core.py", "wire.py",
                     "native_policy_trace.py", "xgoduck_sitstand.onnx", "xgoduck_walk.onnx"):
            path = self.runtime_dir/name
            if path.is_file():
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with self._gate:
            self.session = session
            self.dropped = 0
            self.last_error = None
            self._records = []
            self._header = {"kind": "metadata", "schema": 1, "session": session,
                "host_wall_ns": time.time_ns(), "host_monotonic_ns": time.monotonic_ns(),
                "seconds": seconds, "sha256": hashes,
                "note": "One host monotonic clock. MCU times remain separate; use frame IDs to align."}
            self._deadline = time.monotonic()+seconds
            self.active = True
        self._status()

    def _drain(self):
        while True:
            try:
                session, timestamp, kind, payload = self._queue.get_nowait()
            except queue.Empty:
                return
            if session == self.session:
                if len(self._records) < self.capacity:
                    self._records.append({"kind": kind, "host_monotonic_ns": timestamp, **payload})
                else:
                    self.dropped += 1

    def _finish(self, reason):
        with self._gate:
            self.active = False
        self._drain()
        path = self.directory/(self.session+".jsonl")
        temporary = path.with_suffix(".jsonl.tmp")
        footer = {"kind": "footer", "reason": reason,
            "host_monotonic_ns": time.monotonic_ns(), "events": len(self._records),
            "dropped_events": self.dropped}
        with temporary.open("w") as stream:
            for row in [self._header, *self._records, footer]:
                stream.write(json.dumps(row, default=encode, allow_nan=False)+"\n")
        temporary.replace(path)
        self._status(path=str(path), reason=reason)
        self._records.clear()

    def _run(self):
        control = self.directory/"control.json"
        while not self._shutdown.wait(.02):
            try:
                self._drain()
                # Read controls at 5 Hz; no filesystem checks in control threads.
                now = time.monotonic()
                if now >= getattr(self, "_next_poll", 0):
                    self._next_poll = now+.2
                    if control.exists():
                        request = json.loads(control.read_text())
                        if request.get("request_id") != self._seen:
                            self._seen = request["request_id"]
                            if request.get("op") == "start":
                                if self.active:
                                    self._status(rejected_request_id=self._seen,
                                        rejected_reason="Recording already active; stop before starting another")
                                else:
                                    self._start(request)
                            elif request.get("op") == "stop" and self.active:
                                self._finish("requested_stop")
                if self.active and (now >= self._deadline or len(self._records) >= self.capacity):
                    self._finish("duration" if now >= self._deadline else "capacity")
            except Exception as exc:
                with self._gate:
                    self.active = False
                self.last_error = str(exc)
                try:
                    self._status(reason="recorder_error")
                except Exception:
                    pass
        if self.active:
            try:
                self._finish("shutdown")
            except Exception:
                pass

    def close(self):
        self._shutdown.set()
        self._thread.join(timeout=3.)


def directory():
    root = Path(os.environ.get("DUCK_DATA_DIR", Path(__file__).resolve().parents[1]/"data"))
    return root/"native_policy_trace"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("start", "stop", "status"))
    parser.add_argument("--seconds", type=float, default=30.)
    args = parser.parse_args()
    target = directory()
    if args.op == "status":
        status = target/"status.json"
        print(status.read_text() if status.exists() else '{"active": false, "state": "not_started"}')
    else:
        if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 30:
            parser.error("Duration must be 1–30 seconds")
        target.mkdir(parents=True, exist_ok=True)
        request = {"op": args.op, "request_id": uuid.uuid4().hex, "seconds": args.seconds}
        atomic_json(target/"control.json", request)
        print(json.dumps(request))
