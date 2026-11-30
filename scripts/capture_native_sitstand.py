"""Arm native logging immediately before capture; default is read-only.

--execute explicitly enables the guarded sit/stand child recorder. SSH only
controls/copies the diagnostic logger. No automatic retries of robot motion.
"""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--ssh", required=True, help="user@robot")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--known-hosts", type=Path)
    parser.add_argument("--container", default="xgo-duck-0-3-6-main-1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--from-hold", action="store_true")
    parser.add_argument("--stand-only", action="store_true")
    args = parser.parse_args()
    if args.from_hold and not args.execute:
        parser.error("--from-hold requires --execute")
    if args.stand_only and (not args.execute or args.from_hold):
        parser.error("--stand-only requires --execute and cannot use --from-hold")
    args.out.mkdir(parents=True, exist_ok=False)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "-o", "StrictHostKeyChecking=yes"]
    if args.identity:ssh += ["-i", str(args.identity), "-o", "IdentitiesOnly=yes"]
    if args.known_hosts:ssh += ["-o", "UserKnownHostsFile="+str(args.known_hosts)]
    ssh.append(args.ssh)

    def remote(command, *, output=None):
        result = subprocess.run(ssh+[shlex.join(command)], stdout=output or subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=6)
        if result.returncode:raise RuntimeError(result.stderr.decode())
        return result.stdout

    def logger(op, *extra):
        return json.loads(remote(["docker", "exec", args.container, "python3",
            "/app/python/native_policy_trace.py", op, *extra]))

    if logger("status").get("active"):
        raise RuntimeError("Another native recording is active; refusing to interrupt it")
    request = logger("start", "--seconds", "30")
    (args.out/"native-request.json").write_text(json.dumps(request)+"\n")
    child_started = False
    try:
        deadline = time.monotonic()+4
        while time.monotonic()<deadline:
            state = logger("status")
            if state.get("active") and state.get("session") == request["request_id"]:break
            time.sleep(.1)
        else:raise RuntimeError("Native recorder did not activate; no robot action sent")
        # No user/tool pause between arming and starting the bounded <=24 s child.
        command = [sys.executable, str(Path(__file__).with_name("capture_sitstand_hardware.py")),
            "--base-url", args.base_url, "--out", str(args.out/"http")]
        if args.execute:command.append("--execute")
        if args.from_hold:command.append("--from-hold")
        if args.stand_only:command.append("--stand-only")
        with (args.out/"console.log").open("w") as stream:
            child_started = True
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=24, check=True)
    except Exception:
        if args.execute and child_started:
            stop = urllib.request.Request(args.base_url.rstrip("/")+"/api/mode",
                data=b'{"mode":"off"}', headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(stop, timeout=3) as response:response.read()
        raise
    finally:
        logger("stop")
    deadline = time.monotonic()+6
    while time.monotonic()<deadline:
        state = logger("status")
        if not state["active"] and state.get("session")==request["request_id"] and state.get("path"):break
        time.sleep(.1)
    else:raise RuntimeError("Native recording did not finish")
    path = state["path"]
    expected = "/app/data/native_policy_trace/"+request["request_id"]+".jsonl"
    if path != expected:raise RuntimeError("Unexpected recorder output path")
    with (args.out/"native.jsonl").open("wb") as stream:
        remote(["docker", "exec", args.container, "cat", path], output=stream)
    records = [json.loads(line) for line in (args.out/"native.jsonl").read_text().splitlines()]
    feedback = {r["feedback"]["seq"] for r in records if r["kind"]=="feedback"}
    http = [json.loads(line) for line in (args.out/"http/status.jsonl").read_text().splitlines()]
    missing = [r["status"]["mcu_seq"] for r in http if r["status"]["mcu_seq"] not in feedback]
    report = {"request":request,"logger":state,"http_samples":len(http),
        "http_frames_missing_from_native":missing,"complete_native_coverage":not missing,
        "execute_requested":args.execute}
    (args.out/"coverage.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    assert records[-1]["dropped_events"]==0 and not missing,"Incomplete native coverage; do not treat as a full trial"


if __name__=="__main__":
    main()
