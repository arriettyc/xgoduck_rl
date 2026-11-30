"""Prepare an audited logging-only overlay for the installed 3f9db11c runtime.

Writes candidate files and a unified diff locally. Does not deploy, restart,
send motor commands, or alter the provided source directory.
"""

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import shutil


EXPECTED = {
    "controller.py": "04f330398a43e0e0ae22605c0d204b37ca8efcc1d10e89f76a709d168c5f2129",
    "policy.py": "6c576113c2b545b8aba66e02516dbf785ffcc5174bbe42e9cb72c0a6bc9d6251",
    "rl_core.py": "11aac0dfba063e9c7d4041e240d0de82ef0b67c2894ca23d3fb35d11416e6270",
    "wire.py": "c662d7aa561bbe908d26079646652dfd95eff92fcb51b7a9edc4ca81e4956d89",
}


def instrument(source):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("Runtime logging anchor is missing or ambiguous: "+old[:80])
        source = source.replace(old, new, 1)

    replace("from wire import *\n", "from wire import *\nfrom native_policy_trace import NativePolicyTrace, directory\nNATIVE_TRACE = NativePolicyTrace(directory())\n")
    anchor = "            self.received += 1; self.rx_times.append(now)\n"
    replace(anchor, anchor+"""            if NATIVE_TRACE.active:
                NATIVE_TRACE.emit('feedback', dict(feedback=fb,
                    mode=self.mode, sitstand_phase=self.sitstand_phase,
                    filtered={k: tuple(v) if isinstance(v, list) else v
                              for k, v in self.filtered.items()},
                    voltage_packet=dict(self.voltage_packet) if self.voltage_packet else None))
""")
    anchor = "            exclusive = mode in EXCLUSIVE_MODES\n"
    replace(anchor, anchor+"""            trace_context = None
            if NATIVE_TRACE.active:
                trace_context = dict(input_mcu_seq=fb.seq if fb else None,
                    input_mcu_sample_us=fb.sample_us if fb else None,
                    input_imu_us=fb.imu_us if fb else None,
                    mode=mode, generation=generation, recovery_phase=phase,
                    sitstand_phase=self.sitstand_phase, reset_action_history=reset_policy,
                    preparation=self.action_preparation is not None)
""")
    anchor = "                target = selected.action_to_deg(action)\n"
    replace(anchor, anchor+"""                if trace_context is not None and NATIVE_TRACE.active:
                    NATIVE_TRACE.emit('inference', dict(trace_context,
                        policy=selected.file, begin_monotonic_ns=int(begin*1e9),
                        end_monotonic_ns=time.monotonic_ns(),
                        observation=selected._obs.copy(), raw_action=selected.prev_action.copy(),
                        filtered_action=action.copy(), target_deg=tuple(target),
                        home_deg=selected.home_deg.copy(), action_scale=selected.action_scale,
                        alpha_leg=selected.action_alpha, alpha_head=selected.action_alpha_head))
""")
    anchor = "        self.sent += 1\n"
    replace(anchor, anchor+"""        if NATIVE_TRACE.active:
            NATIVE_TRACE.emit('command', dict(command_seq=self.seq,
                feedback_seq=fb.seq, feedback_sample_us=fb.sample_us,
                command_mode=command_mode, target_deg=tuple(target),
                generation=self.generation, mode=self.mode,
                sitstand_phase=self.sitstand_phase))
""")
    # Provenance includes disarm paths which bypass _send_motion_locked.
    anchor = "        self.bridge.notify('duck_command', encode_command(self.seq, sample, DISARM, self.policy.default_deg))\n"
    if anchor in source:
        replace(anchor, anchor+"""        if NATIVE_TRACE.active:
            NATIVE_TRACE.emit('direct_disarm', dict(command_seq=self.seq, feedback_sample_us=sample))
""")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory containing original runtime Python files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name, digest in EXPECTED.items():
        if hashlib.sha256((args.source/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Installed source differs from audited runtime: "+name)
    args.out.mkdir(parents=True, exist_ok=True)
    original = (args.source/"controller.py").read_text()
    candidate = instrument(original)
    ast.parse(candidate)
    (args.out/"controller.py").write_text(candidate)
    helper = Path(__file__).parent/"runtime_native_diagnostics/native_policy_trace.py"
    ast.parse(helper.read_text())
    shutil.copyfile(helper, args.out/helper.name)
    (args.out/"controller.patch").write_text("".join(difflib.unified_diff(
        original.splitlines(keepends=True), candidate.splitlines(keepends=True),
        fromfile="controller.py.original", tofile="controller.py")))
    manifest = {"runtime_commit": "3f9db11c376030d234c5b1299862211e87b590f1",
        "expected_original_sha256": EXPECTED,
        "candidate_sha256": {n: hashlib.sha256((args.out/n).read_bytes()).hexdigest()
                             for n in ["controller.py", helper.name]},
        "activation": "App restart required; no deployment or restart performed by this preparer.",
        "motion": "No robot-control calls in collector. Existing motion logic is preserved."}
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
