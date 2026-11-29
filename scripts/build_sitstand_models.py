"""Export nominal and head-CoM MuJoCo scenes plus an auditable manifest.

Standalone XML retains the original companion position actuators for viewing.
Policy simulation/training must use mjlab + BAM, as the sweep does; bare XML PD
is not a deployment-fidelity controller.
"""

import argparse
from itertools import product
import json
import os
from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import mjlab  # Initialize registered packages before importing robot constants.
from mjlab_microduck.robot.xgoduck_com import (
    describe_head_com, HEAD_BODY, REFERENCE_HEAD_JOINTS, load_runtime_profile,
    runtime_home_keyframe,
)
from mjlab_microduck.robot.xgoduck_constants import (
    get_sitstand_variant_spec, XGODUCK_GETUP_COLLISION,
)
from mjlab_microduck.robot.xgoduck_mass_calibration import SITSTAND_MASS_CALIBRATION


RUNTIME_PROFILE = SITSTAND_MASS_CALIBRATION.parent / "sitstand_runtime_profile.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("model_variants/xgoduck_sitstand_1128"))
    p.add_argument("--grid-mm", nargs="+", type=float, default=[-10, -5, 0, 5, 10])
    args = p.parse_args()
    if not args.grid_mm or not np.isfinite(args.grid_mm).all():
        raise ValueError("Grid must contain finite millimetre offsets")
    args.out.mkdir(parents=True, exist_ok=True)
    runtime = load_runtime_profile()
    manifest = {
        "schema": 1, "variant_body": HEAD_BODY,
        "offset_frame": "torso XYZ at the reference head pose; +X forward, +Y left, +Z up",
        "reference_head_joint_rad": REFERENCE_HEAD_JOINTS,
        "calibration": json.loads(SITSTAND_MASS_CALIBRATION.read_text()),
        "runtime": runtime,
        "controller_note": "XML has companion PD only. Use mjlab/BAM for policy rollouts/training.",
        "nominal": describe_head_com(get_sitstand_variant_spec()),
        "uncertainties": ["Head CoM/inertia and battery allocation remain estimates.",
                          "Firmware D behavior and sensor-to-torso alignment are not identified.",
                          "No sensor calibration or physical robot setting is changed by this build."],
        "variants": [],
    }
    for x, z in product(sorted(set(args.grid_mm + [0.])), repeat=2):
        offset = (x/1000, 0., z/1000)
        spec = get_sitstand_variant_spec(offset)
        description = describe_head_com(spec)
        XGODUCK_GETUP_COLLISION.edit_spec(spec)
        for name in ("left_foot_collision", "right_foot_collision"):
            spec.geom(name).friction[0] = .5
        spec.option.timestep = .005
        spec.option.iterations = 30
        spec.option.ls_iterations = 50
        spec.meshdir = os.path.relpath(SITSTAND_MASS_CALIBRATION.parent / "assets", args.out)
        spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                size=[2., 2., .1], contype=1, conaffinity=1,
                                friction=[.5, .005, .0001], rgba=[.65, .68, .7, 1.])
        spec.worldbody.add_light(pos=[0, -1, 1], dir=[0, 1, -1])
        # MjSpec resolves relative meshes against its original source directory
        # while building; serialize then compile from the actual export path.
        filename = "nominal_scene.xml" if x == z == 0 else f"head_x{x:+g}_z{z:+g}mm.xml"
        path = args.out / filename
        # Keyframe creation uses absolute mesh lookup until serialization.
        relative_meshdir = spec.meshdir
        spec.meshdir = str(SITSTAND_MASS_CALIBRATION.parent / "assets")
        qpos, ctrl = runtime_home_keyframe(spec, runtime)
        spec.add_key(name="installed_runtime_home", qpos=qpos, ctrl=ctrl)
        # to_xml() compiles internally, so keep absolute lookup there and
        # rewrite the serialized compiler path relative to the output file.
        tree = ET.fromstring(spec.to_xml())
        tree.find("compiler").set("meshdir", relative_meshdir)
        path.write_text(ET.tostring(tree, encoding="unicode")+"\n")
        exported = mujoco.MjModel.from_xml_path(str(path.resolve()))
        if not np.isclose(exported.body_mass.sum(), .870):
            raise ValueError(f"Incorrect exported mass for {path}")
        manifest["variants"].append({"file": filename, "head_offset_trunk_mm": [x, 0., z],
                                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                      **description})
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Built {len(manifest['variants'])} compiled model variants in {args.out}")
    print("Nominal:", json.dumps(manifest["nominal"], indent=2))


if __name__ == "__main__":
    main()
