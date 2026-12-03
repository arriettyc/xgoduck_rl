#!/usr/bin/env bash
# Random actor/critic, shared-policy recovery, low battery and HOME head targets.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MUJOCO_GL=egl
exec .venv/bin/train Mjlab-SitStand-Flat-XgoDuck-Scratch \
  --video True --video-length 500 --video-interval 2400 "$@"
