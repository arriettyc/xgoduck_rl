#!/usr/bin/env bash
# One recovered SitStand actor, joint Adam warm-up, W&B and private HF saves.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MUJOCO_GL=egl
exec .venv/bin/train Mjlab-SitStand-Flat-XgoDuck-FineTune \
  --video True --video-length 500 --video-interval 2400 "$@"
