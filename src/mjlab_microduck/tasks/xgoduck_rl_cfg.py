"""Shared W&B metrics and private HF checkpoint defaults for XGO tasks."""
from copy import deepcopy
from dataclasses import dataclass, fields

from mjlab.rl import RslRlOnPolicyRunnerCfg


@dataclass
class PrivateCheckpointRunnerCfg(RslRlOnPolicyRunnerCfg):
    hf_model_repo: str | None = None


def with_private_checkpoint_upload(cfg, repo_id="arriettyc/microduck"):
    # Preserve nested PPO config types and expose the HF destination to CLI/YAML.
    values = {f.name: deepcopy(getattr(cfg, f.name)) for f in fields(cfg)}
    values.update(logger="wandb", upload_model=False, hf_model_repo=repo_id)
    return PrivateCheckpointRunnerCfg(**values)
