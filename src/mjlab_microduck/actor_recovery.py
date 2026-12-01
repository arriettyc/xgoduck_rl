"""Recover the pinned SitStand actor and load an explicitly fresh PPO warm start.

ONNX exports contain inference statistics, not their sample count or exploration
state. Reconstructed actor normalization must remain frozen until deliberately
adapted; its reconstructed variance is not an original training statistic.
"""
from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np
import onnx
from onnx import numpy_helper
import torch

SITSTAND_1250_SHA256 = "0edc351836a1c7e78728bac37d69f1108d0ee14277f5f85da6fe7ade988f949d"


def recover_actor(actor, onnx_path: Path, initial_std: float = .2):
    """Fill an rsl_rl MLPModel from this specific, validated ONNX graph."""
    if hashlib.sha256(onnx_path.read_bytes()).hexdigest() != SITSTAND_1250_SHA256:
        raise ValueError("Expected the installed 1250-derived actor; refusing another ONNX")
    if not np.isfinite(initial_std) or initial_std <= 0:
        raise ValueError("Exploration standard deviation must be finite and positive")
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    nodes = list(model.graph.node)
    if [n.op_type for n in nodes] != ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]:
        raise ValueError("Unexpected graph structure")
    arrays = {v.name: numpy_helper.to_array(v).copy() for v in model.graph.initializer}
    current = model.graph.input[0].name
    if list(nodes[0].input) != [current, "obs_normalizer._mean"]:
        raise ValueError("Unexpected normalization subtraction")
    if nodes[1].input[0] != nodes[0].output[0] or nodes[1].input[1] not in arrays:
        raise ValueError("Unexpected normalization divisor")
    current = nodes[1].output[0]
    for number, idx in enumerate((0, 2, 4, 6)):
        node = nodes[2+2*number]
        if list(node.input) != [current, f"mlp.{idx}.weight", f"mlp.{idx}.bias"]:
            raise ValueError("Unexpected layer connectivity")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("transB", 0) != 1 or attrs.get("transA", 0) != 0 or attrs.get("alpha", 1.) != 1. or attrs.get("beta", 1.) != 1.:
            raise ValueError("Unsupported Gemm convention")
        current = node.output[0]
        if number < 3:
            elu = nodes[3+2*number]
            if list(elu.input) != [current] or any(a.name != "alpha" or onnx.helper.get_attribute_value(a) != 1. for a in elu.attribute):
                raise ValueError("Unexpected ELU convention")
            current = elu.output[0]
    if current != model.graph.output[0].name:
        raise ValueError("Unexpected output")
    state = actor.state_dict()
    for idx in (0, 2, 4, 6):
        for suffix in ("weight", "bias"):
            name = f"mlp.{idx}.{suffix}"
            tensor = torch.from_numpy(arrays[name])
            if tensor.shape != state[name].shape or tensor.dtype != state[name].dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid actor tensor: {name}")
            state[name] = tensor
    mean = torch.from_numpy(arrays["obs_normalizer._mean"])
    divisor = torch.from_numpy(arrays[nodes[1].input[1]])
    normalizer = actor.obs_normalizer
    std = divisor - normalizer.eps
    if mean.shape != (1, 61) or divisor.shape != mean.shape or not torch.isfinite(mean).all() or not torch.isfinite(divisor).all() or (divisor <= 0).any() or (std < 0).any():
        raise ValueError("Invalid normalization tensors")
    state.update({"obs_normalizer._mean": mean, "obs_normalizer._std": std,
                  "obs_normalizer._var": std.square(),
                  "obs_normalizer.count": torch.tensor(0, dtype=torch.long)})
    if "distribution.std_param" not in state:
        raise ValueError("Expected scalar-parameterized Gaussian exploration")
    state["distribution.std_param"] = torch.full_like(state["distribution.std_param"], initial_std)
    actor.load_state_dict(state, strict=True)
    # until is not in state_dict: every loader must explicitly restore this rule.
    normalizer.until = 0
    return {p.key: p.value for p in model.metadata_props}


def load_recovered_warm_start(algorithm, path: Path):
    """Safe-load actor + borrowed critic + empty optimizer; no runner.load().

    Call only on a newly constructed algorithm/runner. The caller must keep
    runner iteration and environment/curriculum counters at zero. This helper
    restores the required frozen-normalization behavior absent from state_dict.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    info = checkpoint.get("infos", {})
    if info.get("kind") != "sitstand_1250_actor_microduck_critic_warm_start":
        raise ValueError("Not a recovered SitStand warm-start checkpoint")
    if checkpoint["iter"] != 0 or checkpoint["optimizer_state_dict"]["state"]:
        raise ValueError("Warm-start optimizer and progress must be fresh")
    algorithm.load(checkpoint, {"actor": True, "critic": True, "optimizer": True,
                               "iteration": False, "rnd": False}, strict=True)
    algorithm.actor.obs_normalizer.until = 0
    algorithm.learning_rate = algorithm.optimizer.param_groups[0]["lr"]
    return info
