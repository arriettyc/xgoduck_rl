"""SitStand warm start with a fresh Adam optimizer and shared LR warm-up."""

from copy import deepcopy
from dataclasses import dataclass, fields
from pathlib import Path
import math

import torch
from rsl_rl.algorithms import PPO

from mjlab_microduck.actor_recovery import load_recovered_warm_start
from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg
from mjlab_microduck.tasks.xgoduck_rl_cfg import PrivateCheckpointRunnerCfg


class WarmupPPO(PPO):
    """Ramp Adam learning rates for joint actor/critic updates."""

    def __init__(self, *args, warmup_iterations=100, critic_learning_rate=None,
                 freeze_actor_normalization=True, **kwargs):
        if kwargs.get("schedule") != "fixed" or kwargs.get("optimizer", "adam") != "adam":
            raise ValueError("Optimizer warm-up requires fixed-schedule Adam")
        if warmup_iterations < 2:
            raise ValueError("Warm-up needs at least two iterations")
        super().__init__(*args, **kwargs)
        self.peak_learning_rate = self.learning_rate
        if not math.isfinite(self.peak_learning_rate) or self.peak_learning_rate <= 0:
            raise ValueError("Peak learning rate must be finite and positive")
        self.critic_learning_rate = critic_learning_rate
        self.freeze_actor_normalization = freeze_actor_normalization
        if critic_learning_rate is not None:
            if not math.isfinite(critic_learning_rate) or critic_learning_rate <= 0:
                raise ValueError("Critic learning rate must be finite and positive")
            self.optimizer = torch.optim.Adam([
                {"params": self.actor.parameters(), "lr_scale": 1.},
                {"params": self.critic.parameters(), "lr_scale": critic_learning_rate / self.peak_learning_rate},
            ], lr=self.peak_learning_rate)
        self.warmup_iterations = warmup_iterations
        self.completed_updates = 0
        self._set_learning_rate()

    def _set_learning_rate(self):
        fraction = min(self.completed_updates / (self.warmup_iterations - 1), 1.0)
        self.learning_rate = self.peak_learning_rate * fraction
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate * group.get("lr_scale", 1.)

    def update(self):
        # The first update has LR zero: Adam still accumulates its moments.
        self._set_learning_rate()
        result = super().update()
        # Fixed LR disables upstream adaptive-KL reporting. Keep drift/value-fit
        # diagnostics on a bounded sample of this rollout, without changing LR.
        with torch.no_grad():
            observations = self.storage.observations.flatten(0, 1)
            count = observations.batch_size[0]
            indices = torch.linspace(0, count - 1, min(count, 4096), device=self.device).long()
            batch = observations[indices]
            old = tuple(p.flatten(0, 1)[indices] for p in self.storage.distribution_params)
            self.actor(batch, stochastic_output=True)
            result["policy_kl"] = self.actor.get_kl_divergence(
                old, self.actor.output_distribution_params).mean().item()
            returns = self.storage.returns.flatten(0, 1)[indices]
            error = returns - self.critic(batch)
            result["critic_explained_variance"] = (
                1 - error.var(correction=0) / returns.var(correction=0).clamp_min(1e-8)).item()
        if not all(math.isfinite(value) for value in result.values()):
            raise FloatingPointError(f"Nonfinite PPO diagnostics: {result}")
        if self.critic_learning_rate is not None:
            result["critic_learning_rate"] = self.optimizer.param_groups[1]["lr"]
        self.completed_updates += 1
        return result

    def save(self):
        result = super().save()
        result["optimizer_warmup"] = {
            "completed_updates": self.completed_updates,
            "iterations": self.warmup_iterations,
            "peak_learning_rate": self.peak_learning_rate,
            "critic_learning_rate": self.critic_learning_rate,
            "freeze_actor_normalization": self.freeze_actor_normalization,
        }
        return result

    def load(self, checkpoint, load_cfg=None, strict=True):
        state = checkpoint.get("optimizer_warmup")
        if state is None:
            if (checkpoint.get("infos") or {}).get("kind") != "sitstand_1250_actor_microduck_critic_warm_start":
                raise ValueError("Expected a recovered warm start or a scheduled training checkpoint")
        elif (state["iterations"] != self.warmup_iterations
              or not math.isclose(state["peak_learning_rate"], self.peak_learning_rate)
              or state.get("critic_learning_rate") != self.critic_learning_rate
              or state.get("freeze_actor_normalization", True) != self.freeze_actor_normalization
              or state["completed_updates"] < 0):
            raise ValueError("Resume must preserve the saved warm-up schedule")
        restore_iteration = super().load(checkpoint, load_cfg, strict)
        if restore_iteration and state is not None:
            self.completed_updates = state["completed_updates"]
        self.actor.obs_normalizer.until = 0 if self.freeze_actor_normalization else None
        self._set_learning_rate()
        return restore_iteration


class SitStandFineTuneRunner(MicroduckOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        self.warm_start_info = None
        self._training_initialized = False

    def initialize_warm_start(self):
        if self._training_initialized or self.alg.completed_updates:
            raise ValueError("Warm start only initializes a fresh runner")
        self.warm_start_info = load_recovered_warm_start(
            self.alg, Path(self.cfg["warm_start_checkpoint"]))
        self.alg._set_learning_rate()
        self._training_initialized = True
        print("[FineTune] Loaded recovered 1250 actor + Microduck critic; fresh Adam, joint LR warm-up.")

    def save(self, path, infos=None):
        # Both the filename and saved progress count completed adaptation updates.
        self.current_learning_iteration = self.alg.completed_updates
        path = str(Path(path).with_name(f"model_1250_{self.alg.completed_updates}.pt"))
        super().save(path, {**(infos or {}), "warm_start": self.warm_start_info,
                           "actor_normalizer_until": 0, "source_actor_iteration": 1250})

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        checkpoint = torch.load(path, map_location=map_location or self.device, weights_only=True)
        if load_cfg == {"actor": True}:  # Standard mjlab play/evaluation path.
            self.alg.actor.load_state_dict(checkpoint["actor_state_dict"], strict=strict)
            self.alg.actor.obs_normalizer.until = 0
            return checkpoint.get("infos")
        if load_cfg is not None:
            raise ValueError("Use full training resume or actor-only inference loading")
        if "optimizer_warmup" not in checkpoint:
            raise ValueError("Use warm_start_checkpoint, not resume, for recovered initialization")
        self.alg.load(checkpoint, strict=strict)
        self.current_learning_iteration = self.alg.completed_updates
        info = checkpoint["infos"]
        self.warm_start_info = info["warm_start"]
        self.env.unwrapped.common_step_counter = info["env_state"]["common_step_counter"]
        self._training_initialized = True
        return info

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if not self._training_initialized:
            if self.cfg.get("resume"):
                raise ValueError("Load the training checkpoint before resuming")
            self.initialize_warm_start()
        self.current_learning_iteration = self.alg.completed_updates
        # Keep the initial transition aligned with its starting pose/command.
        return super().learn(num_learning_iterations, init_at_random_ep_len=False)


@dataclass
class WarmupPpoCfg(PpoWithSymmetryCfg):
    warmup_iterations: int = 100


@dataclass
class SitStandFineTuneCfg(PrivateCheckpointRunnerCfg):
    warm_start_checkpoint: str = (
        "logs/warm_starts/sitstand1250_microduckcritic_1130/"
        "recovered_actor1250_microduckcritic2250.pt")


def fine_tune_rl_cfg(base):
    cfg = SitStandFineTuneCfg(**{f.name: deepcopy(getattr(base, f.name)) for f in fields(base)})
    cfg.algorithm = WarmupPpoCfg(**{
        f.name: deepcopy(getattr(base.algorithm, f.name)) for f in fields(base.algorithm)})
    cfg.algorithm.class_name = "mjlab_microduck.tasks.fine_tuning:WarmupPPO"
    cfg.algorithm.learning_rate = 5e-5
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.optimizer = "adam"
    cfg.algorithm.entropy_coef = 0.003
    cfg.actor.distribution_cfg["init_std"] = 0.2
    cfg.max_iterations = 1749
    cfg.save_interval = 100
    cfg.experiment_name = "xgoduck_sitstand_finetune"
    cfg.run_name = "actor1250_adam_warmup"
    return cfg
