"""Real GPU integration check; local logs only, no hardware or remote uploads."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.wrappers.video_recorder import VideoRecorder


def parameters(model):
    return {name: value.detach().clone() for name, value in model.named_parameters()}


def changed(before, model):
    return any(not torch.equal(before[name], value) for name, value in model.named_parameters())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("logs/evaluation/finetune_readiness_1201"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    task = "Mjlab-SitStand-Flat-XgoDuck-FineTune"
    cfg = load_env_cfg(task)
    assert load_env_cfg(task, play=True).scene.num_envs == 1
    assert "fallen_heights" not in cfg.events["set_ground_state"].params
    cfg.scene.num_envs = args.num_envs
    cfg.viewer.width, cfg.viewer.height, cfg.viewer.max_extra_envs = 640, 480, 0
    agent = load_rl_cfg(task)
    agent.logger, agent.hf_model_repo, agent.upload_model = "tensorboard", None, False
    env = ManagerBasedRlEnv(cfg, device="cuda:0", render_mode="rgb_array")
    video = VideoRecorder(env, args.out / "videos", step_trigger=lambda step: step == 0,
                          video_length=48, disable_logger=True)
    wrapped = RslRlVecEnvWrapper(video)
    try:
        runner_cls = load_runner_cls(task)
        runner = runner_cls(wrapped, asdict(agent), str(args.out / "initial"), device="cuda:0")
        runner.initialize_warm_start()
        alg = runner.alg
        assert alg.actor.obs_normalizer.until == 0 and not alg.optimizer.state
        actor_before, critic_before = parameters(alg.actor), parameters(alg.critic)
        normalizer = {k: v.clone() for k, v in alg.actor.obs_normalizer.state_dict().items()}
        families = env._finetune_start_family.clone()
        assert all((families == family).any() for family in (0, 1, 2))
        # Independent collision-distance query on actual initial live-model
        # states, rather than reusing the height calculator's mesh arithmetic.
        model = env.sim.mj_model
        floors = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        for family in (1, 2):
            idx = int((families == family).nonzero()[0])
            data = mujoco.MjData(model)
            data.qpos[:] = env.sim.data.qpos[idx].cpu().numpy()
            mujoco.mj_forward(model, data)
            distances = [mujoco.mj_geomDistance(model, data, floor, geom, 1., None)
                         for floor in floors for geom in range(model.ngeom)
                         if model.geom_bodyid[geom] != 0 and (
                             model.geom_contype[geom] & model.geom_conaffinity[floor]
                             or model.geom_contype[floor] & model.geom_conaffinity[geom])]
            assert -1e-5 <= min(distances) <= .005, (family, min(distances))
        cmd = env.command_manager.get_term("twist")
        cmd.compute(env.step_dt)
        assert not cmd.command.any(), "All initial transitions must request Stand"
        runner.learn(1)
        assert alg.completed_updates == 1 and alg.learning_rate == 0
        assert alg.optimizer.state, "Zero-LR update should initialize Adam moments"
        assert not changed(actor_before, alg.actor) and not changed(critic_before, alg.critic)
        runner.learn(1)
        assert alg.completed_updates == 2 and alg.learning_rate > 0
        assert changed(actor_before, alg.actor) and changed(critic_before, alg.critic)
        assert all(torch.equal(normalizer[k], v) for k, v in alg.actor.obs_normalizer.state_dict().items())
        assert all(torch.isfinite(p).all() for p in list(alg.actor.parameters()) + list(alg.critic.parameters()))
        assert not cmd.command[env._finetune_fallen_start].any()
        action = env.action_manager.get_term("joint_pos")
        assert torch.equal(action._raw_actions, env.action_manager.action)
        assert not torch.equal(action.filtered, action._raw_actions)
        checkpoint = args.out / "initial" / "model_1250_2.pt"
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        assert saved["optimizer_warmup"]["completed_updates"] == 2
        assert saved["iter"] == 2 and saved["infos"]["source_actor_iteration"] == 1250
        resume_cfg = asdict(agent)
        resume_cfg["resume"] = True
        resumed = runner_cls(wrapped, resume_cfg, str(args.out / "resumed"), device="cuda:0")
        resumed.load(str(checkpoint))
        assert resumed.current_learning_iteration == 2
        assert resumed.alg.actor.obs_normalizer.until == 0
        assert resumed.alg.optimizer.state
        assert env.common_step_counter == saved["infos"]["env_state"]["common_step_counter"]
        assert all(torch.equal(a, b) for a, b in zip(alg.actor.parameters(), resumed.alg.actor.parameters()))
        resumed.learn(1)
        assert resumed.alg.completed_updates == 3
        assert math.isclose(resumed.alg.learning_rate, agent.algorithm.learning_rate * 2 / 99)
        # Check the production ramp endpoint without running 100 training updates.
        resumed.alg.completed_updates = 99
        resumed.alg._set_learning_rate()
        assert resumed.alg.learning_rate == agent.algorithm.learning_rate
        resumed.alg.completed_updates = 3
        resumed.alg._set_learning_rate()
        resumed.load(str(checkpoint), load_cfg={"actor": True})
        assert resumed.alg.completed_updates == 3, "Inference loading must not rewind training progress"
        assert all(torch.equal(a, b) for a, b in zip(alg.actor.parameters(), resumed.alg.actor.parameters()))
        play_cfg = asdict(agent)
        play_cfg["warm_start_checkpoint"] = "/tmp/nonexistent_warm_start_for_play.pt"
        player = runner_cls(wrapped, play_cfg, device="cuda:0")
        player.load(str(checkpoint), load_cfg={"actor": True})
        assert player.warm_start_info is None and not player.alg.optimizer.state
        assert all(torch.equal(a, b) for a, b in zip(alg.actor.parameters(), player.alg.actor.parameters()))
        # Sit clears only the affected environment before its first observation.
        idx = int((families == 0).nonzero()[0])
        previous_filter = action.filtered.clone()
        cmd.time_left[:] = 1e6
        cmd.time_left[idx] = 0
        cmd._sit_prob = 1.
        with torch.inference_mode():
            sit_obs, _, _, _ = wrapped.step(torch.ones((args.num_envs, 14), device=env.device))
        assert not action.filtered[idx].any()
        assert not env.action_manager.action[idx].any()
        assert not env.action_manager.prev_action[idx].any()
        assert not env.action_manager.prev_prev_action[idx].any()
        mask = torch.arange(args.num_envs, device=env.device) != idx
        expected = previous_filter * action.alpha + (1 - action.alpha)
        assert torch.allclose(action.filtered[mask], expected[mask])
        assert not sit_obs["actor"][idx, 34:48].any()
        assert sit_obs["actor"][idx, 48] == 1
        env.action_manager.process_action(torch.ones((args.num_envs, 14), device=env.device))
        assert torch.allclose(action.filtered[idx], 1 - action.alpha)
        carry = action.filtered.clone()
        history = env.action_manager.action.clone()
        cmd.time_left[idx] = 0
        cmd._sit_prob = 0.
        with torch.inference_mode():
            stand_obs, _, _, _ = wrapped.step(torch.ones((args.num_envs, 14), device=env.device))
        assert torch.allclose(action.filtered, carry * action.alpha + (1 - action.alpha))
        assert torch.equal(env.action_manager.action, history)
        assert stand_obs["actor"][idx, 48] == 0 and stand_obs["actor"][idx, 34:48].all()
        action.reset(torch.tensor([0], device=env.device))
        assert not action.filtered[0].any() and action.filtered[1:].any()
        result = {"num_envs": args.num_envs, "ppo_updates": 3, "warmup_iterations": 100,
                  "actor_and_critic_updated": True, "first_zero_lr_update_unchanged": True,
                  "actor_normalization_frozen": True, "resume_next_iteration": 2,
                  "actor_only_play_loading": True, "partial_filter_reset": True,
                  "play_without_warm_start": True, "sit_resets_stand_preserves_history": True,
                  "fallen_floor_clearance_checked": True, "play_num_envs": 1,
                  "fallen_floor_heights_m": env._finetune_fallen_heights.tolist(),
                  "start_family_counts": {name: int((families == i).sum()) for i, name in enumerate(("seated", "belly", "back"))},
                  "video_files": [str(p) for p in (args.out / "videos").glob("*.mp4")],
                  "remote_uploads": False, "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
        assert result["video_files"]
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print("READINESS_RESULT " + json.dumps(result), flush=True)
    finally:
        wrapped.close()


if __name__ == "__main__":
    main()
