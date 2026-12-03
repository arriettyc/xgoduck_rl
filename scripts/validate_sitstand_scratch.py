"""Real GPU scratch-training checks; local checkpoints/video, no remote uploads."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from tensordict import TensorDict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.wrappers.video_recorder import VideoRecorder

from mjlab_microduck.tasks.sitstand_scratch import (
    head_home_tracking, head_action_acceleration, START_FAMILIES,
    scratch_ground_start, sample_battery,
    update_action_rate_curriculum,
)
from mjlab_microduck.tasks import mdp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("logs/evaluation/sitstand_scratch_validation_1202"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    task = "Mjlab-SitStand-Flat-XgoDuck-Scratch"
    cfg, agent = load_env_cfg(task), load_rl_cfg(task)
    probabilities = cfg.events['set_ground_state'].params['episode_probabilities']
    assert probabilities == (.1, .2, .2, .3, .2)
    assert not hasattr(agent, "warm_start_checkpoint")
    assert load_env_cfg(task, play=True).scene.num_envs == 1
    control = load_env_cfg("Mjlab-SitStand-Flat-XgoDuck-FineTune")
    assert "head_pose_range" in control.curriculum
    assert not control.curriculum['action_rate_weight'].params.get('interpolate', False)
    assert control.scene.entities["robot"].articulation.actuators[0].vin_range == (7.4, 8.0)
    assert "fell_over" not in cfg.terminations and "fell_over" not in control.terminations
    cfg.scene.num_envs = args.num_envs
    cfg.viewer.width, cfg.viewer.height, cfg.viewer.max_extra_envs = 640, 480, 0
    agent.logger, agent.hf_model_repo, agent.upload_model = "tensorboard", None, False
    env = ManagerBasedRlEnv(cfg, device="cuda:0", render_mode="rgb_array")
    video = VideoRecorder(env, args.out / "videos", step_trigger=lambda step: step == 0,
                          video_length=48, disable_logger=True)
    wrapped = RslRlVecEnvWrapper(video)
    try:
        runner_cls = load_runner_cls(task)
        runner = runner_cls(wrapped, asdict(agent), str(args.out / "initial"), device="cuda:0")
        alg = runner.alg
        assert alg.actor.obs_normalizer.until is None and alg.critic.obs_normalizer.until is None
        assert not alg.optimizer.state and len(alg.optimizer.param_groups) == 2
        assert all(p.requires_grad for p in list(alg.actor.parameters()) + list(alg.critic.parameters()))
        robot = env.scene["robot"]
        actuator = robot.actuators[0]
        poses_before = env.sim.data.qpos.clone()
        voltage_before = actuator.vin_tensor.clone()
        for empty in (None, torch.empty(0, dtype=torch.long, device=env.device)):
            scratch_ground_start(env, empty)
            sample_battery(env, empty)
        assert torch.equal(poses_before, env.sim.data.qpos) and torch.equal(voltage_before, actuator.vin_tensor)
        supply = actuator.vin_tensor.clone()
        assert supply.shape == (args.num_envs, 1) and supply.min() >= 6.5 and supply.max() <= 8
        assert (supply < 7).any() and (supply > 7.5).any()
        partial = torch.arange(0, args.num_envs, 2, device=env.device)
        env.reset(env_ids=partial)
        assert not torch.equal(supply[partial], actuator.vin_tensor[partial])
        assert torch.equal(supply[1::2], actuator.vin_tensor[1::2])
        families = env._scratch_start_family.clone()
        assert all((families == i).any() for i in range(5))
        q = env.sim.data.qpos[:, 3:7]
        body_x_z = 2*(q[:, 1]*q[:, 3] - q[:, 0]*q[:, 2])
        body_y_z = 2*(q[:, 2]*q[:, 3] + q[:, 0]*q[:, 1])
        roll = torch.atan2(-body_y_z, body_x_z)
        assert roll[families == 3].abs().max() < 1e-5
        rolled = roll[families == 4]
        assert rolled.abs().min() >= math.pi/12 - 1e-5 and rolled.abs().max() <= math.pi/2 + 1e-5
        assert (rolled < 0).any() and (rolled > 0).any()
        if args.num_envs >= 4096:
            observed = torch.bincount(families, minlength=5).float() / args.num_envs
            assert torch.all((observed - torch.tensor(probabilities, device=env.device)).abs() < .03)
        # Check every lying initial state against the configured MuJoCo shapes.
        model = env.sim.mj_model
        floors = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        clearances = []
        for idx in (families != 1).nonzero().flatten().tolist():
            data = mujoco.MjData(model)
            data.qpos[:] = env.sim.data.qpos[idx].cpu().numpy()
            mujoco.mj_forward(model, data)
            distances = [mujoco.mj_geomDistance(model, data, f, g, 1., None)
                         for f in floors for g in range(model.ngeom)
                         if model.geom_bodyid[g] != 0 and (
                             model.geom_contype[g] & model.geom_conaffinity[f]
                             or model.geom_contype[f] & model.geom_conaffinity[g])]
            clearances.append(min(distances))
        assert min(clearances) >= -1e-5 and max(clearances) <= .005
        # Fixed schedule: only standing-start episodes enter Sit; all other
        # families retain Stand. Sit must clear history; Stand must preserve it.
        command = env.command_manager.get_term('twist')
        cycle = families == 0
        with torch.no_grad():
            env.episode_length_buf[:] = 149  # 2.98 s at 50 Hz
            env.action_manager.process_action(torch.ones((args.num_envs, 14), device=env.device))
            command.compute(0.)
            assert not command.command.any()
            sit_obs, _, _, _ = wrapped.step(torch.ones((args.num_envs, 14), device=env.device))
            assert (env.episode_length_buf == 150).all()
            assert torch.equal(command.command[:, 0].bool(), cycle)
            assert not env.action_manager.action[cycle].any()
            assert not env.action_manager.get_term('joint_pos').filtered[cycle].any()
            assert not env.action_manager.get_term('joint_pos').history_steps[cycle].any()
            assert not sit_obs['actor'][cycle, 34:48].any()
            assert sit_obs['actor'][cycle, 48].all()
            assert not sit_obs['actor'][~cycle, 48].any()
            env.action_manager.process_action(torch.ones((args.num_envs, 14), device=env.device))
            env.episode_length_buf[:] = 349
            command.compute(0.)
            assert torch.equal(command.command[:, 0].bool(), cycle)
            carry = env.action_manager.get_term('joint_pos').filtered.clone()
            stand_obs, _, _, _ = wrapped.step(torch.ones((args.num_envs, 14), device=env.device))
            assert (env.episode_length_buf == 350).all()
            assert not command.command.any()
            alpha = env.action_manager.get_term('joint_pos').alpha
            assert torch.allclose(env.action_manager.get_term('joint_pos').filtered, carry*alpha + (1-alpha))
            assert env.action_manager.action.all()
            assert (env.action_manager.get_term('joint_pos').history_steps[cycle] == 2).all()
            assert not head_action_acceleration(env)[cycle].any()
            assert not stand_obs['actor'][:, 48].any() and stand_obs['actor'][:, 34:48].all()
        wrapped.reset()
        head = env.command_manager.get_term("head_pose")
        head._resample_command(torch.arange(args.num_envs, device=env.device))
        assert not head.command.any() and "head_pose_range" not in cfg.curriculum
        # Centering is strongest at the upright endpoint, weaker while fallen.
        env.sim.data.qpos[0, :7] = torch.tensor([0., 0., cfg.commands['twist'].stand_z, 1., 0., 0., 0.], device=env.device)
        env.sim.data.qpos[0, 7:] = robot.data.default_joint_pos[0]
        env.sim.data.qvel[0] = 0
        env.command_manager.get_term("twist").vel_command_b[0] = 0
        env.sim.forward()
        home = head_home_tracking(env)[0].item()
        assert math.isclose(home, 1., abs_tol=1e-4)
        env.sim.data.qpos[0, 7 + env._head_pose_neck_ids] += .2
        env.sim.forward()
        assert head_home_tracking(env)[0].item() < home
        env.sim.data.qpos[0, 7:] = robot.data.default_joint_pos[0]
        env.sim.data.qpos[0, 3:7] = torch.tensor([2**-.5, 0., -2**-.5, 0.], device=env.device)
        env.sim.forward()
        assert math.isclose(head_home_tracking(env)[0].item(), .5, abs_tol=1e-4)
        # Back→side→belly roll pays +1 per quarter; rolling back charges it.
        roll_cfg = cfg.rewards['belly_roll_progress']
        assert roll_cfg.weight == 2.
        def roll_reward(quat, step):
            env.sim.data.qpos[0, 3:7] = torch.tensor(quat, device=env.device)
            env.episode_length_buf[0] = step
            env.sim.forward()
            return mdp.belly_roll_progress(env, **roll_cfg.params)[0].item()
        s = 2**-.5
        back, side, belly = [s, 0., -s, 0.], [.5, -.5, -.5, .5], [s, 0., s, 0.]
        assert roll_reward(back, 0) == 0.  # fresh episode: no carried-over delta
        assert math.isclose(roll_reward(side, 5), 1., abs_tol=1e-5)
        assert math.isclose(roll_reward(belly, 6), 1., abs_tol=1e-5)
        assert math.isclose(roll_reward(belly, 7), 0., abs_tol=1e-6)
        assert math.isclose(roll_reward(back, 8), -2., abs_tol=1e-5)
        assert roll_reward(belly, 0) == 0.
        env.sim.data.qpos[0, 2] = cfg.commands['twist'].stand_z
        assert roll_reward([1., 0., 0., 0.], 9) == 0.  # upright: fallen gate is off
        env.sim.data.qpos[0, :7] = torch.tensor([0., 0., cfg.commands['twist'].stand_z, 1., 0., 0., 0.], device=env.device)
        env.sim.forward()
        # Manager history resets make the smoothing cost immediately zero.
        action = env.action_manager.get_term('joint_pos')
        for value in (.4, .6):
            env.action_manager.process_action(torch.full((args.num_envs, 14), value, device=env.device))
            assert not head_action_acceleration(env).any()
        env.action_manager.process_action(torch.ones((args.num_envs, 14), device=env.device))
        assert torch.allclose(head_action_acceleration(env), torch.full((args.num_envs,), .16, device=env.device))
        env.action_manager.reset(partial)
        assert not head_action_acceleration(env)[partial].any()
        assert (action.history_steps[1::2] == 3).all()
        for value in (.9, .7):
            env.action_manager.process_action(torch.full((args.num_envs, 14), value, device=env.device))
            assert not head_action_acceleration(env)[partial].any()
        env.action_manager.process_action(torch.ones((args.num_envs, 14), device=env.device))
        assert torch.allclose(head_action_acceleration(env)[partial], torch.ones(len(partial), device=env.device))
        wrapped.reset()
        actor_before = {k: p.clone() for k, p in alg.actor.named_parameters()}
        critic_before = {k: p.clone() for k, p in alg.critic.named_parameters()}
        runner.learn(1)
        assert all(torch.equal(actor_before[k], p) for k, p in alg.actor.named_parameters())
        assert all(torch.equal(critic_before[k], p) for k, p in alg.critic.named_parameters())
        assert alg.actor.obs_normalizer.count > 0 and alg.critic.obs_normalizer.count > 0
        assert alg.optimizer.state
        runner.learn(1)
        assert any(not torch.equal(actor_before[k], p) for k, p in alg.actor.named_parameters())
        assert any(not torch.equal(critic_before[k], p) for k, p in alg.critic.named_parameters())
        rates = [g["lr"] for g in alg.optimizer.param_groups]
        assert math.isclose(rates[0], 1e-4/49) and math.isclose(rates[1], 2e-4/49)
        path = args.out / "initial" / "model_scratch_2.pt"
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved["infos"]["kind"] == "sitstand_scratch" and saved["iter"] == 2
        assert saved["optimizer_warmup"]["freeze_actor_normalization"] is False
        session = ort.InferenceSession(str(args.out / "initial" / "initial.onnx"), providers=['CPUExecutionProvider'])
        max_error = 0.
        rng = np.random.default_rng(42)
        for _ in range(16):
            obs = rng.normal(0., .2, (1, 61)).astype(np.float32)
            with torch.no_grad():
                expected = alg.actor(TensorDict({'actor': torch.tensor(obs, device=env.device)}, batch_size=[1])).cpu().numpy()
            actual = session.run(None, {session.get_inputs()[0].name: obs})[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
        resume_cfg = asdict(agent)
        resume_cfg["resume"] = True
        resumed = runner_cls(wrapped, resume_cfg, str(args.out / "resumed"), device="cuda:0")
        env.reward_manager.get_term_cfg('action_rate_l2').weight = -.987
        resumed.load(str(path))
        assert resumed.alg.completed_updates == 2
        assert resumed.alg.actor.obs_normalizer.until is None
        assert resumed.alg.actor.obs_normalizer.count == alg.actor.obs_normalizer.count
        expected_weight = -.1 - .1 * saved['infos']['env_state']['common_step_counter'] / (500*24)
        assert math.isclose(env.reward_manager.get_term_cfg('action_rate_l2').weight, expected_weight)
        assert len(resumed.alg.optimizer.param_groups) == 2 and resumed.alg.optimizer.state
        for key, state in saved['optimizer_state_dict']['state'].items():
            for name in ('step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(state[name], resumed.alg.optimizer.state_dict()['state'][key][name].cpu())
        resumed.learn(1)
        assert resumed.alg.completed_updates == 3
        resumed.alg.completed_updates = 49
        resumed.alg._set_learning_rate()
        assert [g['lr'] for g in resumed.alg.optimizer.param_groups] == [1e-4, 2e-4]
        env.common_step_counter = 500*24 + 1
        mdp.reward_weight(env, partial, **cfg.curriculum['head_smoothness'].params)
        assert env.reward_manager.get_term_cfg('head_action_acceleration').weight == -.05
        head._resample_command(torch.arange(args.num_envs, device=env.device))
        assert not head.command.any()
        for iteration, expected in ((0,-.1), (250,-.15), (500,-.2), (625,-.3),
                                    (750,-.4), (875,-.5), (1000,-.6), (1125,-.7),
                                    (1250,-.8), (1375,-.9), (1500,-1.), (2000,-1.)):
            env.common_step_counter = iteration*24
            update_action_rate_curriculum(env, None)
            assert math.isclose(env.reward_manager.get_term_cfg('action_rate_l2').weight, expected)
        # Cross a milestone with real steps, without an episode reset. Check
        # the coefficient applied to the reward, then the next-step coefficient.
        with torch.inference_mode():
            env.common_step_counter = 500*24 - 1
            update_action_rate_curriculum(env, None)
            left = env.reward_manager.get_term_cfg('action_rate_l2').weight
            previous_action = env.action_manager.action[0].clone()
            wrapped.step(torch.zeros((args.num_envs, 14), device=env.device))
            applied = dict(env.reward_manager.get_active_iterable_terms(0))['action_rate_l2'][0]
            assert math.isclose(applied, float(previous_action.square().sum())*left, rel_tol=1e-5, abs_tol=1e-6)
            middle = env.reward_manager.get_term_cfg('action_rate_l2').weight
            assert math.isclose(middle, -.2)
            wrapped.step(torch.full((args.num_envs, 14), .1, device=env.device))
            applied = dict(env.reward_manager.get_active_iterable_terms(0))['action_rate_l2'][0]
            assert math.isclose(applied, 14*.1**2*middle, rel_tol=1e-5, abs_tol=1e-6)
            right = env.reward_manager.get_term_cfg('action_rate_l2').weight
            assert abs(left-middle) < 1e-4 and abs(right-middle) < 1e-4
        result = {"num_envs": args.num_envs, "ppo_updates": 3, "random_initialization": True,
                  "actor_and_critic_update": True, "normalizers_learning": True, "two_group_adam_resume": True,
                  "partial_battery_resample": True, "battery_min": float(supply.min()), "battery_max": float(supply.max()),
                  "family_counts": {name: int((families == i).sum()) for i, name in enumerate(START_FAMILIES)},
                  "cycle_schedule_seconds": [3, 4, 5], "stand_only_other_families": True,
                  "reset_history_penalty_masked": True, "empty_reset_noop": True, "belly_roll_progress_checked": True,
                  "rolled_abs_range_deg": [float(rolled.abs().min()*180/math.pi), float(rolled.abs().max()*180/math.pi)],
                  "collision_clearance_min_m": min(clearances), "collision_clearance_max_m": max(clearances),
                  "upright_home_reward_before_weight": home, "video_files": [str(p) for p in (args.out / 'videos').glob('*.mp4')]}
        result.update(onnx_actor_max_error=max_error, late_head_penalty=-.05,
                      support_hull_vertices=len(env._scratch_support_vertices),
                      smooth_action_rate_boundary=[left,middle,right], action_rate_resume_checked=True)
        assert result['video_files']
        (args.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print('SCRATCH_VALIDATION ' + json.dumps(result), flush=True)
    finally:
        wrapped.close()


if __name__ == '__main__':
    main()
