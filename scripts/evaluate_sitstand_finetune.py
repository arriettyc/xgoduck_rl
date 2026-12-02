"""Deterministic Stand-only evaluation, reported separately for each start family."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp import foot_contact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Omit to evaluate the unchanged recovered 1250 actor")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--ordinary-cycle", action="store_true", help="All seated starts: Stand 3 s, Sit 4 s, Stand 4 s")
    parser.add_argument("--out", type=Path, help="Required when evaluating a trained checkpoint")
    args = parser.parse_args()
    if args.out is None:
        if args.checkpoint:
            parser.error("--checkpoint requires --out to preserve the unchanged-actor baseline")
        name = "finetune_ordinary_baseline_1201.json" if args.ordinary_cycle else "finetune_baseline_1201.json"
        args.out = Path("logs/evaluation") / name
    torch.set_num_threads(4)
    task = "Mjlab-SitStand-Flat-XgoDuck-FineTune"
    cfg, agent = load_env_cfg(task), load_rl_cfg(task)
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    cfg.commands["twist"].sit_prob = 0
    if args.ordinary_cycle:
        cfg.events["set_ground_state"].params.update(face_down_prob=0., face_up_prob=0., sitting_prob=1.)
    agent.resume = args.checkpoint is not None
    agent.hf_model_repo = None
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    wrapped = RslRlVecEnvWrapper(env)
    try:
        runner = load_runner_cls(task)(wrapped, asdict(agent), device="cuda:0")
        if args.checkpoint:
            runner.load(str(args.checkpoint))
        else:
            runner.initialize_warm_start()
        actor = runner.get_inference_policy()
        families = env._finetune_start_family.clone()
        hold = torch.zeros(args.num_envs, device=env.device)
        best_hold = hold.clone()
        failed = torch.zeros(args.num_envs, device=env.device, dtype=torch.bool)
        robot = env.scene["robot"]
        obs = wrapped.get_observations()
        command = env.command_manager.get_term("twist")
        phase_success = torch.zeros((3, args.num_envs), device=env.device, dtype=torch.bool)
        # Stop before the scheduled timeout so every score belongs to one start.
        steps = round(11 / env.step_dt) if args.ordinary_cycle else env.max_episode_length - 1
        previous_phase = 0
        with torch.inference_mode():
            for step in range(steps):
                phase = (0 if step * env.step_dt < 3 else 1 if step * env.step_dt < 7 else 2) if args.ordinary_cycle else 0
                sit = args.ordinary_cycle and phase == 1
                phase_changed = phase != previous_phase
                if phase_changed:
                    hold.zero_()
                previous_phase = phase
                command.time_left[:] = 1e6
                command.vel_command_b[:, 0] = float(sit)
                if phase_changed:
                    command.compute(0.)
                    # Refresh the 61-input actor's command/history slots without
                    # pushing sensor delay buffers again at the same timestamp.
                    obs = obs.clone()
                    obs["actor"][:, 34:48] = env.action_manager.action
                    obs["actor"][:, 48:51] = command.command
                obs, _, done, _ = wrapped.step(actor(obs))
                failed |= done.bool()
                q = robot.data.root_link_quat_w
                z = robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
                upright = (1 - 2 * (q[:, 1].square() + q[:, 2].square())) > math.cos(math.radians(15))
                contact = foot_contact(env, "feet_ground_contact").reshape(args.num_envs, -1).bool().all(dim=1)
                stable = (upright & contact & ~failed
                          & (z > (command._sit_z if sit else command._stand_z) - .015)
                          & ((z < command._sit_z + .015) if sit else torch.ones_like(failed))
                          & (robot.data.root_link_lin_vel_w.norm(dim=1) < .1)
                          & (robot.data.root_link_ang_vel_w.norm(dim=1) < .5))
                hold = torch.where(stable, hold + env.step_dt, 0.)
                if not sit:
                    best_hold = torch.maximum(best_hold, hold)
                phase_success[phase] |= hold >= 1.
        result = {
            "checkpoint": str(args.checkpoint) if args.checkpoint else "unchanged_recovered_1250_actor",
            "seed": args.seed, "num_envs": args.num_envs, "seconds": steps * env.step_dt,
            "success_definition": "At least 1 s continuous: both feet contact, tilt <15 deg, height within 15 mm below Stand, linear speed <0.1 m/s, angular speed <0.5 rad/s; any termination fails the sample.",
            "scope": "Stand-only seated/belly/back starts under inherited training randomization; not ordinary sit-descent or hardware validation.",
            "families": {},
        }
        for i, name in enumerate(("seated", "belly", "back")):
            mask = families == i
            result["families"][name] = {
                "samples": int(mask.sum()), "successes": int(((best_hold >= 1.) & ~failed & mask).sum()),
                "terminations": int((failed & mask).sum()),
            }
        if args.ordinary_cycle:
            result["scope"] = "All seated starts; Stand 3 s, Sit 4 s, Stand 4 s; same stability criteria, Sit height within +/-15 mm."
            result["ordinary_cycle"] = {
                name: int((phase_success[i] & ~failed).sum())
                for i, name in enumerate(("initial_stand", "sit", "final_stand"))}
            result["ordinary_cycle"]["all_three_phases"] = int((phase_success.all(dim=0) & ~failed).sum())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print("EVALUATION_RESULT " + json.dumps(result), flush=True)
    finally:
        wrapped.close()


if __name__ == "__main__":
    main()
