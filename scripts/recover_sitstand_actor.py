"""Recover the 1250-export actor, borrow the Microduck critic, and verify parity.

No optimizer steps, policy rollout, newer-ONNX evaluation, or hardware access.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from mjlab.tasks.registry import load_rl_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.actor_recovery import recover_actor, load_recovered_warm_start, SITSTAND_1250_SHA256
from mjlab_microduck.robot.xgoduck_com import load_runtime_profile
from check_sitstand_hardware_candidate import comparison_config
from check_sitstand_checkpoint_compatibility import model_kwargs

TASK = "Mjlab-SitStand-Flat-XgoDuck-RuntimeHome"


def networks(cfg):
    obs = TensorDict({"actor": torch.zeros(2, 61), "critic": torch.zeros(2, 74)}, batch_size=[2])
    actor = MLPModel(obs, cfg.obs_groups, "actor", 14, **model_kwargs(cfg.actor))
    critic = MLPModel(obs, cfg.obs_groups, "critic", 1, **model_kwargs(cfg.critic))
    return actor, critic, obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=Path("logs/evaluation/sitstand_1120_baseline/source/xgoduck_sitstand.onnx"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("logs/checkpoint_compatibility/microduck_sitstand_vfhxgrum_2250"))
    parser.add_argument("--native-trace", type=Path, default=Path("logs/hardware/native_stand_only_66v_1130/native.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("logs/warm_starts/sitstand1250_microduckcritic_1130"))
    parser.add_argument("--report", type=Path, default=Path("reports/sitstand_actor_recovery_1130.json"))
    parser.add_argument("--initial-std", type=float, default=.2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = load_rl_cfg(TASK)
    actor, critic, obs = networks(cfg)
    metadata = recover_actor(actor, args.onnx, args.initial_std)
    profile = load_runtime_profile()
    if metadata["joint_names"].split(",") != profile["joint_order"]:
        raise ValueError("Joint-order mismatch")
    bundle = json.loads((args.bundle_dir/"bundle.json").read_text())
    donor_path = args.bundle_dir/bundle["checkpoint_file"]
    donor_hash = hashlib.sha256(donor_path.read_bytes()).hexdigest()
    if donor_hash != bundle["checkpoint_sha256"]:
        raise ValueError("Donor checkpoint provenance mismatch")
    donor = torch.load(donor_path, weights_only=True, map_location="cpu")
    critic.load_state_dict(donor["critic_state_dict"], strict=True)
    layout = json.loads(Path("reports/sitstand_checkpoint_compatibility.json").read_text())
    if layout["observation_layouts"]["critic"]["source_order"] != layout["observation_layouts"]["critic"]["target_order"]:
        raise ValueError("Borrowed critic observation order is incompatible")
    actor.eval(); critic.eval()
    rng = np.random.default_rng(42)
    synthetic = rng.normal(0, .5, (1024, 61)).astype(np.float32)
    g = rng.normal(size=(1024, 3));g /= np.linalg.norm(g, axis=1, keepdims=True)
    synthetic[:, 3:6] = g
    synthetic[:, 48:51] = 0
    synthetic[:, 48] = rng.integers(0, 2, 1024)
    synthetic[:, 51:61] = 0
    native = np.asarray([r["observation"] for r in
        (json.loads(line) for line in args.native_trace.read_text().splitlines())
        if r.get("kind") == "inference"], dtype=np.float32)
    if native.ndim != 2 or native.shape[1] != 61 or not np.isfinite(native).all():
        raise ValueError("Invalid native actor inputs")
    # Resolve real actor/critic dimensions and installed HOME without physics steps.
    env = ManagerBasedRlEnv(comparison_config(), device="cuda:0")
    try:
        actual, _ = env.reset(seed=42)
        actual = TensorDict({k:v.cpu() for k,v in actual.items()}, batch_size=[2])
        if actual["actor"].shape != (2,61) or actual["critic"].shape != (2,74):
            raise ValueError("Target observation dimensions changed")
        if not np.isclose(env.sim.mj_model.body_mass.sum(), .870):
            raise ValueError("Target model is not calibrated")
        names = list(env.observation_manager.active_terms["critic"])
        if names != layout["observation_layouts"]["critic"]["target_order"]:
            raise ValueError("Actual target critic observation ordering changed")
        datasets = {"synthetic_including_fallen_gravity": synthetic,
                    "native_failed_stand_inputs": native,
                    "installed_home_sim_reset": actual["actor"].numpy()}
        options = ort.SessionOptions(); options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"])
        metrics = {}
        for name, data in datasets.items():
            with torch.no_grad():
                pred = actor(TensorDict({"actor":torch.from_numpy(data)},batch_size=[len(data)])).numpy()
            reference = np.concatenate([session.run(None,{session.get_inputs()[0].name:row[None]})[0] for row in data])
            np.testing.assert_allclose(pred,reference,rtol=1e-4,atol=1e-5)
            metrics[name] = {"samples":len(data),"max_abs_error":float(np.abs(pred-reference).max())}
        with torch.no_grad():
            values = critic(actual)
        if not torch.isfinite(values).all():raise ValueError("Nonfinite borrowed critic")
        # Verify gradients exist without taking an optimizer step.
        actor.train(); critic.train()
        actor(actual).square().mean().backward()
        critic(actual).square().mean().backward()
        for name, model in (("actor",actor),("critic",critic)):
            gradients = [p.grad for n,p in model.named_parameters() if n.startswith("mlp.")]
            if not gradients or not all(g is not None and torch.isfinite(g).all() for g in gradients) or not any(g.abs().sum()>0 for g in gradients):
                raise ValueError(f"Invalid {name} gradients")
        stats_before = {k:v.clone() for k,v in actor.obs_normalizer.state_dict().items()}
        actor.update_normalization(actual)
        for k,v in stats_before.items():torch.testing.assert_close(v,actor.obs_normalizer.state_dict()[k],rtol=0,atol=0)
        actor.zero_grad(set_to_none=True); critic.zero_grad(set_to_none=True)
        storage = RolloutStorage("rl",2,2,obs,[14],device="cpu")
        algorithm = PPO(actor,critic,storage,learning_rate=1e-4,schedule="fixed",device="cpu")
        info = {"kind":"sitstand_1250_actor_microduck_critic_warm_start",
                "source_actor_sha256":SITSTAND_1250_SHA256,"source_iteration":1250,
                "source_critic_sha256":donor_hash,"source_critic_iteration":2250,
                "actor_normalization":"frozen; recovered std=ONNX_divisor-eps; variance=std^2; count=0 is not original sample count",
                "initial_exploration_std_rad":args.initial_std,"exploration_recovered":False,
                "optimizer":"fresh Adam, no moments transferred","additional_iterations":0,
                "task":TASK,"runtime_profile":profile,
                "critic_status":"borrowed initialization only; must validate/refit for XgoDuck recovery",
                "required_loader":"mjlab_microduck.actor_recovery.load_recovered_warm_start",
                "warning":"Do not use ordinary resume: frozen normalizer policy is not stored in state_dict. Reset runner/environment/curriculum counters."}
        args.out.mkdir(parents=True,exist_ok=True)
        output = args.out/"recovered_actor1250_microduckcritic2250.pt"
        if output.exists():raise FileExistsError(f"Refusing to replace {output}")
        checkpoint = algorithm.save();checkpoint.update(iter=0,infos=info)
        assert not checkpoint["optimizer_state_dict"]["state"]
        torch.save(checkpoint,output)
        # Strict safe reload into a fresh PPO instance, then repeat inference checks.
        a2,c2,o2 = networks(cfg)
        algorithm2 = PPO(a2,c2,RolloutStorage("rl",2,2,o2,[14],device="cpu"),learning_rate=1e-4,schedule="fixed",device="cpu")
        load_recovered_warm_start(algorithm2, output)
        for name,original,loaded in (("actor",actor,a2),("critic",critic,c2)):
            for k,v in original.state_dict().items():torch.testing.assert_close(v,loaded.state_dict()[k],rtol=0,atol=0)
        assert not algorithm2.optimizer.state and a2.obs_normalizer.until==0
        with torch.no_grad():torch.testing.assert_close(a2(actual),actor(actual),rtol=0,atol=0)
        # Do not accidentally copy the donor actor, critic normalization, or optimizer to the actor.
        for k,v in critic.state_dict().items():torch.testing.assert_close(v,donor["critic_state_dict"][k],rtol=0,atol=0)
        report = {"date":"2026-11-30","checkpoint":str(output),"checkpoint_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
                  "provenance":info,"source_onnx_metadata":metadata,"parity":metrics,
                  "tolerance":{"rtol":1e-4,"atol":1e-5},"strict_actor_critic_reload":True,
                  "gradients_finite_nonzero":True,"actor_normalization_frozen_verified":True,
                  "optimizer_state_entries":len(algorithm2.optimizer.state),
                  "initial_critic_values_on_target_resets":values.flatten().tolist(),
                  "critic_observation_order_verified":names,"critic_fit_validated":False,
                  "training_iterations_performed":0,"physics_steps_performed":0,
                  "packages":{k:version(k) for k in ("torch","onnx","onnxruntime","rsl-rl-lib","mjlab")}}
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+"\n")
        (args.out/"provenance.json").write_text(json.dumps(report,indent=2)+"\n")
        print("RECOVERY_RESULT "+json.dumps(report),flush=True)
    finally:
        env.close()


if __name__ == "__main__":main()
