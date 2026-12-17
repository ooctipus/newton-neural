# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Replay AlphaNIST with native or learned iterations and train reduced NeDO on policy trajectories."""

# Isaac Lab packages must be resolved from the checkout selected on the command line.
# ruff: noqa: E402

import argparse
import faulthandler
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# Give each simulator one GPU. Keep torchrun's distributed environment out of the frozen RSL policy.
workers = int(os.environ.get("WORLD_SIZE", "1"))
rank = int(os.environ.get("RANK", "0"))
if workers > 1:
    local = int(os.environ["LOCAL_RANK"])
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        devices.split(",")[local] if devices and "," in devices else devices or str(local)
    )
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        os.environ.pop(key)
import mujoco  # noqa: TID253
import mujoco_warp  # noqa: TID253
import newton
import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
faulthandler.register(signal.SIGUSR1)
bootstrap = argparse.ArgumentParser(add_help=False)
bootstrap.add_argument("--isaaclab", type=Path, required=True, help="Public Isaac Lab replay checkout")
location, _ = bootstrap.parse_known_args()
LAB = location.isaaclab.resolve()
for package in sorted((LAB / "source").iterdir()):
    if package.is_dir():
        sys.path.insert(0, str(package))

import gymnasium as gym
from benchmark import measure
from embodied import DEFAULT_LATENT_SIZE, DirectSolver, EmbodiedOptimizer
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import configclass, to_dict
from isaaclab_newton.physics import MJWarpSolver, MJWarpSolverCfg
from isaaclab_newton.physics.newton_solver import solver_kwargs
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli
from owner_training import check_replicas
from pilot import PairedAudit, PilotSolver, TargetPerturbation, Trainer, build_optimizer
from rsl_rl.runners import OnPolicyRunner

from newton_neural._src.nedo.joint import A8_BUDGETS, SharedJointOptimizer


def replay_optimizer(args):
    """Build the same optimizer for a preflight check and a full replay."""
    if args.embodied == "joint":
        trees = [("free",), ("free",), ("hinge",) * 7 + ("slide",) * 2, ("free",), ("free",)]
        return SharedJointOptimizer(
            trees,
            args.nedo_checkpoint,
            width=args.latent_size,
            scale_by=args.scale_scope,
            absolute_scale=args.absolute_scale,
            previous_scale=args.previous_scale,
            log_rms=args.log_rms,
        )
    if args.embodied:
        return EmbodiedOptimizer(
            args.embodied,
            args.nedo_checkpoint,
            latent_size=args.latent_size,
            history=args.history,
            log_rms=args.log_rms,
            absolute_scale=args.absolute_scale,
            previous_scale=args.previous_scale,
        )
    return build_optimizer(args.scale_scope, args.history, args.nedo_checkpoint, root_weights=args.root_weights)


class ReducedSolver(MJWarpSolver):
    solver_class = PilotSolver

    def build(self, model, mode, env_template):
        if mode != wp.DeterministicMode.NOT_GUARANTEED:
            raise ValueError("This replay uses the original nondeterministic physics setting")
        kwargs = solver_kwargs(self.solver_class, self.cfg, mode)
        kwargs.pop("ls_parallel", None)
        if model._has_body_variants:
            kwargs["separate_worlds"] = True
        with torch.random.fork_rng(devices=[model.device.ordinal]):
            optimizer = replay_optimizer(args)
            if args.fast_inference:
                optimizer.inference_precision = args.precision
            native = bool(args.audit_peer or (args.train_updates and args.train_rollout == "native"))
            return self.solver_class(model, optimizer=optimizer, native_starts=native, **kwargs)


@configclass
class NeuralObjectiveCfg(MJWarpSolverCfg):
    class_type = ReducedSolver
    neural_iterations: int = 10


parser = argparse.ArgumentParser(description=__doc__, parents=[bootstrap])
parser.add_argument("--solver", choices=["mjwarp", "nedo"], default="nedo")
parser.add_argument("--comparison", choices=["pipelines"], default="pipelines")
parser.add_argument("--nedo-checkpoint", type=Path, help="Override the bundled G2 optimizer for NeDO replay")
parser.add_argument(
    "--check-optimizer", action="store_true", help="Check the replay weights and GPU without simulation"
)
parser.add_argument("--scale-scope", choices=["world", "embodiment"], default="embodiment")
parser.add_argument("--latent-size", type=int, help="Width of each fixed owner latent vector (default 96)")
parser.add_argument("--fast-inference", action="store_true", help="Use the fused plain 96-wide deployment path")
parser.add_argument("--embodied", choices=("plain", "inertia", "joint"))
parser.add_argument("--root-weights", choices=("shared", "separate"))
parser.add_argument(
    "--audit-peer", type=Path, help="Compare scale scope or root weight sharing on identical native starts"
)
parser.add_argument("--perturb-target-rad", type=float, default=0.0)
parser.add_argument("--train-updates", type=int, default=0)
parser.add_argument("--train-rollout", choices=["native", "learned"], default="native")
parser.add_argument("--iterations", type=int, help="Iterations per substep (20 for the G2 demo, otherwise 60)")
parser.add_argument("--precision", choices=["fp32", "tf32", "fp16", "bf16"], default="fp32")
parser.add_argument("--absolute-scale", action="store_true", help="Predict log scales directly per embodiment")
parser.add_argument(
    "--previous-scale", action="store_true", help="Append each owner's incoming linear and angular log scales"
)
parser.add_argument("--log-rms", action="store_true", help="Append the current linear and angular log RMS per owner")
parser.add_argument("--a8-budgets", action="store_true", help="Draw one training budget per world at reset")
parser.add_argument("--history", choices=["clear", "carry", "keep_scale"])
parser.add_argument("--duration-s", type=float, default=14)
parser.add_argument("--task", default="IsaacContrib-Factory-Variant-Franka")
parser.add_argument(
    "--checkpoint",
    type=Path,
    default=LAB / "source/isaaclab_tasks/isaaclab_tasks/contrib/nist/checkpoints/model_27000.pt",
)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--benchmark-steps", type=int, default=100, help="Additional timed actions; 0 disables timing")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, required=True)
add_launcher_args(parser)
args, overrides = setup_preset_cli(parser)
use_g2 = args.solver == "nedo" and not args.train_updates and args.nedo_checkpoint is None and not args.audit_peer
if use_g2:
    if (
        args.embodied not in (None, "joint")
        or args.history not in (None, "carry")
        or args.log_rms
        or args.scale_scope != "embodiment"
    ):
        parser.error("Use --nedo-checkpoint for models other than the shared joint G2 demo.")
    args.nedo_checkpoint = ROOT / "newton_neural/_src/nedo/weights/alphanist_g2_500k.pt"
    g2_sha256 = "5ecbf139c4a7e0e70d237a9b655db65f79c9b65d9dbcc5aac9706f9a71981510"
    if hashlib.sha256(args.nedo_checkpoint.read_bytes()).hexdigest() != g2_sha256:
        parser.error("The bundled G2 checkpoint failed its SHA-256 check")
    args.embodied = "joint"
    args.history = "carry"
    args.absolute_scale = args.previous_scale = True
if args.history is None:
    args.history = "clear"
if args.iterations is None:
    args.iterations = 20 if use_g2 else 60
if workers > 1 and not (args.embodied and args.train_updates):
    parser.error("Use torchrun only for embodied training")
if args.latent_size is not None and (args.latent_size < 1 or not args.embodied):
    parser.error("--latent-size requires --embodied and a positive width")
if (args.absolute_scale or args.log_rms or args.previous_scale) and (
    args.history != "carry" or args.embodied not in ("plain", "joint")
):
    parser.error("Scale and RMS options require carry history with plain or joint weights")
if args.a8_budgets and (
    not args.embodied or args.history != "carry" or not args.train_updates or args.iterations != max(A8_BUDGETS)
):
    parser.error("--a8-budgets needs embodied carry training with --iterations 30")
if args.embodied:
    joint = args.embodied == "joint"
    if args.latent_size is None:
        args.latent_size = 192 if joint else DEFAULT_LATENT_SIZE
    if args.audit_peer or args.solver != "nedo" or args.train_rollout != "native":
        parser.error("Use native training starts and direct NeDO inference")
    if joint:
        if args.root_weights == "separate" or args.history != "carry":
            parser.error("Shared joints require --history carry and shared weights")
    elif args.scale_scope != "embodiment" or args.root_weights == "shared" or args.history not in ("clear", "carry"):
        parser.error("Use independent embodied weights and clear or carry history")
    ReducedSolver.solver_class = DirectSolver
    args.seed += rank
if args.fast_inference:
    if args.embodied != "plain" or args.latent_size != 96 or args.train_updates:
        parser.error("--fast-inference requires --embodied plain, width 96 and inference only")
    from fast_inference import FusedSolver

    ReducedSolver.solver_class = FusedSolver
if args.perturb_target_rad and (
    not 0 < args.perturb_target_rad <= 0.001
    or not args.train_updates
    or args.train_rollout != "native"
    or (args.history != "clear" and not args.embodied)
):
    parser.error("Use up to 0.001 rad with native training starts")
if args.solver == "nedo":
    if args.output.suffix != ".json" or args.output.exists():
        parser.error("Choose a fresh .json output for reduced experiments")
    if args.audit_peer and (args.history != "clear" or args.train_updates or args.benchmark_steps):
        parser.error("Paired native audits require clear history, no training and --benchmark-steps 0")
    if args.comparison != "pipelines" or args.iterations < 1 or args.train_updates < 0:
        parser.error("Reduced NeDO requires pipelines and positive iteration budgets")
    if args.train_updates:
        if args.benchmark_steps or args.output.with_suffix(".pt").exists():
            parser.error("Training requires --benchmark-steps 0 and a fresh .json output and .pt sibling")
    if not args.nedo_checkpoint and (not args.train_updates or args.train_rollout == "learned"):
        parser.error("Supply --nedo-checkpoint for inference or learned rollouts")
elif args.train_updates or args.nedo_checkpoint or args.audit_peer or args.root_weights:
    parser.error("Reduced training and checkpoints require --solver nedo")
if args.check_optimizer:
    if args.solver != "nedo" or args.train_updates or args.audit_peer:
        parser.error("--check-optimizer requires NeDO inference")
    net = replay_optimizer(args)
    if not torch.cuda.is_available():
        raise SystemExit("The replay needs a CUDA GPU. Check the NVIDIA driver.")
    print(f"Loaded {args.nedo_checkpoint.name} with {type(net).__name__} at {args.iterations} iterations")
    print("GPU", torch.cuda.get_device_name(0))
    sys.exit(0)
cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides)
cfg.scene.num_envs = args.num_envs
cfg.seed = agent_cfg.seed = args.seed
if args.device is not None:
    cfg.sim.device = agent_cfg.device = args.device
if args.solver != "mjwarp":
    original = cfg.sim.physics.solver_cfg
    fields = {name: getattr(original, name) for name in original.__dict__ if name != "class_type"}
    cfg.sim.physics.solver_cfg = NeuralObjectiveCfg(
        **fields,
        neural_iterations=args.iterations,
    )
    if args.train_updates or args.audit_peer:
        cfg.sim.physics.use_cuda_graph = False
    if args.precision != "fp32" and not (args.fast_inference and args.precision == "fp16"):
        parser.error("Use FP32 or select FP16 for the fused network")
if args.num_envs < 1 or args.duration_s <= 0 or args.iterations < 0 or args.benchmark_steps < 0:
    parser.error("Environment count and duration must be positive; iterations and benchmark steps must be nonnegative")
identity = {
    "repository_revision": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
    "task_revision": subprocess.check_output(["git", "-C", str(LAB), "rev-parse", "HEAD"], text=True).strip(),
    "policy_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    "solver": args.solver,
    "num_envs": args.num_envs,
    "seed": args.seed,
    "overrides": overrides,
    "neural_iterations_per_substep": args.iterations if args.solver != "mjwarp" else None,
    "precision": args.precision,
    "history_at_step_start": args.history,
    "comparison": "native_pipelines",
    "integration": "MuJoCo Warp physics, " + ("numerical solver" if args.solver == "mjwarp" else "reduced NeDO"),
    "source_sha256": hashlib.sha256(
        (ROOT / "newton_neural/_src/solvers/solver_nedo_reduced.py").read_bytes()
    ).hexdigest(),
    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "physics_tick_dt": cfg.sim.dt,
    "substeps_per_tick": cfg.sim.physics.num_substeps,
    "solver_config": to_dict(cfg.sim.physics.solver_cfg),
}
print(json.dumps(identity, indent=2, default=str), flush=True)
args.output.parent.mkdir(parents=True, exist_ok=True)
with launch_simulation(cfg, args):
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent_cfg.clip_actions)
    try:
        runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
        runner.load(str(args.checkpoint.resolve()))
        print("Loaded AlphaNIST policy checkpoint", flush=True)
        raw = env.unwrapped
        policy = runner.get_inference_policy(device=raw.device)
        variants = raw.event_manager.get_term_cfg("assembly_variants").func
        backend = raw.sim.backend_manager.backend
        identity["actual_solver"] = type(backend.solver).__module__ + "." + type(backend.solver).__name__
        identity["policy_dt"] = float(raw.step_dt)
        identity["body_count"] = backend.model.body_count
        identity["joint_count"] = backend.model.joint_count
        identity["joint_armature_range"] = [
            float(backend.model.joint_armature.numpy().min()),
            float(backend.model.joint_armature.numpy().max()),
        ]
        identity["joint_mimic_count"] = int(np.count_nonzero(backend.model.joint_mimic_joint.numpy() >= 0))
        identity["legacy_mimic_count"] = int(backend.model.constraint_mimic_count)
        identity["dependency_versions"] = {
            module.__name__: module.__version__ for module in (newton, wp, mujoco, mujoco_warp, torch)
        }
        if args.solver == "nedo":
            opt = backend.solver
            assert isinstance(opt, PilotSolver)
            identity.update(
                scale_scope=args.scale_scope,
                root_weights=opt.optimizer.weights.root_weights,
                neural_optimizer_implementation="newton_neural.nedo.NeDOReduced",
                optimizer_source_sha256=hashlib.sha256(
                    (ROOT / "newton_neural/_src/nedo/reduced.py").read_bytes()
                ).hexdigest(),
                pilot_sha256=hashlib.sha256(Path(__file__).with_name("pilot.py").read_bytes()).hexdigest(),
                compilation_scope="eager Torch",
                cuda_graph=cfg.sim.physics.use_cuda_graph,
                nedo_checkpoint_sha256=hashlib.sha256(args.nedo_checkpoint.read_bytes()).hexdigest()
                if args.nedo_checkpoint
                else None,
                numerical_solver_fallback=False,
            )
            if args.embodied:
                identity.update(
                    **opt.optimizer.weights.metadata,
                    neural_optimizer_implementation=type(opt.optimizer).__name__,
                    embodied_source_sha256=hashlib.sha256(
                        Path(__file__).with_name("joint_optimizer.py" if joint else "embodied.py").read_bytes()
                    ).hexdigest(),
                    workers=workers,
                    global_worlds=args.num_envs * workers,
                    rollout_seeds=list(range(args.seed - rank, args.seed - rank + workers)),
                )
            if args.fast_inference:
                identity.update(
                    fast_inference=True,
                    compilation_scope="Triton kernels and batched Torch matmuls",
                    physics_precision="fp32",
                    inference_source_sha256=hashlib.sha256(
                        Path(__file__).with_name("fast_inference.py").read_bytes()
                    ).hexdigest(),
                )
            if args.audit_peer:
                other = torch.load(args.audit_peer, map_location="cpu", weights_only=True)["scope"]
                peer = build_optimizer(other, args.history, args.audit_peer)
                peer.bind(opt)
                opt.audit = PairedAudit(peer)
                actions = round(args.duration_s / raw.step_dt)
                if actions < 1:
                    parser.error("Audit requires at least one policy action")
                obs = env.get_observations()
                with torch.no_grad():
                    for _ in range(actions):
                        obs, _, dones, _ = env.step(policy(obs))
                        policy.reset(dones)
                identity.update(
                    experiment="paired native starts",
                    peer_scope=other,
                    peer_root_weights=peer.weights.root_weights,
                    peer_sha256=hashlib.sha256(args.audit_peer.read_bytes()).hexdigest(),
                    policy_actions=actions,
                    statistics=opt.audit.summary(),
                    first_step_max_relative_error=opt.audit.parity,
                    rejections={
                        opt.audit.label(opt.optimizer): opt.rejections.sum().item(),
                        opt.audit.label(peer): opt.audit.peer_rejections.sum().item(),
                    },
                )
                args.output.write_text(json.dumps(identity, indent=2, default=str, allow_nan=False))
                sys.exit(0)
            if args.train_updates:
                if workers > 1:
                    torch.distributed.init_process_group(
                        "nccl", rank=rank, world_size=workers, device_id=torch.device("cuda:0")
                    )
                    check_replicas(opt.optimizer.weights)
                if args.a8_budgets:
                    opt.optimizer.sample_budgets(args.seed + 100000)
                    identity["training_budgets"] = A8_BUDGETS
                trainer = Trainer(opt.optimizer.weights, args.train_updates)
                opt.trainer = trainer
                if args.perturb_target_rad:
                    opt.perturbation = TargetPerturbation(opt, args.perturb_target_rad, args.seed)
                obs = env.get_observations()
                steps = 0
                with torch.no_grad():
                    while not trainer.complete:
                        actions = policy(obs)
                        if not torch.isfinite(actions).all():
                            raise RuntimeError("Training policy returned a nonfinite action")
                        previous = len(trainer.metrics)
                        obs, _, dones, _ = env.step(actions)
                        policy.reset(dones)
                        steps += 1
                        if len(trainer.metrics) == previous:
                            raise RuntimeError("No online updates during a policy action")
                        if args.embodied and not joint and steps == 1:
                            props = opt.optimizer.features[[0, 1, 3, 4], :, 42:52]
                            if not torch.isfinite(props).all() or bool(props.any()) != opt.optimizer.inertia:
                                raise RuntimeError("Unexpected physical input channels")
                            identity["inertia_input_ranges"] = torch.stack((props.amin(1), props.amax(1)), 1).tolist()
                        if rank == 0:
                            print(
                                "Training updates",
                                len(trainer.metrics),
                                "workers",
                                workers,
                                "rank zero metrics",
                                trainer.metrics[-1],
                                flush=True,
                            )
                if args.a8_budgets:
                    counts = opt.optimizer.budget_counts
                    if workers > 1:
                        torch.distributed.all_reduce(counts)
                    identity["training_budget_counts"] = counts.tolist()
                if workers > 1:
                    check_replicas(opt.optimizer.weights)
                    all_metrics = torch.tensor(trainer.metrics, dtype=torch.float64, device="cuda")
                    torch.distributed.all_reduce(all_metrics, op=torch.distributed.ReduceOp.AVG)
                    changed = torch.tensor(opt.perturbation.changed if opt.perturbation else 0, device="cuda")
                    torch.distributed.all_reduce(changed)
                    torch.distributed.destroy_process_group()
                    if rank:
                        sys.exit(0)
                    trainer.metrics = all_metrics.tolist()
                    if opt.perturbation:
                        opt.perturbation.changed = int(changed)
                    identity["replicas_verified"] = True
                path = args.output.with_suffix(".pt")
                trainer.save(path, opt)
                identity.update(
                    training_rollout=args.train_rollout,
                    skipped_updates=trainer.skipped,
                    updates=len(trainer.metrics),
                    network_seed=394327,
                    policy_actions=steps,
                    perturb_target_rad=args.perturb_target_rad,
                    perturbed_starts=opt.perturbation.changed if opt.perturbation else 0,
                    metric_columns=[
                        "mean_raw_cost_change",
                        "mean_raw_gradient_norm",
                        "parameter_gradient_norm",
                        "mean_accepted_cost_change",
                        "mean_accepted_gradient_norm",
                        "zero_fraction",
                    ],
                    metrics=trainer.metrics,
                    rejections=opt.rejections.sum().item(),
                    trained_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                args.output.write_text(json.dumps(identity, indent=2, default=str, allow_nan=False))
                sys.exit(0)
        count = round(args.duration_s / raw.step_dt)
        assert np.isclose(count * raw.step_dt, args.duration_s)
        completed = torch.zeros(raw.num_envs, dtype=torch.long, device=raw.device)
        successes, first_successes = torch.zeros_like(completed), torch.zeros_like(completed)
        variant_episodes = torch.zeros(len(variants.variant_names), dtype=torch.long, device=raw.device)
        variant_successes = torch.zeros_like(variant_episodes)
        term_counts = {
            name: torch.zeros((), dtype=torch.long, device=raw.device) for name in raw.termination_manager.active_terms
        }
        obs = env.get_observations()
        print("Initial observations ready", flush=True)
        torch.cuda.synchronize(raw.device)
        start = time.perf_counter()
        max_contacts = 0
        history = []
        with torch.inference_mode():
            for step in range(1, count + 1):
                previous_variants = variants.variant_ids.clone().long()
                actions = policy(obs)
                if not torch.isfinite(actions).all():
                    bad = torch.nonzero(~torch.isfinite(actions).all(dim=-1)).flatten().tolist()
                    raise RuntimeError(f"Nonfinite policy action at step {step}, environments {bad}")
                obs, _, dones, _ = env.step(actions)
                policy.reset(dones)
                selected = dones > 0
                successful = selected & raw.termination_manager.get_term("success")
                first_successes += (successful & (completed == 0)).long()
                completed += selected.long()
                successes += successful.long()
                variant_episodes += torch.bincount(previous_variants[selected], minlength=len(variant_episodes))
                variant_successes += torch.bincount(previous_variants[successful], minlength=len(variant_successes))
                for name, value in term_counts.items():
                    value += (selected & raw.termination_manager.get_term(name)).sum()
                if step % 10 == 0 or step == count:
                    torch.cuda.synchronize(raw.device)
                    elapsed = time.perf_counter() - start
                    episodes, wins = int(completed.sum()), int(successes.sum())
                    contact_count = int(backend.contacts.rigid_contact_count.numpy()[0])
                    if contact_count >= backend.contacts.rigid_contact_max:
                        raise RuntimeError("Global contact capacity exhausted")
                    max_contacts = max(max_contacts, contact_count)
                    if args.solver != "mjwarp":
                        if not torch.isfinite(backend.solver.last_residual).all():
                            raise RuntimeError("Nonfinite constraint residual")
                    q = backend.state_0.body_q.numpy()
                    qd = backend.state_0.body_qd.numpy()
                    if not np.isfinite(q).all() or not np.isfinite(qd).all():
                        raise RuntimeError("Nonfinite physical state")
                    point = {
                        "step": step,
                        "simulated_s": step * raw.step_dt,
                        "elapsed_s": elapsed,
                        "successes": wins,
                        "episodes": episodes,
                        "max_linear_speed_m_s": float(np.linalg.norm(qd[:, :3], axis=1).max()),
                        "max_angular_speed_rad_s": float(np.linalg.norm(qd[:, 3:], axis=1).max()),
                    }
                    if args.solver == "nedo":
                        point["rejected_world_updates"] = opt.rejections.sum().item()
                        point["median_gradient_norm"] = backend.solver.last_residual.norm(dim=1).median().item()
                    model = backend.model
                    kinds = model.joint_type.numpy()
                    fixed_anchor = np.isin(kinds, [int(newton.JointType.FIXED), int(newton.JointType.REVOLUTE)])
                    anchors = []
                    for body, local in (
                        (model.joint_parent.numpy(), model.joint_X_p.numpy()),
                        (model.joint_child.numpy(), model.joint_X_c.numpy()),
                    ):
                        anchor = local[:, :3].copy()
                        valid = body >= 0
                        pose = q[body[valid]]
                        local_pos = local[valid, :3]
                        quat_vec = pose[:, 3:6]
                        anchor[valid] = (
                            pose[:, :3]
                            + local_pos
                            + 2 * np.cross(quat_vec, np.cross(quat_vec, local_pos) + pose[:, 6:7] * local_pos)
                        )
                        anchors.append(anchor)
                    point["max_fixed_or_revolute_anchor_gap_m"] = float(
                        np.linalg.norm((anchors[0] - anchors[1])[fixed_anchor], axis=1).max()
                    )
                    history.append(point)
                    result = dict(
                        identity,
                        complete=step == count and args.benchmark_steps == 0,
                        evaluation_complete=step == count,
                        requested_duration_s=args.duration_s,
                        steps=step,
                        simulated_s_per_env=step * raw.step_dt,
                        episodes=episodes,
                        successes=wins,
                        success_rate=wins / episodes if episodes else None,
                        elapsed_s=elapsed,
                        first_episode_completed=int((completed > 0).sum()),
                        first_episode_successes=int(first_successes.sum()),
                        max_contacts=max_contacts,
                        termination_counts={name: int(value) for name, value in term_counts.items()},
                        variants={
                            name: {"episodes": int(variant_episodes[i]), "successes": int(variant_successes[i])}
                            for i, name in enumerate(variants.variant_names)
                        },
                        history=history,
                    )
                    temporary = args.output.with_suffix(".tmp")
                    temporary.write_text(json.dumps(result, indent=2, default=str))
                    temporary.replace(args.output)
                    print(
                        f"Progress {step}/{count}: {wins}/{episodes} successful episodes, {elapsed:.1f}s elapsed",
                        flush=True,
                    )
        if args.benchmark_steps:
            result["benchmark"] = measure(raw, env, policy, obs, args.benchmark_steps)
            result["complete"] = True
            temporary = args.output.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2, default=str))
            temporary.replace(args.output)
            print("Benchmark:", json.dumps(result["benchmark"], indent=2), flush=True)
    finally:
        env.close()
