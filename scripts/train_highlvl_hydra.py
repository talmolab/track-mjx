"""Unified high-level decoder transfer training script.

Trains a high-level policy that outputs latent intentions to a frozen pretrained
mimic decoder. Supports any task environment registered in vnl-playground.

Usage:
    # Basic usage (any registered task)
    python train_highlvl.py --task RodentBowlEscape --mimic.checkpoint 260210_013247_285744
    python train_highlvl.py --task RodentRearing --mimic_checkpoint 260210_013247_285744
    python train_highlvl.py --task MyCustomTask --mimic_checkpoint 260210_013247_285744

    # With PPO overrides
    python train_highlvl.py --task RodentRearing \\
        --mimic_checkpoint 260210_013247_285744 \\
        --num_timesteps 1e8 --entropy_cost 0.1

    # With env config overrides (dot notation for nested)
    python train_highlvl.py --task RodentBowlEscape \\
        --mimic_checkpoint 260210_013247_285744 \\
        --env "target_speed=1.5 ctrl_dt=0.02"

    # With custom observation keys for policy/value networks
    python train_highlvl.py --task RodentBowlEscape \\
        --mimic_checkpoint 260210_013247_285744 \\
        --policy_obs_key state --value_obs_key privileged_state

    # Warp backend (full-collision rodent model)
    python train_highlvl.py --task RodentBowlEscape \\
        --mimic_checkpoint 260131_223134_344901 \\
        --env "mujoco_impl=warp" --num_envs 1024

Resume: a run records its id under ``resume_key`` -- by default the Slurm job /
array-task id, so a requeued job picks its run back up (same id, checkpoint dir and
wandb run) from the newest saved step and trains only the rest of
``ppo.num_timesteps``. Params and the obs normalizer are restored; the optimizer and
env states start fresh. ``resume_key=<name>`` lets any job resume the run (see
highlvl_worker.py); ``resume_on_requeue=false`` turns it off.

``stop_deadline`` (unix time, or ``auto`` = this Slurm job's end): after each epoch,
stop if another epoch would not finish in time, exiting with EXIT_DEADLINE (75) right
after the checkpoint, so a time limit costs no training.

Checkpoints (one orbax CheckpointManager under the run's dir, params in
``<step>/default``):
  - ``checkpoint_every``: brax's epoch length in env steps. Each epoch saves a
    "latest" checkpoint that replaces the previous one, so a preemption loses at most
    one epoch. ``null`` = one epoch per ``eval_every``, every epoch an eval (as before).
  - ``ppo.eval_every``: the first epoch past each multiple runs brax's evaluator plus the
    rollout/video, and its checkpoint is kept for good (so is the last epoch's).
  - ``monitor``: eval metrics (``name`` or ``name:min``; max by default) whose best
    checkpoint is kept; ``best_steps.json`` names each one's step.
That is 1 + |monitor| + num_timesteps // eval_every checkpoints at most, fewer when
they coincide.
"""

import os

os.environ.pop("SLURM_CPU_BIND", False)
xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=True"
os.environ["XLA_FLAGS"] = xla_flags
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"

import dataclasses
import functools
import json
import re
import subprocess
import time
from datetime import datetime
from typing import Any

import hydra
import jax
import numpy as np
import orbax.checkpoint as ocp
import wandb
import traceback
import sys
from omegaconf import DictConfig
from brax.training import acting
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from etils import epath
from omegaconf import OmegaConf
from orbax.checkpoint import checkpoint_managers

from vnl_playground import registry
from vnl_playground.tasks import wrappers as rodent_wrappers
from track_mjx.agent import checkpointing
from track_mjx.agent.ff_ppo import ppo_networks as ff_ppo_networks
from track_mjx.agent import networks as hl_networks
from utils import (
    apply_env_overrides,
    configure_warp_backend,
    create_base_parser,
    create_policy_params_fn,
    create_ppo_params,
    flatten_env_overrides,
    get_training_params,
    make_logging_inference_fn,
    parse_env_overrides_str,
    setup_jax_cache,
)

setup_jax_cache()

EXIT_DEADLINE = 75  # stopped early for the job's time limit; resumable


class _DeadlineStop(Exception):
    """Raised after an eval when the next interval would overrun ``stop_deadline``."""


def load_mimic_checkpoint(checkpoint_path: str, step: int | None = None) -> tuple:
    """Load mimic checkpoint config and decoder policy."""
    if os.path.isabs(checkpoint_path):
        full_path = checkpoint_path
    else:
        full_path = hydra.utils.to_absolute_path(
            f"./model_checkpoints/{checkpoint_path}"
        )

    mimic_cfg = OmegaConf.create(checkpointing.load_config_from_checkpoint(full_path))
    decoder_policy_fn = ff_ppo_networks.make_decoder_policy_fn(full_path, step=step)
    return mimic_cfg, decoder_policy_fn


def create_env_config(task_name: str, mimic_cfg: Any):
    """Create environment config inheriting ctrl_dt from mimic."""
    env_cfg = registry.get_default_config(task_name)
    env_cfg.ctrl_dt = mimic_cfg.env_config.ctrl_dt
    return env_cfg


def create_environments(
    task_name: str,
    env_cfg: Any,
    decoder_policy_fn,
    intention_size: int,
    highlvl_obs_key: str,
    policy_obs_key: str = "state",
    value_obs_key: str = "state",
    latent_scale: float = 1.0,
):
    """Create training and eval environments with HighLevelWrapper."""
    wrapper_kwargs = dict(
        decoder_inference_fn=decoder_policy_fn,
        latent_size=intention_size,
        policy_obs_key=policy_obs_key,
        value_obs_key=value_obs_key,
        highlvl_obs_key=highlvl_obs_key,
        lowlvl_obs_key="proprioception",
        latent_scale=latent_scale,
    )
    env = rodent_wrappers.HighLevelWrapper(
        registry.load(task_name, config=env_cfg, clips=None, flatten_obs=False),
        **wrapper_kwargs,
    )
    eval_env = rodent_wrappers.HighLevelWrapper(
        registry.load(task_name, config=env_cfg, clips=None, flatten_obs=False),
        **wrapper_kwargs,
    )
    return env, eval_env


def _slurm_job_key() -> str | None:
    """This Slurm job's id, stable across requeues (array-task aware); None off Slurm."""
    job, task = os.environ.get("SLURM_ARRAY_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")
    if job and task:
        return f"{job}_{task}"
    return os.environ.get("SLURM_JOB_ID")


def _resume_file(cfg: DictConfig) -> epath.Path | None:
    """Where this run records its id for a resume; None if resume is off or no key."""
    if not cfg.get("resume_on_requeue", True):
        return None
    key = cfg.get("resume_key", None)
    if key is None:
        job = _slurm_job_key()
        key = None if job is None else f"slurm_{job}"
    if key is None:
        return None
    name = re.sub(r"[^A-Za-z0-9_.=-]+", "__", str(key))
    return epath.Path(cfg.checkpoint_dir).resolve() / ".resume" / f"{name}.json"


def _deadline(cfg: DictConfig) -> float | None:
    """``stop_deadline`` as unix time: a number, ``auto`` (this Slurm job's end), or None."""
    value = cfg.get("stop_deadline", None)
    if value in (None, "", "none", "null"):
        return None
    if str(value) != "auto":
        return float(value)
    job = _slurm_job_key()  # <array>_<task>: a bare array id would list every task
    if job is None:
        return None
    out = subprocess.run(
        ["squeue", "-h", "-j", job, "-o", "%e"], capture_output=True, text=True
    ).stdout.strip()
    try:
        return datetime.strptime(out, "%Y-%m-%dT%H:%M:%S").timestamp()
    except ValueError:
        print(f"stop_deadline=auto: no end time for job {job} ({out!r}); not stopping early")
        return None


def _latest_step(ckpt_path: epath.Path) -> int | None:
    """Newest finished checkpoint step (orbax commits by renaming a tmp dir)."""
    steps = [int(p.name) for p in ckpt_path.iterdir() if p.is_dir() and p.name.isdigit()]
    return max(steps, default=None)


def _params_dir(step_dir: epath.Path) -> epath.Path:
    """A step's params: ``<step>/default`` from the CheckpointManager, or ``<step>`` for
    runs saved before it (bare PyTreeCheckpointer)."""
    return step_dir / "default" if (step_dir / "default").is_dir() else step_dir


def _parse_monitor(monitor) -> list[tuple[str, str]]:
    """``monitor`` entries (``metric`` or ``metric:min``) as (metric, "max" | "min")."""
    parsed = []
    for entry in monitor or []:
        name, mode = (str(entry).rsplit(":", 1) + ["max"])[:2]
        if mode not in ("max", "min"):
            raise ValueError(f"monitor entry {entry!r}: mode must be max or min")
        parsed.append((name, mode))
    return parsed


@dataclasses.dataclass
class _EvalCheckpoints(checkpoint_managers.PreservationPolicy):
    """Keeps every eval checkpoint: those saved with metrics, plus bare saves from before
    the CheckpointManager (all evals), which orbax would otherwise adopt and delete."""

    ckpt_path: epath.Path

    def should_preserve(self, checkpoints, *, context):
        return [
            c.metrics is not None or not (self.ckpt_path / str(c.step) / "default").is_dir()
            for c in checkpoints
        ]


def _checkpoint_manager(
    ckpt_path: epath.Path, monitor: list[tuple[str, str]]
) -> ocp.CheckpointManager:
    """Keeps the latest checkpoint, every eval checkpoint and the best per monitor metric."""

    def best(name: str, mode: str) -> checkpoint_managers.BestN:
        worst = -np.inf if mode == "max" else np.inf
        return checkpoint_managers.BestN(
            get_metric_fn=lambda m: m.get(name, worst),
            reverse=mode == "min",  # BestN keeps the tail of an ascending sort
            n=1,
            keep_checkpoints_without_metrics=False,
        )

    policy = checkpoint_managers.AnyPreservationPolicy(
        [checkpoint_managers.LatestN(1), _EvalCheckpoints(ckpt_path)]
        + [best(name, mode) for name, mode in monitor]
    )
    options = ocp.CheckpointManagerOptions(
        preservation_policy=policy,
        best_fn=lambda m: 0.0,  # never ranks (the policy does); orbax saves metrics only if set
        enable_async_checkpointing=False,  # done before the next epoch donates the buffers
        create=True,
    )
    return ocp.CheckpointManager(ckpt_path, options=options)


def _make_evaluator(eval_env, make_policy, ppo_params, wrap_env_fn, seed: int):
    """brax's PPO evaluator, built here so evals can be rarer than epochs.

    Same wrapping and key as ppo.train's own (seed -> local_key -> eval_key), so with an
    eval every epoch (``checkpoint_every=null``) the evals match brax's run_evals=True.
    """
    _, local_key = jax.random.split(jax.random.PRNGKey(seed))
    _, _, eval_key = jax.random.split(jax.random.fold_in(local_key, jax.process_index()), 3)
    episode_length, action_repeat = int(ppo_params.episode_length), int(ppo_params.action_repeat)
    env = wrap_env_fn(
        eval_env, episode_length=episode_length, action_repeat=action_repeat, randomization_fn=None
    )
    return acting.Evaluator(
        env,
        functools.partial(make_policy, deterministic=bool(ppo_params.deterministic_eval)),
        num_eval_envs=int(ppo_params.get("num_eval_envs", 128)),
        episode_length=episode_length,
        action_repeat=action_repeat,
        key=eval_key,
    )


def run(cfg: DictConfig):
    """Main training entry point."""
    print(f"Task: {cfg.task}")

    # Load mimic checkpoint
    print(f"Loading mimic checkpoint: {cfg.mimic.checkpoint} step: {cfg.mimic.step}")
    mimic_cfg, decoder_policy_fn = load_mimic_checkpoint(
        cfg.mimic.checkpoint, step=cfg.mimic.step
    )

    # Create configs
    env_cfg = create_env_config(cfg.task, mimic_cfg)
    if cfg.env_overrides is not None:
        # Flatten to dotted leaf keys: a nested dict would replace the whole subtree.
        env_overrides = flatten_env_overrides(
            OmegaConf.to_container(cfg.env_overrides, resolve=True)
        )
    else:
        env_overrides = {}
    ppo_params = cfg.ppo
    # Detect Warp from parsed overrides (before applying to env_cfg)
    default_warp = env_cfg.get("mujoco_impl") == "warp"
    override_warp = env_overrides.get("mujoco_impl") == "warp"
    is_warp = default_warp or override_warp

    if is_warp:
        print("Using warp backend! You may need to lower the number of environments.")

    # Set Warp defaults first, then apply all user overrides (can override naconmax, njmax)
    if is_warp:
        configure_warp_backend(env_cfg, cfg.ppo.num_envs, task_name=cfg.task)
    env_cfg = env_cfg.lock()
    if env_overrides:
        env_cfg.update_from_flattened_dict(env_overrides)

    print(f"env_cfg:\n{env_cfg}")
    print(f"ppo_params:\n{ppo_params}")

    # Setup experiment (include microseconds to avoid run ID collisions). A requeued
    # Slurm job takes back the id it recorded, so it resumes rather than restarts.
    resume_file = _resume_file(cfg)
    resumed = resume_file is not None and resume_file.exists()
    if resumed:
        cfg.logging.id = json.loads(resume_file.read_text())["logging_id"]
    else:
        cfg.logging.id = f"{cfg.task}-highlvl-{cfg.logging.id}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    config_to_save = OmegaConf.to_container(
        cfg, resolve=True, structured_config_mode=True
    )
    config_to_save["env_config"] = env_cfg.to_dict()
    ckpt_path = epath.Path(cfg.checkpoint_dir).resolve() / cfg.logging.id
    ckpt_path.mkdir(parents=True, exist_ok=True)
    if resume_file is not None and not resumed:
        resume_file.parent.mkdir(parents=True, exist_ok=True)
        resume_file.write_text(json.dumps({"logging_id": cfg.logging.id}))
    print(f"Experiment name: {cfg.logging.id}")
    print(f"Checkpoint path: {ckpt_path}")

    # Steps already trained: 0 unless resuming from a saved step.
    step_offset = (_latest_step(ckpt_path) or 0) if resumed else 0
    restore_path = _params_dir(ckpt_path / str(step_offset)) if step_offset > 0 else None
    monitor = _parse_monitor(cfg.get("monitor", None))
    checkpoint_every = cfg.get("checkpoint_every", None)
    ckpt_manager = _checkpoint_manager(ckpt_path, monitor)
    best_file = ckpt_path / "best_steps.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else {}
    if resumed:
        print(f"Resuming requeued run from step {step_offset} ({restore_path})")

    # Initialize wandb
    wandb.init(
        **cfg.logging,
        config=config_to_save,
        notes=f"task: {cfg.task}, mimic: {cfg.mimic.checkpoint}, step: {cfg.mimic.step}",
        **({"resume": "allow"} if resumed else {}),
    )

    deadline = _deadline(cfg)
    if deadline is not None:
        print(f"Stopping before {datetime.fromtimestamp(deadline)} (stop_deadline)")
    margin_s = float(cfg.get("stop_margin_s", 300))
    last_epoch = [time.time()]
    longest_epoch = [0.0]  # eval epochs run longer; the first also compiles: safe overestimates

    def define_summaries(metrics: dict[str, Any]) -> None:
        """Summarize reward/episode-length metrics by their max, others by their mean."""
        for metric in metrics:
            if metric not in wandb.run.summary.keys():
                if "reward" in metric or "episode_length" in metric:
                    mode = "max"
                else:
                    mode = "mean"
                wandb.run.define_metric(metric, summary=mode)

    def wandb_progress(num_steps: int, metrics: dict[str, Any]) -> None:
        """Log training progress metrics to Weights & Biases.

        Adds the step count to metrics and commits the log entry.

        Args:
            num_steps: Current training step count (logged as num_steps_thousands).
            metrics: Dictionary of metric names to values to log.

        Note:
            This function commits the log (unlike other logging functions in this
            module), so it should be called last in a logging batch.
        """
        metrics["num_steps_thousands"] = num_steps + step_offset
        define_summaries(metrics)
        wandb.log(metrics)
        # The checkpoint for this step is already saved (policy_params_fn runs first).
        now = time.time()
        longest_epoch[0] = max(longest_epoch[0], now - last_epoch[0])
        last_epoch[0] = now
        done = num_steps + step_offset >= float(ppo_params.num_timesteps)
        if deadline is not None and not done and now + 1.2 * longest_epoch[0] + margin_s > deadline:
            raise _DeadlineStop(
                f"step {num_steps + step_offset}: next epoch in ~{longest_epoch[0] / 60:.0f} min "
                f"would end after the deadline ({(deadline - now) / 60:.0f} min left)"
            )

    # Create environments
    env, eval_env = create_environments(
        cfg.task,
        env_cfg,
        decoder_policy_fn,
        mimic_cfg.network_config.intention_size,
        cfg.obs_keys.highlvl,
        policy_obs_key=cfg.obs_keys.policy,
        value_obs_key=cfg.obs_keys.value,
        # Scalar in the yaml; a list override is passed through to the wrapper as-is.
        latent_scale=OmegaConf.to_container(cfg.latent_scale)
        if OmegaConf.is_config(cfg.latent_scale)
        else cfg.latent_scale,
    )

    print("Env Observation Sizes:")
    print(f"\t-Task: {env.non_proprioceptive_obs_size}")
    print(f"\t-Proprioceptive: {env.proprioceptive_obs_size}")
    print(f"\t-Total: {env.observation_size}")

    try:
        wandb.log(
            {"spec_file": wandb.Html(env.save_spec("./env_spec.xml", return_str=True))},
            commit=False,
        )
    except Exception as e:
        print(f"Error saving spec: {e}")

    # Setup training: a resumed run trains only what is left of num_timesteps.
    training_params = get_training_params(ppo_params)
    remaining = float(ppo_params.num_timesteps) - step_offset
    if remaining <= 0:
        print(f"Already trained {step_offset} >= num_timesteps; nothing to do.")
        ckpt_manager.close()
        wandb.finish()
        return
    training_params["num_timesteps"] = remaining
    # brax trains num_evals - 1 epochs; evals run on our side (see on_epoch).
    if checkpoint_every is None:
        num_evals = max(int(remaining / ppo_params.eval_every), 1)
    else:
        num_evals = max(round(remaining / float(checkpoint_every)), 1) + 1
    train_seed = (cfg.seed + step_offset) % 2**31
    wrap_env_fn = functools.partial(
        rodent_wrappers.wrap_for_brax_training,
        overflow_truncation=bool(env_cfg.get("overflow_truncation", False)),
    )

    network_factory = functools.partial(
        hl_networks.make_ppo_networks,
        policy_obs_key=cfg.obs_keys.policy,
        value_obs_key=cfg.obs_keys.value,
        **ppo_params.network_factory,
    )
    normalize = lambda x, _y: x
    if training_params["normalize_observations"]:
        print("Normalizing observations")
        normalize = running_statistics.normalize

    train_fn = functools.partial(
        ppo.train,
        **training_params,
        # Fresh env/rng streams after a resume rather than a replay of the first ones.
        seed=train_seed,
        num_evals=num_evals,
        run_evals=False,
        network_factory=network_factory,
        restore_checkpoint_path=restore_path,
        progress_fn=wandb_progress,
        wrap_env_fn=wrap_env_fn,
    )

    # Setup logging
    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)
    rng = jax.random.PRNGKey(cfg.seed)
    start_state = jit_reset(rng)

    # Get observation size as nested dict (Brax handles per-key extraction)
    obs_size = jax.tree.map(lambda x: x.shape[-1], start_state.obs)

    ppo_network = network_factory(
        obs_size,
        env.action_size,
        preprocess_observations_fn=normalize,
    )
    make_logging_policy = make_logging_inference_fn(ppo_network)
    jit_logging_inference_fn = jax.jit(make_logging_policy(deterministic=True))

    policy_params_fn = create_policy_params_fn(
        ppo_params,
        ckpt_path,
        env,
        jit_reset,
        jit_step,
        jit_logging_inference_fn,
        rollout_metrics=cfg.get("rollout_metrics", None),
        rollout_viz=bool(cfg.get("rollout_viz", False)),
        save_checkpoint=False,
    )

    eval_every, total = float(ppo_params.eval_every), float(ppo_params.num_timesteps)
    next_eval = [(step_offset // eval_every + 1) * eval_every if resumed else 0.0]
    evaluator = []  # built at the first eval: it needs brax's make_policy

    def on_epoch(brax_step: int, make_policy, params) -> None:
        """Saves every epoch; evals (and keeps) the first past each eval_every and the last.

        brax counts steps from 0, so they are shifted onto the run's total.
        """
        step = brax_step + step_offset
        if resumed and brax_step == 0:
            return  # the checkpoint we just restored
        metrics = None
        if checkpoint_every is None or step >= next_eval[0] or step >= total:
            next_eval[0] = (step // eval_every + 1) * eval_every
            if not evaluator:
                evaluator.append(
                    _make_evaluator(eval_env, make_policy, ppo_params, wrap_env_fn, train_seed)
                )
            metrics = {k: float(v) for k, v in evaluator[0].run_evaluation(params, {}).items()}
            missing = [name for name, _ in monitor if name not in metrics]
            if missing:
                raise ValueError(f"monitor metrics {missing} not in eval metrics {sorted(metrics)}")
            define_summaries(metrics)
            wandb.log(metrics, commit=False)  # progress_fn commits the step
            policy_params_fn(step, make_policy, params)  # rollout, video, plots
        ckpt_manager.save(step, args=ocp.args.PyTreeSave(params), metrics=metrics, force=True)
        if metrics is not None and monitor:
            for name, mode in monitor:
                prev, value = best.get(name), metrics[name]  # ties go to the later step, as in BestN
                if prev is None or (value >= prev["value"] if mode == "max" else value <= prev["value"]):
                    best[name] = {"step": step, "value": value, "mode": mode}
                    wandb.run.summary[f"best_step/{name}"] = step
            best_file.write_text(json.dumps(best, indent=1))
        if brax_step == 0:
            wandb_progress(0, {})  # brax's progress_fn comes only after training epochs

    try:
        train_fn(environment=env, eval_env=eval_env, policy_params_fn=on_epoch)
    except _DeadlineStop as stop:
        print(f"Stopping early to resume later: {stop}")
        ckpt_manager.close()
        wandb.finish()
        raise SystemExit(EXIT_DEADLINE)
    ckpt_manager.close()
    print("Training complete!")
    wandb.finish()
    if resume_file is not None:
        resume_file.unlink(missing_ok=True)


@hydra.main(
    version_base=None,
    config_path="../track_mjx/config",
    config_name="highlvl",
)
def main(cfg: DictConfig):
    try:
        run(cfg)
    except Exception:
        print("run failed!")
        traceback.print_exc(file=sys.stderr)
        raise
    finally:
        # fflush everything
        sys.stdout.flush()
        sys.stderr.flush()


if __name__ == "__main__":
    main()
