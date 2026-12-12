"""Rollout generation utilities for VNL imitation learning environments.

This module provides functions to create VNL environments and generate policy
rollouts with optional logging of activations, metrics, and sensor data.
Rollouts can be used for evaluation, visualization, or data collection.

Supports both feedforward and recurrent policies.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
from jax import numpy as jnp
from ml_collections import config_dict
from mujoco_playground._src import mjx_env
from omegaconf import DictConfig, OmegaConf
from vnl_playground import registry
from vnl_playground.tasks import wrappers as vnl_wrappers

from track_mjx.imitation import (
    get_imitation_episode_length,
    get_rollout_reference_qpos,
    get_rollout_reset_kwargs,
)


def create_environment(
    env_config: dict[str, Any] | DictConfig,
    reference_data_path: str | Path | None = None,
    clip_indices: Sequence[int] | None = None,
    num_worlds: int = 1,
) -> mjx_env.MjxEnv:
    """Create a VNL imitation learning environment from a configuration.

    Uses the vnl-playground registry to create the environment with reference
    clips, returning nested dictionary observations:
        {'state': {'task_obs': ..., 'proprioception': ...},
         'privileged_state': {'task_obs': ..., 'proprioception': ...}}

    Args:
        env_config: Environment configuration only (not the full training
            config). Must contain env_name, reference_data_path, clip_length,
            and optionally clip_indices.
        reference_data_path: Override for the reference clip H5 file path.
            When provided, takes precedence over ``env_config.reference_data_path``.
        clip_indices: Override for the clip indices to keep.
            When provided, takes precedence over ``env_config.clip_indices``.
        num_worlds: Number of environments sharing the MJX-Warp model. This
            controls allocation of per-world contact capacity for batched Warp
            rollouts and defaults to 1 for a single rollout.

    Returns:
        A Brax-compatible environment with nested dictionary observations.

    Example:
        >>> cfg, cfg_dict, env_cfg_ml = utils.prepare_config(cfg)
        >>> env = create_environment(cfg.env_config)
        >>> state = env.reset(jax.random.key(0))
        >>> print(state.obs.keys())  # dict_keys(['state', 'privileged_state'])

        >>> env = create_environment(
        ...     cfg.env_config, reference_data_path="/data/my_clips.h5"
        ... )
    """
    if isinstance(env_config, DictConfig):
        env_cfg_dict = OmegaConf.to_container(env_config, resolve=True)
    else:
        env_cfg_dict = dict(env_config)

    env_cfg_ml = config_dict.ConfigDict(env_cfg_dict)

    data_path = (
        str(reference_data_path)
        if reference_data_path is not None
        else env_cfg_ml.reference_data_path
    )
    selected_clip_indices = (
        list(clip_indices)
        if clip_indices is not None
        else env_cfg_ml.get("clip_indices", None)
    )

    env_name = env_cfg_ml.env_name
    reference_clips = registry.load_reference_clips(
        env_name,
        data_path=data_path,
        n_frames_per_clip=env_cfg_ml.clip_length,
        clip_indices=selected_clip_indices,
    )
    env = registry.load(
        env_name,
        config=env_cfg_ml,
        clips=reference_clips,
        flatten_obs=False,
        num_worlds=num_worlds,
    )
    return vnl_wrappers.TrackMjxObsWrapper(env)


def _without_impl(state: mjx_env.State) -> mjx_env.State:
    """``state`` without ``data._impl``: the copy a rollout stacks per step.

    ``_impl`` holds the backend's contact and constraint buffers. Under MuJoCo-Warp the
    contact pool is sized for the whole training batch (``naconmax``) even in a one-env
    rollout, so stacking it costs a batch-sized pool per step. The exports here read
    only public fields (qpos, time) plus info/metrics/reward.
    """
    return state.replace(data=state.data.replace(_impl=None))


def create_rollout_generator(
    cfg: dict[str, Any] | DictConfig,
    env: mjx_env.MjxEnv,
    inference_fn: Callable,
    model: str | None = None,
    log_full_states: bool = False,
    log_activations: bool = False,
    log_metrics: bool = False,
    log_sensor_data: bool = False,
    init_hidden_fn: Callable[[int], Any] | None = None,
) -> Callable[[int | None, int], dict[str, Any]]:
    """Generate dense clip playback or a full sparse imitation episode.

    Each rollout uses these conventions:
    - reset at `start_frame=0` for dense tasks, or the default pose for sparse
    - build rollout states by prepending the initial state to scan outputs
    - export dense reward targets or sparse cyclic visualization poses
    - return a jitted rollout function

    Full-clip playback continues past task termination. Dense training episodes end
    earlier when the future-reference window leaves the clip.
    Sparse exports follow the renderer's cyclic clip range; elastic matching
    does not have a single reference pose for each policy step.
    Recurrent behavior is inferred from `init_hidden_fn`; `model` is retained
    only for backward-compatible call sites.

    Args:
        log_full_states: If True, include the stacked rollout states in the
            result dict under ``rollout_states``.
    """
    is_recurrent = init_hidden_fn is not None
    if model is None:
        model = "recurrent" if is_recurrent else "mlp"
    elif is_recurrent and model == "mlp":
        raise ValueError(
            "init_hidden_fn was provided, but model='mlp'. "
            "Use model='recurrent'/'lstm' or omit model."
        )
    elif not is_recurrent and model in ("lstm", "recurrent"):
        raise ValueError(
            f"model='{model}' requires init_hidden_fn, but none was provided."
        )

    num_steps = get_imitation_episode_length(env)
    reset_kwargs = get_rollout_reset_kwargs(env)

    jit_inference_fn = jax.jit(inference_fn)
    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    def generate_rollout(clip_idx: int | None = None, seed: int = 42) -> dict[str, Any]:
        rollout_key = jax.random.key(seed)
        rollout_key, reset_rng, act_rng = jax.random.split(rollout_key, 3)

        init_state = jit_reset(reset_rng, clip_idx=clip_idx, **reset_kwargs)

        def _step_fn_mlp(carry, _):
            state, rng = carry
            rng, new_rng = jax.random.split(rng)
            ctrl, extras = jit_inference_fn(state.obs, rng)
            next_state = jit_step(state, ctrl)

            joint_force = next_state.data.cfrc_ext if log_sensor_data else None
            sensor_reading = next_state.data.sensordata if log_sensor_data else None
            activations = extras["activations"] if log_activations else None

            return (next_state, new_rng), (
                _without_impl(next_state),
                ctrl,
                activations,
                joint_force,
                sensor_reading,
            )

        def _step_fn_recurrent(carry, _):
            state, rng, hidden = carry
            rng, new_rng = jax.random.split(rng)
            ctrl, extras, new_hidden = jit_inference_fn(state.obs, hidden, rng)
            next_state = jit_step(state, ctrl)

            joint_force = next_state.data.cfrc_ext if log_sensor_data else None
            sensor_reading = next_state.data.sensordata if log_sensor_data else None
            activations = extras["activations"] if log_activations else None

            return (next_state, new_rng, new_hidden), (
                _without_impl(next_state),
                ctrl,
                hidden,
                activations,
                joint_force,
                sensor_reading,
            )

        if not is_recurrent:
            init_carry = (init_state, act_rng)
            (
                (_, _),
                (
                    states,
                    ctrls,
                    activations,
                    joint_forces,
                    sensor_readings,
                ),
            ) = jax.lax.scan(_step_fn_mlp, init_carry, None, length=num_steps)
        else:
            hidden = jax.tree.map(lambda x: x[0], init_hidden_fn(1))
            init_carry = (init_state, act_rng, hidden)
            (
                (_, _, _),
                (
                    states,
                    ctrls,
                    _stacked_hidden,
                    activations,
                    joint_forces,
                    sensor_readings,
                ),
            ) = jax.lax.scan(_step_fn_recurrent, init_carry, None, length=num_steps)

        def prepend(element, arr):
            if arr.ndim == 0:
                return arr
            return jnp.concatenate([element[None], arr])

        rollout_states = jax.tree.map(prepend, _without_impl(init_state), states)

        qposes_ref = get_rollout_reference_qpos(
            env, rollout_states.data, rollout_states.info
        )

        result = {
            "qposes_ref": qposes_ref,
            "qposes_rollout": rollout_states.data.qpos,
            "ctrl": ctrls,
            "state_rewards": rollout_states.reward,
        }

        if log_full_states:
            result["rollout_states"] = rollout_states

        if log_metrics:
            rollout_metrics = {}
            metric_names = OmegaConf.select(
                cfg, "logging_config.rollout_metrics", default=[]
            )
            for metric_name in metric_names:
                rollout_metrics[f"{metric_name}s"] = rollout_states.metrics[metric_name]
            result["rollout_metrics"] = rollout_metrics

        if log_activations and activations is not None:
            result["activations"] = activations

        if log_sensor_data:
            if joint_forces is not None:
                result["joint_forces"] = joint_forces
            if sensor_readings is not None:
                result["sensor_readings"] = sensor_readings

        return result

    return jax.jit(generate_rollout)
