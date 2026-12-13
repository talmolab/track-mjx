"""SuperMimic training loop: collection, updates, evaluation, logging and checkpoints."""

import logging
import math
import time
from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from jax import Array
from omegaconf import DictConfig, OmegaConf
from vnl_playground.tasks.wrappers import TrackMjxObsWrapper

from track_mjx.agent import checkpointing, wandb_logging
from track_mjx.agent.supermimic.heads import Reference, State, build_reference
from track_mjx.agent.supermimic.learner import Buffer, Metrics, SuperMimic
from track_mjx.agent.supermimic.networks import Policy, make_inference_fn, saved_policy
from track_mjx.imitation import get_imitation_episode_length

if TYPE_CHECKING:
    from vnl_playground.tasks.rodent.imitation import Imitation

ERRORS = ("root_pos_err_mm", "root_ori_err_deg", "body_pos_err_mm", "joint_err_deg")


def make_eval_fn(
    learner: SuperMimic, env: TrackMjxObsWrapper, ref: Reference
) -> Callable[[Policy, Array], Metrics]:
    """Every clip of ``ref`` plays once from frame 0 with the deterministic policy until
    the environment ends it; a clip fails if it terminates before the reference ends.
    Errors average over the steps of running episodes."""
    h = learner.heads
    n_clips, steps = ref.root_pos.shape[0], get_imitation_episode_length(env)
    v_reset = jax.vmap(lambda k, c: env.reset(k, clip_idx=c, start_frame=0))
    v_step = jax.vmap(env.step)
    deg, mm = 180.0 / math.pi, h.mm_per_unit

    def eval_fn(policy: Policy, key: Array) -> Metrics:
        def body(carry: tuple, _: None) -> tuple[tuple, None]:
            state, alive, ret, failed, length, sums = carry
            goal, obs = learner.inputs(state)
            a = learner.act(policy, obs, goal, key, deterministic=True)[0]
            state = v_step(state, a)
            S = State.from_data(state.data.qpos, state.data.qvel, state.data.act)
            fk = h.kinematics(S, state.info["action"])
            r = ref.at(*h.reference_index(state.info))
            dot = jnp.sum(fk.xquat[..., h.root_id, :] * r.root_quat, -1)
            body_err = jnp.linalg.norm(r.bodies - h.bodies(fk), axis=-1)
            errors = (
                mm * jnp.linalg.norm(r.root_pos - S.p, axis=-1),
                deg * jnp.arccos(jnp.clip(2 * dot**2 - 1, -1.0, 1.0)),
                mm * body_err.mean(-1),
                deg * jnp.abs(r.joints - S.q).mean(-1),
            )
            sums = tuple(s + jnp.where(alive, e, 0.0) for s, e in zip(sums, errors))
            ret = ret + jnp.where(alive, state.reward, 0.0)
            length = length + alive
            failed = failed | (alive & (state.metrics["terminations/any"] > 0))
            alive = alive & (state.done == 0)
            return (state, alive, ret, failed, length, sums), None

        state = v_reset(jax.random.split(key, n_clips), jnp.arange(n_clips))
        zeros, false = jnp.zeros(n_clips), jnp.zeros(n_clips, bool)
        carry = (state, ~false, zeros, false, zeros, (zeros,) * len(ERRORS))
        (_, _, ret, failed, length, sums), _ = jax.lax.scan(body, carry, length=steps)
        n = jnp.maximum(length.sum(), 1.0)
        return {
            "episode_reward": ret.mean(),
            "norm_return": (ret / (steps * h.max_step_reward)).mean(),
            "avg_episode_length": length.mean(),
            "fail_frac": failed.mean(),
        } | {k: s.sum() / n for k, s in zip(ERRORS, sums)}

    return eval_fn


def summarize(window: list[Metrics], max_step_reward: float) -> dict[str, float]:
    """Means of the learner's metrics over a window of iterations, and per-step or
    per-episode averages of the collection sums (``sim/``)."""
    learn, sums = defaultdict(list), defaultdict(float)
    for m in jax.device_get(window):
        for k, v in m.items():
            if k.startswith("sim/"):
                sums[k[4:]] += float(v)
            else:
                learn[k].append(float(v))
    steps, eps = max(sums["steps"], 1.0), max(sums["done"], 1.0)
    ep_return, ep_length = sums["episode_return"], sums["episode_length"]
    rewards = {k: v for k, v in sums.items() if k.startswith("rewards/")}
    return (
        {f"training/{k}": float(np.mean(v)) for k, v in learn.items()}
        | {
            "training/sim_episode_length": ep_length / eps,
            "training/sim_episode_reward": ep_return / eps,
            "training/sim_episode_reward_norm": ep_return
            / (max(ep_length, 1.0) * max_step_reward),
            "training/sim_termination_frac": sums["termination"] / eps,
            "training/sim_reward": sums["reward"] / steps,
        }
        | {f"training/sim_{k}": v / steps for k, v in rewards.items()}
    )


def train(
    environment: TrackMjxObsWrapper,
    eval_env_test_set: TrackMjxObsWrapper | None,
    cfg: DictConfig,
    ckpt_mgr: ocp.CheckpointManager,
    policy_params_fn: Callable[..., None],
) -> None:
    """Train on ``environment`` (``num_envs`` worlds; it also evaluates the training
    clips) and evaluate the held-out clips of ``eval_env_test_set``. Resumes from the
    latest checkpoint (the replay buffer is not saved; the warm-up refills it).
    ``policy_params_fn``: ``wandb_logging.rollout_logging_fn`` with its environment."""
    tc = cfg.train_setup.train_config
    learner = SuperMimic(environment, cfg.network_config, tc)
    h = learner.heads
    # environment-step budget and intervals, as for PPO; an iteration takes 1 / utd
    # vectorized steps on average
    steps_per_it = tc.num_envs / tc.utd
    iterations = round(tc.num_timesteps / steps_per_it)
    eval_every = round(cfg.train_setup.eval_every / steps_per_it)
    reset_every = round(cfg.train_setup.reset_every / steps_per_it)
    # the saved config describes the policy for ``checkpointing.load_policy``
    config = cast("dict", OmegaConf.to_container(cfg, resolve=True))
    config["network_config"] |= {
        "obs_sizes": {"task_obs": h.goal_dim, "proprioception": h.obs_dim},
        "action_size": h.nu,
    }
    make_policy = make_inference_fn(
        OmegaConf.create(config["network_config"]), h.reference_length
    )
    logging_policy = jax.jit(lambda params, obs, key: make_policy(params)(obs, key))

    t0 = time.time()
    spf = h.steps_per_frame
    ref = build_reference(cast("Imitation", environment.env), spf)
    tests = [eval_env_test_set] if eval_env_test_set is not None else []
    eval_sets = [("eval", environment, ref)] + [
        ("eval/test_set", e, build_reference(cast("Imitation", e.env), spf))
        for e in tests
    ]
    evaluators = [(k, jax.jit(make_eval_fn(learner, e, r))) for k, e, r in eval_sets]
    logging.info("Reference tables built (%.1fs)", time.time() - t0)

    key_ts, key_env, key_eval = jax.random.split(jax.random.key(tc.seed), 3)
    ts = learner.init(key_ts)
    start_it, env_steps = 0, 0
    latest = ckpt_mgr.latest_step()
    if latest is not None:
        restore = ocp.args.Composite(train_state=ocp.args.StandardRestore(ts))
        ts = ckpt_mgr.restore(latest, args=restore)["train_state"]
        start_it, env_steps = latest, checkpointing.restore_env_steps(ckpt_mgr, latest)
        logging.info("Resumed SuperMimic from iteration %d", latest)

    def evaluate_and_save(it: int) -> dict[str, float]:
        metrics = {}
        for name, eval_fn in evaluators:
            t = time.time()
            m = jax.device_get(eval_fn(ts.pi_avg, key_eval))
            metrics |= {f"{name}/{k}": float(v) for k, v in m.items()}
            metrics[f"{name}/epoch_eval_time"] = time.time() - t
        logging.info("Evaluation at iteration %d: %s", it, metrics)
        policy = saved_policy(ts.pi_avg)
        policy_params_fn(
            current_step=it,
            jit_logging_inference_fn=logging_policy,
            params=policy,
            policy_params_fn_key=jax.random.fold_in(key_eval, it),
        )
        checkpointing.save(ckpt_mgr, it, policy, ts, config, env_steps)
        return metrics

    reset = jax.jit(learner.reset)
    envs = reset(key_env)
    buf = Buffer.init(tc.buffer_steps, tc.num_envs, h.state_dim, h.nu)
    collect = jax.jit(learner.collect, static_argnames="n", donate_argnums=(0, 1, 2))
    update_wm = jax.jit(learner.update_world_model, donate_argnums=0)
    update = jax.jit(learner.update, donate_argnums=0)

    # the warm-up reuses the per-iteration collect size, so it adds no compilation
    t0 = time.time()
    chunk = int(1.0 / tc.utd)
    n_warm = -(-tc.warmup_steps // chunk)
    for _ in range(n_warm):
        ts, envs, buf, _ = collect(ts, envs, buf, n=chunk)
    env_steps += n_warm * chunk * tc.num_envs
    logging.info("Warm-up: %d steps (%.1fs)", n_warm * chunk, time.time() - t0)

    t_start = t_log = time.time()
    step_acc, window = 0.0, []
    for it in range(start_it, iterations):
        step_acc += 1.0 / tc.utd
        n = int(step_acc)
        step_acc -= n
        ts, envs, buf, m_sim = collect(ts, envs, buf, n=n)
        i = jnp.asarray(it)
        ts, m = (
            update(ts, buf, ref, i) if it >= tc.wm_only_iters else update_wm(ts, buf, i)
        )
        window.append(m | {f"sim/{k}": v for k, v in m_sim.items()})
        window[-1]["sim/steps"] = n * tc.num_envs
        env_steps += n * tc.num_envs
        done = it + 1
        if done % reset_every == 0:
            # auto-resets return each world to its cached start; draw new ones, as
            # ff_ppo does every reset_every steps
            envs = reset(jax.random.fold_in(key_env, done))
        if done % tc.log_every and done % eval_every:
            continue
        metrics = summarize(window, h.max_step_reward) | {
            "training/iteration": done,
            "training/it_per_s": len(window) / (time.time() - t_log),
            "training/walltime": time.time() - t_start,
        }
        window, t_log = [], time.time()
        ret = metrics["training/sim_episode_reward_norm"]
        ts = learner.start_pi_lr_decay(ts, done, ret)
        if done % eval_every == 0:
            metrics |= evaluate_and_save(done)
        wandb_logging.wandb_progress(env_steps, metrics)
        logging.info(
            "it %d | %.3f h | wm %.4f | imag reward %.3g | sim reward %.3f | %.2f it/s",
            done,
            metrics["training/walltime"] / 3600,
            metrics["training/wm/err_last"],
            metrics.get("training/pi/imag_reward", math.nan),
            metrics["training/sim_reward"],
            metrics["training/it_per_s"],
        )
    ckpt_mgr.wait_until_finished()
