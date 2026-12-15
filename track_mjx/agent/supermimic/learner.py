"""SuperMimic learner. One iteration is ``collect`` followed by ``update``:

1. collect ``1 / utd`` vectorized environment steps with the policy plus Gaussian
   action noise into a replay buffer;
2. fit the world model on k-step windows (autoregressive error in local frames);
3. update the policy by backpropagating the return of ``horizon``-step rollouts
   imagined through the frozen world model, with reward, soft termination, observation
   and goal recomputed by ``Heads`` and a critic bootstrapping the end;
4. fit the critic to TD(lambda) targets over the imagined transitions.

The simulator is only a data source and is never differentiated.
"""

import math
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct
from jax import Array
from mujoco_playground import State as EnvState
from mujoco_playground import wrapper as playground_wrapper
from omegaconf import DictConfig
from vnl_playground.tasks.wrappers import TrackMjxObsWrapper

from track_mjx import training_wrappers
from track_mjx.agent.supermimic import mirror, optim
from track_mjx.agent.supermimic.heads import Heads, Reference, State
from track_mjx.agent.supermimic.networks import (
    MLP,
    Norm,
    Norms,
    Obs,
    Params,
    Policy,
    apply_mlp,
    apply_policy,
    init_policy,
    intention_network,
    policy_inputs,
)
from track_mjx.imitation import get_imitation_episode_length

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vnl_playground.tasks.rodent.imitation import Imitation

Metrics = dict[str, Array]
Opt = tuple[Params, optax.OptState]
WM_OUT_EPS = 1e-4


@struct.dataclass
class Transition:
    s: Array
    s1: Array
    a: Array
    a_last: Array  # info["action"] at s
    a_prev: Array  # info["prev_action"] at s
    clip: Array
    index: Array  # reference index of s
    done: Array
    valid: Array


@struct.dataclass
class Buffer:
    """Device ring buffer of transitions laid out as (time, env)."""

    data: Transition
    ptr: Array
    size: Array

    @staticmethod
    def init(T: int, N: int, state_dim: int, nu: int) -> "Buffer":
        s, a, i, b = (state_dim,), (nu,), jnp.int32, jnp.bool_
        dims = ((s, None), (s, None), (a, None), (a, None), (a, None))
        dims += (((), i), ((), i), ((), b), ((), b))
        data = Transition(*(jnp.zeros((T, N, *d), t) for d, t in dims))
        return Buffer(data, jnp.zeros((), i), jnp.zeros((), i))

    def add(self, tr: Transition) -> "Buffer":
        T = self.data.s.shape[0]
        data = jax.tree.map(lambda b, x: b.at[self.ptr].set(x), self.data, tr)
        return Buffer(data, (self.ptr + 1) % T, jnp.minimum(self.size + 1, T))

    def row(self, age: Array) -> Array:
        """Storage row of an age-ordered time index (0 = oldest)."""
        return (self.ptr - self.size + age) % self.data.s.shape[0]


class Window(NamedTuple):
    S0: State  # (B, ...)
    target: State  # (B, k, ...)
    a: Array  # (B, k, nu)
    mask: Array  # (B, k): valid, and no episode ended before


@struct.dataclass
class Envs:
    """The batched environment and the return and length of its running episodes."""

    state: EnvState
    ep_return: Array
    ep_length: Array


@struct.dataclass
class TrainState:
    wm_params: Params
    pi_params: Params
    critic_params: Params
    wm_opt: optax.OptState
    pi_opt: optax.OptState
    critic_opt: optax.OptState
    norms: Norms
    rng: Array  # raw key data (checkpointable)
    pi_avg: Policy  # averaged policy and normalizers: evaluated and saved
    pi_avg_steps: Array
    pi_lr_decay_at: Array  # iteration the policy lr multiplier started decaying, or -1


class Rates(NamedTuple):
    lr: Array  # world model and critic
    pi_lr: Array
    kl_weight: Array


class Imagined(NamedTuple):
    """(H, B) rewards and termination probabilities, critic inputs (H+1, B, D) at
    s_0..s_H, and per-trajectory survival, undiscounted return and latent KL."""

    r: Array
    d: Array
    x: Array
    survival: Array
    r_sum: Array
    kl: Array


def split_rng(ts: TrainState, n: int) -> tuple[TrainState, Array]:
    keys = jax.random.split(jax.random.wrap_key_data(ts.rng), n + 1)
    return replace(ts, rng=jax.random.key_data(keys[0])), keys[1:]


def apply_update(
    tx: optax.GradientTransformation, opt: Opt, grads: optax.Updates, lr: Array
) -> tuple[Opt, Array]:
    """Optimizer step with an externally scheduled learning rate."""
    params, state = opt
    updates, state = tx.update(grads, state, params)
    params = optax.apply_updates(params, jax.tree.map(lambda u: -lr * u, updates))
    return (cast("Params", params), state), cast("Array", optax.global_norm(grads))


class StepStateWrapper(playground_wrapper.Wrapper):
    """Keeps the state a step reached in ``info["next_state"]``: the auto-reset above
    replaces a finished episode's data with its start but keeps its info."""

    def reset(self, rng: Array) -> EnvState:
        return self._record(self.env.reset(rng))

    def step(self, state: EnvState, action: Array) -> EnvState:
        return self._record(self.env.step(state, action))

    @staticmethod
    def _record(state: EnvState) -> EnvState:
        d = state.data
        state.info["next_state"] = {"qpos": d.qpos, "qvel": d.qvel, "act": d.act}
        return state


class SuperMimic:
    """Model-based imitation learner on a VNL imitation environment.

    The imagined rollout's loop is rematerialized (``jax.checkpoint``): a plain scan's
    backward pass stores every activation of every step, and the unrolled 32-step
    program did not compile in 12 minutes. The world-model and critic loops stay plain
    scans (XLA's GPU compiler fails on the unrolled critic steps, jaxlib 0.10.2).
    """

    def __init__(self, env: TrackMjxObsWrapper, nc: DictConfig, tc: DictConfig) -> None:
        """``env``: the unbatched training environment, which is wrapped as ff_ppo
        wraps it; ``nc``, ``tc``: ``network_config`` and ``train_setup.train_config``."""
        task = cast("Imitation", env.env)
        h = Heads(task, tc.observation_noise, tc.soft_termination_temperature)
        self.heads, self.nc, self.tc = h, nc, tc
        self.env = training_wrappers.wrap_for_brax_training(
            StepStateWrapper(env),
            episode_length=get_imitation_episode_length(env),
            full_reset=False,
        )
        dtype = jnp.dtype(nc.dtype)
        self.wm_dims = (h.state_dim + h.nu, 12 + 2 * h.nj + h.na)  # (in, out)
        self.wm_net = MLP(
            tuple(nc.world_model_layer_sizes),
            self.wm_dims[1],
            act=nn.silu,
            layer_norm=True,
            last_init=nn.initializers.zeros,  # starts as the identity step
            dtype=dtype,
        )
        self.pi_net = intention_network(nc, h.nu)
        self.critic_net = MLP(tuple(nc.critic_layer_sizes), 1, dtype=dtype)
        # left-right mirror (xmimic v2): a mirror-tied policy, mirrored world-model windows
        self.mirror = mirror.Mirror(task, h)
        self.pi_maps = self.mirror.policy_maps(nc)
        self.n_wm_mirror = round(tc.wm_mirror_frac * tc.wm_batch)
        # the first noise_free_frac of the envs collect without action noise
        n_free = round(tc.noise_free_frac * tc.num_envs)
        envs = jnp.arange(tc.num_envs)
        self.noise_scale = jnp.where(envs < n_free, 0.0, tc.action_noise)
        # the learner's reward is per unit time (the environment's times ctrl_dt)
        self.max_step_reward = h.max_step_reward * h.ctrl_dt
        self.v_max = self.max_step_reward / (1 - tc.discounting)
        f = tc.error_floor
        floors = (f.pos,) * 3 + (f.rot,) * 3 + (f.linvel,) * 3 + (f.angvel,) * 3
        floors += (f.q,) * h.nj + (f.qd,) * h.nj + (f.act,) * h.na
        self.err_floor = jnp.asarray(floors)
        clip, mom = optax.clip_by_global_norm(1.0), tc.muon_momentum
        self.tx_wm = optax.chain(clip, optim.muon(optim.world_model_labels, mom))
        pi_muon = optim.muon(optim.policy_labels, mom, b2=0.95)
        self.tx_pi = optax.chain(clip, optax.clip(0.1), pi_muon)
        self.tx_critic = optax.chain(clip, optax.scale_by_adam())

    def init(self, key: Array) -> TrainState:
        h = self.heads
        k_wm, k_pi, k_v, key = jax.random.split(key, 4)
        wm_params = self.wm_net.init(k_wm, jnp.zeros((1, self.wm_dims[0])))
        pi_params = init_policy(self.pi_net, k_pi, h.obs_dim, h.goal_dim)
        pi_params = mirror.project_params(pi_params, self.pi_maps, init=True)
        critic_params = self.critic_net.init(k_v, jnp.zeros((1, h.critic_dim)))
        dims = (h.obs_dim, h.goal_dim, *self.wm_dims, h.critic_dim)
        norms = Norms(*(Norm.init(d) for d in dims))
        # copies, so that donating the state never aliases two leaves
        pi_avg = jax.tree.map(jnp.copy, Policy(pi_params, norms.obs, norms.goal))
        return TrainState(
            wm_params,
            pi_params,
            critic_params,
            self.tx_wm.init(wm_params),
            self.tx_pi.init(pi_params),
            self.tx_critic.init(critic_params),
            norms,
            jax.random.key_data(key),
            pi_avg,
            jnp.zeros((), jnp.int32),
            jnp.full((), -1, jnp.int32),
        )

    def rates(self, ts: TrainState, it: Array) -> Rates:
        """Cosine decay of learning_rate to lr_final_frac over lr_decay_iters; the
        policy's is policy_lr_mult times higher until ``start_pi_lr_decay``, then ramps
        down over policy_lr_decay_len; the latent KL weight ramps up from 1e-4."""
        tc, nc = self.tc, self.nc
        frac = jnp.minimum(it, tc.lr_decay_iters) / tc.lr_decay_iters
        f = tc.lr_final_frac
        lr = tc.learning_rate * (f + (1 - f) * 0.5 * (1 + jnp.cos(math.pi * frac)))
        mult, at = tc.policy_lr_mult, ts.pi_lr_decay_at
        ramp = jnp.minimum(1.0, (it - at) / max(tc.policy_lr_decay_len, 1))
        pi_mult = jnp.where(at >= 0, mult + (1.0 - mult) * ramp, mult)
        kl_frac = jnp.clip(it / max(nc.latent_kl_ramp_iters, 1), 0.0, 1.0)
        return Rates(lr, lr * pi_mult, 1e-4 + kl_frac * (nc.latent_kl_weight - 1e-4))

    def start_pi_lr_decay(self, ts: TrainState, it: int, ret: float) -> TrainState:
        """Host-side, per log interval: start the policy lr decay once the mean
        normalized return of the episodes that ended reaches policy_lr_decay_return."""
        go = int(ts.pi_lr_decay_at) < 0 and ret >= self.tc.policy_lr_decay_return
        return replace(ts, pi_lr_decay_at=jnp.asarray(it, jnp.int32)) if go else ts

    def act(
        self,
        policy: Policy,
        obs: Array,
        goal: Array,
        key: Array,
        *,
        deterministic: bool,
    ) -> tuple[Array, Array]:
        """(action, latent KL per sample) from raw proprioception and goal."""
        x = {"task_obs": policy.goal.normalize(goal)}
        x["proprioception"] = policy.obs.normalize(obs)
        out = apply_policy(
            self.pi_net, policy.params, x, key, deterministic=deterministic
        )
        a, mean, logvar = out[0], out[1], out[2]
        return a, 0.5 * jnp.sum(jnp.exp(logvar) + mean**2 - 1.0 - logvar, -1)

    def inputs(self, state: EnvState) -> tuple[Array, Array]:
        """(goal, proprioception) of the policy from a batched environment state."""
        h = self.heads
        return policy_inputs(
            cast("Mapping[str, Obs]", state.obs)["state"],
            h.nu,
            h.reference_length,
            h.obs_dim,
        )

    def wm_step(self, params: Params, norms: Norms, S: State, a: Array) -> State:
        x = norms.wm_in.normalize(jnp.concatenate((S.invariant(), a), -1))
        y = apply_mlp(self.wm_net, params, x)
        return S.advance(y * norms.wm_out.std(WM_OUT_EPS) + norms.wm_out.mean)

    def reset(self, key: Array) -> Envs:
        """Environments at new clips and start frames (where auto-resets return)."""
        zeros = jnp.zeros(self.tc.num_envs)
        state = self.env.reset(jax.random.split(key, self.tc.num_envs))
        return Envs(state, zeros, zeros)

    def collect(
        self, ts: TrainState, envs: Envs, buf: Buffer, n: int
    ) -> tuple[TrainState, Envs, Buffer, Metrics]:
        """n vectorized environment steps with the noisy policy."""
        tc, h, max_count = self.tc, self.heads, self.nc.norm_max_count
        Carry = tuple[TrainState, Envs, Buffer]

        def body(carry: Carry, _: None) -> tuple[Carry, Metrics]:
            ts, envs, buf = carry
            ts, (k_obs, k_act, k_lat) = split_rng(ts, 3)
            d, info = envs.state.data, envs.state.info
            S = State.from_data(d.qpos, d.qvel, d.act)
            goal, obs = self.inputs(envs.state)
            obs = obs + h.noise(k_obs, obs.shape)
            # the tied policy's normalizers: statistics of the data and its mirror image
            mir = self.mirror
            obs_norm = mirror.project_norm(ts.norms.obs.update(obs, max_count), mir.obs)
            goal_norm = ts.norms.goal.update(goal, max_count)
            goal_norm = mirror.project_norm(goal_norm, mir.goal)
            policy = Policy(ts.pi_params, obs_norm, goal_norm)
            a = self.act(policy, obs, goal, k_lat, deterministic=False)[0]
            a = a + self.noise_scale[:, None] * jax.random.normal(k_act, a.shape)
            a = jnp.clip(a, -tc.action_clip, tc.action_clip)
            state = self.env.step(envs.state, a)
            d1 = state.info["next_state"]
            raw = (d1["qpos"], d1["qvel"], d1["act"])
            valid = jnp.all(jnp.isfinite(jnp.concatenate(raw, -1)), -1)
            # a non-finite step is stored as a masked-out self-transition
            S1 = jax.tree.map(
                lambda x1, x0: jnp.where(
                    valid[(...,) + (None,) * (x1.ndim - 1)], x1, x0
                ),
                State.from_data(*raw),
                S,
            )
            done = state.done > 0
            clip, index = h.reference_index(info)
            a_last, a_prev = info["action"], info["prev_action"]
            tr = (
                S.flatten(),
                S1.flatten(),
                a,
                a_last,
                a_prev,
                clip,
                index,
                done,
                valid,
            )
            buf = buf.add(Transition(*tr))
            wm_in = jnp.concatenate((S.invariant(), a), -1)
            norms = Norms(
                obs_norm,
                goal_norm,
                ts.norms.wm_in.update(wm_in, max_count),
                ts.norms.wm_out.update(S1.relative_to(S), max_count),
                ts.norms.critic,
            )
            ep_return, ep_length = envs.ep_return + state.reward, envs.ep_length + 1
            dn = done.astype(jnp.float32)
            m = {
                "reward": state.reward,
                "done": dn,
                "termination": state.metrics["terminations/any"] * dn,
                "episode_length": ep_length * dn,
                "episode_return": ep_return * dn,
            } | {k: v for k, v in state.metrics.items() if k.startswith("rewards/")}
            ep_return, ep_length = (
                jnp.where(done, 0.0, ep_return),
                jnp.where(done, 0.0, ep_length),
            )
            envs = Envs(state, ep_return, ep_length)
            return (replace(ts, norms=norms), envs, buf), jax.tree.map(jnp.sum, m)

        (ts, envs, buf), m = jax.lax.scan(body, (ts, envs, buf), None, length=n)
        return ts, envs, buf, jax.tree.map(jnp.sum, m)

    def windows(self, buf: Buffer, key: Array) -> Window:
        """A batch of world-model training windows from random times and envs, the first
        ``wm_mirror_frac`` of them mirrored left-right."""
        tc, h = self.tc, self.heads
        B, k = tc.wm_batch, tc.wm_window
        r1, r2 = jax.random.split(key)
        t0 = jax.random.randint(r1, (B,), 0, jnp.maximum(buf.size - k + 1, 1))
        env = jax.random.randint(r2, (B,), 0, buf.data.s.shape[1])
        rows = buf.row(t0[:, None] + jnp.arange(k))
        w = jax.tree.map(lambda x: x[rows, env[:, None]], buf.data)
        not_done = 1.0 - w.done[:, :-1].astype(jnp.float32)
        alive = jnp.cumprod(jnp.concatenate((jnp.ones((B, 1)), not_done), -1), -1)
        S0 = State.unflatten(buf.data.s[rows[:, 0], env], h.nj, h.na)
        T = State.unflatten(w.s1, h.nj, h.na)
        win = Window(S0, T, w.a, alive * w.valid.astype(jnp.float32))
        mir, n = self.mirror, self.n_wm_mirror
        mirrored = Window(
            mir.state(S0), mir.state(T), mirror.apply(w.a, mir.act), win.mask
        )
        return jax.tree.map(lambda x, y: jnp.concatenate((y[:n], x[n:])), win, mirrored)

    def error_scale(self, norms: Norms) -> Array:
        """Per-component world-model error scale: the increments' running std, floored."""
        return jnp.maximum(norms.wm_out.std(WM_OUT_EPS), self.err_floor)

    def wm_loss(
        self, params: Params, norms: Norms, w: Window, std: Array
    ) -> tuple[Array, Metrics]:
        """k-step autoregressive error, normalized per component."""
        S, preds = w.S0, []
        for j in range(w.a.shape[1]):
            S = self.wm_step(params, norms, S, w.a[:, j])
            preds.append(S)
        S_hat = jax.tree.map(lambda *x: jnp.stack(x, 1), *preds)  # (B, k, ...)
        e = jnp.mean((S_hat.relative_to(w.target) / std) ** 2, -1)  # (B, k)
        loss = jnp.sum(e * w.mask) / w.mask.shape[0]
        m_last = w.mask[:, -1]
        e_last = jnp.sum(e[:, -1] * m_last) / jnp.maximum(jnp.sum(m_last), 1.0)
        return loss, {"wm/loss": loss / w.a.shape[1], "wm/err_last": e_last}

    def update_world_model(
        self, ts: TrainState, buf: Buffer, it: Array
    ) -> tuple[TrainState, Metrics]:
        """``wm_batches`` world-model updates on windows sampled up front."""
        lr, norms = self.rates(ts, it).lr, ts.norms
        std = self.error_scale(norms)
        ts, keys = split_rng(ts, self.tc.wm_batches)
        windows = jax.vmap(lambda k: self.windows(buf, k))(keys)

        def body(opt: Opt, w: Window) -> tuple[Opt, Metrics]:
            loss = jax.value_and_grad(self.wm_loss, has_aux=True)
            (_, m), g = loss(opt[0], norms, w, std)
            opt, gn = apply_update(self.tx_wm, opt, g, lr)
            return opt, m | {"wm/grad_norm": gn}

        opt, m = jax.lax.scan(body, (ts.wm_params, ts.wm_opt), windows)
        ts = replace(ts, wm_params=opt[0], wm_opt=opt[1])
        return ts, jax.tree.map(lambda x: x[-1], m) | {"lr": lr}

    def update(
        self, ts: TrainState, buf: Buffer, ref: Reference, it: Array
    ) -> tuple[TrainState, Metrics]:
        """World-model updates, then one policy and critic update."""
        rates = self.rates(ts, it)
        ts, m = self.update_world_model(ts, buf, it)
        ts, m_pi = self.policy_update(ts, buf, ref, rates)
        return ts, m | m_pi

    def sample_starts(self, buf: Buffer, key: Array) -> tuple[Transition, Array]:
        """pi_batch imagination starts and their weights: of start_oversample
        candidates per sample, those whose horizon stays inside the clip come first."""
        tc = self.tc
        n = tc.pi_batch * tc.start_oversample
        r1, r2 = jax.random.split(key)
        row = buf.row(jax.random.randint(r1, (n,), 0, buf.size))
        env = jax.random.randint(r2, (n,), 0, buf.data.s.shape[1])
        horizon_ok = buf.data.index[row, env] + tc.horizon <= self.heads.last_index
        ok = horizon_ok & buf.data.valid[row, env]
        idx = jnp.argsort(~ok, stable=True)[: tc.pi_batch]
        start = jax.tree.map(lambda x: x[row[idx], env[idx]], buf.data)
        return start, ok[idx].astype(jnp.float32)

    def imagine(
        self,
        ts: TrainState,
        ref: Reference,
        start: Transition,
        key: Array,
        pi_params: Params,
        probe: Array,
        row_scale: Array,
    ) -> tuple[Array, Imagined]:
        """``horizon``-step rollout through the frozen world model: the discounted
        return J (B,) and the rollout.

        Each imagined state and the action that led to it pass through
        ``optim.clip_row_grad`` before anything reads them; ``row_scale`` converts a
        row's gradient of the caller's loss to that of its own return, and the
        gradient of ``probe`` (zeros (H, 4)) is each step's ``optim.ROW_CLIP_STATS``.
        Only the recurrence runs in the loop: noise is drawn before it; reward,
        termination and critic inputs are computed after it.
        """
        h, tc, norms = self.heads, self.tc, ts.norms
        H, sg = tc.horizon, jax.lax.stop_gradient
        policy = Policy(pi_params, norms.obs, norms.goal)
        k_obs, k_noise, k_lat = jax.random.split(key, 3)
        S0, clip, i0 = State.unflatten(start.s, h.nj, h.na), start.clip, start.index
        fk0 = h.kinematics(S0, start.a_last)
        o0 = h.proprioception(S0, fk0, start.a_prev)
        o0 = sg(o0) + h.noise(k_obs, o0.shape)
        g0 = h.goal(S0, fk0, ref, clip, i0)
        nz = h.noise(k_noise, (H, i0.shape[0], h.obs_dim))
        idx = i0[None] + jnp.arange(1, H + 1, dtype=i0.dtype)[:, None]  # (H, B)
        Carry = tuple[State, Array, Array, Array]

        def body(carry: Carry, x: tuple[Array, ...]) -> tuple[Carry, tuple]:
            S, o, a_last, g = carry
            key, nz_t, i1, probe_t = x
            a, kl = self.act(policy, o, g, key, deterministic=False)
            S1 = self.wm_step(ts.wm_params, norms, S, a)
            S1, a = optim.clip_row_grad(
                (S1, a), probe_t, tc.state_grad_clip_rel, row_scale
            )
            fk1 = h.kinematics(S1, a)
            o1 = h.proprioception(S1, fk1, a_last) + nz_t
            g1 = h.goal(S1, fk1, ref, clip, i1)
            return (S1, o1, a, g1), (S1, fk1, a, a_last, g1, kl)

        xs = (jax.random.split(k_lat, H), nz, idx, probe)
        carry = (S0, o0, start.a_last, g0)
        (S_H, *_), traj = jax.lax.scan(jax.checkpoint(body), carry, xs)
        S, fk, A, A_last, G, kl = traj
        r_t = ref.at(clip, idx)
        r = h.reward(S, fk, r_t, A, A_last)[0] * h.ctrl_dt
        d = h.soft_termination(S, fk, r_t)
        alive = jnp.cumprod(1 - d, 0)
        c_t = jnp.concatenate((jnp.ones_like(alive[:1]), alive[:-1]), 0)
        # the actor's own discount of imagined rewards (xmimic v2's ``--pi_gam``); the
        # bootstrap keeps discounting ** H
        disc = tc.actor_discounting ** jnp.arange(H, dtype=jnp.float32)[:, None]
        fk_H = jax.tree.map(lambda x: x[-1], fk)
        x_H = h.critic_features(S_H, fk_H, ref.at(clip, idx[-1]), G[-1])
        v_H = apply_mlp(self.critic_net, ts.critic_params, norms.critic.normalize(x_H))
        v_H = jnp.minimum(v_H[..., 0], self.v_max)
        J = jnp.sum(disc * c_t * r, 0) + tc.discounting**H * alive[-1] * v_H
        # critic inputs at s_0..s_H, without gradient
        x0 = h.critic_features(S0, fk0, ref.at(clip, i0), g0)
        x = h.critic_features(*jax.tree.map(sg, (S, fk, r_t, G)))
        X = sg(jnp.concatenate((x0[None], x), 0))
        return J, Imagined(r, d, X, alive[-1], jnp.sum(c_t * r, 0), kl.mean(0))

    def policy_update(
        self, ts: TrainState, buf: Buffer, ref: Reference, rates: Rates
    ) -> tuple[TrainState, Metrics]:
        """One policy update through imagination, then the critic fit on its rollouts.
        A non-finite policy step is skipped; the average still steps."""
        tc = self.tc
        ts, (k_s, k_im, k_v) = split_rng(ts, 3)
        start, weight = self.sample_starts(buf, k_s)
        wsum = jnp.maximum(weight.sum(), 1.0)

        def mean(x: Array) -> Array:
            return jnp.sum(x * weight) / wsum

        def loss_fn(pi_params: Params, probe: Array) -> tuple[Array, Imagined]:
            # mean over wsum trajectories: a row's gradient times wsum is the
            # gradient of its own return
            J, im = self.imagine(ts, ref, start, k_im, pi_params, probe, wsum)
            return -mean(J - rates.kl_weight * im.kl), im

        probe = jnp.zeros((tc.horizon, len(optim.ROW_CLIP_STATS)))
        grad_fn = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
        (loss, im), (grads, clip_stats) = grad_fn(ts.pi_params, probe)
        # a tied gradient gives a tied step; projecting the step's result removes the
        # float rounding
        grads = mirror.project_params(grads, self.pi_maps)
        old = (ts.pi_params, ts.pi_opt)
        new, gn = apply_update(self.tx_pi, old, grads, rates.pi_lr)
        new = (mirror.project_params(new[0], self.pi_maps), new[1])
        params, opt = jax.tree.map(
            lambda a, b: jnp.where(jnp.isfinite(gn), a, b), new, old
        )
        # xmimic's averaged policy: a copy at the first update, then an EMA
        live, first = Policy(params, ts.norms.obs, ts.norms.goal), ts.pi_avg_steps == 0
        pi_avg = jax.tree.map(
            lambda a, x: jnp.where(first, x, a + (1 - tc.policy_ema) * (x - a)),
            ts.pi_avg,
            live,
        )
        steps = ts.pi_avg_steps + 1
        ts = replace(
            ts, pi_params=params, pi_opt=opt, pi_avg=pi_avg, pi_avg_steps=steps
        )
        ts, m_v = self.critic_update(ts, im, weight, k_v, rates.lr)
        return ts, m_v | {
            "pi/loss": loss,
            "pi/grad_norm": gn,
            "pi/imag_reward": mean(im.r_sum) / tc.horizon / self.max_step_reward,
            "pi/imag_survival": mean(im.survival),
            "pi/valid_starts": weight.mean(),
            "pi/latent_kl": mean(im.kl),
            "pi/latent_kl_weight": rates.kl_weight,
            "pi/lr": rates.pi_lr,
            # per-trajectory gradient norms before the clip: share rescaled per step,
            # median step's median, largest step's 99th percentile and maximum
            "pi/state_grad_clip_frac": clip_stats[:, 0].mean(),
            "pi/state_grad_norm_p50": jnp.median(clip_stats[:, 1]),
            "pi/state_grad_norm_p99": clip_stats[:, 2].max(),
            "pi/state_grad_norm_max": clip_stats[:, 3].max(),
        }

    def critic_update(
        self, ts: TrainState, im: Imagined, weight: Array, key: Array, lr: Array
    ) -> tuple[TrainState, Metrics]:
        """Fit the critic to TD(lambda) targets over the H imagined transitions. Inputs
        are normalized and cast once; all epochs' permutations come from one draw."""
        tc, gamma, lam = self.tc, self.tc.discounting, self.tc.gae_lambda
        norms = replace(
            ts.norms, critic=ts.norms.critic.update(im.x, self.nc.norm_max_count)
        )
        Xn = norms.critic.normalize(im.x).astype(self.critic_net.dtype)
        V_raw = apply_mlp(self.critic_net, ts.critic_params, Xn)[..., 0]  # (H+1, B)
        V = jnp.minimum(V_raw, self.v_max)  # capped bootstraps: targets <= v_max

        def td(R: Array, x: tuple[Array, Array, Array]) -> tuple[Array, Array]:
            r, d, v1 = x
            R = r + gamma * (1 - d) * ((1 - lam) * v1 + lam * R)
            return R, R

        # unrolled: H tiny steps fuse into a few kernels instead of an H-trip loop
        rd = jax.lax.stop_gradient((im.r, im.d))
        _, targets = jax.lax.scan(td, V[-1], (*rd, V[1:]), reverse=True, unroll=True)
        # rows are drawn from range(H * B): the first H * B rows of the flattened
        # (H+1, B, D) inputs are X[:-1], so that slice is never materialized
        Xf = Xn.reshape(-1, Xn.shape[-1])
        Yf, Wf = targets.reshape(-1), jnp.broadcast_to(weight, im.r.shape).reshape(-1)
        n = Yf.shape[0]
        mb = n // tc.critic_minibatches

        def v_loss(params: Params, idx: Array) -> Array:
            # raw output, so an over-estimate above the cap still gets a gradient
            err = (apply_mlp(self.critic_net, params, Xf[idx])[..., 0] - Yf[idx]) ** 2
            return jnp.sum(err * Wf[idx]) / jnp.maximum(jnp.sum(Wf[idx]), 1.0)

        def step(opt: Opt, idx: Array) -> tuple[Opt, Array]:
            loss, grads = jax.value_and_grad(v_loss)(opt[0], idx)
            return apply_update(self.tx_critic, opt, grads, lr)[0], loss

        keys = jax.random.split(key, tc.critic_epochs)
        perms = jax.vmap(lambda k: jax.random.permutation(k, n))(keys)
        perms = perms[:, : mb * tc.critic_minibatches].reshape(-1, mb)
        opt, losses = jax.lax.scan(step, (ts.critic_params, ts.critic_opt), perms)
        ts = replace(ts, critic_params=opt[0], critic_opt=opt[1], norms=norms)
        return ts, {
            "critic/loss": losses[-1],
            "critic/value": V.mean(),
            "critic/value_raw": V_raw.mean(),
            "critic/frac_capped": (V_raw > self.v_max).mean(),
        }
