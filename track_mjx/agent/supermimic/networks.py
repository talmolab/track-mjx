"""SuperMimic's running normalizers, MLPs and policy (track-mjx's intention network),
and the saved form of the policy that ``checkpointing`` restores and runs."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import cast

import flax.linen as nn
import jax
import jax.numpy as jnp
from brax.training.acme import running_statistics, specs
from flax import struct
from flax.core.scope import VariableDict
from jax import Array
from omegaconf import DictConfig
from vnl_playground.tasks.rodent import consts

from track_mjx.agent.ff_ppo.intention_network import IntentionNetwork
from track_mjx.agent.supermimic.heads import hemisphere

Obs = Mapping[str, Array]
Params = VariableDict


@struct.dataclass
class Norm:
    """Running mean and variance, frozen once ``count`` reaches a maximum."""

    mean: Array
    var: Array
    count: Array

    @staticmethod
    def init(dim: int) -> "Norm":
        return Norm(jnp.zeros(dim), jnp.ones(dim), jnp.zeros(()))

    def update(self, x: Array, max_count: float) -> "Norm":
        x = jax.lax.stop_gradient(x.reshape(-1, x.shape[-1]).astype(jnp.float32))
        n = x.shape[0]
        m, v = x.mean(0), x.var(0)
        tot = self.count + n
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        frozen = self.count >= max_count
        return Norm(
            jnp.where(frozen, self.mean, mean),
            jnp.where(frozen, self.var, var),
            jnp.where(frozen, self.count, tot),
        )

    def std(self, eps: float = 1e-2) -> Array:
        """The floor keeps constant inputs from being amplified into noise."""
        return jnp.sqrt(self.var + eps**2)

    def normalize(self, x: Array) -> Array:
        return (x - self.mean) / self.std()


@struct.dataclass
class Norms:
    obs: Norm
    goal: Norm
    wm_in: Norm
    wm_out: Norm
    critic: Norm


@struct.dataclass
class Policy:
    """Policy parameters with the normalizers of its proprioception and goal inputs."""

    params: Params
    obs: Norm
    goal: Norm


class MLP(nn.Module):
    """Dense layers ``hidden_i``, each but the last followed by (LayerNorm and) ``act``.
    Matrix products run in ``dtype``; params, LayerNorm and the output are float32."""

    hidden: Sequence[int]
    out: int
    act: Callable[[Array], Array] = nn.elu
    layer_norm: bool = False
    last_init: nn.initializers.Initializer = nn.initializers.lecun_normal()
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: Array) -> Array:
        for i, h in enumerate(self.hidden):
            x = nn.Dense(h, dtype=self.dtype, name=f"hidden_{i}")(x)
            x = nn.LayerNorm(dtype=jnp.float32)(x) if self.layer_norm else x
            x = self.act(x)
        x = nn.Dense(
            self.out,
            kernel_init=self.last_init,
            bias_init=nn.initializers.zeros,
            dtype=self.dtype,
            name=f"hidden_{len(self.hidden)}",
        )(x)
        return x.astype(jnp.float32)


def apply_mlp(net: MLP, params: Params, x: Array) -> Array:
    return cast("Array", net.apply(params, x))


def intention_network(nc: DictConfig, action_size: int) -> IntentionNetwork:
    return IntentionNetwork(
        encoder_layers=list(nc.encoder_layer_sizes),
        decoder_layers=[*nc.decoder_layer_sizes, action_size],
        latents=nc.intention_size,
    )


def apply_policy(
    net: IntentionNetwork,
    params: Params,
    x: Obs,
    key: Array,
    *,
    deterministic: bool,
    get_activation: bool = False,
) -> tuple[Array, ...]:
    """(action, latent mean, latent log-variance[, activations])."""
    out = net.apply(
        params, x, key, deterministic=deterministic, get_activation=get_activation
    )
    return cast("tuple[Array, ...]", out)


def init_policy(
    net: IntentionNetwork, key: Array, obs_dim: int, goal_dim: int
) -> Params:
    """Parameters with the action layer scaled by 0.01, so the deterministic policy
    starts with small actions instead of saturating every actuator."""
    obs = {
        "task_obs": jnp.zeros((1, goal_dim)),
        "proprioception": jnp.zeros((1, obs_dim)),
    }
    params = net.init(key, obs, jax.random.key(0))["params"]
    out = f"hidden_{len(net.decoder_layers) - 1}"
    dec = params["decoder"]
    dec = dec | {out: dec[out] | {"kernel": 0.01 * dec[out]["kernel"]}}
    return {"params": params | {"decoder": dec}}


def policy_inputs(
    obs: Obs, action_size: int, reference_length: int
) -> tuple[Array, Array]:
    """(goal, proprioception) of the policy from ``obs["state"]`` of the environment
    (``TrackMjxObsWrapper`` layout): the proprioception without accelerometer and touch
    sensors, the goal's relative root quaternions in the w >= 0 hemisphere."""
    p, g = obs["proprioception"], obs["task_obs"]
    n_touch = len(consts.TOUCH_SENSORS)
    # ... accelerometer (3), velocimeter (3), gyro (3), touch sensors, prev_action
    acc = p.shape[-1] - action_size - n_touch - 9
    proprio = (
        p[..., :acc],
        p[..., acc + 3 : -action_size - n_touch],
        p[..., -action_size:],
    )
    k, batch = reference_length, g.shape[:-1]
    quats = hemisphere(g[..., 3 * k : 7 * k].reshape((*batch, k, 4))).reshape(
        (*batch, 4 * k)
    )
    goal = (g[..., : 3 * k], quats, g[..., 7 * k :])
    return jnp.concatenate(goal, -1), jnp.concatenate(proprio, -1)


Saved = tuple[running_statistics.RunningStatisticsState, Params]


def saved_policy(policy: Policy) -> Saved:
    """(normalizer, params) in the form of track-mjx policies (the normalizer holds the
    mean and std only, not the update statistics)."""
    sizes = {
        "task_obs": policy.goal.mean.shape[-1],
        "proprioception": policy.obs.mean.shape[-1],
    }
    f32 = jnp.dtype("float32")
    spec = {"state": {k: specs.Array((n,), f32) for k, n in sizes.items()}}
    mean = {"task_obs": policy.goal.mean, "proprioception": policy.obs.mean}
    std = {"task_obs": policy.goal.std(), "proprioception": policy.obs.std()}
    state = running_statistics.init_state(spec)
    return replace(state, mean={"state": mean}, std={"state": std}), policy.params


def abstract_policy(nc: DictConfig, seed: int = 1) -> Saved:
    """Saved-policy structure of ``nc`` (with ``obs_sizes`` and ``action_size``)."""
    obs_dim, goal_dim = nc.obs_sizes["proprioception"], nc.obs_sizes["task_obs"]
    net = intention_network(nc, nc.action_size)
    params = init_policy(net, jax.random.key(seed), obs_dim, goal_dim)
    return saved_policy(Policy(params, Norm.init(obs_dim), Norm.init(goal_dim)))


InferenceFn = Callable[[Mapping[str, Obs], Array], tuple[Array, dict[str, object]]]


def make_inference_fn(
    nc: DictConfig, reference_length: int
) -> Callable[..., InferenceFn]:
    """``make_policy(params, deterministic, get_activation)`` of a saved policy, like
    ``ff_ppo.ppo_networks.make_inference_fn``. The action is the network output; the
    environment clips the control."""
    net = intention_network(nc, nc.action_size)

    def make_policy(
        params: Saved, *, deterministic: bool = True, get_activation: bool = False
    ) -> InferenceFn:
        normalizer, policy_params = params
        mean = cast("Mapping[str, Obs]", normalizer.mean)["state"]
        std = cast("Mapping[str, Obs]", normalizer.std)["state"]

        def apply(
            obs: Mapping[str, Obs], key: Array
        ) -> tuple[Array, dict[str, object]]:
            goal, proprio = policy_inputs(
                obs["state"], nc.action_size, reference_length
            )
            x = {"task_obs": goal, "proprioception": proprio}
            x = {k: (v - mean[k]) / std[k] for k, v in x.items()}
            out = apply_policy(
                net,
                policy_params,
                x,
                key,
                deterministic=deterministic,
                get_activation=get_activation,
            )
            # with get_activation, the activations follow (action, mean, logvar)
            names = ("latent_mean", "latent_logvar", "activations")
            return out[0], dict(zip(names, out[1:]))

        return apply

    return make_policy
