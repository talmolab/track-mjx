"""Muon on the hidden weight matrices, and the gradient clip per imagined trajectory.

``newton_schulz`` and ``scale_by_muon`` follow xmimic (github.com/nico-bohlinger/xmimic,
MIT, Copyright (c) 2026 Nico Bohlinger), which reproduces ``torch.optim.Muon`` with
``adjust_lr_fn="match_rms_adamw"``. ``clip_row_grad`` is a JAX version of
``ClipRowGrad`` in muscle-supermimic (github.com/kaibohex/muscle-supermimic), with the
bound relative to the batch median as in xmimic v2 (``--pi_gclip``).
"""

from collections.abc import Callable, Mapping
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import optax
from flax.core.scope import VariableDict
from jax import Array

Labels = dict[str, dict[str, str]]


def newton_schulz(G: Array, steps: int = 5, eps: float = 1e-7) -> Array:
    """Approximate orthogonalization (singular values pushed towards 1): torch's
    quintic Newton-Schulz iteration, in bfloat16 on the wide orientation."""
    a, b, c = 3.4445, -4.775, 2.0315
    f32, bf16 = jnp.float32, jnp.bfloat16
    tall = G.shape[0] > G.shape[1]
    X = (G.T if tall else G).astype(bf16)
    X = X / jnp.maximum(jnp.linalg.norm(X.astype(f32)), eps).astype(bf16)
    for _ in range(steps):
        A = jnp.dot(X, X.T, preferred_element_type=f32).astype(bf16)
        B = b * A.astype(f32) + c * jnp.dot(A, A, preferred_element_type=f32)
        X = a * X.astype(f32) + jnp.dot(B.astype(bf16), X, preferred_element_type=f32)
        X = X.astype(bf16)
    return X.T if tall else X


class MuonState(NamedTuple):
    buf: optax.Updates  # momentum buffer per matrix


def scale_by_muon(momentum: float) -> optax.GradientTransformation:
    """The orthogonalized Nesterov momentum, scaled by 0.2 * sqrt(max(fan_in, fan_out))
    so the update has the RMS of an Adam update and Adam's learning rate applies."""

    def init(params: optax.Params) -> MuonState:
        return MuonState(jax.tree.map(jnp.zeros_like, params))

    def update(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, MuonState]:
        del params
        prev = cast("MuonState", state).buf
        buf = jax.tree.map(
            lambda b, g: momentum * b + (1 - momentum) * g, prev, updates
        )

        def direction(g: Array, b: Array) -> Array:
            ns = newton_schulz(g + momentum * (b - g)).astype(g.dtype)
            return (0.2 * max(g.shape) ** 0.5) * ns

        return jax.tree.map(direction, updates, buf), MuonState(buf)

    return optax.GradientTransformation(init, update)


def hidden_matrix_labels(
    mlp: Mapping[str, Mapping[str, Array]], *, output_layer: bool
) -> Labels:
    """BlinkMimic's split of one MLP (Dense layers ``hidden_i``): "muon" for the kernels
    of every Dense layer but the first and, if the MLP has one, the output layer;
    "adam" for everything else."""
    dense = sorted(int(k[7:]) for k in mlp if k.startswith("hidden_"))
    muon = {f"hidden_{i}" for i in dense[1 : len(dense) - int(output_layer)]}
    return {
        name: {k: "muon" if k == "kernel" and name in muon else "adam" for k in layer}
        for name, layer in mlp.items()
    }


def world_model_labels(params: VariableDict) -> dict[str, Labels]:
    return {"params": hidden_matrix_labels(params["params"], output_layer=True)}


def policy_labels(params: VariableDict) -> dict[str, dict[str, Labels]]:
    """The intention network's encoder trunk ends in the latent heads (no output layer
    of its own); its decoder ends in the action layer."""
    p = params["params"]
    return {
        "params": {
            "encoder": hidden_matrix_labels(p["encoder"], output_layer=False),
            "decoder": hidden_matrix_labels(p["decoder"], output_layer=True),
        }
    }


def muon(
    labels: Callable[[VariableDict], object], momentum: float, b2: float = 0.999
) -> optax.GradientTransformation:
    """Muon where ``labels(params)`` says so, Adam on the rest."""
    return optax.multi_transform(
        {"muon": scale_by_muon(momentum), "adam": optax.scale_by_adam(b2=b2)}, labels
    )


# Gradient of the probe: per step, the share of rows rescaled and the median, 99th
# percentile and maximum of the scaled row norms before the clip.
ROW_CLIP_STATS = ("clip_frac", "norm_p50", "norm_p99", "norm_max")


@jax.custom_vjp
def _row_clip(xs: object, probe: Array, scale: Array, rel: Array) -> object:
    del probe, scale, rel
    return xs


def _row_clip_fwd(
    xs: object, probe: Array, scale: Array, rel: Array
) -> tuple[object, tuple[Array, Array]]:
    del probe
    return xs, (scale, rel)


def _row_clip_bwd(
    res: tuple[Array, Array], gs: object
) -> tuple[object, Array, Array, Array]:
    scale, rel = res
    sq = sum(
        jnp.sum(jnp.square(g.reshape(g.shape[0], -1)), -1) for g in jax.tree.leaves(gs)
    )
    norm = scale * jnp.sqrt(sq)
    k = jnp.minimum(rel * jnp.median(norm) / jnp.maximum(norm, 1e-30), 1.0)
    clipped = jax.tree.map(
        lambda g: g * k.reshape((-1,) + (1,) * (g.ndim - 1)).astype(g.dtype), gs
    )
    stats = jnp.stack(
        ((k < 1).mean(), jnp.median(norm), jnp.percentile(norm, 99.0), norm.max())
    )
    return clipped, stats, jnp.zeros_like(scale), jnp.zeros_like(rel)


_row_clip.defvjp(_row_clip_fwd, _row_clip_bwd)


def clip_row_grad[T](xs: T, probe: Array, rel: float, scale: Array | float) -> T:
    """Identity on a tuple of (B, ...) arrays whose backward pass rescales row b's
    gradient (over all arrays, times ``scale``) to a norm of at most ``rel`` times the
    median of the B rows' norms. With a loss that averages B trajectories, ``scale = B``
    measures each trajectory's own objective. A backward pass has no outputs, so its
    ``ROW_CLIP_STATS`` leave as the gradient of ``probe`` (zeros of shape (4,), unused
    by the forward value)."""
    scale, rel_ = jnp.asarray(scale, jnp.float32), jnp.float32(rel)
    return cast("T", _row_clip(xs, probe, scale, rel_))
