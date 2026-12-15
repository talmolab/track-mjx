"""Left-right mirror symmetry of an imitation task (after xmimic v2's ``xmimic/sym.py``).

The mirror is the reflection through the world's xz plane, M = diag(1, -1, 1), which is
the body's sagittal plane at the model's reference pose. Every quantity maps under it by
a signed permutation (perm, sign), an involution: x' = sign * x[perm]. For a ``State``:
p' = M p, R' = M R M, v' = M v, w' = -M w (a pseudovector), q' = P_J q, qd' = P_J qd and
act' = P_A act, where P_J swaps each joint with its partner (the name with its side token
swapped, ``_L``/``_R`` or ``_left``/``_right``) and flips the joints whose partner's axis
is the mirror image with the other orientation, and P_A does so for the actuators by
their moment arms.

SuperMimic uses the maps twice: the policy is exactly mirror-equivariant by weight ties,
pi(P_goal g, P_obs o) = P_A pi(g, o) (xmimic v2's ``--pi_sym``), and half of each
world-model batch is mirrored (xmimic's ``--wm_mirror``). A weight matrix W (in, out) is
tied when W[j, o] = s_in[j] s_out[o] W[p_in[j], p_out[o]]; hidden layers and the latent
use the swap of unit i with unit i + n/2, which commutes with SiLU and LayerNorm. The
start weights, every gradient and the parameters after every step are projected onto the
tied set (Adam is elementwise and Muon's Newton-Schulz iteration is a matrix polynomial,
so a tied gradient gives a tied step up to float rounding), and the policy's input
normalizers onto mirror-symmetric statistics.
"""

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING

import jax.numpy as jnp
import mujoco
import numpy as np
from flax.core.scope import VariableDict
from jax import Array

from track_mjx.agent.supermimic.heads import State
from track_mjx.agent.supermimic.networks import Norm

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from vnl_playground.tasks.rodent.imitation import Imitation

    from track_mjx.agent.supermimic.heads import Heads

SignedPerm = tuple[np.ndarray, np.ndarray]
LayerMaps = dict[tuple[str, ...], tuple[SignedPerm | None, SignedPerm]]

M3 = np.array([1.0, -1.0, 1.0], np.float32)
VEC: SignedPerm = (np.arange(3), M3)
PSEUDO: SignedPerm = (np.arange(3), -M3)  # angular velocity, torque
QUAT: SignedPerm = (np.arange(4), np.array([1.0, -1.0, 1.0, -1.0], np.float32))
_SIDES = {"L": "R", "R": "L", "left": "right", "right": "left"}


def ident(n: int) -> SignedPerm:
    return np.arange(n), np.ones(n, np.float32)


def swap(n: int) -> SignedPerm:
    """Unit i <-> unit i + n/2 (hidden layers and the latent)."""
    assert n % 2 == 0, f"mirror-tied layers need even widths, got {n}"
    return (np.arange(n) + n // 2) % n, np.ones(n, np.float32)


def cat(*maps: SignedPerm) -> SignedPerm:
    """The map of concatenated blocks."""
    offsets = np.cumsum([0] + [len(p) for p, _ in maps])
    return (
        np.concatenate([p + o for (p, _), o in zip(maps, offsets)]),
        np.concatenate([s for _, s in maps]),
    )


def items(item: SignedPerm, order: np.ndarray) -> SignedPerm:
    """The map of consecutive items (each mapped by ``item``) reordered by ``order``."""
    p, s = item
    return np.concatenate([o * len(p) + p for o in order]), np.tile(s, len(order))


def apply(x: Array, m: SignedPerm) -> Array:
    """The map on the last axis."""
    return jnp.take(x, jnp.asarray(m[0]), axis=-1) * jnp.asarray(m[1], x.dtype)


def partner(name: str) -> str:
    """The name with its side token (between underscores, or after one at the end)
    swapped; names without one are their own partner."""
    return re.sub(
        r"(?<=_)(L|R|left|right)(?=_|-|$)", lambda t: _SIDES[t.group(1)], name
    )


def partners(names: list[str]) -> np.ndarray:
    index = {n: i for i, n in enumerate(names)}
    missing = [n for n in names if partner(n) not in index]
    assert not missing, f"no mirror partner for {missing}"
    return np.asarray([index[partner(n)] for n in names])


def _forward(task: "Imitation", qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hinge axes in the world frame, actuator lengths) at ``qpos`` (CPU MuJoCo)."""
    m = task.mj_model
    d = mujoco.MjData(m)  # ty: ignore[missing-attribute]
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)  # ty: ignore[missing-attribute]
    return d.xaxis[1:].copy(), d.actuator_length.copy()


def _moment_arms(task: "Imitation") -> np.ndarray:
    """d actuator_length / d q (nu, nj) of the hinge joints at the reference pose, by
    central differences (exact for joint and fixed-tendon transmissions)."""
    qpos0, eps = np.asarray(task.mj_model.qpos0), 1e-4
    arms = []
    for j in range(7, len(qpos0)):
        step = eps * np.eye(len(qpos0))[j]
        plus, minus = _forward(task, qpos0 + step)[1], _forward(task, qpos0 - step)[1]
        arms.append((plus - minus) / (2 * eps))
    return np.stack(arms, -1)


class Mirror:
    """Mirror maps of an imitation task's state, actions, policy inputs and policy."""

    def __init__(self, task: "Imitation", heads: "Heads") -> None:
        m, h = task.mj_model, heads
        # joints: partner by name; q' = -q if the partner's world axis is M a, q' = q if
        # it is -M a (a reflection reverses the sense of rotation). The sign only needs
        # the axes to be near mirror images: the fly's legs differ by up to 13 degrees.
        pj = partners([m.joint(i).name for i in range(1, m.njnt)])
        axes = _forward(task, np.asarray(m.qpos0))[0]
        dots = np.einsum("ij,ij->i", axes[pj], axes * M3)
        assert np.all(np.abs(dots) > 0.9), "joint axes are not mirror images"
        self.joint: SignedPerm = (pj, -np.sign(dots).astype(np.float32))
        # actuators: partner by name; sign so that the moment arms commute with the
        # joint map: A[k] P_J = s_k A[p_k]
        pa = partners([m.actuator(i).name for i in range(m.nu)])
        A = _moment_arms(task)
        A_mirrored = A[:, pj] * self.joint[1]
        sa = np.sign(np.einsum("ij,ij->i", A_mirrored, A[pa]))
        assert np.allclose(A_mirrored, sa[:, None] * A[pa], atol=1e-6), (
            "actuator transmissions are not mirrored"
        )
        self.act: SignedPerm = (pa, sa.astype(np.float32))
        # activations: one per actuator (the rodent's filters) or none (the fly)
        assert m.na == 0 or np.array_equal(m.actuator_actadr, np.arange(m.nu))
        self.activation = self.act if m.na else ident(0)

        def body(i: int) -> int:
            return m.body(partner(m.body(i).name)).id

        bodies = np.asarray([list(h.body_ids).index(body(b)) for b in h.body_ids])
        end_effs = np.asarray(
            [list(h.end_eff_ids).index(body(b)) for b in h.end_eff_ids]
        )
        midline = (h.root_id, h.torso_id, h.site_body)
        assert all(body(b) == b for b in midline), "root, torso or gyro off the midline"
        # heads.proprioception: q, qd, actuator joint forces (free joint: world force,
        # local torque), torso height, world z axis in the root frame, end effectors in
        # the torso frame, velocimeter and gyro (site frame), previous action
        self.obs = cat(
            self.joint,
            self.joint,
            cat(VEC, PSEUDO, self.joint),
            ident(1),
            VEC,
            items(VEC, end_effs),
            VEC,
            PSEUDO,
            self.act,
        )
        # heads.goal, k future frames: root positions, root quaternions and joint errors
        # per frame, then body errors per body and frame
        k = h.reference_length
        frames = np.arange(k)
        self.goal = cat(
            items(VEC, frames),
            items(QUAT, frames),
            items(self.joint, frames),
            items(items(VEC, frames), bodies),
        )
        self.bodies = bodies
        assert len(self.obs[0]) == h.obs_dim and len(self.goal[0]) == h.goal_dim
        for p, s in (self.joint, self.act, self.obs, self.goal):
            assert np.array_equal(p[p], np.arange(len(p))) and np.array_equal(s[p], s)

    def state(self, S: State) -> State:
        def joint(x: Array) -> Array:
            return apply(x, self.joint)

        mirror_rot = jnp.asarray(M3[:, None] * M3[None, :])
        return State(
            S.p * M3,
            S.R * mirror_rot,
            S.v * M3,
            S.w * -M3,
            joint(S.q),
            joint(S.qd),
            apply(S.act, self.activation),
        )

    def policy_maps(self, nc: "DictConfig") -> LayerMaps:
        """{module path: (input map, output map)} of every Dense layer (with LayerNorm
        layers: no input map) of the intention network (``networks.intention_network``)."""
        enc, dec, z = (
            list(nc.encoder_layer_sizes),
            list(nc.decoder_layer_sizes),
            swap(nc.intention_size),
        )
        maps: LayerMaps = {}
        for name, sizes, first in (
            ("encoder", enc, self.goal),
            ("decoder", dec, cat(z, self.obs)),
        ):
            ins = [first] + [swap(n) for n in sizes]
            for i, n in enumerate(sizes):
                maps[(name, f"hidden_{i}")] = (ins[i], swap(n))
                maps[(name, f"LayerNorm_{i}")] = (None, swap(n))
        maps[("encoder", "fc2_mean")] = maps[("encoder", "fc2_logvar")] = (
            swap(enc[-1]),
            z,
        )
        maps[("decoder", f"hidden_{len(dec)}")] = (swap(dec[-1]), self.act)
        return maps


def _project_leaf(
    name: str, x: Array, m_in: SignedPerm | None, m_out: SignedPerm, scale: float
) -> Array:
    """scale * (x + P x) for a Dense kernel or bias; the mean of x and P x for the
    LayerNorm parameters (unsigned)."""
    if name == "kernel":  # (in, out)
        assert m_in is not None
        y = apply(jnp.swapaxes(apply(jnp.swapaxes(x, 0, 1), m_in), 0, 1), m_out)
        return scale * (x + y)
    if m_in is None:  # LayerNorm scale or bias
        return 0.5 * (x + x[jnp.asarray(m_out[0])])
    return scale * (x + apply(x, m_out))


def project_params(
    params: VariableDict, maps: LayerMaps, *, init: bool = False
) -> VariableDict:
    """Policy parameters (or their gradient) projected onto the mirror-tied set. With
    ``init``, Dense parameters are scaled by sqrt(1/2) instead of 1/2, which keeps the
    variance of the initializer."""
    scale = float(np.sqrt(0.5)) if init else 0.5

    def walk(tree: Mapping, path: tuple[str, ...]) -> dict:
        if path in maps:
            m_in, m_out = maps[path]
            return {n: _project_leaf(n, x, m_in, m_out, scale) for n, x in tree.items()}
        assert all(isinstance(v, Mapping) for v in tree.values()), f"untied {path}"
        return {k: walk(v, (*path, k)) for k, v in tree.items()}

    return {"params": walk(params["params"], ())}


def project_norm(n: Norm, m: SignedPerm) -> Norm:
    """The statistics of the data and its mirror image, pooled."""
    p, s = jnp.asarray(m[0]), jnp.asarray(m[1])
    mean_m, var_m = n.mean[p] * s, n.var[p]
    mean = 0.5 * (n.mean + mean_m)
    var = 0.5 * (n.var + var_m) + 0.25 * (n.mean - mean_m) ** 2
    return Norm(mean, var, n.count)
