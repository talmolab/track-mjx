"""A VNL imitation task as differentiable functions of a physical state.

SuperMimic imagines rollouts through a learned world model, so the policy's observation
and goal, the reward, the termination and the critic input are recomputed from each
predicted state. Every quantity follows the environment's definition evaluated after
``mjx.forward`` of the state (a raw environment step reads body poses and actuator
forces one substep early). The observation leaves out the accelerometer and the touch
sensors, which depend on accelerations and contact forces rather than the state.

The task is any imitation environment with the rodent's structure (a free root joint,
hinge joints, the rodent's observation, reward and termination terms): the rodent and
the fruit fly. Body names and reward parameters come from the environment's config.

Small 3x3 products use ``mm`` / ``mv`` (broadcast multiply and sum): XLA fuses them,
where batched 3x3 ``dot_general`` ops become many tiny GEMM launches on GPU.
"""

import math
import operator
from collections.abc import Mapping
from functools import reduce
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from brax import math as brax_math
from flax import struct
from jax import Array
from mujoco import mjx
from vnl_playground.tasks import math_utils
from vnl_playground.tasks.rodent.imitation import Imitation


def _normalize(x: Array) -> Array:
    return x / jnp.sqrt(jnp.sum(x * x, -1, keepdims=True) + 1e-12)


def mT(R: Array) -> Array:
    return jnp.swapaxes(R, -1, -2)


def mm(A: Array, B: Array) -> Array:
    return jnp.sum(A[..., :, :, None] * B[..., None, :, :], -2)


def mv(R: Array, v: Array) -> Array:
    return jnp.sum(R * v[..., None, :], -1)


def hemisphere(q: Array) -> Array:
    """The sign of each quaternion with w >= 0 (q and -q are the same rotation)."""
    return q * jnp.where(q[..., :1] < 0, -1.0, 1.0)


def quat_to_mat(q: Array) -> Array:
    w, x, y, z = jnp.moveaxis(_normalize(q), -1, 0)
    m = jnp.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        -1,
    )  # fmt: skip
    return m.reshape((*q.shape[:-1], 3, 3))


def mat_to_quat(m: Array) -> Array:
    """Rotation matrix to quaternion (wxyz, w >= 0). The branch of the largest diagonal
    term is picked with ``where``, so the backward pass has no scatter-add."""
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = jnp.sqrt(jnp.maximum(1 + m00 + m11 + m22, 1e-10)) / 2
    qx = jnp.sqrt(jnp.maximum(1 + m00 - m11 - m22, 1e-10)) / 2
    qy = jnp.sqrt(jnp.maximum(1 - m00 + m11 - m22, 1e-10)) / 2
    qz = jnp.sqrt(jnp.maximum(1 - m00 - m11 + m22, 1e-10)) / 2
    c0 = jnp.stack((qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)), -1)  # fmt: skip
    c1 = jnp.stack(((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)), -1)  # fmt: skip
    c2 = jnp.stack(((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)), -1)  # fmt: skip
    c3 = jnp.stack(((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1)  # fmt: skip
    s0 = ((qw >= qx) & (qw >= qy) & (qw >= qz))[..., None]
    s1 = ((qx >= qy) & (qx >= qz))[..., None]
    s2 = (qy >= qz)[..., None]
    return hemisphere(
        _normalize(jnp.where(s0, c0, jnp.where(s1, c1, jnp.where(s2, c2, c3))))
    )


def so3_exp(v: Array) -> Array:
    """Rotation vector (..., 3) to matrix, smooth at zero."""
    theta2 = jnp.sum(v * v, -1, keepdims=True)
    small = theta2 < 1e-8
    safe2 = jnp.where(small, 1.0, theta2)
    theta = jnp.sqrt(safe2)
    a = jnp.where(small, 1 - theta2 / 6, jnp.sin(theta) / theta)
    b = jnp.where(small, 0.5 - theta2 / 24, (1 - jnp.cos(theta)) / safe2)
    x, y, z = jnp.moveaxis(v, -1, 0)
    o = jnp.zeros_like(x)
    K = jnp.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape((*v.shape[:-1], 3, 3))
    return jnp.eye(3) + a[..., None] * K + b[..., None] * mm(K, K)


def so3_log(R: Array) -> Array:
    """Matrix to rotation vector, through the quaternion (stable near 0 and pi)."""
    q = mat_to_quat(R)
    v = q[..., 1:]
    sin_half2 = jnp.sum(v * v, -1, keepdims=True)
    small = sin_half2 < 1e-12
    sin_half = jnp.sqrt(jnp.where(small, 1.0, sin_half2))
    half = jnp.arctan2(sin_half, q[..., :1])
    scale = jnp.where(small, 2.0 / jnp.maximum(q[..., :1], 1e-6), 2 * half / sin_half)
    return v * scale


def yaw_mat(R: Array) -> Array:
    """Heading (yaw-only) rotation of R, from its projected x axis."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = jnp.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o, one = jnp.zeros_like(c), jnp.ones_like(c)
    return jnp.stack((c, -s, o, s, c, o, o, o, one), -1).reshape((*R.shape[:-2], 3, 3))


def mat_to_6d(R: Array) -> Array:
    return R[..., :, :2].reshape((*R.shape[:-2], 6))


class State(NamedTuple):
    """Root position, rotation matrix, world linear and angular velocity, joint angles
    and velocities, and actuator activations (the rodent's actuators have ``filter``
    dynamics, so ``act`` is part of the Markov state)."""

    p: Array
    R: Array
    v: Array
    w: Array
    q: Array
    qd: Array
    act: Array

    @staticmethod
    def from_data(qpos: Array, qvel: Array, act: Array) -> "State":
        """MuJoCo free joint: qvel[0:3] is world linear, qvel[3:6] local angular."""
        R = quat_to_mat(qpos[..., 3:7])
        w = mv(R, qvel[..., 3:6])
        return State(
            qpos[..., :3], R, qvel[..., :3], w, qpos[..., 7:], qvel[..., 6:], act
        )

    @staticmethod
    def unflatten(x: Array, nj: int, na: int) -> "State":
        q, qd, act = jnp.split(x[..., 13 : 13 + 2 * nj + na], (nj, 2 * nj), -1)
        R = quat_to_mat(x[..., 3:7])
        return State(x[..., 0:3], R, x[..., 7:10], x[..., 10:13], q, qd, act)

    def flatten(self) -> Array:
        """Replay-buffer layout; the rotation is stored as a quaternion."""
        S = self
        return jnp.concatenate((S.p, mat_to_quat(S.R), S.v, S.w, S.q, S.qd, S.act), -1)

    def qpos_qvel(self) -> tuple[Array, Array]:
        qpos = jnp.concatenate((self.p, mat_to_quat(self.R), self.q), -1)
        qvel = jnp.concatenate((self.v, mv(mT(self.R), self.w), self.qd), -1)
        return qpos, qvel

    def invariant(self) -> Array:
        """Height, tilt (6D), root-frame velocities, joints and activations."""
        S, Rt = self, mT(self.R)
        tilt = mat_to_6d(mm(mT(yaw_mat(S.R)), S.R))
        return jnp.concatenate(
            (S.p[..., 2:3], tilt, mv(Rt, S.v), mv(Rt, S.w), S.q, S.qd, S.act), -1
        )

    def relative_to(self, S: "State") -> Array:
        """self in S's frames, the world model's output layout: position in the heading
        frame, rotation vector and velocities in the root frame."""
        Ht, Rt = mT(yaw_mat(S.R)), mT(S.R)
        return jnp.concatenate(
            (
                mv(Ht, self.p - S.p),
                so3_log(mm(Rt, self.R)),
                mv(Rt, self.v - S.v),
                mv(Rt, self.w - S.w),
                self.q - S.q,
                self.qd - S.qd,
                self.act - S.act,
            ),
            -1,
        )

    def advance(self, d: Array) -> "State":
        """The state whose ``relative_to(self)`` is d."""
        S, nj = self, self.q.shape[-1]
        q, qd, act = jnp.split(d[..., 12:], (nj, 2 * nj), -1)
        return State(
            S.p + mv(yaw_mat(S.R), d[..., 0:3]),
            mm(S.R, so3_exp(d[..., 3:6])),
            S.v + mv(S.R, d[..., 6:9]),
            S.w + mv(S.R, d[..., 9:12]),
            S.q + q,
            S.qd + qd,
            S.act + act,
        )


@struct.dataclass
class Reference:
    """``env.get_current_reference_state`` tabulated on the control-step grid: entry
    ``[clip, index]`` is the reference at ``start_frame * steps_per_frame +
    reference_step == index``. Sampling VNL's interpolated clips (with forward
    kinematics for the bodies) inside an imagined rollout would be far slower."""

    root_pos: Array  # (clips, indices, 3)
    root_quat: Array  # (clips, indices, 4)
    joints: Array  # (clips, indices, nj)
    joints_vel: Array  # (clips, indices, nj)
    bodies: Array  # (clips, indices, len(config.bodies), 3)

    def at(self, clip: Array, index: Array) -> "Reference":
        return jax.tree.map(lambda x: x[clip, index], self)


def build_reference(task: Imitation, steps_per_frame: int) -> Reference:
    n_index = (task.reference_clips.n_frames - 1) * steps_per_frame + 1

    @jax.jit
    def clip_table(clip: int) -> Reference:
        info = {
            "reference_clip": jnp.full(n_index, clip, jnp.int32),
            "start_frame": jnp.zeros(n_index, jnp.int32),
            "reference_step": jnp.arange(n_index, dtype=jnp.int32),
        }
        r = task.get_current_reference_state(None, info)
        bodies = jnp.stack([r.body_xpos(b) for b in task._config.bodies], -2)
        return Reference(
            r.root_position, r.root_quaternion, r.joints, r.joints_velocity, bodies
        )

    tables = [clip_table(c) for c in range(task.reference_clips.n_clips)]
    return jax.tree.map(lambda *x: jnp.stack(x), *tables)


class Kinematics(NamedTuple):
    xpos: Array
    xquat: Array
    velocimeter: Array
    gyro: Array
    qfrc_actuator: Array


_point_to_local = jnp.vectorize(
    math_utils.world_point_to_local, signature="(3),(3),(4)->(3)"
)
_vector_to_local = jnp.vectorize(
    math_utils.world_vector_to_local, signature="(3),(4)->(3)"
)
_relative_quat = jnp.vectorize(brax_math.relative_quat, signature="(4),(4)->(4)")


def _is_tracking_term(params: Mapping[str, object]) -> bool:
    """Tracking terms (Gaussians and the height range) are bounded by their weight; the
    others are costs."""
    return "exp_scale" in params or "healthy_z_range" in params


def _height_body(task: Imitation, data: mjx.Data) -> int:
    """The body whose height ``task._get_body_height`` reads (the rodent's torso, the
    fly's thorax), found by evaluating it on body positions set to the body ids. The
    environment expresses the appendage positions in this body's frame too."""
    ids = jnp.arange(data.xpos.shape[0], dtype=jnp.float32)
    xpos = jnp.zeros_like(data.xpos).at[:, 2].set(ids)
    return int(task._get_body_height(data.replace(xpos=xpos)))


def _sq(x: Array, axes: int | tuple[int, int] = -1) -> Array:
    return jnp.sum(x * x, axes)


class Heads:
    """Observation, goal, reward, termination and critic input of an imitation task."""

    def __init__(
        self,
        task: Imitation,
        observation_noise: Mapping[str, float],
        soft_termination_temperature: float,
    ) -> None:
        """``observation_noise``: half-width of the uniform noise per proprioception
        field; ``soft_termination_temperature``: width of each termination sigmoid as
        a fraction of its threshold (imagined rollouts only)."""
        cfg = task._config
        self.reward_terms = cfg.reward_terms.to_dict()
        self.criteria = cfg.termination_criteria.to_dict()
        self.soft_temp = soft_termination_temperature
        self.ctrl_dt: float = task._reference_control_dt
        spf = 1.0 / (self.ctrl_dt * cfg.mocap_hz)
        assert abs(spf - round(spf)) < 1e-6, (
            f"ctrl_dt must divide the mocap period: {spf}"
        )
        self.steps_per_frame = round(spf)
        offsets = np.asarray(task._reference_frame_offsets)
        self.reference_length = len(offsets)
        self.future_offsets = offsets * self.steps_per_frame
        # ``is_reference_truncated``: past the last frame whose lookahead is in the clip
        last_frame = task.reference_clips.n_frames - 1 - int(offsets[-1])
        self.last_index = last_frame * self.steps_per_frame

        m = task.mj_model
        self.model = mjx.put_model(m, impl="jax")
        self.data0 = mjx.make_data(m, impl="jax")
        # joint type 0 is mjJNT_FREE
        assert m.jnt_type[0] == 0 and m.nq - 7 == m.nv - 6, (
            "the heads need a free root joint followed by hinge or slide joints"
        )
        self.nj, self.na, self.nu = m.nq - 7, m.na, m.nu
        # MuJoCo length unit in millimetres (the fly's model is in cm), from gravity
        self.mm_per_unit = 1e3 * 9.81 / abs(float(m.opt.gravity[2]))
        sfx = task._suffix
        bodies, end_effs = list(cfg.bodies), list(cfg.end_effectors)
        self.root_id = m.body(f"{cfg.root_body}{sfx}").id
        self.torso_id = _height_body(task, self.data0)
        self.body_ids = np.asarray([m.body(f"{b}{sfx}").id for b in bodies])
        self.end_eff_ids = np.asarray([m.body(f"{b}{sfx}").id for b in end_effs])
        self.end_eff_idx = np.asarray([bodies.index(b) for b in end_effs])
        self.site_id = int(m.sensor(f"velocimeter{sfx}").objid[0])
        assert self.site_id == int(m.sensor(f"gyro{sfx}").objid[0])
        self.site_body = int(m.site_bodyid[self.site_id])
        self.site_root = int(m.body_rootid[self.site_body])

        # ``_get_proprioception`` without accelerometer and touch sensors
        sizes = {
            "joint_angles": self.nj,
            "joint_ang_vels": self.nj,
            "actuator_ctrl": m.nv,
            "body_height": 1,
            "world_zaxis": 3,
            "appendages_pos": 3 * len(end_effs),
            "velocimeter": 3,
            "gyro": 3,
            "prev_action": self.nu,
        }
        noise = dict.fromkeys(sizes, 0.0) | dict(observation_noise)
        assert noise.keys() == sizes.keys(), f"unknown fields {noise.keys() - sizes}"
        self.obs_noise = jnp.asarray(
            np.concatenate([np.full(n, noise[k]) for k, n in sizes.items()]),
            jnp.float32,
        )
        self.obs_dim = sum(sizes.values())
        nb = len(bodies)
        self.goal_dim = self.reference_length * (3 + 4 + self.nj + 3 * nb)
        self.state_dim = 13 + 2 * self.nj + self.na
        self.critic_dim = self.state_dim + self.nj + 3 * nb + 3 + 6 + self.goal_dim
        self.max_step_reward = sum(
            p["weight"] for p in self.reward_terms.values() if _is_tracking_term(p)
        )

    def reference_index(self, info: Mapping[str, Array]) -> tuple[Array, Array]:
        """(clip, index into ``Reference``) of an environment state's info."""
        index = info["start_frame"] * self.steps_per_frame + info["reference_step"]
        return info["reference_clip"], index

    def kinematics(self, S: State, ctrl: Array) -> Kinematics:
        """Body poses, head-site velocimeter and gyro, and actuator joint forces, as
        ``mjx.forward`` computes them at S on the environment's model. ``ctrl`` is the
        action applied in the step to S (``info["action"]``): the forces of actuators
        without activation dynamics (the fly's) depend on it."""
        qpos, qvel = S.qpos_qvel()
        batch = qpos.shape[:-1]
        m = self.model

        def one(qpos: Array, qvel: Array, act: Array, ctrl: Array) -> Kinematics:
            d = self.data0.replace(qpos=qpos, qvel=qvel, act=act, ctrl=ctrl)
            d = mjx.kinematics(m, d)
            d = mjx.com_pos(m, d)
            d = mjx.tendon(m, d)
            d = mjx.transmission(m, d)
            d = mjx.com_vel(m, d)
            # as ``mjx.fwd_velocity`` sets it, for velocity-dependent actuator bias
            moment = d._impl.actuator_moment  # ty: ignore[missing-union-attribute]
            d = d.tree_replace({"_impl.actuator_velocity": moment @ d.qvel})
            d = mjx.fwd_actuation(m, d)
            # ``sensor_vel`` of a velocimeter and a gyro on one site
            rot = d.site_xmat[self.site_id]
            cvel = d.cvel[self.site_body]
            dif = d.site_xpos[self.site_id] - d.subtree_com[self.site_root]
            return Kinematics(
                d.xpos,
                d.xquat,
                rot.T @ (cvel[3:] - jnp.cross(dif, cvel[:3])),
                rot.T @ cvel[:3],
                d.qfrc_actuator,
            )

        # an explicit batch size: the fly's ``act`` is empty (no actuator dynamics)
        n = math.prod(batch)
        flat = [x.reshape((n, x.shape[-1])) for x in (qpos, qvel, S.act, ctrl)]
        out = jax.vmap(one)(*flat)
        return jax.tree.map(lambda x: x.reshape((*batch, *x.shape[1:])), out)

    def bodies(self, fk: Kinematics) -> Array:
        """Positions of the config's ``bodies`` (..., nb, 3)."""
        return fk.xpos[..., self.body_ids, :]

    def proprioception(self, S: State, fk: Kinematics, prev_action: Array) -> Array:
        """``prev_action`` is ``info["prev_action"]``: a_{t-1} after the step with a_t."""
        torso_pos = fk.xpos[..., self.torso_id, :]
        torso_quat = fk.xquat[..., self.torso_id, :]
        ee = fk.xpos[..., self.end_eff_ids, :]
        app = _point_to_local(ee, torso_pos[..., None, :], torso_quat[..., None, :])
        root_mat = quat_to_mat(fk.xquat[..., self.root_id, :])
        return jnp.concatenate(
            (
                S.q,
                S.qd,
                fk.qfrc_actuator,
                torso_pos[..., 2:3],
                root_mat[..., 2, :],
                app.reshape((*app.shape[:-2], -1)),
                fk.velocimeter,
                fk.gyro,
                prev_action,
            ),
            -1,
        )

    def noise(self, rng: Array, shape: tuple[int, ...]) -> Array:
        return jax.random.uniform(rng, shape, minval=-1.0, maxval=1.0) * self.obs_noise

    def goal(
        self, S: State, fk: Kinematics, ref: Reference, clip: Array, index: Array
    ) -> Array:
        """``Imitation._get_imitation_target`` flattened like ``TrackMjxObsWrapper``,
        with the relative root quaternions in the w >= 0 hemisphere."""
        last = ref.root_pos.shape[1] - 1
        f = ref.at(
            clip[..., None], jnp.minimum(index[..., None] + self.future_offsets, last)
        )
        rp = fk.xpos[..., None, self.root_id, :]
        rq = fk.xquat[..., None, self.root_id, :]
        root = _point_to_local(f.root_pos, rp, rq)
        quat = hemisphere(_relative_quat(f.root_quat, rq))
        joint = f.joints - S.q[..., None, :]
        # bodies first, then future frames, as the environment stacks them
        diff = jnp.swapaxes(f.bodies - self.bodies(fk)[..., None, :, :], -2, -3)
        body = _vector_to_local(diff, rq[..., None, :, :])
        batch = S.q.shape[:-1]
        return jnp.concatenate(
            [x.reshape((*batch, -1)) for x in (root, quat, joint, body)], -1
        )

    def reward(
        self, S: State, fk: Kinematics, r: Reference, action: Array, last: Array
    ) -> tuple[Array, dict[str, Array]]:
        """The environment's reward at S (reference row ``r``) after ``action``;
        ``last`` is the action before it. Returns (reward, per-term rewards). Distances
        enter the Gaussians squared: ``gaussian_reward(norm)`` with a finite gradient
        at zero."""
        p = self.reward_terms
        bp = self.bodies(fk)
        torso_z = fk.xpos[..., self.torso_id, 2]
        dot = jnp.sum(fk.xquat[..., self.root_id, :] * r.root_quat, -1)
        angle = jnp.rad2deg(jnp.arccos(jnp.clip(2.0 * dot**2 - 1.0, -1.0, 1.0 - 1e-6)))
        ee = self.end_eff_idx

        def gauss(name: str, sq: Array) -> Array:
            return p[name]["weight"] * jnp.exp(-0.5 * sq / p[name]["exp_scale"] ** 2)

        power = math_utils.absolute_actuator_power(S.qpos_qvel()[1], fk.qfrc_actuator)
        terms = {
            "root_pos": gauss(
                "root_pos", _sq(r.root_pos - fk.xpos[..., self.root_id, :])
            ),
            "root_quat": gauss("root_quat", angle**2),
            "joints": gauss("joints", _sq(r.joints - S.q)),
            "joints_vel": gauss("joints_vel", _sq(r.joints_vel - S.qd)),
            "bodies_pos": gauss("bodies_pos", _sq(bp - r.bodies, (-1, -2))),
            "end_eff": gauss(
                "end_eff", _sq(bp[..., ee, :] - r.bodies[..., ee, :], (-1, -2))
            ),
            "control_cost": -p["control_cost"]["weight"] * _sq(action),
            "control_diff_cost": -p["control_diff_cost"]["weight"] * _sq(action - last),
            "energy_cost": -p["energy_cost"]["weight"]
            * jnp.minimum(power, p["energy_cost"]["max_value"]),
        }
        # the height range (``torso_z_range``, the fly's ``thorax_z_range``)
        for name, params in p.items():
            if "healthy_z_range" in params:
                lo, hi = params["healthy_z_range"]
                in_range = (torso_z >= lo) & (torso_z <= hi)
                terms[name] = params["weight"] * in_range.astype(jnp.float32)
        terms = {k: terms[k] for k in p}
        return reduce(operator.add, terms.values()), terms

    def termination_errors(
        self, S: State, fk: Kinematics, r: Reference
    ) -> list[tuple[Array, float]]:
        """(error, threshold) per criterion, smooth in the state. The rotation criterion
        ``angle > max`` is written ``1 - cos(angle) > 1 - cos(max)``, which has a
        gradient at zero; NaN termination has no imagined counterpart."""
        c = self.criteria
        root = fk.xpos[..., self.root_id, :]
        dot = jnp.sum(fk.xquat[..., self.root_id, :] * r.root_quat, -1)
        max_rot = math.radians(c["root_too_rotated"]["max_degrees"])
        return [
            (
                jnp.sqrt(jnp.sum((r.root_pos - root) ** 2, -1) + 1e-12),
                c["root_too_far"]["max_distance"],
            ),
            (2.0 * (1.0 - dot**2), 1.0 - math.cos(max_rot)),
            (
                jnp.sqrt(jnp.sum((r.joints - S.q) ** 2, -1) + 1e-12),
                c["pose_error"]["max_l2_error"],
            ),
        ]

    def soft_termination(self, S: State, fk: Kinematics, r: Reference) -> Array:
        """Differentiable termination probability."""
        errors = self.termination_errors(S, fk, r)
        p = [1 - jax.nn.sigmoid((e - th) / (self.soft_temp * th)) for e, th in errors]
        return 1 - reduce(operator.mul, p)

    def critic_features(
        self, S: State, fk: Kinematics, r: Reference, goal: Array
    ) -> Array:
        """Invariant state, joint error, body errors with the reference re-anchored to
        the root's position and heading, root position error in the heading frame,
        relative root rotation, and the goal."""
        Ht = mT(yaw_mat(S.R))
        rR = quat_to_mat(r.root_quat)
        dR = yaw_mat(mm(S.R, mT(rR)))
        anchor = jnp.concatenate((S.p[..., :2], r.root_pos[..., 2:3]), -1)
        ref_bodies = anchor[..., None, :] + mv(
            dR[..., None, :, :], r.bodies - r.root_pos[..., None, :]
        )
        e_body = mv(Ht[..., None, :, :], ref_bodies - self.bodies(fk))
        return jnp.concatenate(
            (
                S.invariant(),
                r.joints - S.q,
                e_body.reshape((*e_body.shape[:-2], -1)),
                mv(Ht, r.root_pos - S.p),
                mat_to_6d(mm(mT(S.R), rR)),
                goal,
            ),
            -1,
        )
