"""Traditional (analytical ballistic + inverse-kinematics/Jacobian) ball-throwing controller.

Uses only the task observations:
    obs = (qpos, qvel, qtor, target_position, ball_mass)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import mujoco

from scripts.throw.ball_throw_env import (
    ARMATURE,
    JOINT_NAMES,
    SPOON_URDF,
    SPOON_BALL_OFFSET_LINK6,
    ThrowObs,
)

G = 9.81


@dataclass
class ThrowPlan:
    psi: float                  # j1 azimuth angle [rad]
    q_windup: np.ndarray        # (6,) wind-up joint pose [rad]
    q_release: np.ndarray       # (6,) release joint pose [rad]
    dq_release: np.ndarray      # (6,) joint velocity at release [rad/s]
    p_release: np.ndarray       # (3,) expected ball world position at release [m]
    v_release: np.ndarray       # (3,) expected ball world velocity at release [m/s]
    t_windup: float             # duration of wind-up phase [s]
    t_hold: float               # brief settle after wind-up [s]
    t_swing: float              # duration of acceleration swing [s]
    t_brake: float              # duration of braking phase [s]
    q_brake_end: np.ndarray     # (6,) final pose after braking [rad]
    launch_speed: float         # required launch speed v0 [m/s]
    launch_angle: float         # launch elevation angle [rad]


class TraditionalThrowController:
    """Analytical ballistic planner + joint-space swing-and-brake controller."""

    def __init__(self, urdf_path: Path = SPOON_URDF, speed_gain: float = 1.0):
        # Internal kinematic + dynamic model (for FK, Jacobian, and inverse dynamics)
        spec = mujoco.MjSpec.from_file(str(urdf_path))
        for jname, arm in zip(JOINT_NAMES, ARMATURE):
            spec.joint(jname).armature = float(arm)
        link6 = spec.body("link6")
        site = link6.add_site()
        site.name = "spoon_ball"
        site.pos = SPOON_BALL_OFFSET_LINK6.tolist()
        self._model = spec.compile()
        self._data = mujoco.MjData(self._model)
        self._site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "spoon_ball")
        self.speed_gain = float(speed_gain)
        self._plan: ThrowPlan | None = None
        self._last_target: np.ndarray | None = None

    def fk_and_jac(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (spoon_ball_pos (3,), linear_jacobian (3, 6)) at joint config q."""
        self._data.qpos[:6] = q
        self._data.qvel[:6] = 0.0
        mujoco.mj_forward(self._model, self._data)
        pos = self._data.site_xpos[self._site_id].copy()
        jacp = np.zeros((3, self._model.nv), dtype=float)
        mujoco.mj_jacSite(self._model, self._data, jacp, None, self._site_id)
        return pos, jacp[:, :6].copy()

    def plan(self, target_position: np.ndarray, ball_mass: float) -> ThrowPlan:
        """Compute an analytical throw plan for target_position."""
        target = np.asarray(target_position, dtype=float)

        # Coordinated planar swing: pure j2 forward, j3 = 0.25, j4 = -0.80 (rigid wrist, zero whip).
        # With q4 = -0.80:
        #   - At q_windup (q2 <= 1.35): bowl tilt = 1.35 - 0.25 - 0.80 = +17 deg (ball stays locked even under accel!)
        #   - At q_release (q2 = 0.85): bowl tilt = -11.5 deg, launch elevation theta_r ~ 38 deg!
        swing_dir = np.array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

        q2_rel = 0.85
        q3_rel = 0.25
        q4_rel = -0.80

        # Compute local release position and tangent velocity at j1 = 0
        q_local = np.array([0.0, q2_rel, q3_rel, q4_rel, 0.0, 0.0])
        p_local, J_local = self.fk_and_jac(q_local)
        x_r, y_r, z_r = p_local
        v_unit_local = J_local @ swing_dir
        theta_r = float(np.arctan2(v_unit_local[2], v_unit_local[0]))

        # Solve exact j1 azimuth psi so the flight line p_xy + s * u(psi) hits target_xy
        # accounting for lateral offset y_r (~ -0.282 m).
        tx, ty, tz = target
        r_t = float(np.hypot(tx, ty))
        if r_t <= abs(y_r) + 0.05:
            raise ValueError(f"Target {target} is too close to base (r={r_t:.3f} m <= |y_r|={abs(y_r):.3f} m)")
        phi_t = float(np.arctan2(ty, tx))
        psi = phi_t - float(np.arcsin(np.clip(y_r / r_t, -0.99, 0.99)))
        psi = float((psi + np.pi) % (2.0 * np.pi) - np.pi)

        q_release = np.array([psi, q2_rel, q3_rel, q4_rel, 0.0, 0.0])
        p_release, J_rel = self.fk_and_jac(q_release)

        # Horizontal distance and height delta from release point to target
        delta_xy = target[:2] - p_release[:2]
        d_horiz = float(np.linalg.norm(delta_xy))
        dz = float(tz - p_release[2])

        # Exact projectile equation:
        # dz = d * tan(theta) - g * d^2 / (2 * v0^2 * cos^2(theta))
        denom = 2.0 * (np.cos(theta_r) ** 2) * (d_horiz * np.tan(theta_r) - dz)
        if denom <= 1e-6:
            raise ValueError(f"Target {target} unreachable with launch angle {np.rad2deg(theta_r):.1f} deg")
        v0 = float(np.sqrt(G * (d_horiz ** 2) / denom)) * self.speed_gain

        # Scale swing_dir so ||J_rel @ dq_release|| == v0
        v_per_omega = J_rel @ swing_dir
        omega = v0 / float(np.linalg.norm(v_per_omega))
        dq_release = omega * swing_dir
        v_release = J_rel @ dq_release

        # Wind-up pose: back up j2 up to 1.55 rad (bowl tilt <= 28.6 deg, 0.70 rad swing arc)
        max_q2_windup = 1.55
        t_swing = 0.40
        q_windup = q_release - 0.5 * dq_release * t_swing
        if q_windup[1] > max_q2_windup:
            scale = (max_q2_windup - q_release[1]) / max(q_windup[1] - q_release[1], 1e-6)
            t_swing *= scale
            q_windup = q_release - 0.5 * dq_release * t_swing

        # Braking phase: decelerate rapidly at ~30 rad/s^2 so ball flies out of bowl
        max_dq = float(np.max(np.abs(dq_release)))
        brake_acc = 35.0  # rad/s^2
        t_brake = max(0.06, max_dq / brake_acc)
        q_brake_end = q_release + 0.5 * dq_release * t_brake

        t_windup = 1.0
        t_hold = 0.20

        return ThrowPlan(
            psi=psi,
            q_windup=q_windup,
            q_release=q_release,
            dq_release=dq_release,
            p_release=p_release,
            v_release=v_release,
            t_windup=t_windup,
            t_hold=t_hold,
            t_swing=t_swing,
            t_brake=t_brake,
            q_brake_end=q_brake_end,
            launch_speed=v0,
            launch_angle=theta_r,
        )

    @staticmethod
    def _min_jerk(tau: float) -> tuple[float, float]:
        """Minimum-jerk interpolation s(tau), ds/dtau for tau in [0, 1]."""
        tau = float(np.clip(tau, 0.0, 1.0))
        s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
        ds = 30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4
        return s, ds

    def act(self, obs: ThrowObs, t: float, q0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_des, dq_des, ddq_des) at time t given current obs."""
        if self._plan is None or self._last_target is None or not np.allclose(obs.target_position, self._last_target):
            self._plan = self.plan(obs.target_position, obs.ball_mass)
            self._last_target = obs.target_position.copy()

        p = self._plan
        if q0 is None:
            q0 = np.zeros(6, dtype=float)

        t1 = p.t_windup
        t2 = t1 + p.t_hold
        t3 = t2 + p.t_swing
        t4 = t3 + p.t_brake

        if t < t1:
            # Phase 1: smooth wind-up to q_windup (bowl stays within 40 deg of level)
            s, ds = self._min_jerk(t / t1)
            q_des = q0 + s * (p.q_windup - q0)
            dq_des = (ds / t1) * (p.q_windup - q0)
            ddq_des = np.zeros(6)
        elif t < t2:
            # Phase 1b: brief hold at wind-up
            q_des = p.q_windup.copy()
            dq_des = np.zeros(6)
            ddq_des = np.zeros(6)
        elif t < t3:
            # Phase 2: constant-acceleration swing from (q_windup, 0) to (q_release, dq_release)
            dt = t - t2
            acc = p.dq_release / p.t_swing
            q_des = p.q_windup + 0.5 * acc * (dt ** 2)
            dq_des = acc * dt
            ddq_des = acc.copy()
        elif t < t4:
            # Phase 3: sharp braking to release the ball
            dt = t - t3
            acc = -p.dq_release / p.t_brake
            q_des = p.q_release + p.dq_release * dt + 0.5 * acc * (dt ** 2)
            dq_des = p.dq_release + acc * dt
            ddq_des = acc.copy()
        else:
            # Phase 4: hold final pose
            q_des = p.q_brake_end.copy()
            dq_des = np.zeros(6)
            ddq_des = np.zeros(6)

        return q_des, dq_des, ddq_des

    def compute_torque(self, obs: ThrowObs, t: float, q0: np.ndarray | None = None) -> np.ndarray:
        """Computed-torque (inverse dynamics + PD) controller using only obs."""
        q_des, dq_des, ddq_des = self.act(obs, t, q0=q0)
        kp = np.array([120.0, 160.0, 140.0, 80.0, 20.0, 20.0])
        kd = np.array([8.0, 10.0, 8.0, 5.0, 0.6, 0.6])
        ddq_cmd = ddq_des + kp * (q_des - obs.qpos) + kd * (dq_des - obs.qvel)
        # Inverse dynamics on internal model (using only obs.qpos, obs.qvel)
        self._data.qpos[:6] = obs.qpos
        self._data.qvel[:6] = obs.qvel
        self._data.qacc[:6] = ddq_cmd
        mujoco.mj_inverse(self._model, self._data)
        return self._data.qfrc_inverse[:6].copy()
