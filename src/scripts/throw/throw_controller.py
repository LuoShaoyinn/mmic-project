"""Traditional (analytical ballistic + inverse-kinematics/Jacobian) ball-throwing controller.

Pure-NumPy FK and Jacobian parsed directly from the URDF (no MuJoCo required on hardware).
Uses only the task observations:
    obs = (qpos, qvel, qtor, target_position, ball_mass)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SPOON_URDF = REPO_ROOT / "assets" / "robodyno_arm" / "robodyno_arm_spoon.urdf"
JOINT_NAMES = ("j1", "j2", "j3", "j4", "j5", "j6")
SPOON_BALL_OFFSET_LINK6 = np.array([0.0, 0.0, 0.241], dtype=float)
G = 9.81


@dataclass
class ThrowObs:
    qpos: np.ndarray            # (6,) joint positions [rad]
    qvel: np.ndarray            # (6,) joint velocities [rad/s]
    qtor: np.ndarray            # (6,) applied joint torques [Nm]
    target_position: np.ndarray # (3,) target [x, y, z] in world frame [m]
    ball_mass: float            # ball mass [kg]


def _rpy_to_mat(rpy: np.ndarray) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=np.float64)


def _axis_angle_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    x, y, z = a
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C,     x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C,     y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


class _PureUrdfKinematics:
    """Lightweight pure-NumPy 6-DOF serial FK and linear Jacobian for spoon_ball."""

    def __init__(self, urdf_path: Path = SPOON_URDF):
        root = ET.parse(urdf_path).getroot()
        joints_by_name = {j.attrib["name"]: j for j in root.findall("joint")}
        self.origins_xyz: list[np.ndarray] = []
        self.origins_R: list[np.ndarray] = []
        self.axes: list[np.ndarray] = []
        for name in JOINT_NAMES:
            j = joints_by_name[name]
            orig = j.find("origin")
            xyz = np.fromstring(orig.attrib.get("xyz", "0 0 0"), sep=" ") if orig is not None else np.zeros(3)
            rpy = np.fromstring(orig.attrib.get("rpy", "0 0 0"), sep=" ") if orig is not None else np.zeros(3)
            ax_el = j.find("axis")
            axis = np.fromstring(ax_el.attrib.get("xyz", "0 0 1"), sep=" ") if ax_el is not None else np.array([0.0, 0.0, 1.0])
            self.origins_xyz.append(xyz)
            self.origins_R.append(_rpy_to_mat(rpy))
            self.axes.append(axis / max(np.linalg.norm(axis), 1e-12))

    def fk_and_jac(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (spoon_ball_pos (3,), linear_jacobian (3, 6)) in world frame."""
        p = np.zeros(3, dtype=np.float64)
        R = np.eye(3, dtype=np.float64)
        j_origins = []
        j_axes_world = []

        for i in range(6):
            p = p + R @ self.origins_xyz[i]
            R = R @ self.origins_R[i]
            j_origins.append(p.copy())
            j_axes_world.append((R @ self.axes[i]).copy())
            R = R @ _axis_angle_mat(self.axes[i], float(q[i]))

        p_ball = p + R @ SPOON_BALL_OFFSET_LINK6
        J = np.zeros((3, 6), dtype=np.float64)
        for i in range(6):
            J[:, i] = np.cross(j_axes_world[i], p_ball - j_origins[i])
        return p_ball, J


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
        self.urdf_path = Path(urdf_path)
        self._kin = _PureUrdfKinematics(self.urdf_path)
        self.speed_gain = float(speed_gain)
        self._plan: ThrowPlan | None = None
        self._last_target: np.ndarray | None = None
        self._mj_model = None
        self._mj_data = None

    def fk_and_jac(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (spoon_ball_pos (3,), linear_jacobian (3, 6)) at joint config q."""
        return self._kin.fk_and_jac(q)

    def plan(self, target_position: np.ndarray, ball_mass: float) -> ThrowPlan:
        """Compute an analytical throw plan for target_position."""
        target = np.asarray(target_position, dtype=float)

        # Coordinated j2 + j3 forward swing (j4 fixed -> zero wrist whip):
        # j2 axis = -Y (neg = fwd), j3 axis = +Y (pos = fwd), both stay <= 3.7 rad/s!
        swing_dir = np.array([0.0, -1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)

        q2_rel = 0.85
        q3_rel = 0.35
        q4_rel = -0.95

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

        # Scale swing_dir so ||J_rel @ dq_release|| == v0, respecting the 3.85 rad/s motor ceiling
        v_per_omega = J_rel @ swing_dir
        omega = v0 / float(np.linalg.norm(v_per_omega))
        max_joint_vel = 3.70  # stay safely under real 3.85 rad/s ceiling
        peak_dir = float(np.max(np.abs(swing_dir)))
        if omega * peak_dir > max_joint_vel:
            omega = max_joint_vel / peak_dir
        dq_release = omega * swing_dir
        v_release = J_rel @ dq_release

        # Wind-up pose: back up along -dq_release while keeping bowl tilt (q2 - q3 + q4) <= 0.50 rad (28.6 deg)
        t_swing = 0.36
        q_windup = q_release - 0.5 * dq_release * t_swing
        tilt_rel = q_release[1] - q_release[2] + q_release[3]
        tilt_w = q_windup[1] - q_windup[2] + q_windup[3]
        max_tilt = 0.55  # 31.5 deg
        if tilt_w > max_tilt:
            scale = (max_tilt - tilt_rel) / max(tilt_w - tilt_rel, 1e-6)
            t_swing *= scale
            q_windup = q_release - 0.5 * dq_release * t_swing

        # Braking phase: decelerate rapidly at ~35 rad/s^2 so ball flies out of bowl
        max_dq = float(np.max(np.abs(dq_release)))
        brake_acc = 35.0  # rad/s^2
        t_brake = max(0.06, max_dq / brake_acc)
        q_brake_end = q_release + 0.5 * dq_release * t_brake

        t_windup = 3.0
        t_hold = 0.50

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
            # Phase 1: smooth wind-up to q_windup (bowl stays within 28.6 deg of level)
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
        """Computed-torque (inverse dynamics + PD) controller for MuJoCo simulation."""
        import mujoco
        from scripts.throw.ball_throw_env import ARMATURE

        if self._mj_model is None:
            spec = mujoco.MjSpec.from_file(str(self.urdf_path))
            for jname, arm in zip(JOINT_NAMES, ARMATURE):
                spec.joint(jname).armature = float(arm)
            self._mj_model = spec.compile()
            self._mj_data = mujoco.MjData(self._mj_model)

        q_des, dq_des, ddq_des = self.act(obs, t, q0=q0)
        kp = np.array([120.0, 160.0, 140.0, 80.0, 20.0, 20.0])
        kd = np.array([8.0, 10.0, 8.0, 5.0, 0.6, 0.6])
        ddq_cmd = ddq_des + kp * (q_des - obs.qpos) + kd * (dq_des - obs.qvel)
        self._mj_data.qpos[:6] = obs.qpos
        self._mj_data.qvel[:6] = obs.qvel
        self._mj_data.qacc[:6] = ddq_cmd
        mujoco.mj_inverse(self._mj_model, self._mj_data)
        return self._mj_data.qfrc_inverse[:6].copy()
