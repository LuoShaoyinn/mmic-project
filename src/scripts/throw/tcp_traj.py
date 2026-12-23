"""End-effector trajectory for actuator identification (shared by record and preview).

The end effector (URDF ``ee_link``) follows a smooth closed 3D curve around a
gripper-down pose while its orientation wobbles, so that all six joints move at once.
Inverse kinematics turns the path into joint angles, and the lap time is chosen so that
no joint exceeds ``max_joint_speed``. The same path is driven at several speeds, which
is what separates friction from inertia in the fit.

FK and IK are the existing ones of the teleop tool (SerialUrdfKinematics.solve_ik_step in
src/scripts/robodyno/tcp_teleop_tui.py); this file only calls them. Only numpy is needed.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
URDF = REPO_ROOT / "assets" / "robodyno_arm" / "robodyno_arm.urdf"
# Bent, gripper-down pose the IK starts from (DEFAULT_HOME_Q of tcp_teleop_tui.py).
SEED_Q = (0.314, -0.260, 1.995, 0.684, 1.571, 0.313)
RAMP_S = 1.0  # every lap starts and ends at rest, with raised-cosine ramps of this length


def _teleop_module():
    name = "tcp_teleop_tui"
    if name not in sys.modules:
        path = REPO_ROOT / "src" / "scripts" / "robodyno" / "tcp_teleop_tui.py"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # dataclasses look the module up while the class is built
        spec.loader.exec_module(mod)
    return sys.modules[name]


def load_kinematics(urdf: Path = URDF):
    return _teleop_module().SerialUrdfKinematics(urdf)


@dataclass(frozen=True)
class PathSpec:
    """offset(theta) = amp * sin(harmonic * theta + phase), theta in [0, 2 pi) per lap.

    The defaults come from a random search over reachable paths, scored on how evenly the
    six joints move and how well inertia, friction and gravity torque can be told apart.
    """

    center: tuple[float, float, float] = (0.285, 0.0, 0.291)  # ee_link position, m
    pos_amp: tuple[float, float, float] = (0.073, 0.096, 0.056)  # x, y, z in m
    pos_harm: tuple[int, int, int] = (3, 2, 1)
    pos_phase: tuple[float, float, float] = (4.24, 5.66, 0.61)
    rot_amp: tuple[float, float, float] = (0.46, 0.46, 0.45)  # about world x, y, z in rad
    rot_harm: tuple[int, int, int] = (3, 1, 3)
    rot_phase: tuple[float, float, float] = (4.24, 1.26, 1.15)


@dataclass
class JointPath:
    theta: np.ndarray  # (n+1,), 0 .. 2 pi inclusive
    q: np.ndarray  # (n+1, 6)
    dq: np.ndarray  # (n+1, 6), d q / d theta
    ee: np.ndarray  # (n+1, 3)


@dataclass
class Segment:
    """Joint trajectory sampled at a fixed rate."""

    name: str
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    params: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        x = min(max(t, 0.0), self.duration) / (self.t[1] - self.t[0])
        i = min(int(x), self.t.size - 2)
        w = x - i
        return (1 - w) * self.q[i] + w * self.q[i + 1], (1 - w) * self.qd[i] + w * self.qd[i + 1]


def build_path(kin, spec: PathSpec = PathSpec(), n: int = 720) -> JointPath:
    """Solve IK along one lap; raises ValueError if the path is not reachable."""
    rpy = _teleop_module()._rpy_to_rot
    down = kin.fk_and_jacobian(np.array(SEED_Q))[0][:3, :3]
    theta = np.linspace(0.0, 2 * math.pi, n + 1)

    def offsets(amp, harm, phase) -> np.ndarray:
        return np.array(amp) * np.sin(np.outer(theta, harm) + np.array(phase))

    ee = np.array(spec.center) + offsets(spec.pos_amp, spec.pos_harm, spec.pos_phase)
    rot = offsets(spec.rot_amp, spec.rot_harm, spec.rot_phase)
    q = np.empty((n + 1, kin.n_dof))
    seed = np.array(SEED_Q, dtype=float)
    for i in range(n + 1):
        T = np.eye(4)
        T[:3, :3] = rpy(*rot[i]) @ down
        T[:3, 3] = ee[i]
        # Coarse solve only for the first point (far from the seed), then track tightly.
        if i == 0:
            seed, _, _, _ = kin.solve_ik_step(seed, T, max_iter=200)
        q[i], _, pos_err, rot_err = kin.solve_ik_step(seed, T, damping=1e-3, max_iter=30, pos_tol=1e-8, rot_tol=1e-7)
        if pos_err > 1e-6 or rot_err > 1e-5:
            raise ValueError(f"IK failed at {i}/{n}: position error {pos_err:.1e} m, rotation error {rot_err:.1e} rad")
        seed = q[i]
    if np.abs(q[-1] - q[0]).max() > 1e-4:
        raise ValueError("IK does not return to the same joint angles after one lap")
    h = theta[1]
    dq = (np.roll(q[:-1], -1, axis=0) - np.roll(q[:-1], 1, axis=0)) / (2 * h)
    return JointPath(theta, q, np.vstack([dq, dq[:1]]), ee)


def build_lap(path: JointPath, name: str, max_joint_speed: float, rate: float) -> Segment:
    """One lap whose fastest joint peaks at max_joint_speed; starts and ends at rest."""
    w = max_joint_speed / np.abs(path.dq).max()  # cruise d theta / dt
    cruise = 2 * math.pi / w - RAMP_S  # each ramp covers w * RAMP_S / 2
    if cruise <= 0:
        raise ValueError(f"{name}: max joint speed {max_joint_speed} rad/s is too fast for a {RAMP_S} s ramp")
    total = cruise + 2 * RAMP_S
    t = np.linspace(0.0, total, int(math.ceil(total * rate)) + 1)

    def ramp(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.clip(x, 0.0, RAMP_S)
        return 0.5 * (x - RAMP_S / math.pi * np.sin(math.pi * x / RAMP_S)), 0.5 * (1 - np.cos(math.pi * x / RAMP_S))

    up, up_rate = ramp(t)
    down, down_rate = ramp(t - (total - RAMP_S))
    theta = w * (up + np.clip(t - RAMP_S, 0.0, None) - down)
    theta_dot = w * (up_rate - down_rate)
    q = np.column_stack([np.interp(theta, path.theta, path.q[:, j]) for j in range(path.q.shape[1])])
    dq = np.column_stack([np.interp(theta, path.theta, path.dq[:, j]) for j in range(path.q.shape[1])])
    return Segment(name, t, q, dq * theta_dot[:, None], {"max_joint_speed": max_joint_speed, "lap_s": total})


def build_move(name: str, q_from: np.ndarray, q_to: np.ndarray, max_joint_speed: float, rate: float) -> Segment:
    """Minimum-jerk joint-space move whose fastest joint peaks at max_joint_speed."""
    delta = np.asarray(q_to, float) - np.asarray(q_from, float)
    total = max(1.0, 1.875 * np.abs(delta).max() / max_joint_speed)
    t = np.linspace(0.0, total, int(math.ceil(total * rate)) + 1)
    x = t / total
    s = 10 * x**3 - 15 * x**4 + 6 * x**5
    ds = (30 * x**2 - 60 * x**3 + 30 * x**4) / total
    return Segment(name, t, np.asarray(q_from, float) + s[:, None] * delta, ds[:, None] * delta,
                   {"max_joint_speed": max_joint_speed})


def build_all(q_start: np.ndarray, max_joint_speed: float, lap_scales: list[float], move_speed: float,
              rate: float, spec: PathSpec = PathSpec(), urdf: Path = URDF) -> tuple[list[Segment], JointPath]:
    """approach -> one lap per scale -> return to q_start."""
    path = build_path(load_kinematics(urdf), spec)
    segs = [build_move("approach", q_start, path.q[0], move_speed, rate)]
    for i, scale in enumerate(lap_scales, 1):
        segs.append(build_lap(path, f"lap{i}", max_joint_speed * scale, rate))
    segs.append(build_move("return", path.q[0], q_start, move_speed, rate))
    return segs, path
