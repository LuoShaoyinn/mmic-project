#!/usr/bin/env python3
"""Isolated curses TUI for TCP keyboard teleoperation of Robodyno arm using URDF DLS IK.

Features:
- Pure numpy + stdlib URDF FK / geometric Jacobian / damped least-squares (DLS) IK.
- Reads zero_abs_pos & joint_dirs from ~/calibration.yaml.
- Optional smooth move to a safe workspace home pose on startup (--go-home).
- Immediate hardware damping mode (velocity_mode, vel=0.0, low current limit) if any
  large joint angle jump or tracking error is detected, or on Ctrl-C / 'x'.
"""

from __future__ import annotations

import argparse
import curses
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

DEFAULT_IDS = (0x10, 0x11, 0x12, 0x13, 0x14, 0x15)
DEFAULT_GRIPPER_ID = 0x1A
DEFAULT_CALIBRATION = Path.home() / "calibration.yaml"
DEFAULT_URDF = Path(__file__).resolve().parents[3] / "assets" / "robodyno_arm" / "robodyno_arm.urdf"
DEFAULT_HOME_Q = (0.314, -0.260, 1.995, 0.684, 1.571, 0.313)
POS_STEPS = (0.002, 0.005, 0.01, 0.02, 0.04)  # meters


@dataclass
class UrdfJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_T: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _make_T(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rpy_to_rot(rpy[0], rpy[1], rpy[2])
    T[:3, 3] = xyz
    return T


def _rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    c = math.cos(angle)
    s = math.sin(angle)
    K = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _rot_error(R_target: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Orientation error vector in world frame (R_target @ R_cur^T)."""
    R_err = R_target @ R_cur.T
    tr = float(np.clip(np.trace(R_err), -1.0, 3.0))
    angle = math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0))))
    if angle < 1e-6:
        return np.zeros(3, dtype=np.float64)
    s = math.sin(angle)
    if abs(s) < 1e-6:
        return 0.5 * np.array(
            [
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ],
            dtype=np.float64,
        )
    return (angle / (2.0 * s)) * np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )


class SerialUrdfKinematics:
    def __init__(self, urdf_path: Path, base_link: str = "base_link", ee_link: str = "ee_link") -> None:
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        by_parent: dict[str, list[UrdfJoint]] = {}
        for j in root.findall("joint"):
            jtype = j.attrib["type"]
            parent = j.find("parent").attrib["link"]
            child = j.find("child").attrib["link"]
            origin = j.find("origin")
            xyz = [float(v) for v in origin.attrib.get("xyz", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            rpy = [float(v) for v in origin.attrib.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            axis_el = j.find("axis")
            axis = np.array(
                [float(v) for v in axis_el.attrib.get("xyz", "0 0 1").split()] if axis_el is not None else [0.0, 0.0, 1.0],
                dtype=np.float64,
            )
            limit_el = j.find("limit")
            lower = float(limit_el.attrib.get("lower", -2 * math.pi)) if limit_el is not None else -2 * math.pi
            upper = float(limit_el.attrib.get("upper", 2 * math.pi)) if limit_el is not None else 2 * math.pi
            uj = UrdfJoint(
                name=j.attrib["name"],
                joint_type=jtype,
                parent=parent,
                child=child,
                origin_T=_make_T(xyz, rpy),
                axis=axis,
                lower=lower,
                upper=upper,
            )
            by_parent.setdefault(parent, []).append(uj)

        # Follow unique path from base_link to ee_link
        chain: list[UrdfJoint] = []
        cur = base_link
        while cur != ee_link:
            children = by_parent.get(cur, [])
            if not children:
                raise ValueError(f"Could not find kinematic chain from {base_link} to {ee_link} in {urdf_path}")
            j = children[0]
            chain.append(j)
            cur = j.child

        self.chain = chain
        self.actuated = [j for j in chain if j.joint_type in ("revolute", "continuous")]
        self.n_dof = len(self.actuated)
        self.lower = np.array([j.lower for j in self.actuated], dtype=np.float64)
        self.upper = np.array([j.upper for j in self.actuated], dtype=np.float64)

    def fk_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T = np.eye(4, dtype=np.float64)
        origins: list[np.ndarray] = []
        axes: list[np.ndarray] = []
        qi = 0
        for j in self.chain:
            T = T @ j.origin_T
            if j.joint_type in ("revolute", "continuous"):
                origins.append(T[:3, 3].copy())
                axes.append((T[:3, :3] @ j.axis).copy())
                T_rot = np.eye(4, dtype=np.float64)
                T_rot[:3, :3] = _rot_axis_angle(j.axis, float(q[qi]))
                T = T @ T_rot
                qi += 1

        p_ee = T[:3, 3]
        J = np.zeros((6, self.n_dof), dtype=np.float64)
        for i in range(self.n_dof):
            J[:3, i] = np.cross(axes[i], p_ee - origins[i])
            J[3:, i] = axes[i]
        return T, J

    def solve_ik_step(
        self,
        q_seed: np.ndarray,
        T_target: np.ndarray,
        *,
        damping: float = 0.05,
        max_iter: int = 30,
        max_dq_per_iter: float = 0.15,
        pos_tol: float = 5e-4,
        rot_tol: float = 5e-3,
    ) -> tuple[np.ndarray, bool, float, float]:
        q = np.clip(q_seed.astype(np.float64).copy(), self.lower, self.upper)
        lam2 = damping * damping
        eye6 = np.eye(6, dtype=np.float64)
        pos_err_norm = float("inf")
        rot_err_norm = float("inf")

        for _ in range(max_iter):
            T_cur, J = self.fk_and_jacobian(q)
            e_pos = T_target[:3, 3] - T_cur[:3, 3]
            e_rot = _rot_error(T_target[:3, :3], T_cur[:3, :3])
            pos_err_norm = float(np.linalg.norm(e_pos))
            rot_err_norm = float(np.linalg.norm(e_rot))
            if pos_err_norm < pos_tol and rot_err_norm < rot_tol:
                return q, True, pos_err_norm, rot_err_norm

            e = np.concatenate([e_pos, e_rot])
            JJt = J @ J.T + lam2 * eye6
            dq = J.T @ np.linalg.solve(JJt, e)
            max_step = float(np.max(np.abs(dq)))
            if max_step > max_dq_per_iter:
                dq *= max_dq_per_iter / max_step
            q = np.clip(q + dq, self.lower, self.upper)

        return q, (pos_err_norm < 5e-3 and rot_err_norm < 5e-2), pos_err_norm, rot_err_norm


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TCP keyboard teleop TUI with jump->damping safety.")
    parser.add_argument("--channel", default=None, help="SocketCAN channel (default: robodyno default)")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION, help="Calibration YAML path")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="Path to robodyno_arm.urdf")
    parser.add_argument("--speed", type=float, default=0.25, help="Max joint speed in rad/s for home move (default: 0.25)")
    parser.add_argument("--current-limit", type=float, default=6.0, help="Motor current limit in A (default: 6.0)")
    parser.add_argument("--stop-current", type=float, default=6.0, help="Safety stop/damping current limit in A (default: 6.0, holds against gravity)")
    parser.add_argument("--bandwidth", type=float, default=15.0, help="Position filter bandwidth in Hz (default: 15.0)")
    parser.add_argument("--max-jump", type=float, default=0.35, help="Max allowed joint angle jump in rad before safety stop (default: 0.35)")
    parser.add_argument("--gripper-id", type=lambda x: int(x, 0), default=DEFAULT_GRIPPER_ID, help="Gripper CAN ID (default: 0x1a)")
    parser.add_argument("--no-gripper", action="store_true", help="Disable gripper control even if connected.")
    parser.add_argument("--gripper-step", type=float, default=15.0, help="Gripper jog step in motor rad (default: 15.0)")
    parser.add_argument("--gripper-current", type=float, default=2.0, help="Gripper current limit in A (default: 2.0)")
    parser.add_argument("--gripper-bandwidth", type=float, default=10.0, help="Gripper position filter bandwidth in Hz (default: 10.0)")
    parser.add_argument("--go-home", action="store_true", help="Softly move to normal workspace home pose on startup.")
    parser.add_argument("--timeout", type=float, default=0.15, help="CAN feedback timeout in seconds (default: 0.15)")
    return parser.parse_args()


def _load_calibration(path: Path) -> tuple[list[int], np.ndarray, np.ndarray]:
    path = path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    joint_ids: list[int] = []
    zero_abs: list[float] = []
    joint_dirs: list[int] = []
    section: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("joint_ids:"):
            section = "ids"
            continue
        if line.startswith("zero_abs_pos:"):
            section = "zero"
            continue
        if line.startswith("joint_dirs:"):
            section = "dirs"
            continue
        if not line.startswith("-"):
            section = None
            continue
        val = line[1:].strip()
        if section == "ids":
            joint_ids.append(int(val, 0))
        elif section == "zero":
            zero_abs.append(float(val))
        elif section == "dirs":
            joint_dirs.append(-1 if int(float(val)) < 0 else 1)
    if not joint_ids:
        joint_ids = list(DEFAULT_IDS)
    if len(zero_abs) != len(joint_ids):
        raise ValueError(f"Calibration mismatch in {path}")
    if len(joint_dirs) != len(joint_ids):
        joint_dirs = [1] * len(joint_ids)
    return joint_ids, np.array(zero_abs, dtype=np.float64), np.array(joint_dirs, dtype=np.float64)


def _abs_to_q(abs_pos: np.ndarray, zero_abs: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    return dirs * (abs_pos - zero_abs)


def _q_to_abs(q: np.ndarray, zero_abs: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    return zero_abs + dirs * q


def _read_abs_all(motors: Sequence, timeout: float) -> np.ndarray | None:
    vals: list[float] = []
    for m in motors:
        p = m.get_abs_pos(timeout=timeout)
        if p is None or not math.isfinite(p):
            return None
        vals.append(float(p))
    return np.array(vals, dtype=np.float64)


def _enter_damping(motors: Sequence, damping_current: float, gripper=None) -> None:
    for m in motors:
        try:
            m.velocity_mode()
            m.set_current_limit(damping_current)
            m.set_vel(0.0)
        except Exception:
            pass
    if gripper is not None:
        try:
            gripper.velocity_mode()
            gripper.set_vel(0.0)
        except Exception:
            pass


def _enable_position_hold(motors: Sequence, q_hold: np.ndarray, zero_abs: np.ndarray, dirs: np.ndarray, args: argparse.Namespace) -> None:
    abs_hold = _q_to_abs(q_hold, zero_abs, dirs)
    for i, m in enumerate(motors):
        m.set_current_limit(args.current_limit)
        m.set_vel_limit(max(args.speed * 2.0, 0.4))
        m.position_filter_mode(args.bandwidth)
        m.set_abs_pos(float(abs_hold[i]))
        m.enable()


def _soft_move_q(
    motors: Sequence,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    zero_abs: np.ndarray,
    dirs: np.ndarray,
    args: argparse.Namespace,
) -> tuple[bool, str]:
    deltas = q_goal - q_start
    max_delta = float(np.max(np.abs(deltas)))
    if max_delta < 1e-4:
        return True, "Already at target."
    duration = max(2.0, 0.5 * math.pi * max_delta / max(args.speed, 0.05))
    rate = 50.0
    n_steps = max(1, int(round(duration * rate)))
    dt = duration / n_steps
    q_prev_meas = q_start.copy()

    for step in range(1, n_steps + 1):
        alpha = 0.5 * (1.0 - math.cos(math.pi * step / n_steps))
        q_cmd = q_start + alpha * deltas
        abs_cmd = _q_to_abs(q_cmd, zero_abs, dirs)
        for i, m in enumerate(motors):
            m.set_abs_pos(float(abs_cmd[i]))
        time.sleep(dt)
        abs_meas = _read_abs_all(motors, args.timeout)
        if abs_meas is not None:
            q_meas = _abs_to_q(abs_meas, zero_abs, dirs)
            step_jump = float(np.max(np.abs(q_meas - q_prev_meas)))
            if step_jump > args.max_jump:
                j_idx = int(np.argmax(np.abs(q_meas - q_prev_meas)))
                _enter_damping(motors, args.stop_current)
                return False, f"SAFETY STOP: j{j_idx+1} jumped {step_jump:.3f} rad (> {args.max_jump:.3f})"
            q_prev_meas = q_meas
    return True, "Reached target pose."


def _run_tui(stdscr, args: argparse.Namespace) -> None:
    from robodyno.components.can_bus.motor import Motor
    from robodyno.interfaces import CanBus

    kin = SerialUrdfKinematics(args.urdf)
    joint_ids, zero_abs, dirs = _load_calibration(args.calibration)
    if len(joint_ids) != kin.n_dof:
        raise ValueError(f"Calibration DOF ({len(joint_ids)}) != URDF DOF ({kin.n_dof})")

    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(50)

    can = CanBus(args.channel) if args.channel is not None else CanBus()
    motors = [Motor(can, mid) for mid in joint_ids]

    gripper = None
    gripper_pos = 0.0
    gripper_cmd = 0.0
    gripper_enabled = False
    if not args.no_gripper:
        try:
            g = Motor(can, args.gripper_id)
            gp = g.get_abs_pos(timeout=0.15)
            if gp is not None and math.isfinite(gp):
                gripper = g
                gripper_pos = float(gp)
                gripper_cmd = float(gp)
        except Exception:
            gripper = None

    mode = "DAMPING"
    step_idx = 2  # 0.01 m
    status_msg = "Connected in DAMPING mode. Press 'e' to enable or 'h' to go to home TCP pose."
    if gripper is not None:
        status_msg += f" Gripper {hex(args.gripper_id)} detected."

    try:
        abs_init = _read_abs_all(motors, args.timeout)
        if abs_init is None:
            raise RuntimeError("Failed to read initial abs_pos from all motors.")
        q_meas = _abs_to_q(abs_init, zero_abs, dirs)
        q_prev_meas = q_meas.copy()
        q_cmd = q_meas.copy()
        T_target, _ = kin.fk_and_jacobian(q_cmd)

        if args.go_home:
            q_home = np.array(DEFAULT_HOME_Q, dtype=np.float64)
            _enable_position_hold(motors, q_meas, zero_abs, dirs, args)
            mode = "POSITION"
            ok, msg = _soft_move_q(motors, q_meas, q_home, zero_abs, dirs, args)
            if ok:
                abs_after = _read_abs_all(motors, args.timeout)
                if abs_after is not None:
                    q_meas = _abs_to_q(abs_after, zero_abs, dirs)
                    q_prev_meas = q_meas.copy()
                q_cmd = q_home.copy()
                T_target, _ = kin.fk_and_jacobian(q_cmd)
                status_msg = "At workspace home pose (POSITION mode)."
            else:
                mode = "DAMPING"
                status_msg = msg
        else:
            _enter_damping(motors, args.stop_current)

        while True:
            abs_now = _read_abs_all(motors, args.timeout)
            if abs_now is not None:
                q_meas = _abs_to_q(abs_now, zero_abs, dirs)
                meas_jump = float(np.max(np.abs(q_meas - q_prev_meas)))
                if mode == "POSITION" and meas_jump > args.max_jump:
                    j_idx = int(np.argmax(np.abs(q_meas - q_prev_meas)))
                    _enter_damping(motors, args.stop_current)
                    mode = "DAMPING"
                    status_msg = f"SAFETY STOP: j{j_idx+1} jump {meas_jump:.3f} rad (> {args.max_jump:.3f})"
                q_prev_meas = q_meas.copy()

            T_cur, _ = kin.fk_and_jacobian(q_meas)
            p_cur = T_cur[:3, 3]
            p_tgt = T_target[:3, 3]
            pos_step = POS_STEPS[step_idx]
            rot_step = pos_step * 5.0  # e.g. 0.01 m <-> 0.05 rad (~2.9 deg)

            stdscr.erase()
            h, w = stdscr.getmaxyx()
            stdscr.addnstr(
                0, 0,
                f"Robodyno TCP Teleop | Mode: {mode} | Step: {pos_step*1000:.0f} mm / {math.degrees(rot_step):.1f} deg | max_jump={args.max_jump:.2f} rad",
                w - 1, curses.A_BOLD,
            )
            stdscr.addnstr(1, 0, "-" * min(92, w - 1), w - 1)
            stdscr.addnstr(3, 0, f"TCP actual : x={p_cur[0]:+.4f}  y={p_cur[1]:+.4f}  z={p_cur[2]:+.4f} m", w - 1)
            stdscr.addnstr(4, 0, f"TCP target : x={p_tgt[0]:+.4f}  y={p_tgt[1]:+.4f}  z={p_tgt[2]:+.4f} m", w - 1)
            stdscr.addnstr(6, 0, "q_meas (rad): [" + ", ".join(f"{v:+.3f}" for v in q_meas) + "]", w - 1)
            stdscr.addnstr(7, 0, "q_cmd  (rad): [" + ", ".join(f"{v:+.3f}" for v in q_cmd) + "]", w - 1)

            if gripper is not None:
                gp = gripper.get_abs_pos(timeout=0.05)
                if gp is not None and math.isfinite(gp):
                    gripper_pos = float(gp)
                g_line = (
                    f"Gripper ({hex(args.gripper_id)}): abs={gripper_pos:+7.2f}  cmd={gripper_cmd:+7.2f}  "
                    f"({'ON' if gripper_enabled else 'STOP'})"
                )
            else:
                g_line = f"Gripper ({hex(args.gripper_id)}): not connected"
            stdscr.addnstr(8, 0, g_line, w - 1)

            help_lines = [
                "Controls:",
                "  w/s : +X/-X    a/d : +Y/-Y    r/f : +Z/-Z",
                "  i/k (Up/Dn) : pitch +/-   j/l (Lt/Rt) : yaw +/-   u/o : roll +/-",
                "  z/c : gripper -/+ step    [/] : TCP step size   h : go home",
                "  e : enable   x : DAMPING/STOP   q : quit",
            ]
            for idx, text in enumerate(help_lines):
                if 10 + idx < h - 2:
                    stdscr.addnstr(10 + idx, 0, text, w - 1)

            stdscr.addnstr(h - 1, 0, f"Status: {status_msg}", w - 1, curses.A_BOLD)
            stdscr.refresh()

            ch = stdscr.getch()
            if ch == -1:
                continue
            if ch in (ord("q"), ord("Q")):
                break
            elif ch == ord("["):
                step_idx = max(0, step_idx - 1)
            elif ch == ord("]"):
                step_idx = min(len(POS_STEPS) - 1, step_idx + 1)
            elif ch == ord("x"):
                _enter_damping(motors, args.stop_current, gripper=gripper)
                gripper_enabled = False
                mode = "DAMPING"
                status_msg = f"Entered SAFETY HOLD/DAMPING (vel=0.0, current={args.stop_current:.1f} A)."
            elif ch == ord("e"):
                q_cmd = q_meas.copy()
                T_target, _ = kin.fk_and_jacobian(q_cmd)
                _enable_position_hold(motors, q_cmd, zero_abs, dirs, args)
                if gripper is not None:
                    gripper.set_current_limit(args.gripper_current)
                    gripper.position_filter_mode(args.gripper_bandwidth)
                    gripper_cmd = gripper_pos
                    gripper.set_abs_pos(gripper_cmd)
                    gripper.enable()
                    gripper_enabled = True
                mode = "POSITION"
                status_msg = "ENABLED (holding current TCP pose" + (" + gripper)." if gripper else ").")
            elif ch in (ord("z"), ord("c")):
                if gripper is None:
                    status_msg = f"Gripper {hex(args.gripper_id)} not connected."
                    continue
                if not gripper_enabled:
                    gripper.set_current_limit(args.gripper_current)
                    gripper.position_filter_mode(args.gripper_bandwidth)
                    gripper_cmd = gripper_pos
                    gripper.set_abs_pos(gripper_cmd)
                    gripper.enable()
                    gripper_enabled = True
                delta_g = -args.gripper_step if ch == ord("z") else args.gripper_step
                gripper_cmd += delta_g
                gripper.set_abs_pos(gripper_cmd)
                status_msg = f"Gripper ({hex(args.gripper_id)}) -> {gripper_cmd:+.2f} rad (delta={delta_g:+.1f})"
            elif ch == ord("h"):
                q_home = np.array(DEFAULT_HOME_Q, dtype=np.float64)
                _enable_position_hold(motors, q_meas, zero_abs, dirs, args)
                mode = "POSITION"
                status_msg = "Moving softly to workspace home pose..."
                stdscr.refresh()
                ok, msg = _soft_move_q(motors, q_meas, q_home, zero_abs, dirs, args)
                if ok:
                    q_cmd = q_home.copy()
                    T_target, _ = kin.fk_and_jacobian(q_cmd)
                    status_msg = "At workspace home pose."
                else:
                    mode = "DAMPING"
                    status_msg = msg
            elif ch in (ord("w"), ord("s"), ord("a"), ord("d"), ord("r"), ord("f"),
                        ord("i"), ord("k"), curses.KEY_UP, curses.KEY_DOWN,
                        ord("j"), ord("l"), curses.KEY_LEFT, curses.KEY_RIGHT,
                        ord("u"), ord("o")):
                if mode != "POSITION":
                    status_msg = "In DAMPING mode. Press 'e' first to teleop."
                    continue

                T_try = T_target.copy()
                if ch == ord("w"):
                    T_try[0, 3] += pos_step
                elif ch == ord("s"):
                    T_try[0, 3] -= pos_step
                elif ch == ord("a"):
                    T_try[1, 3] += pos_step
                elif ch == ord("d"):
                    T_try[1, 3] -= pos_step
                elif ch == ord("r"):
                    T_try[2, 3] += pos_step
                elif ch == ord("f"):
                    T_try[2, 3] -= pos_step
                elif ch in (ord("i"), curses.KEY_UP):
                    T_try[:3, :3] = _rot_axis_angle(np.array([0.0, 1.0, 0.0]), rot_step) @ T_try[:3, :3]
                elif ch in (ord("k"), curses.KEY_DOWN):
                    T_try[:3, :3] = _rot_axis_angle(np.array([0.0, 1.0, 0.0]), -rot_step) @ T_try[:3, :3]
                elif ch in (ord("j"), curses.KEY_LEFT):
                    T_try[:3, :3] = _rot_axis_angle(np.array([0.0, 0.0, 1.0]), rot_step) @ T_try[:3, :3]
                elif ch in (ord("l"), curses.KEY_RIGHT):
                    T_try[:3, :3] = _rot_axis_angle(np.array([0.0, 0.0, 1.0]), -rot_step) @ T_try[:3, :3]
                elif ch == ord("u"):
                    T_try[:3, :3] = _rot_axis_angle(np.array([1.0, 0.0, 0.0]), rot_step) @ T_try[:3, :3]
                elif ch == ord("o"):
                    T_try[:3, :3] = _rot_axis_angle(np.array([1.0, 0.0, 0.0]), -rot_step) @ T_try[:3, :3]

                q_sol, ok, pos_err, rot_err = kin.solve_ik_step(q_cmd, T_try)
                dq_cmd = np.abs(q_sol - q_cmd)
                dq_meas = np.abs(q_sol - q_meas)
                j_cmd = int(np.argmax(dq_cmd))
                j_meas = int(np.argmax(dq_meas))
                jump_cmd = float(dq_cmd[j_cmd])
                jump_meas = float(dq_meas[j_meas])
                if jump_cmd > args.max_jump:
                    _enter_damping(motors, args.stop_current)
                    mode = "DAMPING"
                    status_msg = (
                        f"SAFETY STOP: IK jump j{j_cmd+1}={jump_cmd:.3f} rad (> {args.max_jump:.3f})"
                    )
                    continue
                if jump_meas > args.max_jump * 1.5:
                    status_msg = (
                        f"Step rejected (tracking lag j{j_meas+1}={jump_meas:.3f} rad); wait for arm to catch up."
                    )
                    continue
                if not ok:
                    status_msg = f"IK rejected (pos_err={pos_err*1000:.1f} mm, rot_err={math.degrees(rot_err):.1f} deg)."
                    continue

                q_cmd = q_sol
                T_target = T_try
                abs_cmd = _q_to_abs(q_cmd, zero_abs, dirs)
                for i, m in enumerate(motors):
                    m.set_abs_pos(float(abs_cmd[i]))
                status_msg = f"OK (pos_err={pos_err*1000:.2f} mm, max_dq={jump_cmd:.4f} rad, lag={jump_meas:.3f})"
    except KeyboardInterrupt:
        _enter_damping(motors, args.stop_current, gripper=gripper)
    finally:
        _enter_damping(motors, args.stop_current, gripper=gripper)
        try:
            can.disconnect()
        except Exception:
            pass


def main() -> None:
    args = _parse_args()
    curses.wrapper(_run_tui, args)


if __name__ == "__main__":
    main()
