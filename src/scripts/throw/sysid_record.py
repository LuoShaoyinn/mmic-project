#!/usr/bin/env python3
"""Record system-identification data for the Robodyno arm joints (and gripper).

Runs on the arm PC. The end effector follows a smooth closed path (tcp_traj.py) and all
six joints move together in POSITION FILTER mode: the motor smooths the targets between
ticks. In plain position mode (--mode position) the stiff position loop (kp 100) follows
each 10 ms step and the arm shakes.
Every tick commands all joints, then reads all joints, and logs commanded vs. measured
position / velocity / torque with timestamps. Segments:

  approach   slow joint-space move from the start pose to the start of the path
  lap1..N    the same path at rising speed (--lap-scales times --max-joint-speed)
  return     slow move back to the start pose

No joint is ever commanded faster than --max-joint-speed, and the motors' own velocity
limit is set to --vel-limit. The trajectory is sampled by wall-clock time, so a slow CAN
bus gives fewer samples but never a faster motion.

``--gripper`` adds a step test on the gripper motor (0x1A) to measure how long it
takes to open/close after the command.

Joint angles use the same convention as calibrate_zero_tui.py / tcp_teleop_tui.py:
    q = dir * (abs_pos - zero_abs_pos)        abs_pos = zero_abs_pos + dir * q
Start from the upright URDF zero (soft_load_zero.py): the approach is a straight line in
joint space and has only been checked from there (sysid_preview.py).

Output: <out-dir>/<YYYYmmdd_HHMMSS>/meta.json plus one .npz per segment (approach.npz,
lap1.npz, ..., return.npz, gripper_step.npz). Nothing is overwritten.

At the end the arm holds the start pose (run save_unload.py to release). On Ctrl-C or
an error every joint freezes where it is, with the test limits still in place.
Use --fake to run against simulated motors (no CAN) for testing.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tcp_traj  # noqa: E402
from mmic_project.hardware import RobodynoArmConfig, RobodynoArmController  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_IDS = (0x10, 0x11, 0x12, 0x13, 0x14, 0x15)
DEFAULT_GRIPPER_ID = 0x1A
DEFAULT_CALIBRATION = Path.home() / "calibration.yaml"
DEFAULT_URDF = REPO_ROOT / "assets" / "robodyno_arm" / "robodyno_arm.urdf"
DEFAULT_OUT_DIR = REPO_ROOT / "run-logs" / "sysid"  # run-logs/ is git-ignored
# Same values as the URDF; used only if the URDF cannot be read.
FALLBACK_LIMITS = (
    (-3.14159, 3.14159),
    (-2.09439, 2.09439),
    (-2.74889, 2.74889),
    (-2.82743, 2.82743),
    (-6.28318, 6.28318),
    (-6.28318, 6.28318),
)


# --------------------------------------------------------------------------- args


def _int_list(text: str) -> list[int]:
    return [int(v, 0) for v in text.split(",") if v.strip()]


def _float_list(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--channel", default=None, help="SocketCAN channel (default: robodyno default)")
    p.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION, help="Calibration YAML (default: ~/calibration.yaml)")
    p.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="URDF for joint limits")
    p.add_argument("--max-joint-speed", type=float, default=1.0, help="Fastest commanded joint speed in rad/s (default: 1.0)")
    p.add_argument("--lap-scales", type=_float_list, default=[0.3, 0.6, 1.0],
                   help="One lap per value, at this fraction of --max-joint-speed (default: 0.3,0.6,1.0)")
    p.add_argument("--move-speed", type=float, default=0.5, help="Peak joint speed of approach/return in rad/s (default: 0.5)")
    p.add_argument("--rate", type=float, default=100.0, help="Command/sample rate in Hz, all joints per tick (default: 100)")
    p.add_argument("--mode", choices=("position", "filter"), default="filter", help="Motor mode during the tests (default: filter)")
    p.add_argument("--bandwidth", type=float, default=50.0, help="Filter bandwidth in Hz for --mode filter (default: 50)")
    p.add_argument("--current-limit", type=float, default=10.0, help="Joint current limit in A during tests (default: 10)")
    p.add_argument("--vel-limit", type=float, default=1.5, help="Joint velocity limit set in the motors, rad/s (default: 1.5)")
    p.add_argument("--timeout", type=float, default=0.02, help="Feedback read timeout in s (default: 0.02)")
    p.add_argument("--gripper", action="store_true", help="Also run the gripper step test")
    p.add_argument("--gripper-id", type=lambda x: int(x, 0), default=DEFAULT_GRIPPER_ID, help="Gripper CAN ID (default: 0x1a)")
    p.add_argument("--gripper-delta", type=float, default=30.0, help="Gripper step in motor rad, done +delta then back (default: 30)")
    p.add_argument("--gripper-current", type=float, default=2.0, help="Gripper current limit in A (default: 2.0)")
    p.add_argument("--gripper-hold", type=float, default=1.5, help="Seconds per gripper step level (default: 1.5)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Parent folder for run folders (default: <repo>/run-logs/sysid)")
    p.add_argument("--fake", action="store_true", help="Use simulated motors (no CAN) to test the script")
    args = p.parse_args(argv)
    for name in ("rate", "timeout", "current_limit", "vel_limit", "bandwidth", "max_joint_speed", "move_speed"):
        if not getattr(args, name) > 0:
            p.error(f"--{name.replace('_', '-')} must be > 0")
    if not args.lap_scales or any(not 0 < v <= 1 for v in args.lap_scales):
        p.error("--lap-scales must be in (0, 1]")
    if args.vel_limit <= max(args.max_joint_speed, args.move_speed):
        p.error("--vel-limit must be above --max-joint-speed and --move-speed, or the joints cannot keep up")
    return args


# ------------------------------------------------------------------ calibration


def load_calibration(path: Path) -> tuple[list[int], list[float], list[int]]:
    """Read joint_ids, zero_abs_pos and joint_dirs (same format as calibrate_zero_tui.py)."""
    joint_ids: list[int] = []
    zeros: list[float] = []
    dirs: list[int] = []
    section: str | None = None
    for raw in path.expanduser().read_text(encoding="utf-8").splitlines():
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
            zeros.append(float(val))
        elif section == "dirs":
            dirs.append(-1 if int(float(val)) < 0 else 1)
    if not joint_ids:
        joint_ids = list(DEFAULT_IDS)
    if len(zeros) != len(joint_ids):
        raise ValueError(f"{path}: {len(joint_ids)} joint_ids but {len(zeros)} zero_abs_pos")
    if len(dirs) != len(joint_ids):
        dirs = [1] * len(joint_ids)
    return joint_ids, zeros, dirs


def load_joint_limits(urdf: Path) -> list[tuple[float, float]]:
    """Revolute joint limits j1..j6 from the URDF (fallback: built-in copy)."""
    try:
        root = ET.parse(urdf).getroot()
        limits = {}
        for j in root.findall("joint"):
            lim = j.find("limit")
            if j.get("type") == "revolute" and lim is not None:
                limits[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
        return [limits[f"j{i}"] for i in range(1, 7)]
    except (OSError, ET.ParseError, KeyError, TypeError, ValueError):
        return list(FALLBACK_LIMITS)


# ------------------------------------------------------------------ fake motors


class FakeBus:
    def disconnect(self) -> None:
        pass


class FakeMotor:
    """Crude 1-DoF joint model for --fake: delayed PD tracking + viscous friction.

    Integrates on wall-clock time whenever it is read, so it behaves like a
    real motor that keeps moving between calls.
    """

    def __init__(self, id_: int, abs0: float = 0.3, reduction: float = 65.5) -> None:
        self.id = id_
        self.type = type("T", (), {"name": "FAKE"})()
        self.fw_ver = 2.1
        self.reduction = reduction
        self.available_velocity = 16.0
        self.available_current = 15.0
        self.torque_constant = 1.15
        self._q = abs0
        self._qd = 0.0
        self._inc_offset = -abs0 + 0.123  # incremental != absolute, like the real motor
        self._cmds: list[tuple[float, float, float]] = [(time.perf_counter(), abs0, 0.0)]
        self._t = time.perf_counter()
        self._enabled = False
        self._vel_lim = 8.0
        self._cur_lim = 10.0
        self._kp, self._kd, self._inertia, self._b, self._delay = 400.0, 25.0, 1.0, 2.0, 0.004

    def _advance(self) -> None:
        now = time.perf_counter()
        while self._t < now:
            h = min(0.0005, now - self._t)
            target_t = self._t - self._delay
            pos, vff = self._cmds[0][1], self._cmds[0][2]
            for tc, pc, vc in self._cmds:
                if tc <= target_t:
                    pos, vff = pc, vc
            if self._enabled:
                tau = self._kp * (pos - self._q) + self._kd * (vff - self._qd)
                tau = max(-self._cur_lim * self.torque_constant, min(self._cur_lim * self.torque_constant, tau))
                acc = (tau - self._b * self._qd) / self._inertia
            else:
                acc = -self._b * self._qd
            self._qd = max(-self._vel_lim, min(self._vel_lim, self._qd + acc * h))
            self._q += self._qd * h
            self._t += h
        cutoff = now - 0.05
        while len(self._cmds) > 1 and self._cmds[1][0] < cutoff:
            self._cmds.pop(0)

    def get_abs_pos(self, timeout=None):
        self._advance()
        return self._q

    def get_feedback(self, timeout=None):
        self._advance()
        tau = self._kp * (self._cmds[-1][1] - self._q) if self._enabled else 0.0
        return (self._q + self._inc_offset, self._qd, tau)

    def set_abs_pos(self, pos, vel_ff=0.0, torque_ff=0.0):
        self._advance()
        self._cmds.append((time.perf_counter(), float(pos), float(vel_ff)))

    def position_mode(self):
        pass

    def position_filter_mode(self, bandwidth):
        pass

    def velocity_mode(self):
        pass

    def set_vel(self, vel, torque_ff=0.0):
        pass

    def enable(self):
        self._advance()
        self._enabled = True

    def disable(self):
        self._advance()
        self._enabled = False

    def set_vel_limit(self, v):
        self._vel_lim = v

    def set_current_limit(self, c):
        self._cur_lim = c

    def get_vel_limit(self, timeout=None):
        return self._vel_lim

    def get_current_limit(self, timeout=None):
        return self._cur_lim

    def get_pid(self, timeout=None):
        return (self._kp, self._kd, 0.0)

    def get_temperature(self, timeout=None):
        return 30.0


# ------------------------------------------------------------------ recording


@dataclass
class Joint:
    index: int  # 0-based
    motor_id: int
    motor: object
    zero: float
    direction: int
    limits: tuple[float, float]
    label: str | None = None

    @property
    def name(self) -> str:
        return self.label or f"j{self.index + 1}"

    def q_to_abs(self, q: float) -> float:
        return self.zero + self.direction * q

    def abs_to_q(self, a: float) -> float:
        return self.direction * (a - self.zero)


def _read_abs(motor, timeout: float, tries: int = 3) -> float:
    for _ in range(tries):
        v = motor.get_abs_pos(timeout=timeout)
        if v is not None and math.isfinite(v):
            return float(v)
    raise RuntimeError(f"failed to read abs_pos from motor {hex(getattr(motor, 'id', 0))}")


def _motor_info(motor, timeout: float) -> dict:
    def safe(fn: Callable):
        try:
            return fn()
        except Exception as exc:  # keep recording even if one query is unsupported
            return f"error: {exc}"

    return {
        "type": getattr(getattr(motor, "type", None), "name", str(getattr(motor, "type", None))),
        "fw_ver": getattr(motor, "fw_ver", None),
        "reduction": getattr(motor, "reduction", None),
        "available_velocity": getattr(motor, "available_velocity", None),
        "available_current": getattr(motor, "available_current", None),
        "torque_constant": getattr(motor, "torque_constant", None),
        "pid": safe(lambda: motor.get_pid(timeout=0.1)),
        "vel_limit": safe(lambda: motor.get_vel_limit(timeout=0.1)),
        "current_limit": safe(lambda: motor.get_current_limit(timeout=0.1)),
        "temperature": safe(lambda: motor.get_temperature(timeout=0.1)),
    }


def record_segment(joints: Sequence[Joint], seg: tcp_traj.Segment, rate: float, timeout: float) -> dict:
    """Stream seg to the joints; every tick commands all of them, then reads all of them.

    Arrays are (ticks, joints). Measured position comes from get_feedback() (incremental
    counts, one CAN round trip per joint); its offset to abs_pos is measured right before.
    The target is looked up by wall-clock time: ticks the bus cannot keep up with are
    skipped and counted in late_ticks, they do not speed the motion up.
    """
    slow = max(timeout, 0.05)
    inc_offset = []
    for j in joints:
        samples = []
        for _ in range(3):
            a, fb = _read_abs(j.motor, slow), j.motor.get_feedback(timeout=slow)
            if fb is not None:
                samples.append(a - fb[0])
        if not samples:
            raise RuntimeError(f"no feedback from {j.name} before {seg.name}")
        inc_offset.append(float(np.median(samples)))

    rows: dict[str, list] = {k: [] for k in ("t_cmd", "t_meas", "q_cmd", "qd_cmd", "q_meas", "qd_meas", "tau_meas")}
    late = tick = 0
    t_start = time.perf_counter()
    while True:
        wait = t_start + tick / rate - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        t = time.perf_counter() - t_start
        q, qd = seg.at(t)
        for k, j in enumerate(joints):
            j.motor.set_abs_pos(j.q_to_abs(float(q[k])), j.direction * float(qd[k]))
        meas = np.full((4, len(joints)), np.nan)  # t, q, qd, tau
        for k, j in enumerate(joints):
            fb = j.motor.get_feedback(timeout=timeout)
            meas[0, k] = time.perf_counter() - t_start
            if fb is not None:
                meas[1:, k] = j.abs_to_q(fb[0] + inc_offset[k]), j.direction * fb[1], j.direction * fb[2]
        for key, val in zip(rows, (t, meas[0], q, qd, meas[1], meas[2], meas[3])):
            rows[key].append(val)
        if t >= seg.duration:  # this tick commanded the end point at zero speed
            break
        behind = int((time.perf_counter() - t_start) * rate) - tick
        late += max(0, behind - 1)
        tick += max(1, behind)

    out: dict = {k: np.array(v) for k, v in rows.items()}
    # Consistency check of the incremental->absolute offset, while holding the end point.
    drift = []
    for k, j in enumerate(joints):
        a, fb = j.motor.get_abs_pos(timeout=slow), j.motor.get_feedback(timeout=slow)
        drift.append(float(a - fb[0] - inc_offset[k]) if a is not None and fb is not None else float("nan"))
    out.update(inc_offset=inc_offset, inc_offset_drift=drift, late_ticks=late)
    return out


def summarize(data: dict, joints: Sequence[Joint]) -> dict:
    """Bus timing of the segment plus tracking error, peaks and lag per joint."""
    t = data["t_cmd"]
    out: dict = {
        "samples": int(t.size),
        "late_ticks": int(data["late_ticks"]),
        "median_dt_ms": float(np.median(np.diff(t)) * 1e3) if t.size > 1 else None,
        "median_read_all_ms": float(np.median(data["t_meas"][:, -1] - t) * 1e3),
        "joints": {},
    }
    for k, j in enumerate(joints):
        ok = np.isfinite(data["q_meas"][:, k])
        s: dict = {"timeouts": int((~ok).sum())}
        if ok.any():
            # Compare with the command at the moment the joint was read, not when it was sent.
            err = np.interp(data["t_meas"][ok, k], t, data["q_cmd"][:, k]) - data["q_meas"][ok, k]
            qd_cmd = np.interp(data["t_meas"][ok, k], t, data["qd_cmd"][:, k])
            s.update(
                rms_err_deg=float(np.degrees(np.sqrt(np.mean(err**2)))),
                max_err_deg=float(np.degrees(np.abs(err).max())),
                max_abs_qd_meas=float(np.abs(data["qd_meas"][ok, k]).max()),
                max_abs_tau_meas=float(np.abs(data["tau_meas"][ok, k]).max()),
                # Should be ~0; a large value means get_feedback() and get_abs_pos() disagree.
                inc_offset_drift_deg=float(np.degrees(data["inc_offset_drift"][k])),
            )
            # Lag that best explains the error: least-squares fit of err = lag * commanded speed.
            power = float(np.dot(qd_cmd, qd_cmd))
            s["lag_ms"] = float(np.dot(err, qd_cmd) / power * 1e3) if power > 1e-9 else None
        out["joints"][j.name] = s
    return out


def record_segment_controller(
    controller: RobodynoArmController,
    seg: tcp_traj.Segment,
    rate: float,
    timeout: float,
) -> dict:
    """Stream ``seg`` via ``RobodynoArmController`` using ``send_command(q, vel_ff=qd)``.

    Arrays are ``(ticks, dof)`` in URDF joint coordinates (calibration already applied
    by ``RobodynoArmController``). Preserves the exact ``.npz`` format of ``record_segment``.
    """
    slow = max(timeout, 0.05)
    dof = controller.dof
    inc_offset = []
    for m in controller._motors:
        samples = []
        for _ in range(3):
            a, fb = _read_abs(m, slow), m.get_feedback(timeout=slow)
            if fb is not None:
                samples.append(a - fb[0])
        if not samples:
            raise RuntimeError(f"no feedback from motor {hex(getattr(m, 'id', 0))} before {seg.name}")
        inc_offset.append(float(np.median(samples)))
    controller._abs_offset = np.array(inc_offset, dtype=np.float64)

    rows: dict[str, list] = {k: [] for k in ("t_cmd", "t_meas", "q_cmd", "qd_cmd", "q_meas", "qd_meas", "tau_meas")}
    late = tick = 0
    t_start = time.perf_counter()
    while True:
        wait = t_start + tick / rate - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        t = time.perf_counter() - t_start
        q, qd = seg.at(t)
        obs = controller.send_command(q, vel_ff=qd)
        t_obs = time.perf_counter() - t_start
        t_meas = np.full(dof, t_obs, dtype=np.float64)
        for key, val in zip(rows, (t, t_meas, q, qd, obs.joint_position, obs.joint_velocity, obs.joint_torque)):
            rows[key].append(val)
        if t >= seg.duration:
            break
        behind = int((time.perf_counter() - t_start) * rate) - tick
        late += max(0, behind - 1)
        tick += max(1, behind)

    out: dict = {k: np.array(v) for k, v in rows.items()}
    drift = []
    for k, m in enumerate(controller._motors):
        a, fb = m.get_abs_pos(timeout=slow), m.get_feedback(timeout=slow)
        drift.append(float(a - fb[0] - inc_offset[k]) if a is not None and fb is not None else float("nan"))
    out.update(inc_offset=inc_offset, inc_offset_drift=drift, late_ticks=late)
    return out


def _freeze(controller: RobodynoArmController, gripper, timeout: float) -> None:
    """Lock the arm into safe damping mode via RobodynoArmController and stop gripper."""
    try:
        controller.enter_damping()
    except Exception:
        pass
    if gripper is not None:
        try:
            gripper.velocity_mode()
            gripper.set_vel(0.0)
        except Exception:
            pass


def _git_rev() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2, check=True,
        ).stdout.strip()
    except Exception:
        return None


def _print_summary(s: dict) -> None:
    print(f"        {s['samples']} samples, dt {s['median_dt_ms']:.1f} ms, reading all joints {s['median_read_all_ms']:.1f} ms, "
          f"late {s['late_ticks']}")
    for name, j in s["joints"].items():
        if "rms_err_deg" in j:
            lag = f"{j['lag_ms']:.0f} ms" if j["lag_ms"] is not None else "-"
            print(f"        {name}: rms err {j['rms_err_deg']:.2f} deg | max qd {j['max_abs_qd_meas']:.2f} rad/s | "
                  f"max tau {j['max_abs_tau_meas']:.2f} Nm | lag {lag} | timeouts {j['timeouts']}")
        else:
            print(f"        {name}: no feedback ({j['timeouts']} timeouts)")


def _save(run_dir: Path, name: str, data: dict, meta: dict) -> None:
    arrays = {k: v for k, v in data.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(run_dir / f"{name}.npz", meta_json=json.dumps(meta), **arrays)


def run(args: argparse.Namespace) -> int:
    limits = load_joint_limits(args.urdf)
    if args.fake:
        ids, zeros, dirs = list(DEFAULT_IDS), [0.0] * 6, [1, -1, 1, 1, -1, 1]
        if args.calibration.expanduser().exists():
            ids, zeros, dirs = load_calibration(args.calibration)
        fake_bus = FakeBus()
        fake_motors = [FakeMotor(mid, abs0=z + 0.1 * d) for mid, z, d in zip(ids, zeros, dirs)]
        gripper = FakeMotor(args.gripper_id, abs0=5.0, reduction=1.0) if args.gripper else None

        def _transport_factory(_joint_ids, _channel):
            return fake_bus, fake_motors
    else:
        ids, zeros, dirs = load_calibration(args.calibration)
        _transport_factory = None
        gripper = None

    cfg = RobodynoArmConfig(
        joint_ids=tuple(ids),
        joint_limits=tuple(limits),
        initial_position=tuple(0.0 for _ in ids),
        can_channel=args.channel,
        control_mode="position_filter" if args.mode == "filter" else "position",
        action_mode="position",
        rate_hz=args.rate,
        continuous_feedback=not args.fake,
        filter_bandwidth_hz=args.bandwidth,
        velocity_limit=args.vel_limit,
        read_timeout_s=args.timeout,
        disable_on_close=False,
    )
    controller = RobodynoArmController(
        cfg,
        transport_factory=_transport_factory,
        calibration_path=args.calibration,
    )
    if args.fake:
        controller._zero_abs_pos = np.array(zeros, dtype=np.float64)
        controller._joint_dirs = np.array(dirs, dtype=np.float64)
    controller.open()
    if not args.fake and args.gripper:
        from robodyno.components.can_bus.motor import Motor

        gripper = Motor(controller._can_bus, args.gripper_id)

    motors = controller._motors
    joints = [Joint(i, ids[i], motors[i], zeros[i], dirs[i], limits[i]) for i in range(len(ids))]
    run_dir = args.out_dir.expanduser() / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Run folder: {run_dir}")

    saved_limits: list[tuple[float | None, float | None]] = []
    summaries: dict[str, dict] = {}
    meta: dict = {
        "script": "sysid_record.py",
        "controller": "RobodynoArmController",
        "git_rev": _git_rev(),
        "started": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "fake": bool(args.fake),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "joint_ids": ids,
        "zero_abs_pos": zeros,
        "joint_dirs": dirs,
        "urdf_limits": limits,
        "convention": "q = dir * (abs_pos - zero_abs_pos); via RobodynoArmController",
    }
    completed = False
    try:
        abs_start = [_read_abs(j.motor, max(args.timeout, 0.05)) for j in joints]
        q_start = [j.abs_to_q(a) for j, a in zip(joints, abs_start)]
        meta["abs_start"] = abs_start
        meta["q_start"] = q_start
        meta["motors"] = {hex(j.motor_id): _motor_info(j.motor, args.timeout) for j in joints}
        print("Start q (deg): " + ", ".join(f"{j.name}={math.degrees(q):+.1f}" for j, q in zip(joints, q_start)))
        for j, q in zip(joints, q_start):
            lo, hi = j.limits
            if not lo <= q <= hi:
                raise RuntimeError(
                    f"{j.name} start angle {math.degrees(q):+.1f} deg is outside its URDF limits "
                    f"[{math.degrees(lo):+.0f}, {math.degrees(hi):+.0f}] -> abs_pos or calibration looks wrong "
                    "(right after power-up abs_pos can be garbage for a few seconds)."
                )

        segments, _ = tcp_traj.build_all(np.array(q_start), args.max_joint_speed, args.lap_scales,
                                         args.move_speed, args.rate, urdf=args.urdf)
        meta["path"] = asdict(tcp_traj.PathSpec())
        for j in joints:
            lo, hi = j.limits
            q_min = min(s.q[:, j.index].min() for s in segments)
            q_max = max(s.q[:, j.index].max() for s in segments)
            if q_min < lo or q_max > hi:
                raise RuntimeError(f"{j.name} would leave its URDF limits: [{math.degrees(q_min):+.1f}, {math.degrees(q_max):+.1f}] deg")
        print(f"Plan: {len(segments)} segments, {sum(s.duration for s in segments):.0f} s, "
              f"no joint faster than {max(np.abs(s.qd).max() for s in segments):.2f} rad/s")

        # Save existing limits, apply test limits, hold start pose, and enable.
        cur_limits = []
        vel_limits = []
        for j in joints:
            m = j.motor
            try:
                saved_limits.append((float(m.get_current_limit(timeout=0.1)), float(m.get_vel_limit(timeout=0.1))))
            except Exception:
                saved_limits.append((None, None))
            cur_limits.append(min(args.current_limit, getattr(m, "available_current", args.current_limit)))
            vel_limits.append(min(args.vel_limit, getattr(m, "available_velocity", args.vel_limit)))
        controller.set_current_limit(cur_limits)
        controller.set_vel_limit(vel_limits)
        controller.send_command(np.array(q_start, dtype=np.float64))
        controller.enable()
        time.sleep(0.5)

        for seg in segments:
            print(f"[run ] {seg.name}: {seg.duration:.1f} s, peak {np.abs(seg.qd).max():.2f} rad/s")
            data = record_segment_controller(controller, seg, args.rate, args.timeout)
            s = summaries[seg.name] = summarize(data, joints)
            _save(run_dir, seg.name, data, {"kind": seg.name, "params": seg.params, "rate": args.rate, "mode": args.mode,
                                            "motor_ids": ids, "zeros": zeros, "dirs": dirs, "inc_offset": data["inc_offset"],
                                            "inc_offset_drift": data["inc_offset_drift"], "summary": s})
            _print_summary(s)

        if gripper is not None:
            g0 = _read_abs(gripper, max(args.timeout, 0.05))
            meta["gripper"] = {"id": hex(args.gripper_id), "abs_start": g0, **_motor_info(gripper, args.timeout)}
            gripper.set_current_limit(args.gripper_current)
            gripper.position_mode()
            gripper.set_abs_pos(g0)
            gripper.enable()
            n = int(round(args.gripper_hold * args.rate))
            level = np.concatenate([np.zeros(n // 2), np.full(n, args.gripper_delta), np.zeros(n)])[:, None]
            seg = tcp_traj.Segment("gripper_step", np.arange(level.size) / args.rate, level, np.zeros_like(level),
                                   {"delta_motor_rad": args.gripper_delta})
            print(f"[run ] gripper_step: {seg.duration:.1f} s, +{args.gripper_delta} motor rad then back")
            grip = [Joint(0, args.gripper_id, gripper, g0, 1, (-math.inf, math.inf), label="gripper")]
            data = record_segment(grip, seg, args.rate, args.timeout)
            s = summaries["gripper_step"] = summarize(data, grip)
            _save(run_dir, "gripper_step", data, {"kind": "gripper_step", "g0": g0, "summary": s, "rate": args.rate})
            _print_summary(s)
            gripper.disable()

        completed = True
        print("Done. The arm is holding its start pose; run save_unload.py to release it.")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted: locking joints into damping mode (run save_unload.py to release).", file=sys.stderr)
        _freeze(controller, gripper, args.timeout)
        return 130
    except Exception as exc:
        print(f"\nError: {exc}\nLocking joints into damping mode (run save_unload.py to release).", file=sys.stderr)
        _freeze(controller, gripper, args.timeout)
        meta["error"] = repr(exc)
        return 1
    finally:
        meta["finished"] = datetime.now().isoformat(timespec="seconds")
        meta["completed"] = completed
        meta["summaries"] = summaries
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        if completed:
            try:
                cur_restore = [c for c, _ in saved_limits]
                vel_restore = [v for _, v in saved_limits]
                if all(c is not None for c in cur_restore):
                    controller.set_current_limit(cur_restore)
                if all(v is not None for v in vel_restore):
                    controller.set_vel_limit(vel_restore)
            except Exception:
                pass
        controller.close()


def main(argv: Sequence[str] | None = None) -> int:
    return run(_parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
