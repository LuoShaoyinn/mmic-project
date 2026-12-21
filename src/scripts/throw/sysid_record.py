#!/usr/bin/env python3
"""Record system-identification data for the Robodyno arm joints (and gripper).

Runs on the arm PC. For each selected joint it streams excitation trajectories in
POSITION mode (``set_abs_pos`` with velocity feed-forward) at a fixed rate while the
other joints hold still, and logs command vs. measured position / velocity / torque
with timestamps. Experiments per joint:

  steps  small position steps            -> step response, delay, overshoot
  chirp  sine sweep with bounded speed    -> frequency response
  fast   minimum-jerk moves, rising speed -> velocity/current saturation (throw regime)

``--gripper`` adds a step test on the gripper motor (0x1A) to measure how long it
takes to open/close after the command.

Joint angles use the same convention as calibrate_zero_tui.py / tcp_teleop_tui.py:
    q = dir * (abs_pos - zero_abs_pos)        abs_pos = zero_abs_pos + dir * q
Excitations are offsets around the pose the arm is in when the script starts
(put it in a clear pose first, e.g. with soft_load_zero.py).

Output: <out-dir>/<YYYYmmdd_HHMMSS>/meta.json plus one .npz per experiment
(j<k>_<kind>.npz, gripper_step.npz). Nothing is overwritten.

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
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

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
LIMIT_MARGIN = 0.05  # rad kept away from the URDF joint limits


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
    p.add_argument("--joints", type=_int_list, default=[1, 2, 3, 4, 5, 6], help="Joints to test, 1-based (default: 1,2,3,4,5,6)")
    p.add_argument("--experiments", default="steps,chirp,fast", help="Comma list of steps,chirp,fast (default: all)")
    p.add_argument("--fast-joints", type=_int_list, default=[2, 3, 4], help="Joints that also run the fast test (default: 2,3,4)")
    p.add_argument("--rate", type=float, default=200.0, help="Command/sample rate in Hz (default: 200)")
    p.add_argument("--mode", choices=("position", "filter"), default="position", help="Motor mode during the tests (default: position)")
    p.add_argument("--bandwidth", type=float, default=50.0, help="Filter bandwidth in Hz for --mode filter (default: 50)")
    p.add_argument("--step-amp", type=float, default=0.15, help="Step size in rad (default: 0.15)")
    p.add_argument("--step-hold", type=float, default=1.0, help="Seconds per step level (default: 1.0)")
    p.add_argument("--chirp-amp", type=float, default=0.15, help="Chirp amplitude in rad (default: 0.15)")
    p.add_argument("--chirp-f0", type=float, default=0.2, help="Chirp start frequency in Hz (default: 0.2)")
    p.add_argument("--chirp-f1", type=float, default=4.0, help="Chirp end frequency in Hz (default: 4.0)")
    p.add_argument("--chirp-duration", type=float, default=15.0, help="Chirp sweep duration in s (default: 15)")
    p.add_argument("--chirp-max-vel", type=float, default=2.5, help="Chirp peak speed cap in rad/s (default: 2.5)")
    p.add_argument("--fast-amp", type=float, default=0.6, help="Fast-move amplitude in rad, done to +amp and -amp (default: 0.6)")
    p.add_argument("--fast-speeds", type=_float_list, default=[1.5, 3.0, 5.0, 7.0], help="Peak speeds in rad/s (default: 1.5,3,5,7)")
    p.add_argument("--fast-pause", type=float, default=0.8, help="Pause between fast moves in s (default: 0.8)")
    p.add_argument("--current-limit", type=float, default=10.0, help="Joint current limit in A during tests (default: 10)")
    p.add_argument("--vel-limit", type=float, default=8.0, help="Joint velocity limit in rad/s during tests (default: 8)")
    p.add_argument("--timeout", type=float, default=0.02, help="Feedback read timeout in s (default: 0.02)")
    p.add_argument("--gripper", action="store_true", help="Also run the gripper step test")
    p.add_argument("--gripper-id", type=lambda x: int(x, 0), default=DEFAULT_GRIPPER_ID, help="Gripper CAN ID (default: 0x1a)")
    p.add_argument("--gripper-delta", type=float, default=30.0, help="Gripper step in motor rad, done +delta then back (default: 30)")
    p.add_argument("--gripper-current", type=float, default=2.0, help="Gripper current limit in A (default: 2.0)")
    p.add_argument("--gripper-hold", type=float, default=1.5, help="Seconds per gripper step level (default: 1.5)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Parent folder for run folders (default: <repo>/run-logs/sysid)")
    p.add_argument("--fake", action="store_true", help="Use simulated motors (no CAN) to test the script")
    args = p.parse_args(argv)
    args.experiments = [e.strip() for e in args.experiments.split(",") if e.strip()]
    bad = set(args.experiments) - {"steps", "chirp", "fast"}
    if bad:
        p.error(f"unknown experiments: {sorted(bad)}")
    for name in ("rate", "timeout", "current_limit", "vel_limit", "bandwidth", "chirp_duration"):
        if not getattr(args, name) > 0:
            p.error(f"--{name.replace('_', '-')} must be > 0")
    if any(j < 1 or j > 6 for j in args.joints + args.fast_joints):
        p.error("joint numbers must be 1..6")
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


# ------------------------------------------------------------------ excitations


@dataclass
class Excitation:
    """Joint-space offset trajectory sampled at the command rate."""

    kind: str
    offset: np.ndarray  # rad, relative to the start pose
    vel: np.ndarray  # rad/s
    params: dict = field(default_factory=dict)


def make_steps(amp: float, hold: float, rate: float) -> Excitation:
    levels = [0.0, amp, 0.0, -amp, 0.0, amp / 2, 0.0, -amp / 2, 0.0]
    n = max(1, int(round(hold * rate)))
    off = np.repeat(np.asarray(levels, dtype=np.float64), n)
    return Excitation("steps", off, np.zeros_like(off), {"amp": amp, "hold_s": hold, "levels": levels})


def make_chirp(amp: float, f0: float, f1: float, duration: float, max_vel: float, rate: float) -> Excitation:
    """Linear sine sweep f0->f1; amplitude capped so the peak speed stays <= max_vel."""
    t = np.arange(int(round(duration * rate)) + 1) / rate
    f = f0 + (f1 - f0) * t / duration
    phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t**2 / duration)
    a = np.minimum(amp, max_vel / (2 * np.pi * np.maximum(f, 1e-6)))
    ramp = min(1.0, duration / 4)
    env = np.ones_like(t)
    up = t < ramp
    down = t > duration - ramp
    env[up] = 0.5 * (1 - np.cos(np.pi * t[up] / ramp))
    env[down] = 0.5 * (1 - np.cos(np.pi * (duration - t[down]) / ramp))
    q = a * env * np.sin(phase)
    pad = np.zeros(int(round(0.5 * rate)))
    off = np.concatenate([pad, q, pad])
    vel = np.gradient(off, 1.0 / rate)
    return Excitation(
        "chirp", off, vel, {"amp": amp, "f0": f0, "f1": f1, "duration_s": duration, "max_vel": max_vel}
    )


def _minjerk(q_from: float, q_to: float, dur: float, rate: float) -> tuple[np.ndarray, np.ndarray]:
    n = max(2, int(math.ceil(dur * rate)))
    tau = np.arange(1, n + 1) / n
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / dur
    return q_from + (q_to - q_from) * s, (q_to - q_from) * ds


def make_fast(amp: float, speeds: Sequence[float], pause: float, rate: float) -> Excitation:
    """For each peak speed v: 0 -> +amp -> 0 -> -amp -> 0 (minimum-jerk, peak speed v)."""
    hold = np.zeros(max(1, int(round(pause * rate))))
    offs = [hold]
    vels = [hold]
    durations = []
    for v in speeds:
        dur = 1.875 * amp / v  # minimum-jerk peak speed = 1.875 * distance / duration
        durations.append(dur)
        for a, b in ((0.0, amp), (amp, 0.0), (0.0, -amp), (-amp, 0.0)):
            q, dq = _minjerk(a, b, dur, rate)
            offs += [q, np.full(hold.size, b)]
            vels += [dq, hold]
    return Excitation(
        "fast",
        np.concatenate(offs),
        np.concatenate(vels),
        {"amp": amp, "speeds": list(speeds), "move_durations_s": durations, "pause_s": pause},
    )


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

    @property
    def name(self) -> str:
        return f"j{self.index + 1}"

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


def record_trajectory(
    motor,
    q0: float,
    exc: Excitation,
    to_abs: Callable[[float], float],
    direction: int,
    zero: float,
    rate: float,
    timeout: float,
) -> dict[str, np.ndarray | float]:
    """Stream q0 + exc.offset to one motor and read its feedback every tick.

    Measured position comes from get_feedback() (incremental counts, one CAN round
    trip per tick); its offset to abs_pos is measured right before the run.
    """
    inc_offset_samples = []
    for _ in range(3):
        a = _read_abs(motor, max(timeout, 0.05))
        fb = motor.get_feedback(timeout=max(timeout, 0.05))
        if fb is not None:
            inc_offset_samples.append(a - fb[0])
    if not inc_offset_samples:
        raise RuntimeError("no feedback from motor before the experiment")
    inc_offset = float(np.median(inc_offset_samples))

    n = exc.offset.size
    out = {k: np.full(n, np.nan) for k in ("t_cmd", "t_meas", "q_cmd", "qd_cmd", "q_meas", "qd_meas", "tau_meas")}
    dt = 1.0 / rate
    late = 0
    t_start = time.perf_counter()
    for i in range(n):
        t_due = t_start + i * dt
        now = time.perf_counter()
        if now < t_due:
            time.sleep(t_due - now)
        elif now - t_due > dt:
            late += 1
        q_cmd = q0 + float(exc.offset[i])
        qd_cmd = float(exc.vel[i])
        out["t_cmd"][i] = time.perf_counter() - t_start
        motor.set_abs_pos(to_abs(q_cmd), direction * qd_cmd)
        fb = motor.get_feedback(timeout=timeout)
        out["t_meas"][i] = time.perf_counter() - t_start
        out["q_cmd"][i] = q_cmd
        out["qd_cmd"][i] = qd_cmd
        if fb is not None:
            out["q_meas"][i] = direction * (fb[0] + inc_offset - zero)
            out["qd_meas"][i] = direction * fb[1]
            out["tau_meas"][i] = direction * fb[2]
    # Consistency check of the incremental->absolute offset: the last feedback sample
    # versus a fresh abs_pos read (both while holding the final target).
    a_end = motor.get_abs_pos(timeout=max(timeout, 0.05))
    fb_end = motor.get_feedback(timeout=max(timeout, 0.05))
    if a_end is not None and fb_end is not None:
        out["inc_offset_drift"] = float((a_end - fb_end[0]) - inc_offset)
    else:
        out["inc_offset_drift"] = float("nan")
    out["inc_offset"] = inc_offset
    out["late_ticks"] = late
    return out


def summarize(data: dict, rate: float) -> dict:
    q_cmd, q_meas = data["q_cmd"], data["q_meas"]
    qd_cmd, qd_meas = data["qd_cmd"], data["qd_meas"]
    ok = np.isfinite(q_meas)
    err = (q_cmd - q_meas)[ok]
    summary = {
        "samples": int(q_cmd.size),
        "timeouts": int((~ok).sum()),
        "late_ticks": int(data["late_ticks"]),
        "median_dt_ms": float(np.median(np.diff(data["t_cmd"])) * 1e3) if q_cmd.size > 1 else None,
        "median_read_ms": float(np.nanmedian(data["t_meas"] - data["t_cmd"]) * 1e3),
        "rms_err_deg": float(np.degrees(np.sqrt(np.mean(err**2)))) if err.size else None,
        "max_err_deg": float(np.degrees(np.max(np.abs(err)))) if err.size else None,
        "max_abs_qd_meas": float(np.nanmax(np.abs(qd_meas))) if ok.any() else None,
        "max_abs_tau_meas": float(np.nanmax(np.abs(data["tau_meas"]))) if ok.any() else None,
        # Should be ~0; a large value means get_feedback() and get_abs_pos() disagree.
        "inc_offset_drift_deg": float(np.degrees(data["inc_offset_drift"])),
    }
    # Rough delay: lag (in ticks) that best aligns measured with commanded velocity.
    if ok.all() and np.std(qd_cmd) > 1e-6 and np.std(qd_meas) > 1e-6:
        a = (qd_cmd - qd_cmd.mean()) / qd_cmd.std()
        b = (qd_meas - qd_meas.mean()) / qd_meas.std()
        max_lag = min(int(0.2 * rate), a.size // 2)
        lags = range(0, max_lag + 1)
        corr = [float(np.dot(a[: a.size - k], b[k:]) / (a.size - k)) for k in lags]
        best = int(np.argmax(corr))
        summary["delay_ms_xcorr"] = best * 1e3 / rate
        summary["xcorr_peak"] = corr[best]
    return summary


def _freeze(joints: Sequence[Joint], gripper, timeout: float) -> None:
    """Hold every joint at its current position (limits stay at the test values)."""
    for j in joints:
        try:
            cur = j.motor.get_abs_pos(timeout=max(timeout, 0.05))
            if cur is not None and math.isfinite(cur):
                j.motor.set_abs_pos(float(cur))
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


def _save(run_dir: Path, name: str, data: dict, meta: dict) -> None:
    arrays = {k: v for k, v in data.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(run_dir / f"{name}.npz", meta_json=json.dumps(meta), **arrays)


def run(args: argparse.Namespace) -> int:
    limits = load_joint_limits(args.urdf)
    if args.fake:
        ids, zeros, dirs = list(DEFAULT_IDS), [0.0] * 6, [1, -1, 1, 1, -1, 1]
        if args.calibration.expanduser().exists():
            ids, zeros, dirs = load_calibration(args.calibration)
        can = FakeBus()
        motors = [FakeMotor(mid, abs0=z + 0.1 * d) for mid, z, d in zip(ids, zeros, dirs)]
        gripper = FakeMotor(args.gripper_id, abs0=5.0, reduction=1.0) if args.gripper else None
    else:
        ids, zeros, dirs = load_calibration(args.calibration)
        from robodyno.components.can_bus.motor import Motor
        from robodyno.interfaces import CanBus

        can = CanBus(args.channel) if args.channel is not None else CanBus()
        motors = [Motor(can, mid) for mid in ids]
        gripper = Motor(can, args.gripper_id) if args.gripper else None

    joints = [Joint(i, ids[i], motors[i], zeros[i], dirs[i], limits[i]) for i in range(len(ids))]
    run_dir = args.out_dir.expanduser() / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Run folder: {run_dir}")

    saved_limits: list[tuple[float | None, float | None]] = []
    summaries: dict[str, dict] = {}
    meta: dict = {
        "script": "sysid_record.py",
        "git_rev": _git_rev(),
        "started": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "fake": bool(args.fake),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "joint_ids": ids,
        "zero_abs_pos": zeros,
        "joint_dirs": dirs,
        "urdf_limits": limits,
        "convention": "q = dir * (abs_pos - zero_abs_pos); q_meas from get_feedback() + per-run offset",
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

        # Hold every joint where it is.
        for j, a in zip(joints, abs_start):
            m = j.motor
            try:
                saved_limits.append((float(m.get_current_limit(timeout=0.1)), float(m.get_vel_limit(timeout=0.1))))
            except Exception:
                saved_limits.append((None, None))
            m.set_current_limit(min(args.current_limit, getattr(m, "available_current", args.current_limit)))
            m.set_vel_limit(min(args.vel_limit, getattr(m, "available_velocity", args.vel_limit)))
            if args.mode == "filter":
                m.position_filter_mode(args.bandwidth)
            else:
                m.position_mode()
            m.set_abs_pos(a)
            m.enable()
        time.sleep(0.5)

        for k in args.joints:
            j = joints[k - 1]
            plan: list[Excitation] = []
            if "steps" in args.experiments:
                plan.append(make_steps(args.step_amp, args.step_hold, args.rate))
            if "chirp" in args.experiments:
                plan.append(make_chirp(args.chirp_amp, args.chirp_f0, args.chirp_f1, args.chirp_duration, args.chirp_max_vel, args.rate))
            if "fast" in args.experiments and k in args.fast_joints:
                plan.append(make_fast(args.fast_amp, args.fast_speeds, args.fast_pause, args.rate))
            q0 = q_start[k - 1]
            for exc in plan:
                name = f"{j.name}_{exc.kind}"
                lo, hi = j.limits
                q_min, q_max = q0 + exc.offset.min(), q0 + exc.offset.max()
                if q_min < lo + LIMIT_MARGIN or q_max > hi - LIMIT_MARGIN:
                    print(f"[skip] {name}: range [{math.degrees(q_min):+.1f}, {math.degrees(q_max):+.1f}] deg "
                          f"leaves the URDF limits; move the arm closer to the middle of {j.name}'s range.")
                    summaries[name] = {"skipped": "outside joint limits"}
                    continue
                secs = exc.offset.size / args.rate
                print(f"[run ] {name}: {secs:.1f} s, range [{math.degrees(q_min):+.1f}, {math.degrees(q_max):+.1f}] deg")
                data = record_trajectory(j.motor, q0, exc, j.q_to_abs, j.direction, j.zero, args.rate, args.timeout)
                s = summarize(data, args.rate)
                summaries[name] = s
                exp_meta = {"joint": j.name, "motor_id": hex(j.motor_id), "kind": exc.kind, "params": exc.params,
                            "q0": q0, "zero": j.zero, "dir": j.direction, "rate": args.rate,
                            "mode": args.mode, "inc_offset": data["inc_offset"],
                            "inc_offset_drift": data["inc_offset_drift"], "summary": s}
                _save(run_dir, name, data, exp_meta)
                print("        rms err {rms_err_deg:.2f} deg | max qd {max_abs_qd_meas:.2f} rad/s | "
                      "max tau {max_abs_tau_meas:.2f} Nm | delay~{d} ms | timeouts {timeouts} | late {late_ticks}".format(
                          d=s.get("delay_ms_xcorr", "?"), **{k2: (v if v is not None else float("nan")) for k2, v in s.items()}))
                time.sleep(0.3)

        if gripper is not None:
            g0 = _read_abs(gripper, max(args.timeout, 0.05))
            meta["gripper"] = {"id": hex(args.gripper_id), "abs_start": g0, **_motor_info(gripper, args.timeout)}
            gripper.set_current_limit(args.gripper_current)
            gripper.position_mode()
            gripper.set_abs_pos(g0)
            gripper.enable()
            n = int(round(args.gripper_hold * args.rate))
            levels = np.concatenate([np.zeros(n // 2), np.full(n, args.gripper_delta), np.zeros(n)])
            exc = Excitation("step", levels, np.zeros_like(levels), {"delta_motor_rad": args.gripper_delta})
            print(f"[run ] gripper_step: {levels.size / args.rate:.1f} s, +{args.gripper_delta} motor rad then back")
            data = record_trajectory(gripper, 0.0, exc, lambda q: g0 + q, 1, g0, args.rate, args.timeout)
            s = summarize(data, args.rate)
            summaries["gripper_step"] = s
            _save(run_dir, "gripper_step", data, {"kind": "gripper_step", "g0": g0, "summary": s, "rate": args.rate})
            gripper.disable()

        completed = True
        print("Done. The arm is holding its start pose; run save_unload.py to release it.")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted: every joint is frozen where it is (run save_unload.py to release).", file=sys.stderr)
        _freeze(joints, gripper, args.timeout)
        return 130
    except Exception as exc:
        print(f"\nError: {exc}\nEvery joint is frozen where it is (run save_unload.py to release).", file=sys.stderr)
        _freeze(joints, gripper, args.timeout)
        meta["error"] = repr(exc)
        return 1
    finally:
        meta["finished"] = datetime.now().isoformat(timespec="seconds")
        meta["completed"] = completed
        meta["summaries"] = summaries
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        if completed:
            # Back to the motors' own limits; the arm keeps holding the start pose.
            for j, (cur_lim, vel_lim) in zip(joints, saved_limits):
                try:
                    if cur_lim:
                        j.motor.set_current_limit(cur_lim)
                    if vel_lim:
                        j.motor.set_vel_limit(vel_lim)
                except Exception:
                    pass
        can.disconnect()


def main(argv: Sequence[str] | None = None) -> int:
    return run(_parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
