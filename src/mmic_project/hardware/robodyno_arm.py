"""Pure-Python Robodyno arm hardware controller and RL environment wrapper.

Uses the ``robodyno`` CAN bus SDK directly (no ROS 2) and imports it lazily on
``open()`` so simulation, tests, and policy code can import this module without
hardware or the ``robodyno`` package installed.

Default joint IDs, limits, and initial pose follow the 6-DoF collaborative arm
configuration in ``CourseMaterial`` (``six_dof_collaborative_params.yaml``).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import struct
from threading import Event, RLock, Thread
import time
from typing import Callable, Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

logger = logging.getLogger(__name__)

DEFAULT_JOINT_NAMES: tuple[str, ...] = ("j1", "j2", "j3", "j4", "j5", "j6")
DEFAULT_JOINT_IDS: tuple[int, ...] = (0x10, 0x11, 0x12, 0x13, 0x14, 0x15)
DEFAULT_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-3.14159, 3.14159),
    (-2.09439, 2.09439),
    (-2.74889, 2.74889),
    (-2.82743, 2.82743),
    (-6.28318, 6.28318),
    (-6.28318, 6.28318),
)
DEFAULT_INITIAL_POSITION: tuple[float, ...] = (0.0, 0.0, 1.57, 0.0, 1.57, 0.0)
MAX_STABLE_ARM_RATE_HZ: float = 600.0
DEFAULT_ARM_FEEDBACK_RATE_HZ: float = 500.0
DEFAULT_GRIPPER_FEEDBACK_RATE_HZ: float = 50.0
CALIBRATION_PATH: Path = Path.home() / "calibration.yaml"

CONTROL_MODES = ("position", "position_filter", "position_track", "velocity", "torque")
ACTION_MODES = ("position", "delta_position", "velocity", "torque")


class RobodynoIOError(RuntimeError):
    """Connection, CAN bus I/O, or telemetry validation failed."""


class RobodynoActionError(RobodynoIOError):
    """Command validation or motor command delivery failed."""


class MotorHandle(Protocol):
    """Minimal motor interface expected from ``robodyno.components.can_bus.motor.Motor``."""

    def enable(self) -> None: ...
    def disable(self) -> None: ...
    def estop(self) -> None: ...
    def clear_errors(self) -> None: ...
    def position_mode(self) -> None: ...
    def position_filter_mode(self, bandwidth: float) -> None: ...
    def position_track_mode(self, vel: float, acc: float, dec: float) -> None: ...
    def velocity_mode(self) -> None: ...
    def torque_mode(self) -> None: ...
    def set_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None: ...
    def set_abs_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None: ...
    def set_vel(self, vel: float, torque_ff: float = 0.0) -> None: ...
    def set_torque(self, torque: float) -> None: ...
    def set_vel_limit(self, vel_lim: float) -> None: ...
    def set_current_limit(self, current_lim: float) -> None: ...
    def set_pid(self, pos_kp: float, vel_kp: float, vel_ki: float) -> None: ...
    def get_pid(self, timeout: float | None = None) -> tuple[float, float, float] | None: ...
    def get_abs_pos(self, timeout: float | None = None) -> float | None: ...
    def get_feedback(self, timeout: float | None = None) -> tuple[float, float, float] | None: ...
    def get_temperature(self, timeout: float | None = None) -> float | None: ...


class CanBusHandle(Protocol):
    """Minimal CAN bus interface expected from ``robodyno.interfaces.CanBus``."""

    def disconnect(self) -> None: ...


def _default_transport_factory(
    joint_ids: tuple[int, ...],
    can_channel: str | None,
) -> tuple[CanBusHandle, list[MotorHandle]]:
    try:
        from robodyno.components.can_bus.motor import Motor
        from robodyno.interfaces import CanBus
    except ImportError as exc:
        raise RobodynoIOError(
            "robodyno SDK is required to connect to physical hardware"
        ) from exc

    can_bus = CanBus(can_channel) if can_channel is not None else CanBus()
    try:
        motors = [Motor(can_bus, motor_id) for motor_id in joint_ids]
    except Exception:
        try:
            can_bus.disconnect()
        except Exception:
            pass
        raise
    return can_bus, motors


def _validate_positive_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0")


def _validate_non_negative_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0")


def _vector(value: ArrayLike, size: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (size,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 1D array with shape ({size},)")
    return arr.copy()


def _snapshot(value: ArrayLike) -> NDArray[np.float64]:
    arr = np.array(value, dtype=np.float64, copy=True)
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class RobodynoArmConfig:
    """Configuration for a pure-Python Robodyno arm controller and RL env."""

    joint_names: tuple[str, ...] = DEFAULT_JOINT_NAMES
    joint_ids: tuple[int, ...] = DEFAULT_JOINT_IDS
    joint_limits: tuple[tuple[float, float], ...] = DEFAULT_JOINT_LIMITS
    initial_position: tuple[float, ...] = DEFAULT_INITIAL_POSITION
    can_channel: str | None = None
    control_mode: str = "position_filter"
    action_mode: str = "position"
    rate_hz: float = 50.0
    feedback_rate_hz: float = DEFAULT_ARM_FEEDBACK_RATE_HZ
    continuous_feedback: bool = True
    missing_frame_threshold: int = 5
    damping_current_limit: float = 6.0
    filter_bandwidth_hz: float = 20.0
    track_vel_limit: float = 1.5
    track_acc_limit: float = 20.0
    track_dec_limit: float = 20.0
    velocity_limit: float = 1.5
    torque_limit: float = 10.0
    action_scale: float = 0.1
    read_timeout_s: float = 0.2
    read_temperature: bool = False
    read_only: bool = False
    clip_actions: bool = True
    disable_on_close: bool = False
    max_episode_steps: int = 200

    def __post_init__(self) -> None:
        n = len(self.joint_ids)
        if n == 0:
            raise ValueError("joint_ids must not be empty")
        if len(self.joint_names) != n:
            raise ValueError("joint_names length must match joint_ids")
        if len(self.joint_limits) != n:
            raise ValueError("joint_limits length must match joint_ids")
        if len(self.initial_position) != n:
            raise ValueError("initial_position length must match joint_ids")
        for idx, motor_id in enumerate(self.joint_ids):
            if isinstance(motor_id, bool) or not isinstance(motor_id, int) or motor_id < 0:
                raise ValueError(f"joint_ids[{idx}] must be a non-negative integer")
        for name, (low, high) in zip(self.joint_names, self.joint_limits):
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError(f"Invalid joint limits for {name}: {(low, high)}")
        for name, pos, (low, high) in zip(self.joint_names, self.initial_position, self.joint_limits):
            if not math.isfinite(pos) or not (low <= pos <= high):
                raise ValueError(f"initial_position for {name} ({pos}) is outside limits {(low, high)}")
        if self.control_mode not in CONTROL_MODES:
            raise ValueError(f"control_mode must be one of {CONTROL_MODES}")
        if self.action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}")
        if self.action_mode == "velocity" and self.control_mode != "velocity":
            raise ValueError("action_mode='velocity' requires control_mode='velocity'")
        if self.action_mode == "torque" and self.control_mode != "torque":
            raise ValueError("action_mode='torque' requires control_mode='torque'")
        if self.action_mode in ("position", "delta_position") and self.control_mode not in (
            "position",
            "position_filter",
            "position_track",
        ):
            raise ValueError(f"action_mode={self.action_mode!r} requires a position control_mode")

        _validate_positive_finite(self.rate_hz, "rate_hz")
        _validate_positive_finite(self.feedback_rate_hz, "feedback_rate_hz")
        if (
            isinstance(self.missing_frame_threshold, bool)
            or not isinstance(self.missing_frame_threshold, int)
            or self.missing_frame_threshold < 1
        ):
            raise ValueError("missing_frame_threshold must be an integer >= 1")
        _validate_positive_finite(self.damping_current_limit, "damping_current_limit")
        _validate_positive_finite(self.filter_bandwidth_hz, "filter_bandwidth_hz")
        _validate_positive_finite(self.track_vel_limit, "track_vel_limit")
        _validate_positive_finite(self.track_acc_limit, "track_acc_limit")
        _validate_positive_finite(self.track_dec_limit, "track_dec_limit")
        _validate_positive_finite(self.velocity_limit, "velocity_limit")
        _validate_positive_finite(self.torque_limit, "torque_limit")
        _validate_positive_finite(self.action_scale, "action_scale")
        _validate_positive_finite(self.read_timeout_s, "read_timeout_s")
        if isinstance(self.max_episode_steps, bool) or not isinstance(self.max_episode_steps, int) or self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be an integer >= 1")


@dataclass(frozen=True)
class RobodynoObservation:
    """Immutable snapshot of joint telemetry from the Robodyno CAN bus."""

    timestamp_s: float
    sequence: int
    joint_position: NDArray[np.float64]
    joint_velocity: NDArray[np.float64]
    joint_torque: NDArray[np.float64]
    motor_temperature: NDArray[np.float64] | None = None

    def as_vector(self) -> NDArray[np.float64]:
        """Return concatenated [position, velocity, torque] vector of shape (3 * dof,)."""
        return np.concatenate(
            [self.joint_position, self.joint_velocity, self.joint_torque]
        ).astype(np.float64, copy=False)


class RobodynoArmController:
    """Synchronous pure-Python CAN bus controller for a Robodyno robot arm."""

    def __init__(
        self,
        config: RobodynoArmConfig | None = None,
        *,
        transport_factory: Callable[
            [tuple[int, ...], str | None], tuple[CanBusHandle, list[MotorHandle]]
        ] | None = None,
        calibration_path: Path | str | None = None,
    ) -> None:
        self.config = config or RobodynoArmConfig()
        self._transport_factory = transport_factory or _default_transport_factory
        self._lock = RLock()
        self._can_bus: CanBusHandle | None = None
        self._motors: list[MotorHandle] = []
        self._enabled = False
        self._sequence = 0
        self._abs_offset = np.zeros(self.dof, dtype=np.float64)
        self._zero_abs_pos = np.zeros(self.dof, dtype=np.float64)
        self._joint_dirs = np.ones(self.dof, dtype=np.float64)
        self._id_to_index = {mid: idx for idx, mid in enumerate(self.config.joint_ids)}

        cal_path = Path(calibration_path) if calibration_path is not None else CALIBRATION_PATH
        if cal_path.expanduser().exists():
            self._load_calibration(cal_path)
        else:
            logger.warning(
                "Calibration file %s not found; using zero offsets and +1 directions",
                cal_path,
            )

        # Continuous background feedback & watchdog state
        self._fb_stop = Event()
        self._fb_thread: Thread | None = None
        self._fb_subscribed = False
        self._fb_cycle = 0
        self._fb_seen_cycle = [-1] * self.dof
        self._fb_missed = [0] * self.dof
        self._fb_latest_pos = np.zeros(self.dof, dtype=np.float64)
        self._fb_latest_vel = np.zeros(self.dof, dtype=np.float64)
        self._fb_latest_torque = np.zeros(self.dof, dtype=np.float64)
        self._fb_latest_time = 0.0
        self._fb_has_full_frame = False
        self._fb_lock = RLock()
        self._watchdog_tripped = False
        self._fault_reason: str | None = None

        limits = np.asarray(self.config.joint_limits, dtype=np.float64)
        self._q_min = _snapshot(limits[:, 0])
        self._q_max = _snapshot(limits[:, 1])

    @property
    def dof(self) -> int:
        return len(self.config.joint_ids)

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._can_bus is not None and len(self._motors) == self.dof

    @property
    def is_enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def watchdog_tripped(self) -> bool:
        with self._fb_lock:
            return self._watchdog_tripped

    @property
    def fault_reason(self) -> str | None:
        with self._fb_lock:
            return self._fault_reason

    @property
    def joint_limits(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self._q_min, self._q_max

    def __enter__(self) -> RobodynoArmController:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> RobodynoArmController:
        """Connect to CAN bus, initialize motor handles, and configure control mode."""
        with self._lock:
            if self.is_open:
                return self
            try:
                can_bus, motors = self._transport_factory(
                    self.config.joint_ids, self.config.can_channel
                )
            except RobodynoIOError:
                raise
            except Exception as exc:
                raise RobodynoIOError(f"Failed to open Robodyno CAN transport: {exc}") from exc

            if len(motors) != self.dof:
                try:
                    can_bus.disconnect()
                except Exception:
                    pass
                raise RobodynoIOError(
                    f"Expected {self.dof} motors, got {len(motors)}"
                )

            self._can_bus = can_bus
            self._motors = list(motors)
            self._sequence = 0
            self._reset_feedback_state()
            try:
                if not self.config.read_only:
                    self._configure_control_mode()
                self._anchor_abs_offset()
                if self.config.continuous_feedback:
                    self._start_feedback_thread()
            except Exception as exc:
                self.close()
                raise RobodynoIOError(f"Failed to configure motor mode: {exc}") from exc
            return self

    def _reset_feedback_state(self) -> None:
        with self._fb_lock:
            self._fb_cycle = 0
            self._fb_seen_cycle = [-1] * self.dof
            self._fb_missed = [0] * self.dof
            self._fb_latest_pos.fill(0.0)
            self._fb_latest_vel.fill(0.0)
            self._fb_latest_torque.fill(0.0)
            self._fb_latest_time = 0.0
            self._fb_has_full_frame = False
            self._watchdog_tripped = False
            self._fault_reason = None

    def _load_calibration(self, path: Path) -> None:
        """Load zero_abs_pos and joint_dirs from a calibration YAML file."""
        cal_path = path.expanduser()
        if not cal_path.exists():
            raise FileNotFoundError(f"Calibration file not found: {cal_path}")

        joint_ids: list[int] = []
        zero_abs: list[float] = []
        joint_dirs: list[int] = []
        section: str | None = None
        for raw in cal_path.read_text(encoding="utf-8").splitlines():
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
            val_str = line[1:].strip()
            if section == "ids":
                joint_ids.append(int(val_str, 0))
            elif section == "zero":
                zero_abs.append(float(val_str))
            elif section == "dirs":
                joint_dirs.append(-1 if int(float(val_str)) < 0 else 1)

        if len(zero_abs) != self.dof:
            raise ValueError(
                f"Calibration zero_abs_pos length ({len(zero_abs)}) does not match dof ({self.dof}) in {cal_path}"
            )
        if joint_ids and tuple(joint_ids) != self.config.joint_ids:
            raise ValueError(
                f"Calibration joint_ids ({joint_ids}) do not match config ({list(self.config.joint_ids)})"
            )
        if len(joint_dirs) != self.dof:
            joint_dirs = [1] * self.dof

        self._zero_abs_pos = np.array(zero_abs, dtype=np.float64)
        self._joint_dirs = np.array(joint_dirs, dtype=np.float64)

    def _raw_rel_to_q(self, rel_pos: NDArray[np.float64]) -> NDArray[np.float64]:
        abs_pos = rel_pos + self._abs_offset
        return self._joint_dirs * (abs_pos - self._zero_abs_pos)

    def _q_to_raw_rel(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        abs_cmd = self._zero_abs_pos + self._joint_dirs * q
        return abs_cmd - self._abs_offset

    def _anchor_abs_offset(self) -> None:
        """Read abs_pos (0x16) and pos (0x0A) once at open to anchor abs_offset."""
        self._abs_offset = np.zeros(self.dof, dtype=np.float64)
        for idx, motor in enumerate(self._motors):
            get_abs = getattr(motor, "get_abs_pos", None)
            if not callable(get_abs):
                continue
            try:
                abs_pos = get_abs(timeout=self.config.read_timeout_s)
                fb = motor.get_feedback(timeout=self.config.read_timeout_s)
            except Exception:
                continue
            if (
                abs_pos is not None
                and fb is not None
                and math.isfinite(abs_pos)
                and len(fb) == 3
                and math.isfinite(fb[0])
            ):
                self._abs_offset[idx] = float(abs_pos) - float(fb[0])

    def _can_use_pipelined_rtr(self) -> bool:
        return (
            self._can_bus is not None
            and callable(getattr(self._can_bus, "subscribe", None))
            and callable(getattr(self._can_bus, "unsubscribe", None))
            and callable(getattr(self._can_bus, "_send_remote", None))
        )

    def _on_feedback_frame(self, data: bytes, timestamp: float, device_id: int, cmd_id: int) -> None:
        del timestamp, cmd_id
        idx = self._id_to_index.get(device_id)
        if idx is None or len(data) < 8:
            return
        try:
            pos_raw, vel_raw, torque_raw = struct.unpack("<fee", data[:8])
        except struct.error:
            return
        motor = self._motors[idx] if idx < len(self._motors) else None
        rot_factor = float(getattr(motor, "_rot_factor", 1.0)) if motor is not None else 1.0
        torque_factor = float(getattr(motor, "_torque_factor", 1.0)) if motor is not None else 1.0
        pos = pos_raw / rot_factor
        vel = vel_raw / rot_factor
        torque = torque_raw * torque_factor
        if not (math.isfinite(pos) and math.isfinite(vel) and math.isfinite(torque)):
            return
        with self._fb_lock:
            self._fb_latest_pos[idx] = pos
            self._fb_latest_vel[idx] = vel
            self._fb_latest_torque[idx] = torque
            self._fb_seen_cycle[idx] = self._fb_cycle
            self._fb_missed[idx] = 0
            self._fb_latest_time = time.monotonic()

    def _start_feedback_thread(self) -> None:
        self._stop_feedback_thread()
        self._fb_stop.clear()
        if self._can_use_pipelined_rtr():
            self._can_bus.subscribe(self._on_feedback_frame, device_id=-1, cmd_id=0x0A)
            self._fb_subscribed = True
        self._fb_thread = Thread(
            target=self._feedback_loop,
            name="robodyno-feedback-watchdog",
            daemon=True,
        )
        self._fb_thread.start()

    def _stop_feedback_thread(self) -> None:
        self._fb_stop.set()
        if self._fb_thread is not None:
            self._fb_thread.join(timeout=1.0)
            self._fb_thread = None
        if self._fb_subscribed and self._can_bus is not None:
            try:
                self._can_bus.unsubscribe(self._on_feedback_frame, device_id=-1, cmd_id=0x0A)
            except Exception:
                pass
        self._fb_subscribed = False

    def _feedback_loop(self) -> None:
        rate_hz = self.config.feedback_rate_hz or self.config.rate_hz
        period_s = 1.0 / rate_hz
        pipelined = self._fb_subscribed

        while not self._fb_stop.is_set():
            t0 = time.monotonic()
            with self._fb_lock:
                self._fb_cycle += 1
                cycle = self._fb_cycle

            if pipelined:
                can_bus = self._can_bus
                if can_bus is None:
                    break
                for mid in self.config.joint_ids:
                    try:
                        can_bus._send_remote(mid, 0x0A)
                    except Exception as exc:
                        logger.warning("Failed sending RTR feedback request to %s: %s", hex(mid), exc)
                # Wait up to period_s for replies from all motors
                self._fb_stop.wait(timeout=period_s)
                if self._fb_stop.is_set():
                    break
            else:
                motors = list(self._motors)
                for idx, motor in enumerate(motors):
                    if self._fb_stop.is_set():
                        return
                    try:
                        fb = motor.get_feedback(timeout=self.config.read_timeout_s)
                    except Exception:
                        fb = None
                    if fb is not None and len(fb) == 3 and np.isfinite(fb).all():
                        with self._fb_lock:
                            self._fb_latest_pos[idx] = float(fb[0])
                            self._fb_latest_vel[idx] = float(fb[1])
                            self._fb_latest_torque[idx] = float(fb[2])
                            self._fb_seen_cycle[idx] = cycle
                            self._fb_missed[idx] = 0
                            self._fb_latest_time = time.monotonic()

            trip_reason: str | None = None
            with self._fb_lock:
                all_seen = True
                for idx in range(self.dof):
                    if self._fb_seen_cycle[idx] < cycle:
                        self._fb_missed[idx] += 1
                        all_seen = False
                        if (
                            not self._watchdog_tripped
                            and self._fb_missed[idx] >= self.config.missing_frame_threshold
                        ):
                            trip_reason = (
                                f"Watchdog: joint {self.config.joint_names[idx]} "
                                f"(id={hex(self.config.joint_ids[idx])}) missed "
                                f"{self._fb_missed[idx]} consecutive feedback frames "
                                f"(threshold={self.config.missing_frame_threshold})"
                            )
                if all_seen:
                    self._fb_has_full_frame = True
                if trip_reason is not None:
                    self._watchdog_tripped = True
                    self._fault_reason = trip_reason

            if trip_reason is not None:
                logger.error("%s — locking all servos into damping mode!", trip_reason)
                self._enter_damping_all()
                break

            if not pipelined:
                elapsed = time.monotonic() - t0
                remaining = period_s - elapsed
                if remaining > 0:
                    self._fb_stop.wait(timeout=remaining)

    def _enter_damping_all(self) -> None:
        """Immediately lock every motor into zero-velocity damping mode."""
        motors = list(self._motors)
        for motor in motors:
            try:
                motor.velocity_mode()
            except Exception as exc:
                logger.error("Failed setting velocity_mode for damping: %s", exc)
            set_ilim = getattr(motor, "set_current_limit", None)
            if callable(set_ilim):
                try:
                    set_ilim(self.config.damping_current_limit)
                except Exception as exc:
                    logger.error("Failed setting damping current limit: %s", exc)
            try:
                motor.set_vel(0.0)
            except Exception as exc:
                logger.error("Failed setting vel=0.0 for damping: %s", exc)
        with self._lock:
            self._enabled = False

    def enter_damping(self) -> None:
        """Explicitly lock all servos into zero-velocity damping mode and stop."""
        with self._lock:
            self._require_open()
            self._enter_damping_all()

    def clear_fault(self) -> None:
        """Reset watchdog fault state and restart continuous feedback if configured."""
        with self._lock:
            self._require_open()
            self._reset_feedback_state()
            if self.config.continuous_feedback:
                self._start_feedback_thread()

    def _configure_control_mode(self) -> None:
        mode = self.config.control_mode
        for motor in self._motors:
            if mode == "position":
                motor.position_mode()
            elif mode == "position_filter":
                motor.position_filter_mode(self.config.filter_bandwidth_hz)
            elif mode == "position_track":
                motor.position_track_mode(
                    self.config.track_vel_limit,
                    self.config.track_acc_limit,
                    self.config.track_dec_limit,
                )
            elif mode == "velocity":
                motor.velocity_mode()
            elif mode == "torque":
                motor.torque_mode()

    def _require_open(self) -> None:
        if not self.is_open:
            raise RobodynoIOError("Controller is not open; call open() first")

    def _require_healthy(self) -> None:
        with self._fb_lock:
            if self._watchdog_tripped:
                raise RobodynoIOError(self._fault_reason or "Watchdog fault active")

    def _expand_per_joint(self, value: float | ArrayLike, name: str) -> NDArray[np.float64]:
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            val = float(arr)
            _validate_positive_finite(val, name)
            return np.full(self.dof, val, dtype=np.float64)
        vec = _vector(arr, self.dof, name)
        for v in vec:
            _validate_positive_finite(float(v), name)
        return vec

    def set_vel_limit(self, vel_limit: float | ArrayLike) -> None:
        """Set hardware velocity limit (rad/s) for all joints (scalar or per-joint)."""
        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot set_vel_limit when read_only=True")
            limits = self._expand_per_joint(vel_limit, "vel_limit")
            for motor, val in zip(self._motors, limits):
                motor.set_vel_limit(float(val))

    def set_current_limit(self, current_limit: float | ArrayLike) -> None:
        """Set hardware current limit (A) for all joints (scalar or per-joint)."""
        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot set_current_limit when read_only=True")
            limits = self._expand_per_joint(current_limit, "current_limit")
            for motor, val in zip(self._motors, limits):
                motor.set_current_limit(float(val))

    def set_torque_limit(self, torque_limit: float | ArrayLike) -> None:
        """Set hardware torque limit (Nm) via current limit using each motor's torque_constant."""
        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot set_torque_limit when read_only=True")
            limits = self._expand_per_joint(torque_limit, "torque_limit")
            for motor, tau_nm in zip(self._motors, limits):
                kt = float(getattr(motor, "torque_constant", 1.0))
                if not math.isfinite(kt) or kt <= 0:
                    raise RobodynoActionError(f"Invalid torque_constant {kt!r} on motor")
                motor.set_current_limit(float(tau_nm) / kt)

    def set_kp_kd(
        self,
        kp: float | ArrayLike,
        kd: float | ArrayLike,
        *,
        ki: float | ArrayLike | None = None,
    ) -> None:
        """Set motor inner-loop PID gains via SET_PID(pos_kp=kp, vel_kp=kd, vel_ki=ki).

        Note: Robodyno firmware exposes cascaded ``(pos_kp, vel_kp, vel_ki)`` rather than
        a separate ``pos_kd``; ``vel_kp`` acts as the damping gain (``kd``). If ``ki`` is
        omitted, each motor's existing ``vel_ki`` is preserved via ``get_pid()`` (else 0.0).
        """
        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot set_kp_kd when read_only=True")
            kp_vec = self._expand_per_joint(kp, "kp")
            kd_vec = self._expand_per_joint(kd, "kd")
            if ki is None:
                ki_vec = np.zeros(self.dof, dtype=np.float64)
                for idx, motor in enumerate(self._motors):
                    get_pid = getattr(motor, "get_pid", None)
                    if callable(get_pid):
                        try:
                            cur = get_pid(timeout=self.config.read_timeout_s)
                        except Exception:
                            cur = None
                        if cur is not None and len(cur) == 3 and math.isfinite(cur[2]):
                            ki_vec[idx] = float(cur[2])
            else:
                ki_arr = np.asarray(ki, dtype=np.float64)
                if ki_arr.ndim == 0:
                    _validate_non_negative_finite(float(ki_arr), "ki")
                    ki_vec = np.full(self.dof, float(ki_arr), dtype=np.float64)
                else:
                    ki_vec = _vector(ki_arr, self.dof, "ki")
                    for v in ki_vec:
                        _validate_non_negative_finite(float(v), "ki")

            for motor, p_gain, d_gain, i_gain in zip(self._motors, kp_vec, kd_vec, ki_vec):
                motor.set_pid(float(p_gain), float(d_gain), float(i_gain))

    def enable(self) -> None:
        """Enable all joint motors."""
        with self._lock:
            self._require_open()
            self._require_healthy()
            if self.config.read_only:
                raise RobodynoActionError("Cannot enable motors when read_only=True")
            for motor in self._motors:
                motor.enable()
            self._enabled = True

    def disable(self) -> None:
        """Disable all joint motors (drops holding torque)."""
        with self._lock:
            self._require_open()
            for motor in self._motors:
                motor.disable()
            self._enabled = False

    def estop(self) -> None:
        """Trigger emergency stop on all joint motors."""
        with self._lock:
            if not self.is_open:
                return
            for motor in self._motors:
                try:
                    motor.estop()
                except Exception as exc:
                    logger.error("Failed to send estop to motor: %s", exc)
            self._enabled = False

    def clear_errors(self) -> None:
        """Clear latched errors on all joint motors."""
        with self._lock:
            self._require_open()
            for motor in self._motors:
                motor.clear_errors()

    def read_observation(self) -> RobodynoObservation:
        """Return latest joint telemetry from continuous background acquisition (or poll if disabled)."""
        with self._lock:
            self._require_open()
            self._require_healthy()
            if self.config.continuous_feedback and self._fb_thread is not None:
                # Wait briefly for the first full frame right after open()
                deadline = time.monotonic() + max(self.config.read_timeout_s, 0.05)
                while time.monotonic() < deadline:
                    with self._fb_lock:
                        if self._watchdog_tripped:
                            raise RobodynoIOError(self._fault_reason or "Watchdog fault active")
                        if self._fb_has_full_frame:
                            break
                    time.sleep(0.002)

                with self._fb_lock:
                    if self._watchdog_tripped:
                        raise RobodynoIOError(self._fault_reason or "Watchdog fault active")
                    if not self._fb_has_full_frame:
                        missing = [
                            self.config.joint_names[i]
                            for i in range(self.dof)
                            if self._fb_seen_cycle[i] < 0
                        ]
                        raise RobodynoIOError(
                            f"Timed out waiting for initial feedback from joints: {missing}"
                        )
                    positions = self._raw_rel_to_q(self._fb_latest_pos)
                    velocities = self._joint_dirs * self._fb_latest_vel
                    torques = self._joint_dirs * self._fb_latest_torque
                    ts = self._fb_latest_time or time.monotonic()

                temps: NDArray[np.float64] | None = None
                if self.config.read_temperature:
                    temps = np.empty(self.dof, dtype=np.float64)
                    for idx, motor in enumerate(self._motors):
                        temp = motor.get_temperature(timeout=self.config.read_timeout_s)
                        temps[idx] = float(temp) if temp is not None and math.isfinite(temp) else math.nan

                self._sequence += 1
                return RobodynoObservation(
                    timestamp_s=ts,
                    sequence=self._sequence,
                    joint_position=_snapshot(positions),
                    joint_velocity=_snapshot(velocities),
                    joint_torque=_snapshot(torques),
                    motor_temperature=_snapshot(temps) if temps is not None else None,
                )

            positions = np.empty(self.dof, dtype=np.float64)
            velocities = np.empty(self.dof, dtype=np.float64)
            torques = np.empty(self.dof, dtype=np.float64)
            temps = (
                np.empty(self.dof, dtype=np.float64) if self.config.read_temperature else None
            )

            for idx, motor in enumerate(self._motors):
                feedback = motor.get_feedback(timeout=self.config.read_timeout_s)
                if feedback is None:
                    raise RobodynoIOError(
                        f"Timed out reading feedback from joint {self.config.joint_names[idx]} "
                        f"(id={hex(self.config.joint_ids[idx])})"
                    )
                if len(feedback) != 3 or not np.isfinite(feedback).all():
                    raise RobodynoIOError(
                        f"Invalid feedback from joint {self.config.joint_names[idx]}: {feedback!r}"
                    )
                positions[idx], velocities[idx], torques[idx] = feedback
                positions[idx] = float(
                    self._joint_dirs[idx]
                    * ((positions[idx] + self._abs_offset[idx]) - self._zero_abs_pos[idx])
                )
                velocities[idx] *= float(self._joint_dirs[idx])
                torques[idx] *= float(self._joint_dirs[idx])

                if temps is not None:
                    temp = motor.get_temperature(timeout=self.config.read_timeout_s)
                    temps[idx] = float(temp) if temp is not None and math.isfinite(temp) else math.nan

            self._sequence += 1
            return RobodynoObservation(
                timestamp_s=time.monotonic(),
                sequence=self._sequence,
                joint_position=_snapshot(positions),
                joint_velocity=_snapshot(velocities),
                joint_torque=_snapshot(torques),
                motor_temperature=_snapshot(temps) if temps is not None else None,
            )

    def _bound_command(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        mode = self.config.control_mode
        if mode in ("position", "position_filter", "position_track"):
            low, high = self._q_min, self._q_max
        elif mode == "velocity":
            lim = self.config.velocity_limit
            low, high = -lim, lim
        else:
            lim = self.config.torque_limit
            low, high = -lim, lim

        if self.config.clip_actions:
            return np.clip(values, low, high)
        if np.any(values < low) or np.any(values > high):
            raise RobodynoActionError(
                f"Command {values.tolist()} exceeds {mode} limits [{low}, {high}]"
            )
        return values

    def send_command(
        self,
        command: ArrayLike,
        *,
        vel_ff: ArrayLike | None = None,
    ) -> RobodynoObservation:
        """Validate/clip a joint command, write it to the motors, and return an observation."""
        with self._lock:
            self._require_open()
            self._require_healthy()
            if self.config.read_only:
                raise RobodynoActionError("Cannot send commands when read_only=True")
            raw = _vector(command, self.dof, "command")
            bounded = self._bound_command(raw)
            vel_ff_vec = _vector(vel_ff, self.dof, "vel_ff") if vel_ff is not None else None
            mode = self.config.control_mode
            try:
                for idx, (motor, val) in enumerate(zip(self._motors, bounded)):
                    scalar = float(val)
                    if mode in ("position", "position_filter", "position_track"):
                        abs_cmd = float(self._zero_abs_pos[idx]) + float(self._joint_dirs[idx]) * scalar
                        vff = float(self._joint_dirs[idx]) * float(vel_ff_vec[idx]) if vel_ff_vec is not None else 0.0
                        set_abs = getattr(motor, "set_abs_pos", None)
                        if callable(set_abs):
                            set_abs(abs_cmd, vff)
                        else:
                            motor.set_pos(abs_cmd - float(self._abs_offset[idx]), vff)
                    elif mode == "velocity":
                        motor.set_vel(float(self._joint_dirs[idx]) * scalar)
                    else:
                        motor.set_torque(float(self._joint_dirs[idx]) * scalar)
            except Exception as exc:
                raise RobodynoActionError(f"Failed sending command to motors: {exc}") from exc

            return self.read_observation()

    def move_to(
        self,
        target: ArrayLike,
        duration_s: float = 2.0,
        steps: int | None = None,
    ) -> RobodynoObservation:
        """Smoothly interpolate from current joint positions to ``target``."""
        _validate_non_negative_finite(duration_s, "duration_s")
        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot move_to when read_only=True")
            if self.config.control_mode not in ("position", "position_filter", "position_track"):
                raise RobodynoActionError(
                    f"move_to requires a position control_mode, got {self.config.control_mode!r}"
                )

            goal = self._bound_command(_vector(target, self.dof, "target"))
            obs = self.read_observation()
            if duration_s == 0:
                return self.send_command(goal)

            n_steps = steps if steps is not None else max(1, int(round(duration_s * self.config.rate_hz)))
            if n_steps < 1:
                raise ValueError("steps must be >= 1")
            start = obs.joint_position
            dt = duration_s / n_steps
            for step_idx in range(1, n_steps + 1):
                alpha = 0.5 * (1.0 - math.cos(math.pi * step_idx / n_steps))
                waypoint = start + alpha * (goal - start)
                obs = self.send_command(waypoint)
                if dt > 0:
                    time.sleep(dt)
            return obs

    def save_unload(
        self,
        duration_s: float = 2.0,
        torque_threshold: float = 0.1,
        steps: int | None = None,
        settle_timeout_s: float = 1.0,
    ) -> RobodynoObservation:
        """Steadily reduce holding torque toward zero, then disable when torque is low enough."""
        _validate_non_negative_finite(duration_s, "duration_s")
        _validate_non_negative_finite(torque_threshold, "torque_threshold")
        _validate_non_negative_finite(settle_timeout_s, "settle_timeout_s")
        if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps < 1):
            raise ValueError("steps must be an integer >= 1")

        with self._lock:
            self._require_open()
            if self.config.read_only:
                raise RobodynoActionError("Cannot save_unload when read_only=True")

            obs = self.read_observation()
            if np.all(np.abs(obs.joint_torque) <= torque_threshold):
                self.disable()
                return obs

            try:
                for motor in self._motors:
                    motor.torque_mode()

                start_torque = np.clip(
                    obs.joint_torque,
                    -self.config.torque_limit,
                    self.config.torque_limit,
                )

                if duration_s == 0:
                    for motor in self._motors:
                        motor.set_torque(0.0)
                    obs = self.read_observation()
                else:
                    n_steps = (
                        steps
                        if steps is not None
                        else max(1, int(round(duration_s * self.config.rate_hz)))
                    )
                    dt = duration_s / n_steps
                    for step_idx in range(1, n_steps + 1):
                        alpha = 0.5 * (1.0 - math.cos(math.pi * step_idx / n_steps))
                        target_torque = start_torque * (1.0 - alpha)
                        for motor, val in zip(self._motors, target_torque):
                            motor.set_torque(float(val))
                        obs = self.read_observation()
                        if np.all(np.abs(obs.joint_torque) <= torque_threshold):
                            break
                        if dt > 0:
                            time.sleep(dt)

                if np.any(np.abs(obs.joint_torque) > torque_threshold) and settle_timeout_s > 0:
                    for motor in self._motors:
                        motor.set_torque(0.0)
                    poll_dt = 1.0 / self.config.rate_hz
                    deadline = time.monotonic() + settle_timeout_s
                    while time.monotonic() < deadline:
                        time.sleep(min(poll_dt, max(0.0, deadline - time.monotonic())))
                        obs = self.read_observation()
                        if np.all(np.abs(obs.joint_torque) <= torque_threshold):
                            break

                if np.any(np.abs(obs.joint_torque) > torque_threshold):
                    logger.warning(
                        "Torque still above threshold %.4f Nm after unload: %s",
                        torque_threshold,
                        obs.joint_torque.tolist(),
                    )
            except RobodynoIOError:
                raise
            except Exception as exc:
                raise RobodynoActionError(f"Failed during save_unload: {exc}") from exc

            self.disable()
            self._configure_control_mode()
            return obs

    def close(self) -> None:
        """Stop feedback thread, optionally disable motors, and disconnect the CAN bus."""
        with self._lock:
            self._stop_feedback_thread()
            if self.config.disable_on_close and self._motors:
                for motor in self._motors:
                    try:
                        motor.disable()
                    except Exception as exc:
                        logger.warning("Failed to disable motor during close: %s", exc)
            self._enabled = False
            if self._can_bus is not None:
                try:
                    self._can_bus.disconnect()
                except Exception as exc:
                    logger.warning("Failed to disconnect CAN bus: %s", exc)
            self._can_bus = None
            self._motors = []


class RobodynoArmEnv:
    """Gymnasium-style RL environment wrapping ``RobodynoArmController``.

    Observation vector: ``[joint_position, joint_velocity, joint_torque]`` with
    shape ``(3 * dof,)`` and dtype ``float64``.
    """

    def __init__(
        self,
        config: RobodynoArmConfig | None = None,
        *,
        controller: RobodynoArmController | None = None,
        reward_fn: Callable[[RobodynoObservation, NDArray[np.float64]], float] | None = None,
        terminated_fn: Callable[[RobodynoObservation], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.controller = controller or RobodynoArmController(config)
        self.config = self.controller.config
        self._reward_fn = reward_fn
        self._terminated_fn = terminated_fn
        self._sleep = sleep_fn

        self._step_count = 0
        self._last_step_time: float | None = None
        self._last_obs: RobodynoObservation | None = None
        self._last_position_target: NDArray[np.float64] | None = None

    @property
    def dof(self) -> int:
        return self.controller.dof

    @property
    def action_dim(self) -> int:
        return self.controller.dof

    @property
    def obs_dim(self) -> int:
        return 3 * self.controller.dof

    @property
    def joint_limits(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self.controller.joint_limits

    def __enter__(self) -> RobodynoArmEnv:
        self.controller.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def observe(self) -> NDArray[np.float64]:
        """Read a fresh observation vector from hardware."""
        obs = self.controller.read_observation()
        self._last_obs = obs
        return obs.as_vector()

    def reset(
        self,
        *,
        target: ArrayLike | None = None,
        move_to_target: bool = True,
        duration_s: float = 2.0,
    ) -> tuple[NDArray[np.float64], dict]:
        """Open/enable hardware if needed, optionally home the arm, and return (obs, info)."""
        if not self.controller.is_open:
            self.controller.open()
        if not self.controller.config.read_only and not self.controller.is_enabled:
            self.controller.enable()

        if move_to_target and not self.controller.config.read_only:
            goal = self.config.initial_position if target is None else target
            obs = self.controller.move_to(goal, duration_s=duration_s)
        else:
            obs = self.controller.read_observation()

        self._step_count = 0
        self._last_obs = obs
        self._last_position_target = obs.joint_position.copy()
        self._last_step_time = time.monotonic()
        return obs.as_vector(), {"observation": obs, "step_count": 0}

    def step(
        self,
        action: ArrayLike,
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict]:
        """Apply one RL action, pace to ``rate_hz``, and return (obs, reward, terminated, truncated, info)."""
        act = _vector(action, self.action_dim, "action")

        if self.config.action_mode == "delta_position":
            if self._last_position_target is None:
                base = self.controller.read_observation().joint_position
            else:
                base = self._last_position_target
            command = base + self.config.action_scale * act
        else:
            command = act

        obs = self.controller.send_command(command)

        dt = 1.0 / self.config.rate_hz
        now = time.monotonic()
        if self._last_step_time is not None:
            remaining = dt - (now - self._last_step_time)
            if remaining > 0:
                self._sleep(remaining)
        self._last_step_time = time.monotonic()

        self._step_count += 1
        self._last_obs = obs
        if self.config.action_mode in ("position", "delta_position"):
            q_min, q_max = self.controller.joint_limits
            self._last_position_target = np.clip(command, q_min, q_max)

        reward = float(self._reward_fn(obs, act)) if self._reward_fn is not None else 0.0
        terminated = bool(self._terminated_fn(obs)) if self._terminated_fn is not None else False
        truncated = self._step_count >= self.config.max_episode_steps
        info = {
            "observation": obs,
            "step_count": self._step_count,
            "command": command,
        }
        return obs.as_vector(), reward, terminated, truncated, info

    def close(self) -> None:
        self.controller.close()
