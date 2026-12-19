#!/usr/bin/env python3
"""Isolated CLI script to safely unload Robodyno arm in damping mode and disable motors.

Uses velocity_mode() with target velocity 0.0 rad/s (hardware damping/braking)
while smoothly ramping down each motor's current limit so the arm cannot drop or rotate fast.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Sequence

DEFAULT_IDS = (0x10, 0x11, 0x12, 0x13, 0x14, 0x15)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely unload Robodyno motors in damping mode (vel=0, ramping current limit down), then disable."
    )
    parser.add_argument("--channel", default=None, help="SocketCAN channel (default: robodyno default)")
    parser.add_argument(
        "--ids",
        nargs="+",
        type=lambda x: int(x, 0),
        default=list(DEFAULT_IDS),
        help="Motor CAN IDs in order from base to end (default: 0x10..0x15)",
    )
    parser.add_argument("--duration", type=float, default=3.0, help="Damping current-ramp duration in seconds (default: 3.0)")
    parser.add_argument(
        "--start-current",
        type=float,
        default=2.0,
        help="Initial damping current limit cap in A (default: 2.0)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.02,
        help="Disable once all |torque| <= threshold in Nm (default: 0.02)",
    )
    parser.add_argument(
        "--vel-threshold",
        type=float,
        default=0.05,
        help="Disable once all |vel| <= vel-threshold in rad/s (default: 0.05)",
    )
    parser.add_argument("--rate", type=float, default=50.0, help="Control loop rate in Hz (default: 50.0)")
    parser.add_argument(
        "--settle-timeout",
        type=float,
        default=1.5,
        help="Extra seconds to wait in damping mode at 0 A if not yet settled (default: 1.5)",
    )
    parser.add_argument("--timeout", type=float, default=0.2, help="CAN feedback timeout in seconds (default: 0.2)")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if not args.ids:
        raise ValueError("--ids must not be empty")
    if not math.isfinite(args.duration) or args.duration < 0:
        raise ValueError("--duration must be >= 0")
    if not math.isfinite(args.start_current) or args.start_current <= 0:
        raise ValueError("--start-current must be > 0")
    if not math.isfinite(args.threshold) or args.threshold < 0:
        raise ValueError("--threshold must be >= 0")
    if not math.isfinite(args.vel_threshold) or args.vel_threshold < 0:
        raise ValueError("--vel-threshold must be >= 0")
    if not math.isfinite(args.rate) or args.rate <= 0:
        raise ValueError("--rate must be > 0")
    if not math.isfinite(args.settle_timeout) or args.settle_timeout < 0:
        raise ValueError("--settle-timeout must be >= 0")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be > 0")


def _read_feedback(motors: Sequence, joint_ids: Sequence[int], timeout: float) -> tuple[list[float], list[float]]:
    vels: list[float] = []
    torques: list[float] = []
    for mid, motor in zip(joint_ids, motors):
        fb = motor.get_feedback(timeout=timeout)
        if fb is None or len(fb) != 3 or not math.isfinite(fb[1]) or not math.isfinite(fb[2]):
            raise RuntimeError(f"Failed to read valid feedback from motor {hex(mid)}")
        vels.append(float(fb[1]))
        torques.append(float(fb[2]))
    return vels, torques


def _is_settled(vels: Sequence[float], torques: Sequence[float], vel_thr: float, torque_thr: float) -> bool:
    return all(abs(v) <= vel_thr for v in vels) and all(abs(t) <= torque_thr for t in torques)


def _fmt(values: Sequence[float], unit: str) -> str:
    return "[" + ", ".join(f"{v:+.3f}" for v in values) + f"] {unit}"


def save_unload(
    can_channel: str | None,
    joint_ids: Sequence[int],
    duration_s: float,
    start_current: float,
    torque_threshold: float,
    vel_threshold: float,
    rate_hz: float,
    settle_timeout_s: float,
    read_timeout_s: float,
) -> int:
    from robodyno.components.can_bus.motor import Motor
    from robodyno.interfaces import CanBus

    can = CanBus(can_channel) if can_channel is not None else CanBus()
    motors = [Motor(can, mid) for mid in joint_ids]
    saved_ilim: list[float | None] = [None] * len(motors)
    disabled = False

    try:
        vels, torques = _read_feedback(motors, joint_ids, read_timeout_s)
        print(f"Initial vel:    {_fmt(vels, 'rad/s')}")
        print(f"Initial torque: {_fmt(torques, 'Nm')}")

        if _is_settled(vels, torques, vel_threshold, torque_threshold):
            for motor in motors:
                motor.disable()
            disabled = True
            print(
                f"Already settled (|vel| <= {vel_threshold:.3f} rad/s, "
                f"|torque| <= {torque_threshold:.3f} Nm); motors disabled."
            )
            return 0

        # Enter hardware damping mode: velocity_mode with target velocity = 0.0 rad/s
        start_ilims: list[float] = []
        for i, motor in enumerate(motors):
            try:
                cur_lim = float(motor.get_current_limit(timeout=read_timeout_s))
                saved_ilim[i] = cur_lim
                i0 = min(cur_lim, start_current)
            except Exception:
                i0 = start_current
            start_ilims.append(i0)
            motor.velocity_mode()
            motor.set_current_limit(i0)
            motor.set_vel(0.0)

        print(f"Damping mode active (vel=0.0 rad/s). Ramping current limit {_fmt(start_ilims, 'A')} -> 0 A over {duration_s:.2f}s")

        if duration_s == 0:
            for motor in motors:
                motor.set_vel(0.0)
                motor.set_current_limit(0.0)
            vels, torques = _read_feedback(motors, joint_ids, read_timeout_s)
        else:
            n_steps = max(1, int(round(duration_s * rate_hz)))
            dt = duration_s / n_steps
            for step_idx in range(1, n_steps + 1):
                alpha = 0.5 * (1.0 - math.cos(math.pi * step_idx / n_steps))
                scale = 1.0 - alpha
                for motor, i0 in zip(motors, start_ilims):
                    motor.set_vel(0.0)
                    motor.set_current_limit(max(0.0, i0 * scale))
                vels, torques = _read_feedback(motors, joint_ids, read_timeout_s)
                if _is_settled(vels, torques, vel_threshold, torque_threshold):
                    break
                if dt > 0:
                    time.sleep(dt)

        if not _is_settled(vels, torques, vel_threshold, torque_threshold) and settle_timeout_s > 0:
            for motor in motors:
                motor.set_vel(0.0)
                motor.set_current_limit(0.0)
            poll_dt = 1.0 / rate_hz
            deadline = time.monotonic() + settle_timeout_s
            while time.monotonic() < deadline:
                time.sleep(min(poll_dt, max(0.0, deadline - time.monotonic())))
                vels, torques = _read_feedback(motors, joint_ids, read_timeout_s)
                if _is_settled(vels, torques, vel_threshold, torque_threshold):
                    break

        for motor in motors:
            motor.disable()
        disabled = True

        # Restore original current limits only after motors are disabled
        for i, motor in enumerate(motors):
            if saved_ilim[i] is not None:
                try:
                    motor.set_current_limit(saved_ilim[i])
                except Exception:
                    pass

        print(f"Final vel:      {_fmt(vels, 'rad/s')}")
        print(f"Final torque:   {_fmt(torques, 'Nm')}")
        if not _is_settled(vels, torques, vel_threshold, torque_threshold):
            print(
                f"Warning: max |vel|={max(abs(v) for v in vels):.3f} rad/s, "
                f"max |torque|={max(abs(t) for t in torques):.3f} Nm; motors disabled.",
                file=sys.stderr,
            )
        else:
            print("Settled in damping mode; motors disabled safely.")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted! Keeping motors damped (vel=0.0 rad/s) at current low limit.", file=sys.stderr)
        for motor in motors:
            try:
                motor.set_vel(0.0)
            except Exception:
                pass
        return 130
    finally:
        if disabled:
            for i, motor in enumerate(motors):
                if saved_ilim[i] is not None:
                    try:
                        motor.set_current_limit(saved_ilim[i])
                    except Exception:
                        pass
        can.disconnect()


def main() -> int:
    args = _parse_args()
    _validate_args(args)
    return save_unload(
        can_channel=args.channel,
        joint_ids=args.ids,
        duration_s=args.duration,
        start_current=args.start_current,
        torque_threshold=args.threshold,
        vel_threshold=args.vel_threshold,
        rate_hz=args.rate,
        settle_timeout_s=args.settle_timeout,
        read_timeout_s=args.timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
