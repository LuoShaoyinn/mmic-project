#!/usr/bin/env python3
"""Isolated CLI script to softly load Robodyno arm joints to calibrated zero abs_pos.

Moves slowly (minimal speed) with a moderate current/torque limit using a smooth cosine ramp.
On Ctrl-C, freezes at the current abs_pos WITHOUT restoring full current/velocity limits.
Reads zero_abs_pos (and joint_ids) from ~/calibration.yaml by default.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Sequence

DEFAULT_IDS = (0x10, 0x11, 0x12, 0x13, 0x14, 0x15)
DEFAULT_CALIBRATION = Path.home() / "calibration.yaml"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Softly command all Robodyno arm joints to calibrated zero abs_pos."
    )
    parser.add_argument("--channel", default=None, help="SocketCAN channel (default: robodyno default)")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION,
        help="Path to calibration YAML file (default: ~/calibration.yaml)",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        type=lambda x: int(x, 0),
        default=None,
        help="Optional motor CAN IDs override (default: read from calibration YAML)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.2,
        help="Max joint speed in rad/s during approach (default: 0.2)",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=2.0,
        help="Minimum ramp duration in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--current-limit",
        type=float,
        default=3.0,
        help="Moderate motor current limit in A during load (default: 3.0; 0 keeps existing)",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=15.0,
        help="Position filter bandwidth in Hz (default: 15.0)",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=50.0,
        help="Control loop rate in Hz (default: 50.0)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=0.2,
        help="CAN feedback timeout in seconds (default: 0.2)",
    )
    parser.add_argument(
        "--max-delta",
        type=float,
        default=6.5,
        help="Abort before enabling if any joint |delta| exceeds this in rad (default: 6.5; use --force to override)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow moves larger than --max-delta.",
    )
    parser.add_argument(
        "--keep-limits",
        action="store_true",
        help="Keep the temporary current/velocity limits after reaching zero.",
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if not math.isfinite(args.speed) or args.speed <= 0:
        raise ValueError("--speed must be > 0")
    if not math.isfinite(args.min_duration) or args.min_duration < 0:
        raise ValueError("--min-duration must be >= 0")
    if not math.isfinite(args.current_limit) or args.current_limit < 0:
        raise ValueError("--current-limit must be >= 0")
    if not math.isfinite(args.bandwidth) or args.bandwidth <= 0:
        raise ValueError("--bandwidth must be > 0")
    if not math.isfinite(args.rate) or args.rate <= 0:
        raise ValueError("--rate must be > 0")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be > 0")
    if not math.isfinite(args.max_delta) or args.max_delta <= 0:
        raise ValueError("--max-delta must be > 0")


def _load_calibration(path: Path) -> tuple[list[int], list[float], list[int]]:
    path = path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    joint_ids: list[int] = []
    zero_abs_pos: list[float] = []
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
        val_str = line[1:].strip()
        if section == "ids":
            joint_ids.append(int(val_str, 0))
        elif section == "zero":
            zero_abs_pos.append(float(val_str))
        elif section == "dirs":
            joint_dirs.append(-1 if int(float(val_str)) < 0 else 1)

    if not joint_ids:
        joint_ids = list(DEFAULT_IDS)
    if len(zero_abs_pos) != len(joint_ids):
        raise ValueError(
            f"Calibration mismatch in {path}: {len(joint_ids)} joint_ids vs {len(zero_abs_pos)} zero_abs_pos"
        )
    if len(joint_dirs) != len(joint_ids):
        joint_dirs = [1] * len(joint_ids)
    return joint_ids, zero_abs_pos, joint_dirs


def _read_abs_positions(motors: Sequence, joint_ids: Sequence[int], timeout: float) -> list[float]:
    positions: list[float] = []
    for mid, m in zip(joint_ids, motors):
        pos = m.get_abs_pos(timeout=timeout)
        if pos is None or not math.isfinite(pos):
            raise RuntimeError(f"Failed to read abs_pos from motor {hex(mid)}")
        positions.append(float(pos))
    return positions


def soft_load_zero(
    can_channel: str | None,
    joint_ids: Sequence[int],
    targets: Sequence[float],
    speed: float,
    min_duration_s: float,
    current_limit: float,
    bandwidth: float,
    rate_hz: float,
    read_timeout_s: float,
    max_delta_rad: float,
    force: bool,
    keep_limits: bool,
) -> int:
    from robodyno.components.can_bus.motor import Motor
    from robodyno.interfaces import CanBus

    can = CanBus(can_channel) if can_channel is not None else CanBus()
    motors = [Motor(can, mid) for mid in joint_ids]
    saved_ilim: list[float | None] = [None] * len(motors)
    saved_vlim: list[float | None] = [None] * len(motors)
    completed = False

    try:
        start_pos = _read_abs_positions(motors, joint_ids, read_timeout_s)
        deltas = [t - s for s, t in zip(start_pos, targets)]
        max_delta = max(abs(d) for d in deltas)
        # Cosine profile peak velocity is (pi / 2) * (max_delta / duration)
        duration_s = max(min_duration_s, (0.5 * math.pi * max_delta / speed) if max_delta > 1e-4 else 0.0)

        print("Start abs_pos:  [" + ", ".join(f"{p:+.4f}" for p in start_pos) + "] rad")
        print("Target abs_pos: [" + ", ".join(f"{p:+.4f}" for p in targets) + "] rad")
        print("Delta:          [" + ", ".join(f"{d:+.4f}" for d in deltas) + "] rad")
        print(f"Max delta: {max_delta:.4f} rad | speed <= {speed:.3f} rad/s | duration: {duration_s:.2f} s")

        if max_delta > max_delta_rad and not force:
            print(
                f"Aborting: max |delta| ({max_delta:.3f} rad) exceeds --max-delta ({max_delta_rad:.3f} rad). "
                "Check ~/calibration.yaml (or pass --force to override).",
                file=sys.stderr,
            )
            return 2

        for i, m in enumerate(motors):
            if current_limit > 0:
                try:
                    saved_ilim[i] = float(m.get_current_limit(timeout=read_timeout_s))
                except Exception:
                    saved_ilim[i] = None
                m.set_current_limit(current_limit)
            try:
                saved_vlim[i] = float(m.get_vel_limit(timeout=read_timeout_s))
            except Exception:
                saved_vlim[i] = None
            m.set_vel_limit(max(speed * 1.5, 0.2))
            m.position_filter_mode(bandwidth)
            m.set_abs_pos(start_pos[i])
            m.enable()

        if duration_s > 0:
            n_steps = max(1, int(round(duration_s * rate_hz)))
            dt = duration_s / n_steps
            for step_idx in range(1, n_steps + 1):
                alpha = 0.5 * (1.0 - math.cos(math.pi * step_idx / n_steps))
                for m, s, d in zip(motors, start_pos, deltas):
                    m.set_abs_pos(s + alpha * d)
                time.sleep(dt)
        else:
            for m, t in zip(motors, targets):
                m.set_abs_pos(t)

        final_pos = _read_abs_positions(motors, joint_ids, read_timeout_s)
        errors = [t - p for t, p in zip(targets, final_pos)]
        max_err = max(abs(e) for e in errors)
        print("Final abs_pos:  [" + ", ".join(f"{p:+.4f}" for p in final_pos) + "] rad")
        print("Residual error: [" + ", ".join(f"{e:+.4f}" for e in errors) + "] rad")
        if max_err <= 0.1:
            completed = True
        else:
            print(
                f"Warning: max |error| ({max_err:.3f} rad) > 0.100 rad; "
                "keeping low current/speed limits for safety.",
                file=sys.stderr,
            )
        return 0
    except KeyboardInterrupt:
        print(
            "\nInterrupted! Freezing at current abs_pos and keeping low current/speed limits "
            "(run save_unload.py to release).",
            file=sys.stderr,
        )
        for m in motors:
            try:
                cur = m.get_abs_pos(timeout=0.1)
                if cur is not None and math.isfinite(cur):
                    m.set_abs_pos(float(cur))
            except Exception:
                pass
        return 130
    finally:
        # Only restore full current/velocity limits after a normal completed move.
        # Restoring them on Ctrl-C / abort would let the motor snap to a pending target.
        if completed and not keep_limits:
            for i, m in enumerate(motors):
                if saved_ilim[i] is not None:
                    try:
                        m.set_current_limit(saved_ilim[i])
                    except Exception:
                        pass
                if saved_vlim[i] is not None:
                    try:
                        m.set_vel_limit(saved_vlim[i])
                    except Exception:
                        pass
        can.disconnect()


def main() -> int:
    args = _parse_args()
    _validate_args(args)
    cal_ids, zero_abs_pos, _ = _load_calibration(args.calibration)
    joint_ids = args.ids if args.ids is not None else cal_ids
    if len(joint_ids) != len(zero_abs_pos):
        raise ValueError(
            f"Override --ids length ({len(joint_ids)}) does not match calibration ({len(zero_abs_pos)})"
        )
    return soft_load_zero(
        can_channel=args.channel,
        joint_ids=joint_ids,
        targets=zero_abs_pos,
        speed=args.speed,
        min_duration_s=args.min_duration,
        current_limit=args.current_limit,
        bandwidth=args.bandwidth,
        rate_hz=args.rate,
        read_timeout_s=args.timeout,
        max_delta_rad=args.max_delta,
        force=args.force,
        keep_limits=args.keep_limits,
    )


if __name__ == "__main__":
    raise SystemExit(main())
