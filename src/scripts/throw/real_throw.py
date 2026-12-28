#!/usr/bin/env python3
"""Execute the traditional ball-throwing controller on the physical Robodyno 6-DOF arm.

Workflow:
  1. Connect via RobodynoArmController and move smoothly to startup pose (upright zero,
     bowl facing straight up).
  2. Wait for Enter (seat the 40 mm ball in the spoon, or press Ctrl-C to abort).
  3. Execute the analytical wind-up -> swing -> brake throw trajectory at --rate Hz,
     logging (t, q_cmd, dq_cmd, q_meas, dq_meas, tau_meas) to run-logs/throw/<timestamp>/.
  4. Smoothly return to the startup pose and hold (run save_unload.py to release).

Use --fake to test the full script without CAN hardware.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time
import numpy as np

from mmic_project.hardware import RobodynoArmConfig, RobodynoArmController
from scripts.throw.throw_controller import ThrowObs, TraditionalThrowController

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CALIBRATION = Path.home() / "calibration.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "run-logs" / "throw"
STARTUP_Q = np.zeros(6, dtype=np.float64)


class _FakeBus:
    def disconnect(self) -> None:
        pass


class _FakeMotor:
    """Minimal in-memory motor stub for --fake dry-runs."""

    def __init__(self, motor_id: int, pos0: float = 0.0):
        self.id = motor_id
        self.pos = float(pos0)
        self.vel = 0.0
        self.tor = 0.0

    def enable(self) -> None: ...
    def disable(self) -> None: ...
    def estop(self) -> None: ...
    def clear_errors(self) -> None: ...
    def position_mode(self) -> None: ...
    def position_filter_mode(self, bandwidth: float) -> None: ...
    def position_track_mode(self, vel: float, acc: float, dec: float) -> None: ...
    def velocity_mode(self) -> None: ...
    def torque_mode(self) -> None: ...

    def set_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None:
        self.pos = float(pos)
        self.vel = float(vel_ff)

    def set_abs_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None:
        self.set_pos(pos, vel_ff, torque_ff)

    def set_vel(self, vel: float, torque_ff: float = 0.0) -> None:
        self.vel = float(vel)

    def set_torque(self, torque: float) -> None:
        self.tor = float(torque)

    def set_vel_limit(self, vel_lim: float) -> None: ...
    def set_current_limit(self, current_lim: float) -> None: ...
    def set_pid(self, pos_kp: float, vel_kp: float, vel_ki: float) -> None: ...
    def get_pid(self, timeout: float | None = None): return (100.0, 1.0, 0.0)
    def get_abs_pos(self, timeout: float | None = None): return self.pos
    def get_feedback(self, timeout: float | None = None): return (self.pos, self.vel, self.tor)
    def get_temperature(self, timeout: float | None = None): return 30.0


def _min_jerk(tau: float) -> float:
    tau = float(np.clip(tau, 0.0, 1.0))
    return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


def go_to_startup(
    controller: RobodynoArmController,
    q_target: np.ndarray = STARTUP_Q,
    max_speed: float = 0.5,
    rate_hz: float = 100.0,
) -> np.ndarray:
    """Smoothly move the arm from its current pose to q_target (default upright zero)."""
    obs = controller.read_observation()
    q_start = np.asarray(obs.joint_position, dtype=np.float64)
    dist = float(np.max(np.abs(q_target - q_start)))
    if dist < 1e-3:
        controller.send_command(q_target)
        return q_target.copy()

    # Minimum-jerk peak speed is 1.875 * dist / T
    duration = max(0.5, 1.875 * dist / max_speed)
    controller.move_to(q_target, duration_s=duration, steps=max(2, int(round(duration * rate_hz))))
    return q_target.copy()


def execute_throw(
    controller: RobodynoArmController,
    throw_ctrl: TraditionalThrowController,
    target: np.ndarray,
    ball_mass: float,
    rate_hz: float = 100.0,
    hold_after_s: float = 0.4,
) -> dict[str, np.ndarray]:
    """Stream the planned throw trajectory and log joint telemetry."""
    st0 = controller.read_observation()
    q0 = np.asarray(st0.joint_position, dtype=np.float64)
    plan = throw_ctrl.plan(target, ball_mass)
    t_total = plan.t_windup + plan.t_hold + plan.t_swing + plan.t_brake + hold_after_s

    ts, q_cmds, dq_cmds, q_meas, dq_meas, tau_meas = [], [], [], [], [], []
    dt = 1.0 / rate_hz
    t0 = time.perf_counter()
    next_tick = t0
    st = st0

    while True:
        now = time.perf_counter()
        t = now - t0
        if t > t_total:
            break

        obs = ThrowObs(
            qpos=np.asarray(st.joint_position, dtype=np.float64),
            qvel=np.asarray(st.joint_velocity, dtype=np.float64),
            qtor=np.asarray(st.joint_torque, dtype=np.float64),
            target_position=target,
            ball_mass=ball_mass,
        )
        q_des, dq_des, _ = throw_ctrl.act(obs, t, q0=q0)
        st = controller.send_command(q_des, vel_ff=dq_des)

        ts.append(t)
        q_cmds.append(q_des.copy())
        dq_cmds.append(dq_des.copy())
        q_meas.append(np.asarray(st.joint_position, dtype=np.float64))
        dq_meas.append(np.asarray(st.joint_velocity, dtype=np.float64))
        tau_meas.append(np.asarray(st.joint_torque, dtype=np.float64))

        next_tick += dt
        sleep_s = next_tick - time.perf_counter()
        if sleep_s > 0.0:
            time.sleep(sleep_s)

    return {
        "t": np.asarray(ts, dtype=np.float64),
        "q_cmd": np.asarray(q_cmds, dtype=np.float64),
        "dq_cmd": np.asarray(dq_cmds, dtype=np.float64),
        "q_meas": np.asarray(q_meas, dtype=np.float64),
        "dq_meas": np.asarray(dq_meas, dtype=np.float64),
        "tau_meas": np.asarray(tau_meas, dtype=np.float64),
        "target": target.copy(),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Execute ball throw on the physical Robodyno arm.")
    p.add_argument("--target", type=float, nargs=3, default=[0.80, 0.00, 0.02],
                   metavar=("X", "Y", "Z"), help="Target position [m] in robot base frame (default: 0.80 0.00 0.02)")
    p.add_argument("--ball_mass", "--ball-mass", dest="ball_mass", type=float, default=0.0027,
                   help="Ball mass in kg (default: 0.0027)")
    p.add_argument("--speed-gain", type=float, default=1.0, help="Launch speed trim multiplier (default: 1.0)")
    p.add_argument("--channel", default=None, help="SocketCAN channel (default: robodyno default)")
    p.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION, help="Calibration YAML path")
    p.add_argument("--rate", type=float, default=100.0, help="Control loop rate in Hz (default: 100)")
    p.add_argument("--mode", choices=("position", "position_filter"), default="position_filter",
                   help="Motor control mode (default: position_filter)")
    p.add_argument("--bandwidth", type=float, default=50.0, help="Position filter bandwidth in Hz (default: 50)")
    p.add_argument("--vel-limit", type=float, default=5.5, help="Motor velocity limit in rad/s (default: 5.5)")
    p.add_argument("--move-speed", type=float, default=0.5, help="Startup/return move speed in rad/s (default: 0.5)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Log directory (default: run-logs/throw)")
    p.add_argument("--fake", action="store_true", help="Run with simulated motors (no CAN hardware)")
    p.add_argument("--no-prompt", action="store_true", help="Skip waiting for Enter (useful for --fake tests)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    target = np.asarray(args.target, dtype=np.float64)
    throw_ctrl = TraditionalThrowController(speed_gain=args.speed_gain)
    plan = throw_ctrl.plan(target, args.ball_mass)
    print(
        f"Planned throw to {np.round(target, 3)} m: "
        f"psi={np.rad2deg(plan.psi):.1f} deg, v0={plan.launch_speed:.2f} m/s, "
        f"peak dq={np.max(np.abs(plan.dq_release)):.2f} rad/s"
    )

    transport_factory = None
    if args.fake:
        fake_bus = _FakeBus()
        fake_motors = [_FakeMotor(0x10 + i) for i in range(6)]
        transport_factory = lambda _ids, _ch: (fake_bus, fake_motors)

    cfg = RobodynoArmConfig(
        can_channel=args.channel,
        control_mode=args.mode,
        action_mode="position",
        rate_hz=args.rate,
        continuous_feedback=not args.fake,
        filter_bandwidth_hz=args.bandwidth,
        velocity_limit=args.vel_limit,
        disable_on_close=False,
    )
    controller = RobodynoArmController(
        cfg,
        transport_factory=transport_factory,
        calibration_path=args.calibration,
    )
    if args.fake:
        controller._zero_abs_pos = np.zeros(6, dtype=np.float64)
        controller._joint_dirs = np.ones(6, dtype=np.float64)

    controller.open()
    try:
        print("Moving to startup pose (upright zero, bowl facing up)...")
        go_to_startup(controller, STARTUP_Q, max_speed=args.move_speed, rate_hz=args.rate)
        print("At startup pose.")

        if not args.no_prompt:
            input("Seat the ball in the spoon and press [Enter] to throw (Ctrl-C to abort)...")

        print("Executing throw...")
        log = execute_throw(controller, throw_ctrl, target, args.ball_mass, rate_hz=args.rate)

        out_dir = args.out_dir.expanduser() / datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "throw.npz"
        np.savez_compressed(log_path, **log)
        print(f"Throw complete ({len(log['t'])} ticks). Saved log to {log_path}")

        print("Returning to startup pose...")
        go_to_startup(controller, STARTUP_Q, max_speed=args.move_speed, rate_hz=args.rate)
        print("Back at startup pose. Holding position (run save_unload.py to release).")
    except KeyboardInterrupt:
        print("\nInterrupted! Freezing arm at current position.")
        try:
            q_now = np.asarray(controller.read_observation().joint_position, dtype=np.float64)
            controller.send_command(q_now)
        except Exception:
            pass
        return 130
    finally:
        controller.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
