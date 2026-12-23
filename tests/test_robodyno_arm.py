"""Unit tests for pure-Python Robodyno arm hardware controller and RL env."""

from __future__ import annotations

import numpy as np
import pytest

from mmic_project.hardware import (
    RobodynoActionError,
    RobodynoArmConfig,
    RobodynoArmController,
    RobodynoArmEnv,
    RobodynoIOError,
)


class FakeMotor:
    def __init__(self, motor_id: int, initial_pos: float = 0.0) -> None:
        self.id = motor_id
        self.pos = initial_pos
        self.vel = 0.0
        self.torque = 0.0
        self.temperature = 35.0
        self.enabled = False
        self.mode: tuple | None = None
        self.timeout_next = False
        self.commands: list[tuple[str, float]] = []

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def estop(self) -> None:
        self.enabled = False

    def clear_errors(self) -> None:
        pass

    def position_mode(self) -> None:
        self.mode = ("position",)

    def position_filter_mode(self, bandwidth: float) -> None:
        self.mode = ("position_filter", bandwidth)

    def position_track_mode(self, vel: float, acc: float, dec: float) -> None:
        self.mode = ("position_track", vel, acc, dec)

    def velocity_mode(self) -> None:
        self.mode = ("velocity",)

    def torque_mode(self) -> None:
        self.mode = ("torque",)

    def set_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None:
        self.commands.append(("pos", pos))
        self.pos = pos

    def set_abs_pos(self, pos: float, vel_ff: float = 0.0, torque_ff: float = 0.0) -> None:
        self.commands.append(("abs_pos", pos))
        self.pos = pos - 5.0

    def set_vel(self, vel: float, torque_ff: float = 0.0) -> None:
        self.commands.append(("vel", vel))
        self.vel = vel

    def set_torque(self, torque: float) -> None:
        self.commands.append(("torque", torque))
        self.torque = torque

    def set_vel_limit(self, vel_lim: float) -> None:
        self.commands.append(("vel_limit", vel_lim))

    def set_current_limit(self, current_lim: float) -> None:
        self.commands.append(("current_limit", current_lim))

    def set_pid(self, pos_kp: float, vel_kp: float, vel_ki: float) -> None:
        self.commands.append(("pid", (pos_kp, vel_kp, vel_ki)))

    def get_pid(self, timeout: float | None = None):
        return (10.0, 0.5, 0.02)

    def get_abs_pos(self, timeout: float | None = None):
        return self.pos + 5.0

    def get_feedback(self, timeout: float | None = None):
        if self.timeout_next:
            return None
        return (self.pos, self.vel, self.torque)

    def get_temperature(self, timeout: float | None = None):
        return self.temperature


class FakeCanBus:
    def __init__(self) -> None:
        self.disconnected = False

    def disconnect(self) -> None:
        self.disconnected = True


def make_factory(initial_positions=None):
    created: dict[str, object] = {}

    def factory(joint_ids, can_channel):
        bus = FakeCanBus()
        positions = initial_positions or [0.0] * len(joint_ids)
        motors = [FakeMotor(mid, pos) for mid, pos in zip(joint_ids, positions)]
        created["bus"] = bus
        created["motors"] = motors
        return bus, motors

    return factory, created


def test_config_validation():
    with pytest.raises(ValueError):
        RobodynoArmConfig(joint_ids=())
    with pytest.raises(ValueError):
        RobodynoArmConfig(joint_names=("j1",), joint_ids=(0x10, 0x11))
    with pytest.raises(ValueError):
        RobodynoArmConfig(action_mode="velocity", control_mode="position_filter")
    with pytest.raises(ValueError):
        RobodynoArmConfig(initial_position=(10.0, 0.0, 0.0, 0.0, 0.0, 0.0))


def test_controller_lifecycle_and_observation():
    factory, created = make_factory([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    cfg = RobodynoArmConfig(
        read_temperature=True, disable_on_close=True, continuous_feedback=False
    )
    with RobodynoArmController(cfg, transport_factory=factory) as ctrl:
        assert ctrl.is_open
        ctrl.enable()
        assert ctrl.is_enabled
        obs = ctrl.read_observation()
        assert obs.sequence == 1
        assert np.allclose(obs.joint_position, [5.1, 5.2, 5.3, 5.4, 5.5, 5.6])
        assert obs.motor_temperature is not None
        assert np.allclose(obs.motor_temperature, 35.0)
        with pytest.raises(ValueError):
            obs.joint_position[0] = 9.9
    assert not ctrl.is_open
    assert created["bus"].disconnected
    assert all(not m.enabled for m in created["motors"])


def test_controller_clipping_and_read_only():
    factory, _ = make_factory()
    ctrl = RobodynoArmController(
        RobodynoArmConfig(clip_actions=True, continuous_feedback=False),
        transport_factory=factory,
    ).open()
    ctrl.enable()
    obs = ctrl.send_command([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.isclose(obs.joint_position[0], ctrl.joint_limits[1][0])
    ctrl.close()

    ro_ctrl = RobodynoArmController(
        RobodynoArmConfig(read_only=True, continuous_feedback=False),
        transport_factory=factory,
    ).open()
    with pytest.raises(RobodynoActionError):
        ro_ctrl.enable()
    with pytest.raises(RobodynoActionError):
        ro_ctrl.send_command([0.0] * 6)
    ro_ctrl.close()


def test_controller_timeout_raises_io_error():
    factory, created = make_factory()
    ctrl = RobodynoArmController(
        RobodynoArmConfig(continuous_feedback=False), transport_factory=factory
    ).open()
    created["motors"][2].timeout_next = True
    with pytest.raises(RobodynoIOError):
        ctrl.read_observation()
    ctrl.close()


def test_rl_env_reset_and_step_delta_position():
    factory, _ = make_factory([0.0] * 6)
    cfg = RobodynoArmConfig(
        action_mode="delta_position",
        action_scale=0.1,
        rate_hz=100.0,
        max_episode_steps=3,
        continuous_feedback=False,
    )
    sleeps: list[float] = []
    env = RobodynoArmEnv(
        cfg,
        controller=RobodynoArmController(cfg, transport_factory=factory),
        reward_fn=lambda obs, act: float(-np.sum(obs.joint_position**2)),
        sleep_fn=sleeps.append,
    )
    obs, info = env.reset(duration_s=0.0)
    assert obs.shape == (18,)
    assert info["step_count"] == 0
    assert np.allclose(obs[:6], cfg.initial_position)

    obs1, reward, terminated, truncated, info1 = env.step([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.isclose(obs1[0], cfg.initial_position[0] + 0.1)
    assert not terminated
    assert not truncated
    assert reward < 0.0
    assert info1["step_count"] == 1

    env.step([0.0] * 6)
    _, _, _, truncated3, _ = env.step([0.0] * 6)
    assert truncated3
    env.close()


def test_save_unload_ramps_torque_and_disables():
    factory, created = make_factory([0.0] * 6)
    ctrl = RobodynoArmController(
        RobodynoArmConfig(
            control_mode="position_filter",
            filter_bandwidth_hz=20.0,
            continuous_feedback=False,
        ),
        transport_factory=factory,
    ).open()
    ctrl.enable()

    initial_torques = [1.2, -0.8, 0.5, 0.05, 0.3, -0.2]
    for motor, tau in zip(created["motors"], initial_torques):
        motor.torque = tau

    obs = ctrl.save_unload(duration_s=0.02, torque_threshold=0.1, steps=5, settle_timeout_s=0.02)

    assert not ctrl.is_enabled
    assert all(not m.enabled for m in created["motors"])
    assert all(m.mode == ("position_filter", 20.0) for m in created["motors"])
    assert np.all(np.abs(obs.joint_torque) <= 0.1)

    m0_torques = [val for kind, val in created["motors"][0].commands if kind == "torque"]
    assert len(m0_torques) == 5
    assert m0_torques[0] < 1.2
    assert m0_torques[-1] == pytest.approx(0.0)
    assert all(a >= b for a, b in zip(m0_torques, m0_torques[1:]))
    ctrl.close()


def test_save_unload_already_low_torque_and_read_only():
    factory, created = make_factory([0.0] * 6)
    ctrl = RobodynoArmController(
        RobodynoArmConfig(continuous_feedback=False), transport_factory=factory
    ).open()
    ctrl.enable()
    for motor in created["motors"]:
        motor.torque = 0.02

    obs = ctrl.save_unload(torque_threshold=0.1)
    assert not ctrl.is_enabled
    assert all(not m.enabled for m in created["motors"])
    assert all(m.commands == [] for m in created["motors"])
    assert np.allclose(obs.joint_torque, 0.02)
    ctrl.close()

    ro_ctrl = RobodynoArmController(
        RobodynoArmConfig(read_only=True, continuous_feedback=False),
        transport_factory=factory,
    ).open()
    with pytest.raises(RobodynoActionError):
        ro_ctrl.save_unload()
    ro_ctrl.close()


def test_continuous_feedback_watchdog_locks_all_into_damping():
    import time

    factory, created = make_factory([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    cfg = RobodynoArmConfig(
        feedback_rate_hz=100.0,
        missing_frame_threshold=3,
        damping_current_limit=4.5,
        read_timeout_s=0.1,
    )
    with RobodynoArmController(cfg, transport_factory=factory) as ctrl:
        ctrl.enable()
        obs = ctrl.read_observation()
        assert np.allclose(obs.joint_position, [5.1, 5.2, 5.3, 5.4, 5.5, 5.6])
        assert not ctrl.watchdog_tripped

        # Simulate one servo dropping offline
        created["motors"][2].timeout_next = True
        deadline = time.monotonic() + 1.0
        while not ctrl.watchdog_tripped and time.monotonic() < deadline:
            time.sleep(0.005)

        assert ctrl.watchdog_tripped
        assert not ctrl.is_enabled
        assert "j3" in (ctrl.fault_reason or "")
        for m in created["motors"]:
            assert m.mode == ("velocity",)
            assert ("current_limit", 4.5) in m.commands
            assert ("vel", 0.0) in m.commands

        with pytest.raises(RobodynoIOError):
            ctrl.send_command([0.0] * 6)
        with pytest.raises(RobodynoIOError):
            ctrl.enable()


def test_pipelined_rtr_feedback_and_abs_offset_anchoring():
    import struct

    class PipelinedBus:
        def __init__(self, motors):
            self.motors = {m.id: m for m in motors}
            self.callbacks = []
            self.rtr_sent = []
            self.disconnected = False

        def subscribe(self, cb, device_id=-1, cmd_id=-1):
            self.callbacks.append((cb, device_id, cmd_id))

        def unsubscribe(self, cb, device_id=-1, cmd_id=-1):
            self.callbacks = [c for c in self.callbacks if c[0] != cb]

        def _send_remote(self, device_id, cmd_id):
            self.rtr_sent.append((device_id, cmd_id))
            m = self.motors[device_id]
            data = struct.pack("<fee", m.pos, m.vel, m.torque)
            for cb, d_id, c_id in list(self.callbacks):
                if (d_id in (-1, device_id)) and (c_id in (-1, cmd_id)):
                    cb(data, 0.0, device_id, cmd_id)

        def disconnect(self):
            self.disconnected = True

    created = {}

    def factory(joint_ids, can_channel):
        motors = [FakeMotor(mid, float(i) * 0.1) for i, mid in enumerate(joint_ids)]
        bus = PipelinedBus(motors)
        created["bus"] = bus
        created["motors"] = motors
        return bus, motors

    cfg = RobodynoArmConfig(feedback_rate_hz=100.0, read_timeout_s=0.1)
    with RobodynoArmController(cfg, transport_factory=factory) as ctrl:
        obs = ctrl.read_observation()
        # FakeMotor.get_abs_pos returns pos + 5.0, so anchored obs = pos + 5.0
        assert np.allclose(obs.joint_position, [5.0, 5.1, 5.2, 5.3, 5.4, 5.5])
        assert len(created["bus"].rtr_sent) >= 6
        assert all(cmd_id == 0x0A for _, cmd_id in created["bus"].rtr_sent)


def test_limits_and_kp_kd_apis():
    factory, created = make_factory([0.0] * 6)
    with RobodynoArmController(
        RobodynoArmConfig(continuous_feedback=False), transport_factory=factory
    ) as ctrl:
        for m in created["motors"]:
            m.torque_constant = 2.0

        ctrl.set_vel_limit(1.2)
        ctrl.set_torque_limit(6.0)
        ctrl.set_kp_kd(12.0, 0.8)  # preserves get_pid()[2] == 0.02

        for m in created["motors"]:
            assert ("vel_limit", 1.2) in m.commands
            assert ("current_limit", 3.0) in m.commands  # 6.0 Nm / 2.0 Nm/A
            assert ("pid", (12.0, 0.8, 0.02)) in m.commands

        ctrl.set_kp_kd([1, 2, 3, 4, 5, 6], 0.4, ki=0.0)
        assert ("pid", (3.0, 0.4, 0.0)) in created["motors"][2].commands


def test_calibration_double_offset_roundtrip(tmp_path, monkeypatch):
    import mmic_project.hardware.robodyno_arm as mod

    cal_file = tmp_path / "calibration.yaml"
    cal_file.write_text(
        "\n".join(
            [
                "joint_ids:",
                "  - 0x10",
                "  - 0x11",
                "  - 0x12",
                "  - 0x13",
                "  - 0x14",
                "  - 0x15",
                "zero_abs_pos:",
                "  - 5.1",
                "  - 4.9",
                "  - 5.0",
                "  - 5.2",
                "  - 4.8",
                "  - 5.0",
                "joint_dirs:",
                "  - 1",
                "  - -1",
                "  - 1",
                "  - -1",
                "  - 1",
                "  - -1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # FakeMotor.get_abs_pos returns rel_pos + 5.0 => abs_offset = 5.0 for all joints.
    # Starting at rel_pos = [0.2, 0.1, 0.0, 0.3, -0.1, 0.25]:
    # abs_pos = [5.2, 5.1, 5.0, 5.3, 4.9, 5.25]
    # abs_pos - zero_abs_pos = [0.1, 0.2, 0.0, 0.1, 0.1, 0.25]
    # q = dir * (abs_pos - zero_abs_pos) = [0.1, -0.2, 0.0, -0.1, 0.1, -0.25]
    monkeypatch.setattr(mod, "CALIBRATION_PATH", cal_file)
    factory, created = make_factory([0.2, 0.1, 0.0, 0.3, -0.1, 0.25])
    cfg = RobodynoArmConfig(continuous_feedback=False)
    with RobodynoArmController(cfg, transport_factory=factory) as ctrl:
        ctrl.enable()
        for m in created["motors"]:
            m.vel = 0.5
            m.torque = 1.0
        obs = ctrl.read_observation()
        assert np.allclose(obs.joint_position, [0.1, -0.2, 0.0, -0.1, 0.1, -0.25])
        assert np.allclose(obs.joint_velocity, [0.5, -0.5, 0.5, -0.5, 0.5, -0.5])
        assert np.allclose(obs.joint_torque, [1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

        # Command calibrated q = [0, 0, 0, 0, 0, 0] -> motor receives SET_ABS_POS(zero_abs_pos)
        obs_zero = ctrl.send_command([0.0] * 6)
        assert np.allclose(obs_zero.joint_position, 0.0)
        assert np.allclose(
            [m.commands[-1][1] for m in created["motors"]],
            [5.1, 4.9, 5.0, 5.2, 4.8, 5.0],
        )
        assert all(m.commands[-1][0] == "abs_pos" for m in created["motors"])
