"""Tests for src/scripts/throw: tcp_traj.py, sysid_record.py (--fake run) and sysid_check.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look the module up while the class is built
    spec.loader.exec_module(mod)
    return mod


sysid = _load("sysid_record", "src/scripts/throw/sysid_record.py")
traj = sys.modules["tcp_traj"]
check = _load("sysid_check", "src/scripts/throw/sysid_check.py")
RATE = 100.0


@pytest.fixture(scope="module")
def plan():
    return traj.build_all(np.zeros(6), 1.0, [0.3, 0.6, 1.0], 0.5, RATE)


def test_no_joint_exceeds_the_speed_limit(plan):
    segs, _ = plan
    assert [s.name for s in segs] == ["approach", "lap1", "lap2", "lap3", "return"]
    peaks = [np.abs(s.qd).max() for s in segs]
    assert peaks[1:4] == pytest.approx([0.3, 0.6, 1.0], rel=0.01)
    assert max(peaks[0], peaks[-1]) <= 0.5 * 1.001
    for s in segs:  # the positions themselves, not only the feed-forward, respect the limit
        assert np.abs(np.diff(s.q, axis=0) / np.diff(s.t)[:, None]).max() <= 1.01


def test_plan_is_continuous_and_at_rest_between_segments(plan):
    segs, _ = plan
    assert np.allclose(segs[0].q[0], 0) and np.allclose(segs[-1].q[-1], 0)
    for a, b in zip(segs[:-1], segs[1:]):
        assert np.allclose(a.q[-1], b.q[0], atol=1e-4)
    for s in segs:
        assert np.allclose(s.qd[[0, -1]], 0, atol=1e-9)
        assert np.abs(np.gradient(s.q, s.t, axis=0) - s.qd).max() < 0.03


def test_joint_path_follows_the_requested_tcp_path(plan):
    _, path = plan
    kin = traj.load_kinematics()
    for i in range(0, path.theta.size, 40):
        assert np.allclose(kin.fk_and_jacobian(path.q[i])[0][:3, 3], path.ee[i], atol=1e-5)
    assert (path.q > kin.lower + 0.1).all() and (path.q < kin.upper - 0.1).all()
    assert np.degrees(np.ptp(path.q, axis=0)).min() > 30  # every joint is excited


def test_load_calibration_reads_tui_file_with_dirs(tmp_path):
    tui = _load("calibrate_zero_tui", "src/scripts/robodyno/calibrate_zero_tui.py")
    path = tmp_path / "calibration.yaml"
    ids = [0x10, 0x11, 0x12, 0x13, 0x14, 0x15]
    zeros = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6]
    dirs = [1, -1, 1, -1, 1, 1]
    tui._save_calibration_yaml(path, None, ids, zeros, dirs)
    got_ids, got_zeros, got_dirs = sysid.load_calibration(path)
    assert got_ids == ids and got_dirs == dirs
    assert np.allclose(got_zeros, zeros)


def test_joint_limits_come_from_urdf():
    limits = sysid.load_joint_limits(sysid.DEFAULT_URDF)
    assert len(limits) == 6
    assert limits[1] == pytest.approx((-2.09439, 2.09439))


def test_vel_limit_must_leave_headroom():
    with pytest.raises(SystemExit):
        sysid._parse_args(["--max-joint-speed", "2", "--vel-limit", "1.5"])


def test_shake_measures_the_vibration_not_the_motion():
    t = np.arange(0, 12, 0.01)
    rms, freq = check.shake(t, np.sin(2 * np.pi * 0.3 * t) + 0.1 * np.sin(2 * np.pi * 20 * t), 5.0)
    assert rms == pytest.approx(0.1 / np.sqrt(2), rel=0.02) and freq == pytest.approx(20, abs=0.1)


def test_fake_run_writes_data_and_meta(tmp_path, capsys):
    rc = sysid.main([
        # 2 rad/s: at 4 rad/s the lap needs ~31 rad/s^2, more than the fake joints can do (11.5).
        "--fake", "--max-joint-speed", "2", "--lap-scales", "1", "--move-speed", "2", "--vel-limit", "3",
        "--gripper", "--gripper-hold", "0.3",
        "--calibration", str(tmp_path / "missing.yaml"), "--out-dir", str(tmp_path / "out"),
    ])
    assert rc == 0
    (run_dir,) = list((tmp_path / "out").iterdir())
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["completed"] and meta["fake"]
    assert set(meta["summaries"]) == {"approach", "lap1", "return", "gripper_step"}
    data = np.load(run_dir / "lap1.npz")
    assert data["q_cmd"].shape == data["q_meas"].shape == data["t_meas"].shape == (data["t_cmd"].size, 6)
    assert np.isfinite(data["q_meas"]).all()
    # Signs, zeros and the incremental->abs offset are right only if all joints track the command.
    joints = meta["summaries"]["lap1"]["joints"].values()
    assert max(j["max_err_deg"] for j in joints) < 4
    assert all(0 < j["lag_ms"] < 40 for j in joints)
    drift = [j["inc_offset_drift_deg"] for j in joints]
    assert np.abs(drift).max() < 0.2  # the fake joints may still be settling between the two reads
    back = np.load(run_dir / "return.npz")
    assert np.allclose(back["q_cmd"][-1], meta["q_start"], atol=1e-6)
    capsys.readouterr()
    check.report(run_dir, 5.0)
    text = capsys.readouterr().out
    assert "-- lap1:" in text and text.count("j6: err") == 3
