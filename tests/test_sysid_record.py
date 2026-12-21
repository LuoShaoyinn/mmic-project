"""Tests for src/scripts/throw/sysid_record.py (excitations, calibration parsing, --fake run)."""

from __future__ import annotations

import importlib.util
import json
import math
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
RATE = 200.0


def test_fast_moves_hit_requested_peak_speed_and_return_to_start():
    speeds = [1.5, 3.0, 7.0]
    exc = sysid.make_fast(0.6, speeds, 0.2, RATE)
    assert exc.offset[0] == 0.0 and exc.offset[-1] == 0.0
    assert np.isclose(exc.offset.max(), 0.6) and np.isclose(exc.offset.min(), -0.6)
    # Peak commanded speed equals the fastest requested speed (minimum-jerk sampling).
    assert np.isclose(np.abs(exc.vel).max(), max(speeds), rtol=0.03)
    # Feed-forward velocity is consistent with the position samples.
    numeric = np.gradient(exc.offset, 1 / RATE)
    assert np.max(np.abs(numeric - exc.vel)) < 0.15 * max(speeds)


def test_chirp_respects_speed_cap_and_starts_and_ends_at_zero():
    exc = sysid.make_chirp(0.15, 0.2, 4.0, 10.0, 2.5, RATE)
    assert abs(exc.offset[0]) < 1e-12 and abs(exc.offset[-1]) < 1e-12
    assert np.abs(exc.offset).max() <= 0.15 + 1e-9
    assert np.abs(exc.vel).max() <= 2.5 * 1.05


def test_steps_levels():
    exc = sysid.make_steps(0.2, 0.5, RATE)
    assert exc.offset.size == 9 * 100
    assert set(np.round(np.unique(exc.offset), 6)) == {-0.2, -0.1, 0.0, 0.1, 0.2}
    assert not exc.vel.any()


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


def test_fake_run_writes_data_and_meta(tmp_path):
    rc = sysid.main([
        "--fake", "--joints", "2", "--experiments", "steps", "--step-hold", "0.05",
        "--calibration", str(tmp_path / "missing.yaml"), "--out-dir", str(tmp_path / "out"),
    ])
    assert rc == 0
    (run_dir,) = list((tmp_path / "out").iterdir())
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["completed"] and meta["fake"]
    assert "j2_steps" in meta["summaries"]
    data = np.load(run_dir / "j2_steps.npz")
    assert data["q_cmd"].size == 9 * 10
    assert np.isfinite(data["q_meas"]).all()
    # Measured angle starts at the commanded start pose (incremental->abs offset applied).
    assert math.isclose(data["q_meas"][0], data["q_cmd"][0], abs_tol=1e-3)
    # The fake joint may still be settling between the two reads, hence 0.01 deg.
    assert abs(meta["summaries"]["j2_steps"]["inc_offset_drift_deg"]) < 0.01
