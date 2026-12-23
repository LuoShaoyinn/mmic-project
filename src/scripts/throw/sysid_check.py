#!/usr/bin/env python3
"""Print a short text report on sysid_record.py runs: loop timing, tracking and shaking.

    python3 src/scripts/throw/sysid_check.py                # newest run
    python3 src/scripts/throw/sysid_check.py RUN [RUN ...]  # these run folders

Per joint: rms error and lag against the command, peak torque, and "shake", the rms of
the measured velocity above --cutoff Hz together with its strongest frequency. Feedback is
read once per command tick, so shaking at the command rate itself (or its multiples) is
aliased and does not show up here; a joint that shakes audibly but reports a small shake
points to exactly that. Reads only files; needs numpy, no CAN.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[3] / "run-logs" / "sysid"


def shake(t: np.ndarray, x: np.ndarray, cutoff: float) -> tuple[float, float]:
    """(rms above cutoff Hz, strongest frequency above cutoff) of x on a uniform grid."""
    dt = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1], dt)
    y = np.interp(grid, t, x)
    y = (y - y.mean()) * np.hanning(y.size)
    spec, freq = np.abs(np.fft.rfft(y)) ** 2, np.fft.rfftfreq(y.size, dt)
    high = freq >= cutoff
    if not high.any():
        return 0.0, 0.0
    # Parseval, with the Hann window's mean square (3/8) divided out.
    return float(np.sqrt(2 * spec[high].sum() / y.size**2 / 0.375)), float(freq[high][np.argmax(spec[high])])


def report(run: Path, cutoff: float) -> None:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    args = meta["args"]
    mode = args["mode"] + (f" (bandwidth {args['bandwidth']:g})" if args["mode"] == "filter" else "")
    print(f"=== {run.name}  completed={meta['completed']}  fake={meta['fake']}  mode={mode}  asked {args['rate']:g} Hz")
    if "error" in meta:
        print(f"error: {meta['error']}")
    for mid, m in meta.get("motors", {}).items():
        print(f"{mid}: {m['type']} fw {m['fw_ver']} reduction {m['reduction']} pid {m['pid']} "
              f"limits {m['vel_limit']} rad/s {m['current_limit']} A  {m['temperature']} C")
    for name in meta["summaries"]:  # in the order they were run
        path = run / f"{name}.npz"
        if name.startswith("gripper") or not path.exists():
            continue
        d = np.load(path)
        t, tm = d["t_cmd"], d["t_meas"]
        dt = np.diff(t) * 1e3
        print(f"-- {path.stem}: {t.size} ticks in {t[-1]:.1f} s = {t.size / t[-1]:.0f} Hz | dt ms median {np.median(dt):.1f} "
              f"p95 {np.percentile(dt, 95):.1f} max {dt.max():.1f} | read all {np.median(tm[:, -1] - t) * 1e3:.1f} ms")
        for k in range(tm.shape[1]):
            ok = np.isfinite(d["q_meas"][:, k])
            if ok.sum() < 20:
                print(f"   j{k + 1}: only {ok.sum()} readings")
                continue
            tk = tm[ok, k]
            err = np.interp(tk, t, d["q_cmd"][:, k]) - d["q_meas"][ok, k]
            v = np.interp(tk, t, d["qd_cmd"][:, k])
            lag = np.dot(err, v) / max(np.dot(v, v), 1e-12) * 1e3
            rms, freq = shake(tk, d["qd_meas"][ok, k], cutoff)
            tau_rms, tau_freq = shake(tk, d["tau_meas"][ok, k], cutoff)
            print(f"   j{k + 1}: err {np.degrees(np.sqrt(np.mean(err**2))):5.2f} deg  lag {lag:5.0f} ms  "
                  f"qd peak {np.abs(v).max():.2f}  shake {rms:.3f} rad/s @ {freq:4.1f} Hz  "
                  f"tau peak {np.abs(d['tau_meas'][ok, k]).max():5.2f}  shake {tau_rms:.2f} Nm @ {tau_freq:4.1f} Hz  lost {(~ok).sum()}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="*", type=Path, help="Run folders (default: the newest in run-logs/sysid)")
    p.add_argument("--cutoff", type=float, default=5.0, help="Count motion above this frequency as shaking, Hz (default: 5)")
    args = p.parse_args()
    runs = args.runs or sorted(d for d in RUNS.glob("*") if (d / "meta.json").exists())[-1:]
    if not runs:
        raise SystemExit(f"No runs in {RUNS}")
    for run in runs:
        report(run, args.cutoff)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
