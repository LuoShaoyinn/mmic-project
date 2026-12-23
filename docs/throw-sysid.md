# Throw task: actuator system identification

The throwing task depends on how closely the simulated joints follow the same
commands as the real ones. `src/scripts/throw/sysid_record.py` records that
response on the real arm. A fitting script (next step) then tunes the Genesis
joint model to match.

## What the script does

- The end effector follows a smooth closed 3D curve in front of the arm while its
  orientation wobbles. All six joints move together, and each covers 56° to 110°.
- The joint angles come from the existing IK, `SerialUrdfKinematics.solve_ik_step` in
  `src/scripts/robodyno/tcp_teleop_tui.py`. The path is defined in
  `src/scripts/throw/tcp_traj.py`.
- Every joint is in Robodyno **position filter mode** (bandwidth 50), where the motor
  smooths the targets between ticks. Each tick (100 Hz) sends `set_abs_pos(pos, vel_ff)`
  to all six joints, then reads `get_feedback()` from all six.
- Angles follow the calibration convention, `q = dir * (abs_pos - zero_abs_pos)`
  from `~/calibration.yaml`.

| Segment | Motion | Fastest joint | Duration |
|---|---|---|---|
| `approach` | upright zero to the start of the path | 0.5 rad/s | 7 s |
| `lap1` | the path | 0.3 rad/s | 40 s |
| `lap2` | the same path | 0.6 rad/s | 20 s |
| `lap3` | the same path | 1.0 rad/s | 13 s |
| `return` | back to the upright zero | 0.5 rad/s | 7 s |
| gripper (`--gripper`) | 0x1A, +30 motor-rad step and back | | 4 s |

The full run takes about 1.5 minutes. The same path at three speeds separates friction
from inertia in the fit.

`--max-joint-speed` (default 1.0 rad/s) scales the laps. The motors' own velocity limit
is set to `--vel-limit` (1.5 rad/s) and the current limit to 10 A. The target is looked up
by wall-clock time, so a slow CAN bus gives fewer samples but never a faster motion.

If the start angles or the path are outside the URDF limits, the run stops before
anything moves. Start angles outside the limits mean that the absolute positions or the
calibration are wrong.

These speeds are far below a throw. The fit covers friction, gravity, inertia and
tracking lag, but not how the motors behave near their speed and torque limits.

## Previewing the motion

`src/scripts/throw/sysid_preview.py` plays the same trajectory in MuJoCo and writes a
real-time video, a picture of the path and `stats.json` to
`run-logs/sysid_preview/<timestamp>/`. It accepts the same options as
`sysid_record.py`, so preview any changed settings first. The video shows the commanded
motion. `stats.json` also compares the torque each segment needs with the torque available
at `--current-limit`.

With the defaults, starting from the upright zero, the lowest point of the moving links is
14 cm above the base plane and they stay within 42 cm of the base axis.

## Running it on the arm PC

Use the same Python environment as `tcp_teleop_tui.py`, which needs `numpy` and
`robodyno`.

1. Power the arm and wait about a minute. Right after power-up, `abs_pos` can be
   garbage.
2. Clear about 0.5 m around the arm, then move it to the URDF zero, which is
   upright:
   ```sh
   python src/scripts/robodyno/soft_load_zero.py
   ```
3. Record the data (about 1.5 minutes):
   ```sh
   python src/scripts/throw/sysid_record.py --gripper
   ```
   Useful options:
   - `--max-joint-speed 0.5`: slow every lap down.
   - `--lap-scales 0.3`: run only the slowest lap.
4. Release the arm:
   ```sh
   python src/scripts/robodyno/save_unload.py
   ```

When the run finishes, the arm holds its start pose. On Ctrl-C or an error, every
joint freezes where it is.

## Recorded data

[data/sysid/](../data/sysid/README.md) holds the real run to fit and explains its format.

## Checking a run

```sh
python src/scripts/throw/sysid_check.py
```

This prints a report on the newest run: the control rate that was really reached and, for
each joint, the tracking error, lag, peak torque and shaking (measured motion above 5 Hz,
with its main frequency). Pass run folders as arguments to compare runs.

### Why filter mode

The first real runs (2026-12-23) used plain position mode and shook. The loop held 100 Hz
with no lost frames, so the bus was not the cause. The motors' position gain is 100, so they
finish each 10 ms target step almost within the tick and start and stop 100 times a second.
Peak torque on the fastest lap, same path and rate:

| Joint | Position mode | Filter mode (50) | Needed by the model |
|---|---|---|---|
| J1 | 5.4 Nm | 1.8 Nm | 0.2 Nm |
| J2 | 10.6 Nm | 8.1 Nm | 7.3 Nm |
| J3 | 10.7 Nm | 5.1 Nm | 4.7 Nm |
| J4 | 10.2 Nm | 1.8 Nm | 1.2 Nm |

The tracking lag stayed at 6 to 7 ms. A higher rate alone would not fix this: reading all
six joints takes 4.3 ms, which caps the loop at about 200 Hz. Anything that streams targets
to this arm, including the throw, should use filter mode.

## Output

Each run writes a new folder, `run-logs/sysid/<YYYYmmdd_HHMMSS>/` (git-ignored):

- `meta.json` holds the arguments, the path, the calibration, the start pose, each motor's
  type, reduction, PID and limits, and a summary per segment. The summary gives the bus
  timing (tick length, late ticks) and, for each joint, the tracking error, tracking lag,
  peak speed and torque, CAN timeouts, and the drift between the incremental and absolute
  positions.
- `approach.npz`, `lap1.npz` to `lap3.npz`, `return.npz` and `gripper_step.npz` hold
  `t_cmd` with one value per tick, and `t_meas`, `q_cmd`, `qd_cmd`, `q_meas`, `qd_meas`
  and `tau_meas` with one row per tick and one column per joint, plus `meta_json`.

`--fake` runs the whole script against simulated motors (no CAN), and
`tests/test_sysid_record.py` covers it.
