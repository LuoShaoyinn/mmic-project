# Throw task: actuator system identification

The throwing task depends on how closely the simulated joints follow the same
commands as the real ones. `src/scripts/throw/sysid_record.py` records that
response on the real arm. A fitting script (next step) then tunes the Genesis
joint model to match.

## What the script does

- It uses the pose the arm is in when it starts. Every joint holds in Robodyno
  **position mode**, and the joints under test are commanded with
  `set_abs_pos(pos, vel_ff)` at 200 Hz.
- Each tick it sends one command and reads `get_feedback()`. It logs the commanded
  position and velocity, plus the measured position, velocity and torque, with
  timestamps.
- Angles follow the calibration convention, `q = dir * (abs_pos - zero_abs_pos)`
  from `~/calibration.yaml`.

| Experiment | Joints | Motion | Duration |
|---|---|---|---|
| `steps` | all | ±0.15 rad and ±0.075 rad steps, 1 s each | 9 s |
| `chirp` | all | sine sweep 0.2→4 Hz, ±0.15 rad, peak speed ≤ 2.5 rad/s | 16 s |
| `fast` | J2, J3, J4 | minimum-jerk 0→±0.6 rad, peak speed 1.5/3/5/7 rad/s | 20 s |
| gripper (`--gripper`) | 0x1A | +30 motor-rad step and back | 4 s |

The full run takes about 4 minutes. During the tests the current limit is 10 A
and the velocity limit is 8 rad/s. If an experiment would cross a URDF joint limit,
it is skipped and reported. If the start angles are outside the URDF limits, the run
stops before anything moves, because the absolute positions or the calibration are
wrong.

## Previewing the motion

`src/scripts/throw/sysid_preview.py` plays the same excitations in MuJoCo and writes a
video, a picture of every joint's extreme poses and `stats.json` to
`run-logs/sysid_preview/<timestamp>/`. It accepts the same options as
`sysid_record.py`, so preview any changed settings first. The video shows the commanded
motion. `stats.json` also compares the torque each test needs with the torque available
at `--current-limit`.

With the defaults, J2 needs more torque than it has in the 3, 5 and 7 rad/s fast moves
and in the upper part of the chirp, so it may swing well past the commanded range.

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
3. Record the data (about 4 minutes):
   ```sh
   python src/scripts/throw/sysid_record.py --gripper
   ```
   Useful options:
   - `--joints 2,3`: test only some joints.
   - `--experiments chirp`: run only some experiments.
   - `--fast-speeds 1.5,3`: lower the fast-test speeds.
4. Release the arm:
   ```sh
   python src/scripts/robodyno/save_unload.py
   ```

When the run finishes, the arm holds its start pose. On Ctrl-C or an error, every
joint freezes where it is.

## Output

Each run writes a new folder, `run-logs/sysid/<YYYYmmdd_HHMMSS>/` (git-ignored):

- `meta.json` holds the arguments, the calibration, the start pose, each motor's
  type, reduction, PID and limits, and a per-experiment summary: RMS tracking error,
  peak speed and torque, a rough delay from cross-correlation, CAN timeouts, late
  ticks, and the drift check between the incremental and absolute positions.
- `j<k>_<kind>.npz` and `gripper_step.npz` hold the arrays `t_cmd`, `t_meas`,
  `q_cmd`, `qd_cmd`, `q_meas`, `qd_meas` and `tau_meas`, plus `meta_json`.

`--fake` runs the whole script against simulated motors (no CAN), and
`tests/test_sysid_record.py` covers it.
