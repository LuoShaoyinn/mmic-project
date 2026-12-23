# Actuator identification data (real arm)

`20261223_105849/` is the run to fit: three laps of the same end-effector path with all six
joints moving, gripper mounted and empty. It was recorded by
`src/scripts/throw/sysid_record.py`; see [docs/throw-sysid.md](../../docs/throw-sysid.md).
The fit itself has not been done yet.

| File | Content | Fastest joint | Length |
|---|---|---|---|
| `lap1.npz` | the path | 0.3 rad/s | 39.9 s |
| `lap2.npz` | the same path | 0.6 rad/s | 20.4 s |
| `lap3.npz` | the same path | 1.0 rad/s | 12.7 s |
| `approach.npz`, `return.npz` | upright zero to the path and back | 0.5 rad/s | 6.6 s each |
| `meta.json` | calibration, motor type and PID, settings, per-joint summary | | |

The loop ran at a steady 100 Hz with no lost readings.

## Arrays

Rows are ticks and columns are J1 to J6. Angles are URDF joint angles
(`q = dir * (abs_pos - zero_abs_pos)` is already applied), in rad, rad/s and Nm.

| Name | Shape | Meaning |
|---|---|---|
| `t_cmd` | (n,) | time the commands of this tick were sent, s |
| `q_cmd`, `qd_cmd` | (n, 6) | commanded position and feed-forward velocity |
| `t_meas` | (n, 6) | time each joint's feedback arrived, s |
| `q_meas`, `qd_meas`, `tau_meas` | (n, 6) | feedback as reported by the motor |

```python
import numpy as np
d = np.load("data/sysid/20261223_105849/lap2.npz")
j = 1  # J2
q_cmd = np.interp(d["t_meas"][:, j], d["t_cmd"], d["q_cmd"][:, j])  # command at the reading times
print(np.degrees(np.abs(q_cmd - d["q_meas"][:, j]).max()))  # largest tracking error, deg
```

`python src/scripts/throw/sysid_check.py data/sysid/20261223_105849` prints a summary.

## For the fit

- **Suggested split:** fit on laps 1 and 3, validate on lap 2.
- **Controller:** position filter mode, bandwidth 50, position gain 100. The rest of the PID
  is in `meta.json`. The tracking lag is 5 to 8 ms on every joint.
- **Limits during the run:** 10 A and 1.5 rad/s, from `args`. The limits listed per motor in
  `meta.json` (6 A, 0.5 rad/s) are the ones read before the run started.
- **The URDF masses do not explain all the torque:** on the laps J1 peaks at 1.7 to 2.4 Nm,
  while the masses need only about 0.2 Nm. The rest is probably mostly friction, plus rotor
  inertia, which the URDF does not include, and some ripple.
- **Timing:** the joints are read one after another, 4.3 ms from the command to the last
  reading. Use the per-joint `t_meas`, not `t_cmd`.
- **Not covered:** speeds above 1 rad/s, torque or speed saturation, and the gripper. A throw
  is faster than this, so expect to correct it with real throws.
