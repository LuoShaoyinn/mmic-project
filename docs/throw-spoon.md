# Ball spoon

A 3D-printed spoon that replaces the gripper. It carries a 40 mm table tennis ball and never opens: the
arm swings, brakes, and the ball flies out of the bowl. The arm's motion sets the release, not the gripper.

| File | Use |
| --- | --- |
| `assets/robodyno_arm/print/spoon_print.stl` | print this (millimetres, already lying on its flat back) |
| `assets/robodyno_arm/print/spoon.step` | the same part for editing in CAD |
| `assets/robodyno_arm/robodyno_arm_spoon.urdf` | arm + spoon for simulation |
| `assets/robodyno_arm/meshes/spoon.stl` | visual mesh used by that URDF (metres) |
| `src/scripts/throw/make_spoon.py` | generates all four; change dimensions at its top |

## Print and mount

- 170 x 41 x 43 mm. Print it as it lies in the file, bowl up, **no supports**. PLA or PETG, 0.2 mm layers,
  4 walls, 40% infill or more.
- Four **M2.5 x 8** cap screws (2 mm hex key) into the threaded inserts on the J6 output face: a
  20 x 20 mm square, inserts 5 mm deep. Do not use longer screws than M2.5 x 9.
- Mounting direction: at the arm's zero pose the bowl must face **straight up**. That matches the URDF.

The bolt pattern comes from the arm's CAD and from `link6.stl`; it has not been checked on the real arm.

## Simulation

`spoon_ball` is an empty link at the centre of the seated ball, 150 mm past the flange on the J6 axis.
Genesis merges fixed links by default, so ask it to keep that one:

```python
arm = scene.add_entity(
    gs.morphs.URDF(
        file="assets/robodyno_arm/robodyno_arm_spoon.urdf", fixed=True, links_to_keep=["spoon_ball"]
    )
)
ball = scene.add_entity(
    gs.morphs.Sphere(radius=0.02, pos=(0.0, -0.282, 0.655)),  # just above the bowl at the zero pose
    material=gs.materials.Rigid(rho=80.6, friction=0.3),  # 2.7 g
)
```

For IK on the ball, use `SerialUrdfKinematics(urdf, ee_link="spoon_ball")`.

**Do not use `spoon.stl` as the collision mesh.** Genesis replaces it with its convex hull, which closes
the bowl, and the ball rolls off. The URDF uses 27 small boxes instead (24 of them form the bowl).

The URDF mass, 51 g, is for a solid PLA part. Weigh the print and correct it.

## What was checked

Genesis 1.5.1, CPU, 2 ms steps:

- Ball dropped into the bowl at the zero pose: rests 0.05 mm from `spoon_ball`. With `spoon.stl` as the
  collision mesh it fell to the floor.
- J2-J4 swing at 1.92 rad/s, half the motors' speed limit, braking at 25 rad/s²: the ball left the bowl when the
  arm braked and crossed 0.10 m height 0.73 m from the base (0.72 m expected). This is one simple swing
  with ideal joint control, not the longest possible throw.

Rim height, from a separate MuJoCo swing (0.45 m radius, launch meant to be at 45°, friction 0.3):

| Rim angle | Ball stays in up to a tilt of | Launch angle at 3 m/s, braking 20 m/s² | at 4.3 m/s, braking 40 m/s² |
| --- | --- | --- | --- |
| 40° | 37° | 45.0° | 47.2° |
| 50° | 45° | 44.8° | 45.1° |
| **60°** (used) | 53° | 44.6° | 44.2° |
| 70° | 60° | 43.6° | 42.6° |
| 80° | 68° | 42.6° | 40.9° |

Keep the bowl within about 50° of level whenever the arm is still or moving slowly.
