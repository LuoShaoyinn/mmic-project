# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["cadquery>=2.5", "trimesh", "numpy", "scipy", "networkx"]
# ///
"""Build the ball spoon that replaces the gripper on the J6 output flange.

One set of dimensions (the constants below) produces four files that must agree:

- ``assets/robodyno_arm/print/spoon_print.stl``: millimetres, lying on its flat back, ready to slice.
- ``assets/robodyno_arm/print/spoon.step``: the same part in the ``ee_link`` frame (mm), for editing in CAD.
- ``assets/robodyno_arm/meshes/spoon.stl``: metres, in the ``ee_link`` frame, visual mesh for the URDF.
- ``assets/robodyno_arm/robodyno_arm_spoon.urdf``: ``robodyno_arm.urdf`` plus ``spoon_link`` and the
  empty link ``spoon_ball`` at the centre of the seated ball.

Frame: origin at the centre of the flange face, +z out along the J6 axis, the bowl opens to +x.

The bowl's collision shape is a set of boxes tangent to the bowl's inner sphere. A single mesh would be
replaced by its convex hull in the simulator, which closes the bowl, so the ball could not sit in it.

Run with ``uv run src/scripts/throw/make_spoon.py`` (cadquery has no wheel for the project's Python 3.14).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import cadquery as cq
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

# Ball and bowl (mm, degrees)
BALL_R = 20.0  # 40 mm table tennis ball
BOWL_R = 20.6  # inner sphere: 0.6 mm more than the ball, for print tolerance
SEAT_R = 5.0  # floor hole; the ball rests on its edge, so it always sits in the same place
RIM_DEG = 60.0  # rim height as the angle from the bowl's bottom; see docs/throw-spoon.md
RIM_WALL = 2.5
REACH = 150.0  # flange face to ball centre, along the J6 axis
FLOOR = 3.0

# Flange interface, measured from the arm's CAD: M2.5 inserts, 5 mm deep, on a 20 x 20 mm square
FLANGE_R = 20.0
BOLT_XY = 10.0
BOLT_D = 2.9
HEAD_D = 5.6
PLATE_T = 6.0
HEAD_DEPTH = 2.0  # leaves 4 mm under the head: an M2.5x8 screw goes 4 mm into the insert

HANDLE_W = 12.0
PLA_DENSITY = 1240.0  # kg/m^3, solid part; weigh the print and correct the URDF mass if it matters

# Sphere centre such that the seated ball's centre is at x = 0, on the J6 axis
BOWL_X = math.sqrt(BOWL_R**2 - SEAT_R**2) - math.sqrt(BALL_R**2 - SEAT_R**2)
RIM_X = BOWL_X - BOWL_R * math.cos(math.radians(RIM_DEG))
RIM_R = BOWL_R * math.sin(math.radians(RIM_DEG))
BACK_X = BOWL_X - BOWL_R - FLOOR  # flat back, on the print bed

# Collision boxes
SEGMENTS = 12
WALL = 3.0

ASSETS = Path(__file__).resolve().parents[3] / "assets" / "robodyno_arm"


def build_spoon() -> cq.Workplane:
    """Return the spoon as one solid in the ee_link frame (mm)."""
    # Base plate: flange circle on top, straight sides down to the bed so nothing overhangs.
    plate = cq.Workplane("XY").circle(FLANGE_R).extrude(PLATE_T)
    plate = plate.union(
        cq.Workplane("XY").center(BACK_X / 2, 0).rect(-BACK_X, 2 * FLANGE_R).extrude(PLATE_T)
    )

    # Handle with a gusset at the plate; narrow enough to leave the four screw heads reachable.
    handle_top = RIM_X - 2.5
    side = [
        (BACK_X, 0.0),
        (BACK_X, REACH),
        (handle_top, REACH),
        (handle_top + 4.0, 34.0),
        (14.0, PLATE_T),
        (14.0, 0.0),
    ]
    handle = cq.Workplane("XZ").polyline(side).close().extrude(HANDLE_W / 2, both=True)

    # Bowl: outer shape widens at 45 degrees from the bed, so it prints without supports.
    outer_r = RIM_R + RIM_WALL
    foot_r = outer_r - 8.0
    profile = [(BACK_X, 0.0), (BACK_X, foot_r), (BACK_X + 8.0, outer_r), (RIM_X, outer_r), (RIM_X, 0.0)]
    bowl = (
        cq.Workplane("XY").polyline(profile).close().revolve(360, (0, 0, 0), (1, 0, 0)).translate((0, 0, REACH))
    )

    body = plate.union(handle).union(bowl)
    body = body.cut(cq.Workplane("XY").sphere(BOWL_R).translate((BOWL_X, 0, REACH)))
    body = body.cut(
        cq.Workplane("YZ").workplane(offset=BACK_X - 1).center(0, REACH).circle(SEAT_R).extrude(FLOOR + 6)
    )
    bolts = [(sx * BOLT_XY, sy * BOLT_XY) for sx in (-1, 1) for sy in (-1, 1)]
    body = body.cut(cq.Workplane("XY").workplane(offset=-1).pushPoints(bolts).circle(BOLT_D / 2).extrude(PLATE_T + 2))
    body = body.cut(
        cq.Workplane("XY").workplane(offset=PLATE_T - HEAD_DEPTH).pushPoints(bolts).circle(HEAD_D / 2).extrude(20)
    )
    if not body.val().isValid():
        raise RuntimeError("invalid solid; check the dimensions at the top of this file")
    return body


def to_mesh(body: cq.Workplane, tolerance: float, angle: float) -> trimesh.Trimesh:
    """Triangulate the solid (mm)."""
    vertices, faces = body.val().tessellate(tolerance, angle)
    mesh = trimesh.Trimesh(np.array([v.toTuple() for v in vertices]), np.array(faces), process=True)
    mesh.merge_vertices(digits_vertex=5)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.fix_normals()
    return mesh


def collision_boxes() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Return (name, size, centre, rpy) in mm / rad. Every box stays outside the bowl's inner sphere."""
    boxes = [
        ("plate", (FLANGE_R - BACK_X, 2 * FLANGE_R, PLATE_T), ((FLANGE_R + BACK_X) / 2, 0, PLATE_T / 2), (0, 0, 0)),
        (
            "handle",
            (RIM_X - 1.0 - BACK_X, HANDLE_W, REACH - RIM_R - PLATE_T),
            ((RIM_X - 1.0 + BACK_X) / 2, 0, (REACH - RIM_R + PLATE_T) / 2),
            (0, 0, 0),
        ),
        # The ball rests on this flat box at exactly the height of the real seat.
        ("bowl_floor", (WALL, 2 * SEAT_R, 2 * SEAT_R), (-BALL_R - WALL / 2, 0, REACH), (0, 0, 0)),
    ]
    centre = np.array([BOWL_X, 0.0, REACH])
    start = math.asin(SEAT_R / BOWL_R)
    edges = np.linspace(start, math.radians(RIM_DEG), 3)
    half_seg = math.pi / SEGMENTS
    for ring, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        width = 2 * BOWL_R * math.sin(hi) * math.tan(half_seg)
        for k in range(SEGMENTS):
            az = 2 * math.pi * k / SEGMENTS
            radial = np.array([0.0, math.cos(az), math.sin(az)])
            normal = -math.cos(mid) * np.array([1.0, 0, 0]) + math.sin(mid) * radial  # outward
            polar = math.sin(mid) * np.array([1.0, 0, 0]) + math.cos(mid) * radial
            frame = np.column_stack([normal, np.cross(polar, normal), polar])
            boxes.append(
                (
                    f"bowl_{ring}_{k:02d}",
                    (WALL, width, 2 * BOWL_R * math.tan(half)),
                    centre + normal * (BOWL_R + WALL / 2),
                    Rotation.from_matrix(frame).as_euler("xyz"),
                )
            )
    return [(n, np.asarray(s, float), np.asarray(c, float), np.asarray(r, float)) for n, s, c, r in boxes]


def _fmt(values: np.ndarray) -> str:
    return " ".join(f"{v:.6f}" for v in np.asarray(values) + 0.0)


def write_urdf(mesh: trimesh.Trimesh, source: Path, target: Path) -> None:
    """Copy the bare-arm URDF and add the spoon to ee_link."""
    tree = ET.parse(source)
    robot = tree.getroot()

    ET.SubElement(ET.SubElement(robot, "material", name="spoon_orange"), "color", rgba="0.95 0.50 0.15 1.0")
    link = ET.SubElement(robot, "link", name="spoon_link")
    solid = mesh.copy()
    solid.apply_scale(0.001)
    solid.density = PLA_DENSITY
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=_fmt(solid.center_mass), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{solid.mass:.5f}")
    i = solid.moment_inertia
    ET.SubElement(
        inertial,
        "inertia",
        **{k: f"{v:.6e}" for k, v in zip(("ixx", "ixy", "ixz", "iyy", "iyz", "izz"), i[np.triu_indices(3)])},
    )
    visual = ET.SubElement(link, "visual")
    ET.SubElement(visual, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename="meshes/spoon.stl")
    ET.SubElement(visual, "material", name="spoon_orange")
    for name, size, centre, rpy in collision_boxes():
        collision = ET.SubElement(link, "collision", name=name)
        ET.SubElement(collision, "origin", xyz=_fmt(centre / 1000), rpy=_fmt(rpy))
        ET.SubElement(ET.SubElement(collision, "geometry"), "box", size=_fmt(size / 1000))

    ball = ET.SubElement(robot, "link", name="spoon_ball")
    inertial = ET.SubElement(ball, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value="0.0001")
    ET.SubElement(inertial, "inertia", ixx="1e-8", ixy="0", ixz="0", iyy="1e-8", iyz="0", izz="1e-8")

    for name, parent, child, xyz in (
        ("spoon_mount", "ee_link", "spoon_link", (0, 0, 0)),
        ("spoon_ball_fixed", "spoon_link", "spoon_ball", (0, 0, REACH / 1000)),
    ):
        joint = ET.SubElement(robot, "joint", name=name, type="fixed")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "origin", xyz=_fmt(np.array(xyz, float)), rpy="0 0 0")

    ET.indent(tree, space="  ")
    tree.write(target, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets", type=Path, default=ASSETS, help="robodyno_arm asset folder to write into")
    args = parser.parse_args()
    for sub in ("print", "meshes"):
        (args.assets / sub).mkdir(parents=True, exist_ok=True)

    body = build_spoon()
    if len(body.solids().vals()) != 1:
        raise RuntimeError("the spoon must be one solid")
    coarse = to_mesh(body, 0.08, 0.3)  # before the fine one: OCC reuses a finer triangulation
    fine = to_mesh(body, 0.02, 0.1)
    for mesh in (fine, coarse):
        if not mesh.is_watertight:
            raise RuntimeError("mesh is not watertight")

    printable = fine.copy()  # turn the flat back (-x) down onto z = 0, handle along +x
    printable.apply_transform(trimesh.transformations.euler_matrix(0, -math.pi / 2, 0))
    printable.apply_translation(-np.array([*printable.bounds.mean(axis=0)[:2], printable.bounds[0][2]]))
    printable.export(args.assets / "print" / "spoon_print.stl")

    cq.exporters.export(body, str(args.assets / "print" / "spoon.step"))

    visual = coarse.copy()
    visual.apply_scale(0.001)
    visual.export(args.assets / "meshes" / "spoon.stl")
    write_urdf(fine, ASSETS / "robodyno_arm.urdf", args.assets / "robodyno_arm_spoon.urdf")

    size = np.ptp(printable.bounds, axis=0)
    print(f"print size {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm, {len(printable.faces)} triangles")
    print(f"volume {fine.volume / 1000:.1f} cm3, {fine.volume * PLA_DENSITY * 1e-6:.1f} g if printed solid in PLA")
    print(f"bowl depth {RIM_X - (BOWL_X - BOWL_R):.1f} mm, rim opening {2 * RIM_R:.1f} mm")


if __name__ == "__main__":
    main()
