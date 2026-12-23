#!/usr/bin/env python3
"""Preview the sysid_record.py trajectory in MuJoCo before running it on the arm.

Plays back exactly the segments sysid_record.py would send (both call
tcp_traj.build_all; unknown options are forwarded to the recorder's parser) and writes to
<out-dir>/<YYYYmmdd_HHMMSS>/:

  sysid_preview.mp4  the whole run in real time, 3D + side view, with joint speed bars
  range.png          3D / side / top view of the path and the joint ranges
  stats.json         joint ranges, speeds, clearances, torque needed

The video shows the COMMANDED motion (kinematic playback), not a dynamics simulation.
The torque is inverse dynamics on the URDF masses without motor rotor inertia, so it is a
lower bound; compare it with the torque available at --current-limit.

Needs mujoco, numpy, pillow, imageio[ffmpeg]; no robodyno SDK and no arm. The meshes in
assets/ are Git LFS files: without git-lfs, pass --mesh-root <dir containing meshes/*.stl>.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sysid_record as rec  # noqa: E402
import tcp_traj  # noqa: E402

ASSETS = rec.REPO_ROOT / "assets" / "robodyno_arm"
URDF = ASSETS / "robodyno_arm_gripper.urdf"
MESH_CACHE = rec.REPO_ROOT / "run-logs" / "mesh_cache"  # git-ignored
FONTS = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)
# Joint torque per phase ampere: SDK motor constant (8.27/470 Nm/A) times the reduction.
TORQUE_PER_AMP = np.array([65.5] * 4 + [15.203] * 2) * 8.27 / 470.0
# Cameras: (azimuth, elevation) in degrees.
VIEW_3D, VIEW_SIDE, VIEW_TOP = (130, -22), (90, -5), (90, -89)
PANEL_W, PANEL_H = 640, 720
TABLE_H = 330
BLUE, ORANGE, GREY = (0.15, 0.45, 0.90), (0.95, 0.50, 0.05), (0.55, 0.60, 0.66)
INK, MUTED = (20, 24, 30), (70, 78, 88)


def _is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(24).startswith(b"version https://git-lfs")


def load_model(mesh_root: Path | None) -> mujoco.MjModel:
    if mesh_root is None:
        mesh_root = MESH_CACHE if _is_lfs_pointer(ASSETS / "meshes" / "link2.stl") else ASSETS
    if not (mesh_root / "meshes" / "link2.stl").exists():
        raise SystemExit(f"No meshes in {mesh_root}/meshes (run `git lfs pull` or pass --mesh-root)")
    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.compiler.fusestatic = False
    spec.compiler.meshdir = str(mesh_root.resolve())
    spec.visual.global_.offwidth = 2 * PANEL_W
    spec.visual.global_.offheight = 2 * PANEL_H
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.93, 0.94, 0.95], rgb2=[0.84, 0.86, 0.88], width=256, height=256)
    mat = spec.add_material(name="grid", texrepeat=[5, 5], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    # 10 cm checker squares; visual only.
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.1],
                            material="grid", contype=0, conaffinity=0, group=1)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.97, 0.98, 0.99], rgb2=[0.86, 0.89, 0.92], width=256, height=1536)
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.50, 0.50, 0.50]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    model = spec.compile()
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT  # contacts must not enter the torque numbers
    return model


class Arm:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr = np.array([model.joint(f"j{i}").qposadr[0] for i in range(1, 7)])
        self.vadr = np.array([model.joint(f"j{i}").dofadr[0] for i in range(1, 7)])
        self.effort = np.array([model.jnt_actfrcrange[model.joint(f"j{i}").id][1] for i in range(1, 7)])
        self.meshes = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        # Fingertip centre in the gripper frame (fingers point along +y there).
        self.grip = model.body("gripper_base_link").id
        self.pose(np.zeros(6))
        fingers = [g for g in self.meshes if "finger" in model.body(model.geom_bodyid[g]).name]
        pts = np.concatenate([self.vertices(g) for g in fingers])
        local = (pts - self.d.xpos[self.grip]) @ self.d.xmat[self.grip].reshape(3, 3)
        self.tip_local = np.array([0.0, local[:, 1].max(), 0.0])

    def pose(self, q: np.ndarray, d: mujoco.MjData | None = None) -> mujoco.MjData:
        d = d or self.d
        d.qpos[:] = 0
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        return d

    def vertices(self, g: int) -> np.ndarray:
        mid = self.m.geom_dataid[g]
        adr, num = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
        return self.m.mesh_vert[adr : adr + num] @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]

    def tip(self, q: np.ndarray) -> np.ndarray:
        self.pose(q)
        return self.d.xpos[self.grip] + self.d.xmat[self.grip].reshape(3, 3) @ self.tip_local

    def extent(self, q: np.ndarray) -> tuple[float, float]:
        """(largest horizontal distance from the base axis, lowest point of the moving links)."""
        self.pose(q)
        moving = [g for g in self.meshes if self.m.body(self.m.geom_bodyid[g]).name not in ("base_link", "link1")]
        pts = np.concatenate([self.vertices(g) for g in moving])
        return float(np.hypot(pts[:, 0], pts[:, 1]).max()), float(pts[:, 2].min())

    def self_distance(self, q: np.ndarray) -> tuple[float, str]:
        """Smallest gap between links at least two joints apart (convex hulls, so conservative)."""
        self.pose(q)
        order = ["base_link", "link1", "link2", "link3", "link4", "link5", "link6"]
        rank = {n: i for i, n in enumerate(order)}
        rank.update({"gripper_base_link": 6, "gripper_right_finger": 6, "gripper_left_finger": 6})
        best, pair = 1.0, ""
        for i, a in enumerate(self.meshes):
            for b in self.meshes[i + 1 :]:
                na, nb = (self.m.body(self.m.geom_bodyid[g]).name for g in (a, b))
                if abs(rank[na] - rank[nb]) < 2:
                    continue
                dist = mujoco.mj_geomDistance(self.m, self.d, a, b, 1.0, None)
                if dist < best:
                    best, pair = dist, f"{na}-{nb}"
        return float(best), pair

    def torque_needed(self, seg: tcp_traj.Segment) -> np.ndarray:
        """(samples, 6) joint torque that the commanded motion needs."""
        acc = np.gradient(seg.qd, seg.t, axis=0)
        d = mujoco.MjData(self.m)
        out = np.empty_like(seg.q)
        for i in range(seg.t.size):
            d.qpos[self.qadr], d.qvel[self.vadr], d.qacc[self.vadr] = seg.q[i], seg.qd[i], acc[i]
            mujoco.mj_inverse(self.m, d)
            out[i] = d.qfrc_inverse[self.vadr]
        return out


class View:
    def __init__(self, arm: Arm, font_path: str | None) -> None:
        self.arm = arm
        self.r = mujoco.Renderer(arm.m, PANEL_H, PANEL_W, max_geom=4000)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[1] = 1  # visual meshes + floor; collision boxes hidden
        self.ghost = mujoco.MjData(arm.m)
        self.zh = font_path is not None
        self.font = lambda s: ImageFont.truetype(font_path, s) if font_path else ImageFont.load_default(s)

    def panel(self, q: np.ndarray, cam: tuple[float, float], ghosts=(), paths=()) -> np.ndarray:
        c = mujoco.MjvCamera()
        c.lookat[:] = (0.12, 0.0, 0.33)
        c.distance = 1.45
        c.azimuth, c.elevation = cam
        self.arm.pose(q)
        self.r.update_scene(self.arm.d, c, self.opt)
        scn = self.r.scene
        for gq, rgb, alpha in ghosts:
            self.arm.pose(gq, self.ghost)
            start = scn.ngeom
            mujoco.mjv_addGeoms(self.arm.m, self.ghost, self.opt, mujoco.MjvPerturb(),
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
            for i in range(start, scn.ngeom):
                g = scn.geoms[i].objid
                moved = not (np.allclose(self.ghost.geom_xpos[g], self.arm.d.geom_xpos[g], atol=1e-6)
                             and np.allclose(self.ghost.geom_xmat[g], self.arm.d.geom_xmat[g], atol=1e-6))
                scn.geoms[i].rgba[:] = (*rgb, alpha if moved else 0.0)  # links that do not move get no ghost
        for pts, rgb, width in paths:
            for a, b in zip(pts[:-1], pts[1:]):
                if scn.ngeom >= scn.maxgeom:
                    break
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                    np.array([*rgb, 1.0], dtype=np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
                scn.ngeom += 1
        return self.r.render().copy()


def _segment_title(name: str, zh: bool) -> str:
    if not zh:
        return name
    return {"approach": "慢速移到起点", "return": "慢速回到零位"}.get(name, f"第 {name[3:]} 圈")


def _speed_bars(dr: ImageDraw.ImageDraw, view: View, qd: np.ndarray, limit: float) -> None:
    """Joint speeds in the bottom-left corner of the side view (below the arm base)."""
    left, top, width = PANEL_W + 16, 562, 260
    dr.rectangle((left, top, left + 400, PANEL_H - 8), fill=(248, 250, 252))
    label = f"关节速度 rad/s（红线 = 上限 {limit:g}）" if view.zh else f"joint speed rad/s (red = limit {limit:g})"
    dr.text((left + 12, top + 4), label, font=view.font(17), fill=MUTED)
    x0, y0 = left + 48, top + 32
    for k, v in enumerate(np.abs(qd)):
        y = y0 + 19 * k
        dr.text((left + 12, y - 4), f"J{k + 1}", font=view.font(17), fill=INK)
        dr.rectangle((x0, y, x0 + width, y + 11), fill=(214, 219, 225))
        dr.rectangle((x0, y, x0 + width * min(v / limit, 1.1), y + 11), fill=(38, 115, 230))
        dr.text((x0 + width + 34, y - 4), f"{v:.2f}", font=view.font(17), fill=INK)
    dr.line((x0 + width, y0 - 3, x0 + width, y0 + 19 * 5 + 14), fill=(200, 60, 30), width=3)


def _render_frames(job: dict) -> str:
    """Worker: render frames [first, last) of the whole run into job["out"]."""
    import imageio.v2 as imageio

    arm = Arm(load_model(job["mesh_root"]))
    view = View(arm, job["font"])
    segs, starts = job["segments"], job["starts"]
    with imageio.get_writer(job["out"], fps=job["fps"], codec="libx264", quality=7, macro_block_size=8) as w:
        for f in range(job["first"], job["last"]):
            t = f / job["fps"]
            i = int(np.searchsorted(starts, t, side="right")) - 1
            seg = segs[i]
            q, qd = seg.at(t - starts[i])
            paths = [(job["trace"], BLUE, 0.002)]
            im = Image.fromarray(np.hstack([view.panel(q, VIEW_3D, (), paths), view.panel(q, VIEW_SIDE, (), paths)]))
            dr = ImageDraw.Draw(im)
            dr.text((24, 18), _segment_title(seg.name, view.zh), font=view.font(38), fill=INK)
            peak = np.abs(seg.qd).max()
            info = (f"{t - starts[i]:4.1f} / {seg.duration:.1f} s   原速   本段最快关节 {peak:.2f} rad/s" if view.zh
                    else f"{t - starts[i]:4.1f} / {seg.duration:.1f} s   real time   fastest joint {peak:.2f} rad/s")
            dr.text((24, 68), info, font=view.font(24), fill=MUTED)
            _speed_bars(dr, view, qd, job["limit"])
            w.append_data(np.asarray(im))
    return job["out"]


def render_video(out: Path, job: dict, n_frames: int, n_jobs: int) -> None:
    """Render frame ranges in parallel processes, then join them without re-encoding."""
    import imageio_ffmpeg

    edges = np.linspace(0, n_frames, n_jobs + 1).astype(int)
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [{**job, "first": int(a), "last": int(b), "out": f"{tmp}/part{i}.mp4"}
                for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
        with multiprocessing.get_context("spawn").Pool(n_jobs) as pool:
            parts = pool.map(_render_frames, jobs, chunksize=1)
        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-c", "copy", str(out)], check=True)


def draw_range(arm: Arm, view: View, lap: tcp_traj.Segment, trace: np.ndarray, approach: np.ndarray, stats: dict) -> Image.Image:
    """Three views of the path with four poses on it, and the joint table underneath."""
    sheet = Image.new("RGB", (3 * PANEL_W, PANEL_H + TABLE_H), "white")
    dr = ImageDraw.Draw(sheet)
    poses = [lap.q[int(lap.t.size * f)] for f in (0.125, 0.375, 0.625, 0.875)]
    names = ("3D", "侧视", "俯视") if view.zh else ("3D", "side", "top")
    for i, (cam, name) in enumerate(zip((VIEW_3D, VIEW_SIDE, VIEW_TOP), names)):
        img = view.panel(poses[0], cam, [(q, BLUE, 0.18) for q in poses[1:]], [(trace, ORANGE, 0.004), (approach, GREY, 0.002)])
        sheet.paste(Image.fromarray(img), (i * PANEL_W, 0))
        dr.text((i * PANEL_W + 24, 20), name, font=view.font(34), fill=INK)
    note = "橙线：夹爪尖轨迹   灰线：从零位过去的路线   地砖 10 cm" if view.zh else "orange: fingertip path   grey: approach from zero   10 cm tiles"
    dr.text((24, 68), note, font=view.font(20), fill=MUTED)
    heads = ("关节", "轨迹范围", "最高速度 rad/s", "需要力矩 / 可用 N·m") if view.zh else ("joint", "range on path", "top speed rad/s", "torque needed / available Nm")
    xs = (40, 200, 620, 1020)
    for x, h in zip(xs, heads):
        dr.text((x, PANEL_H + 18), h, font=view.font(24), fill=MUTED)
    for k in range(6):
        j = stats["joints"][f"j{k + 1}"]
        row = (f"J{k + 1}", f"{j['lap_range_deg'][0]:+.0f}° ~ {j['lap_range_deg'][1]:+.0f}°", f"{j['peak_speed']:.2f}",
               f"{j['peak_torque_Nm']:.1f} / {j['torque_available_Nm']:.1f}")
        for x, txt in zip(xs, row):
            dr.text((x, PANEL_H + 60 + 42 * k), txt, font=view.font(26), fill=INK)
    return sheet


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="Other options go to sysid_record.py.")
    p.add_argument("--q0", type=rec._float_list, default=[0.0] * 6, help="Start pose in rad (default: URDF zero)")
    p.add_argument("--mesh-root", type=Path, default=None, help="Folder that contains meshes/*.stl")
    p.add_argument("--preview-dir", type=Path, default=rec.REPO_ROOT / "run-logs" / "sysid_preview")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)), help="Render processes")
    p.add_argument("--no-video", action="store_true")
    args, rest = p.parse_known_args()
    ra = rec._parse_args(rest)
    arm = Arm(load_model(args.mesh_root))
    font = next((f for f in FONTS if Path(f).exists()), None)
    q0 = np.array(args.q0, dtype=float)
    segs, _ = tcp_traj.build_all(q0, ra.max_joint_speed, ra.lap_scales, ra.move_speed, ra.rate, urdf=ra.urdf)
    laps = [s for s in segs if s.name.startswith("lap")]
    out = args.preview_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)

    # ---- numbers
    tau_avail = np.minimum(ra.current_limit * TORQUE_PER_AMP, arm.effort)
    tau = {s.name: np.abs(arm.torque_needed(s)).max(axis=0) for s in segs}
    stats: dict = {"q0": q0.tolist(), "max_joint_speed": ra.max_joint_speed, "motor_vel_limit": ra.vel_limit,
                   "current_limit_A": ra.current_limit, "total_s": sum(s.duration for s in segs), "segments": {}, "joints": {}}
    for s in segs:
        tips = np.array([arm.tip(q) for q in s.q])
        stats["segments"][s.name] = {
            "seconds": s.duration, "peak_joint_speed": np.abs(s.qd).max(axis=0).tolist(), "peak_torque_Nm": tau[s.name].tolist(),
            "peak_tip_speed": float(np.linalg.norm(np.gradient(tips, s.t, axis=0), axis=1).max()),
            "tip_min_m": tips.min(axis=0).tolist(), "tip_max_m": tips.max(axis=0).tolist()}
    for k in range(6):
        q_all = np.concatenate([s.q[:, k] for s in segs])
        stats["joints"][f"j{k + 1}"] = {
            "lap_range_deg": np.degrees([laps[0].q[:, k].min(), laps[0].q[:, k].max()]).tolist(),
            "full_range_deg": np.degrees([q_all.min(), q_all.max()]).tolist(),
            "peak_speed": float(max(np.abs(s.qd[:, k]).max() for s in segs)),
            "peak_torque_Nm": float(max(t[k] for t in tau.values())), "torque_available_Nm": float(tau_avail[k])}
    # Every lap follows the same path and return retraces approach, so two segments cover all poses.
    poses = [q for s in (segs[0], laps[0]) for q in s.q[np.linspace(0, s.t.size - 1, 60).astype(int)]]
    ext, gaps = [arm.extent(q) for q in poses], [arm.self_distance(q) for q in poses]
    stats.update(max_radius_m=max(e[0] for e in ext), min_height_m=min(e[1] for e in ext),
                 min_self_gap_m=min(gaps)[0], gap_pair=min(gaps)[1])
    (out / "stats.json").write_text(json.dumps(stats, indent=2))

    # ---- pictures
    trace = np.array([arm.tip(q) for q in laps[0].q[np.linspace(0, laps[0].t.size - 1, 181).astype(int)]])
    approach = np.array([arm.tip(q) for q in segs[0].q[np.linspace(0, segs[0].t.size - 1, 61).astype(int)]])
    draw_range(arm, View(arm, font), laps[0], trace, approach, stats).save(out / "range.png")
    if not args.no_video:
        starts = np.cumsum([0.0] + [s.duration for s in segs[:-1]])
        job = {"mesh_root": args.mesh_root, "font": font, "segments": segs, "starts": starts, "trace": trace,
               "fps": args.fps, "limit": ra.max_joint_speed}
        render_video(out / "sysid_preview.mp4", job, int(stats["total_s"] * args.fps), args.jobs)
    print(f"Output: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
