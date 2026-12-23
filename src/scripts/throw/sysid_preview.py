#!/usr/bin/env python3
"""Preview the sysid_record.py trajectories in MuJoCo before running them on the arm.

Plays back exactly the excitations sysid_record.py would send (same generators, same
options; unknown options are forwarded to its parser) and writes to
<out-dir>/<YYYYmmdd_HHMMSS>/:

  sysid_preview.mp4  every experiment, 3D view + a view facing the moving joint
  range.png          start pose and both extreme poses of each joint
  stats.json         joint range, gripper-tip travel, clearances, torque needed

The video shows the COMMANDED motion (kinematic playback), not a dynamics simulation.
stats.json adds two checks based on the URDF masses:
  - peak torque the command needs (inverse dynamics, no motor rotor inertia, so it is a
    lower bound) next to the torque available at --current-limit;
  - the range reached when torque and speed saturate, from a 1-DoF simulation of the
    tested joint (the others locked) under three assumed sets of controller gains. The
    real gains are what sysid is for, so treat it as an estimate of how far it may swing.

Needs mujoco, numpy, pillow, imageio[ffmpeg]; no robodyno SDK and no arm. The meshes in
assets/ are Git LFS files: without git-lfs, pass --mesh-root <dir containing meshes/*.stl>.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sysid_record as rec  # noqa: E402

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
# Camera facing each joint's plane of motion: (azimuth, elevation) in degrees.
JOINT_VIEW = {1: (90, -89), 2: (90, -5), 3: (90, -5), 4: (90, -5), 5: (90, -89), 6: (90, -5)}
VIEW_3D = (130, -18)
PANEL_W, PANEL_H = 640, 720
RED, BLUE, ORANGE = (0.90, 0.25, 0.20), (0.15, 0.45, 0.90), (1.0, 0.60, 0.05)
# Assumed (position kp in 1/s, velocity-loop bandwidth in rad/s) for the overshoot estimate.
ASSUMED_GAINS = ((10.0, 30.0), (20.0, 60.0), (30.0, 120.0))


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

    def torque_needed(self, q0: np.ndarray, j: int, exc: rec.Excitation, rate: float) -> float:
        acc = np.gradient(exc.vel, 1.0 / rate)
        d = mujoco.MjData(self.m)
        peak = 0.0
        for off, v, a in zip(exc.offset, exc.vel, acc):
            d.qpos[self.qadr] = q0
            d.qpos[self.qadr[j]] += off
            d.qvel[:] = 0
            d.qacc[:] = 0
            d.qvel[self.vadr[j]] = v
            d.qacc[self.vadr[j]] = a
            mujoco.mj_inverse(self.m, d)
            peak = max(peak, abs(d.qfrc_inverse[self.vadr[j]]))
        return float(peak)

    def swing(self, q0: np.ndarray, j: int, exc: rec.Excitation, rate: float, tau_max: float,
              vel_max: float) -> tuple[float, float]:
        """(lowest, highest) offset reached under torque/speed saturation, over ASSUMED_GAINS."""
        d, a = mujoco.MjData(self.m), self.vadr[j]
        full = np.zeros((self.m.nv, self.m.nv))
        grid = np.linspace(-math.pi, math.pi, 361)
        inertia, gravity = np.empty(grid.size), np.empty(grid.size)
        for i, off in enumerate(grid):
            d.qpos[self.qadr] = q0
            d.qpos[self.qadr[j]] += off
            mujoco.mj_forward(self.m, d)
            mujoco.mj_fullM(self.m, d, full)
            inertia[i], gravity[i] = full[a, a], d.qfrc_bias[a]
        damping, sub = self.m.dof_damping[a], 10
        h = 1.0 / rate / sub
        lo = hi = 0.0
        for kp, wv in ASSUMED_GAINS:
            q = v = 0.0
            for off, ff in zip(exc.offset, exc.vel):
                for _ in range(sub):
                    inert, grav = np.interp(q, grid, inertia), np.interp(q, grid, gravity)
                    v_des = min(vel_max, max(-vel_max, kp * (off - q) + ff))
                    tau = min(tau_max, max(-tau_max, inert * wv * (v_des - v) + grav))
                    v += h * (tau - grav - damping * v) / inert
                    q += h * v
                lo, hi = min(lo, q), max(hi, q)
        return math.degrees(lo), math.degrees(hi)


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
        c.lookat[:] = (0.0, -0.05, 0.40)
        c.distance = 1.55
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


def arc(arm: Arm, q0: np.ndarray, j: int, lo: float, hi: float, n: int = 40) -> np.ndarray:
    pts = []
    for off in np.linspace(lo, hi, n):
        q = q0.copy()
        q[j] += off
        pts.append(arm.tip(q))
    return np.array(pts)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="Other options go to sysid_record.py.")
    p.add_argument("--q0", type=rec._float_list, default=[0.0] * 6, help="Start pose in rad (default: URDF zero)")
    p.add_argument("--mesh-root", type=Path, default=None, help="Folder that contains meshes/*.stl")
    p.add_argument("--preview-dir", type=Path, default=rec.REPO_ROOT / "run-logs" / "sysid_preview")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--slow-speedup", type=float, default=3.0, help="Playback speed of steps/chirp; fast is real time")
    p.add_argument("--no-video", action="store_true")
    args, rest = p.parse_known_args()
    ra = rec._parse_args(rest)
    arm = Arm(load_model(args.mesh_root))
    font = next((f for f in FONTS if Path(f).exists()), None)
    view = View(arm, font)
    out = args.preview_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    q0 = np.array(args.q0, dtype=float)
    tau_avail = np.minimum(ra.current_limit * TORQUE_PER_AMP, arm.effort)

    plan: list[tuple[int, rec.Excitation]] = []
    for k in ra.joints:
        if "steps" in ra.experiments:
            plan.append((k, rec.make_steps(ra.step_amp, ra.step_hold, ra.rate)))
        if "chirp" in ra.experiments:
            plan.append((k, rec.make_chirp(ra.chirp_amp, ra.chirp_f0, ra.chirp_f1, ra.chirp_duration, ra.chirp_max_vel, ra.rate)))
        if "fast" in ra.experiments and k in ra.fast_joints:
            plan.append((k, rec.make_fast(ra.fast_amp, ra.fast_speeds, ra.fast_pause, ra.rate)))

    # ---- numbers
    stats: dict = {"q0": q0.tolist(), "tip_start_m": arm.tip(q0).tolist(), "torque_available_Nm": tau_avail.tolist(),
                   "current_limit_A": ra.current_limit, "experiments": {}, "joints": {}}
    radius_start, _ = arm.extent(q0)
    stats["radius_start_m"] = radius_start
    for k, exc in plan:
        j = k - 1
        path = arc(arm, q0, j, exc.offset.min(), exc.offset.max())
        lever = np.linalg.norm(np.diff(path, axis=0), axis=1).sum() / max(np.ptp(exc.offset), 1e-9)
        e = {"offset_deg": [math.degrees(exc.offset.min()), math.degrees(exc.offset.max())],
             "tip_travel_m": float(np.linalg.norm(path - arm.tip(q0), axis=1).max()),
             "peak_joint_speed": float(np.abs(exc.vel).max()), "peak_tip_speed": float(np.abs(exc.vel).max() * lever),
             "seconds": exc.offset.size / ra.rate}
        e["reached_deg_est"] = arm.swing(q0, j, exc, ra.rate, tau_avail[j], ra.vel_limit)
        if exc.kind != "steps":  # an ideal step has no finite torque
            e["torque_needed_Nm"] = arm.torque_needed(q0, j, exc, ra.rate)
        if exc.kind == "fast":
            e["per_speed"] = []
            for v in ra.fast_speeds:
                one = rec.make_fast(ra.fast_amp, [v], ra.fast_pause, ra.rate)
                e["per_speed"].append({"speed": v, "torque_needed_Nm": arm.torque_needed(q0, j, one, ra.rate),
                                       "reached_deg_est": arm.swing(q0, j, one, ra.rate, tau_avail[j], ra.vel_limit)})
        stats["experiments"][f"j{k}_{exc.kind}"] = e
    for k in ra.joints:
        lo = min(x.offset.min() for kk, x in plan if kk == k)
        hi = max(x.offset.max() for kk, x in plan if kk == k)
        qs = [q0 + np.eye(6)[k - 1] * o for o in np.linspace(lo, hi, 9)]
        ext = [arm.extent(q) for q in qs]
        gaps = [arm.self_distance(q) for q in qs]
        stats["joints"][f"j{k}"] = {"offset_deg": [math.degrees(lo), math.degrees(hi)], "max_radius_m": max(e[0] for e in ext),
                                    "min_height_m": min(e[1] for e in ext), "min_self_gap_m": min(gaps)[0], "gap_pair": min(gaps)[1]}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))

    # ---- extreme poses
    n = len(ra.joints)
    cols = 3
    sheet = Image.new("RGB", (cols * PANEL_W, math.ceil(n / cols) * PANEL_H), "white")
    for i, k in enumerate(ra.joints):
        s = stats["joints"][f"j{k}"]
        lo, hi = np.radians(s["offset_deg"])
        unit = np.eye(6)[k - 1]
        mine = [v for kk, v in stats["experiments"].items() if kk.startswith(f"j{k}_")]
        r_lo = min(v["reached_deg_est"][0] for v in mine)
        r_hi = max(v["reached_deg_est"][1] for v in mine)
        over = max(-r_lo, r_hi) > max(abs(x) for x in s["offset_deg"]) + 10  # degrees
        ghosts = [(q0 + unit * lo, BLUE, 0.35), (q0 + unit * hi, RED, 0.35)]
        paths = [(arc(arm, q0, k - 1, lo, 0), BLUE, 0.004), (arc(arm, q0, k - 1, 0, hi), RED, 0.004)]
        if over:
            paths += [(arc(arm, q0, k - 1, math.radians(r_lo), lo), ORANGE, 0.004),
                      (arc(arm, q0, k - 1, hi, math.radians(r_hi)), ORANGE, 0.004)]
        img = view.panel(q0, JOINT_VIEW[k], ghosts, paths)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        travel = max(v["tip_travel_m"] for v in mine)
        top = JOINT_VIEW[k][1] < -80
        if view.zh:
            head = f"J{k}  {s['offset_deg'][0]:+.1f}° ~ {s['offset_deg'][1]:+.1f}°"
            sub = f"夹爪尖最多移动 {travel * 100:.0f} cm · {'俯视' if top else '侧视'} · 地砖 10 cm"
        else:
            head = f"J{k}  {s['offset_deg'][0]:+.1f} .. {s['offset_deg'][1]:+.1f} deg"
            sub = f"tip travel {travel * 100:.0f} cm, {'top' if top else 'side'} view, 10 cm tiles"
        dr.text((24, 20), head, font=view.font(38), fill=(20, 24, 30))
        dr.text((24, 70), sub, font=view.font(24), fill=(70, 78, 88))
        if over:
            warn = (f"橙色：力矩不够时可能冲到 {r_lo:.0f}° ~ {r_hi:+.0f}°（估算）" if view.zh
                    else f"orange: may swing to {r_lo:.0f} .. {r_hi:+.0f} deg if torque saturates (estimate)")
            dr.text((24, 104), warn, font=view.font(22), fill=(200, 100, 0))
        sheet.paste(im, ((i % cols) * PANEL_W, (i // cols) * PANEL_H))
    sheet.save(out / "range.png")
    print(json.dumps(stats, indent=1))

    # ---- video
    if not args.no_video:
        import imageio.v2 as imageio

        names = {"steps": "小阶跃", "chirp": "扫频", "fast": "快速往返"} if view.zh else {}
        with imageio.get_writer(out / "sysid_preview.mp4", fps=args.fps, codec="libx264", quality=7, macro_block_size=8) as w:
            for k, exc in plan:
                j, unit = k - 1, np.eye(6)[k - 1]
                speed = 1.0 if exc.kind == "fast" else args.slow_speedup
                step = ra.rate * speed / args.fps
                lo, hi = exc.offset.min(), exc.offset.max()
                ghosts = [(q0 + unit * lo, BLUE, 0.12), (q0 + unit * hi, RED, 0.12)]
                paths = [(arc(arm, q0, j, lo, 0, 20), BLUE, 0.003), (arc(arm, q0, j, 0, hi, 20), RED, 0.003)]
                info = stats["experiments"][f"j{k}_{exc.kind}"]
                need = np.full(exc.offset.size, info.get("torque_needed_Nm", np.nan))
                if exc.kind == "fast":
                    edges = np.cumsum([0] + [rec.make_fast(ra.fast_amp, [v], ra.fast_pause, ra.rate).offset.size
                                             - round(ra.fast_pause * ra.rate) for v in ra.fast_speeds])
                    for a, b, seg in zip(edges[:-1], edges[1:], info["per_speed"]):
                        need[a + round(ra.fast_pause * ra.rate) : b + round(ra.fast_pause * ra.rate)] = seg["torque_needed_Nm"]
                    need[: round(ra.fast_pause * ra.rate)] = np.nan
                for f in range(int(exc.offset.size / step)):
                    i = int(f * step)
                    q = q0 + unit * exc.offset[i]
                    frame = np.hstack([view.panel(q, VIEW_3D, ghosts, paths), view.panel(q, JOINT_VIEW[k], ghosts, paths)])
                    im = Image.fromarray(frame)
                    dr = ImageDraw.Draw(im)
                    dr.text((24, 18), f"J{k}  {names.get(exc.kind, exc.kind)}", font=view.font(38), fill=(20, 24, 30))
                    dr.text((24, 68), f"{math.degrees(exc.offset[i]):+6.1f}°   {exc.vel[i]:+5.2f} rad/s   {i / ra.rate:4.1f} s   x{speed:g}",
                            font=view.font(24), fill=(70, 78, 88))
                    if np.isfinite(need[i]):
                        bad = need[i] > tau_avail[j]
                        text = (f"这一档峰值力矩：需要 {need[i]:.1f}，可用 {tau_avail[j]:.1f} N·m{'  不够' if bad else ''}" if view.zh
                                else f"peak torque: needs {need[i]:.1f}, available {tau_avail[j]:.1f} Nm")
                        dr.text((24, 102), text, font=view.font(24), fill=(200, 60, 30) if bad else (70, 78, 88))
                    w.append_data(np.asarray(im))
                print(f"rendered j{k}_{exc.kind}", flush=True)
    print(f"Output: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
