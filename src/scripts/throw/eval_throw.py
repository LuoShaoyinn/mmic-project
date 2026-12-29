"""Evaluate the traditional ball-throwing controller in MuJoCo and render a trajectory strip."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw

from scripts.throw.ball_throw_env import BallThrowEnv
from scripts.throw.throw_controller import TraditionalThrowController


def run_episode(
    target: np.ndarray,
    ball_mass: float = 0.0027,
    render_times: list[float] | None = None,
) -> tuple[dict, list[tuple[str, np.ndarray]]]:
    env = BallThrowEnv(target_position=target, ball_mass=ball_mass)
    ctrl = TraditionalThrowController()
    obs = env.reset()
    q0 = obs.qpos.copy()
    plan = ctrl.plan(target, obs.ball_mass)

    t = 0.0
    prev_z = env.ball_pos[2]
    prev_pos = env.ball_pos.copy()
    landed = None
    released = False
    rel_vel = np.zeros(3)
    rel_t = 0.0

    frames: list[tuple[str, np.ndarray]] = []
    renderer = None
    cam = None
    if render_times is not None:
        renderer = mujoco.Renderer(env.model, height=360, width=480)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.45, 0.0, 0.35]
        cam.distance = 1.95
        cam.azimuth = 115.0
        cam.elevation = -18.0

    t3 = plan.t_windup + plan.t_hold + plan.t_swing
    next_capture_idx = 0
    capture_labels = ["1. Wind-up", "2. Release", "3. Mid-flight", "4. Landing"]

    for _ in range(2500):
        tau = ctrl.compute_torque(obs, t, q0=q0)
        obs = env.step_torque(tau)
        t += env.timestep
        bp = env.ball_pos

        if not released and np.linalg.norm(bp - env.spoon_pos) > 0.04:
            released = True
            rel_vel = env.ball_vel.copy()
            rel_t = t

        if renderer is not None and render_times is not None and next_capture_idx < len(render_times):
            if t >= render_times[next_capture_idx]:
                renderer.update_scene(env.data, camera=cam)
                frames.append((capture_labels[next_capture_idx], renderer.render().copy()))
                next_capture_idx += 1

        if released and prev_z > target[2] and bp[2] <= target[2]:
            alpha = (prev_z - target[2]) / max(prev_z - bp[2], 1e-9)
            landed = prev_pos + alpha * (bp - prev_pos)
            if renderer is not None and next_capture_idx < len(capture_labels):
                renderer.update_scene(env.data, camera=cam)
                frames.append((capture_labels[-1], renderer.render().copy()))
            break

        prev_z = bp[2]
        prev_pos = bp.copy()

    if renderer is not None:
        renderer.close()

    err_cm = float(np.linalg.norm(landed[:2] - target[:2]) * 100.0) if landed is not None else float("nan")
    info = {
        "target": target,
        "ball_mass_g": ball_mass * 1000.0,
        "landed": landed,
        "err_cm": err_cm,
        "v0_plan": plan.launch_speed,
        "v_rel": float(np.linalg.norm(rel_vel)),
        "rel_t": rel_t,
        "t3": t3,
    }
    return info, frames


def save_strip(frames: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    if not frames:
        return
    h, w, _ = frames[0][1].shape
    canvas = Image.new("RGB", (w * len(frames), h))
    draw = ImageDraw.Draw(canvas)
    for i, (label, img_arr) in enumerate(frames):
        pil = Image.fromarray(img_arr)
        canvas.paste(pil, (i * w, 0))
        draw.rectangle([i * w + 8, 8, i * w + 150, 34], fill=(20, 20, 20))
        draw.text((i * w + 14, 14), label, fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def render_video(
    targets: list[np.ndarray],
    out_path: Path,
    ball_mass: float = 0.0027,
    fps: int = 50,
    width: int = 640,
    height: int = 480,
) -> None:
    """Render one or more throws to an MP4 video via ffmpeg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    for tgt in targets:
        env = BallThrowEnv(target_position=tgt, ball_mass=ball_mass)
        ctrl = TraditionalThrowController()
        obs = env.reset()
        q0 = obs.qpos.copy()
        renderer = mujoco.Renderer(env.model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.45, float(tgt[1]) * 0.4, 0.35]
        cam.distance = 2.05
        cam.azimuth = 115.0
        cam.elevation = -20.0

        steps_per_frame = max(1, int(round(1.0 / (fps * env.timestep))))
        t = 0.0
        post_land_steps = 0
        landed = False
        released = False
        prev_z = env.ball_pos[2]

        for step in range(4000):
            tau = ctrl.compute_torque(obs, t, q0=q0)
            obs = env.step_torque(tau)
            t += env.timestep
            bp = env.ball_pos
            if not released and np.linalg.norm(bp - env.spoon_pos) > 0.04:
                released = True
            if released and not landed and prev_z > tgt[2] and bp[2] <= tgt[2]:
                landed = True
            prev_z = bp[2]

            if step % steps_per_frame == 0:
                renderer.update_scene(env.data, camera=cam)
                proc.stdin.write(renderer.render().tobytes())

            if landed:
                post_land_steps += 1
                if post_land_steps >= 250:  # 0.5 s after landing to show bounce
                    break

        renderer.close()

    proc.stdin.close()
    proc.wait()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-out", type=Path, default=None, help="Optional path to save 4-frame strip PNG")
    parser.add_argument("--video-out", type=Path, default=None, help="Optional path to save MP4 video")
    args = parser.parse_args()

    cases = [
        (np.array([0.80, 0.00, 0.02]), 0.0027),
        (np.array([1.10, 0.00, 0.02]), 0.0027),
        (np.array([0.80, 0.50, 0.02]), 0.0027),
        (np.array([0.50, -0.70, 0.02]), 0.0027),
        (np.array([0.90, 0.30, 0.25]), 0.0027),
        (np.array([0.80, 0.00, 0.02]), 0.0200),
    ]

    print(f"{'Target [m]':22s} {'Mass[g]':>7s} {'Landed XY [m]':18s} {'Err[cm]':>8s} {'v_plan':>7s} {'v_rel':>7s}")
    print("-" * 76)
    errs = []
    for idx, (tgt, mass) in enumerate(cases):
        render_times = [1.10, 1.45, 1.65, 1.95] if (args.render_out is not None and idx == 0) else None
        info, frames = run_episode(tgt, ball_mass=mass, render_times=render_times)
        if frames and args.render_out is not None:
            save_strip(frames, args.render_out)
        landed_str = (
            f"[{info['landed'][0]:6.3f}, {info['landed'][1]:6.3f}]"
            if info["landed"] is not None
            else "NOT LANDED"
        )
        print(
            f"{str(np.round(tgt, 2)):22s} {info['ball_mass_g']:7.1f} {landed_str:18s} "
            f"{info['err_cm']:8.1f} {info['v0_plan']:7.2f} {info['v_rel']:7.2f}"
        )
        if np.isfinite(info["err_cm"]):
            errs.append(info["err_cm"])
    print("-" * 76)
    print(f"Mean landing error across {len(errs)}/{len(cases)} targets: {np.mean(errs):.2f} cm")
    if args.video_out is not None:
        render_video(
            [np.array([0.80, 0.00, 0.02]), np.array([0.80, 0.50, 0.02])],
            args.video_out,
        )
        print(f"Saved video to {args.video_out}")


if __name__ == "__main__":
    main()
