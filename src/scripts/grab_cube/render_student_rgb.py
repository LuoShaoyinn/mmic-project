"""Render full RGB evaluation episodes of the trained student policy in Genesis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import genesis as gs
import numpy as np
import torch
from PIL import Image

from mmic_project.grab_cube.env import GrabCubeConfig, GrabCubeEnv
from mmic_project.grab_cube.models import StudentActorCritic
from mmic_project.grab_cube.seg_renderer import quat_to_rotmat


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=str, default="checkpoints/grab_cube/student_best.pt")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--out-dir", type=str, default="outputs/student-rgb-eval")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)

    # Create single-env GrabCubeEnv with Genesis Rasterizer cameras for full RGB rendering
    cfg = GrabCubeConfig(n_envs=1, render_seg=True, seg_res=(32, 32), seed=args.seed)
    if not gs._initialized:
        gs.init(backend=gs.gpu, seed=cfg.seed, logging_level="warning")

    env = GrabCubeEnv(cfg)
    # Add third-person and wrist RGB cameras directly to the Genesis scene
    # Note: GrabCubeEnv already built the scene, so we rebuild a clean 1-env scene with cameras
    gs.destroy()
    gs.init(backend=gs.gpu, seed=cfg.seed, logging_level="warning")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=cfg.dt, substeps=1),
        rigid_options=gs.options.RigidOptions(
            enable_collision=True,
            enable_self_collision=False,
            enable_joint_limit=True,
            batch_dofs_info=True,
            batch_links_info=True,
        ),
        renderer=gs.renderers.Rasterizer(),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    urdf_path = Path("assets/robodyno_arm/robodyno_arm_gripper.urdf").resolve()
    robot = scene.add_entity(
        gs.morphs.URDF(file=str(urdf_path), fixed=True, merge_fixed_links=False),
        material=gs.materials.Rigid(friction=2.0, gravity_compensation=1.0),
    )
    cube = scene.add_entity(
        gs.morphs.Box(size=(cfg.cube_size, cfg.cube_size, cfg.cube_size), pos=(0.24, 0.0, cfg.cube_size * 0.5)),
        surface=gs.surfaces.Rough(color=(0.85, 0.15, 0.15, 1.0)),
        material=gs.materials.Rigid(friction=1.5),
    )
    cam_ext = scene.add_camera(
        res=(320, 240), pos=(0.55, -0.35, 0.35), lookat=(0.22, 0.0, 0.08), fov=45.0, GUI=False
    )
    cam_wrist = scene.add_camera(
        res=(240, 240), pos=(0.24, 0.0, 0.3), lookat=(0.24, 0.0, 0.0), fov=65.0, near=0.01, GUI=False
    )
    scene.build(n_envs=1)

    # Bind the existing GrabCubeEnv helper logic onto this scene
    env.scene = scene
    env.robot = robot
    env.cube = cube
    env.ee_link = robot.get_link("gripper_base_link")
    env.seg_links = [robot.get_link(b[0]) for b in env.seg_renderer.ROBOT_LINK_BOXES]
    env.base_com = robot.get_links_COM().to(env.device).clone()

    device = env.device
    student = StudentActorCritic(
        proprio_dim=ckpt["proprio_dim"], seg_channels=2, action_dim=ckpt["action_dim"]
    ).to(device)
    student.load_state_dict(ckpt["model"])
    student.eval()

    results = []
    for ep in range(1, args.episodes + 1):
        obs_dict = env.reset(randomize_first_episode=False)
        frames = []
        max_z = 0.0
        lifted = False
        hit_gnd = False
        first_hit_s = None

        for step in range(env.max_steps):
            # Update wrist RGB camera to match the student's randomized wrist mount
            w_pos = env.ee_link.get_pos()[0].cpu()
            w_rot = quat_to_rotmat(env.ee_link.get_quat()[0].cpu())
            off = env.cam_pos_offset[0].cpu()
            spec = env.wrist_cam_spec
            loc_o = torch.tensor(spec.local_pos, dtype=torch.float32) + off
            loc_look = torch.tensor(spec.local_lookat, dtype=torch.float32) + off
            loc_up = torch.tensor(spec.local_up, dtype=torch.float32)
            cam_wrist.set_pose(
                pos=(w_pos + w_rot @ loc_o).numpy(),
                lookat=(w_pos + w_rot @ loc_look).numpy(),
                up=(w_rot @ loc_up).numpy(),
            )

            # Render every 2nd step (5 FPS GIF) for compact, smooth playback
            if step % 2 == 0 or step == env.max_steps - 1:
                rgb_ext, _, _, _ = cam_ext.render(rgb=True, depth=False, segmentation=False)
                rgb_w, _, _, _ = cam_wrist.render(rgb=True, depth=False, segmentation=False)
                # Also visualize student's 2-ch segmented input (240x240)
                seg = obs_dict["seg"][0].cpu().numpy()
                seg_vis = np.zeros((32, 32, 3), dtype=np.uint8)
                seg_vis[seg[1] > 0.5] = [60, 140, 255]
                seg_vis[seg[0] > 0.5] = [255, 60, 60]
                seg_img = np.array(Image.fromarray(seg_vis).resize((240, 240), Image.NEAREST))

                panel = np.concatenate([rgb_ext, rgb_w, seg_img], axis=1)  # (240, 800, 3)
                frames.append(Image.fromarray(panel))

                if step in (0, 40, 80):
                    Image.fromarray(panel).save(out_dir / f"ep{ep}_step{step:02d}.png")

            act = student.act_deterministic(obs_dict["proprio"], obs_dict["seg"])
            obs_dict, _, done, info = env.step(act)
            z = float(info["cube_z"][0].item())
            max_z = max(max_z, z)
            if bool(info["lifted"][0].item()) and first_hit_s is None:
                first_hit_s = round((step + 1) * 0.1, 2)
            lifted = lifted or bool(info["lifted"][0].item())
            hit_gnd = hit_gnd or bool(info["hit_ground"][0].item())
            if done[0]:
                break

        gif_path = out_dir / f"ep{ep}.gif"
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=150, loop=0)
        res = {
            "episode": ep,
            "lifted": lifted,
            "hit_ground": hit_gnd,
            "time_to_target_s": first_hit_s,
            "max_cube_z": round(max_z, 4),
            "gif": str(gif_path),
        }
        results.append(res)
        print(
            f"Episode {ep}: lifted={lifted}, hit_ground={hit_gnd}, "
            f"time_to_target={first_hit_s}s, max_cube_z={max_z:.4f}m -> {gif_path}",
            flush=True,
        )

    (out_dir / "eval_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    gs.destroy()


if __name__ == "__main__":
    main()
