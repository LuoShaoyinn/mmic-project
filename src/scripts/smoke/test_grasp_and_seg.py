"""Test Robodyno arm+gripper grasp physics and direct segmentation rendering in Genesis."""

import json
from pathlib import Path

import genesis as gs
import numpy as np
import torch
from PIL import Image


def main() -> None:
    out_dir = Path("outputs/grasp-seg-smoke")
    out_dir.mkdir(parents=True, exist_ok=True)

    gs.init(backend=gs.gpu, seed=0, logging_level="warning")
    try:
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.005, substeps=1),
            rigid_options=gs.options.RigidOptions(
                enable_collision=True,
                enable_self_collision=False,
                enable_joint_limit=True,
            ),
            renderer=gs.renderers.Rasterizer(),
            show_viewer=False,
        )

        plane = scene.add_entity(gs.morphs.Plane())
        urdf_path = Path("assets/robodyno_arm/robodyno_arm_gripper.urdf").resolve()
        robot = scene.add_entity(
            gs.morphs.URDF(
                file=str(urdf_path),
                fixed=True,
                merge_fixed_links=False,
            ),
            material=gs.materials.Rigid(friction=2.0),
        )
        cube_size = 0.024
        cube = scene.add_entity(
            gs.morphs.Box(
                size=(cube_size, cube_size, cube_size),
                pos=(0.25, 0.0, cube_size / 2.0),
            ),
            material=gs.materials.Rigid(friction=1.5),
        )

        # Two cameras for stereo / dual-view segmented observations
        cam1 = scene.add_camera(
            res=(64, 64),
            pos=(0.55, -0.35, 0.40),
            lookat=(0.25, 0.0, 0.08),
            fov=50,
            GUI=False,
        )
        cam2 = scene.add_camera(
            res=(64, 64),
            pos=(0.55, 0.35, 0.40),
            lookat=(0.25, 0.0, 0.08),
            fov=50,
            GUI=False,
        )

        scene.build(n_envs=4)

        # Inspect robot links, geoms, and DOFs
        print("=== Robot Info ===")
        print(f"n_dofs: {robot.n_dofs}, n_links: {robot.n_links}, n_geoms: {robot.n_geoms}")
        for link in robot.links:
            print(f"  link idx={link.idx} name={link.name} n_geoms={len(link.geoms)} n_vgeoms={len(link.vgeoms)}")
        for joint in robot.joints:
            if joint.n_dofs > 0:
                print(f"  joint name={joint.name} dof_idx_local={joint.dof_idx_local} type={joint.type}")

        print(f"plane idx={plane.idx}, robot idx={robot.idx}, cube idx={cube.idx}")

        # Configure PD gains
        arm_dofs = [robot.get_joint(f"j{i}").dof_idx_local for i in range(1, 7)]
        finger_dofs = [
            robot.get_joint("gripper_right_joint").dof_idx_local,
            robot.get_joint("gripper_left_joint").dof_idx_local,
        ]
        all_dofs = arm_dofs + finger_dofs
        kp = np.array([250.0, 250.0, 200.0, 150.0, 80.0, 80.0, 800.0, 800.0])
        kv = np.array([30.0, 30.0, 25.0, 20.0, 10.0, 10.0, 40.0, 40.0])
        robot.set_dofs_kp(kp, all_dofs)
        robot.set_dofs_kv(kv, all_dofs)

        # Test direct segmentation rendering (rgb=False, segmentation=True)
        scene.step()
        rgb1, depth1, seg1, normal1 = cam1.render(rgb=False, depth=False, segmentation=True)
        rgb2, depth2, seg2, normal2 = cam2.render(rgb=False, depth=False, segmentation=True)
        print("=== Segmentation Render Test ===")
        print(f"rgb1={rgb1}, seg1 type={type(seg1)}, shape={seg1.shape if seg1 is not None else None}, dtype={seg1.dtype if seg1 is not None else None}")
        if seg1 is not None:
            seg1_t = seg1 if isinstance(seg1, torch.Tensor) else torch.as_tensor(seg1)
            seg2_t = seg2 if isinstance(seg2, torch.Tensor) else torch.as_tensor(seg2)
            uniq1 = torch.unique(seg1_t).cpu().tolist()
            uniq2 = torch.unique(seg2_t).cpu().tolist()
            print(f"seg1 device={seg1_t.device}, unique IDs={uniq1}")
            print(f"seg2 device={seg2_t.device}, unique IDs={uniq2}")

            # Save visualization of env 0 segmentation
            for name, seg_t in [("cam1_seg.png", seg1_t), ("cam2_seg.png", seg2_t)]:
                s = seg_t[0].cpu().numpy() if seg_t.ndim == 3 else seg_t.cpu().numpy()
                vis = np.zeros((*s.shape, 3), dtype=np.uint8)
                # Map IDs to distinct colors
                for uid in np.unique(s):
                    if uid <= 0:
                        continue
                    rng = np.random.default_rng(int(uid) * 97 + 13)
                    vis[s == uid] = rng.integers(60, 255, size=3, dtype=np.uint8)
                Image.fromarray(vis).save(out_dir / name)

        # Test IK + grasp sequence on env 0..3
        ee_link = robot.get_link("gripper_base_link")
        print("=== Grasp Test ===")
        print("Initial ee pos:", ee_link.get_pos()[0].cpu().numpy())
        print("Initial cube pos:", cube.get_pos()[0].cpu().numpy())

        # Move above cube with gripper open (0.025)
        # Note: gripper_base_link is mounted with rpy=(pi/2, 0, 0) on ee_link,
        # and fingers extend along +Y of gripper_base_link (~0.10m).
        # Let's inspect finger link positions at zero pose first.
        rf = robot.get_link("gripper_right_finger")
        lf = robot.get_link("gripper_left_finger")
        print("Initial right_finger pos:", rf.get_pos()[0].cpu().numpy())
        print("Initial left_finger pos:", lf.get_pos()[0].cpu().numpy())

        # Compute IK to place gripper_base_link above cube pointing down
        # Target orientation: +Y of gripper_base_link pointing -Z (downward)
        # Quat (w, x, y, z): rotate around X by -pi/2 -> (cos(-pi/4), sin(-pi/4), 0, 0) = (0.7071, -0.7071, 0, 0)
        target_quat = np.array([0.7071068, -0.7071068, 0.0, 0.0], dtype=np.float32)

        # Stage 1: pre-grasp above cube
        q_pre = robot.inverse_kinematics(
            link=ee_link,
            pos=np.array([0.25, 0.0, 0.18], dtype=np.float32),
            quat=target_quat,
        )
        q_pre[..., finger_dofs[0]] = 0.025
        q_pre[..., finger_dofs[1]] = 0.025
        robot.control_dofs_position(q_pre, all_dofs)
        for _ in range(200):
            scene.step()
        print("After pre-grasp: ee=", ee_link.get_pos()[0].cpu().numpy(), "cube=", cube.get_pos()[0].cpu().numpy())

        # Stage 2: descend to grasp height (finger pad center ~0.10m below gripper_base_link)
        q_grasp = robot.inverse_kinematics(
            link=ee_link,
            pos=np.array([0.25, 0.0, 0.115], dtype=np.float32),
            quat=target_quat,
        )
        q_grasp[..., finger_dofs[0]] = 0.025
        q_grasp[..., finger_dofs[1]] = 0.025
        robot.control_dofs_position(q_grasp, all_dofs)
        for _ in range(200):
            scene.step()
        print("After descend: ee=", ee_link.get_pos()[0].cpu().numpy(), "cube=", cube.get_pos()[0].cpu().numpy())

        # Stage 3: close gripper
        q_close = q_grasp.clone()
        q_close[..., finger_dofs[0]] = 0.0
        q_close[..., finger_dofs[1]] = 0.0
        robot.control_dofs_position(q_close, all_dofs)
        for _ in range(200):
            scene.step()
        print("After close: ee=", ee_link.get_pos()[0].cpu().numpy(), "cube=", cube.get_pos()[0].cpu().numpy(), "finger_q=", robot.get_dofs_position(finger_dofs)[0].cpu().numpy())

        # Stage 4: lift
        q_lift = robot.inverse_kinematics(
            link=ee_link,
            pos=np.array([0.25, 0.0, 0.25], dtype=np.float32),
            quat=target_quat,
        )
        q_lift[..., finger_dofs[0]] = 0.0
        q_lift[..., finger_dofs[1]] = 0.0
        robot.control_dofs_position(q_lift, all_dofs)
        for _ in range(200):
            scene.step()
        final_cube = cube.get_pos()[0].cpu().numpy()
        final_ee = ee_link.get_pos()[0].cpu().numpy()
        print("After lift: ee=", final_ee, "cube=", final_cube)

        result = {
            "seg_available": seg1 is not None,
            "final_cube_z": float(final_cube[2]),
            "lifted": bool(final_cube[2] > 0.08),
        }
        (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print("Result:", json.dumps(result))
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
