"""Genesis 200Hz Grab-Cube environment with 10Hz TCP-space offset control."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from mmic_project.grab_cube.seg_renderer import BatchedSegRenderer, WristCameraSpec, quat_to_rotmat


def _skew(v: torch.Tensor) -> torch.Tensor:
    """Return batched 3x3 skew-symmetric matrices for vectors v [..., 3]."""
    vx, vy, vz = v.unbind(-1)
    z = torch.zeros_like(vx)
    return torch.stack(
        [
            torch.stack([z, -vz, vy], dim=-1),
            torch.stack([vz, z, -vx], dim=-1),
            torch.stack([-vy, vx, z], dim=-1),
        ],
        dim=-2,
    )


def rotmat_to_euler_xyz(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices [..., 3, 3] to extrinsic XYZ Euler angles [..., 3] (rx, ry, rz)."""
    sy = torch.clamp(-R[..., 2, 0], -1.0 + 1e-6, 1.0 - 1e-6)
    ry = torch.asin(sy)
    rx = torch.atan2(R[..., 2, 1], R[..., 2, 2])
    rz = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    return torch.stack([rx, ry, rz], dim=-1)


def euler_xyz_to_rotmat(euler: torch.Tensor) -> torch.Tensor:
    """Convert extrinsic XYZ Euler angles [..., 3] (rx, ry, rz) to rotation matrices [..., 3, 3]."""
    rx, ry, rz = euler.unbind(-1)
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)

    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx

    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


@dataclass
class GrabCubeConfig:
    n_envs: int = 128
    dt: float = 0.005  # 200 Hz physics
    decimation: int = 20  # 10 Hz control
    episode_length_s: float = 12.0  # 120 control steps
    cube_size: float = 0.024
    history_len: int = 16
    # Slow, smooth 10 Hz TCP offset commands (single-stage DLS IK, no physics interpolation)
    pos_scale: float = 0.015  # max 1.5 cm command per 10Hz step (~7-8 mm actual with single-stage PD)
    rot_scale: float = 0.03  # max 0.03 rad per 10Hz step
    max_dq_step: float = 0.10  # max arm joint step (rad) per 10Hz step
    ik_damping: float = 0.05
    # 0.5m x 0.5m x 0.5m TCP safety workspace cube
    tcp_pos_min: tuple[float, float, float] = (0.00, -0.25, 0.00)
    tcp_pos_max: tuple[float, float, float] = (0.50, 0.25, 0.50)
    # Reasonable TCP orientation clip (rx, ry, rz) relative to downward grasp pose (rad)
    tcp_euler_limit: tuple[float, float, float] = (0.60, 1.5708, 0.60)
    # Ground collision failure threshold (m) & fixed global target point
    ground_hit_z: float = 0.003
    target_pos: tuple[float, float, float] = (0.24, 0.0, 0.20)
    target_tol: float = 0.03  # success when cube within 3 cm of target_pos
    lift_success_z: float = 0.20
    render_seg: bool = False  # enable for student training/eval
    seg_res: tuple[int, int] = (32, 32)
    seed: int = 0
    # Domain randomization for joint kp/kd and link COG
    dr_kp_range: tuple[float, float] = (0.85, 1.15)
    dr_kv_range: tuple[float, float] = (0.85, 1.15)
    dr_com_shift: float = 0.005  # +/- 5 mm per axis
    # Observation noise (in normalized [-1, 1] space or meters before norm)
    noise_tcp_pos: float = 0.003  # m
    noise_tcp_euler: float = 0.01  # rad
    noise_grip_pos: float = 0.0005  # m
    noise_tcp_vel: float = 0.02  # normalized
    noise_tcp_wrench: float = 0.02  # normalized
    noise_rel_cube: float = 0.005  # m
    seg_pixel_noise: float = 0.002


class GrabCubeEnv:
    """Vectorized Genesis grab-cube environment in normalized TCP space."""

    # TCP pose(7: pos3 + euler3 + grip1) + TCP vel(7: lin3 + ang3 + grip1) + TCP wrench(7: f3 + t3 + grip1)
    PROPRIO_DIM = 7 + 7 + 7  # 21 per frame (all normalized to [-1, 1])
    ACTION_DIM = 7  # normalized [-1, 1]: d_pos(3) + d_euler(3) + gripper(1)

    def __init__(self, cfg: GrabCubeConfig) -> None:
        self.cfg = cfg
        self.n_envs = cfg.n_envs
        self.max_steps = int(round(cfg.episode_length_s / (cfg.dt * cfg.decimation)))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not gs._initialized:
            gs.init(backend=gs.gpu, seed=cfg.seed, logging_level="warning")

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=cfg.dt, substeps=1),
            rigid_options=gs.options.RigidOptions(
                enable_collision=True,
                enable_self_collision=False,
                enable_joint_limit=True,
                batch_dofs_info=True,
                batch_links_info=True,
            ),
            show_viewer=False,
        )

        self.plane = self.scene.add_entity(gs.morphs.Plane())
        urdf_path = Path("assets/robodyno_arm/robodyno_arm_gripper.urdf").resolve()
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file=str(urdf_path),
                fixed=True,
                merge_fixed_links=False,
            ),
            material=gs.materials.Rigid(friction=2.0, gravity_compensation=1.0),
        )
        self.cube = self.scene.add_entity(
            gs.morphs.Box(
                size=(cfg.cube_size, cfg.cube_size, cfg.cube_size),
                pos=(0.24, 0.0, cfg.cube_size * 0.5),
            ),
            material=gs.materials.Rigid(friction=1.5),
        )

        self.scene.build(n_envs=self.n_envs)

        self.arm_dofs = [self.robot.get_joint(f"j{i}").dofs_idx_local[0] for i in range(1, 7)]
        self.finger_dofs = [
            self.robot.get_joint("gripper_right_joint").dofs_idx_local[0],
            self.robot.get_joint("gripper_left_joint").dofs_idx_local[0],
        ]
        self.all_dofs = self.arm_dofs + self.finger_dofs
        self.ee_link = self.robot.get_link("gripper_base_link")
        self.seg_links = [self.robot.get_link(b[0]) for b in BatchedSegRenderer.ROBOT_LINK_BOXES]

        # Nominal PD gains (critically damped, randomized per-env on reset)
        self.base_kp = torch.tensor(
            [200.0, 200.0, 160.0, 120.0, 80.0, 80.0, 600.0, 600.0],
            dtype=torch.float32,
            device=self.device,
        )
        self.base_kv = torch.tensor(
            [28.0, 28.0, 24.0, 18.0, 12.0, 12.0, 35.0, 35.0],
            dtype=torch.float32,
            device=self.device,
        )
        self.robot.set_dofs_kp(self.base_kp.cpu().numpy(), self.all_dofs)
        self.robot.set_dofs_kv(self.base_kv.cpu().numpy(), self.all_dofs)

        # Store nominal link COM (COG) for per-env randomization
        self.base_com = self.robot.get_links_COM().to(self.device).clone()

        self.dof_lower = torch.tensor(
            [-3.14, -2.09, -2.74, -2.82, -6.28, -6.28, 0.0, 0.0],
            dtype=torch.float32,
            device=self.device,
        )
        self.dof_upper = torch.tensor(
            [3.14, 2.09, 2.74, 2.82, 6.28, 6.28, 0.025, 0.025],
            dtype=torch.float32,
            device=self.device,
        )

        # TCP workspace safety bounds (0.5m x 0.5m x 0.5m cube) & Euler limits
        self.tcp_pos_min = torch.tensor(cfg.tcp_pos_min, dtype=torch.float32, device=self.device)
        self.tcp_pos_max = torch.tensor(cfg.tcp_pos_max, dtype=torch.float32, device=self.device)
        self.tcp_pos_center = 0.5 * (self.tcp_pos_min + self.tcp_pos_max)
        self.tcp_pos_half = 0.5 * (self.tcp_pos_max - self.tcp_pos_min)
        self.tcp_euler_limit = torch.tensor(cfg.tcp_euler_limit, dtype=torch.float32, device=self.device)
        self.target_pos = torch.tensor(cfg.target_pos, dtype=torch.float32, device=self.device)

        # Compute ready-pose joint angles via IK once (above workspace, pointing downward)
        ready_quat_np = np.array([0.7071068, -0.7071068, 0.0, 0.0], dtype=np.float32)
        self.ready_quat = torch.tensor(ready_quat_np, dtype=torch.float32, device=self.device)
        self.ready_rot = quat_to_rotmat(self.ready_quat)  # [3, 3]
        q_ready = self.robot.inverse_kinematics(
            link=self.ee_link,
            pos=np.array([0.24, 0.0, 0.21], dtype=np.float32),
            quat=ready_quat_np,
        )
        if q_ready.ndim == 2:
            q_ready = q_ready[0]
        self.ready_q = q_ready.to(self.device).clone()
        self.ready_q[6] = 0.025
        self.ready_q[7] = 0.025

        # Random arm reset joint perturbation range (broad, keeps TCP safely above ground)
        self.arm_reset_range = torch.tensor(
            [0.25, 0.15, 0.15, 0.15, 0.25, 0.25], dtype=torch.float32, device=self.device
        )

        # TCP offset in gripper_base_link local frame (midpoint between finger pads)
        self.tcp_local_offset = torch.tensor([0.0, 0.100, 0.0], dtype=torch.float32, device=self.device)
        # 4 reference keypoints in world-downward TCP / cube frame for keypoint alignment reward
        self.kp_offsets = torch.tensor(
            [[0.0, 0.0, 0.0], [0.025, 0.0, 0.0], [0.0, 0.025, 0.0], [0.0, 0.0, 0.025]],
            dtype=torch.float32,
            device=self.device,
        )

        # Batched direct segmentation renderer (1 wrist camera on gripper_base_link, randomized pos)
        self.wrist_cam_spec = WristCameraSpec(res=cfg.seg_res, pos_rand_range=0.012)
        self.seg_renderer = BatchedSegRenderer(
            wrist_cam=self.wrist_cam_spec,
            cube_size=cfg.cube_size,
            device=self.device,
            pixel_noise_prob=cfg.seg_pixel_noise,
        )
        self.cam_pos_offset = torch.zeros((self.n_envs, 3), dtype=torch.float32, device=self.device)

        # State buffers
        self.step_count = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)
        self.history = torch.zeros(
            (self.n_envs, cfg.history_len, self.PROPRIO_DIM), dtype=torch.float32, device=self.device
        )
        self.target_q = self.ready_q.unsqueeze(0).repeat(self.n_envs, 1)
        self.target_tcp_pos = torch.zeros((self.n_envs, 3), dtype=torch.float32, device=self.device)
        self.target_tcp_euler = torch.zeros((self.n_envs, 3), dtype=torch.float32, device=self.device)
        self.prev_actions = torch.zeros((self.n_envs, self.ACTION_DIM), dtype=torch.float32, device=self.device)
        self.prev_tcp_vel = torch.zeros((self.n_envs, 6), dtype=torch.float32, device=self.device)
        self.success_buf = torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)

    @property
    def teacher_obs_dim(self) -> int:
        return self.cfg.history_len * self.PROPRIO_DIM + 3

    @property
    def student_proprio_dim(self) -> int:
        return self.cfg.history_len * self.PROPRIO_DIM

    def _get_tcp_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (tcp_pos [N,3], tcp_euler [N,3], ee_rot [N,3,3], ee_pos [N,3])."""
        ee_pos = self.ee_link.get_pos().to(self.device)
        ee_quat = self.ee_link.get_quat().to(self.device)
        ee_rot = quat_to_rotmat(ee_quat)
        tcp_pos = ee_pos + torch.einsum("nij,j->ni", ee_rot, self.tcp_local_offset)
        # Orientation relative to nominal downward grasp pose
        rel_rot = torch.einsum("ij,njk->nik", self.ready_rot.transpose(0, 1), ee_rot)
        tcp_euler = rotmat_to_euler_xyz(rel_rot)
        return tcp_pos, tcp_euler, ee_rot, ee_pos

    def _get_tcp_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (tcp_pos [N, 3], ee_quat [N, 4]) for compatibility."""
        ee_pos = self.ee_link.get_pos().to(self.device)
        ee_quat = self.ee_link.get_quat().to(self.device)
        ee_rot = quat_to_rotmat(ee_quat)
        tcp_pos = ee_pos + torch.einsum("nij,j->ni", ee_rot, self.tcp_local_offset)
        return tcp_pos, ee_quat

    def _get_tcp_jacobian(self, ee_rot: torch.Tensor) -> torch.Tensor:
        """Return 6x6 arm Jacobian at TCP point [N, 6, 6]."""
        jac = self.robot.get_jacobian(link=self.ee_link).to(self.device)[:, :, :6]
        r_w = torch.einsum("nij,j->ni", ee_rot, self.tcp_local_offset)  # [N, 3]
        J_v = jac[:, :3, :] - torch.bmm(_skew(r_w), jac[:, 3:6, :])
        J_w = jac[:, 3:6, :]
        return torch.cat([J_v, J_w], dim=1)

    def _compute_proprio_frame(self) -> torch.Tensor:
        """Compute 21-dim TCP-space proprioception frame, all normalized to [-1, 1]."""
        tcp_pos, tcp_euler, ee_rot, _ = self._get_tcp_state()
        J_tcp = self._get_tcp_jacobian(ee_rot)  # [N, 6, 6]

        qpos = self.robot.get_dofs_position(self.all_dofs).to(self.device)
        qvel = self.robot.get_dofs_velocity(self.all_dofs).to(self.device)
        raw_tor = self.robot.get_dofs_force(self.all_dofs)
        if raw_tor is None:
            raw_tor = self.robot.get_dofs_control_force(self.all_dofs)
        qtor = torch.zeros_like(qpos) if raw_tor is None else raw_tor.to(self.device)

        # 1) TCP pose (7 dims) -> [-1, 1]
        noisy_tcp_pos = tcp_pos + torch.randn_like(tcp_pos) * self.cfg.noise_tcp_pos
        noisy_tcp_euler = tcp_euler + torch.randn_like(tcp_euler) * self.cfg.noise_tcp_euler
        grip_pos = qpos[:, 6:8].mean(dim=-1, keepdim=True)
        noisy_grip_pos = grip_pos + torch.randn_like(grip_pos) * self.cfg.noise_grip_pos

        tcp_pos_norm = torch.clamp((noisy_tcp_pos - self.tcp_pos_center) / self.tcp_pos_half, -1.0, 1.0)
        tcp_euler_norm = torch.clamp(noisy_tcp_euler / self.tcp_euler_limit, -1.0, 1.0)
        grip_pos_norm = torch.clamp((noisy_grip_pos / 0.025) * 2.0 - 1.0, -1.0, 1.0)

        # 2) TCP velocity (7 dims) -> [-1, 1]
        tcp_vel = torch.bmm(J_tcp, qvel[:, :6].unsqueeze(-1)).squeeze(-1)  # [N, 6]
        grip_vel = qvel[:, 6:8].mean(dim=-1, keepdim=True)

        tcp_lin_vel_norm = torch.clamp(tcp_vel[:, :3] / 0.25, -1.0, 1.0)
        tcp_ang_vel_norm = torch.clamp(tcp_vel[:, 3:6] / 1.0, -1.0, 1.0)
        grip_vel_norm = torch.clamp(grip_vel / 0.10, -1.0, 1.0)
        vel_norm = torch.cat([tcp_lin_vel_norm, tcp_ang_vel_norm, grip_vel_norm], dim=-1)
        vel_norm = torch.clamp(vel_norm + torch.randn_like(vel_norm) * self.cfg.noise_tcp_vel, -1.0, 1.0)

        # 3) TCP wrench / force-torque (7 dims) -> [-1, 1]
        # F_tcp = (J_tcp J_tcp^T + eps I)^-1 J_tcp tau_arm
        JJt = torch.bmm(J_tcp, J_tcp.transpose(1, 2))
        eye6 = torch.eye(6, device=self.device).unsqueeze(0)
        rhs = torch.bmm(J_tcp, qtor[:, :6].unsqueeze(-1))
        tcp_wrench = torch.linalg.solve(JJt + 1e-2 * eye6, rhs).squeeze(-1)  # [N, 6]
        grip_force = qtor[:, 6:8].mean(dim=-1, keepdim=True)

        tcp_force_norm = torch.clamp(tcp_wrench[:, :3] / 50.0, -1.0, 1.0)
        tcp_torque_norm = torch.clamp(tcp_wrench[:, 3:6] / 10.0, -1.0, 1.0)
        grip_force_norm = torch.clamp(grip_force / 20.0, -1.0, 1.0)
        wrench_norm = torch.cat([tcp_force_norm, tcp_torque_norm, grip_force_norm], dim=-1)
        wrench_norm = torch.clamp(
            wrench_norm + torch.randn_like(wrench_norm) * self.cfg.noise_tcp_wrench, -1.0, 1.0
        )

        return torch.cat(
            [tcp_pos_norm, tcp_euler_norm, grip_pos_norm, vel_norm, wrench_norm], dim=-1
        )  # [N, 21]

    def _render_seg(self, add_noise: bool = True) -> torch.Tensor:
        link_pos = torch.stack([lk.get_pos().to(self.device) for lk in self.seg_links], dim=1)
        link_quat = torch.stack([lk.get_quat().to(self.device) for lk in self.seg_links], dim=1)
        cube_pos = self.cube.get_pos().to(self.device)
        cube_quat = self.cube.get_quat().to(self.device)
        return self.seg_renderer.render(
            link_pos,
            link_quat,
            cube_pos,
            cube_quat,
            cam_pos_offset=self.cam_pos_offset,
            add_noise=add_noise,
        )

    def get_observations(self) -> dict[str, torch.Tensor]:
        hist_flat = self.history.reshape(self.n_envs, -1)
        tcp_pos, _, _, _ = self._get_tcp_state()
        cube_pos = self.cube.get_pos().to(self.device)
        rel_cube = (cube_pos - tcp_pos) + torch.randn_like(cube_pos) * self.cfg.noise_rel_cube
        # Normalize relative cube position to [-1, 1] using workspace half-extent (0.25m)
        rel_cube_norm = torch.clamp(rel_cube / self.tcp_pos_half, -1.0, 1.0)
        teacher_obs = torch.cat([hist_flat, rel_cube_norm], dim=-1)

        obs = {
            "teacher": teacher_obs,
            "proprio": hist_flat,
        }
        if self.cfg.render_seg:
            obs["seg"] = self._render_seg()
        return obs

    def _randomize_dynamics(self, env_ids: torch.Tensor) -> None:
        """Randomize joint kp, kv, and link COM (COG) for the specified environments."""
        n = len(env_ids)
        kp_scale = torch.empty((n, len(self.all_dofs)), device=self.device).uniform_(*self.cfg.dr_kp_range)
        kv_scale = torch.empty((n, len(self.all_dofs)), device=self.device).uniform_(*self.cfg.dr_kv_range)
        kp = self.base_kp.unsqueeze(0) * kp_scale
        kv = self.base_kv.unsqueeze(0) * kv_scale
        self.robot.set_dofs_kp(kp, self.all_dofs, envs_idx=env_ids)
        self.robot.set_dofs_kv(kv, self.all_dofs, envs_idx=env_ids)

        if self.cfg.dr_com_shift > 0.0:
            com = self.base_com[env_ids].clone()
            com += (torch.rand_like(com) * 2.0 - 1.0) * self.cfg.dr_com_shift
            self.robot.set_links_COM(com, envs_idx=env_ids)

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)

        # Randomize dynamics (kp, kv, COG)
        self._randomize_dynamics(env_ids)

        # Randomize arm starting configuration
        q_init = self.ready_q.unsqueeze(0).repeat(n, 1)
        q_init[:, :6] += (torch.rand((n, 6), device=self.device) * 2.0 - 1.0) * self.arm_reset_range
        q_init[:, 6:8] = torch.empty((n, 1), device=self.device).uniform_(0.015, 0.025).expand(-1, 2)
        q_init = torch.clamp(q_init, self.dof_lower, self.dof_upper)

        self.robot.set_dofs_position(q_init, self.all_dofs, zero_velocity=True, envs_idx=env_ids)
        self.robot.control_dofs_position(q_init, self.all_dofs, envs_idx=env_ids)
        self.target_q[env_ids] = q_init

        # Initialize TCP targets from actual reset TCP pose, clipped to safety cube
        tcp_pos, tcp_euler, _, _ = self._get_tcp_state()
        self.target_tcp_pos[env_ids] = torch.clamp(tcp_pos[env_ids], self.tcp_pos_min, self.tcp_pos_max)
        self.target_tcp_euler[env_ids] = torch.clamp(
            tcp_euler[env_ids], -self.tcp_euler_limit, self.tcp_euler_limit
        )

        # Randomize cube position & yaw in reachable workspace
        cx = torch.empty(n, device=self.device).uniform_(0.18, 0.30)
        cy = torch.empty(n, device=self.device).uniform_(-0.08, 0.08)
        cz = torch.full((n,), self.cfg.cube_size * 0.5 + 0.001, device=self.device)
        cube_pos = torch.stack([cx, cy, cz], dim=-1)

        yaw = torch.empty(n, device=self.device).uniform_(-np.pi, np.pi)
        cube_quat = torch.zeros((n, 4), device=self.device)
        cube_quat[:, 0] = torch.cos(yaw * 0.5)
        cube_quat[:, 3] = torch.sin(yaw * 0.5)

        self.cube.set_pos(cube_pos, zero_velocity=True, envs_idx=env_ids)
        self.cube.set_quat(cube_quat, zero_velocity=True, envs_idx=env_ids)

        self.step_count[env_ids] = 0
        self.prev_actions[env_ids] = 0.0
        self.prev_tcp_vel[env_ids] = 0.0
        self.success_buf[env_ids] = False
        # Randomize wrist camera mount position per episode
        r = self.wrist_cam_spec.pos_rand_range
        self.cam_pos_offset[env_ids] = (torch.rand((n, 3), device=self.device) * 2.0 - 1.0) * r

        # Fill history buffer with initial noisy TCP proprio frame
        frame = self._compute_proprio_frame()
        self.history[env_ids] = frame[env_ids].unsqueeze(1).repeat(1, self.cfg.history_len, 1)

    def reset(self, randomize_first_episode: bool = True) -> dict[str, torch.Tensor]:
        all_ids = torch.arange(self.n_envs, device=self.device)
        self.reset_idx(all_ids)
        if randomize_first_episode:
            # Stagger initial episode lengths so envs do not terminate in lockstep
            self.step_count[:] = torch.randint(0, self.max_steps, (self.n_envs,), device=self.device)
        self.scene.step()
        tcp_pos, tcp_euler, _, _ = self._get_tcp_state()
        self.target_tcp_pos[:] = torch.clamp(tcp_pos, self.tcp_pos_min, self.tcp_pos_max)
        self.target_tcp_euler[:] = torch.clamp(tcp_euler, -self.tcp_euler_limit, self.tcp_euler_limit)
        frame = self._compute_proprio_frame()
        self.history[:] = frame.unsqueeze(1).repeat(1, self.cfg.history_len, 1)
        return self.get_observations()

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        actions = torch.clamp(actions, -1.0, 1.0)

        # 1) Single-stage TCP offset command (no double integrator -> eliminates oscillation)
        tcp_pos, tcp_euler, ee_rot, _ = self._get_tcp_state()
        des_tcp_pos = torch.clamp(
            tcp_pos + actions[:, 0:3] * self.cfg.pos_scale,
            self.tcp_pos_min,
            self.tcp_pos_max,
        )
        des_tcp_euler = torch.clamp(
            tcp_euler + actions[:, 3:6] * self.cfg.rot_scale,
            -self.tcp_euler_limit,
            self.tcp_euler_limit,
        )

        # 2) Compute TCP pose error -> single-stage batched DLS Jacobian IK at TCP
        pos_err = des_tcp_pos - tcp_pos
        R_target = torch.einsum("ij,njk->nik", self.ready_rot, euler_xyz_to_rotmat(des_tcp_euler))
        R_err = torch.bmm(R_target, ee_rot.transpose(1, 2))
        rot_err = 0.5 * torch.stack(
            [
                R_err[:, 2, 1] - R_err[:, 1, 2],
                R_err[:, 0, 2] - R_err[:, 2, 0],
                R_err[:, 1, 0] - R_err[:, 0, 1],
            ],
            dim=-1,
        )
        dx = torch.cat([pos_err, rot_err], dim=-1)  # [N, 6]

        J_tcp = self._get_tcp_jacobian(ee_rot)
        JJt = torch.bmm(J_tcp, J_tcp.transpose(1, 2))
        eye6 = torch.eye(6, device=self.device).unsqueeze(0)
        dq_arm = torch.bmm(
            J_tcp.transpose(1, 2),
            torch.linalg.solve(JJt + (self.cfg.ik_damping ** 2) * eye6, dx.unsqueeze(-1)),
        ).squeeze(-1)
        dq_arm = torch.clamp(dq_arm, -self.cfg.max_dq_step, self.cfg.max_dq_step)

        cur_q = self.robot.get_dofs_position(self.all_dofs).to(self.device)
        self.target_q[:, :6] = torch.clamp(cur_q[:, :6] + dq_arm, self.dof_lower[:6], self.dof_upper[:6])

        # Gripper command: -1 = fully open (0.025m), +1 = fully closed with PID squeeze (-0.004m)
        grip_target = 0.025 - (actions[:, 6:7] + 1.0) * 0.5 * 0.029
        self.target_q[:, 6:8] = grip_target.expand(-1, 2)

        # Control at 10 Hz only; let Genesis internal 200 Hz PD + gravity_compensation handle substeps
        self.robot.control_dofs_position(self.target_q, self.all_dofs)
        for _ in range(self.cfg.decimation):
            self.scene.step()

        self.step_count += 1

        # Shift 16-frame history and append new noisy TCP proprio frame
        new_frame = self._compute_proprio_frame()
        self.history = torch.roll(self.history, shifts=-1, dims=1)
        self.history[:, -1, :] = new_frame

        # Reward: reach cube, lift off table, move cube to fixed target point, smoothness, ground-hit fail
        tcp_pos, _, ee_rot, ee_pos = self._get_tcp_state()
        cube_pos = self.cube.get_pos().to(self.device)
        dist = torch.norm(cube_pos - tcp_pos, dim=-1)

        cube_z = cube_pos[:, 2]
        lift_height = torch.clamp(cube_z - self.cfg.cube_size * 0.5, min=0.0)
        off_ground = cube_z > (self.cfg.cube_size * 0.5 + 0.008)
        cube_to_target = torch.norm(cube_pos - self.target_pos.unsqueeze(0), dim=-1)
        at_target = cube_to_target < self.cfg.target_tol

        # Physical TCP linear + angular velocity & acceleration for smoothness penalty
        J_tcp = self._get_tcp_jacobian(ee_rot)
        qvel = self.robot.get_dofs_velocity(self.all_dofs).to(self.device)
        tcp_vel6 = torch.bmm(J_tcp, qvel[:, :6].unsqueeze(-1)).squeeze(-1)  # [N, 6]
        tcp_acc6 = (tcp_vel6 - self.prev_tcp_vel) / (self.cfg.dt * self.cfg.decimation)
        self.prev_tcp_vel = tcp_vel6.clone()

        # Finger retention penalty: gentle so policy still closes/opens to grasp
        finger_qvel = qvel[:, 6:8]
        d_grip_act = actions[:, 6] - self.prev_actions[:, 6]
        r_finger = -0.5 * (finger_qvel ** 2).sum(dim=-1) - 0.05 * (d_grip_act ** 2)

        # Keypoint alignment reward (borrowed from Genesis examples/manipulation):
        # aligns TCP position AND downward grasp orientation simultaneously
        rel_rot = torch.einsum("ij,njk->nik", self.ready_rot.transpose(0, 1), ee_rot)
        kp_tcp = tcp_pos.unsqueeze(1) + torch.einsum("nij,kj->nki", rel_rot, self.kp_offsets)
        kp_cube = cube_pos.unsqueeze(1) + self.kp_offsets.unsqueeze(0)
        kp_dist = torch.norm(kp_tcp - kp_cube, dim=-1).sum(dim=-1)
        r_kp = 2.5 * torch.exp(-3.0 * kp_dist)

        # Grasp enclosure reward: close when aligned at cube, stay open while approaching
        finger_q = self.robot.get_dofs_position(self.finger_dofs).to(self.device).mean(dim=-1)
        near_cube = dist < 0.022
        r_grasp = torch.where(
            near_cube,
            2.5 * (1.0 - finger_q / 0.025),
            0.2 * (finger_q / 0.025),
        )

        r_lift = 5.0 * torch.clamp(lift_height / 0.05, 0.0, 1.0)
        r_target = torch.where(
            off_ground,
            20.0 * (1.0 - torch.tanh(6.0 * cube_to_target)) + 10.0 * at_target.float(),
            torch.zeros_like(cube_to_target),
        )
        r_vel_acc = (
            -0.25 * (tcp_vel6[:, :3] ** 2).sum(dim=-1)
            - 0.03 * (tcp_acc6[:, :3] ** 2).sum(dim=-1)
            - 0.15 * (tcp_vel6[:, 3:6] ** 2).sum(dim=-1)
            - 0.01 * (tcp_acc6[:, 3:6] ** 2).sum(dim=-1)
        )
        # Magnitude L2 on arm axes only (so holding gripper +1 squeeze has 0 steady-state cost);
        # differenced L2 on all 7 axes (including gripper) for smooth, stable control.
        r_action = -0.01 * (actions[:, :6] ** 2).sum(dim=-1) - 0.08 * ((actions - self.prev_actions) ** 2).sum(dim=-1)
        self.prev_actions = actions.clone()

        # Ground collision check: hit the ground = failed!
        hit_ground = (tcp_pos[:, 2] < self.cfg.ground_hit_z) | (ee_pos[:, 2] < 0.045)
        r_ground = -25.0 * hit_ground.float()

        rewards = r_kp + r_grasp + r_lift + r_target + r_vel_acc + r_finger + r_action + r_ground
        self.success_buf = (self.success_buf | at_target) & (~hit_ground)

        # Episode termination: horizon, hit ground, or cube knocked out of workspace
        out_of_bounds = (cube_pos[:, 0].abs() > 0.6) | (cube_pos[:, 1].abs() > 0.5)
        dones = (self.step_count >= self.max_steps) | out_of_bounds | hit_ground

        info = {
            "success": self.success_buf.clone(),
            "lifted": at_target.clone(),
            "hit_ground": hit_ground.clone(),
            "cube_z": cube_z.clone(),
            "dist": dist.clone(),
            "cube_to_target": cube_to_target.clone(),
            "ep_len": self.step_count.clone(),
            "rew_terms": {
                "r_kp": r_kp.mean(),
                "r_grasp": r_grasp.mean(),
                "r_lift": r_lift.mean(),
                "r_target": r_target.mean(),
                "r_vel_acc": r_vel_acc.mean(),
                "r_finger": r_finger.mean(),
                "r_action": r_action.mean(),
                "r_ground": r_ground.mean(),
                "total": rewards.mean(),
            },
        }

        done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            self.reset_idx(done_ids)

        obs = self.get_observations()
        return obs, rewards, dones, info
