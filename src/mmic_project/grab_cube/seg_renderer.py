"""Batched GPU direct geometric segmentation renderer (no RGB rendering).

Supports wrist-mounted camera attached to `gripper_base_link` with randomized
camera position per episode/step, directly raycasting camera pixels against
the cube OBB and robot self-link OBBs on GPU for all parallel environments.
Returns 2-channel segmentation mask: [cube_mask, self_mask].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class WristCameraSpec:
    # Local position in gripper_base_link frame, pulled slightly back so both gripper fingers
    # and the cube ahead of the jaws are clearly visible in the frame.
    local_pos: tuple[float, float, float] = (0.0, -0.015, -0.075)
    local_lookat: tuple[float, float, float] = (0.0, 0.115, 0.0)
    local_up: tuple[float, float, float] = (0.0, 0.0, -1.0)
    fov_deg: float = 65.0
    res: tuple[int, int] = (32, 32)  # (H, W)
    pos_rand_range: float = 0.010  # +/- 1.0 cm randomized wrist camera mount offset


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert Genesis (w, x, y, z) quaternions [..., 4] to rotation matrices [..., 3, 3]."""
    w, x, y, z = q.unbind(-1)
    tx, ty, tz = 2.0 * x, 2.0 * y, 2.0 * z
    twx, twy, twz = tx * w, ty * w, tz * w
    txx, txy, txz = tx * x, ty * x, tz * x
    tyy, tyz, tzz = ty * y, tz * y, tz * z
    r00 = 1.0 - (tyy + tzz)
    r01 = txy - twz
    r02 = txz + twy
    r10 = txy + twz
    r11 = 1.0 - (txx + tzz)
    r12 = tyz - twx
    r20 = txz - twy
    r21 = tyz + twx
    r22 = 1.0 - (txx + tyy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def _local_camera_rays(spec: WristCameraSpec, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (local_origin [3], local_ray_dirs [H*W, 3]) in gripper_base_link frame."""
    pos = torch.tensor(spec.local_pos, dtype=torch.float32, device=device)
    lookat = torch.tensor(spec.local_lookat, dtype=torch.float32, device=device)
    up = torch.tensor(spec.local_up, dtype=torch.float32, device=device)

    forward = lookat - pos
    forward = forward / (forward.norm() + 1e-8)
    right = torch.linalg.cross(forward, up)
    right = right / (right.norm() + 1e-8)
    cam_up = torch.linalg.cross(right, forward)

    H, W = spec.res
    half_h = math.tan(math.radians(spec.fov_deg) * 0.5)
    half_w = half_h * (W / H)

    ys = torch.linspace(1.0, -1.0, H, device=device) * half_h
    xs = torch.linspace(-1.0, 1.0, W, device=device) * half_w
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    dirs = (
        forward[None, None, :]
        + gx[..., None] * right[None, None, :]
        + gy[..., None] * cam_up[None, None, :]
    )
    dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)
    return pos, dirs.reshape(-1, 3)


def _ray_obb_intersect(
    ray_o: torch.Tensor,  # [N, 1, 3]
    ray_d: torch.Tensor,  # [N, P, 3]
    box_center: torch.Tensor,  # [N, B, 3]
    box_rot: torch.Tensor,  # [N, B, 3, 3] (local-to-world)
    box_half: torch.Tensor,  # [1, B, 3]
) -> torch.Tensor:
    """Slab ray-OBB intersection. Returns hit distance [N, B, P] (inf if miss)."""
    rel_o = ray_o - box_center  # [N, B, 3]
    o_loc = torch.einsum("nbij,nbi->nbj", box_rot, rel_o).unsqueeze(2)  # [N, B, 1, 3]
    d_loc = torch.einsum("nbij,npi->nbpj", box_rot, ray_d)

    inv_d = 1.0 / torch.where(d_loc.abs() < 1e-6, torch.full_like(d_loc, 1e-6), d_loc)
    half = box_half.unsqueeze(2)  # [1, B, 1, 3]
    t0 = (-half - o_loc) * inv_d
    t1 = (half - o_loc) * inv_d
    tmin = torch.minimum(t0, t1).amax(dim=-1)  # [N, B, P]
    tmax = torch.maximum(t0, t1).amin(dim=-1)  # [N, B, P]

    hit = (tmax >= torch.clamp(tmin, min=0.0)) & (tmax > 1e-4)
    t_hit = torch.where(tmin > 0.0, tmin, tmax)
    return torch.where(hit, t_hit, torch.full_like(t_hit, float("inf")))


class BatchedSegRenderer:
    """Direct GPU segmentation renderer for a single wrist-mounted camera."""

    # Collision OBBs in each link's local frame: (link_name, center_xyz, half_extents_xyz)
    ROBOT_LINK_BOXES: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
        ("base_link", (0.0, 0.0, 0.075), (0.038, 0.038, 0.066)),
        ("link1", (-0.010, 0.0, 0.123), (0.036, 0.033, 0.040)),
        ("link2", (0.092, 0.0, 0.108), (0.117, 0.028, 0.026)),
        ("link3", (0.092, 0.0, 0.111), (0.117, 0.028, 0.026)),
        ("link4", (-0.002, 0.0, 0.111), (0.028, 0.024, 0.028)),
        ("link5", (0.002, 0.0, 0.111), (0.028, 0.024, 0.028)),
        ("gripper_base_link", (0.0, 0.0315, 0.0), (0.028, 0.0315, 0.020)),
        ("gripper_right_finger", (-0.010, 0.092, 0.0), (0.009, 0.024, 0.006)),
        ("gripper_left_finger", (0.010, 0.092, 0.0), (0.009, 0.024, 0.006)),
    )

    def __init__(
        self,
        wrist_cam: WristCameraSpec,
        cube_size: float,
        device: torch.device,
        pixel_noise_prob: float = 0.015,
    ) -> None:
        self.wrist_cam = wrist_cam
        self.device = device
        self.pixel_noise_prob = pixel_noise_prob

        self.local_o, self.local_d = _local_camera_rays(wrist_cam, device)
        self.link_names = [b[0] for b in self.ROBOT_LINK_BOXES]
        self.wrist_link_idx = self.link_names.index("gripper_base_link")
        # Channel 1 segments ONLY the gripper links (gripper_base_link, gripper_right_finger, gripper_left_finger)
        self.gripper_link_start = self.wrist_link_idx
        self.link_local_centers = torch.tensor(
            [b[1] for b in self.ROBOT_LINK_BOXES], dtype=torch.float32, device=device
        )  # [L, 3]
        halfs = [b[2] for b in self.ROBOT_LINK_BOXES] + [
            (cube_size * 0.5, cube_size * 0.5, cube_size * 0.5)
        ]
        self.box_half = torch.tensor(halfs, dtype=torch.float32, device=device).unsqueeze(0)  # [1, L+1, 3]

    @torch.no_grad()
    def render(
        self,
        link_pos: torch.Tensor,  # [N, L, 3]
        link_quat: torch.Tensor,  # [N, L, 4]
        cube_pos: torch.Tensor,  # [N, 3]
        cube_quat: torch.Tensor,  # [N, 4]
        cam_pos_offset: torch.Tensor | None = None,  # [N, 3] per-env randomized local offset
        add_noise: bool = True,
    ) -> torch.Tensor:
        """Render 2-channel [cube_mask, self_mask] from the wrist camera.

        Returns tensor of shape [N, 2, H, W] in {0.0, 1.0}.
        """
        N = link_pos.shape[0]
        H, W = self.wrist_cam.res
        link_rot = quat_to_rotmat(link_quat)  # [N, L, 3, 3]
        cube_rot = quat_to_rotmat(cube_quat).unsqueeze(1)  # [N, 1, 3, 3]

        # World center of each link OBB = link_pos + R @ local_center
        link_world_c = link_pos + torch.einsum("nlij,lj->nli", link_rot, self.link_local_centers)
        box_center = torch.cat([link_world_c, cube_pos.unsqueeze(1)], dim=1)  # [N, L+1, 3]
        box_rot = torch.cat([link_rot, cube_rot], dim=1)  # [N, L+1, 3, 3]
        cube_idx = box_center.shape[1] - 1

        # Transform wrist camera origin and ray dirs from gripper_base_link to world frame
        w_pos = link_pos[:, self.wrist_link_idx, :]  # [N, 3]
        w_rot = link_rot[:, self.wrist_link_idx, :, :]  # [N, 3, 3]

        loc_o = self.local_o.view(1, 3).expand(N, 3)
        if cam_pos_offset is not None:
            loc_o = loc_o + cam_pos_offset
        if add_noise:
            loc_o = loc_o + torch.randn_like(loc_o) * 0.002  # small per-step vibration jitter

        ray_o = (w_pos + torch.einsum("nij,nj->ni", w_rot, loc_o)).unsqueeze(1)  # [N, 1, 3]
        ray_d = torch.einsum("nij,pj->npi", w_rot, self.local_d)  # [N, H*W, 3]

        dists = _ray_obb_intersect(ray_o, ray_d, box_center, box_rot, self.box_half)  # [N, L+1, P]
        min_dist, hit_idx = dists.min(dim=1)  # [N, P]
        valid = torch.isfinite(min_dist)

        cube_mask = (valid & (hit_idx == cube_idx)).float().view(N, H, W)
        # Segment ONLY the gripper links (gripper_base_link + right/left fingers)
        gripper_mask = (valid & (hit_idx >= self.gripper_link_start) & (hit_idx < cube_idx)).float().view(N, H, W)

        if add_noise and self.pixel_noise_prob > 0.0:
            flip_c = torch.rand_like(cube_mask) < self.pixel_noise_prob
            flip_g = torch.rand_like(gripper_mask) < self.pixel_noise_prob
            cube_mask = torch.where(flip_c, 1.0 - cube_mask, cube_mask)
            gripper_mask = torch.where(flip_g, 1.0 - gripper_mask, gripper_mask)

        return torch.stack([cube_mask, gripper_mask], dim=1)  # [N, 2, H, W]
