"""Plot the 0.5m^3 TCP safety working area and reset randomization distributions."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch

import genesis as gs
from mmic_project.grab_cube.env import GrabCubeConfig, GrabCubeEnv


def _draw_box_3d(ax, lo, hi, color="tab:blue", alpha=0.08, edgecolor="tab:blue", lw=1.2, label=None):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ])
    faces = [
        [verts[0], verts[1], verts[2], verts[3]],
        [verts[4], verts[5], verts[6], verts[7]],
        [verts[0], verts[1], verts[5], verts[4]],
        [verts[2], verts[3], verts[7], verts[6]],
        [verts[1], verts[2], verts[6], verts[5]],
        [verts[4], verts[7], verts[3], verts[0]],
    ]
    poly = Poly3DCollection(faces, facecolors=color, linewidths=lw, edgecolors=edgecolor, alpha=alpha)
    ax.add_collection3d(poly)
    if label:
        ax.plot([], [], [], color=edgecolor, lw=lw, label=label)


def main() -> None:
    out_dir = Path("outputs/grab_cube_tcp")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run on CPU so we don't interfere with active GPU training
    gs.init(backend=gs.cpu, seed=0, logging_level="warning")
    cfg = GrabCubeConfig(n_envs=512, render_seg=False, seed=0)
    env = GrabCubeEnv(cfg)
    env.reset(randomize_first_episode=False)

    tcp_pos, tcp_euler, _, _ = env._get_tcp_state()
    tcp_pos = tcp_pos.cpu().numpy()
    tcp_euler = tcp_euler.cpu().numpy()
    cube_pos = env.cube.get_pos().cpu().numpy()
    finger_q = env.robot.get_dofs_position(env.finger_dofs).cpu().numpy().mean(axis=-1)

    # Also sample DR distributions matching env._randomize_dynamics
    rng = np.random.default_rng(0)
    kp_scale = rng.uniform(*cfg.dr_kp_range, size=512)
    kv_scale = rng.uniform(*cfg.dr_kv_range, size=512)
    com_shift_mm = rng.uniform(-cfg.dr_com_shift * 1e3, cfg.dr_com_shift * 1e3, size=512)

    fig = plt.figure(figsize=(16, 10), dpi=150)

    # 1) 3D Workspace & Reset Cloud
    ax1 = fig.add_subplot(2, 3, 1, projection="3d")
    _draw_box_3d(
        ax1, cfg.tcp_pos_min, cfg.tcp_pos_max,
        color="tab:blue", alpha=0.06, edgecolor="tab:blue", lw=1.2,
        label="TCP Safety Cube (0.5m³)",
    )
    _draw_box_3d(
        ax1, (0.18, -0.08, 0.0), (0.30, 0.08, 0.024),
        color="tab:orange", alpha=0.18, edgecolor="tab:orange", lw=1.2,
        label="Cube Spawn Area",
    )
    ax1.scatter(tcp_pos[:, 0], tcp_pos[:, 1], tcp_pos[:, 2], s=6, alpha=0.5, c="tab:green", label="Reset TCP Pos (512)")
    ax1.scatter(cube_pos[:, 0], cube_pos[:, 1], cube_pos[:, 2], s=6, alpha=0.5, c="tab:red", label="Reset Cube Pos (512)")
    ax1.scatter([0.0], [0.0], [0.0], s=60, c="black", marker="^", label="Robot Base (0,0,0)")
    ax1.set_xlim(-0.05, 0.55)
    ax1.set_ylim(-0.30, 0.30)
    ax1.set_zlim(0.0, 0.52)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.set_title("3D Working Area & Reset Cloud")
    ax1.legend(fontsize=7, loc="upper left")

    # 2) Top-Down XY View
    ax2 = fig.add_subplot(2, 3, 2)
    rect_safe = plt.Rectangle((0.0, -0.25), 0.50, 0.50, fill=True, facecolor="tab:blue", alpha=0.08, edgecolor="tab:blue", lw=1.5, label="Safety XY (0.5m × 0.5m)")
    rect_cube = plt.Rectangle((0.18, -0.08), 0.12, 0.16, fill=True, facecolor="tab:orange", alpha=0.18, edgecolor="tab:orange", lw=1.5, label="Cube Spawn XY")
    ax2.add_patch(rect_safe)
    ax2.add_patch(rect_cube)
    ax2.scatter(tcp_pos[:, 0], tcp_pos[:, 1], s=8, alpha=0.55, c="tab:green", label="Reset TCP XY")
    ax2.scatter(cube_pos[:, 0], cube_pos[:, 1], s=8, alpha=0.55, c="tab:red", label="Reset Cube XY")
    ax2.scatter([0.0], [0.0], s=70, c="black", marker="^", label="Robot Base")
    ax2.set_xlim(-0.05, 0.55)
    ax2.set_ylim(-0.30, 0.30)
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.3)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_title("Top-Down Working Area (XY)")
    ax2.legend(fontsize=7, loc="upper right")

    # 3) Side XZ View (with Ground-Hit Failure Plane & Lift Target)
    ax3 = fig.add_subplot(2, 3, 3)
    rect_xz = plt.Rectangle((0.0, 0.0), 0.50, 0.50, fill=True, facecolor="tab:blue", alpha=0.08, edgecolor="tab:blue", lw=1.5, label="Safety XZ (0.5m × 0.5m)")
    ax3.add_patch(rect_xz)
    ax3.axhline(cfg.ground_hit_z, color="crimson", ls="--", lw=1.5, label=f"Ground Hit Fail (z < {cfg.ground_hit_z:.3f}m)")
    ax3.axhline(cfg.lift_success_z, color="tab:purple", ls=":", lw=1.5, label=f"Lift Success (z > {cfg.lift_success_z:.3f}m)")
    ax3.scatter(tcp_pos[:, 0], tcp_pos[:, 2], s=8, alpha=0.55, c="tab:green", label="Reset TCP XZ")
    ax3.scatter(cube_pos[:, 0], cube_pos[:, 2], s=8, alpha=0.55, c="tab:red", label="Reset Cube XZ")
    ax3.set_xlim(-0.05, 0.55)
    ax3.set_ylim(-0.02, 0.52)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Z (m)")
    ax3.set_title("Side View (XZ) & Ground/Lift Thresholds")
    ax3.legend(fontsize=7, loc="upper right")

    # 4) Reset TCP Position Histograms
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.hist(tcp_pos[:, 0], bins=25, alpha=0.6, label=f"X (std={tcp_pos[:,0].std()*100:.1f} cm)")
    ax4.hist(tcp_pos[:, 1], bins=25, alpha=0.6, label=f"Y (std={tcp_pos[:,1].std()*100:.1f} cm)")
    ax4.hist(tcp_pos[:, 2], bins=25, alpha=0.6, label=f"Z (std={tcp_pos[:,2].std()*100:.1f} cm)")
    ax4.grid(True, alpha=0.3)
    ax4.set_xlabel("Position (m)")
    ax4.set_ylabel("Count")
    ax4.set_title("Arm Reset TCP Position Noise")
    ax4.legend(fontsize=8)

    # 5) Reset TCP Orientation (rx, ry, rz) vs Clip Limits
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.hist(tcp_euler[:, 0], bins=25, alpha=0.6, label=f"rx (clip ±{cfg.tcp_euler_limit[0]:.2f})")
    ax5.hist(tcp_euler[:, 1], bins=25, alpha=0.6, label=f"ry (clip ±{cfg.tcp_euler_limit[1]:.2f})")
    ax5.hist(tcp_euler[:, 2], bins=25, alpha=0.6, label=f"rz (clip ±{cfg.tcp_euler_limit[2]:.2f})")
    ax5.axvline(-cfg.tcp_euler_limit[0], color="tab:blue", ls="--", alpha=0.6)
    ax5.axvline(cfg.tcp_euler_limit[0], color="tab:blue", ls="--", alpha=0.6)
    ax5.grid(True, alpha=0.3)
    ax5.set_xlabel("Euler Angle rel. to Downward (rad)")
    ax5.set_ylabel("Count")
    ax5.set_title("Arm Reset TCP Orientation Noise")
    ax5.legend(fontsize=8)

    # 6) Domain Randomization (kp, kv, COG, gripper opening)
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.hist(kp_scale, bins=20, alpha=0.55, label=f"kp scale {cfg.dr_kp_range}")
    ax6.hist(kv_scale, bins=20, alpha=0.55, label=f"kv scale {cfg.dr_kv_range}")
    ax6_t = ax6.twiny()
    ax6_t.hist(com_shift_mm, bins=20, alpha=0.35, color="tab:purple", label=f"COG shift ±{cfg.dr_com_shift*1e3:.0f} mm")
    ax6.grid(True, alpha=0.3)
    ax6.set_xlabel("kp / kv Scale Factor")
    ax6_t.set_xlabel("Link COG Shift (mm)", color="tab:purple")
    ax6.set_ylabel("Count")
    ax6.set_title("Reset Dynamics Randomization (kp / kv / COG)")
    lines1, labels1 = ax6.get_legend_handles_labels()
    lines2, labels2 = ax6_t.get_legend_handles_labels()
    ax6.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

    fig.suptitle("Grab-Cube TCP Working Area (0.5m³) & Reset Randomization Distributions (N=512)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = out_dir / "workspace_and_reset.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved plot to {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
