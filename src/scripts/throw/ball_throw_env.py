"""MuJoCo environment for throwing a 40 mm ball with the Robodyno 6-DOF spoon arm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import mujoco

REPO_ROOT = Path(__file__).resolve().parents[3]
SPOON_URDF = REPO_ROOT / "assets" / "robodyno_arm" / "robodyno_arm_spoon.urdf"

JOINT_NAMES = ("j1", "j2", "j3", "j4", "j5", "j6")
EFFORT_LIMITS = np.array([13.38, 13.38, 13.38, 13.38, 3.10, 3.10], dtype=float)
# Measured real-hardware speed ceiling on j1-j4 (~3.85 rad/s on 65.5:1 gearbox)
VEL_LIMITS = np.array([3.85, 3.85, 3.85, 3.85, 25.76, 25.76], dtype=float)
ARMATURE = np.array([0.02, 0.02, 0.02, 0.02, 0.005, 0.005], dtype=float)

# Seated ball center in link6 frame: ee_link (0, 0, 0.091) + spoon_ball (0, 0, 0.150)
SPOON_BALL_OFFSET_LINK6 = np.array([0.0, 0.0, 0.241], dtype=float)
BALL_RADIUS = 0.02


@dataclass
class ThrowObs:
    qpos: np.ndarray            # (6,) joint positions [rad]
    qvel: np.ndarray            # (6,) joint velocities [rad/s]
    qtor: np.ndarray            # (6,) applied joint torques [Nm]
    target_position: np.ndarray # (3,) target [x, y, z] in world frame [m]
    ball_mass: float            # ball mass [kg]


def build_throw_model(
    urdf_path: Path = SPOON_URDF,
    ball_mass: float = 0.0027,
    target_position: np.ndarray = np.array([0.85, 0.0, 0.02]),
    timestep: float = 0.002,
) -> mujoco.MjModel:
    """Build a MuJoCo MjModel combining robodyno_arm_spoon.urdf with a ball, floor, and target."""
    spec = mujoco.MjSpec.from_file(str(urdf_path))
    spec.option.timestep = timestep
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Fix base_link to world (URDF without freejoint is already fixed)
    # Add spoon_ball site on link6
    link6 = spec.body("link6")
    site = link6.add_site()
    site.name = "spoon_ball"
    site.pos = SPOON_BALL_OFFSET_LINK6.tolist()
    site.size = [0.005, 0.005, 0.005]
    site.rgba = [0.1, 0.9, 0.2, 0.0]  # invisible helper site

    # Set realistic motor rotor armature on j1-j6 and add motor (torque) actuators
    for jname, eff, arm in zip(JOINT_NAMES, EFFORT_LIMITS, ARMATURE):
        jnt = spec.joint(jname)
        jnt.armature = float(arm)
        act = spec.add_actuator()
        act.name = f"act_{jname}"
        act.target = jname
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        act.ctrllimited = True
        act.ctrlrange = [-float(eff), float(eff)]

    # Bright lighting & classic MuJoCo blue checkerboard infinite floor
    light1 = spec.worldbody.add_light()
    light1.pos = [1.5, -1.5, 3.0]
    light1.dir = [-0.4, 0.4, -1.0]
    light1.diffuse = [0.95, 0.95, 0.95]
    light1.specular = [0.3, 0.3, 0.3]
    light1.ambient = [0.35, 0.35, 0.38]

    light2 = spec.worldbody.add_light()
    light2.pos = [-1.5, 1.5, 2.5]
    light2.dir = [0.4, -0.4, -1.0]
    light2.diffuse = [0.55, 0.55, 0.60]
    light2.specular = [0.1, 0.1, 0.1]

    tex_sky = spec.add_texture()
    tex_sky.name = "skybox"
    tex_sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    tex_sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    tex_sky.rgb1 = [0.65, 0.80, 0.95]
    tex_sky.rgb2 = [0.25, 0.45, 0.70]
    tex_sky.width = 512
    tex_sky.height = 3072

    tex_grid = spec.add_texture()
    tex_grid.name = "grid_tex"
    tex_grid.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex_grid.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex_grid.rgb1 = [0.22, 0.36, 0.52]
    tex_grid.rgb2 = [0.45, 0.62, 0.78]
    tex_grid.width = 512
    tex_grid.height = 512

    mat_grid = spec.add_material()
    mat_grid.name = "grid_mat"
    mat_grid.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
    mat_grid.texuniform = True
    mat_grid.texrepeat = [2.0, 2.0]
    mat_grid.reflectance = 0.15

    # Infinite floor plane
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.05]
    floor.material = "grid_mat"
    floor.friction = [0.6, 0.005, 0.0001]

    # World frame axes at origin (+X red, +Y green, +Z blue, 0.35 m long, visual only)
    for axis_name, fromto, rgba in (
        ("world_axis_x", [0.0, 0.0, 0.005, 0.35, 0.0, 0.005], [0.95, 0.15, 0.15, 1.0]),
        ("world_axis_y", [0.0, 0.0, 0.005, 0.0, 0.35, 0.005], [0.15, 0.85, 0.15, 1.0]),
        ("world_axis_z", [0.0, 0.0, 0.005, 0.0, 0.0, 0.355], [0.15, 0.35, 0.95, 1.0]),
    ):
        ax = spec.worldbody.add_geom()
        ax.name = axis_name
        ax.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        ax.fromto = fromto
        ax.size = [0.008, 0.0, 0.0]
        ax.rgba = rgba
        ax.contype = 0
        ax.conaffinity = 0

    # Visual target marker (no collision)
    tgt = spec.worldbody.add_geom()
    tgt.name = "target_marker"
    tgt.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    tgt.size = [0.06, 0.005, 0.0]
    tgt.pos = [float(target_position[0]), float(target_position[1]), float(target_position[2])]
    tgt.rgba = [0.95, 0.20, 0.20, 0.85]
    tgt.contype = 0
    tgt.conaffinity = 0

    # Inner bullseye dot
    bullseye = spec.worldbody.add_geom()
    bullseye.name = "target_bullseye"
    bullseye.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    bullseye.size = [0.02, 0.006, 0.0]
    bullseye.pos = [float(target_position[0]), float(target_position[1]), float(target_position[2])]
    bullseye.rgba = [1.0, 0.95, 0.2, 0.95]
    bullseye.contype = 0
    bullseye.conaffinity = 0

    # Free-body ping-pong ball
    ball_body = spec.worldbody.add_body()
    ball_body.name = "ball"
    ball_body.pos = [0.0, -0.282, 0.655]
    ball_jnt = ball_body.add_freejoint()
    ball_jnt.name = "ball_free"

    ball_geom = ball_body.add_geom()
    ball_geom.name = "ball_geom"
    ball_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    ball_geom.size = [BALL_RADIUS, 0.0, 0.0]
    ball_geom.mass = float(ball_mass)
    ball_geom.rgba = [1.0, 0.98, 0.90, 1.0]
    ball_geom.friction = [0.3, 0.005, 0.0001]
    ball_geom.solref = [0.006, 1.0]

    return spec.compile()


class BallThrowEnv:
    """MuJoCo environment with torque-controlled Robodyno spoon arm and a 40 mm ball."""

    def __init__(
        self,
        target_position: np.ndarray = np.array([0.85, 0.0, 0.02]),
        ball_mass: float = 0.0027,
        timestep: float = 0.002,
    ):
        self.target_position = np.asarray(target_position, dtype=float)
        self.ball_mass = float(ball_mass)
        self.timestep = float(timestep)
        self.model = build_throw_model(
            ball_mass=self.ball_mass,
            target_position=self.target_position,
            timestep=self.timestep,
        )
        self.data = mujoco.MjData(self.model)
        self.spoon_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "spoon_ball")
        self.ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.ball_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        ]
        self.ball_qvel_adr = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        ]
        self._last_torque = np.zeros(6, dtype=float)

    def reset(self, q0: np.ndarray | None = None, settle_steps: int = 100) -> ThrowObs:
        """Reset arm to q0 (default zero pose) and place ball seated in the spoon."""
        mujoco.mj_resetData(self.model, self.data)
        if q0 is not None:
            self.data.qpos[:6] = np.asarray(q0, dtype=float)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Place ball slightly above spoon_ball site and let it settle
        site_pos = self.data.site_xpos[self.spoon_site_id].copy()
        self.data.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3] = site_pos + np.array([0.0, 0.0, 0.003])
        self.data.qpos[self.ball_qpos_adr + 3 : self.ball_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        q_hold = self.data.qpos[:6].copy()
        for _ in range(settle_steps):
            self.step_pd(q_hold, np.zeros(6))
        return self.get_obs()

    def get_obs(self) -> ThrowObs:
        return ThrowObs(
            qpos=self.data.qpos[:6].copy(),
            qvel=self.data.qvel[:6].copy(),
            qtor=self._last_torque.copy(),
            target_position=self.target_position.copy(),
            ball_mass=self.ball_mass,
        )

    @property
    def ball_pos(self) -> np.ndarray:
        return self.data.xpos[self.ball_body_id].copy()

    @property
    def ball_vel(self) -> np.ndarray:
        return self.data.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 3].copy()

    @property
    def spoon_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.spoon_site_id].copy()

    def step_torque(self, torque: np.ndarray) -> ThrowObs:
        tau = np.clip(np.asarray(torque, dtype=float), -EFFORT_LIMITS, EFFORT_LIMITS)
        # Enforce real-hardware motor velocity ceiling (back-EMF / internal vel limit):
        # prevent torque from accelerating a joint beyond VEL_LIMITS.
        dq = self.data.qvel[:6]
        over_pos = (dq >= VEL_LIMITS) & (tau > 0.0)
        over_neg = (dq <= -VEL_LIMITS) & (tau < 0.0)
        tau = np.where(over_pos | over_neg, 0.0, tau)
        self.data.ctrl[:6] = tau
        self._last_torque = tau.copy()
        mujoco.mj_step(self.model, self.data)
        return self.get_obs()

    def step_pd(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        kp: np.ndarray | None = None,
        kd: np.ndarray | None = None,
        tau_ff: np.ndarray | None = None,
    ) -> ThrowObs:
        """Low-level joint PD + gravity compensation (mimics Robodyno position/velocity mode)."""
        if kp is None:
            kp = np.array([80.0, 100.0, 80.0, 60.0, 15.0, 15.0])
        if kd is None:
            kd = np.array([4.0, 5.0, 4.0, 3.0, 0.4, 0.4])
        q = self.data.qpos[:6]
        dq = self.data.qvel[:6]
        # Gravity + Coriolis compensation from MuJoCo qfrc_bias[:6]
        tau = kp * (q_des - q) + kd * (dq_des - dq) + self.data.qfrc_bias[:6]
        if tau_ff is not None:
            tau = tau + tau_ff
        return self.step_torque(tau)
