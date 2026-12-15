"""Scene = robot model + table + lights + cameras (+ peg and hole fixture)."""
import mujoco
import numpy as np

from .paths import ROBOT_DIR
from .task import TaskConfig

FRONT_CAM = "front"
WRIST_CAM = "wrist"
IMG_SIZE = 128


def look_at_quat(pos, target, up=(0, 0, 1)) -> np.ndarray:
    """Quaternion (w, x, y, z) of a MuJoCo camera at `pos` looking at `target` (camera looks along -z)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross((0, 1, 0), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    return q


# Wrist camera mounts in the gripper-base frame (z toward the fingertips, fingers close along y; the pinch
# point is at z = 0.145).
#   back : beside the gripper body along x, looking past the fingertips (models 1-3). A misalignment along the
#          gripper x axis (world y at the home wrist yaw) is nearly along its line of sight: a 6 mm offset moves the
#          fixture only ~1.4 px in the 128 px image.
#   side : beside the fingertips along y (the fingers' closing direction), 11 cm out and 12 cm down, looking at
#          the peg tip from the side. The same 6 mm offset moves the fixture ~4.9 px (x: 3.6 px). On a real robot
#          this is a camera on a bracket next to the fingers; it stays ~6 cm clear of the fixture during insertion.
WRIST_MOUNTS = {
    "back": {"pos": [0.095, 0.0, 0.0], "target": [0.0, 0.0, 0.19], "up": (1, 0, 0), "fovy": 75},
    "side": {"pos": [0.0, 0.11, 0.12], "target": [0.0, 0.0, 0.225], "up": (0, 1, 0), "fovy": 70},
}


def build_scene(cfg: TaskConfig | None = TaskConfig(), offscreen: int = 640) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ROBOT_DIR / "a0912_2f85.xml"))
    spec.modelname = "a0912_peg_in_hole"
    spec.visual.global_.offwidth = offscreen
    spec.visual.global_.offheight = offscreen
    spec.visual.quality.shadowsize = 2048
    spec.stat.center = [0.4, 0.0, 0.3]
    spec.stat.extent = 1.2

    tex = spec.add_texture(name="table_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.52, 0.45, 0.38], rgb2=[0.48, 0.41, 0.34], width=512, height=512)
    mat = spec.add_material(name="table_mat", texrepeat=[8, 8], reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.55, 0.6, 0.65],
                     rgb2=[0.15, 0.17, 0.2], width=256, height=256)

    wb = spec.worldbody
    # The robot base sits on the table: the table top is the z = 0 plane.
    table = wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.05],
                        material="table_mat")
    table.friction = [1.0, 0.005, 0.0001]
    wb.add_light(name="key", pos=[0.8, -0.6, 1.8], dir=[-0.3, 0.3, -1], diffuse=[0.7, 0.7, 0.7],
                 castshadow=True)
    wb.add_light(name="fill", pos=[0.0, 0.8, 1.5], dir=[0.3, -0.5, -1], diffuse=[0.35, 0.35, 0.35],
                 castshadow=False)

    # Fixed external camera opposite the robot, looking at the workspace.
    front_pos = [1.10, 0.0, 0.50]
    wb.add_camera(name=FRONT_CAM, pos=front_pos, quat=look_at_quat(front_pos, [0.55, 0.0, 0.03]),
                  fovy=42)
    # Wrist camera on the gripper body, offset from the tool axis and looking past the fingertips.
    mount = WRIST_MOUNTS[cfg.wrist_mount if cfg is not None else "back"]
    wpos, wb_target = np.array(mount["pos"]), np.array(mount["target"])
    spec.body("gripper/base").add_camera(name=WRIST_CAM, pos=wpos,
                                         quat=look_at_quat(wpos, wb_target, up=mount["up"]), fovy=mount["fovy"])

    if cfg is not None:
        add_task_objects(spec, cfg)
    return spec


def add_task_objects(spec: mujoco.MjSpec, cfg: TaskConfig) -> None:
    wb = spec.worldbody
    # Peg: free body, square cross-section.
    peg = wb.add_body(name="peg", pos=[cfg.peg_xy[0], cfg.peg_xy[1], cfg.peg_height / 2])
    peg.add_freejoint(name="peg_free")
    g = peg.add_geom(name="peg_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[cfg.peg_width / 2, cfg.peg_width / 2, cfg.peg_height / 2],
                     mass=cfg.peg_mass, rgba=[0.85, 0.25, 0.15, 1])
    g.friction = [1.0, 0.01, 0.0001]
    g.condim = 4                     # torsional friction keeps the peg from spinning in the grasp
    peg.add_site(name="peg_center", size=[0.003, 0.003, 0.003], group=5)

    # Hole fixture: mocap body (static, but its pose can be set per episode).
    fx = wb.add_body(name="fixture", mocap=True, pos=[cfg.hole_xy[0], cfg.hole_xy[1], 0])
    h, s, H = cfg.hole_width, cfg.fixture_size, cfg.fixture_height
    t = (s - h) / 2
    blue = [0.20, 0.35, 0.70, 1]
    walls = [  # (pos, half-size)
        ([0, +(h / 2 + t / 2), H / 2], [s / 2, t / 2, H / 2]),
        ([0, -(h / 2 + t / 2), H / 2], [s / 2, t / 2, H / 2]),
        ([+(h / 2 + t / 2), 0, H / 2], [t / 2, h / 2, H / 2]),
        ([-(h / 2 + t / 2), 0, H / 2], [t / 2, h / 2, H / 2]),
    ]
    for i, (p, sz) in enumerate(walls):
        w = fx.add_geom(name=f"fixture_wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=p, size=sz,
                        rgba=blue)
        w.friction = [0.6, 0.005, 0.0001]
    fx.add_site(name="hole_top", pos=[0, 0, H], size=[0.003, 0.003, 0.003], group=5)


def compile_scene(cfg: TaskConfig | None = TaskConfig()) -> tuple[mujoco.MjModel, mujoco.MjData]:
    m = build_scene(cfg).compile()
    return m, mujoco.MjData(m)
