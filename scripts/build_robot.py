"""Build the simulation model: Doosan A0912 (URDF) + Robotiq 2F-85 (Menagerie MJCF) -> one MJCF.

Steps
1. Convert Doosan .dae meshes (mm) to STL in metres with trimesh (MuJoCo cannot read .dae).
2. Rewrite the URDF so it points at the STL files and carries a <mujoco> compiler block.
3. Load the URDF with MjSpec (MuJoCo's own URDF importer), then add what a URDF cannot express:
   position servos, armature/damping, gravity compensation, visual/collision geom split, flange site.
4. Attach the Menagerie 2F-85 at the flange with MjSpec attach.
5. Save assets/robot/a0912.xml (arm only) and assets/robot/a0912_2f85.xml (arm + gripper).

Run scripts/fetch_assets.py first.
"""
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from a0912sim import robot as R  # noqa: E402
from a0912sim.paths import DOOSAN_DIR, MENAGERIE_DIR, ROBOT_DIR  # noqa: E402

DSR = DOOSAN_DIR / "dsr_description2"
URDF_IN = DSR / "urdf" / "a0912.white.urdf"
MESH_OUT = ROBOT_DIR / "meshes"

# Colours for the white A0912 variant. Part -> colour follows the material pattern of
# Doosan's own MJCF (metal = joint housings, blue = arm shells in the blue variant).
WHITE = [0.94, 0.94, 0.94, 1]
GREY = [0.62, 0.62, 0.64, 1]
LED = [0.02, 0.9, 0.98, 1]
PART_RGBA = {"0_0": GREY, "1_0": GREY, "1_1": WHITE, "1_2": LED, "2_0": WHITE, "2_1": WHITE,
             "2_2": WHITE, "3_0": GREY, "3_1": WHITE, "4_0": WHITE, "4_1": WHITE, "5_0": GREY,
             "5_1": WHITE, "6_0": GREY}


def convert_meshes() -> None:
    out = MESH_OUT / "a0912"
    out.mkdir(parents=True, exist_ok=True)
    for dae in sorted((DSR / "meshes" / "a0912_white").glob("*.dae")):
        mesh = trimesh.load(dae, force="mesh")
        mesh.apply_scale(0.001)  # mm -> m (URDF uses scale="0.001")
        mesh.merge_vertices()
        mesh.export(out / (dae.stem + ".stl"))
    # Menagerie gripper meshes are copied as-is (already STL, scaled in the MJCF).
    g_out = MESH_OUT / "2f85"
    g_out.mkdir(parents=True, exist_ok=True)
    for stl in (MENAGERIE_DIR / "robotiq_2f85" / "assets").glob("*.stl"):
        shutil.copy2(stl, g_out / stl.name)


def write_mujoco_urdf() -> Path:
    tree = ET.parse(URDF_IN)
    robot = tree.getroot()
    for link in robot.findall("link"):
        for vis in link.findall("visual"):
            link.remove(vis)  # visual == collision geometry here; visuals are re-added in step 3
        for col in link.findall("collision"):
            mesh = col.find("geometry/mesh")
            part = Path(mesh.get("filename")).stem.replace("A0912_", "")
            mesh.set("filename", f"a0912/A0912_{part}.stl")
            mesh.attrib.pop("scale", None)
            col.set("name", f"col_{part}")
    mj = ET.SubElement(robot, "mujoco")
    ET.SubElement(mj, "compiler", meshdir="meshes", balanceinertia="true",
                  discardvisual="true", fusestatic="false", strippath="false")
    out = ROBOT_DIR / "a0912_mujoco.urdf"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def build_arm(urdf_path: Path) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(urdf_path))
    spec.modelname = "a0912"
    # discardvisual was only needed to drop the URDF <visual> duplicates at import time; left on,
    # it would also delete the visual geoms added below and the gripper's visual geoms.
    spec.compiler.discardvisual = False
    spec.compiler.autolimits = True
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC   # as recommended by the Menagerie 2F-85
    spec.option.impratio = 10

    # Visual / collision split: collision geoms (convex hulls of each mesh part) live in group 3,
    # a contact-free visual copy with colour lives in group 2.
    for geom in list(spec.geoms):
        part = geom.name.replace("col_", "")
        geom.group = 3
        geom.rgba = [0.8, 0.3, 0.3, 0.4]
        parent = geom.parent
        vis = parent.add_geom()
        vis.name = f"vis_{part}"
        vis.type = mujoco.mjtGeom.mjGEOM_MESH
        vis.meshname = geom.meshname
        vis.contype = 0
        vis.conaffinity = 0
        vis.group = 2
        vis.density = 0
        vis.rgba = PART_RGBA.get(part, WHITE)
        geom.density = 0  # inertia comes from the URDF <inertial>, not from the meshes

    # Joints: armature/damping for numerical stability, gravity compensation applied through the
    # actuators (a real cobot controller compensates gravity too, see DECISIONS.md D4).
    for i, jname in enumerate(R.ARM_JOINTS):
        j = spec.joint(jname)
        j.armature = R.ARM_ARMATURE[i]
        j.damping = [R.ARM_DAMPING[i], 0.0, 0.0]  # MuJoCo 4.x: [linear, higher-order terms]
        j.actfrcrange = [-R.URDF_EFFORT[i], R.URDF_EFFORT[i]]
        j.actgravcomp = True
        # Stiff joint limits (MuJoCo's default limit is soft: 150 Nm pushed J3 5 deg past 160).
        j.solref_limit = [0.005, 1.0]
        j.solimp_limit = [0.95, 0.99, 0.001, 0.5, 2.0]
        a = spec.add_actuator()
        a.name = R.ARM_ACTUATORS[i]
        a.target = jname
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.set_to_position(kp=R.ARM_KP[i], dampratio=1.0)
        a.ctrlrange = j.range
        a.forcerange = [-R.URDF_EFFORT[i], R.URDF_EFFORT[i]]
    for body in spec.bodies:
        if body.name.startswith("link_"):
            body.gravcomp = 1.0

    flange = spec.body("link_6").add_site()
    flange.name = R.FLANGE_SITE
    flange.size = [0.005, 0.005, 0.005]
    flange.group = 5
    return spec


def attach_gripper(spec: mujoco.MjSpec) -> None:
    g = mujoco.MjSpec.from_file(str(MENAGERIE_DIR / "robotiq_2f85" / "2f85.xml"))
    for m in g.meshes:
        m.file = "2f85/" + Path(m.file).name
    g.compiler.meshdir = str(MESH_OUT)
    for b in g.bodies:
        if b.name not in ("world", ""):
            b.gravcomp = 1.0  # gripper weight is compensated together with the arm
    spec.site(R.FLANGE_SITE).attach_body(g.body("base_mount"), "gripper/", "")


NOTICE = """# Third-party assets in this folder

| Files | Source | License | Changes made here |
|---|---|---|---|
| meshes/a0912/*.stl, a0912_mujoco.urdf, a0912.xml, arm part of a0912_2f85.xml | [doosan-robot2](https://github.com/DoosanRobotics/doosan-robot2) `dsr_description2` @ {doosan} | Apache-2.0 (LICENSES/doosan-robot2-LICENSE) | .dae -> .stl (scaled mm -> m, vertices merged); URDF mesh paths rewritten; MJCF generated by MuJoCo's URDF importer; position actuators, armature, damping, gravity compensation, stiff joint limits, colours and a flange site added |
| meshes/2f85/*.stl, gripper part of a0912_2f85.xml | [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) `robotiq_2f85` @ {menagerie} | BSD-2-Clause, Copyright (c) 2013 ROS-Industrial (LICENSES/robotiq_2f85-LICENSE) | attached to the A0912 flange with MjSpec, names prefixed `gripper/`, gravity compensation enabled |

All files here are regenerated by `python scripts/fetch_assets.py && python scripts/build_robot.py`.
"""


def write_licenses() -> None:
    lic = ROBOT_DIR / "LICENSES"
    lic.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DOOSAN_DIR / "LICENSE", lic / "doosan-robot2-LICENSE")
    shutil.copy2(MENAGERIE_DIR / "robotiq_2f85" / "LICENSE", lic / "robotiq_2f85-LICENSE")
    doosan = (DOOSAN_DIR / "COMMIT").read_text().strip()
    menagerie = (MENAGERIE_DIR / "COMMIT").read_text().strip()
    (ROBOT_DIR / "NOTICE.md").write_text(NOTICE.format(doosan=doosan[:12], menagerie=menagerie[:12]),
                                         encoding="utf-8")


def main() -> None:
    ROBOT_DIR.mkdir(parents=True, exist_ok=True)
    convert_meshes()
    write_licenses()
    urdf = write_mujoco_urdf()

    arm = build_arm(urdf)
    arm.compile()
    (ROBOT_DIR / "a0912.xml").write_text(arm.to_xml(), encoding="utf-8")

    full = build_arm(urdf)
    full.modelname = "a0912_2f85"
    attach_gripper(full)
    full.meshdir = "meshes"
    m = full.compile()
    (ROBOT_DIR / "a0912_2f85.xml").write_text(full.to_xml(), encoding="utf-8")

    # Re-load from the saved file to be sure the XML is self-contained.
    m2 = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / "a0912_2f85.xml"))
    print(f"saved {ROBOT_DIR / 'a0912_2f85.xml'}")
    print(f"  nq={m2.nq} nv={m2.nv} nu={m2.nu} nbody={m2.nbody} ngeom={m2.ngeom} "
          f"neq={m2.neq} ntendon={m2.ntendon} nexclude={m2.nexclude}")
    print("  actuators:", [m2.actuator(i).name for i in range(m2.nu)])
    total = sum(m2.body_mass)
    print(f"  total mass {total:.2f} kg (arm URDF links + gripper)")
    assert m.nu == m2.nu


if __name__ == "__main__":
    main()
