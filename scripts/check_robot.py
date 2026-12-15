"""Verify the assembled A0912 + 2F-85 model and save numbers + figures for the report.

Checks
  1. Kinematics : our URDF->MJCF conversion vs Doosan's own MJCF (forward kinematics, random q)
  2. Joints     : limits in the model vs the URDF, position-servo step response, limit clamping
  3. Gripper    : open / closed finger gap and closing time
  4. Collision  : no self-contact at HOME, self-collision detection on random poses,
                  table contact, grasp-and-lift of the peg (friction / pad contact)
  5. IK         : accuracy over the task workspace
Outputs: report/figures/*.png and report/robot_check.json
"""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim import robot as R  # noqa: E402
from a0912sim.env import PegInHoleEnv  # noqa: E402
from a0912sim.ik import IK, down_quat, grasp_yaw  # noqa: E402
from a0912sim.paths import DOOSAN_DIR, ROBOT_DIR  # noqa: E402
from a0912sim.scene import FRONT_CAM, WRIST_CAM  # noqa: E402

FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RES: dict = {}
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- 1. kinematics cross-check
def check_fk():
    ref_path = DOOSAN_DIR / "dsr_description2/mujoco_models/a0912/a0912.xml"
    if not ref_path.exists():
        # The reference is Doosan's own MJCF from third_party/ (not in git; scripts/fetch_assets.py downloads it).
        # Skip only this check and keep the result already recorded in report/robot_check.json.
        print("FK cross-check skipped: run scripts/fetch_assets.py first to download Doosan's MJCF", flush=True)
        prev = ROOT / "report" / "robot_check.json"
        old = json.loads(prev.read_text(encoding="utf-8")).get("fk_vs_doosan_mjcf") if prev.exists() else None
        RES["fk_vs_doosan_mjcf"] = old or {"skipped": "third_party/doosan-robot2 not downloaded"}
        return
    ref_xml = ref_path.read_text()
    ref_xml = re.sub(r"<mesh [^>]*/>", "", ref_xml)            # meshes not needed for FK
    ref_xml = re.sub(r"<geom [^>]*/>", "", ref_xml)
    ref = mujoco.MjModel.from_xml_string(ref_xml)
    ours = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / "a0912.xml"))
    dr, do = mujoco.MjData(ref), mujoco.MjData(ours)
    br, bo = ref.body("link_6").id, ours.body("link_6").id
    qa_r = [ref.jnt_qposadr[ref.joint(j).id] for j in R.ARM_JOINTS]
    qa_o = [ours.jnt_qposadr[ours.joint(j).id] for j in R.ARM_JOINTS]
    lo = ours.jnt_range[[ours.joint(j).id for j in R.ARM_JOINTS], 0]
    hi = ours.jnt_range[[ours.joint(j).id for j in R.ARM_JOINTS], 1]
    perr, rerr = [], []
    for _ in range(500):
        q = rng.uniform(np.maximum(lo, -np.pi), np.minimum(hi, np.pi))
        dr.qpos[qa_r] = q
        do.qpos[qa_o] = q
        mujoco.mj_kinematics(ref, dr)
        mujoco.mj_kinematics(ours, do)
        perr.append(np.linalg.norm(dr.xpos[br] - do.xpos[bo]))
        Rrel = dr.xmat[br].reshape(3, 3).T @ do.xmat[bo].reshape(3, 3)
        rerr.append(np.degrees(np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1, 1))))
    RES["fk_vs_doosan_mjcf"] = {"n": 500, "max_pos_err_mm": float(np.max(perr) * 1e3),
                                "max_rot_err_deg": float(np.max(rerr))}
    # q = 0 is the arm stretched straight up: flange height = 0.195 + 0.56 + 0.516 + 0.124
    do.qpos[qa_o] = 0
    mujoco.mj_kinematics(ours, do)
    RES["flange_height_at_zero_m"] = float(do.xpos[bo][2])


# ---------------------------------------------------------------- 2. joints
def check_joints(env: PegInHoleEnv):
    m, d = env.m, env.d
    table = []
    for i, j in enumerate(R.ARM_JOINTS):
        jid = m.joint(j).id
        table.append({"joint": j, "range_deg": np.degrees(m.jnt_range[jid]).round(1).tolist(),
                      "effort_Nm": float(R.URDF_EFFORT[i]), "vmax_deg_s": float(np.degrees(R.URDF_VELOCITY[i])),
                      "kp": float(R.ARM_KP[i]), "armature": float(R.ARM_ARMATURE[i])})
    RES["joints"] = table

    # Step response: +15 deg on one joint from HOME, raw servo (no 20 Hz rate limit).
    step = np.deg2rad(15)
    T = 1.0
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)
    resp = []
    for i in range(6):
        env.reset(seed=0)
        target = R.HOME.copy()
        target[i] += step
        d.ctrl[env.arm_act] = target
        ts, qs = [], []
        for k in range(int(T / m.opt.timestep)):
            mujoco.mj_step(m, d)
            ts.append(k * m.opt.timestep)
            qs.append(np.degrees(d.qpos[env.qadr[i]] - R.HOME[i]))
        qs = np.array(qs)
        rise = ts[int(np.argmax(qs >= 0.9 * 15))] if (qs >= 0.9 * 15).any() else float("nan")
        resp.append({"joint": R.ARM_JOINTS[i], "rise_90pct_s": float(rise),
                     "overshoot_deg": float(max(qs.max() - 15, 0)), "final_err_deg": float(15 - qs[-1])})
        ax = axes.flat[i]
        ax.plot(ts, qs, label="joint angle")
        ax.axhline(15, ls="--", c="k", lw=0.8, label="target")
        ax.set_title(R.ARM_JOINTS[i])
        ax.set_ylabel("deg from HOME")
        if i >= 3:
            ax.set_xlabel("time [s]")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Position-servo step response (+15 deg)")
    fig.tight_layout()
    fig.savefig(FIG / "joint_step_response.png", dpi=120)
    plt.close(fig)
    RES["step_response"] = resp

    # Limit clamping: command joint_3 beyond its +160 deg limit.
    env.reset(seed=0)
    j3 = m.joint("joint_3").id
    d.ctrl[env.arm_act[2]] = np.deg2rad(200)      # outside ctrlrange -> clamped by MuJoCo
    q_max = -np.inf
    for _ in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        q_max = max(q_max, d.qpos[env.qadr[2]])
    stop_pairs = sorted({" - ".join(sorted((m.body(m.geom_bodyid[c.geom1]).name,
                                            m.body(m.geom_bodyid[c.geom2]).name)))
                         for c in d.contact[:d.ncon] if c.dist < 0 and "peg" not in
                         (m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name)})
    # (a) with contacts: the elbow folds until the gripper hits link_1 (self-collision stops it).
    RES["joint3_servo_to_limit"] = {"commanded_deg": 200.0, "ctrlrange_deg": 160.0,
                                    "max_reached_deg": float(np.degrees(q_max)), "stopped_by": stop_pairs}
    # (b) the joint-limit constraint alone: actuators and contacts off, push J3 with 150 Nm.
    env.reset(seed=0)
    saved = m.opt.disableflags
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION | mujoco.mjtDisableBit.mjDSBL_CONTACT
    q_max = -np.inf
    for _ in range(int(3.0 / m.opt.timestep)):
        d.qfrc_applied[:] = 0
        d.qfrc_applied[env.dadr[2]] = 150.0
        mujoco.mj_step(m, d)
        q_max = max(q_max, d.qpos[env.qadr[2]])
    m.opt.disableflags = saved
    RES["joint3_limit_constraint"] = {"applied_torque_Nm": 150.0,
                                      "limit_deg": float(np.degrees(m.jnt_range[j3][1])),
                                      "max_reached_deg": float(np.degrees(q_max))}


# ---------------------------------------------------------------- 3. gripper
def pad_gap(m, d) -> float:
    gl, gr = m.geom("gripper/left_pad1").id, m.geom("gripper/right_pad1").id
    half_thick = m.geom_size[gl][1]
    return float(np.linalg.norm(d.geom_xpos[gl] - d.geom_xpos[gr]) - 2 * half_thick)


def check_gripper(env: PegInHoleEnv):
    m, d = env.m, env.d
    env.reset(seed=0)
    for _ in range(250):
        mujoco.mj_step(m, d)
    open_gap = pad_gap(m, d)
    imgs = {"open": render_closeup(env)}
    d.ctrl[env.grip_act] = R.GRIPPER_CLOSED
    ts, gaps = [], []
    for k in range(int(1.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        ts.append(k * m.opt.timestep)
        gaps.append(pad_gap(m, d) * 1e3)
    imgs["closed"] = render_closeup(env)
    gaps = np.array(gaps)
    t95 = ts[int(np.argmax(gaps <= gaps[-1] + 0.05 * (open_gap * 1e3 - gaps[-1])))]
    RES["gripper"] = {"open_gap_mm": open_gap * 1e3, "closed_gap_mm": float(gaps[-1]),
                      "close_time_95pct_s": float(t95), "spec_stroke_mm": 85.0}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].imshow(imgs["open"]); ax[0].set_title(f"open: gap {open_gap*1e3:.1f} mm"); ax[0].axis("off")
    ax[1].imshow(imgs["closed"]); ax[1].set_title(f"closed: gap {gaps[-1]:.1f} mm"); ax[1].axis("off")
    ax[2].plot(ts, gaps); ax[2].set_xlabel("time [s]"); ax[2].set_ylabel("pad gap [mm]")
    ax[2].set_title("closing (ctrl 0 -> 255)")
    fig.tight_layout()
    fig.savefig(FIG / "gripper_open_close.png", dpi=120)
    plt.close(fig)


def render_closeup(env):
    r = mujoco.Renderer(env.m, 360, 360)
    cam = mujoco.MjvCamera()
    p, _ = env.tcp_pose()
    cam.lookat[:] = p + [0, 0, 0.05]
    cam.distance, cam.azimuth, cam.elevation = 0.32, 90, -5   # fingers close along world x
    r.update_scene(env.d, cam)
    img = r.render().copy()
    r.close()
    return img


# ---------------------------------------------------------------- 4. collision
def robot_geom_mask(m):
    names = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
    return np.array([n.startswith("link_") or n.startswith("gripper/") or n == "world" and
                     m.geom(g).name.startswith("col_") for g, n in enumerate(names)])


def self_contacts(m, d, mask):
    out = []
    for c in d.contact[:d.ncon]:
        if mask[c.geom1] and mask[c.geom2] and c.dist < 0:
            out.append((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name))
    return out


def check_collision(env: PegInHoleEnv, ik: IK):
    m, d = env.m, env.d
    mask = robot_geom_mask(m)
    env.reset(seed=0)
    home = self_contacts(m, d, mask)
    # Random poses: how often does the model report self-collision, and between which bodies.
    lo = m.jnt_range[[m.joint(j).id for j in R.ARM_JOINTS], 0]
    hi = m.jnt_range[[m.joint(j).id for j in R.ARM_JOINTS], 1]
    n, hits, pairs = 2000, 0, {}
    for _ in range(n):
        d.qpos[env.qadr] = rng.uniform(np.maximum(lo, -np.pi), np.minimum(hi, np.pi))
        mujoco.mj_forward(m, d)
        sc = self_contacts(m, d, mask)
        hits += bool(sc)
        for p in sc:
            k = " - ".join(sorted(p))
            pairs[k] = pairs.get(k, 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:6]
    RES["self_collision"] = {"contacts_at_home": home, "random_poses": n,
                             "poses_with_self_contact_pct": 100 * hits / n, "top_pairs": top}

    # Table contact: push the TCP 1 cm below the table surface and look at the contact.
    env.reset(seed=0)
    p, _ = env.tcp_pose()
    run_line(env, ik, np.array([p[0], p[1], -0.01]), 0.0, 3.0, grip=1.0)
    tbl = m.geom("table").id
    pen, force = 0.0, 0.0
    f6 = np.zeros(6)
    for i, c in enumerate(d.contact[:d.ncon]):
        if tbl in (c.geom1, c.geom2):
            pen = min(pen, c.dist)
            mujoco.mj_contactForce(m, d, i, f6)
            force += abs(f6[0])
    RES["table_contact"] = {"max_penetration_mm": -pen * 1e3, "normal_force_N": force,
                            "tcp_z_mm": float(env.tcp_pose()[0][2] * 1e3)}


# ---------------------------------------------------------------- grasp-and-lift
def run_line(env, ik, p_goal, yaw, duration, grip):
    """Move the TCP on a straight line to p_goal at constant speed (IK every 50 ms)."""
    p0, _ = env.tcp_pose()
    q = env.d.ctrl[env.arm_act].copy()
    n = max(1, int(round(duration * 20)))
    quat = down_quat(yaw)
    for k in range(1, n + 1):
        p = p0 + (p_goal - p0) * k / n
        q, *_ = ik.solve(q, p, quat, iters=50)
        env.step(np.r_[q, grip])


def hold(env, steps, grip):
    q = env.d.ctrl[env.arm_act].copy()
    for _ in range(steps):
        env.step(np.r_[q, grip])


def check_grasp(env: PegInHoleEnv, ik: IK):
    results = []
    for seed in range(5):
        env.reset(seed=seed)
        L = env.layout
        yaw = grasp_yaw(L.peg_yaw)
        top = env.task_state().peg_pos + [0, 0, env.cfg.peg_height / 2]
        grasp = top - [0, 0, 0.018]                       # pads cover the upper ~3 cm of the peg
        run_line(env, ik, grasp + [0, 0, 0.12], yaw, 2.0, 0.0)
        run_line(env, ik, grasp, yaw, 1.5, 0.0)
        hold(env, 10, 1.0)                                # close
        z0 = env.task_state().peg_pos[2]
        tcp0 = env.tcp_pose()[0][2]
        run_line(env, ik, grasp + [0, 0, 0.15], yaw, 1.5, 1.0)
        hold(env, 20, 1.0)                                # 1 s hold in the air
        ts = env.task_state()
        slip = (env.tcp_pose()[0][2] - tcp0) - (ts.peg_pos[2] - z0)
        results.append({"seed": seed, "lift_mm": float((ts.peg_pos[2] - z0) * 1e3),
                        "slip_mm": float(slip * 1e3), "tilt_deg": float(ts.tilt_deg)})
        if seed == 0:
            hi = render_views(env)             # robot holding the peg in the air
    RES["grasp_lift"] = results
    return hi


# ---------------------------------------------------------------- 5. IK accuracy
def check_ik(ik: IK):
    ok_n, perr, rerr = 0, [], []
    for _ in range(300):
        p = np.array([rng.uniform(0.45, 0.70), rng.uniform(-0.25, 0.25), rng.uniform(0.03, 0.30)])
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        q, ok, ep, er = ik.solve(R.HOME, p, down_quat(yaw), iters=300)
        ok_n += ok
        perr.append(ep)
        rerr.append(er)
    RES["ik"] = {"n": 300, "converged_pct": 100 * ok_n / 300, "p99_pos_err_mm": float(np.percentile(perr, 99) * 1e3),
                 "p99_rot_err_deg": float(np.degrees(np.percentile(rerr, 99)))}


# ---------------------------------------------------------------- figures
def render_views(env):
    m, d = env.m, env.d
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.35, 0.0, 0.3]
    cam.distance, cam.azimuth, cam.elevation = 1.9, 140, -22
    r.update_scene(d, cam)
    vis = r.render().copy()
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 0, 1, 0, 0]               # hide visual group 2, show collision group 3
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = True
    r.update_scene(d, cam, scene_option=opt)
    col = r.render().copy()
    r.close()
    return vis, col


def save_overview(env, views):
    vis, col = views
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].imshow(vis); ax[0].set_title("visual meshes (Doosan A0912 + Robotiq 2F-85)")
    ax[1].imshow(col); ax[1].set_title("collision geometry (convex hull per mesh part, pad boxes)")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "robot_visual_vs_collision.png", dpi=120)
    plt.close(fig)
    env.reset(seed=0)
    f, w = env.render(FRONT_CAM), env.render(WRIST_CAM)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.4))
    ax[0].imshow(f); ax[0].set_title(f"front camera {f.shape[1]}x{f.shape[0]}")
    ax[1].imshow(w); ax[1].set_title(f"wrist camera {w.shape[1]}x{w.shape[0]}")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "camera_views.png", dpi=120)
    plt.close(fig)


def main():
    env = PegInHoleEnv()
    ik = IK(env.m)
    check_fk()
    check_joints(env)
    check_gripper(env)
    check_collision(env, ik)
    views = check_grasp(env, ik)
    check_ik(ik)
    save_overview(env, views)
    out = ROOT / "report" / "robot_check.json"
    out.write_text(json.dumps(RES, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps(RES, indent=1, default=str))


if __name__ == "__main__":
    main()
