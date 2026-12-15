"""Failure analysis from the per-step logs written by eval_policy.py / run_expert.py --traj.

    uv run python scripts/analyze_eval.py --tag main --expert outputs/eval/expert_eval.json

For each episode it finds the insertion attempt: the first step at which the peg's bottom face is within
3 mm of the hole's top plane while the peg axis is within 20 mm of the hole axis. At that moment it measures
  dx, dy    peg-axis offset at the top plane, in the hole frame (mm)
  yaw_err   peg yaw - hole yaw, wrapped to [-45, 45) because the peg and hole are square (deg)
  tilt      peg tilt from vertical (deg)
  margin    rigid-fit margin = b - a(cos|yaw| + sin|yaw|) - max(|dx|, |dy|)   (mm)
            a = peg half width, b = hole half width. margin >= 0: the cross-sections fit without touching.
It also records the grasp (peg-TCP horizontal offset 3 cm after lift-off), in-hand slip between lift-off and
the attempt, whether the gripper opened after the peg was 10 mm inside, and the maximum depth.

Writes outputs/eval/<tag>_analysis.csv, report/eval/<tag>_analysis.json, report/figures/eval_<tag>_attempt.png
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.rollout import STEP_COLUMNS  # noqa: E402
from a0912sim.task import TaskConfig  # noqa: E402

C = {n: i for i, n in enumerate(STEP_COLUMNS)}
GROUPS = {"success": "success", "misaligned": "stuck at hole", "jammed": "stuck at hole",
          "dropped": "other failure", "grasp_fail": "other failure", "timeout": "other failure"}


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def wrap90(a):
    return (a + 45.0) % 90.0 - 45.0


def analyse_episode(S, layout, ep, cfg):
    a, b = cfg.peg_width / 2 * 1e3, (cfg.peg_width + cfg.clearance) / 2 * 1e3
    hole_xy, hole_yaw = layout[3:5], layout[5]
    Rh = np.array([[np.cos(hole_yaw), np.sin(hole_yaw)], [-np.sin(hole_yaw), np.cos(hole_yaw)]])  # world -> hole
    H = cfg.fixture_height
    peg, quat, tcp = S[:, C["peg_x"]:C["peg_z"] + 1], S[:, C["peg_qw"]:C["peg_qz"] + 1], S[:, C["tcp_x"]:C["tcp_z"] + 1]
    depth, axis_err, grip = S[:, C["depth"]], S[:, C["axis_err"]], S[:, C["a_grip"]]
    row = {"seed": ep["seed"], "outcome": ep["outcome"], "group": GROUPS[ep["outcome"]],
           "time_s": ep["time_s"], "max_depth_mm": round(float(depth.max() * 1e3), 2)}
    # grasp: 3 cm after lift-off
    lifted = np.flatnonzero(peg[:, 2] > cfg.peg_height / 2 + 0.03)
    k_lift = int(lifted[0]) if len(lifted) else None
    if k_lift is not None:
        row["grasp_off_mm"] = round(float(np.linalg.norm(peg[k_lift, :2] - tcp[k_lift, :2]) * 1e3), 2)
    # attempt
    near = np.flatnonzero((depth > -0.003) & (axis_err < 0.020) & (peg[:, 2] > cfg.peg_height / 2 + 0.01))
    if len(near):
        k = int(near[0])
        R = quat_mat(quat[k])
        ax = R[:, 2] if R[2, 2] > 0 else -R[:, 2]
        bottom = peg[k] - ax * cfg.peg_height / 2
        p = bottom + ax * (H - bottom[2]) / ax[2]
        dx, dy = Rh @ (p[:2] - hole_xy) * 1e3
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        yerr = float(wrap90(yaw - np.degrees(hole_yaw)))
        th = np.radians(abs(yerr))
        row.update({"attempt_t": round(float(S[k, C["t"]]), 2), "dx_mm": round(float(dx), 2),
                    "dy_mm": round(float(dy), 2), "yaw_err_deg": round(yerr, 2),
                    "tilt_deg": round(float(S[k, C["tilt_deg"]]), 2),
                    "margin_mm": round(float(b - a * (np.cos(th) + np.sin(th)) - max(abs(dx), abs(dy))), 2)})
        if k_lift is not None and k_lift < k:   # vertical slip of the peg in the fingers between lift-off and attempt
            row["slip_mm"] = round(float(((peg[k, 2] - tcp[k, 2]) - (peg[k_lift, 2] - tcp[k_lift, 2])) * 1e3), 2)
    inside = np.flatnonzero(depth > 0.010)
    row["released"] = bool(len(inside) and (grip[inside[0]:] < 0.5).any())
    return row


def load(json_path):
    js = json.loads(Path(json_path).read_text(encoding="utf-8"))
    z = np.load(Path(json_path).with_name(Path(json_path).stem + "_traj.npz"))
    return js, z


def analyse(json_path, cfg):
    js, z = load(json_path)
    return [analyse_episode(z[f"seed{ep['seed']}_steps"], z[f"seed{ep['seed']}_layout"], ep, cfg)
            for ep in js["episodes"]]


def summarise(rows):
    out = {"n": len(rows), "outcomes": {}, "by_group": {}}
    for r in rows:
        out["outcomes"][r["outcome"]] = out["outcomes"].get(r["outcome"], 0) + 1
    for g in ["success", "stuck at hole", "other failure"]:
        rs = [r for r in rows if r["group"] == g]
        if not rs:
            continue
        d = {"n": len(rs), "reached_hole": sum("margin_mm" in r for r in rs),
             "released_after_insert": sum(r["released"] for r in rs)}
        for key in ["dx_mm", "dy_mm", "yaw_err_deg", "tilt_deg", "margin_mm", "grasp_off_mm", "slip_mm",
                    "max_depth_mm"]:
            v = np.array([abs(r[key]) if key in ("dx_mm", "dy_mm", "yaw_err_deg") else r[key]
                          for r in rs if key in r])
            if len(v):
                d[key if key not in ("dx_mm", "dy_mm", "yaw_err_deg") else "abs_" + key] = {
                    "median": round(float(np.median(v)), 2), "p90": round(float(np.percentile(v, 90)), 2),
                    "max": round(float(v.max()), 2)}
        out["by_group"][g] = d
    return out


def plot(rows, expert_rows, cfg, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, b = cfg.peg_width / 2 * 1e3, (cfg.peg_width + cfg.clearance) / 2 * 1e3
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    th = np.linspace(0, 8, 200)
    lim = b - a * (np.cos(np.radians(th)) + np.sin(np.radians(th)))
    ax.fill_between(th, 0, np.clip(lim, 0, None), color="#e8e8e8", lw=0, zorder=0)
    ax.plot(th, lim, color="#666666", lw=1.5, zorder=1)
    ax.text(1.6, 0.2, "rigid fit", color="#666666", fontsize=7.5, va="bottom")
    if expert_rows:
        e = [r for r in expert_rows if "margin_mm" in r]
        ax.scatter([abs(r["yaw_err_deg"]) for r in e], [max(abs(r["dx_mm"]), abs(r["dy_mm"])) for r in e],
                   s=22, facecolors="none", edgecolors="#9c9c9c", lw=1, label=f"scripted expert (n={len(e)})", zorder=2)
    style = {"success": ("#257de0", "o"), "stuck at hole": ("#f47230", "s"), "other failure": ("#00b894", "^")}
    for g, (col, mk) in style.items():
        rs = [r for r in rows if r["group"] == g and "margin_mm" in r]
        if rs:
            ax.scatter([abs(r["yaw_err_deg"]) for r in rs], [max(abs(r["dx_mm"]), abs(r["dy_mm"])) for r in rs],
                       s=36, color=col, marker=mk, edgecolors="white", lw=0.8, label=f"ACT {g} (n={len(rs)})", zorder=3)
    ax.set_xlabel("|peg yaw - hole yaw| at the attempt (deg)   [grey area: a rigid peg would fit without contact]",
                  fontsize=8.5)
    ax.set_ylabel("max(|dx|, |dy|) of the peg axis (mm)")
    ax.set_xlim(-0.25, max(8, ax.get_xlim()[1]))
    ax.set_ylim(0, max(4, ax.get_ylim()[1] * 1.3))      # head room so the legend does not hide points
    ax.grid(color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper right", scatterpoints=1)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="evaluation tag (outputs/eval/<tag>.json)")
    ap.add_argument("--expert", default=None, help="run_expert.py --traj output on the same seeds, for reference")
    ap.add_argument("--title", default=None, help="figure title (default: the tag)")
    args = ap.parse_args()
    cfg = TaskConfig()
    rows = analyse(ROOT / "outputs" / "eval" / f"{args.tag}.json", cfg)
    expert_rows = analyse(args.expert, cfg) if args.expert else None
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(ROOT / "outputs" / "eval" / f"{args.tag}_analysis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    res = {"tag": args.tag, "policy": summarise(rows)}
    if expert_rows:
        res["expert_same_seeds"] = summarise(expert_rows)
    out = ROOT / "report" / "eval" / f"{args.tag}_analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    plot(rows, expert_rows, cfg, ROOT / "report" / "figures" / f"eval_{args.tag}_attempt.png",
         args.title or f"Peg pose when it first reaches the hole  [{args.tag}]")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
