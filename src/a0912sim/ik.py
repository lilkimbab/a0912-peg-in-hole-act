"""Damped-least-squares inverse kinematics for the TCP site (position + orientation)."""
import mujoco
import numpy as np

from . import robot as R


# Tool frame at the HOME pose: z down, fingers close along world x (tool y = -x_world).
R_TOOL_HOME = np.array([[0.0, -1.0, 0.0],
                        [-1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0]])


def down_mat(yaw: float) -> np.ndarray:
    """Tool pointing straight down, rotated by `yaw` about world z from the HOME orientation.
    yaw = 0 -> fingers close along world x."""
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return rz @ R_TOOL_HOME


def down_quat(yaw: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, down_mat(yaw).flatten())
    return q


def grasp_yaw(obj_yaw: float) -> float:
    """A square peg can be grasped every 90 deg; pick the grasp yaw closest to HOME (0)."""
    return float((obj_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)


class IK:
    def __init__(self, model: mujoco.MjModel, site: str = R.TCP_SITE):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site(site).id
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in R.ARM_JOINTS])
        self.dadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in R.ARM_JOINTS])
        self.lo = model.jnt_range[[model.joint(j).id for j in R.ARM_JOINTS], 0]
        self.hi = model.jnt_range[[model.joint(j).id for j in R.ARM_JOINTS], 1]

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, q0, pos, quat, iters=200, tol_p=5e-5, tol_r=5e-4, lam=1e-4, max_step=0.1):
        """Damped least squares from q0. Returns (q, ok, pos_err [m], rot_err [rad]).

        The arm has exactly 6 DoF for a 6-D task, so there is no null space to use; an earlier
        version added a posture term there and, through the damping, it left a 1-2 mm residual.
        Starting from the previous solution keeps the elbow-up / wrist branch of HOME."""
        q = np.array(q0, float)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        cur_q = np.zeros(4)
        neg = np.zeros(4)
        dq_rot = np.zeros(4)
        err = np.zeros(6)
        for _ in range(iters):
            p, mat = self.fk(q)
            err[:3] = pos - p
            mujoco.mju_mat2Quat(cur_q, mat.flatten())
            mujoco.mju_negQuat(neg, cur_q)
            mujoco.mju_mulQuat(dq_rot, quat, neg)
            mujoco.mju_quat2Vel(err[3:], dq_rot, 1.0)
            ep, er = np.linalg.norm(err[:3]), np.linalg.norm(err[3:])
            if ep < tol_p and er < tol_r:
                return q, True, ep, er
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err)
            n = np.abs(dq).max()
            if n > max_step:
                dq *= max_step / n
            q = np.clip(q + dq, self.lo, self.hi)
        p, mat = self.fk(q)
        return q, False, ep, er
