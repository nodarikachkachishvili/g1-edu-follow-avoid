"""Arm inverse kinematics for the G1 + Dex3 using MuJoCo's kinematics (no extra dependency).

Uses sim/assets/g1_dex3_fixed.xml (built by sim/build_scene.py), the same model on the simulator
and on the real robot. All poses are in the BASE frame: floor under the pelvis, x fwd, y left, z up.
"""
from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "sim/assets/g1_dex3_fixed.xml"

ARM_JOINTS = {
    side: [f"{side}_{j}_joint" for j in
           ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    for side in ("left", "right")
}
# index of each arm joint in the G1 LowCmd/LowState motor array (29-DoF layout)
ARM_MOTOR_INDEX = {"left": list(range(15, 22)), "right": list(range(22, 29))}
WAIST_MOTOR_INDEX = [12, 13, 14]

# Named arm poses (right arm; left = mirrored). Found by a collision-checked search on the model:
#   DOWN : arms hanging, thumbs clear of the hips, hands below the counter (camera has a clear view)
#   READY: hands raised close to the chest above counter height - the hub every motion passes through,
#          so the hand never sweeps through the counter edge or the hips.
_DOWN_R = [0.15, -0.25, 0.0, 1.2, 0.0, 0.0, -0.6]
_READY_R = [0.88, -0.31, 0.05, -0.66, -0.21, -0.21, -0.53]
_MIRROR = [1, -1, -1, 1, -1, 1, -1]   # roll, yaw, wrist roll, wrist yaw flip sign for the left arm


def named_pose(name, side):
    q = np.array(_DOWN_R if name == "down" else _READY_R)
    return q if side == "right" else q * np.array(_MIRROR)


def rot_err(R_cur, R_des):
    """Axis-angle vector rotating R_cur onto R_des (world frame)."""
    Re = R_des @ R_cur.T
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, Re.flatten())
    v = np.empty(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class ArmIK:
    def __init__(self, model_path=MODEL, calib=None):
        self.m = mujoco.MjModel.from_xml_path(str(model_path))
        self.d = mujoco.MjData(self.m)
        self.qadr = {s: np.array([self.m.joint(j).qposadr[0] for j in js]) for s, js in ARM_JOINTS.items()}
        self.dadr = {s: np.array([self.m.joint(j).dofadr[0] for j in js]) for s, js in ARM_JOINTS.items()}
        self.lo = {s: np.array([self.m.joint(j).range[0] for j in js]) for s, js in ARM_JOINTS.items()}
        self.hi = {s: np.array([self.m.joint(j).range[1] for j in js]) for s, js in ARM_JOINTS.items()}
        self.site = {s: self.m.site(f"{s}_grasp").id for s in ("left", "right")}
        self.cam_site = self.m.site("d435_link").id
        self.torso = self.m.body("torso_link").id
        # measured camera mount (cashier.calibration, tools/calibrate.py): d435_link pose in torso_link
        self.T_torso_cam = None if calib is None else np.asarray(calib["T_torso_cam"], float)
        # a comfortable "elbows bent, hands in front" posture used as IK seed and rest pose
        # IK posture preference (null-space pull + default seed): arm forward and down, elbow bent. This gives
        # natural grasp configurations; READY is only the hub motions pass through.
        self.rest = {
            "right": np.array([0.3, -0.25, 0.0, 0.9, 0.0, 0.0, 0.0]),
            "left": np.array([0.3, 0.25, 0.0, 0.9, 0.0, 0.0, 0.0]),
        }

    def set_waist(self, q_waist):
        for name, q in zip(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"), q_waist):
            self.d.qpos[self.m.joint(name).qposadr[0]] = q

    def fk(self, side, q_arm):
        self.d.qpos[self.qadr[side]] = q_arm
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)  # needed by mj_jacSite
        sid = self.site[side]
        return self.d.site_xpos[sid].copy(), self.d.site_xmat[sid].reshape(3, 3).copy()

    def camera_pose(self, q_waist=(0, 0, 0)):
        """Pose of the D435 (d435_link frame: x fwd, y left, z up) in the base frame for the MEASURED waist.

        Uses its own scratch MjData so the measured waist never leaks into IK planning (the planner and the
        collision checker both assume the commanded waist, 0)."""
        if not hasattr(self, "_cd"):
            self._cd = mujoco.MjData(self.m)
        for name, q in zip(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"), q_waist):
            self._cd.qpos[self.m.joint(name).qposadr[0]] = q
        mujoco.mj_kinematics(self.m, self._cd)
        if self.T_torso_cam is not None:
            pt, Rt = self._cd.xpos[self.torso], self._cd.xmat[self.torso].reshape(3, 3)
            return pt + Rt @ self.T_torso_cam[:3, 3], Rt @ self.T_torso_cam[:3, :3]
        return self._cd.site_xpos[self.cam_site].copy(), self._cd.site_xmat[self.cam_site].reshape(3, 3).copy()

    def torso_pose(self, q_waist=(0, 0, 0)):
        """torso_link (pos, R) in the base frame for the given waist angles."""
        self.camera_pose(q_waist)
        return self._cd.xpos[self.torso].copy(), self._cd.xmat[self.torso].reshape(3, 3).copy()

    def urdf_camera_in_torso(self):
        """Nominal (URDF) d435_link pose in torso_link as a 4x4 matrix."""
        T_saved, self.T_torso_cam = self.T_torso_cam, None
        try:
            pc, Rc = self.camera_pose()
            pt, Rt = self.torso_pose()
        finally:
            self.T_torso_cam = T_saved
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = Rt.T @ Rc, Rt.T @ (pc - pt)
        return M

    def solve(self, side, pos, R=None, q0=None, iters=300, tol_pos=0.004, tol_rot=0.05, rot_weight=0.5,
              rest=None, null_gain=0.02):
        """Damped least-squares IK for the grasp site. Returns (q, ok, pos_err, rot_err).

        rest/null_gain: posture the redundant DoF (elbow swivel) is pulled toward - e.g. an elbow-out posture
        keeps the upper arm off the torso when reaching toward the middle."""
        rest = self.rest[side] if rest is None else np.asarray(rest, float)
        q = (self.rest[side] if q0 is None else np.asarray(q0, float)).copy()
        lo, hi = self.lo[side] + 0.02, self.hi[side] - 0.02
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        dadr = self.dadr[side]
        lam = 0.05
        ep = er = np.inf
        for _ in range(iters):
            p, Rc = self.fk(side, q)
            e_p = pos - p
            e_r = rot_err(Rc, R) if R is not None else np.zeros(3)
            ep, er = np.linalg.norm(e_p), np.linalg.norm(e_r)
            if ep < tol_pos and (R is None or er < tol_rot):
                return q, True, ep, er
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.site[side])
            if R is not None:
                J = np.vstack([jacp[:, dadr], rot_weight * jacr[:, dadr]])
                e = np.concatenate([e_p, rot_weight * e_r])
            else:
                J, e = jacp[:, dadr], e_p
            # pull gently toward the rest posture in the null space (keeps elbows natural)
            JJt = J @ J.T + lam ** 2 * np.eye(J.shape[0])
            dq = J.T @ np.linalg.solve(JJt, e)
            N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
            if ep < 0.05:  # only once close, so it never fights convergence
                dq += null_gain * N @ (rest - q)
            step = np.linalg.norm(dq)
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, lo, hi)
        return q, False, ep, er

    def solve_robust(self, side, pos, R=None, q0=None, tries=6, seed=0):
        """solve() from the given seed, then from rest, then from random seeds; best result wins."""
        rng = np.random.default_rng(seed)
        seeds = [q0] if q0 is not None else []
        seeds.append(self.rest[side])
        while len(seeds) < tries:
            seeds.append(rng.uniform(self.lo[side] * 0.6, self.hi[side] * 0.6))
        best = None
        for s0 in seeds:
            r = self.solve(side, pos, R, q0=s0, iters=400)
            if r[1]:
                return r
            if best is None or r[2] + 0.1 * r[3] < best[2] + 0.1 * best[3]:
                best = r
        return best

    def solve_path(self, side, poses, q0, **kw):
        """IK along a list of (pos, R) waypoints, each seeded with the previous solution."""
        out, q = [], q0
        for pos, R in poses:
            q, ok, ep, er = self.solve(side, pos, R, q0=q, **kw)
            if not ok:
                return None, (pos, ep, er)
            out.append(q)
        return out, None
