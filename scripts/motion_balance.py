"""Contact-aware posture feedback for CPU motion playback; no external forces."""

from __future__ import annotations

import math

import mujoco
import numpy as np


class MotionBalance:
    """Correct leg targets while preserving the motion and the floating-base physics."""

    PERIOD = 0.004
    POSTURE_KP = 1.3
    POSTURE_KD = 0.06
    COM_KP = 0.4
    COM_KD = 0.06
    MAX_SHIFT = 0.03
    MAX_JOINT_OFFSET = 0.45
    ROTATION_WEIGHT = 0.04
    DAMPING = 1e-5

    def __init__(self, model: mujoco.MjModel, joint_ids: np.ndarray,
                 names: tuple[str, ...]):
        self.model = model
        self.qpos_ids = model.jnt_qposadr[joint_ids].copy()
        self.dof_ids = model.jnt_dofadr[joint_ids].copy()
        self.limits = model.jnt_range[joint_ids].copy()
        self.reference = mujoco.MjData(model)
        self.available = False
        self.reason = "模型需要浮动身体和左右脚。"
        self.root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        self.sites = tuple(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, side + "_foot")
                           for side in ("left", "right"))
        if self.root < 0 or min(self.sites) < 0:
            return
        root_joint = int(model.body_jntadr[self.root])
        if root_joint < 0 or model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
            return
        self.root_qpos = int(model.jnt_qposadr[root_joint])
        self.root_dof = int(model.jnt_dofadr[root_joint])
        self.legs = []
        self.foot_geoms = []
        for side, site in zip(("left", "right"), self.sites):
            required = [side + "_" + joint for joint in
                        ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
            if not all(name in names for name in required):
                self.reason = "模型需要每条腿的五个转动关节。"
                return
            self.legs.append(np.array([names.index(name) for name in required]))
            foot_body = int(model.site_bodyid[site])
            geoms = set()
            for geom in range(model.ngeom):
                if not model.geom_contype[geom] and not model.geom_conaffinity[geom]:
                    continue
                body = int(model.geom_bodyid[geom])
                while body and body != foot_body:
                    body = int(model.body_parentid[body])
                if body == foot_body:
                    geoms.add(geom)
            if not geoms:
                self.reason = "模型需要左右脚的接触几何。"
                return
            self.foot_geoms.append(geoms)
        self.available = True
        self.reason = ""
        self.jac_position = np.zeros((3, model.nv))
        self.jac_rotation = np.zeros((3, model.nv))
        self.jac_com = np.zeros((3, model.nv))
        self._last_time = -math.inf
        self.contacts = (False, False)
        self.tilt_degrees = 0.0
        self.correction_degrees = 0.0

    def reset(self, data: mujoco.MjData, target: np.ndarray) -> None:
        if not self.available:
            return
        self.root_pose = data.qpos[self.root_qpos:self.root_qpos + 7].copy()
        self.root_rotation = data.xmat[self.root].reshape(3, 3).copy()
        self.support = np.mean(data.site_xpos[list(self.sites), :2], axis=0)
        self._last_time = -math.inf
        self._target = target.copy()
        self.contacts = (False, False)
        self.tilt_degrees = 0.0
        self.correction_degrees = 0.0

    def control(self, data: mujoco.MjData, nominal: np.ndarray) -> np.ndarray:
        if not self.available:
            return nominal.copy()
        if data.time - self._last_time < self.PERIOD - 1e-10:
            return self._target.copy()
        self._last_time = float(data.time)
        model, reference = self.model, self.reference
        reference.qpos[:] = data.qpos
        reference.qpos[self.root_qpos:self.root_qpos + 7] = self.root_pose
        reference.qpos[self.qpos_ids] = nominal
        reference.qvel[:] = 0
        mujoco.mj_forward(model, reference)

        rotation = data.xmat[self.root].reshape(3, 3)
        quaternion, error = np.empty(4), np.empty(3)
        mujoco.mju_mat2Quat(quaternion, (rotation @ self.root_rotation.T).reshape(9))
        mujoco.mju_quat2Vel(error, quaternion, 1.0)
        angular_velocity = rotation @ data.qvel[self.root_dof + 3:self.root_dof + 6]
        posture = self.POSTURE_KP * error + self.POSTURE_KD * angular_velocity
        self.tilt_degrees = math.degrees(math.acos(float(np.clip(
            np.dot(rotation[:, 2], self.root_rotation[:, 2]), -1, 1))))

        points = []
        contacts = [False, False]
        for contact in data.contact:
            if contact.efc_address < 0:
                continue
            for i, geoms in enumerate(self.foot_geoms):
                for geom, other in ((contact.geom1, contact.geom2),
                                    (contact.geom2, contact.geom1)):
                    if geom in geoms and model.geom_bodyid[other] == 0:
                        points.append(contact.pos.copy())
                        contacts[i] = True
                        break
        if points:
            self.support = np.mean(points, axis=0)[:2]
        self.contacts = tuple(contacts)
        mujoco.mj_jacSubtreeCom(model, data, self.jac_com, self.root)
        velocity = self.jac_com @ data.qvel
        shift = np.zeros(3)
        shift[:2] = np.clip(self.COM_KP * (data.subtree_com[self.root, :2] - self.support)
                            + self.COM_KD * velocity[:2], -self.MAX_SHIFT, self.MAX_SHIFT)

        target = nominal.copy()
        for site, leg in zip(self.sites, self.legs):
            mujoco.mj_jacSite(model, reference, self.jac_position, self.jac_rotation, site)
            offset = reference.site_xpos[site] - self.root_pose[:3]
            position_error = np.cross(posture, offset) + shift
            dofs = self.dof_ids[leg]
            matrix = np.vstack((self.jac_position[:, dofs],
                                self.ROTATION_WEIGHT * self.jac_rotation[:, dofs]))
            desired = np.concatenate((position_error, self.ROTATION_WEIGHT * posture))
            correction = np.linalg.solve(matrix.T @ matrix + np.eye(len(leg)) * self.DAMPING,
                                         matrix.T @ desired)
            target[leg] += np.clip(correction, -self.MAX_JOINT_OFFSET, self.MAX_JOINT_OFFSET)
        target = np.clip(target, self.limits[:, 0], self.limits[:, 1])
        target = np.clip(target, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        if not np.isfinite(target).all():
            raise ValueError("平衡控制产生非有限目标，已暂停回放。")
        self.correction_degrees = float(np.max(np.abs(np.degrees(target - nominal))))
        self._target = target
        return target.copy()

    @property
    def contact_label(self) -> str:
        return {(True, True): "双脚支撑", (True, False): "左脚支撑",
                (False, True): "右脚支撑", (False, False): "无脚部接触"}[self.contacts]
