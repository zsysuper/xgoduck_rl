"""Export editor keyframes to the periodic FastRunReference NPZ format on CPU."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math

import mujoco
import numpy as np

from motion_editor_core import Motion, MotionEditor, finite_number


MAX_SAMPLES = 4096


@dataclass(frozen=True)
class TrainingExport:
    content: bytes
    period: float
    samples: int
    support_counts: tuple[int, int]
    min_sole_height: float


def _initial_data(editor: MotionEditor) -> mujoco.MjData:
    data = mujoco.MjData(editor.model)
    if editor.stand >= 0:
        mujoco.mj_resetDataKeyframe(editor.model, data, editor.stand)
    data.qpos[editor.qpos_ids] = editor.home
    mujoco.mj_forward(editor.model, data)
    return data


def default_root_height(editor: MotionEditor) -> float:
    """Use model home, never the current (possibly fallen) playback state."""
    data = _initial_data(editor)
    root = mujoco.mj_name2id(editor.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    floor = mujoco.mj_name2id(editor.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    ground = float(data.geom_xpos[floor, 2]) if floor >= 0 else 0.0
    return float(data.xpos[root, 2] - ground) if root >= 0 else 0.13


def _sole_height(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> float:
    """Lowest world z of a collision geom, including the mesh's local transform."""
    kind = model.geom_type[geom]
    z_axis = data.geom_xmat[geom].reshape(3, 3)[2]
    size = model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        begin, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        return float(data.geom_xpos[geom, 2] + np.min(model.mesh_vert[begin:begin + count] @ z_axis))
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        extent = np.abs(z_axis) @ size
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        extent = size[0]
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        extent = size[0] + abs(z_axis[2]) * size[1]
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        extent = size[0] * np.linalg.norm(z_axis[:2]) + abs(z_axis[2]) * size[1]
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        extent = np.linalg.norm(z_axis * size)
    else:
        raise ValueError("当前脚部碰撞几何不支持训练接触估计。")
    return float(data.geom_xpos[geom, 2] - extent)


def export_training_npz(
    editor: MotionEditor, *, start_frame: int = 0, end_frame: int | None = None,
    speed: float = 0.5, root_height: float | None = None,
    samples: int = 60, contact_threshold: float = 0.003,
) -> TrainingExport:
    """Sample one closed cycle plus a standing bank without changing live state."""
    speed = finite_number(speed, "目标速度")
    height = finite_number(default_root_height(editor) if root_height is None else root_height,
                           "机身高度")
    threshold = finite_number(contact_threshold, "接触阈值")
    if speed <= 0 or height <= 0 or threshold < 0:
        raise ValueError("目标速度、机身高度必须大于0，接触阈值不能为负。")
    if type(samples) is not int or not 4 <= samples <= MAX_SAMPLES:
        raise ValueError(f"每周期采样帧数必须为4至{MAX_SAMPLES}的整数。")
    # Validate a snapshot using the same JSON/name/limit contract as import.
    motion = Motion.from_bytes(editor.motion.to_bytes(), editor.names, editor.limits)
    end_frame = len(motion.frames) - 1 if end_frame is None else end_frame
    if (type(start_frame) is not int or type(end_frame) is not int
            or not 0 <= start_frame < end_frame < len(motion.frames)):
        raise ValueError("请选择至少两个关键帧，结束帧需晚于起始帧。")
    first, last = motion.frames[start_frame], motion.frames[end_frame]
    difference = float(np.max(np.abs(first.angles - last.angles)))
    if difference > 1e-6:
        raise ValueError(f"循环起止姿态需相同；最大关节差 {math.degrees(difference):.3f}°。"
                         "请复制起始姿态作为结束帧，或重新选择循环区间。")

    model, balance = editor.model, editor.balance
    if not balance.available:
        raise ValueError(f"当前模型不能导出训练 NPZ：{balance.reason}")
    data = _initial_data(editor)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if (floor < 0 or model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE
            or model.geom_bodyid[floor] != 0
            or not np.allclose(data.geom_xmat[floor].reshape(3, 3)[:, 2], (0, 0, 1), atol=1e-6)):
        raise ValueError("训练 NPZ 导出需要名为 floor 的水平地面。")
    ground = float(data.geom_xpos[floor, 2])
    root, root_qpos = balance.root, balance.root_qpos
    # The reference describes an upright body; playback drift is not a label.
    data.qpos[root_qpos + 3:root_qpos + 7] = (1, 0, 0, 0)
    mujoco.mj_forward(model, data)
    sites = list(balance.sites)

    def feet_in_body():
        return ((data.site_xpos[sites] - data.xpos[root])
                @ data.xmat[root].reshape(3, 3))

    positions = np.empty((2, samples, 14))
    feet = np.empty((2, samples, 2, 3))
    contacts = np.ones((2, samples, 2), dtype=np.float64)
    positions[0] = editor.home
    feet[0] = feet_in_body()
    period = last.time - first.time
    times = first.time + np.arange(samples) * (period / samples)
    frame_times = [f.time for f in motion.frames]
    min_sole_height = math.inf
    data.qpos[root_qpos + 2] = ground + height
    for index, time_s in enumerate(times):
        angles = motion.sample(float(time_s))
        data.qpos[editor.qpos_ids] = angles
        mujoco.mj_forward(model, data)
        positions[1, index] = angles
        feet[1, index] = feet_in_body()
        frame_index = min(end_frame - 1, max(start_frame,
                          int(np.searchsorted(frame_times, time_s + 1e-10, side="right")) - 1))
        for foot, geoms in enumerate(balance.foot_geoms):
            sole = min(_sole_height(model, data, geom) for geom in geoms) - ground
            min_sole_height = min(min_sole_height, sole)
            override = motion.frames[frame_index].contacts[foot]
            contacts[1, index, foot] = float(sole <= threshold if override is None else override)
    if not all(np.isfinite(values).all() for values in (positions, feet, contacts)):
        raise ValueError("运动学结果包含非有限数值，请检查模型和关键帧。")
    with BytesIO() as stream:
        np.savez_compressed(
            stream, version=1, joint_names=np.array(editor.names), speeds=np.array([0.0, speed]),
            joint_pos=positions, feet_pos_b=feet, contacts=contacts, home=editor.home,
            limits=editor.limits, period=period, root_height=height,
        )
        content = stream.getvalue()
    return TrainingExport(content, period, samples,
                          tuple(int(v) for v in contacts[1].sum(axis=0)), min_sole_height)
