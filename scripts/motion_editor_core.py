"""Motion data and single-robot playback, independent of Viser and training."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile

import mujoco
import numpy as np

from motion_balance import MotionBalance


DEFAULT_XML = Path(__file__).resolve().parents[1] / "src/mjlab_microduck/robot/xgoduck/scene_walk.xml"
METHODS = ("linear", "cubic", "quintic")
MAX_BYTES = 2 * 1024 * 1024
MAX_FRAMES = 1000
MIN_INTERVAL = 0.02


def finite_number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{label}必须是数字。")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label}超出可用数值范围。") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label}必须是有限数值。")
    return value


@dataclass
class Keyframe:
    name: str
    time: float
    angles: np.ndarray
    contacts: tuple[int | None, int | None] = (None, None)


@dataclass
class Motion:
    joint_names: tuple[str, ...]
    frames: list[Keyframe]
    interpolation: str = "quintic"

    @property
    def duration(self) -> float:
        return self.frames[-1].time

    @property
    def cycle_duration(self) -> float:
        if self.duration == 0 or np.allclose(self.frames[0].angles, self.frames[-1].angles,
                                             rtol=0, atol=1e-8):
            return self.duration
        return self.duration + 0.5

    def sample_cycle(self, time_s: float) -> np.ndarray:
        duration = self.cycle_duration
        if duration == 0:
            return self.sample(0)
        t = time_s % duration
        if t <= self.duration:
            return self.sample(t)
        u = (t - self.duration) / (duration - self.duration)
        s = 10 * u**3 - 15 * u**4 + 6 * u**5
        return (1 - s) * self.frames[-1].angles + s * self.frames[0].angles

    def sample(self, time_s: float) -> np.ndarray:
        if time_s <= 0 or len(self.frames) == 1:
            return self.frames[0].angles.copy()
        if time_s >= self.duration:
            return self.frames[-1].angles.copy()
        index = int(np.searchsorted([f.time for f in self.frames], time_s, side="right") - 1)
        left, right = self.frames[index:index + 2]
        u = (time_s - left.time) / (right.time - left.time)
        if self.interpolation == "cubic":
            s = 3 * u**2 - 2 * u**3
        elif self.interpolation == "quintic":
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
        else:
            s = u
        return left.angles + s * (right.angles - left.angles)

    def to_bytes(self) -> bytes:
        return (json.dumps({
            "version": 1, "unit": "rad", "joint_names": list(self.joint_names),
            "interpolation": self.interpolation,
            "frames": [{"name": f.name, "time": f.time, "angles": f.angles.tolist(),
                        **({"contacts": list(f.contacts)} if any(c is not None for c in f.contacts) else {})}
                       for f in self.frames],
        }, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes, names: tuple[str, ...], limits: np.ndarray) -> Motion:
        if len(raw) > MAX_BYTES:
            raise ValueError("动作文件超过2 MB。")
        try:
            obj = json.loads(raw.decode("utf-8-sig"))
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise ValueError("文件不是有效的 UTF-8 JSON。") from exc
        if not isinstance(obj, dict) or type(obj.get("version")) is not int or obj["version"] != 1:
            raise ValueError("动作文件 version 必须为1。")
        if obj.get("unit") != "rad":
            raise ValueError("动作文件 unit 必须为 rad；界面输入的度数会自动转换。")
        supplied = obj.get("joint_names")
        if (not isinstance(supplied, list) or not all(isinstance(n, str) for n in supplied)
                or len(supplied) != len(names) or set(supplied) != set(names)):
            raise ValueError("文件的关节名称必须与当前模型完全一致。")
        method = obj.get("interpolation")
        if method not in METHODS:
            raise ValueError("interpolation 必须是 linear、cubic 或 quintic。")
        rows = obj.get("frames")
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_FRAMES:
            raise ValueError(f"动作需要1至{MAX_FRAMES}个关键帧。")
        permutation = [supplied.index(n) for n in names]
        frames = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"关键帧{i}格式错误。")
            label = row.get("name")
            if not isinstance(label, str) or not label.strip() or len(label) > 80:
                raise ValueError(f"关键帧{i}需要1至80字的名称。")
            t = finite_number(row.get("time"), f"关键帧{i}时间")
            if t < 0 or t > 3600 or (i == 0 and t != 0):
                raise ValueError("首帧时间必须为0，动作时间范围为0至3600秒。")
            if frames and t - frames[-1].time < MIN_INTERVAL - 1e-9:
                raise ValueError(f"关键帧{i}时间必须比上一帧晚至少0.02秒。")
            angles = row.get("angles")
            if not isinstance(angles, list) or len(angles) != len(names):
                raise ValueError(f"关键帧{i}需要{len(names)}个关节角。")
            angles = np.array([finite_number(v, f"关键帧{i}角度") for v in angles])[permutation]
            outside = (angles < limits[:, 0] - 1e-8) | (angles > limits[:, 1] + 1e-8)
            if outside.any():
                j = int(np.flatnonzero(outside)[0])
                raise ValueError(f"关键帧{i}的 {names[j]} 超出关节限位。")
            contacts = row.get("contacts", [None, None])
            if (not isinstance(contacts, list) or len(contacts) != 2
                    or any(c is not None and (type(c) is not int or c not in (0, 1))
                           for c in contacts)):
                raise ValueError(f"关键帧{i}的 contacts 必须为左右脚的 null、0 或 1。")
            frames.append(Keyframe(label.strip(), t, angles, tuple(contacts)))
        return cls(names, frames, method)


def home_key_id(model: mujoco.MjModel) -> int:
    """Return the preferred initial keyframe, or -1 when the XML has none."""
    for name in ("STAND", "home", "INIT"):
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name)
        if key_id >= 0:
            return int(key_id)
    for key_id in range(model.nkey):
        if model.key(key_id).name.strip().lower() in {"stand", "home", "init"}:
            return key_id
    return -1


PLAYBACK_POSITION_KP = 5.0
PLAYBACK_POSITION_KV = 0.1


def configure_playback_servos(model: mujoco.MjModel) -> None:
    """Strengthen only the editor's runtime servo loop; source XML stays unchanged."""
    for actuator_id in range(model.nu):
        if (model.actuator_gaintype[actuator_id] != mujoco.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[actuator_id] != mujoco.mjtBias.mjBIAS_AFFINE):
            continue
        model.actuator_gainprm[actuator_id, 0] = PLAYBACK_POSITION_KP
        model.actuator_biasprm[actuator_id, 1] = -PLAYBACK_POSITION_KP
        model.actuator_biasprm[actuator_id, 2] = -PLAYBACK_POSITION_KV


def reference_home(xml: Path, model: mujoco.MjModel) -> np.ndarray | None:
    """Borrow actuator targets from a sibling scene when this model has no keyframe."""
    actuator_names = tuple(model.actuator(i).name for i in range(model.nu))
    candidates = [xml.parent / "scene_walk.xml", xml.parent / "scene.xml", *sorted(xml.parent.glob("scene*.xml"))]
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve() if candidate.exists() else candidate
        if candidate == xml.resolve() or candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        try:
            reference = mujoco.MjModel.from_xml_path(str(candidate))
        except (ValueError, OSError):
            continue
        key_id = home_key_id(reference)
        if key_id < 0 or reference.nu != model.nu:
            continue
        reference_names = tuple(reference.actuator(i).name for i in range(reference.nu))
        if set(reference_names) != set(actuator_names):
            continue
        mapping = [reference_names.index(name) for name in actuator_names]
        return reference.key_ctrl[key_id, mapping].copy()
    return None


class MotionEditor:
    """All methods are called under the UI's shared lock. No worker mutates physics."""

    def __init__(self, xml: Path = DEFAULT_XML, *, model: mujoco.MjModel | None = None):
        self.xml = xml.resolve(strict=True)
        self.model = model if model is not None else mujoco.MjModel.from_xml_path(str(self.xml))
        if self.model.nu != 14:
            raise ValueError("请选择带14个位置执行器的鸭子场景。")
        if np.any(self.model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT):
            raise ValueError("编辑器需要通过关节驱动的位置执行器。")
        self.joint_ids = self.model.actuator_trnid[:, 0].copy()
        if np.any(self.model.jnt_type[self.joint_ids] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("编辑器目前仅支持单轴转动关节。")
        self.names = tuple(self.model.joint(int(j)).name for j in self.joint_ids)
        if len(set(self.names)) != 14:
            raise ValueError("执行器必须对应14个不同的关节。")
        self.data = mujoco.MjData(self.model)
        self.stand = home_key_id(self.model)
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids].copy()
        self.limits = self.model.jnt_range[self.joint_ids].copy()
        configure_playback_servos(self.model)
        if self.stand >= 0:
            self.home = self.model.key_ctrl[self.stand].copy()
        else:
            self.home = reference_home(self.xml, self.model)
            if self.home is None:
                mujoco.mj_resetData(self.model, self.data)
                mujoco.mj_forward(self.model, self.data)
                self.home = self.data.qpos[self.qpos_ids].copy()
        self.home = np.clip(self.home, self.limits[:, 0], self.limits[:, 1])
        head_yaw = self.names.index("head_yaw") if "head_yaw" in self.names else None
        frames = []
        for i, (label, angle) in enumerate(zip(
                ("站立", "正向转头", "回正", "反向转头", "结束"), (0, 20, 0, -20, 0))):
            angles = self.home.copy()
            if head_yaw is not None:
                angles[head_yaw] = math.radians(angle)
            frames.append(Keyframe(label, i * 0.5, angles))
        self.motion = Motion(self.names, frames)
        self.selected = 0
        self._deleted_frame: tuple[int, Keyframe, float] | None = None
        self.cursor = 0.0
        self.playing = False
        self.physics = True
        self.loop = True
        self.balance_enabled = True
        self.balance = MotionBalance(self.model, self.joint_ids, self.names)
        self.dirty = True
        self.notice = "转头示例已加载。"
        self.target = self.home.copy()
        self._remainder = 0.0
        self._settling = 0.0
        self.seek(0.0)

    @property
    def duration(self) -> float:
        return self.motion.cycle_duration if self.loop else self.motion.duration

    def sample_target(self, t: float) -> np.ndarray:
        return self.motion.sample_cycle(t) if self.loop else self.motion.sample(t)

    def ensure_editable(self):
        if self.playing:
            raise ValueError("请先暂停，再编辑动作。")

    def pose(self, angles: np.ndarray):
        """Kinematic preview only: reset to the initial pose and show the target."""
        if self.stand >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.stand)
        else:
            mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_ids] = angles
        self.data.qvel[:] = 0
        self.data.ctrl[:] = angles
        self.target = angles.copy()
        mujoco.mj_forward(self.model, self.data)
        self.balance.reset(self.data, angles)

    def seek(self, t: float):
        t = finite_number(t, "进度")
        self.playing = False
        self._remainder = 0.0
        self._settling = 0.0
        self.cursor = float(np.clip(t, 0, self.duration))
        self.pose(self.sample_target(self.cursor))

    def select(self, index: int):
        self.ensure_editable()
        if not 0 <= index < len(self.motion.frames):
            raise ValueError("关键帧不存在。")
        self.selected = index
        self.seek(self.motion.frames[index].time)

    def set_joint(self, index: int, degrees: float):
        self.ensure_editable()
        angle = math.radians(finite_number(degrees, "角度"))
        if not self.limits[index, 0] - 1e-8 <= angle <= self.limits[index, 1] + 1e-8:
            lo, hi = np.degrees(self.limits[index])
            raise ValueError(f"{self.names[index]} 的角度范围为 {lo:.2f}° 至 {hi:.2f}°。")
        self.motion.frames[self.selected].angles[index] = angle
        self.dirty = True
        self.seek(self.motion.frames[self.selected].time)

    def set_contact(self, foot: int, value: int | None):
        self.ensure_editable()
        if foot not in (0, 1) or (value is not None and (type(value) is not int or value not in (0, 1))):
            raise ValueError("接触标注必须为自动、支撑或离地。")
        frame = self.motion.frames[self.selected]
        contacts = list(frame.contacts)
        contacts[foot] = value
        frame.contacts = tuple(contacts)
        self.dirty = True

    def rename(self, name: str):
        self.set_frame_details(name, self.motion.frames[self.selected].time)

    def set_time(self, t: float):
        self.set_frame_details(self.motion.frames[self.selected].name, t)

    def set_frame_details(self, name: str, t: float):
        """Validate both fields before committing any part of an edit."""
        self.ensure_editable()
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ValueError("帧名称需要1至80个字符。")
        t = finite_number(t, "关键帧时间")
        frames, i = self.motion.frames, self.selected
        if i == 0 and t != 0:
            raise ValueError("第一帧时间固定为0。")
        if t > 3600 or t < 0:
            raise ValueError("关键帧时间需要在0至3600秒内。")
        if i and t - frames[i - 1].time < MIN_INTERVAL - 1e-9:
            raise ValueError("该帧时间需比上一帧晚至少0.02秒。")
        if i + 1 < len(frames) and frames[i + 1].time - t < MIN_INTERVAL - 1e-9:
            raise ValueError("该帧时间需比下一帧早至少0.02秒。")
        time_changed = frames[i].time != t
        if frames[i].name == name.strip() and not time_changed:
            return
        frames[i].name = name.strip()
        frames[i].time = t
        self.dirty = True
        if time_changed:
            self._deleted_frame = None
            self.seek(t)

    def add(self, *, duplicate: bool = False):
        self.ensure_editable()
        frames, i = self.motion.frames, self.selected
        if len(frames) >= MAX_FRAMES:
            raise ValueError(f"最多保存{MAX_FRAMES}个关键帧。")
        angles = (frames[i].angles if duplicate else self.target).copy()
        base_name = f"{frames[i].name[:77]} 副本" if duplicate else "新姿态"
        # Scrubbing between frames captures that exact target and time.
        between = (not duplicate and 0 < self.cursor < self.duration
                   and all(abs(f.time - self.cursor) > 1e-9 for f in frames))
        if between:
            index = int(np.searchsorted([f.time for f in frames], self.cursor))
            t = self.cursor
            if min(t - frames[index - 1].time, frames[index].time - t) < MIN_INTERVAL - 1e-9:
                raise ValueError("插入位置距相邻帧需至少0.02秒，请稍微移动进度。")
        else:
            index, t = i + 1, frames[i].time + 0.5
            if self.duration + 0.5 > 3600:
                raise ValueError("插入后动作时长不能超过3600秒。")
            for frame in frames[index:]:
                frame.time += 0.5
        used_names = {f.name for f in frames}
        name, number = base_name, 2
        while name in used_names:
            suffix = f" {number}"
            name = base_name[:80 - len(suffix)] + suffix
            number += 1
        contacts = frames[i].contacts if duplicate else (None, None)
        frames.insert(index, Keyframe(name, t, angles, contacts))
        self._deleted_frame = None
        self.dirty = True
        self.select(index)

    def delete(self):
        self.ensure_editable()
        frames = self.motion.frames
        if len(frames) == 1:
            raise ValueError("至少保留一个关键帧。")
        index = self.selected
        removed = frames.pop(index)
        offset = frames[0].time
        for f in frames:
            f.time -= offset
        self._deleted_frame = (index, removed, offset)
        self.dirty = True
        self.select(min(self.selected, len(frames) - 1))

    @property
    def can_undo_delete(self) -> bool:
        return self._deleted_frame is not None

    def undo_delete(self):
        self.ensure_editable()
        if self._deleted_frame is None:
            raise ValueError("没有可撤销的删除。")
        index, frame, offset = self._deleted_frame
        for current in self.motion.frames:
            current.time += offset
        self.motion.frames.insert(index, frame)
        self._deleted_frame = None
        self.dirty = True
        self.select(index)

    def stand_pose(self):
        self.ensure_editable()
        self.motion.frames[self.selected].angles = self.home.copy()
        self.dirty = True
        self.select(self.selected)

    def set_method(self, method: str):
        self.ensure_editable()
        if method not in METHODS:
            raise ValueError("未知插值方式。")
        self.motion.interpolation = method
        self.dirty = True
        self.seek(self.cursor)

    def set_physics(self, value: bool):
        self.physics = value
        self.seek(self.cursor)

    def set_balance(self, value: bool):
        self.ensure_editable()
        self.balance_enabled = value
        self.seek(self.cursor)

    def set_loop(self, value: bool):
        self.loop = value
        self.cursor = min(self.cursor, self.duration)
        self._settling = 0.0

    def play(self):
        if self.motion.duration == 0:
            raise ValueError("至少需要两个关键帧才能播放。")
        if self.cursor >= self.duration - 1e-9:
            self.seek(0)
        self.playing = True

    def pause(self):
        self.playing = False

    def advance(self, elapsed: float):
        if not self.playing:
            return
        self._remainder += min(max(elapsed, 0.0), 0.25)
        dt = self.model.opt.timestep
        duration = self.duration
        while self._remainder >= dt and self.playing:
            self._remainder -= dt
            at_end = not self.loop and self.cursor >= duration - 1e-9
            if self.physics:
                self.target = self.sample_target(self.cursor)
                try:
                    self.data.ctrl[:] = (self.balance.control(self.data, self.target)
                                         if self.balance_enabled else self.target)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    self.playing = False
                    self.notice = str(exc)
                    break
                mujoco.mj_step(self.model, self.data)
            self.cursor = ((self.cursor + dt) % duration if self.loop
                           else min(self.cursor + dt, duration))
            if not self.physics:
                self.pose(self.sample_target(self.cursor))
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                self.playing = False
                self.seek(0)
                self.notice = "物理状态异常，已停止并恢复第一帧。请放慢动作或减小角度。"
                break
            if self.physics:
                mujoco.mj_forward(self.model, self.data)
                trunk = self.model.body("trunk_base").id
                if self.data.xmat[trunk, 8] < math.cos(math.radians(70)) or self.data.qpos[2] < 0.04:
                    self.playing = False
                    self.notice = "检测到失稳，回放已暂停。可切换姿态预览检查动作，或延长帧间时间。"
                    break
            if not self.loop and self.cursor >= duration - 1e-9:
                self._settling += dt if at_end else 0.0
                settled = self._settling >= 0.35 and np.max(np.abs(self.data.qvel)) < 0.03
                if not self.physics or settled or self._settling >= 1.5:
                    self.playing = False
                    self.data.ctrl[:] = self.motion.frames[-1].angles
                    self.target = self.data.ctrl.copy()
                    self.notice = "回放完成，已停在末帧。"

    def load(self, raw: bytes):
        # Validate everything before replacing live state, including when playing.
        motion = Motion.from_bytes(raw, self.names, self.limits)
        self.motion = motion
        self._deleted_frame = None
        self.selected = 0
        self.seek(0)
        self.dirty = False
        self.notice = f"已读取 {len(motion.frames)} 个关键帧。"


def action_path(directory: Path, name: str) -> Path:
    if not isinstance(name, str) or not name.strip() or len(name) > 100:
        raise ValueError("请输入1至100个字符的文件名。")
    name = name.strip()
    if "/" in name or "\\" in name or name in (".", "..") or any(ord(c) < 32 for c in name):
        raise ValueError("请输入动作文件名，不含目录路径。")
    if not name.lower().endswith(".json"):
        name += ".json"
    directory = directory.resolve()
    path = directory / name
    if path.resolve().parent != directory or path.is_symlink():
        raise ValueError("动作文件必须位于指定目录内。")
    return path


def save_motion(directory: Path, name: str, motion: Motion) -> Path:
    path = action_path(directory, name)
    raw = motion.to_bytes()
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def read_motion(directory: Path, name: str) -> bytes:
    path = action_path(directory, name)
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("动作文件超过2 MB。")
    return raw
