"""HuskyDuck browser motion editor. Run with Python, not mjpython; no GPU needed."""

from __future__ import annotations

import argparse
import functools
import html
import json
from pathlib import Path
import threading
import time

from mjviser import ViserMujocoScene
import mujoco
import numpy as np
import viser

from motion_editor_client import create_server
from motion_editor_core import (
    DEFAULT_XML,
    MAX_FRAMES,
    MIN_INTERVAL,
    MotionEditor,
    action_path,
    home_key_id,
    read_motion,
    save_motion,
)
from motion_training_export import MAX_SAMPLES, default_root_height, export_training_npz


INTERPOLATIONS = {"五次平滑": "quintic", "三次平滑": "cubic", "线性": "linear"}
CONTACT_MODES = {"自动": None, "支撑": 1, "离地": 0}
REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOT_ROOT = REPO_ROOT / "src/mjlab_microduck/robot"
JOINT_LABELS = {
    "left_hip_yaw": "左髋转向", "left_hip_roll": "左髋侧摆",
    "left_hip_pitch": "左髋前后摆", "left_knee": "左膝", "left_ankle": "左踝",
    "neck_pitch": "脖子俯仰", "head_pitch": "头部俯仰", "head_yaw": "头部转向",
    "head_roll": "头部侧倾", "right_hip_yaw": "右髋转向", "right_hip_roll": "右髋侧摆",
    "right_hip_pitch": "右髋前后摆", "right_knee": "右膝", "right_ankle": "右踝",
}


class BrowserEditor:
    def __init__(self, editor: MotionEditor, server: viser.ViserServer, directory: Path):
        self.editor, self.server, self.directory = editor, server, directory
        self.lock = threading.RLock()
        self.file_name = "head_turn.json"
        self._render_pending = True
        self._last_status = 0.0
        self.edit_controls = []
        self.joint_controls = []
        self._details_frame = None
        self._frame_error = ""
        self._export_motion = None
        self._export_frames = (None, None)
        self.view_path = editor.xml
        self.view_model, self.view_data = editor.model, editor.data
        self.observation_only = False
        self.server.gui.configure_theme(
            control_layout="floating", control_width="large", dark_mode=True,
            show_logo=False, show_share_button=False, brand_color=(50, 120, 239),
        )
        self.server.scene.set_up_direction("+z")
        self.build_scene(editor.model, editor.data)
        self.build_gui()

        @server.on_client_connect
        def connect(client):
            self.set_camera(client)

        # A browser can reconnect while the scene/GUI is still being constructed.
        for client in server.get_clients().values():
            self.set_camera(client)
        self.sync_editor()
        # Preference messages must wait until every input callback is registered.
        self.server.gui.add_html('<span id="motion-editor-ready" hidden></span>')

    def build_scene(self, model, data):
        with self.server.atomic():
            self.server.scene.reset()
            self.scene = ViserMujocoScene(self.server, model, num_envs=1)
            self.scene.camera_tracking_enabled = False
            # Visual geoms (group 2) stay visible; collision geoms (group 3) stay hidden.
            self.grid = self.server.scene.add_grid(
                "/fixed_bodies/world/floor", infinite_grid=True, cell_size=0.10, section_size=0.50,
                cell_thickness=0.72, section_thickness=1.05,
                cell_color=(189, 208, 228), section_color=(161, 187, 215),
                position=(0, 0, 0.001), plane_color=(231, 240, 249), plane_opacity=0.20,
                fade_distance=5.5, fade_strength=2.0, fade_from="camera", shadow_opacity=0.10,
            )
            self.style_grid(not hasattr(self, "appearance") or self.appearance.value in ("深色", "暗色"))
            self.scene.update_from_mjdata(data)

    def set_camera(self, client):
        # Size the view around the map origin; ignore the infinite ground plane.
        mask = (self.view_model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE)
        mask &= self.view_model.geom_group < 3
        if np.any(mask):
            centers = self.view_data.geom_xpos[mask]
            radii = self.view_model.geom_rbound[mask]
            radius = max(float(np.max(np.linalg.norm(centers, axis=1) + radii)), 0.08)
        else:
            radius = max(self.view_model.stat.extent / 2, 0.08)
        direction = np.array((0.8, -1.0, 0.65))
        direction /= np.linalg.norm(direction)
        with client.atomic():
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.position = tuple(direction * radius / np.sin(np.radians(21)) * 1.25)
            # Viser translates look_at when position changes: set the target LAST.
            client.camera.look_at = (0.0, 0.0, 0.0)
            client.camera.fov = float(np.radians(42))

    def build_gui(self):
        gui, e = self.server.gui, self.editor
        css = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
        gui.add_html(f'<style>{css}</style><span id="motion-editor-style"></span>')
        with gui.add_folder("动作控制", expand_by_default=True):
            gui.add_html('<span id="editor-controls-column" hidden></span>')
            self.build_controls(gui, e)
        with gui.add_folder("关节角度", expand_by_default=True):
            gui.add_html('<span id="editor-angles-column" hidden></span>')
            self.build_joint_controls(gui, e)

    def build_controls(self, gui, e):
        gui.add_html('<div class="editor-title"><div class="editor-symbol" aria-hidden="true">'
                     '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7">'
                     '<path d="M6 8h12v7H6zM9 5v3m6-3v3M9 15v4m6-4v4M3 10h3m12 0h3"/>'
                     '<path d="M9 11h.01m6 0h.01" stroke-linecap="round"/></svg></div>'
                     '<div><h1>HuskyDuck</h1><p>动作编辑器</p></div></div>')
        self.build_scene_controls(gui)
        self.status = gui.add_html("")
        with gui.add_folder("回放", expand_by_default=True):
            self.mode = gui.add_dropdown("模式", ("姿态预览", "物理回放"), initial_value="物理回放")
            self.method = gui.add_dropdown("插值曲线", tuple(INTERPOLATIONS), initial_value="五次平滑")
            self.method.on_update(self.guard(self.change_method))
            self.edit_controls.append(self.method)
            self.mode.on_update(self.guard(self.change_mode))
            gui.add_html('<span id="editor-transport-marker" hidden></span>')
            self.transport = gui.add_button("播放", icon="player-play")
            self.transport.on_click(self.guard(self.toggle_play))
            self.restart = gui.add_button("回到起点", icon="player-skip-back")
            self.restart.on_click(self.guard(self.restart_action))
            self.loop = gui.add_checkbox("循环播放", initial_value=True)
            self.loop.on_update(self.guard(self.change_loop))
            self.balance_control = gui.add_checkbox("平衡控制", initial_value=e.balance_enabled)
            self.balance_control.on_update(self.guard(self.change_balance))
            self.scrub = gui.add_slider("进度 (s)", min=0.0, max=e.duration,
                                       step=0.01, initial_value=0.0)
            self.scrub.on_update(self.guard(self.scrub_action))
        tabs = gui.add_tab_group()
        with tabs.add_tab("关键帧"):
            self.frame_summary = gui.add_html("")
            gui.add_html('<span id="editor-frame-nav-marker" hidden></span>')
            self.previous_frame = gui.add_button("上一帧", icon="chevron-left")
            self.previous_frame.on_click(self.guard(functools.partial(self.step_frame, -1)))
            self.next_frame = gui.add_button("下一帧", icon="chevron-right")
            self.next_frame.on_click(self.guard(functools.partial(self.step_frame, 1)))
            gui.add_html('<span id="editor-frame-list-marker" hidden></span>')
            self.frame_list = gui.add_button_group("帧列表", self.visible_frame_options())
            self.frame_list.on_click(self.guard(self.select_list_frame))
            self.frame_select = gui.add_dropdown("跳转到帧", self.frame_options(), visible=False)
            self.frame_select.on_update(self.guard(self.select_frame))
            with gui.add_form(None) as self.frame_form:
                gui.add_html('<span id="editor-frame-fields-marker" hidden></span>')
                self.frame_name = gui.add_text("帧名称", e.motion.frames[0].name)
                # Text preserves empty and partially typed numbers until commit.
                self.frame_time = gui.add_text("帧时间 (s)", "0")
                self.frame_feedback = gui.add_html("")
                gui.add_html('<span id="editor-frame-apply-marker" hidden></span>')
                self.apply_button = gui.add_button("应用修改", icon="check")
                self.apply_button.on_click(self.guard(self.apply_frame_details))
                self.cancel_button = gui.add_button("还原修改")
                self.cancel_button.on_click(self.guard(self.cancel_frame_details))
            self.frame_form.on_submit(self.guard(self.apply_frame_details))
            gui.add_html('<span id="editor-frame-actions-marker" hidden></span>')
            self.add_button = gui.add_button("插入姿态", icon="plus")
            self.add_button.on_click(self.guard(self.add_frame))
            self.duplicate_button = gui.add_button("复制帧", icon="copy")
            self.duplicate_button.on_click(self.guard(self.duplicate_frame))
            self.delete_button = gui.add_button("删除帧", icon="trash")
            self.delete_button.on_click(self.guard(self.delete_frame))
            gui.add_html('<span id="editor-frame-recovery-marker" hidden></span>')
            self.undo_button = gui.add_button("撤销删除", icon="arrow-back-up")
            self.undo_button.on_click(self.guard(self.undo_delete_frame))
            self.stand_button = gui.add_button("恢复站立")
            self.stand_button.on_click(self.guard(self.restore_stand))
            self.edit_controls += [self.previous_frame, self.next_frame,
                                   self.frame_select, self.frame_name, self.frame_time,
                                   self.apply_button, self.cancel_button, self.add_button,
                                   self.duplicate_button, self.delete_button, self.undo_button,
                                   self.stand_button]
            with gui.add_folder("训练接触标注", expand_by_default=False):
                self.contact_controls = []
                for foot, label in enumerate(("左脚接触", "右脚接触")):
                    control = gui.add_dropdown(
                        label, tuple(CONTACT_MODES), initial_value="自动",
                        hint="作用于当前帧到下一帧；自动模式按导出时的脚底高度判断。",
                    )
                    control.on_update(self.guard(functools.partial(self.change_contact, foot)))
                    self.contact_controls.append(control)
                    self.edit_controls.append(control)
        with tabs.add_tab("文件"):
            self.filename = gui.add_text("动作文件名", self.file_name)
            self.filename.on_update(self.guard(self.change_filename))
            self.save_button = gui.add_button("保存到动作目录")
            self.save_button.on_click(self.guard(self.save_file))
            self.download = gui.add_button("下载 JSON")
            self.download.on_click(self.guard(self.download_file))
            self.files = gui.add_dropdown("已保存动作", ("（暂无文件）",))
            self.load_button = gui.add_button("读取所选文件")
            self.load_button.on_click(self.guard(self.load_file))
            self.refresh_button = gui.add_button("刷新文件列表")
            self.refresh_button.on_click(self.guard(self.refresh_files))
            self.upload = gui.add_upload_button("导入 JSON", mime_type="application/json,.json")
            self.upload.on_upload(self.guard(self.upload_file))
            self.file_controls = [self.filename, self.save_button, self.download, self.files,
                                  self.load_button, self.refresh_button, self.upload]
            with gui.add_folder("训练 NPZ", expand_by_default=True):
                self.export_start = gui.add_dropdown("循环起始帧", self.frame_options())
                self.export_end = gui.add_dropdown("循环结束帧", self.frame_options(),
                                                   initial_value=self.frame_options()[-1])
                for side, control in enumerate((self.export_start, self.export_end)):
                    control.on_update(self.guard(functools.partial(self.change_export_frame, side)))
                self.export_speed = gui.add_number("目标速度 (m/s)", initial_value=0.5, step=0.01)
                self.export_height = gui.add_number(
                    "机身高度 (m)", initial_value=default_root_height(e), step=0.001)
                self.export_samples = gui.add_number("每周期采样帧数", initial_value=60,
                                                     min=4, max=MAX_SAMPLES, step=1)
                self.export_threshold = gui.add_number("接触阈值 (mm)", initial_value=3.0,
                                                       min=0.0, step=0.5)
                self.export_button = gui.add_button("导出训练 NPZ", icon="download")
                self.export_button.on_click(self.guard(self.export_training_file))
                self.export_feedback = gui.add_html("")
                self.file_controls += [self.export_start, self.export_end, self.export_speed,
                                       self.export_height, self.export_samples,
                                       self.export_threshold, self.export_button]
            self.refresh_files(None)
        with tabs.add_tab("设置"):
            self.appearance = gui.add_dropdown("外观", ("浅色", "深色", "暗色", "橙色", "粉色", "自定义"), initial_value="深色")
            self.custom_color = gui.add_rgb("自定义颜色", initial_value=(143, 177, 212), visible=False)
            self.appearance.on_update(self.guard(self.change_appearance))
            self.custom_color.on_update(self.guard(self.change_custom_color))
            camera = gui.add_button("重置观察视角")
            camera.on_click(self.guard(lambda event: self.set_camera(event.client)))
            gui.add_markdown(
                "**操作顺序**\n\n1. 暂停，选择关键帧，输入角度。\n"
                "2. 新增关键帧，再修改角度与时间。\n"
                "3. 拖动进度检查过渡，选择插值曲线。\n"
                "4. 姿态预览满意后，切换物理回放。\n"
                "5. 保存到动作目录或下载 JSON。\n\n"
                "**姿态预览**直接展示目标，不测试平衡。**物理回放**使用场景的位置执行器，"
                "并在编辑器运行时增强伺服跟踪（不修改 XML），仍不等同于训练中的 BAM 或真机。明显失稳时自动暂停。\n\n"
                "拖动顶部标题栏移动编辑器，拖动底部手柄调整高度。鼠标拖动旋转视角，滚轮缩放。"
                "Dev Settings 自动保存到当前浏览器，重启后恢复。"
                "选择 XML 后点击加载，同一路径可重新加载；关节一致时沿用动作，否则按新场景初始姿态创建动作。"
                "多个浏览器共享同一份模型和动作。"
            )

    def build_joint_controls(self, gui, e):
        groups = (("头颈", "head", ("neck_pitch", "head_pitch", "head_yaw", "head_roll")),
                  ("左腿", "left", tuple(n for n in e.names if n.startswith("left_"))),
                  ("右腿", "right", tuple(n for n in e.names if n.startswith("right_"))))
        for label, section, names in groups:
            with gui.add_folder(label, expand_by_default=True):
                gui.add_html(f'<span id="editor-joints-{section}" hidden></span>')
                for name in names:
                    i = e.names.index(name)
                    lo, hi = np.degrees(e.limits[i])
                    value = float(np.clip(round(float(np.degrees(e.home[i])), 4), lo, hi))
                    slider = gui.add_slider(JOINT_LABELS[name], min=float(lo), max=float(hi),
                                            step=0.1, initial_value=value, hint=name)
                    slider.on_update(self.guard(functools.partial(self.change_joint, name)))
                    self.joint_controls.append((name, slider))
                    self.edit_controls.append(slider)

    def build_scene_controls(self, gui):
        with gui.add_folder("模型场景", expand_by_default=True):
            self.scene_paths = {str(p.relative_to(ROBOT_ROOT)): p.resolve()
                                for p in sorted(ROBOT_ROOT.rglob("scene*.xml"))}
            if self.view_path not in self.scene_paths.values():
                self.scene_paths[str(self.view_path)] = self.view_path
            selected = next(label for label, p in self.scene_paths.items() if p == self.view_path)
            self.scene_select = gui.add_dropdown("XML 场景", (*self.scene_paths, "自定义路径"),
                                                 initial_value=selected)
            self.xml_path = gui.add_text("XML 路径", str(self.view_path), visible=False)
            self.scene_select.on_update(self.guard(self.select_scene))
            self.xml_path.on_update(self.guard(self.change_scene_path))
            self.xml_load = gui.add_button("加载 XML", icon="refresh")
            self.xml_load.on_click(self.guard(self.load_scene))
            self.scene_status = gui.add_html("")

    def select_scene(self, event):
        self.xml_path.visible = event.target.value == "自定义路径"
        if event.target.value in self.scene_paths:
            self.xml_path.value = str(self.scene_paths[event.target.value])

    def change_scene_path(self, event):
        if event.target.value != str(self.scene_paths.get(self.scene_select.value, "")):
            self.scene_select.value = "自定义路径"
            self.xml_path.visible = True

    def load_scene(self, _):
        path = Path(self.xml_path.value).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        path = path.resolve(strict=True)
        if path.suffix.lower() != ".xml":
            raise ValueError("请选择 XML 文件。")
        model = mujoco.MjModel.from_xml_path(str(path))
        old = self.editor
        candidate = None
        try:
            candidate = MotionEditor(path, model=model)
        except ValueError as exc:
            key = home_key_id(model)
            data = mujoco.MjData(model)
            if key >= 0:
                mujoco.mj_resetDataKeyframe(model, data, key)
            mujoco.mj_forward(model, data)
            notice = f"模型观察模式；当前动作已保留。{exc}"
        else:
            candidate.loop, candidate.physics = old.loop, old.physics
            candidate.balance_enabled = old.balance_enabled
            compatible = set(candidate.names) == set(old.names)
            incompatible_reason = "模型关节与当前动作不同。"
            if compatible:
                try:
                    candidate.load(old.motion.to_bytes())
                    candidate.selected = min(old.selected, len(candidate.motion.frames) - 1)
                    candidate.seek(old.cursor)
                    candidate.dirty = old.dirty
                except ValueError as exc:
                    compatible = False
                    incompatible_reason = str(exc)
            data = candidate.data
            if compatible:
                notice = f"已加载 {path.name}，沿用 {len(old.motion.frames)} 个关键帧。"
            else:
                notice = (f"已加载 {path.name}；旧动作与该场景不兼容，"
                          f"已按当前初始姿态创建新的关键帧动作。{incompatible_reason}")
                candidate.notice = notice
        try:
            self.build_scene(model, data)
        except (ValueError, RuntimeError, OSError) as exc:
            self.build_scene(self.view_model, self.view_data)
            raise ValueError(f"模型显示失败：{exc}") from exc
        old.pause()
        if candidate is not None:
            self.editor = candidate
        self.view_path, self.view_model, self.view_data = path, model, data
        self.observation_only = candidate is None
        self.editor.notice = notice
        for client in self.server.get_clients().values():
            self.set_camera(client)

    def guard(self, function):
        def callback(event):
            # Viser invokes callbacks for Python-side assignments too.
            if event.client_id is None:
                return
            with self.lock:
                try:
                    action = function.func if isinstance(function, functools.partial) else function
                    if action.__name__ in {
                        "select_frame", "select_list_frame", "step_frame", "change_joint",
                        "add_frame", "duplicate_frame", "change_method", "change_mode",
                        "toggle_play", "restart_action", "scrub_action", "restore_stand",
                        "save_file", "download_file", "undo_delete_frame",
                        "change_contact", "change_export_frame", "export_training_file",
                    }:
                        self.commit_frame_details()
                    function(event)
                except (ValueError, OSError) as exc:
                    self.editor.notice = str(exc)
                self.sync_editor()
                self._render_pending = True
        return callback

    def frame_options(self):
        return tuple(f"{i + 1:02d} · {f.time:.2f}s · {f.name}" for i, f in enumerate(self.editor.motion.frames))

    def visible_frame_options(self):
        e = self.editor
        start = max(0, min(e.selected - 2, len(e.motion.frames) - 5))
        return tuple(f"{'●' if i == e.selected else '○'} {i + 1:02d} · {f.time:.2f}s · {f.name}"
                     for i, f in enumerate(e.motion.frames) if start <= i < start + 5)

    def reset_frame_details(self):
        f = self.editor.motion.frames[self.editor.selected]
        self._details_frame = f
        self.frame_name.value = f.name
        self.frame_time.value = str(f.time)
        self._frame_error = ""

    def commit_frame_details(self):
        if self._details_frame is not self.editor.motion.frames[self.editor.selected]:
            return
        try:
            raw_time = self.frame_time.value.strip()
            if not raw_time:
                raise ValueError("请输入帧时间（秒）。")
            try:
                time_s = float(raw_time)
            except ValueError as exc:
                raise ValueError("帧时间需要是有效数字，例如 0.5。") from exc
            f = self.editor.motion.frames[self.editor.selected]
            if self.frame_name.value != f.name or time_s != f.time:
                self.editor.set_frame_details(self.frame_name.value, time_s)
        except ValueError as exc:
            self._frame_error = str(exc)
            raise
        self.reset_frame_details()

    def sync_editor(self):
        e = self.editor
        with self.server.atomic():
            opts = self.frame_options()
            if self.frame_select.options != opts:
                self.frame_select.options = opts
            self.frame_select.value = opts[e.selected]
            self.frame_select.visible = len(opts) > 5
            visible = self.visible_frame_options()
            if self.frame_list.options != visible:
                self.frame_list.options = visible
            f = e.motion.frames[e.selected]
            if self._details_frame is not f:
                self.reset_frame_details()
            self.frame_summary.content = (
                f'<div class="editor-frame-summary" data-editable="{str(not self.observation_only and not e.playing).lower()}">'
                f'<strong>第 {e.selected + 1} / {len(opts)} 帧</strong>'
                f'<span>总时长 {e.duration:.2f} s</span></div>'
            )
            lower = e.motion.frames[e.selected - 1].time + MIN_INTERVAL if e.selected else 0
            upper = (e.motion.frames[e.selected + 1].time - MIN_INTERVAL
                     if e.selected + 1 < len(opts) else 3600)
            hint = ("首帧固定为 0 秒" if e.selected == 0
                    else f"可用时间 {lower:.2f}–{upper:.2f} s")
            if e.selected:
                hint += f" · 与上一帧间隔 {f.time - e.motion.frames[e.selected - 1].time:.2f} s"
            self.frame_feedback.content = (
                f'<div class="editor-frame-feedback" data-error="{str(bool(self._frame_error)).lower()}">'
                f'<p>{html.escape(hint)}</p>'
                + (f'<p role="alert">{html.escape(self._frame_error)}</p>' if self._frame_error else "")
                + '</div>'
            )
            self.scrub.max = max(e.duration, 0.01)
            self.scrub.value = min(round(e.cursor, 2), e.duration)
            self.scrub.disabled = self.observation_only or len(e.motion.frames) == 1
            self.method.value = next(label for label, method in INTERPOLATIONS.items()
                                     if method == e.motion.interpolation)
            self.mode.value = "物理回放" if e.physics else "姿态预览"
            self.loop.value = e.loop
            self.balance_control.value = e.balance_enabled
            self.balance_control.disabled = self.observation_only or e.playing or not e.physics or not e.balance.available
            self.transport.label = "暂停" if e.playing else "播放"
            self.transport.icon = "player-pause" if e.playing else "player-play"
            for name, slider in self.joint_controls:
                i = e.names.index(name)
                lo, hi = np.degrees(e.limits[i])
                value = float(np.clip(round(float(np.degrees(f.angles[i])), 4), lo, hi))
                slider.min, slider.max = float(lo), float(hi)
                slider.value = value
            for foot, control in enumerate(self.contact_controls):
                control.value = next(label for label, value in CONTACT_MODES.items()
                                     if value == f.contacts[foot])
            self.sync_export_controls(opts)
            for control in self.edit_controls:
                control.disabled = self.observation_only or e.playing
            for control in (self.mode, self.transport, self.restart, self.loop, *self.file_controls):
                control.disabled = self.observation_only
            self.load_button.disabled = self.observation_only or self.files.options == ("（暂无文件）",)
            self.frame_time.disabled = self.observation_only or e.playing or e.selected == 0
            self.delete_button.disabled = self.observation_only or e.playing or len(e.motion.frames) == 1
            self.previous_frame.disabled = self.observation_only or e.playing or e.selected == 0
            self.next_frame.disabled = self.observation_only or e.playing or e.selected == len(opts) - 1
            self.undo_button.disabled = self.observation_only or e.playing or not e.can_undo_delete
            self.add_button.disabled = self.observation_only or e.playing or len(opts) >= MAX_FRAMES
            self.duplicate_button.disabled = self.add_button.disabled
            self.export_button.disabled = self.observation_only or len(opts) < 2
            self.update_status()

    def sync_export_controls(self, options):
        e = self.editor
        if self._export_motion is not e.motion:
            self._export_motion = e.motion
            self._export_frames = (e.motion.frames[0], e.motion.frames[-1])
            self.export_height.value = default_root_height(e)
            self.export_feedback.content = ""
        selected = []
        for side, control in enumerate((self.export_start, self.export_end)):
            frame = self._export_frames[side]
            index = next((i for i, current in enumerate(e.motion.frames) if current is frame),
                         0 if side == 0 else len(options) - 1)
            if control.options != options:
                control.options = options
            control.value = options[index]
            selected.append(e.motion.frames[index])
        self._export_frames = tuple(selected)

    def change_export_frame(self, side, event):
        frames = list(self._export_frames)
        frames[side] = self.editor.motion.frames[self.frame_options().index(event.target.value)]
        self._export_frames = tuple(frames)

    def change_contact(self, foot, event):
        self.editor.set_contact(foot, CONTACT_MODES[event.target.value])

    def export_training_file(self, event):
        try:
            filename = action_path(self.directory, self.file_name).stem + "_reference.npz"
            options = self.frame_options()
            result = export_training_npz(
                self.editor,
                start_frame=options.index(self.export_start.value),
                end_frame=options.index(self.export_end.value),
                speed=self.export_speed.value, root_height=self.export_height.value,
                samples=self.export_samples.value,
                contact_threshold=self.export_threshold.value / 1000,
            )
            event.client.send_file_download(filename, result.content, save_immediately=True)
        except (ValueError, OSError) as exc:
            self.export_feedback.content = (
                f'<p class="editor-export-feedback" role="alert">{html.escape(str(exc))}</p>')
            raise
        summary = (f"已导出 {filename} · 周期 {result.period:.3f} s · {result.samples} 帧/档"
                   f" · 左/右脚支撑 {result.support_counts[0]}/{result.support_counts[1]} 帧"
                   f" · 最低脚底 {result.min_sole_height * 1000:.1f} mm")
        self.export_feedback.content = f'<p class="editor-export-feedback">{html.escape(summary)}</p>'
        self.editor.notice = summary

    def update_status(self):
        e = self.editor
        try:
            path = str(self.view_path.relative_to(ROBOT_ROOT))
        except ValueError:
            path = str(self.view_path)
        self.scene_status.content = (
            f'<div class="editor-scene-summary">当前：{html.escape(path)}<br>'
            f'{self.view_model.nbody - 1} 个刚体 · {self.view_model.nu} 个执行器 · '
            f'{"模型观察" if self.observation_only else "动作编辑"}</div>'
        )
        if self.observation_only:
            self.status.content = (
                '<div class="editor-status" data-playing="false">'
                '<div class="editor-state"><i class="editor-dot"></i>模型观察</div>'
                f'<div class="editor-meta">{html.escape(path)}</div>'
                f'<p class="editor-notice">{html.escape(e.notice)}</p></div>'
            )
            return
        state = "播放中" if e.playing else "已暂停"
        dirty = "未保存" if e.dirty else "已保存"
        mode = "物理回放" if e.physics else "姿态预览"
        error = float(np.max(np.abs(np.degrees(e.target - e.data.qpos[e.qpos_ids]))))
        metrics = []
        if e.physics:
            balanced = e.balance_enabled and e.balance.available
            metrics = [f'{"动作偏差" if balanced else "跟踪偏差"} {error:.1f}°',
                       f'仿真 {e.data.time:.1f} s']
            if balanced:
                metrics = [metrics[0], f'倾角 {e.balance.tilt_degrees:.1f}°',
                           e.balance.contact_label, metrics[1]]
        metric_html = ''.join(f'<span>{html.escape(value)}</span>' for value in metrics)
        self.status.content = (
            f'<div class="editor-status" data-playing="{str(e.playing).lower()}">'
            f'<div class="editor-status-line"><span class="editor-state"><i class="editor-dot"></i>'
            f'{mode} · {state}</span><span class="editor-counter">{e.cursor:.2f} / {e.duration:.2f} s</span></div>'
            f'<div class="editor-meta">{len(e.motion.frames)} 帧 · {dirty}</div>'
            f'<div class="editor-metrics">{metric_html}</div>'
            f'<p class="editor-notice">{html.escape(e.notice)}</p></div>'
        )

    def change_joint(self, name, event):
        self.editor.set_joint(self.editor.names.index(name), float(event.target.value))
        self.editor.notice = "姿态已更新，记得保存动作。"

    def change_method(self, event):
        self.editor.set_method(INTERPOLATIONS[event.target.value])
        self.editor.notice = f"插值已切换为{event.target.value}。"

    def change_mode(self, event):
        self.editor.set_physics(event.target.value == "物理回放")
        self.editor.notice = "模式已切换；点击播放开始。"

    def change_appearance(self, event):
        self.custom_color.visible = self.appearance.value == "自定义"
        self.update_appearance()

    def change_custom_color(self, event):
        for client in self.server.get_clients().values():
            client._websock_connection.queue_message(viser._messages.RunJavascriptMessage(
                source=f"window.XgoDuckPreferences.setCustomColor({json.dumps(event.target.value)});"
            ))
        if self.appearance.value == "自定义":
            self.update_appearance()

    def update_appearance(self):
        dark = self.appearance.value in ("深色", "暗色")
        if self.appearance.value == "自定义":
            dark = sum(c * weight for c, weight in zip(self.custom_color.value, (0.2126, 0.7152, 0.0722))) / 255 < 0.42
        # Save the specific palette before restoring the following native theme.
        for client in self.server.get_clients().values():
            client._websock_connection.queue_message(viser._messages.RunJavascriptMessage(
                source=f"window.XgoDuckPreferences.setAppearance({json.dumps(self.appearance.value)});"
            ))
        self.server.gui.configure_theme(
            control_layout="floating", control_width="large", dark_mode=dark,
            show_logo=False, show_share_button=False, brand_color=(50, 120, 239),
        )
        self.style_grid(dark)

    def style_grid(self, dark):
        if hasattr(self, "appearance") and self.appearance.value == "自定义":
            color = self.custom_color.value
            def mix(target, amount):
                return tuple(round(c * (1 - amount) + target * amount) for c in color)
            self.grid.cell_color = mix(210 if dark else 70, 0.45 if dark else 0.32)
            self.grid.section_color = mix(235 if dark else 50, 0.55 if dark else 0.44)
            self.grid.plane_color = mix(0 if dark else 255, 0.4)
            self.grid.plane_opacity = 0.14 if dark else 0.28
            return
        palettes = {
            "暗色": ((92, 98, 101), (125, 133, 138), (28, 31, 34), 0.14),
            "橙色": ((208, 176, 136), (191, 137, 96), (248, 239, 224), 0.28),
            "粉色": ((211, 177, 191), (193, 145, 165), (249, 233, 241), 0.28),
        }
        palette = palettes.get(self.appearance.value) if hasattr(self, "appearance") else None
        if palette:
            self.grid.cell_color, self.grid.section_color, self.grid.plane_color, self.grid.plane_opacity = palette
            return
        self.grid.cell_color = (78, 112, 152) if dark else (189, 208, 228)
        self.grid.section_color = (102, 139, 181) if dark else (161, 187, 215)
        self.grid.plane_color = (30, 47, 68) if dark else (231, 240, 249)
        self.grid.plane_opacity = 0.10 if dark else 0.28

    def change_loop(self, event):
        self.editor.set_loop(bool(event.target.value))

    def change_balance(self, event):
        self.editor.set_balance(bool(event.target.value))
        self.editor.notice = "平衡控制已开启。" if self.editor.balance_enabled else "平衡控制已关闭。"

    def toggle_play(self, _):
        if self.editor.playing:
            self.editor.pause()
            self.editor.notice = "已暂停。"
        else:
            self.editor.play()
            self.editor.notice = "循环回放中。" if self.editor.loop else "回放中。"

    def restart_action(self, _):
        self.editor.seek(0)
        self.editor.notice = "已回到起点。"

    def scrub_action(self, event):
        self.editor.seek(float(event.target.value))
        self.editor.notice = "正在检查中间目标姿态；编辑角度会回到所选关键帧。"

    def select_frame(self, event):
        self.editor.select(self.frame_options().index(event.target.value))
        self.editor.notice = "正在编辑所选关键帧。"

    def select_list_frame(self, event):
        index = int(event.target.value.split(" · ", 1)[0][2:]) - 1
        self.editor.select(index)
        self.editor.notice = "正在编辑所选关键帧。"

    def step_frame(self, step, _):
        self.editor.select(self.editor.selected + step)
        self.editor.notice = "正在编辑所选关键帧。"

    def apply_frame_details(self, _):
        self.commit_frame_details()
        self.editor.notice = "帧名称和时间已应用，记得保存动作。"

    def cancel_frame_details(self, _):
        self.reset_frame_details()
        self.editor.notice = "已还原帧名称和时间。"

    def add_frame(self, _):
        self.editor.add()
        self.editor.notice = "已插入当前姿态并选中新帧，可继续修改名称和角度。"

    def duplicate_frame(self, _):
        self.editor.add(duplicate=True)
        self.editor.notice = "已复制所选帧；后续帧顺延0.5秒。"

    def delete_frame(self, _):
        name = self.editor.motion.frames[self.editor.selected].name
        self.editor.delete()
        self.editor.notice = f"已删除“{name}”，可点击撤销删除恢复。"

    def undo_delete_frame(self, _):
        self.editor.undo_delete()
        self.editor.notice = "已恢复删除的帧和原时间。"

    def restore_stand(self, _):
        self.editor.stand_pose()
        self.editor.notice = "所选帧已恢复 STAND 目标。"

    def change_filename(self, event):
        self.file_name = event.target.value

    def refresh_files(self, _):
        files = tuple(sorted(p.name for p in self.directory.glob('*.json') if p.is_file() and not p.is_symlink()))
        self.files.options = files or ("（暂无文件）",)
        self.load_button.disabled = not files

    def save_file(self, _):
        path = save_motion(self.directory, self.file_name, self.editor.motion)
        self.editor.dirty = False
        self.editor.notice = f"已保存：{path.name}"
        self.refresh_files(None)
        self.files.value = path.name

    def load_file(self, _):
        self.editor.load(read_motion(self.directory, self.files.value))
        self.file_name = self.files.value
        self.filename.value = self.file_name

    def download_file(self, event):
        name = action_path(self.directory, self.file_name).name
        event.client.send_file_download(name, self.editor.motion.to_bytes())
        self.editor.notice = f"已发送下载：{name}"

    def upload_file(self, event):
        uploaded = event.target.value
        self.editor.load(uploaded.content)
        self.file_name = Path(uploaded.name).name
        self.filename.value = self.file_name

    def run(self):
        previous = time.monotonic()
        while True:
            now = time.monotonic()
            with self.lock:
                was_playing = self.editor.playing and not self.observation_only
                if not self.observation_only:
                    self.editor.advance(now - previous)
                if self._render_pending or was_playing:
                    with self.server.atomic():
                        self.scene.update_from_mjdata(self.view_data)
                    self._render_pending = False
                if now - self._last_status > 0.1 or was_playing != self.editor.playing:
                    self.scrub.value = min(round(self.editor.cursor, 2), self.editor.duration)
                    self.update_status()
                    self._last_status = now
                if was_playing and not self.editor.playing:
                    self.sync_editor()
            previous = now
            time.sleep(max(0.0, 1 / 60 - (time.monotonic() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--motion-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "motions")
    parser.add_argument("--load", help="启动时读取动作目录里的 JSON 文件名")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port 必须在1至65535之间。")
    editor = MotionEditor(args.xml)
    if args.load:
        editor.load(read_motion(args.motion_dir, args.load))
    server = create_server(host=args.host, port=args.port, label="HuskyDuck 动作编辑器")
    try:
        app = BrowserEditor(editor, server, args.motion_dir.resolve())
        print(f"[READY] HuskyDuck 动作编辑器 http://{args.host}:{server.get_port()}", flush=True)
        print(f"[FILES] {args.motion_dir.resolve()}", flush=True)
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
