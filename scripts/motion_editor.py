"""XgoDuck browser motion editor. Run with Python, not mjpython; no GPU needed."""

from __future__ import annotations

import argparse
import functools
import html
from pathlib import Path
import threading
import time

from mjviser import ViserMujocoScene
import numpy as np
import viser

from motion_editor_core import DEFAULT_XML, MotionEditor, action_path, read_motion, save_motion


INTERPOLATIONS = {"五次平滑": "quintic", "三次平滑": "cubic", "线性": "linear"}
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
        self.server.gui.configure_theme(
            control_layout="fixed", control_width="large", dark_mode=False,
            show_logo=False, show_share_button=False, brand_color=(28, 132, 98),
        )
        self.server.scene.set_up_direction("+z")
        self.scene = ViserMujocoScene(server, editor.model, num_envs=1)
        self.scene.camera_tracking_enabled = False
        # MuJoCo visual geoms (group 2) stay visible; collision geoms (group 3) stay hidden.
        self.server.scene.add_grid(
            "/editor/grid", width=2, height=2, cell_size=0.05, section_size=0.25,
            cell_color=(205, 213, 217), section_color=(137, 153, 163),
            position=(0, 0, 0.001), plane_opacity=0.0,
        )
        self.build_gui()

        @server.on_client_connect
        def connect(client):
            self.set_camera(client)

        self.sync_editor()
        self.scene.update_from_mjdata(editor.data)

    @staticmethod
    def set_camera(client):
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.position = (0.40, -0.50, 0.32)
        client.camera.look_at = (0.0, 0.0, 0.10)

    def build_gui(self):
        gui, e = self.server.gui, self.editor
        gui.add_markdown("# XgoDuck 动作编辑器\n关节姿态 · 关键帧 · 平滑回放")
        self.status = gui.add_markdown("")
        with gui.add_folder("回放与时间", expand_by_default=True):
            self.mode = gui.add_dropdown("回放方式", ("姿态预览", "物理回放"), initial_value="姿态预览")
            self.method = gui.add_dropdown("插值曲线", tuple(INTERPOLATIONS), initial_value="五次平滑")
            self.method.on_update(self.guard(self.change_method))
            self.edit_controls.append(self.method)
            self.mode.on_update(self.guard(self.change_mode))
            self.transport = gui.add_button_group("播放控制", ("播放", "暂停", "回到起点"))
            self.transport.on_click(self.guard(self.transport_action))
            self.loop = gui.add_checkbox("循环播放", initial_value=False)
            self.loop.on_update(self.guard(self.change_loop))
            self.scrub = gui.add_slider("动作进度 (s)", min=0.0, max=e.motion.duration,
                                       step=0.01, initial_value=0.0)
            self.scrub.on_update(self.guard(self.scrub_action))
        tabs = gui.add_tab_group()
        with tabs.add_tab("姿态与关键帧"):
            self.frame_select = gui.add_dropdown("选择关键帧", self.frame_options())
            self.frame_select.on_update(self.guard(self.select_frame))
            self.frame_name = gui.add_text("帧名称", e.motion.frames[0].name)
            self.frame_time = gui.add_number("帧时间 (s)", initial_value=0.0, min=0.0,
                                             max=3600.0, step=0.01)
            self.frame_name.on_update(self.guard(self.rename_frame))
            self.frame_time.on_update(self.guard(self.change_frame_time))
            self.add_button = gui.add_button("在所选帧后新增")
            self.add_button.on_click(self.guard(self.add_frame))
            self.delete_button = gui.add_button("删除所选帧")
            self.delete_button.on_click(self.guard(self.delete_frame))
            self.stand_button = gui.add_button("此帧恢复 STAND")
            self.stand_button.on_click(self.guard(self.restore_stand))
            self.edit_controls += [self.frame_select, self.frame_name, self.frame_time,
                                   self.add_button, self.delete_button, self.stand_button]
            self.timeline = gui.add_html("")
            groups = (("头颈 · 4个关节", ("neck_pitch", "head_pitch", "head_yaw", "head_roll")),
                      ("左腿 · 5个关节", tuple(n for n in e.names if n.startswith("left_"))),
                      ("右腿 · 5个关节", tuple(n for n in e.names if n.startswith("right_"))))
            for label, names in groups:
                with gui.add_folder(label, expand_by_default=label.startswith("头颈")):
                    for name in names:
                        i = e.names.index(name)
                        lo, hi = np.degrees(e.limits[i])
                        value = float(np.clip(round(float(np.degrees(e.home[i])), 4), lo, hi))
                        number = gui.add_number(f"{JOINT_LABELS[name]} (°)", initial_value=value,
                                                min=float(lo), max=float(hi), step=0.1, hint=name)
                        slider = gui.add_slider(f"{JOINT_LABELS[name]}滑块", min=float(lo), max=float(hi),
                                                step=0.1, initial_value=value, hint=name)
                        number.on_update(self.guard(functools.partial(self.change_joint, i)))
                        slider.on_update(self.guard(functools.partial(self.change_joint, i)))
                        self.joint_controls.append((i, number, slider))
                        self.edit_controls += [number, slider]
        with tabs.add_tab("动作文件"):
            gui.add_markdown("角度以度数编辑，文件以弧度保存。读取失败时保留当前动作。")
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
            gui.add_markdown(f"保存目录：`{self.directory}`")
            self.refresh_files(None)
        with tabs.add_tab("查看与帮助"):
            camera = gui.add_button("重置观察视角")
            camera.on_click(self.guard(lambda event: self.set_camera(event.client)))
            gui.add_markdown(
                "**操作顺序**\n\n1. 暂停，选择关键帧，输入角度。\n"
                "2. 新增关键帧，再修改角度与时间。\n"
                "3. 拖动进度检查过渡，选择插值曲线。\n"
                "4. 姿态预览满意后，切换物理回放。\n"
                "5. 保存到动作目录或下载 JSON。\n\n"
                "**姿态预览**直接展示目标，不测试平衡。**物理回放**使用场景的普通位置执行器，"
                "不等同于训练中的 BAM 或真机。明显失稳时自动暂停。\n\n"
                "鼠标拖动旋转视角，滚轮缩放。多个浏览器共享同一份动作。"
            )

    def guard(self, function):
        def callback(event):
            # Viser invokes callbacks for Python-side assignments too.
            if event.client_id is None:
                return
            with self.lock:
                try:
                    function(event)
                except (ValueError, OSError) as exc:
                    self.editor.notice = str(exc)
                self.sync_editor()
                self._render_pending = True
        return callback

    def frame_options(self):
        return tuple(f"{i:02d} · {f.time:.2f}s · {f.name}" for i, f in enumerate(self.editor.motion.frames))

    def sync_editor(self):
        e = self.editor
        with self.server.atomic():
            opts = self.frame_options()
            if self.frame_select.options != opts:
                self.frame_select.options = opts
            self.frame_select.value = opts[e.selected]
            f = e.motion.frames[e.selected]
            self.frame_name.value = f.name
            self.frame_time.value = f.time
            self.scrub.max = max(e.motion.duration, 0.01)
            self.scrub.value = min(round(e.cursor, 4), e.motion.duration)
            self.scrub.disabled = len(e.motion.frames) == 1
            self.method.value = next(label for label, method in INTERPOLATIONS.items()
                                     if method == e.motion.interpolation)
            self.mode.value = "物理回放" if e.physics else "姿态预览"
            for i, number, slider in self.joint_controls:
                lo, hi = np.degrees(e.limits[i])
                value = float(np.clip(round(float(np.degrees(f.angles[i])), 4), lo, hi))
                number.value = value
                slider.value = value
            for control in self.edit_controls:
                control.disabled = e.playing
            self.frame_time.disabled = e.playing or e.selected == 0
            self.delete_button.disabled = e.playing or len(e.motion.frames) == 1
            self.timeline.content = self.timeline_html()
            self.update_status()

    def update_status(self):
        e = self.editor
        state = "播放中" if e.playing else "已暂停"
        dirty = "未保存" if e.dirty else "已保存 / 已读取"
        mode = "物理回放" if e.physics else "姿态预览"
        error = float(np.max(np.abs(np.degrees(e.target - e.data.qpos[e.qpos_ids]))))
        extra = f" · 最大角度偏差 {error:.1f}°" if e.physics else ""
        self.status.content = (
            f"**{mode} · {state}**  \n"
            f"{e.cursor:.2f} / {e.motion.duration:.2f} s · {len(e.motion.frames)} 帧 · {dirty}{extra}  \n"
            f"{html.escape(e.notice)}"
        )

    def timeline_html(self):
        e = self.editor
        rows = []
        # The selector remains the navigation control; this is a compact overview.
        start = max(0, e.selected - 3)
        for i in range(start, min(len(e.motion.frames), start + 7)):
            f = e.motion.frames[i]
            selected = i == e.selected
            color = "#187653" if selected else "#64748b"
            rows.append(f'<div style="display:flex;gap:12px;padding:5px 0;color:{color};'
                        f'font-weight:{600 if selected else 400}"><span>{i:02d}</span>'
                        f'<span style="flex:1">{html.escape(f.name)}</span><span>{f.time:.2f} s</span></div>')
        return '<div style="font-size:13px;line-height:20px;padding:8px 0">'+''.join(rows)+'</div>'

    def change_joint(self, index, event):
        self.editor.set_joint(index, float(event.target.value))
        self.editor.notice = "姿态已更新，记得保存动作。"

    def change_method(self, event):
        self.editor.set_method(INTERPOLATIONS[event.target.value])
        self.editor.notice = f"插值已切换为{event.target.value}。"

    def change_mode(self, event):
        self.editor.set_physics(event.target.value == "物理回放")
        self.editor.notice = "模式已切换；点击播放开始。"

    def change_loop(self, event):
        self.editor.loop = bool(event.target.value)

    def transport_action(self, event):
        if event.target.value == "播放":
            self.editor.play()
            self.editor.notice = "回放中；可随时暂停。"
        elif event.target.value == "暂停":
            self.editor.pause()
            self.editor.notice = "已暂停，继续播放将沿当前状态推进。"
        else:
            self.editor.seek(0)
            self.editor.notice = "已回到起点。"

    def scrub_action(self, event):
        self.editor.seek(float(event.target.value))
        self.editor.notice = "正在检查中间目标姿态；编辑角度会回到所选关键帧。"

    def select_frame(self, event):
        self.editor.select(self.frame_options().index(event.target.value))
        self.editor.notice = "正在编辑所选关键帧。"

    def rename_frame(self, event):
        self.editor.rename(event.target.value)

    def change_frame_time(self, event):
        self.editor.set_time(float(event.target.value))

    def add_frame(self, _):
        self.editor.add()
        self.editor.notice = "已新增关键帧，可修改名称、时间和角度。"

    def delete_frame(self, _):
        self.editor.delete()
        self.editor.notice = "已删除所选关键帧。"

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
                was_playing = self.editor.playing
                self.editor.advance(now - previous)
                if self._render_pending or was_playing:
                    self.scene.update_from_mjdata(self.editor.data)
                    self._render_pending = False
                if now - self._last_status > 0.1 or was_playing != self.editor.playing:
                    self.scrub.value = min(round(self.editor.cursor, 4), self.editor.motion.duration)
                    self.update_status()
                    self._last_status = now
                if was_playing and not self.editor.playing:
                    self.sync_editor()
            previous = now
            time.sleep(max(0.0, 1 / 30 - (time.monotonic() - now)))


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
    server = viser.ViserServer(host=args.host, port=args.port, label="XgoDuck 动作编辑器")
    try:
        app = BrowserEditor(editor, server, args.motion_dir.resolve())
        print(f"[READY] XgoDuck 动作编辑器 http://{args.host}:{server.get_port()}", flush=True)
        print(f"[FILES] {args.motion_dir.resolve()}", flush=True)
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
