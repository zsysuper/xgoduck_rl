"""五次平滑插值回放：STAND → 正向转头 → 回正 → 反向转头 → 回正。

每段默认 0.5 秒，完整序列 2 秒；每段两端目标速度和加速度均为零。

Mac: .viewer-venv/bin/mjpython docs/cubic_motion_play.py
CPU: .viewer-venv/bin/python docs/cubic_motion_play.py --headless
只有 MuJoCo / NumPy 依赖，不需要 Torch、GPU 或训练好的模型。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import threading
import time

import mujoco
import numpy as np


DEFAULT_XML = (Path(__file__).resolve().parents[1] /
               "src/mjlab_microduck/robot/xgoduck/scene_walk.xml")


def interpolate(t: float, times: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """绝对目标角（rad）。每段起止速度和加速度为零；末帧后保持不变。"""
    if t <= times[0]:
        return poses[0].copy()
    if t >= times[-1]:
        return poses[-1].copy()
    k = int(np.searchsorted(times, t, side="right") - 1)
    u = (t - times[k]) / (times[k + 1] - times[k])
    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    return (1.0 - s) * poses[k] + s * poses[k + 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--seconds-per-transition", type=float, default=0.5)
    parser.add_argument("--angle-deg", type=float, default=20.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.seconds_per_transition) or args.seconds_per_transition <= 0:
        parser.error("seconds-per-transition 必须是有限正数。")
    if not math.isfinite(args.angle_deg):
        parser.error("angle-deg 必须是有限数。")

    model = mujoco.MjModel.from_xml_path(str(args.xml.resolve(strict=True)))
    data = mujoco.MjData(model)
    stand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    if stand < 0:
        parser.error("场景需要包含 STAND 关键帧。")
    # 初始化位置和舵机目标，避免零目标启动后翻倒。
    mujoco.mj_resetDataKeyframe(model, data, stand)
    mujoco.mj_forward(model, data)

    # 使用关节名查找控制列，不把 head_yaw 的动作下标写死。
    joint_ids = model.actuator_trnid[:, 0]
    names = [model.joint(int(j)).name for j in joint_ids]
    if "head_yaw" not in names:
        parser.error("模型需要有控制 head_yaw 的执行器。")
    head = names.index("head_yaw")
    yaw = math.radians(args.angle_deg)
    jid = int(joint_ids[head])
    if model.jnt_limited[jid] and not (
        model.jnt_range[jid, 0] <= -abs(yaw) <= abs(yaw) <= model.jnt_range[jid, 1]
    ):
        parser.error("转头角度超出 head_yaw 的关节范围。")

    # 五个关键帧；每一行都有全部执行器的目标角，单位 rad。
    times = np.arange(5, dtype=float) * args.seconds_per_transition
    poses = np.tile(model.key_ctrl[stand], (5, 1))
    poses[:, head] = [0.0, yaw, 0.0, -yaw, 0.0]
    print("关键帧时间(s):", times.tolist(), flush=True)
    print("head_yaw 目标(deg):", [0, args.angle_deg, 0, -args.angle_deg, 0], flush=True)

    paused = threading.Event()
    restart = threading.Event()

    def key_callback(key: int) -> None:
        if key == ord(" "):
            paused.clear() if paused.is_set() else paused.set()
        elif key in (ord("R"), ord("r")):
            restart.set()

    def step() -> None:
        t = data.time % times[-1] if args.loop else data.time
        # ctrl 是角度目标；不要将插值结果直接写进 qpos 让关节瞬移。
        data.ctrl[:] = interpolate(t, times, poses)
        mujoco.mj_step(model, data)

    if args.headless:
        min_height = float(data.qpos[2])
        for _ in range(math.ceil((times[-1] + 1.0) / model.opt.timestep)):
            step()
            min_height = min(min_height, float(data.qpos[2]))
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise RuntimeError("物理状态出现非有限值。")
        print(json.dumps({"simulated_seconds": data.time,
                          "minimum_base_height_m": min_height,
                          "final_base_height_m": float(data.qpos[2]),
                          "final_head_yaw_rad": float(data.qpos[model.jnt_qposadr[jid]])}, indent=2))
        return

    from mujoco import viewer as mujoco_viewer

    print("空格：暂停/继续；R：从 STAND 重播；关闭窗口结束。", flush=True)
    # Mac 的被动查看器必须通过 mjpython 启动。
    with mujoco_viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        deadline = time.perf_counter()
        while viewer.is_running():
            with viewer.lock():
                if restart.is_set():
                    mujoco.mj_resetDataKeyframe(model, data, stand)
                    mujoco.mj_forward(model, data)
                    restart.clear()
                if not paused.is_set():
                    step()
            viewer.sync()
            deadline += model.opt.timestep
            delay = deadline - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                deadline = time.perf_counter()


if __name__ == "__main__":
    main()
