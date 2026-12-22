"""教程示例：站立时跟踪 ±20° 头部 yaw 命令；需项目 CUDA 环境。"""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from walk_lesson import BASE_TASK, make_lesson_env

TASK = "Mjlab-Head-Turn-Lesson-XgoDuck"


def make_env(play=False):
    cfg = make_lesson_env(play=play, speed_min=0.08, speed_max=0.15,
                          standing_fraction=0.1, tracking_std=0.06)
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (0.0, 0.0)
    twist.rel_standing_envs = 1.0
    head = cfg.commands["head_pose"]
    cap = math.radians(20)
    # 四维依次是 neck_pitch、head_pitch、head_yaw、head_roll。
    head.ranges = ((0.0, 0.0), (0.0, 0.0), (-cap, cap), (0.0, 0.0))
    head.zero_command_prob = 0.2
    head.resampling_time_range = (4.0, 4.0)
    # 头部范围课程已由 make_lesson_env 移除，不会再覆盖本例。
    if play:
        from mjlab_microduck.tasks.mdp import UniformPoseCommandCfg
        # 通用头部命令没有速度摇杆；清除前进课专用的播放文案。
        cfg.commands["twist"] = UniformPoseCommandCfg(
            ranges=((0.0, 0.0),) * 3, resampling_time_range=(4.0, 4.0)
        )
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("mode", choices=("config", "train", "play"))
    args, remaining = parser.parse_known_args()
    import mjlab_microduck.tasks
    from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
    from mjlab_microduck.tasks import MicroduckOnPolicyRunner
    train_cfg, play_cfg = make_env(), make_env(play=True)
    agent = replace(load_rl_cfg(BASE_TASK), experiment_name="xgoduck_head_turn_lesson",
                    run_name="head_turn", max_iterations=2000, save_interval=100, seed=42)
    register_mjlab_task(task_id=TASK, env_cfg=train_cfg, play_env_cfg=play_cfg,
                        rl_cfg=agent, runner_cls=MicroduckOnPolicyRunner)
    if args.mode == "config":
        if remaining:
            parser.error("config 仅打印本示例默认配置；train/play 支持上游参数。")
        print(json.dumps({"task": TASK, "head_ranges_rad": train_cfg.commands["head_pose"].ranges,
                          "twist_x": train_cfg.commands["twist"].ranges.lin_vel_x,
                          "standing_fraction": train_cfg.commands["twist"].rel_standing_envs,
                          "head_zero_probability": train_cfg.commands["head_pose"].zero_command_prob,
                          "num_envs": train_cfg.scene.num_envs,
                          "max_iterations": agent.max_iterations}, indent=2))
        return
    sys.argv = [args.mode, TASK, *remaining]
    if args.mode == "train":
        from mjlab.scripts.train import main as entry
    else:
        from mjlab.scripts.play import main as entry
    entry()


if __name__ == "__main__":
    main()
