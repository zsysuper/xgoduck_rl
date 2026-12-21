"""A small, independent forward-walking lesson using the existing XgoDuck task.

Run from the repository root with `uv run python scripts/walk_lesson.py`.
Lesson options are parsed here; remaining options go to mjlab's train/play CLI.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sys


TASK = "Mjlab-Walk-Lesson-XgoDuck"
BASE_TASK = "Mjlab-Velocity-Flat-XgoDuck"
EXPERIMENT = "xgoduck_walk_lesson"


def make_lesson_env(*, play: bool, speed_min: float, speed_max: float,
                    standing_fraction: float, tracking_std: float = 0.22):
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(BASE_TASK, play=play)
    cfg.rewards["track_linear_velocity"].params["std"] = tracking_std
    command = cfg.commands["twist"]
    command.ranges.lin_vel_x = (speed_min, speed_max)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)
    command.independent_command_fraction = 0.0
    command.rel_standing_envs = 0.0 if play else standing_fraction
    command.rel_forward_envs = 0.0
    command.rel_turn_in_place_envs = 0.0
    command.rel_backward_envs = 0.0
    command.rel_heading_envs = 0.0
    command.rel_world_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    if play:
        from mjlab_microduck.tasks.mdp import (
            VelocityCommandCommandOnly, VelocityCommandCommandOnlyCfg,
        )

        class LessonVelocityCommand(VelocityCommandCommandOnly):
            def create_gui(self, name, server, get_env_idx, on_change=None,
                           request_action=None):
                # The upstream joystick requires a positive range on all three
                # axes. This lesson has fixed-zero lateral and yaw commands.
                with server.gui.add_folder("目标速度"):
                    server.gui.add_markdown(
                        f"向前：**{speed_min:.2f}–{speed_max:.2f} m/s**\n\n"
                        "侧移：**0 m/s**　转速：**0 rad/s**"
                    )

        @dataclass(kw_only=True)
        class LessonVelocityCommandCfg(VelocityCommandCommandOnlyCfg):
            def build(self, env):
                return LessonVelocityCommand(self, env)

        cfg.commands["twist"] = LessonVelocityCommandCfg(**vars(command))
    for name, dimension in (("head_pose", 4), ("body_pose", 6)):
        cfg.commands[name].ranges = ((0.0, 0.0),) * dimension
        cfg.commands[name].zero_command_prob = 1.0
        cfg.curriculum.pop(f"{name}_range", None)
    cfg.curriculum.pop("standing_envs", None)
    cfg.scene.num_envs = 1 if play else 512
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Configure, train, or play the XgoDuck forward-walking lesson.",
        add_help=False,
    )
    parser.add_argument("mode", choices=("config", "train", "play"))
    parser.add_argument("--speed-min", type=float, default=0.08)
    parser.add_argument("--speed-max", type=float, default=0.15)
    parser.add_argument("--standing-fraction", type=float, default=0.10)
    parser.add_argument("--tracking-std", type=float, default=0.22)
    parser.add_argument("--experiment-name", default=EXPERIMENT)
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--early-stop-interval", type=int, default=500)
    parser.add_argument("--early-stop-min-iterations", type=int, default=1500)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--early-stop-min-pass-improvement", type=float, default=0.03)
    parser.add_argument("--early-stop-min-error-improvement", type=float, default=0.005)
    parser.add_argument("--early-stop-eval-envs", type=int, default=16)
    parser.add_argument("--early-stop-eval-seconds", type=float, default=20.0)
    parser.add_argument("--early-stop-eval-seeds", type=int, nargs="+", default=[123, 456, 789])
    parser.add_argument("--early-stop-eval-speeds", type=float, nargs="+", default=[0.0, 0.08, 0.12, 0.15])
    parser.add_argument("--early-stop-eval-timeout", type=float, default=900.0)
    args, remaining = parser.parse_known_args()
    if not (math.isfinite(args.speed_min) and math.isfinite(args.speed_max)
            and 0 < args.speed_min <= args.speed_max):
        parser.error("Require 0 < speed-min <= speed-max.")
    if not 0 <= args.standing_fraction < 1:
        parser.error("Require 0 <= standing-fraction < 1.")
    if args.resume_latest and args.mode != "train":
        parser.error("--resume-latest is only valid for train.")
    if not math.isfinite(args.tracking_std) or args.tracking_std <= 0:
        parser.error("Require a finite tracking-std > 0.")
    if args.experiment_name in ("", ".", "..") or Path(args.experiment_name).name != args.experiment_name:
        parser.error("experiment-name must be a single directory name.")
    early_config = None
    if args.early_stop:
        if args.mode == "play":
            parser.error("--early-stop is a training option; use train or config.")
        from mjlab_microduck.early_stopping import EarlyStoppingConfig

        try:
            early_config = EarlyStoppingConfig(
                interval=args.early_stop_interval, min_iterations=args.early_stop_min_iterations,
                patience=args.early_stop_patience, min_pass_improvement=args.early_stop_min_pass_improvement,
                min_error_improvement=args.early_stop_min_error_improvement,
                eval_envs=args.early_stop_eval_envs, eval_seconds=args.early_stop_eval_seconds,
                seeds=tuple(args.early_stop_eval_seeds), speeds=tuple(args.early_stop_eval_speeds),
                tracking_std=args.tracking_std, timeout=args.early_stop_eval_timeout,
            )
        except ValueError as error:
            parser.error(str(error))

    import torch
    import mjlab_microduck.tasks  # Register the project's base tasks first.
    from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
    from mjlab_microduck.tasks import MicroduckOnPolicyRunner

    options = dict(speed_min=args.speed_min, speed_max=args.speed_max,
                   standing_fraction=args.standing_fraction, tracking_std=args.tracking_std)
    log_root = Path("logs/rsl_rl") / args.experiment_name
    train_env = make_lesson_env(play=False, **options)
    play_env = make_lesson_env(play=True, **options)
    agent = replace(load_rl_cfg(BASE_TASK),
                    experiment_name=args.experiment_name, run_name="forward",
                    seed=42, max_iterations=2000, save_interval=100)
    runner_class = MicroduckOnPolicyRunner
    if early_config is not None:
        from mjlab_microduck.early_stopping import make_early_stopping_runner

        runner_class = make_early_stopping_runner(
            MicroduckOnPolicyRunner, early_config, Path(__file__).with_name("evaluate_walk.py")
        )
    register_mjlab_task(task_id=TASK, env_cfg=train_env, play_env_cfg=play_env,
                        rl_cfg=agent, runner_cls=runner_class)
    if args.mode == "config":
        if remaining:
            import mjlab
            import tyro
            from mjlab.scripts.train import TrainConfig

            parsed = tyro.cli(TrainConfig, args=remaining,
                              default=TrainConfig.from_task(TASK), config=mjlab.TYRO_FLAGS)
            train_env, agent = parsed.env, parsed.agent
        print(json.dumps({
            "task": TASK, "python": sys.executable, "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "speed_range_m_s": train_env.commands["twist"].ranges.lin_vel_x,
            "standing_fraction": args.standing_fraction,
            "tracking_std": train_env.rewards["track_linear_velocity"].params["std"],
            "physics_dt_s": train_env.sim.mujoco.timestep,
            "decimation": train_env.decimation,
            "control_frequency_hz": 1 / (train_env.sim.mujoco.timestep * train_env.decimation),
            "episode_length_s": train_env.episode_length_s,
            "action_scale": train_env.actions["joint_pos"].scale,
            "actor_observation_terms": list(train_env.observations["actor"].terms),
            "critic_observation_terms": list(train_env.observations["critic"].terms),
            "num_envs": train_env.scene.num_envs,
            "steps_per_env": agent.num_steps_per_env,
            "max_iterations": agent.max_iterations,
            "save_interval": agent.save_interval,
            "log_root": str(Path("logs/rsl_rl") / agent.experiment_name),
            "early_stopping": {"enabled": True, **early_config.to_dict()} if early_config else {"enabled": False},
            "reward_weights": {name: term.weight for name, term in train_env.rewards.items()
                               if term is not None},
        }, indent=2, ensure_ascii=False))
        return

    if not any(flag in remaining for flag in ("-h", "--help")):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Fix the GPU environment before running.")
        print(f"[LESSON] GPU: {torch.cuda.get_device_name(0)}; "
              f"forward speed: {args.speed_min}–{args.speed_max} m/s; "
              f"tracking std: {args.tracking_std}; experiment: {args.experiment_name}", flush=True)
    sys.argv = [args.mode, TASK, *remaining]
    if args.mode == "train":
        if not any(a == "--gpu-ids" or a.startswith("--gpu-ids=") for a in remaining):
            sys.argv += ["--gpu-ids", "[0]"]
        if args.resume_latest and not any(a in ("-h", "--help") for a in remaining):
            from mjlab_microduck.play_hook import find_latest_checkpoint
            checkpoint = find_latest_checkpoint(log_root)
            sys.argv += ["--agent.resume", "True", "--agent.load-run", checkpoint.parent.name,
                         "--agent.load-checkpoint", checkpoint.name]
            print(f"[LESSON] Resume: {checkpoint}", flush=True)
        from mjlab.scripts.train import main as train_main
        train_main()
    else:
        if not any(a == "--device" or a.startswith("--device=") for a in remaining):
            sys.argv += ["--device", "cuda:0"]
        if not any(a == "--checkpoint-file" or a.startswith("--checkpoint-file=")
                   or a == "--wandb-run-path" or a.startswith("--wandb-run-path=")
                   or a in ("-h", "--help") for a in remaining) and not any(
                       a in ("zero", "random") for a in remaining):
            from mjlab_microduck.play_hook import find_latest_checkpoint
            checkpoint = find_latest_checkpoint(log_root)
            sys.argv += ["--checkpoint-file", str(checkpoint.resolve())]
            print(f"[LESSON] Checkpoint: {checkpoint}", flush=True)
        from mjlab.scripts.play import main as play_main
        play_main()


if __name__ == "__main__":
    main()
