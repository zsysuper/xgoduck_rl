"""Evaluate forward walking without stitching together episodes after falls.

Suggested lesson criteria are reported for each command and random seed.
Exit 0: every case reaches 90% passing trials; exit 2: evaluation completed
but the policy did not meet the criteria. Runtime errors propagate separately.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from walk_lesson import BASE_TASK, make_lesson_env


def evaluate_case(checkpoint: Path, *, speed: float, seed: int, num_envs: int,
                  seconds: float, tracking_std: float) -> dict:
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg
    from mjlab_microduck.tasks import MicroduckOnPolicyRunner

    cfg = make_lesson_env(play=True, speed_min=speed, speed_max=speed,
                          standing_fraction=0.0, tracking_std=tracking_std)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    dt = cfg.sim.mujoco.timestep * cfg.decimation
    steps = round(seconds / dt)
    # The evaluation window ends before the environment's normal time limit.
    # Any reset within this window is a failed uninterrupted trial.
    cfg.episode_length_s = (steps + 1) * dt
    warmup = round(2.0 / dt)
    agent = load_rl_cfg(BASE_TASK)
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    try:
        runner = MicroduckOnPolicyRunner(env, asdict(agent), device="cuda:0")
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True,
                    map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
        obs, _ = env.reset()
        feet = raw.scene["feet_ground_contact"]
        if feet.data.last_air_time is None or feet.data.last_air_time.shape != (num_envs, 2):
            raise RuntimeError("Expected air-time tracking for the two foot contact sensors.")

        alive = torch.ones(num_envs, dtype=torch.bool, device="cuda:0")
        durations = torch.zeros(num_envs, device="cuda:0")
        sums = torch.zeros((num_envs, 4), device="cuda:0")
        samples = torch.zeros(num_envs, device="cuda:0")
        foot_steps = torch.zeros((num_envs, 2), dtype=torch.long, device="cuda:0")
        alternations = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")
        previous_foot = torch.full((num_envs,), -1, dtype=torch.long, device="cuda:0")
        with torch.inference_mode():
            for step in range(steps):
                # Read state before step(), which automatically resets done envs.
                robot = raw.scene["robot"]
                velocity = robot.data.root_link_lin_vel_b
                yaw_rate = robot.data.root_link_ang_vel_b[:, 2]
                if step >= warmup:
                    values = torch.stack((velocity[:, 0],
                                          (velocity[:, 0] - speed).abs(),
                                          velocity[:, 1].abs(), yaw_rate.abs()), dim=1)
                    sums += torch.where(alive[:, None], values, 0.0)
                    samples += alive
                durations += alive * dt
                obs, _, dones, _ = env.step(policy(obs))
                alive &= ~dones.bool()
                contact = feet.compute_first_contact(dt)
                landing = contact & (feet.data.last_air_time >= 0.08) & alive[:, None]
                foot_steps += landing
                single_landing = landing.sum(dim=1) == 1
                foot = landing.long().argmax(dim=1)
                alternations += single_landing & (previous_foot >= 0) & (foot != previous_foot)
                previous_foot = torch.where(single_landing, foot, previous_foot)
                if not alive.any().item():
                    break

        means = sums / samples.clamp_min(1)[:, None]
        speed_limit = 0.02 if speed == 0 else 0.03
        motion_ok = ((means[:, 1] <= speed_limit) &
                     (means[:, 2] <= speed_limit) & (means[:, 3] <= 0.2))
        gait_ok = torch.ones_like(alive) if speed == 0 else (
            (foot_steps >= 3).all(dim=1) & (alternations >= 4)
        )
        passed = alive & (samples > 0) & motion_ok & gait_ok
        total_samples = samples.sum().item()
        summary_means = (sums.sum(dim=0) / max(total_samples, 1)).tolist()
        if not total_samples:
            summary_means = [None] * 4
        rows = []
        for index, (duration, average, count, feet_count, switches, survived, ok) in enumerate(zip(
                durations.tolist(), means.tolist(), samples.tolist(), foot_steps.tolist(),
                alternations.tolist(), alive.tolist(), passed.tolist())):
            rows.append({
                "environment": index, "completed_without_reset": survived,
                "first_trial_seconds": duration,
                "mean_forward_speed_m_s": average[0] if count else None,
                "forward_speed_mae_m_s": average[1] if count else None,
                "lateral_speed_mae_m_s": average[2] if count else None,
                "mean_absolute_yaw_rate_rad_s": average[3] if count else None,
                "completed_swings_per_foot": feet_count,
                "alternations": switches, "passed": ok,
            })
        return {
            "seed": seed, "target_speed_m_s": speed, "num_trials": num_envs,
            "trial_seconds": steps * dt, "warmup_seconds": warmup * dt,
            "sampled_environments": int((samples > 0).sum().item()),
            "survival_rate": alive.float().mean().item(),
            "mean_forward_speed_m_s": summary_means[0],
            "forward_speed_mae_m_s": summary_means[1],
            "lateral_speed_mae_m_s": summary_means[2],
            "mean_absolute_yaw_rate_rad_s": summary_means[3],
            "mean_swings_per_foot": foot_steps.float().mean(dim=0).tolist(),
            "mean_alternations": alternations.float().mean().item(),
            "passing_trials": int(passed.sum().item()),
            "pass_rate": passed.float().mean().item(),
            "meets_suggested_criteria": bool(passed.float().mean().item() >= 0.9),
            "trials": rows,
        }
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-name", default="xgoduck_walk_full")
    parser.add_argument("--checkpoint-file", type=Path)
    parser.add_argument("--tracking-std", type=float, default=0.06)
    parser.add_argument("--seeds", type=int, nargs="+", default=[123])
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.0, 0.08, 0.12, 0.15])
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.num_envs <= 0 or not math.isfinite(args.seconds) or args.seconds <= 2.0:
        parser.error("Require num-envs > 0 and seconds > 2 (the warmup is 2 seconds).")
    if not math.isfinite(args.tracking_std) or args.tracking_std <= 0:
        parser.error("Require a finite tracking-std > 0.")
    if any(not math.isfinite(speed) or speed < 0 for speed in args.speeds):
        parser.error("Require finite nonnegative speeds.")
    if args.experiment_name in ("", ".", "..") or Path(args.experiment_name).name != args.experiment_name:
        parser.error("experiment-name must be a single directory name.")

    import torch
    from mjlab_microduck.play_hook import find_latest_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Evaluation requires a GPU.")
    checkpoint = args.checkpoint_file or find_latest_checkpoint(
        Path("logs/rsl_rl") / args.experiment_name
    )
    checkpoint = checkpoint.resolve(strict=True)
    print(f"[EVAL] GPU: {torch.cuda.get_device_name(0)}; checkpoint: {checkpoint}", flush=True)
    cases = []
    # Resolve the checkpoint once, so multiple seeds test the same policy even
    # when training writes new checkpoints concurrently.
    for seed in args.seeds:
        for speed in args.speeds:
            case = evaluate_case(checkpoint, speed=speed, seed=seed,
                                 num_envs=args.num_envs, seconds=args.seconds,
                                 tracking_std=args.tracking_std)
            cases.append(case)
            print("EVAL_CASE " + json.dumps({k: v for k, v in case.items() if k != "trials"},
                                          allow_nan=False), flush=True)
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "device": "cuda:0", "tracking_std": args.tracking_std,
        "criteria": {"minimum_pass_rate": 0.9, "walking_speed_mae_m_s": 0.03,
                     "standing_speed_mae_m_s": 0.02, "yaw_rate_mae_rad_s": 0.2,
                     "minimum_swings_per_foot": 3, "minimum_alternations": 4,
                     "minimum_swing_seconds": 0.08},
        "passed": all(case["meets_suggested_criteria"] for case in cases),
        "cases": cases,
    }
    seed_label = "_".join(str(seed) for seed in args.seeds)
    output = args.output or checkpoint.with_name(f"{checkpoint.stem}_eval_seeds_{seed_label}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"[EVAL] {'PASS' if report['passed'] else 'FAIL'}; report: {output}", flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
