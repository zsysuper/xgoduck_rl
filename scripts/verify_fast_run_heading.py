"""Verify heading resets, speed rewards, GPU/NumPy observations and weight transfer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fast_run import environment, runner_for, warm_start_heading
from mjlab_microduck.fast_run_reference import FastRunReference, heading_error
from mjlab_microduck.tasks.xgoduck_fast_run import actor_observation, command, heading_reward, speed_reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=2048)
    args = parser.parse_args()
    raw, env, agent = environment(num_envs=args.num_envs, speed_min=.5, speed_max=.5,
                                   play=True, perturb=True)
    try:
        obs, _ = env.reset()
        term = command(raw)
        initial = term.start_heading.clone()
        torch.testing.assert_close(initial, term.heading, atol=1e-6, rtol=0)
        assert obs["actor"].shape == (args.num_envs, 67)
        assert obs["critic"].shape == (args.num_envs, 79)
        torch.testing.assert_close(obs["actor"][:, 65], torch.zeros_like(initial), atol=1e-6, rtol=0)
        torch.testing.assert_close(obs["actor"][:, 66], torch.ones_like(initial), atol=1e-6, rtol=0)

        # A robot turns +0.4 rad; retaining start heading must make it correct left.
        pose = term.robot.data.root_link_pose_w.clone()
        yaw = initial + .4
        pose[:, 3:] = torch.stack((torch.cos(yaw/2), torch.zeros_like(yaw),
                                  torch.zeros_like(yaw), torch.sin(yaw/2)), dim=1)
        term.robot.write_root_link_pose_to_sim(pose)
        velocity = torch.zeros(args.num_envs, 6, device=raw.device)
        velocity[:, 0] = .5*torch.cos(initial)
        velocity[:, 1] = .5*torch.sin(initial)
        term.robot.write_root_link_velocity_to_sim(velocity)
        raw.sim.forward()
        term.compute(10.1)  # Force the normal 10-second speed-command resample.
        torch.testing.assert_close(term.start_heading, initial)
        torch.testing.assert_close(term.heading_error, torch.full_like(initial, -.4), atol=1e-5, rtol=0)
        torch.testing.assert_close(term.velocity_in_start_frame[:, 0], torch.full_like(initial, .5), atol=1e-5, rtol=0)
        torch.testing.assert_close(term.velocity_in_start_frame[:, 1], torch.zeros_like(initial), atol=1e-5, rtol=0)
        turn_reward = float(heading_reward(raw).mean())
        term.target_speed[:] = .5
        direct_reward = float(speed_reward(raw).mean())
        velocity[:, 0] = .5*torch.cos(yaw)
        velocity[:, 1] = .5*torch.sin(yaw)
        term.robot.write_root_link_velocity_to_sim(velocity)
        raw.sim.forward()
        turning_reward = float(speed_reward(raw).mean())
        assert direct_reward > .99 and turning_reward < .1 and turn_reward < .1
        expected = actor_observation(raw)[0].cpu().numpy()
        reference = FastRunReference.load()
        from mjlab_microduck.tasks.xgoduck_fast_run import encoder_state
        position, encoder_velocity = encoder_state(term, biased=True)
        actual = reference.observation(
            angular_velocity=term.robot.data.root_link_ang_vel_b[0].cpu().numpy(),
            gravity=term.robot.data.projected_gravity_b[0].cpu().numpy(),
            joint_position=position[0].cpu().numpy(), joint_velocity=encoder_velocity[0].cpu().numpy(),
            last_action=raw.action_manager.action[0].cpu().numpy(),
            reference=term.target[0].cpu().numpy(), phase=float(term.phase[0]),
            speed=float(term.target_speed[0]), heading_error=float(term.heading_error[0]))
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
        assert abs(heading_error(-np.pi+.01, np.pi-.01)-.02) < 1e-10
        raw.reset(env_ids=torch.tensor([0], device=raw.device))
        torch.testing.assert_close(term.start_heading[0], term.heading[0], atol=1e-6, rtol=0)
        torch.testing.assert_close(term.start_heading[1:], initial[1:])

        runner = runner_for(env, agent)
        transfer = warm_start_heading(runner, args.checkpoint)
        old = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        observations = torch.randn(16, 67, device=raw.device)*.2
        model = runner.alg.actor
        before = old["actor_state_dict"]
        normalized = (observations[:, :65].cpu()-before["obs_normalizer._mean"])/(before["obs_normalizer._std"]+model.obs_normalizer.eps)
        values = normalized
        for layer in (0, 2, 4, 6):
            values = torch.nn.functional.linear(values, before[f"mlp.{layer}.weight"], before[f"mlp.{layer}.bias"])
            if layer != 6:
                values = torch.nn.functional.elu(values)
        with torch.inference_mode():
            # Compare both networks on CPU to exclude CUDA TF32 accumulation.
            exported = model.as_onnx(verbose=False).to("cpu").eval()
            prediction = exported(observations.cpu())
        torch.testing.assert_close(prediction, values, atol=1e-5, rtol=0)
        report = {"num_envs": args.num_envs, "actor_size": 67, "critic_size": 79,
                  "yaw_weight": raw.cfg.rewards["yaw"].weight,
                  "heading_weight": raw.cfg.rewards["heading"].weight,
                  "reset_captures_heading": True, "speed_resample_retains_heading": True,
                  "partial_reset_keeps_other_headings": True, "wraparound_passed": True,
                  "gpu_numpy_observation_max_error": float(np.max(np.abs(actual-expected))),
                  "straight_speed_reward": direct_reward, "turning_speed_reward": turning_reward,
                  "heading_reward_at_0_4_rad": turn_reward, "warm_start": transfer,
                  "warm_start_actor_max_error": float((prediction-values).abs().max()),
                  "passed": True}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report))
    finally:
        env.close()


if __name__ == "__main__":
    main()
