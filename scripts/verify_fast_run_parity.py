"""Capture GPU policy inputs and physical states for independent CPU diagnostics."""

from pathlib import Path
import argparse
import numpy as np

from fast_run import environment, runner_for


def main():
    import torch
    from mjlab_microduck.tasks.xgoduck_fast_run import command
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=.12)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw, env, agent = environment(num_envs=1, speed_min=args.speed, speed_max=args.speed, play=True)
    try:
        runner = runner_for(env, agent, checkpoint=args.checkpoint)
        policy = runner.get_inference_policy(device="cuda:0")
        obs, _ = env.reset()
        term = command(raw)
        physics = []
        original_step = raw.sim.step
        def physical_step():
            if len(physics) < 8:
                physics.append([raw.sim.data.qpos[0].cpu().numpy().copy(),
                                raw.sim.data.qvel[0].cpu().numpy().copy(),
                                raw.sim.data.ctrl[0].cpu().numpy().copy(),
                                term.robot._actuators[0]._mjwarp_model.dof_frictionloss[0].cpu().numpy().copy()])
            original_step()
        raw.sim.step = physical_step
        inputs, actions, positions, velocities, references, torques = [], [], [], [], [], []
        with torch.inference_mode():
            for _ in range(args.steps):
                inputs.append(obs["actor"][0].cpu().numpy().copy())
                positions.append(raw.sim.data.qpos[0].cpu().numpy().copy())
                velocities.append(raw.sim.data.qvel[0].cpu().numpy().copy())
                references.append(term.target[0].cpu().numpy().copy())
                torques.append(term.robot.data.qfrc_actuator[0].cpu().numpy().copy())
                action = policy(obs)
                actions.append(action[0].cpu().numpy().clip(-1, 1))
                obs, _, dones, _ = env.step(action)
                if bool(dones[0]):
                    break
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, observations=inputs, actions=actions, qpos=positions, qvel=velocities,
                 references=references, torques=torques, speed=args.speed, dt=raw.step_dt,
                 physics_qpos=[p[0] for p in physics],physics_qvel=[p[1] for p in physics],
                 physics_ctrl=[p[2] for p in physics],physics_friction=[p[3] for p in physics])
        print(f"Captured {len(inputs)} control steps to {args.output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
