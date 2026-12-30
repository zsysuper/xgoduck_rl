"""Forward running learned from rewards, without a reference motion."""

from copy import deepcopy

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from mjlab_microduck.robot.xgoduck_constants import XGODUCK_STAND_Z
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import NUM_STEPS_PER_ENV


def forward_speed_curriculum(env, env_ids, command_name: str) -> dict[str, float]:
    """Update both bounds; steps count vectorized control steps, not transitions."""
    del env_ids
    bounds = (0.10, 0.25)
    if env.common_step_counter >= 2500 * NUM_STEPS_PER_ENV:
        bounds = (0.20, 0.50)
    elif env.common_step_counter >= 1000 * NUM_STEPS_PER_ENV:
        bounds = (0.15, 0.35)
    env.command_manager.get_term(command_name).cfg.ranges.lin_vel_x = bounds
    return {"min_speed": bounds[0], "max_speed": bounds[1]}


def alternating_touchdown(
    env,
    sensor_name: str,
    command_name: str,
    min_air_time: float = 0.06,
    max_air_time: float = 0.35,
) -> torch.Tensor:
    """Reward one valid landing after the opposite foot's valid landing."""
    sensor = env.scene[sensor_name]
    first_contact = sensor.compute_first_contact(env.step_dt)
    air_time = sensor.data.last_air_time
    assert air_time is not None
    command = env.command_manager.get_command(command_name)
    active = command[:, 0] > 0.05
    if not hasattr(env, "_run_last_landing"):
        env._run_last_landing = torch.full(
            (env.num_envs,), -1, dtype=torch.long, device=env.device
        )
    previous = env._run_last_landing
    # Rewards run after episode_length_buf is incremented and before resets.
    previous[(env.episode_length_buf <= 1) | ~active] = -1
    valid = first_contact & (air_time >= min_air_time) & (air_time <= max_air_time)
    # Check all landings, not just valid ones: a simultaneous pair never counts.
    single = (first_contact.sum(dim=1) == 1) & valid.any(dim=1) & active
    foot = valid.to(torch.long).argmax(dim=1)
    alternate = single & (previous >= 0) & (foot != previous)
    previous[single] = foot[single]
    env.extras["log"]["Metrics/run_alternating_touchdown"] = alternate.float().mean()
    return alternate.float()


def short_flight(
    env,
    sensor_name: str,
    command_name: str,
    max_flight_time: float = 0.08,
) -> torch.Tensor:
    """A small bonus for short flight while moving forward near the target."""
    robot = env.scene["robot"]
    sensor = env.scene[sensor_name]
    air_time = sensor.data.current_air_time
    assert air_time is not None
    command = env.command_manager.get_command(command_name)[:, 0]
    forward = robot.data.root_link_lin_vel_b[:, 0]
    height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    both_airborne = (air_time > 0).all(dim=1)
    # The most recently lifted foot determines the time with BOTH feet off ground.
    flight_time = air_time.min(dim=1).values
    active = (
        (command >= 0.35)
        & (forward >= 0.7 * command)
        & ((forward - command).abs() <= 0.15)
        & (height >= XGODUCK_STAND_Z - 0.025)
        & (height <= XGODUCK_STAND_Z + 0.035)
        & (robot.data.projected_gravity_b[:, 2] < -0.9)
    )
    reward = both_airborne & (flight_time <= max_flight_time) & active
    env.extras["log"]["Metrics/run_flight_fraction"] = both_airborne.float().mean()
    return reward.float()


def make_xgoduck_run_env_cfg(
    base: ManagerBasedRlEnvCfg, play: bool = False
) -> ManagerBasedRlEnvCfg:
    """Specialize a copy of XgoDuck Walk; preserve its observation/action layout."""
    cfg = deepcopy(base)
    command = cfg.commands["twist"]
    command.independent_command_fraction = 0.0
    command.rel_standing_envs = 0.0 if play else 0.05
    command.rel_forward_envs = 0.0
    command.rel_turn_in_place_envs = 0.0
    command.rel_backward_envs = 0.0
    command.rel_heading_envs = 0.0
    command.rel_world_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.ranges.lin_vel_x = (0.30, 0.50) if play else (0.10, 0.25)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)
    for name in ("head_pose", "body_pose"):
        pose = cfg.commands[name]
        pose.ranges = ((0.0, 0.0),) * len(pose.ranges)
        pose.zero_command_prob = 1.0
        cfg.curriculum.pop(f"{name}_range", None)
    cfg.curriculum.pop("standing_envs", None)

    cfg.rewards["track_linear_velocity"].weight = 4.0
    cfg.rewards["track_angular_velocity"].weight = 3.0
    cfg.rewards["pose"].weight = 0.5
    cfg.rewards["foot_slip"].weight = -0.3
    # Retain a small early swing signal; landing order supplies the main gait cue.
    cfg.rewards["air_time"].weight = 0.5
    cfg.rewards["air_time"].params.update(threshold_min=0.06, threshold_max=0.35)
    cfg.rewards["alternating_touchdown"] = RewardTermCfg(
        func=alternating_touchdown, weight=3.0,
        params={"sensor_name": "feet_ground_contact", "command_name": "twist"},
    )
    cfg.rewards["short_flight"] = RewardTermCfg(
        func=short_flight, weight=0.25,
        params={"sensor_name": "feet_ground_contact", "command_name": "twist"},
    )
    cfg.rewards["action_rate_l2"].weight = -0.05
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.05},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.1},
                {"step": 2500 * NUM_STEPS_PER_ENV, "weight": -0.2},
            ],
        },
    )
    cfg.curriculum["forward_speed"] = CurriculumTermCfg(
        func=forward_speed_curriculum, params={"command_name": "twist"},
    )
    if play:
        cfg.curriculum.clear()
        cfg.events.pop("push_robot", None)
    return cfg
