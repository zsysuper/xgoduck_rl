"""Fast reference gait plus PPO residuals under the real BAM actuator model."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import math

import torch

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers import CommandTerm, CommandTermCfg, EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.envs import mdp
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.rl import RslRlPpoAlgorithmCfg

from mjlab_microduck.fast_run_reference import FastRunReference, RESIDUAL_SCALE


TASK = "Mjlab-FastRun-XgoDuck"
EXPERIMENT = "xgoduck_fast_run"


@requires_model_fields("dof_frictionloss","dof_damping")
def bam_model_fields(env,env_ids):
    """Declare per-world storage; BAM itself writes both fields at every step."""
    del env,env_ids


@dataclass(kw_only=True)
class FastRunCommandCfg(CommandTermCfg):
    speed_min: float = .12
    speed_max: float = .50
    curriculum_steps: int = 1500*24
    startup_seconds: float = .6

    def build(self, env):
        return FastRunCommand(self, env)


class FastRunCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg,env)
        reference = FastRunReference.load()
        self.robot = env.scene["robot"]
        ids, names = self.robot.find_joints(reference.names,preserve_order=True)
        if tuple(names) != reference.names:
            raise ValueError("Fast-run joint order must match the reference exactly")
        self.joint_ids = torch.tensor(ids,device=self.device)
        self.passive_ids = torch.tensor([self.robot.joint_names.index("passive_"+name+"_backlash")
                                        for name in names],device=self.device)
        sites, _ = self.robot.find_sites(("left_foot","right_foot"),preserve_order=True)
        self.site_ids = sites
        self.home = torch.tensor(reference.home,dtype=torch.float32,device=self.device)
        self.limits = torch.tensor(reference.limits,dtype=torch.float32,device=self.device)
        self.positions = torch.tensor(reference.positions,dtype=torch.float32,device=self.device)
        self.feet = torch.tensor(reference.feet,dtype=torch.float32,device=self.device)
        self.contact_bank = torch.tensor(reference.contacts,dtype=torch.float32,device=self.device)
        self.speeds = torch.tensor(reference.speeds,dtype=torch.float32,device=self.device)
        self.period,self.root_height = reference.period,reference.root_height
        self.phase = torch.zeros(self.num_envs,device=self.device)
        self.speed = torch.full_like(self.phase,cfg.speed_min)
        self.target_speed = self.speed.clone()
        self.target = self.home.repeat(self.num_envs,1)
        self.target_feet = self.feet[0,0].repeat(self.num_envs,1,1)
        self.target_contact = torch.ones(self.num_envs,2,device=self.device)
        self.start_heading = torch.zeros_like(self.phase)
        self._heading_reset_pending = torch.ones(self.num_envs,dtype=torch.bool,device=self.device)
        self.metrics = {"speed_error":torch.zeros_like(self.phase),
                        "heading_error":torch.zeros_like(self.phase)}

    @property
    def command(self):
        return self.target-self.home

    def _update_metrics(self):
        self.metrics["speed_error"][:] = (self.velocity_in_start_frame[:,0]-self.target_speed).abs()
        self.metrics["heading_error"][:] = self.heading_error.abs()

    @property
    def heading(self):
        w,x,y,z = self.robot.data.root_link_quat_w.unbind(dim=1)
        return torch.atan2(2*(w*z+x*y),1-2*(y.square()+z.square()))

    @property
    def heading_error(self):
        error = self.start_heading-self.heading
        return torch.atan2(torch.sin(error),torch.cos(error))

    @property
    def velocity_in_start_frame(self):
        velocity = self.robot.data.root_link_lin_vel_w
        c,s = torch.cos(self.start_heading),torch.sin(self.start_heading)
        return torch.stack((c*velocity[:,0]+s*velocity[:,1],
                            -s*velocity[:,0]+c*velocity[:,1],velocity[:,2]),dim=1)

    def reset(self,env_ids):
        # reset events run before sim.forward(); capture the heading after forward.
        self._heading_reset_pending[env_ids] = True
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        progress = 1. if self.cfg.curriculum_steps <= 0 else min(1.,self._env.common_step_counter/self.cfg.curriculum_steps)
        maximum = self.cfg.speed_min + (self.cfg.speed_max-self.cfg.speed_min)*progress
        self.speed[env_ids] = torch.empty(len(env_ids),device=self.device).uniform_(self.cfg.speed_min,maximum)

    def _update_command(self):
        pending = self._heading_reset_pending
        self.start_heading[pending] = self.heading[pending]
        self._heading_reset_pending[:] = False
        elapsed = self._env.episode_length_buf*self._env.step_dt
        self.phase[:] = torch.remainder(elapsed/self.period,1.)
        ramp = torch.clamp(elapsed/self.cfg.startup_seconds,0.,1.)
        self.target_speed[:] = self.speed*ramp
        upper = torch.searchsorted(self.speeds,self.speed.contiguous(),right=True).clamp(1,len(self.speeds)-1)
        lower = upper-1
        mix = (self.speed-self.speeds[lower])/(self.speeds[upper]-self.speeds[lower])
        location = self.phase*self.positions.shape[1]
        first = location.long()%self.positions.shape[1]
        second = (first+1)%self.positions.shape[1]
        fraction = location-first
        def sample(values):
            shape = (-1,)+(1,)*(values.ndim-2)
            blend = fraction.reshape(shape)
            speed_blend = mix.reshape(shape)
            a = (1-blend)*values[lower,first]+blend*values[lower,second]
            b = (1-blend)*values[upper,first]+blend*values[upper,second]
            return (1-speed_blend)*a+speed_blend*b
        self.target[:] = self.home+ramp[:,None]*(sample(self.positions)-self.home)
        self.target_feet[:] = sample(self.feet)
        self.target_contact[:] = torch.where(ramp[:,None]<.9,1.,sample(self.contact_bank))

    def create_gui(self,name,server,get_env_idx,on_change=None,request_action=None):
        with server.gui.add_folder("快速跑步"):
            server.gui.add_markdown(f"参考周期 **{self.period:.2f}s**；速度 **{self.cfg.speed_min:.2f}–{self.cfg.speed_max:.2f} m/s**")


def command(env):
    return env.command_manager.get_term("fast_run")


class FastRunAction(JointPositionAction):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.mapping = None

    def apply_actions(self):
        reference = command(self._env)
        if self.mapping is None:
            canonical = [self._entity.joint_names[int(i)] for i in reference.joint_ids]
            self.mapping = [canonical.index(name) for name in self.target_names]
        target = reference.target[:,self.mapping] + self._processed_actions.clamp(-RESIDUAL_SCALE,RESIDUAL_SCALE)
        limits = reference.limits[self.mapping]
        target = target.clamp(limits[:,0],limits[:,1])
        target -= self._entity.data.encoder_bias[:,self.target_ids]
        self._entity.set_joint_position_target(target,joint_ids=self.target_ids)


@dataclass(kw_only=True)
class FastRunActionCfg(JointPositionActionCfg):
    def build(self,env):
        return FastRunAction(self,env)


def encoder_state(term,biased=False):
    robot = term.robot.data
    position = robot.joint_pos[:,term.joint_ids]+robot.joint_pos[:,term.passive_ids]
    if biased:
        position = position+robot.encoder_bias[:,term.joint_ids]
    velocity = robot.joint_vel[:,term.joint_ids]+robot.joint_vel[:,term.passive_ids]
    return position,velocity


def actor_observation(env):
    term = command(env)
    position,velocity = encoder_state(term,biased=True)
    angle = 2*math.pi*term.phase
    return torch.cat((term.robot.data.root_link_ang_vel_b*.25,term.robot.data.projected_gravity_b,
                      position-term.home,velocity*.05,env.action_manager.action,
                      term.target-term.home,torch.sin(angle)[:,None],torch.cos(angle)[:,None],
                      term.target_speed[:,None],torch.sin(term.heading_error)[:,None],
                      torch.cos(term.heading_error)[:,None]),dim=1).clamp(-10,10)


def feet_position_b(term):
    robot = term.robot.data
    positions = robot.site_pos_w[:,term.site_ids]-robot.root_link_pos_w[:,None,:]
    quat = robot.root_link_quat_w[:,None,:].expand(-1,2,-1)
    return quat_apply_inverse(quat,positions)


def critic_observation(env):
    term = command(env)
    robot = term.robot.data
    contact = env.scene["feet_ground_contact"].data.found
    return torch.cat((actor_observation(env),term.velocity_in_start_frame,
                      (robot.root_link_pos_w[:,2]-env.scene.env_origins[:,2])[:,None],
                      feet_position_b(term).flatten(1),(contact>0).float()),dim=1)


def speed_reward(env):
    term = command(env)
    velocity = term.velocity_in_start_frame
    return torch.exp(-((velocity[:,0]-term.target_speed)/.12).square()
                     -(velocity[:,1]/.08).square())


def upright_reward(env):
    return torch.exp(-command(env).robot.data.projected_gravity_b[:,:2].square().sum(1)/.06)


def height_reward(env):
    term = command(env)
    height = term.robot.data.root_link_pos_w[:,2]-env.scene.env_origins[:,2]
    return torch.exp(-((height-term.root_height)/.025).square())


def joint_reference_reward(env):
    term = command(env)
    position,_ = encoder_state(term)
    return torch.exp(-(position-term.target).square().mean(1)/.09)


def foot_reference_reward(env):
    term = command(env)
    error = feet_position_b(term)-term.target_feet
    return torch.exp(-error.square().sum(2).mean(1)/.0012)


def contact_reward(env):
    actual = (env.scene["feet_ground_contact"].data.found>0).float()
    return 1.-(actual-command(env).target_contact).abs().mean(1)


def air_time_reward(env):
    sensor = env.scene["feet_ground_contact"]
    landed = sensor.compute_first_contact(env.step_dt)
    duration = sensor.data.last_air_time
    return ((duration>.08)&(duration<.4)&landed).float().sum(1)


def torque_cost(env):
    term = command(env)
    return term.robot.data.qfrc_actuator[:,term.joint_ids].square().sum(1)


def action_change_cost(env):
    return (env.action_manager.action-env.action_manager.prev_action).square().sum(1)


def yaw_cost(env):
    return command(env).robot.data.root_link_ang_vel_b[:,2].square()


def heading_reward(env):
    return torch.exp(-(command(env).heading_error/.25).square())


def make_fast_run_cfg(base,*,play=False,robust=False):
    cfg = deepcopy(base)
    cfg.commands = {"fast_run":FastRunCommandCfg(resampling_time_range=(10.,10.),
                    curriculum_steps=0 if play else 1500*24)}
    cfg.actions = {"joint_pos":FastRunActionCfg(entity_name="robot",actuator_names=(r"^(?!passive_).*",),
                  scale=RESIDUAL_SCALE,offset=0.,use_default_offset=False)}
    cfg.observations = {"actor":ObservationGroupCfg(terms={"state":ObservationTermCfg(func=actor_observation)}),
                        "critic":ObservationGroupCfg(terms={"state":ObservationTermCfg(func=critic_observation)})}
    cfg.rewards = {
        "speed":RewardTermCfg(func=speed_reward,weight=5.),
        "upright":RewardTermCfg(func=upright_reward,weight=2.),
        "height":RewardTermCfg(func=height_reward,weight=1.),
        "reference_joints":RewardTermCfg(func=joint_reference_reward,weight=1.),
        "reference_feet":RewardTermCfg(func=foot_reference_reward,weight=1.),
        "contact_phase":RewardTermCfg(func=contact_reward,weight=.7),
        "air_time":RewardTermCfg(func=air_time_reward,weight=.5),
        "torque":RewardTermCfg(func=torque_cost,weight=-.001),
        "action_change":RewardTermCfg(func=action_change_cost,weight=-.05),
        "yaw":RewardTermCfg(func=yaw_cost,weight=-4.),
        "heading":RewardTermCfg(func=heading_reward,weight=2.),
        "failure":RewardTermCfg(func=mdp.is_terminated,weight=-5.),
    }
    cfg.terminations = {
        "time_out":TerminationTermCfg(func=mdp.time_out,time_out=True),
        "tilt":TerminationTermCfg(func=mdp.bad_orientation,params={"limit_angle":.9}),
        "height":TerminationTermCfg(func=mdp.root_height_below_minimum,params={"minimum_height":.085}),
        "nan":TerminationTermCfg(func=mdp.nan_detection),
    }
    cfg.curriculum = {}
    if not robust:
        cfg.events = {name:event for name,event in cfg.events.items()
                      if name in {"reset_base","reset_robot_joints","reset_passive_joints","reset_action_history"}}
        for actuator in cfg.scene.entities["robot"].articulation.actuators:
            actuator.delay_min_lag=actuator.delay_max_lag=1
            actuator.vin_range=(7.7,7.7)
            actuator.vin_drop_gain_range=(0.,0.)
    cfg.events["bam_model_fields"] = EventTermCfg(func=bam_model_fields,mode="startup")
    cfg.events["reset_base"].params["pose_range"] = {"x":(0.,0.),"y":(0.,0.),"z":(0.,0.),
                                                               "roll":(0.,0.),"pitch":(0.,0.),"yaw":(0.,0.)}
    cfg.events["reset_base"].params["velocity_range"] = {}
    reset = cfg.events.get("reset_robot_joints")
    if reset is not None:
        reset.params["position_range"]=(0.,0.)
        reset.params["velocity_range"]=(0.,0.)
    cfg.episode_length_s=10.
    cfg.scene.num_envs=1 if play else 2048
    return cfg


def make_fast_run_rl_cfg(base):
    return replace(base,experiment_name=EXPERIMENT,run_name="reference_residual",logger="tensorboard",
                   upload_model=False,num_steps_per_env=24,max_iterations=4000,save_interval=200,
                   clip_actions=1.,
                   actor=replace(base.actor,hidden_dims=(128,128,64),
                         distribution_cfg={"class_name":"GaussianDistribution","init_std":.5,"std_type":"scalar"}),
                   critic=replace(base.critic,hidden_dims=(128,128,64)),
                   algorithm=RslRlPpoAlgorithmCfg(entropy_coef=.005,learning_rate=1e-3,
                                                  num_learning_epochs=4,num_mini_batches=4))
