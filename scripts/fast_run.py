"""Train, evaluate and export the independent fast-running reference policy."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))


def environment(*,num_envs,speed_min,speed_max,play=False,robust=False,seed=42,perturb=False,yaw_weight=None,curriculum_iterations=None):
    import mjlab_microduck.tasks
    from mjlab.tasks.registry import load_env_cfg,load_rl_cfg
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab_microduck.tasks.xgoduck_fast_run import TASK
    from mjlab.utils.torch import configure_torch_backends
    configure_torch_backends()
    cfg=load_env_cfg(TASK,play=play)
    cfg.scene.num_envs=num_envs
    cfg.seed=seed
    cfg.commands["fast_run"].speed_min=speed_min
    cfg.commands["fast_run"].speed_max=speed_max
    if curriculum_iterations is not None:
        cfg.commands["fast_run"].curriculum_steps=curriculum_iterations*24
    if play:
        cfg.commands["fast_run"].curriculum_steps=0
        cfg.episode_length_s=40.
        if perturb:
            cfg.events["reset_base"].params["pose_range"].update(
                {"roll":(-.015,.015),"pitch":(-.015,.015),"yaw":(-.025,.025)})
            cfg.events["reset_base"].params["velocity_range"]={
                "x":(-.015,.015),"y":(-.015,.015),"roll":(-.04,.04),"pitch":(-.04,.04)}
            cfg.events["reset_robot_joints"].params["position_range"]=(-.008,.008)
        # Failed trials remain failed even when the engine resets their slots.
        cfg.auto_reset=True
    elif robust:
        from mjlab_microduck.tasks import _xgoduck_velocity_cfg
        from mjlab_microduck.tasks.xgoduck_fast_run import make_fast_run_cfg
        original=cfg
        cfg=make_fast_run_cfg(_xgoduck_velocity_cfg(),robust=True)
        cfg.scene.num_envs=num_envs
        cfg.seed=seed
        cfg.commands=original.commands
        cfg.commands["fast_run"].curriculum_steps=0
    if yaw_weight is not None:
        cfg.rewards["yaw"].weight=-yaw_weight
    raw=ManagerBasedRlEnv(cfg=cfg,device="cuda:0")
    agent=load_rl_cfg(TASK)
    return raw,RslRlVecEnvWrapper(raw,clip_actions=agent.clip_actions),agent


def runner_for(env,agent,*,checkpoint=None,log_dir=None):
    from mjlab_microduck.tasks import MicroduckOnPolicyRunner
    runner=MicroduckOnPolicyRunner(env,asdict(agent),log_dir=log_dir,device="cuda:0")
    if checkpoint is not None:
        runner.load(str(checkpoint),map_location="cuda:0")
    return runner


def warm_start_heading(runner,checkpoint):
    """Transfer the old gait into the explicit 67/79-input heading architecture."""
    import torch
    saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
    for name,model,old_size,new_size in (("actor",runner.alg.actor,65,67),
                                         ("critic",runner.alg.critic,77,79)):
        old=saved[f"{name}_state_dict"]
        current=model.state_dict()
        if old["mlp.0.weight"].shape[1]!=old_size:
            raise ValueError(f"--warm-start requires the old {old_size}-input {name}")
        # Actor appends two features; critic inserts them before privileged features.
        indexes=torch.arange(old_size)
        if name=="critic":
            indexes[65:]+=2
        for key,value in old.items():
            target=current[key]
            if key=="mlp.0.weight":
                target.zero_()
                target[:,indexes]=value.to(target.device)
            elif key in {"obs_normalizer._mean","obs_normalizer._var","obs_normalizer._std"}:
                target.fill_(0. if key.endswith("_mean") else 1.)
                target[:,indexes]=value.to(target.device)
            elif target.shape==value.shape:
                target.copy_(value)
            else:
                raise ValueError(f"Unsupported weight transfer: {name}.{key}")
        model.load_state_dict(current)
        assert model.state_dict()["mlp.0.weight"].shape[1]==new_size
    runner.current_learning_iteration=0
    report={"source_checkpoint":str(checkpoint),
            "source_checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "actor_inputs":[65,67],"critic_inputs":[77,79],
            "new_heading_weights":"zero","optimizer":"fresh",
            "normalization_count":"retained","iteration":"restart at zero"}
    print("[WARM_START] "+json.dumps(report),flush=True)
    return report


def evaluate(checkpoint,*,speed,seconds,num_envs,seed):
    import torch
    from mjlab_microduck.tasks.xgoduck_fast_run import command
    raw,env,agent=environment(num_envs=num_envs,speed_min=speed,speed_max=speed,play=True,seed=seed,perturb=True)
    try:
        runner=runner_for(env,agent,checkpoint=checkpoint)
        policy=runner.get_inference_policy(device="cuda:0")
        obs,_=env.reset()
        alive=torch.ones(num_envs,dtype=torch.bool,device="cuda:0")
        duration=torch.zeros(num_envs,device="cuda:0")
        values=torch.zeros(num_envs,5,device="cuda:0")
        samples=torch.zeros(num_envs,device="cuda:0")
        swings=torch.zeros(num_envs,2,device="cuda:0")
        alternations=torch.zeros(num_envs,device="cuda:0")
        last_foot=torch.full((num_envs,),-1,device="cuda:0",dtype=torch.long)
        air=torch.zeros(num_envs,device="cuda:0")
        air_duration=torch.zeros(num_envs,2,device="cuda:0")
        heading_max=torch.zeros(num_envs,device="cuda:0")
        term=command(raw)
        start_position=term.robot.data.root_link_pos_w.clone()
        steps=round(seconds/raw.step_dt)
        with torch.inference_mode():
            for step in range(steps):
                before=alive.clone()
                obs,_,dones,_=env.step(policy(obs))
                alive &= ~dones.bool()
                duration += before*raw.step_dt
                robot=term.robot.data
                tilt=torch.acos((-robot.projected_gravity_b[:,2]).clamp(-1,1))*180/torch.pi
                velocity=term.velocity_in_start_frame
                heading_max=torch.maximum(heading_max,
                    torch.where(alive,term.heading_error.abs(),0.))
                if step*raw.step_dt>=2.:
                    v=torch.stack((velocity[:,0],(velocity[:,0]-speed).abs(),velocity[:,1].abs(),
                                   robot.root_link_ang_vel_b[:,2].abs(),tilt),dim=1)
                    values += torch.where(alive[:,None],v,0.)
                    samples += alive
                contacts=raw.scene["feet_ground_contact"].data.found>0
                landed=contacts&(air_duration>=.04)
                swings += landed&alive[:,None]
                single=landed.sum(1)==1
                foot=landed.long().argmax(1)
                alternations += single&(last_foot>=0)&(last_foot!=foot)&alive
                last_foot=torch.where(single&alive,foot,last_foot)
                air += (~contacts.any(1)&alive)*raw.step_dt
                air_duration=torch.where(contacts,0.,air_duration+raw.step_dt)
                if not alive.any():
                    break
        means=values/samples.clamp_min(1)[:,None]
        passed=alive&(means[:,1]<=.05)&(means[:,2]<=.05)&(means[:,3]<=.15)&(swings>=4).all(1)&(alternations>=6)
        displacement=term.robot.data.root_link_pos_w-start_position
        along=displacement[:,0]*torch.cos(term.start_heading)+displacement[:,1]*torch.sin(term.start_heading)
        across=-displacement[:,0]*torch.sin(term.start_heading)+displacement[:,1]*torch.cos(term.start_heading)
        return {"speed_m_s":speed,"seed":seed,"seconds":seconds,"num_envs":num_envs,
                "observation_protocol_version":2,"speed_frame":"episode_start_heading",
                "pass_rate":float(passed.float().mean()),"survival_rate":float(alive.float().mean()),
                "mean_speed_m_s":float(means[:,0].mean()),"speed_mae_m_s":float(means[:,1].mean()),
                "yaw_rate_mae_rad_s":float(means[:,3].mean()),
                "mean_tilt_degrees":float(means[:,4].mean()),"mean_flight_seconds":float(air.mean()),
                "mean_max_heading_error_degrees":float(heading_max.mean()*180/torch.pi),
                "trials":[{"passed":bool(p),"survived":bool(a),"duration_s":float(t),
                           "mean_speed_m_s":float(m[0]),"speed_mae_m_s":float(m[1]),
                           "lateral_mae_m_s":float(m[2]),"yaw_rate_mae_rad_s":float(m[3]),
                           "max_heading_error_degrees":float(h*180/torch.pi),
                           "displacement_along_start_m":float(dx) if bool(a) else None,
                           "displacement_across_start_m":float(dy) if bool(a) else None,
                           "swings":s.tolist(),"alternations":float(n),"flight_s":float(f)}
                          for p,a,t,m,s,n,f,h,dx,dy in zip(passed,alive,duration,means,swings,
                                                alternations,air,heading_max,along,across)]}
    finally:
        env.close()


def export(checkpoint,output):
    import torch
    import numpy as np
    import mujoco
    import shutil
    import onnx
    import onnxruntime as ort
    from mjlab_microduck.fast_run_reference import FastRunReference,RESIDUAL_SCALE,OBSERVATION_SIZE,OBSERVATION_PROTOCOL_VERSION
    raw,env,agent=environment(num_envs=1,speed_min=.2,speed_max=.2,play=True)
    try:
        runner=runner_for(env,agent,checkpoint=checkpoint)
        env.reset()
        policy=runner.alg.get_policy().as_onnx(verbose=False)
        policy=policy.to("cpu").eval()
        reference=FastRunReference.load()
        class AbsoluteTargets(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.policy=policy
                self.register_buffer("home",torch.tensor(reference.home,dtype=torch.float32))
                self.register_buffer("limits",torch.tensor(reference.limits,dtype=torch.float32))
            def forward(self,observations):
                residual=self.policy(observations).clamp(-1.,1.)
                target=observations[:,48:62]+self.home+RESIDUAL_SCALE*residual.clamp(-1.,1.)
                return target.clamp(self.limits[:,0],self.limits[:,1]),residual
        model=AbsoluteTargets().eval()
        output.parent.mkdir(parents=True,exist_ok=True)
        from mjlab_microduck.tasks.xgoduck_fast_run import command
        term=command(raw)
        assert tuple(raw.action_manager.get_term("joint_pos").target_names)==reference.names
        mujoco.mj_saveModel(raw.sim.mj_model,str(output.parent/"scene.mjb"))
        np.savez(output.parent/"initial_state.npz",qpos=raw.sim.data.qpos[0].cpu().numpy(),
                 qvel=raw.sim.data.qvel[0].cpu().numpy())
        shutil.copy2(ROOT/"motions/xgoduck_fast_run_reference.npz",output.parent/"reference.npz")
        shutil.copy2(ROOT/"src/mjlab_microduck/robot/xgoduck/params/1910_m6.json",output.parent/"bam.json")
        sample=torch.zeros(1,OBSERVATION_SIZE)
        torch.onnx.export(model,(sample,),str(output),input_names=["observations"],
                          output_names=["joint_targets","last_action"],opset_version=18,dynamo=False)
        graph=onnx.load(str(output))
        metadata={"task":"Mjlab-FastRun-XgoDuck","joint_names":json.dumps(reference.names),
                  "period":str(reference.period),"control_dt":"0.02","residual_scale":str(RESIDUAL_SCALE),
                  "output":"absolute encoder joint targets rad; clipped policy action for next observation",
                  "observation_size":str(OBSERVATION_SIZE),
                  "observation_protocol_version":str(OBSERVATION_PROTOCOL_VERSION),
                  "heading_features":"65:67 = sin(start_heading-current_heading), cos(start_heading-current_heading)",
                  "speed_frame":"episode_start_heading","heading_reset":"once after episode reset, before first action",
                  "physics_dt":"0.005","delay_steps":"1","vin":"7.7","kp_fw":"5.0",
                  "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  "reference_sha256":hashlib.sha256((ROOT/"motions/xgoduck_fast_run_reference.npz").read_bytes()).hexdigest()}
        for key,value in metadata.items():
            entry=graph.metadata_props.add();entry.key=key;entry.value=value
        onnx.checker.check_model(graph)
        onnx.save(graph,str(output))
        session=ort.InferenceSession(str(output),providers=["CPUExecutionProvider"])
        rng=np.random.default_rng(42)
        maximum=0.
        for _ in range(100):
            observations=rng.normal(0,.2,(1,OBSERVATION_SIZE)).astype(np.float32)
            with torch.no_grad(): expected=[value.numpy() for value in model(torch.from_numpy(observations))]
            actual=session.run(None,{"observations":observations})
            maximum=max(maximum,*(float(np.max(np.abs(a-b))) for a,b in zip(expected,actual)))
        assert maximum<1e-5,maximum
        report={"onnx":str(output),"onnx_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
                "torch_onnx_max_error_rad":maximum,"samples":100,**metadata}
        output.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report))
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("config","train","evaluate","export"))
    parser.add_argument("--num-envs",type=int,default=2048)
    parser.add_argument("--iterations",type=int,default=4000)
    parser.add_argument("--speed-min",type=float,default=.12)
    parser.add_argument("--speed-max",type=float,default=.50)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--warm-start",type=Path,help="Explicitly transfer a 65/77-input gait into the heading model")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--seconds",type=float,default=30.)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--robust",action="store_true")
    parser.add_argument("--yaw-weight",type=float,default=4.)
    parser.add_argument("--curriculum-iterations",type=int,default=1500)
    args=parser.parse_args()
    if args.warm_start is not None and (args.mode!="train" or args.checkpoint is not None):
        parser.error("--warm-start is train-only and cannot be combined with --checkpoint")
    if not (args.num_envs>0 and args.iterations>0 and 0<=args.speed_min<=args.speed_max<=.5 and args.seconds>2
            and args.curriculum_iterations>=0 and (args.yaw_weight is None or args.yaw_weight>=0)):
        parser.error("Require valid environment count, iterations, speeds in [0,.5], and seconds>2")
    if args.mode in ("evaluate","export") and args.checkpoint is None:
        parser.error("A fixed --checkpoint is required")
    if args.mode=="export":
        export(args.checkpoint,args.output or ROOT/"artifacts/xgoduck_fast_run/policy.onnx")
        return
    if args.mode=="evaluate":
        results=[evaluate(args.checkpoint,speed=speed,seconds=args.seconds,num_envs=args.num_envs,seed=args.seed)
                 for speed in sorted(set((args.speed_min,args.speed_max)))]
        report={"checkpoint":str(args.checkpoint),"cases":results,"passed":all(r["pass_rate"]>=.9 for r in results)}
        output=args.output or args.checkpoint.with_suffix(".eval.json")
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({"passed":report["passed"],"cases":[{k:v for k,v in r.items() if k!="trials"} for r in results]}))
        return
    import torch
    raw,env,agent=environment(num_envs=args.num_envs,speed_min=args.speed_min,speed_max=args.speed_max,
                              robust=args.robust,seed=args.seed,yaw_weight=args.yaw_weight,
                              curriculum_iterations=args.curriculum_iterations)
    try:
        obs,_=env.reset()
        if args.mode=="config":
            from mjlab_microduck.tasks.xgoduck_fast_run import command
            from mjlab_microduck.fast_run_reference import FastRunReference
            term=command(raw)
            assert obs["actor"].shape==(args.num_envs,67)
            assert obs["critic"].shape==(args.num_envs,79)
            torch.testing.assert_close(obs["actor"][:,65],torch.zeros(args.num_envs,device="cuda:0"),atol=1e-5,rtol=0)
            torch.testing.assert_close(obs["actor"][:,66],torch.ones(args.num_envs,device="cuda:0"),atol=1e-5,rtol=0)
            for _ in range(100):
                obs,rewards,dones,_=env.step(torch.zeros(args.num_envs,14,device="cuda:0"))
                assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rewards).all()
            reference=FastRunReference.load()
            phase=float(term.phase[0]); speed=float(term.speed[0])
            ramp=min(1.,float(raw.episode_length_buf[0])*raw.step_dt/term.cfg.startup_seconds)
            expected=reference.home+ramp*(reference.sample(phase,speed)[0]-reference.home)
            assert max(abs(expected-term.target[0].cpu().numpy()))<1e-5
            print(json.dumps({"actor_shape":list(obs["actor"].shape),"critic_shape":list(obs["critic"].shape),
                              "action_shape":[args.num_envs,14],"finite_steps":100,
                              "gpu":torch.cuda.get_device_name(0),"dt":raw.step_dt}))
            return
        agent=replace(agent,max_iterations=args.iterations,seed=args.seed)
        run=ROOT/"logs/rsl_rl/xgoduck_fast_run"/(datetime.now().strftime("%Y%m%d_%H%M%S")+"_heading")
        run.mkdir(parents=True,exist_ok=False)
        runner=runner_for(env,agent,checkpoint=args.checkpoint,log_dir=str(run))
        if args.warm_start is not None:
            transfer=warm_start_heading(runner,args.warm_start)
            (run/"warm_start.json").write_text(json.dumps(transfer,indent=2)+"\n")
        from mjlab.utils.os import dump_yaml
        dump_yaml(run/"params/env.yaml",raw.cfg)
        dump_yaml(run/"params/agent.yaml",agent)
        (run/"training_request.json").write_text(json.dumps({**vars(args),
            "checkpoint":str(args.checkpoint) if args.checkpoint else None,
            "warm_start":str(args.warm_start) if args.warm_start else None,
            "output":str(args.output) if args.output else None,
            "reference_sha256":hashlib.sha256((ROOT/"motions/xgoduck_fast_run_reference.npz").read_bytes()).hexdigest(),
            "num_steps_per_env":agent.num_steps_per_env,
            "observation_protocol_version":2,"actor_size":67,"critic_size":79,
            "yaw_weight":-raw.cfg.rewards["yaw"].weight,
            "heading_weight":raw.cfg.rewards["heading"].weight,
            "speed_frame":"episode_start_heading"},indent=2)+"\n")
        print(f"[TRAIN] gpu={torch.cuda.get_device_name(0)} run={run} iterations={args.iterations}",flush=True)
        runner.learn(num_learning_iterations=args.iterations,init_at_random_ep_len=False)
        runner.save(str(run/f"model_{runner.current_learning_iteration}.pt"))
        print(f"[COMPLETE] {run}",flush=True)
    finally:
        env.close()


if __name__=="__main__":
    main()
