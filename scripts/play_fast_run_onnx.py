"""Run the exported fast-run policy in CPU MuJoCo with the official BAM model."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/bam")]
from bam.model import load_model
from bam.mujoco import MujocoController
from mjlab_microduck.fast_run_reference import (
    FastRunReference, OBSERVATION_SIZE, OBSERVATION_PROTOCOL_VERSION,
    quaternion_heading, heading_error, velocity_in_heading_frame,
)


def named(model, kind, name):
    """mjlab prefixes entity names when compiling the combined scene."""
    count = {"joint": model.njnt, "body": model.nbody, "geom": model.ngeom,
             "actuator": model.nu}[kind]
    matches = [getattr(model, kind)(i) for i in range(count)
               if getattr(model, kind)(i).name.split("/")[-1] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one {kind} {name}, found {len(matches)}")
    return matches[0]


def rollout(policy, *, speed, seconds, seed, capture=False):
    directory = policy.parent
    reference = FastRunReference.load(directory / "reference.npz")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(policy), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    metadata = session.get_modelmeta().custom_metadata_map
    if (metadata.get("observation_protocol_version") != str(OBSERVATION_PROTOCOL_VERSION)
            or session.get_inputs()[0].shape != [1,OBSERVATION_SIZE]):
        raise ValueError("This runner requires the heading policy: protocol 2, observations [1,67]")
    assert json.loads(metadata["joint_names"]) == list(reference.names)
    assert hashlib.sha256((directory / "reference.npz").read_bytes()).hexdigest() == metadata["reference_sha256"]
    model = mujoco.MjModel.from_binary_path(str(directory / "scene.mjb"))
    data = mujoco.MjData(model)
    initial = np.load(directory / "initial_state.npz")
    data.qpos[:] = initial["qpos"]
    data.qvel[:] = initial["qvel"]
    motors = [named(model, "joint", name) for name in reference.names]
    passive = [named(model, "joint", "passive_" + name + "_backlash") for name in reference.names]
    motor_q = np.array([joint.qposadr[0] for joint in motors])
    motor_v = np.array([joint.dofadr[0] for joint in motors])
    passive_q = np.array([joint.qposadr[0] for joint in passive])
    passive_v = np.array([joint.dofadr[0] for joint in passive])
    root_joint = next(model.joint(i) for i in range(model.njnt)
                      if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
    root = int(model.jnt_bodyid[root_joint.id])
    if seed:
        rng = np.random.default_rng(seed)
        data.qpos[motor_q] += rng.uniform(-.008, .008, len(motors))
        address = int(root_joint.qposadr[0])
        roll, pitch, yaw = rng.uniform(-.015, .015, 3)
        from scipy.spatial.transform import Rotation
        x, y, z, w = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_quat()
        data.qpos[address+3:address+7] = [w, x, y, z]
        velocity_address = int(root_joint.dofadr[0])
        data.qvel[velocity_address:velocity_address+3] += rng.uniform(-.015, .015, 3)
        data.qvel[velocity_address+3:velocity_address+6] += rng.uniform(-.04, .04, 3)
    mujoco.mj_forward(model, data)
    bam = load_model(str(directory / "bam.json"))
    bam.actuator.kp = float(metadata["kp_fw"])
    bam.actuator.vin = float(metadata["vin"])
    bam.actuator.q_target_smooth = np.zeros(14)
    actuator_names = [named(model, "actuator", name).name for name in reference.names]
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    controller = MujocoController(bam, actuator_names, model, data)
    # For a free-base robot, friction efc_id is a DOF ID, not a joint ID.
    # The official controller only uses this list for its friction-force selector.
    controller.joint_indexes = controller.dof_indexes
    # BAM calls mj_setConst while installing armature; MuJoCo restores qpos0 there.
    data.qpos[:] = initial_qpos
    data.qvel[:] = initial_qvel
    mujoco.mj_forward(model, data)
    original_control = bam.actuator.compute_control
    # The servo encoder reads link angle through gear play; back-EMF stays motor-side.
    def encoder_control(target, q, dq, dt):
        return original_control(target, q + data.qpos[passive_q], dq, dt)
    bam.actuator.compute_control = encoder_control
    controller.last_ts = -model.opt.timestep
    # env.reset writes one zero target into BAM and its delay history, then forwards.
    controller.q_target[:] = 0.
    data.qfrc_bias[:] = 0.
    data.qfrc_constraint[:] = 0.
    data.qfrc_actuator[:] = 0.
    data.efc_force[:] = 0.
    controller.update()
    mujoco.mj_forward(model, data)
    controller.last_ts = -model.opt.timestep
    start_heading = quaternion_heading(data.xquat[root])
    start_position = data.xpos[root].copy()
    feet = [named(model, "geom", side + "_foot_collision").id for side in ("left", "right")]
    dt = float(metadata["control_dt"])
    assert abs(model.opt.timestep - float(metadata["physics_dt"])) < 1e-8
    substeps = round(dt / model.opt.timestep)
    delay = deque(maxlen=int(metadata["delay_steps"])+1)
    delay.append(np.zeros(14))
    last_action = np.zeros(14)
    velocity = np.zeros(6)
    swings = np.zeros(2, dtype=int)
    air_duration = np.zeros(2)
    last_foot = -1
    alternations = 0
    flight_seconds = 0.
    maximum_tilt = 0.
    yaw_history = []
    heading_errors = []
    trajectory = []
    states, observations, action_history, references, torques, velocities = [], [], [], [], [], []
    snapshots = []
    failed = None
    physics = []
    for step in range(round(seconds / dt)):
        elapsed = step * dt
        phase = elapsed / reference.period % 1
        ramp = min(1., elapsed / .6)
        target = reference.home + ramp * (reference.sample(phase, speed)[0] - reference.home)
        rotation = data.xmat[root].reshape(3, 3)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, root, velocity, 1)
        observation = reference.observation(angular_velocity=velocity[:3],
                    gravity=rotation.T @ np.array([0., 0., -1.]),
                    joint_position=data.qpos[motor_q] + data.qpos[passive_q],
                    joint_velocity=data.qvel[motor_v] + data.qvel[passive_v],
                    last_action=last_action, reference=target, phase=phase, speed=speed*ramp,
                    heading_error=heading_error(start_heading,quaternion_heading(data.xquat[root])))
        targets, action = session.run(None, {"observations": observation[None]})
        states.append(data.qpos.copy())
        velocities.append(data.qvel.copy())
        torques.append(data.qfrc_actuator.copy())
        observations.append(observation.copy())
        action_history.append(action[0].copy())
        references.append(target.copy())
        last_action = action[0]
        for _ in range(substeps):
            delay.append(targets[0].copy())
            controller.q_target[:] = delay[0]
            controller.update()
            if len(physics) < 8:
                physics.append([data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(),
                                model.dof_frictionloss.copy()])
            mujoco.mj_step(model, data)
        # mjlab refreshes derived IMU/body values once after each decimation loop.
        mujoco.mj_forward(model, data)
        rotation = data.xmat[root].reshape(3, 3)
        tilt = np.arccos(np.clip(rotation[2, 2], -1., 1.))
        maximum_tilt = max(maximum_tilt, float(np.rad2deg(tilt)))
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, root, velocity, 1)
        yaw_history.append(float(velocity[2]))
        heading_errors.append(heading_error(start_heading,quaternion_heading(data.xquat[root])))
        start_velocity = velocity_in_heading_frame(rotation @ velocity[3:],start_heading)
        contacts = np.zeros(2, dtype=bool)
        force = np.zeros(6)
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            for foot, geom in enumerate(feet):
                if geom in (contact.geom1, contact.geom2):
                    mujoco.mj_contactForce(model, data, contact_id, force)
                    contacts[foot] |= force[0] > .01
        landed = contacts & (air_duration >= .04)
        swings += landed
        if landed.sum() == 1:
            foot = int(landed.argmax())
            alternations += int(last_foot >= 0 and last_foot != foot)
            last_foot = foot
        air_duration = np.where(contacts, 0., air_duration + dt)
        flight_seconds += float(not contacts.any()) * dt
        trajectory.append([elapsed+dt, *data.xpos[root], *start_velocity, np.rad2deg(tilt), *contacts])
        if capture and step % 3 == 0 and elapsed < 10.:
            snapshots.append(data.qpos.copy())
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            failed = "nonfinite"
        elif tilt > .9:
            failed = "tilt"
        elif data.xpos[root, 2] < .085:
            failed = "height"
        if failed:
            break
    trace = np.asarray(trajectory)
    stable = trace[trace[:, 0] >= 2.]
    mean_speed = float(stable[:, 4].mean()) if len(stable) else 0.
    speed_mae = float(np.abs(stable[:, 4]-speed).mean()) if len(stable) else float("inf")
    lateral_mae = float(np.abs(stable[:, 5]).mean()) if len(stable) else float("inf")
    yaw_mae = float(np.abs(np.asarray(yaw_history)[trace[:, 0] >= 2.]).mean()) if len(stable) else float("inf")
    start = start_position[:2]
    finish = trace[-1, 1:3]
    displacement = float(np.linalg.norm(finish-start))
    result = {"speed_command_m_s": speed, "seed": seed, "duration_s": float(trace[-1, 0]),
              "observation_protocol_version":OBSERVATION_PROTOCOL_VERSION,
              "speed_frame":"episode_start_heading","start_heading_rad":start_heading,
              "survived": failed is None, "failure": failed, "mean_speed_m_s": mean_speed,
              "speed_mae_m_s": speed_mae if len(stable) else None,
              "lateral_mae_m_s": lateral_mae if len(stable) else None,
              "yaw_rate_mae_rad_s": yaw_mae if len(stable) else None,
              "max_heading_error_degrees":float(np.rad2deg(np.max(np.abs(heading_errors)))),
              "maximum_tilt_degrees": maximum_tilt, "valid_swings": swings.tolist(),
              "alternations": alternations, "flight_seconds": flight_seconds,
              "displacement_x_m": float(trace[-1, 1]-trace[0, 1]),
              "net_displacement_m": displacement,
              "displacement_along_start_m":float(velocity_in_heading_frame(
                  np.r_[finish-start,0.],start_heading)[0]),
              "displacement_across_start_m":float(velocity_in_heading_frame(
                  np.r_[finish-start,0.],start_heading)[1]),
              "passed": bool(failed is None and speed_mae <= .05 and lateral_mae <= .05 and yaw_mae <= .15
                             and (swings >= 4).all() and alternations >= 6)}
    np.savez(directory / f"cpu_states_{speed:.2f}_{seed}.npz", qpos=states,
             qvel=velocities, torques=torques,
             observations=observations, actions=action_history, references=references,
             start_heading=start_heading,heading_errors=heading_errors,
             physics_qpos=[p[0] for p in physics], physics_qvel=[p[1] for p in physics],
             physics_ctrl=[p[2] for p in physics], physics_friction=[p[3] for p in physics])
    return result, trace, snapshots, model


def gif(model, snapshots, output, speed):
    from PIL import Image, ImageDraw
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance = .75
    camera.azimuth = 135
    camera.elevation = -15
    root = int(model.jnt_bodyid[next(i for i in range(model.njnt) if model.jnt_type[i] == 0)])
    images = []
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for qpos in snapshots:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            camera.lookat[:] = data.xpos[root] + [0., 0., .02]
            renderer.update_scene(data, camera=camera)
            frame = Image.fromarray(renderer.render())
            ImageDraw.Draw(frame).text((16, 16), f"ONNX + MuJoCo / target {speed:.2f} m/s", fill="white")
            images.append(frame)
    if images:
        images[0].save(output, save_all=True, append_images=images[1:], duration=60, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=ROOT / "artifacts/xgoduck_fast_run/policy.onnx")
    parser.add_argument("--speeds", type=float, nargs="+", default=[.3, .4, .5])
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gif", type=Path)
    args = parser.parse_args()
    if args.seconds <= 2 or any(s < 0 or s > .5 for s in args.speeds):
        parser.error("seconds must exceed 2; speeds must be within [0, .5]")
    results = []
    for speed in args.speeds:
        for seed in args.seeds:
            result, trace, snapshots, model = rollout(args.policy, speed=speed, seconds=args.seconds,
                                      seed=seed, capture=bool(args.gif and not results))
            if args.gif and not results:
                gif(model, snapshots, args.gif, speed)
            np.save(args.policy.parent / f"trace_{speed:.2f}_{seed}.npy", trace)
            results.append(result)
            print(json.dumps(result), flush=True)
    report = {"policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
              "physics": "CPU MuJoCo; official HLS1910 BAM; encoder-through-backlash; no external balance forces",
              "cases": results, "passed": all(r["passed"] for r in results)}
    output = args.output or args.policy.parent / "onnx_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "report": str(output)}))


if __name__ == "__main__":
    main()
