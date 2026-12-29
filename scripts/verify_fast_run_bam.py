"""Compare the current linear reference with the archived smooth reference in BAM.

Run both reference-only control and a fixed archived ONNX policy. The latter is
an explicit transfer experiment; it is not validation of a retrained policy.
All source exports remain read-only. Each trial writes independent raw evidence.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/bam")]
from bam.model import load_model
from bam.mujoco import MujocoController
from mjlab_microduck.fast_run_reference import (
    FastRunReference, heading_error, quaternion_heading, velocity_in_heading_frame,
)

ASSETS = ROOT / "artifacts/xgoduck_fast_run/heading_final"
if not ASSETS.is_dir():
    ASSETS = ROOT / "artifacts/xgoduck_fast_run_delivery/project/artifacts/xgoduck_fast_run/heading_final"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def named(model, kind, name):
    counts = {"joint": model.njnt, "body": model.nbody, "geom": model.ngeom,
              "actuator": model.nu}
    values = [getattr(model, kind)(i) for i in range(counts[kind])
              if getattr(model, kind)(i).name.split("/")[-1] == name]
    if len(values) != 1:
        raise ValueError(f"Expected one {kind} named {name}, got {len(values)}")
    return values[0]


def contact_state(model, data, feet, ground_body):
    found = np.zeros(2, dtype=bool)
    forces = np.zeros(2)
    force = np.zeros(6)
    for index in range(data.ncon):
        contact = data.contact[index]
        # Match only foot-to-world contact, not robot self-contact.
        for foot, geom in enumerate(feet):
            other = contact.geom2 if contact.geom1 == geom else (
                contact.geom1 if contact.geom2 == geom else -1)
            if other >= 0 and model.geom_bodyid[other] in (0, ground_body):
                mujoco.mj_contactForce(model, data, index, force)
                forces[foot] += max(0.0, float(force[0]))
                found[foot] |= force[0] > .01
    return found, forces


def trial(reference, *, assets, metadata, session, mode, label, speed, seed, seconds, output):
    started = time.perf_counter()
    model = mujoco.MjModel.from_binary_path(str(assets / "scene.mjb"))
    data = mujoco.MjData(model)
    diagnostic = mujoco.MjData(model)
    with np.load(assets / "initial_state.npz", allow_pickle=False) as initial:
        data.qpos[:] = initial["qpos"]
        data.qvel[:] = initial["qvel"]
    motors = [named(model, "joint", name) for name in reference.names]
    passive = [named(model, "joint", "passive_" + name + "_backlash") for name in reference.names]
    mq = np.array([j.qposadr[0] for j in motors])
    mv = np.array([j.dofadr[0] for j in motors])
    pq = np.array([j.qposadr[0] for j in passive])
    pv = np.array([j.dofadr[0] for j in passive])
    root_joint = next(model.joint(i) for i in range(model.njnt)
                      if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
    root = int(model.jnt_bodyid[root_joint.id])
    if seed:
        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(seed)
        data.qpos[mq] += rng.uniform(-.008, .008, 14)
        address = int(root_joint.qposadr[0])
        x, y, z, w = Rotation.from_euler("xyz", rng.uniform(-.015, .015, 3)).as_quat()
        data.qpos[address + 3:address + 7] = [w, x, y, z]
        dof = int(root_joint.dofadr[0])
        data.qvel[dof:dof + 3] += rng.uniform(-.015, .015, 3)
        data.qvel[dof + 3:dof + 6] += rng.uniform(-.04, .04, 3)
    mujoco.mj_forward(model, data)
    bam = load_model(str(assets / "bam.json"))
    bam.actuator.kp = float(metadata["kp_fw"])
    bam.actuator.vin = float(metadata["vin"])
    bam.actuator.q_target_smooth = np.zeros(14)
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    actuators = [named(model, "actuator", name).name for name in reference.names]
    controller = MujocoController(bam, actuators, model, data)
    controller.joint_indexes = controller.dof_indexes
    # Installing BAM armature invokes mj_setConst; restore the trial state.
    data.qpos[:] = initial_qpos
    data.qvel[:] = initial_qvel
    mujoco.mj_forward(model, data)
    original_control = bam.actuator.compute_control

    def encoder_control(target, q, dq, dt):
        return original_control(target, q + data.qpos[pq], dq, dt)

    bam.actuator.compute_control = encoder_control
    physics_dt = float(model.opt.timestep)
    control_dt = float(metadata["control_dt"])
    assert abs(physics_dt - float(metadata["physics_dt"])) < 1e-10
    assert abs(control_dt / physics_dt - round(control_dt / physics_dt)) < 1e-10
    controller.last_ts = -physics_dt
    controller.q_target[:] = 0
    for field in ("qfrc_bias", "qfrc_constraint", "qfrc_actuator", "efc_force"):
        getattr(data, field)[:] = 0
    controller.update()
    mujoco.mj_forward(model, data)
    controller.last_ts = -physics_dt
    start_heading = quaternion_heading(data.xquat[root])
    start_position = data.xpos[root].copy()
    initial_fingerprint = hashlib.sha256(
        data.qpos.tobytes() + data.qvel.tobytes()).hexdigest()
    feet = [named(model, "geom", side + "_foot_collision").id for side in ("left", "right")]
    ground_body = named(model, "body", "terrain").id
    foot_bodies = [int(model.geom_bodyid[geom]) for geom in feet]
    delay = deque([np.zeros(14)], maxlen=int(metadata["delay_steps"]) + 1)
    last_action = np.zeros(14)
    velocity = np.zeros(6)
    foot_velocity = np.zeros(6)
    swings = np.zeros(2, dtype=int)
    air_duration = np.zeros(2)
    alternations = 0
    last_foot = -1
    failure = None
    records = {name: [] for name in (
        "time", "qpos", "joint_position", "joint_velocity", "reference",
        "commanded_target", "applied_target", "torque", "tilt_deg", "root_height",
        "yaw_rate", "heading_error", "velocity_start", "contact", "contact_force",
        "foot_slip_speed", "last_action",
    )}
    for step in range(round(seconds / control_dt)):
        elapsed = step * control_dt
        phase = elapsed / reference.period % 1
        ramp = min(1.0, elapsed / .6)
        ref = reference.home + ramp * (reference.sample(phase, speed)[0] - reference.home)
        rotation = data.xmat[root].reshape(3, 3)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, root, velocity, 1)
        if mode == "policy":
            observation = reference.observation(
                angular_velocity=velocity[:3], gravity=rotation.T @ [0., 0., -1.],
                joint_position=data.qpos[mq] + data.qpos[pq],
                joint_velocity=data.qvel[mv] + data.qvel[pv], last_action=last_action,
                reference=ref, phase=phase, speed=speed*ramp,
                heading_error=heading_error(start_heading, quaternion_heading(data.xquat[root])),
            )
            targets, actions = session.run(None, {"observations": observation[None]})
            target = targets[0]
            last_action = actions[0]
        else:
            target = ref.copy()
            last_action = np.zeros(14)
        for _ in range(round(control_dt / physics_dt)):
            delay.append(target.copy())
            controller.q_target[:] = delay[0]
            controller.update()
            assert np.all(data.xfrc_applied == 0) and np.all(data.qfrc_applied == 0)
            torque = data.ctrl[controller.act_indexes].copy()
            applied = controller.q_target.copy()
            mujoco.mj_step(model, data)
            # Refresh sensors in a separate data object. Calling mj_forward on
            # the live state each substep changes the controller's next
            # constraint/friction inputs compared with the established runner.
            diagnostic.qpos[:] = data.qpos
            diagnostic.qvel[:] = data.qvel
            diagnostic.ctrl[:] = data.ctrl
            diagnostic.qacc_warmstart[:] = data.qacc_warmstart
            diagnostic.time = data.time
            mujoco.mj_forward(model, diagnostic)
            finite = np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            tilt = float(np.rad2deg(np.arccos(np.clip(diagnostic.xmat[root, 8], -1, 1))))
            height = float(diagnostic.xpos[root, 2])
            mujoco.mj_objectVelocity(model, diagnostic, mujoco.mjtObj.mjOBJ_XBODY, root, velocity, 1)
            rotation = diagnostic.xmat[root].reshape(3, 3)
            contacts, forces = contact_state(model, diagnostic, feet, ground_body)
            slip = np.zeros(2)
            for foot, body in enumerate(foot_bodies):
                mujoco.mj_objectVelocity(model, diagnostic, mujoco.mjtObj.mjOBJ_XBODY,
                                        body, foot_velocity, 0)
                slip[foot] = np.linalg.norm(foot_velocity[3:5])
            landed = contacts & (air_duration >= .04)
            swings += landed
            if landed.sum() == 1:
                foot = int(landed.argmax())
                alternations += int(last_foot >= 0 and foot != last_foot)
                last_foot = foot
            air_duration = np.where(contacts, 0, air_duration + physics_dt)
            values = {
                "time": float(data.time), "qpos": data.qpos.copy(),
                "joint_position": (data.qpos[mq] + data.qpos[pq]).copy(),
                "joint_velocity": (data.qvel[mv] + data.qvel[pv]).copy(),
                "reference": ref.copy(), "commanded_target": target.copy(),
                "applied_target": applied, "torque": torque,
                "tilt_deg": tilt, "root_height": height, "yaw_rate": float(velocity[2]),
                "heading_error": heading_error(start_heading, quaternion_heading(diagnostic.xquat[root])),
                "velocity_start": velocity_in_heading_frame(rotation @ velocity[3:], start_heading),
                "contact": contacts, "contact_force": forces,
                "foot_slip_speed": slip, "last_action": last_action.copy(),
            }
            for name in records:
                records[name].append(values[name])
            if not finite:
                failure = "nonfinite"
            elif tilt > np.rad2deg(.9):
                failure = "tilt"
            elif height < .085:
                failure = "height"
            if failure:
                break
        # Match the established CPU runner's single refresh after decimation.
        mujoco.mj_forward(model, data)
        if failure:
            break
    arrays = {key: np.asarray(value) for key, value in records.items()}
    assert len(arrays["time"]) > 0
    assert arrays["time"].shape[0] == arrays["qpos"].shape[0]
    # Select every completed 50 Hz control step for the established acceptance
    # metrics; retain all 200 Hz substeps for diagnostics.
    every_control = np.isclose(arrays["time"] / control_dt,
                               np.round(arrays["time"] / control_dt), atol=1e-7)
    stable = every_control & (arrays["time"] >= 2.0 - 1e-9)
    speed_mae = float(np.abs(arrays["velocity_start"][stable, 0] - speed).mean()) if stable.any() else None
    lateral_mae = float(np.abs(arrays["velocity_start"][stable, 1]).mean()) if stable.any() else None
    yaw_mae = float(np.abs(arrays["yaw_rate"][stable]).mean()) if stable.any() else None
    tracking = np.abs(arrays["joint_position"] - arrays["applied_target"])
    ref_error = np.abs(arrays["joint_position"] - arrays["reference"])
    contacting = arrays["contact"].astype(bool)
    contact_names = {(True, True): "both", (True, False): "left",
                     (False, True): "right", (False, False): "air"}
    contact_seconds = {key: 0.0 for key in contact_names.values()}
    for row in contacting:
        contact_seconds[contact_names[tuple(row)]] += physics_dt
    safe30 = bool(failure is None and arrays["time"][-1] >= seconds - physics_dt/2)
    accepted = bool(safe30 and stable.any() and speed_mae <= .05 and lateral_mae <= .05
                    and yaw_mae <= .15 and (swings >= 4).all() and alternations >= 6)
    name = f"{mode}_{label}_{speed:.2f}_{seed}"
    np.savez_compressed(output / (name + ".npz"), **arrays)
    result = {
        "name": name, "mode": mode, "reference": label, "speed_m_s": speed, "seed": seed,
        "requested_seconds": seconds, "duration_s": float(arrays["time"][-1]),
        "physics_samples": len(arrays["time"]), "acceptance_samples": int(stable.sum()),
        "survived": safe30, "failure": failure, "passed": accepted,
        "speed_mae_m_s": speed_mae, "lateral_mae_m_s": lateral_mae,
        "yaw_rate_mae_rad_s": yaw_mae,
        "mean_speed_m_s": float(arrays["velocity_start"][stable, 0].mean()) if stable.any() else None,
        "maximum_tilt_deg": float(np.max(arrays["tilt_deg"])),
        "minimum_root_height_m": float(np.min(arrays["root_height"])),
        "maximum_joint_speed_rad_s": float(np.max(np.abs(arrays["joint_velocity"]))),
        "maximum_torque_nm": float(np.max(np.abs(arrays["torque"]))),
        "tracking_mae_deg": float(np.rad2deg(tracking.mean())),
        "tracking_max_deg": float(np.rad2deg(tracking.max())),
        "reference_mae_deg": float(np.rad2deg(ref_error.mean())),
        "tracking_mae_after_2s_deg": float(np.rad2deg(tracking[arrays["time"] >= 2].mean())) if stable.any() else None,
        "mean_contact_slip_m_s": float(arrays["foot_slip_speed"][contacting].mean()) if contacting.any() else None,
        "valid_swings": swings.tolist(), "alternations": alternations,
        "contact_seconds": contact_seconds, "external_forces_zero": True,
        "displacement_m": (data.xpos[root] - start_position).tolist(),
        "initial_state_sha256": initial_fingerprint,
        "trace": name + ".npz", "trace_sha256": digest(output / (name + ".npz")),
        "wall_seconds": time.perf_counter() - started,
    }
    (output / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--linear", type=Path, default=ROOT / "motions/xgoduck_fast_run_reference.npz")
    parser.add_argument("--smooth", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--speeds", type=float, nargs="+", default=[.3, .4, .5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--modes", nargs="+", choices=["reference", "policy"],
                        default=["reference", "policy"])
    args = parser.parse_args()
    if args.seconds <= 2 or any(not 0 < value <= .5 for value in args.speeds):
        parser.error("seconds must exceed 2 and speeds must be in (0,.5]")
    args.output.mkdir(parents=True, exist_ok=False)
    smooth_path = args.smooth or args.assets / "reference.npz"
    metadata = json.loads((args.assets / "policy.json").read_text())
    assert digest(args.assets / "policy.onnx") == metadata["onnx_sha256"]
    assert digest(args.assets / "reference.npz") == metadata["reference_sha256"]
    linear = FastRunReference.load(args.linear)
    smooth = FastRunReference.load(smooth_path)
    assert linear.names == smooth.names == tuple(json.loads(metadata["joint_names"]))
    for field in ("speeds", "home", "limits", "contacts"):
        np.testing.assert_array_equal(getattr(linear, field), getattr(smooth, field))
    assert linear.period == smooth.period and linear.root_height == smooth.root_height
    assert digest(args.linear) != digest(smooth_path)
    session = None
    if "policy" in args.modes:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(args.assets / "policy.onnx"), options,
                                      providers=["CPUExecutionProvider"])
        assert session.get_inputs()[0].shape == [1, 67]
        model_metadata = session.get_modelmeta().custom_metadata_map
        assert model_metadata["reference_sha256"] == digest(args.assets / "reference.npz")
    provenance = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "linear_reference": str(args.linear), "linear_sha256": digest(args.linear),
        "smooth_reference": str(smooth_path), "smooth_sha256": digest(smooth_path),
        "policy": str(args.assets / "policy.onnx"), "policy_sha256": metadata["onnx_sha256"],
        "policy_training_reference_sha256": metadata["reference_sha256"],
        "scene_sha256": digest(args.assets / "scene.mjb"),
        "initial_state_sha256": digest(args.assets / "initial_state.npz"),
        "bam_sha256": digest(args.assets / "bam.json"),
        "runner_sha256": digest(Path(__file__)),
        "bam_controller_sha256": digest(ROOT / "vendor/bam/bam/mujoco.py"),
        "runtime": {"python": sys.version.split()[0], "mujoco": mujoco.__version__,
                    "numpy": np.__version__},
        "physics_dt": float(metadata["physics_dt"]),
        "control_dt": float(metadata["control_dt"]), "delay_steps": int(metadata["delay_steps"]),
        "vin": float(metadata["vin"]), "kp_fw": float(metadata["kp_fw"]),
        "notes": [
            "Official CPU BAM with output-side encoder through backlash; no balance helper or external forces.",
            "Both references share the same seed-specific initial state and actuator/scene configuration.",
            "Policy+linear is an explicit reference-transfer experiment; no ONNX metadata or weights are changed.",
            "200 Hz traces retained; MAE uses completed 50 Hz control steps after 2 seconds.",
        ],
    }
    # Keep the small input references with their measured results so later
    # regeneration cannot change the meaning of this comparison.
    (args.output / "linear_reference.npz").write_bytes(args.linear.read_bytes())
    (args.output / "smooth_reference.npz").write_bytes(smooth_path.read_bytes())
    (args.output / "executed_verify_fast_run_bam.py").write_bytes(Path(__file__).read_bytes())
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    results = []
    for mode in args.modes:
        for speed in args.speeds:
            for seed in args.seeds:
                for label, reference in (("smooth", smooth), ("linear", linear)):
                    results.append(trial(reference, assets=args.assets, metadata=metadata,
                                         session=session, mode=mode, label=label, speed=speed,
                                         seed=seed, seconds=args.seconds, output=args.output))
    for mode in args.modes:
        for speed in args.speeds:
            for seed in args.seeds:
                paired = [case for case in results if case["mode"] == mode
                          and case["speed_m_s"] == speed and case["seed"] == seed]
                assert len(paired) == 2
                assert paired[0]["initial_state_sha256"] == paired[1]["initial_state_sha256"]
    report = {"provenance": provenance, "cases": results, "paired_initial_states_verified": True,
              "all_passed": all(case["passed"] for case in results),
              "completed_at": datetime.now(timezone.utc).isoformat()}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(args.output / "report.json"),
                      "trials": len(results), "all_passed": report["all_passed"]}), flush=True)


if __name__ == "__main__":
    main()
