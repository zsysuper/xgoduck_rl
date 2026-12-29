"""Design a faster duck gait, solve leg IK and validate portable reference data."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mjlab_microduck.fast_run_reference import FastRunReference, PERIOD, REFERENCE_PATH
from motion_editor_core import DEFAULT_XML, MIN_INTERVAL, Keyframe, Motion, MotionEditor


def generate(output: Path):
    editor = MotionEditor(DEFAULT_XML)
    model, data, home = editor.model, editor.data, editor.home.copy()
    feet = data.site_xpos[[model.site(side+"_foot").id for side in ("left", "right")]].copy()
    rotations = [data.site(side+"_foot").xmat.reshape(3,3).copy() for side in ("left", "right")]
    root_height = .130
    duty, lift_height = .45, .025
    speeds = np.array([0., .12, .20, .30, .40, .50])
    count = 60
    positions = np.empty((len(speeds), count, 14))
    foot_reference = np.empty((len(speeds), count, 2, 3))
    contacts = np.empty((len(speeds), count, 2))
    errors, sole_heights = [], []
    legs = [np.array([editor.names.index(side+"_"+joint) for joint in
                      ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")])
            for side in ("left", "right")]
    def sole_height(side):
        geom = model.geom(side+"_foot_collision")
        mesh = int(model.geom_dataid[geom.id])
        start, length = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start:start+length]
        return float((vertices @ data.geom_xmat[geom.id].reshape(3,3).T + data.geom_xpos[geom.id])[:,2].min())
    for bank, speed in enumerate(speeds):
        for frame in range(count):
            phase = frame/count
            angles = home.copy()
            editor.pose(home)
            if speed > 0:
                data.qpos[2] = root_height
                angles[editor.names.index("neck_pitch")] -= math.radians(6)
                for foot, (side, offset) in enumerate((("left",0.), ("right",.5))):
                    local = (phase+offset)%1
                    stride = speed*PERIOD*duty/2
                    if local < duty:
                        x = stride*(1-2*local/duty)
                        z = 0.
                    else:
                        u = (local-duty)/(1-duty)
                        smooth = 10*u**3-15*u**4+6*u**5
                        x = stride*(2*smooth-1)
                        z = lift_height*math.sin(math.pi*u)**1.5
                    target = feet[foot]+np.array([x, 0., z])
                    ids = legs[foot]
                    seed = positions[bank,frame-1,ids].copy() if frame else home[ids].copy()
                    if frame == 0:
                        seed[3] = .5 if side == "left" else -.5
                    def residual(q):
                        data.qpos[editor.qpos_ids[ids]] = q
                        mujoco.mj_forward(model,data)
                        site = data.site(side+"_foot")
                        rotation = Rotation.from_matrix(rotations[foot].T@site.xmat.reshape(3,3)).as_rotvec()
                        return np.concatenate((120*(site.xpos-target),rotation))
                    solved = least_squares(residual, seed, bounds=(editor.limits[ids,0]+.002,
                                           editor.limits[ids,1]-.002), max_nfev=150,
                                           ftol=1e-10,xtol=1e-10,gtol=1e-10)
                    residual(solved.x)
                    angles[ids] = solved.x
                    errors.append(float(np.linalg.norm(data.site(side+"_foot").xpos-target)))
                    contacts[bank,frame,foot] = local < duty
                data.qpos[editor.qpos_ids] = angles
                mujoco.mj_forward(model,data)
            else:
                contacts[bank,frame] = 1.
            positions[bank,frame] = angles
            root = data.qpos[:3]
            foot_reference[bank,frame] = data.site_xpos[[model.site(s+"_foot").id for s in ("left","right")]]-root
            sole_heights.extend((sole_height("left"),sole_height("right")))
    REFERENCE_PATH.parent.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCE_PATH,version=1,joint_names=np.array(editor.names),speeds=speeds,
                        joint_pos=positions,feet_pos_b=foot_reference,contacts=contacts,home=home,
                        limits=editor.limits,period=PERIOD,root_height=root_height)
    output.parent.mkdir(parents=True,exist_ok=True)
    columns = ["speed_m_s","phase",*editor.names,
               *(f"{side}_foot_{axis}_b_m" for side in ("left","right") for axis in "xyz"),
               "left_contact","right_contact"]
    rows = [[speed,frame/count,*positions[bank,frame],*foot_reference[bank,frame].ravel(),
             *contacts[bank,frame]] for bank,speed in enumerate(speeds) for frame in range(count)]
    np.savetxt(output.parent/"reference_samples.csv",rows,delimiter=",",header=",".join(columns),comments="")
    (output.parent/"motion_design.json").write_text(json.dumps({
        "period_s":PERIOD,"speed_banks_m_s":speeds.tolist(),"duty":duty,
        "foot_lift_m":lift_height,"root_height_m":root_height,
        "joint_names":editor.names,"home_rad":home.tolist(),"limits_rad":editor.limits.tolist(),
        "samples_per_bank":count,"sample_period_s":PERIOD/count,
        "selected_cycle_speed_m_s":.5,"full_motion_duration_s":.4+4*PERIOD+.8,
        "trajectory":"stance linear backward; swing quintic x and sin(pi*u)^1.5 z",
        "ik":"bounded least_squares, position weight 120, rotation weight 1, max_nfev 150"
    },indent=2,ensure_ascii=False)+"\n")
    reference = FastRunReference.load()
    labels = ("左脚支撑 · 右脚前摆", "换右脚 · 短暂腾空", "右脚支撑 · 左脚前摆", "换左脚 · 短暂腾空")
    # Preview keyframes must obey the editor's minimum interval. The NPZ keeps
    # its separate, denser 60-phase reference bank.
    preview_steps = max(1, int(PERIOD / MIN_INTERVAL + 1e-9))
    cycle = Motion(editor.names,[Keyframe(labels[min(int((i/preview_steps)%1*4),3)],
                    round(i*PERIOD/preview_steps,5),
                    reference.sample(i/preview_steps,.50)[0])
                    for i in range(preview_steps+1)],"linear")
    cycle_bytes = cycle.to_bytes()
    Motion.from_bytes(cycle_bytes, editor.names, editor.limits)
    (ROOT/"motions/xgoduck_fast_run_cycle.json").write_bytes(cycle_bytes)
    full = [Keyframe("站立起点",0.,home.copy())]
    start = cycle.frames[0].angles
    for i in range(1,5):
        u=i/4; s=10*u**3-15*u**4+6*u**5
        full.append(Keyframe("起跑准备",round(i*.1,5),home+s*(start-home)))
    for lap in range(4):
        for i in range(1,preview_steps+1):
            full.append(Keyframe(f"快速跑步{lap+1}圈",
                        round(.4+lap*PERIOD+i*PERIOD/preview_steps,5),cycle.frames[i].angles.copy()))
    for i in range(1,7):
        u=i/6; s=10*u**3-15*u**4+6*u**5
        full.append(Keyframe("减速收腿",round(.4+4*PERIOD+i*.1,5),start+s*(home-start)))
    full.append(Keyframe("站立保持",round(.4+4*PERIOD+.8,5),home.copy()))
    full_bytes = Motion(editor.names,full,"linear").to_bytes()
    Motion.from_bytes(full_bytes, editor.names, editor.limits)
    (ROOT/"motions/xgoduck_fast_run_full.json").write_bytes(full_bytes)
    maximum_speed = float(np.max(np.abs(np.roll(positions,-1,axis=1)-positions))/(PERIOD/count))
    assert max(errors) < .003, f"IK error {max(errors)}"
    assert min(sole_heights) > -.001, f"sole penetration {min(sole_heights)}"
    for speed in np.linspace(0,.5,11):
        for phase in np.linspace(0,1,121):
            q, feet_sample, _ = reference.sample(phase,speed)
            assert np.isfinite(q).all() and np.isfinite(feet_sample).all()
            assert np.all(q>=reference.limits[:,0]) and np.all(q<=reference.limits[:,1])
        np.testing.assert_allclose(reference.sample(0,speed)[0],reference.sample(1,speed)[0])
    report = {"period_s":PERIOD,"speeds_m_s":speeds.tolist(),"reference_frames":count,
              "cycle_keyframes":len(cycle.frames),"full_keyframes":len(full),
              "ik_max_error_m":max(errors),"min_sole_height_m":min(sole_heights),
              "max_target_joint_speed_rad_s":maximum_speed,"root_height_m":root_height,
              "joint_limits_pass":True,"periodic_interpolation_pass":True,
              "note":"Kinematic checks only; train and verify actual physics separately."}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,ensure_ascii=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"artifacts/xgoduck_fast_run/reference_validation.json")
    generate(parser.parse_args().output)
