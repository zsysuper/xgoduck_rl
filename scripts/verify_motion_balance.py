"""Run actual CPU playback and record stability, motion, contacts and force limits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from motion_editor_core import DEFAULT_XML, MotionEditor


ROOT = Path(__file__).resolve().parents[1]


def playback(path: Path, *, xml: Path = DEFAULT_XML, seconds: float = 30,
             loop: bool = False, balance: bool = True, record: bool = False):
    editor = MotionEditor(xml)
    editor.load(path.read_bytes())
    editor.balance_enabled = balance
    editor.set_loop(loop)
    editor.play()
    duration = editor.model.opt.timestep
    start_position = editor.data.qpos[:3].copy()
    max_tilt = 0.0
    min_height = float(start_position[2])
    max_force = 0.0
    max_motion_error = 0.0
    contacts = {"both": 0, "left": 0, "right": 0, "air": 0}
    minima = np.full(14, np.inf)
    maxima = np.full(14, -np.inf)
    snapshots = []
    rows = []
    deadline = math.ceil(seconds / duration)
    started = time.perf_counter()
    root = editor.model.body("trunk_base").id
    for step in range(deadline):
        editor.advance(duration)
        tilt = math.degrees(math.acos(float(np.clip(editor.data.xmat[root, 8], -1, 1))))
        height = float(editor.data.qpos[2])
        force = float(np.max(np.abs(editor.data.actuator_force)))
        error = float(np.max(np.abs(np.degrees(editor.data.qpos[editor.qpos_ids] - editor.target))))
        max_tilt = max(max_tilt, tilt)
        min_height = min(min_height, height)
        max_force = max(max_force, force)
        max_motion_error = max(max_motion_error, error)
        actual = editor.data.qpos[editor.qpos_ids]
        minima = np.minimum(minima, actual)
        maxima = np.maximum(maxima, actual)
        if editor.balance.available and balance:
            actual_contacts = [False, False]
            for contact in editor.data.contact:
                if contact.efc_address < 0:
                    continue
                for i, geoms in enumerate(editor.balance.foot_geoms):
                    if ((contact.geom1 in geoms and editor.model.geom_bodyid[contact.geom2] == 0)
                            or (contact.geom2 in geoms and editor.model.geom_bodyid[contact.geom1] == 0)):
                        actual_contacts[i] = True
            label = {(True, True): "both", (True, False): "left",
                     (False, True): "right", (False, False): "air"}[tuple(actual_contacts)]
            contacts[label] += 1
        assert np.all(editor.data.xfrc_applied == 0), "unexpected body force"
        assert np.all(editor.data.qfrc_applied == 0), "unexpected generalized force"
        assert np.isfinite(editor.data.qpos).all(), "nonfinite state"
        assert np.isfinite(editor.data.ctrl).all(), "nonfinite control"
        if step % 20 == 0:
            rows.append({"time":float(editor.data.time), "cursor":float(editor.cursor),
                         "tilt":tilt,"height":height,"motion_error":error,
                         "position":editor.data.qpos[:3].tolist()})
            if record:
                snapshots.append(editor.data.qpos.copy())
        if not editor.playing:
            break
    wall = time.perf_counter() - started
    result = {
        "file":str(path.relative_to(ROOT)),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "model":str(xml.relative_to(ROOT)),"balance_enabled":balance,
        "requested_seconds":seconds,"loop":loop,"simulated_seconds":float(editor.data.time),
        "cursor_seconds":float(editor.cursor),"motion_duration_seconds":editor.motion.duration,
        "playing":editor.playing,"notice":editor.notice,"max_tilt_degrees":max_tilt,
        "min_root_height_m":min_height,"max_actuator_force_nm":max_force,
        "actuator_limit_nm":float(np.max(np.abs(editor.model.actuator_forcerange))),
        "max_motion_error_degrees":max_motion_error,
        "joint_excursion_degrees":dict(zip(editor.names,np.degrees(maxima-minima).tolist())),
        "contact_seconds":{name:count*duration for name,count in contacts.items()},
        "displacement_m":(editor.data.qpos[:3]-start_position).tolist(),
        "wall_seconds":wall,"external_forces_zero":True,"trace":rows,
    }
    result["passed"] = (max_tilt < 25 and min_height > .09 and
                        (editor.data.time >= seconds - duration if loop
                         else editor.cursor >= editor.motion.duration and "完成" in editor.notice))
    return result, editor, snapshots


def state_checks(editor: MotionEditor):
    editor.set_loop(True)
    editor.seek(0)
    editor.play()
    editor.advance(.1)
    editor.pause()
    before = (editor.data.qpos.copy(),editor.data.qvel.copy(),editor.data.ctrl.copy(),
              editor.data.time,editor.cursor,editor.balance._last_time)
    editor.advance(.2)
    assert all(np.array_equal(a,b) for a,b in zip(before[:3],
                      (editor.data.qpos,editor.data.qvel,editor.data.ctrl)))
    assert before[3:]==(editor.data.time,editor.cursor,editor.balance._last_time)
    editor.play()
    editor.advance(.1)
    assert editor.data.time>before[3]
    original=editor.motion.to_bytes()
    editor.pause()
    editor.set_physics(False)
    editor.play()
    editor.advance(.1)
    np.testing.assert_allclose(editor.data.qpos[editor.qpos_ids],editor.sample_target(editor.cursor),atol=1e-12)
    assert editor.data.time==0
    assert editor.motion.to_bytes()==original
    return {"pause_freezes_state":True,"resume_preserves_physics":True,
            "preview_is_unmodified_motion":True,"json_unchanged":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds",type=float,default=30)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    full,editor,_=playback(ROOT/"motions/xgoduck_run_full.json",seconds=6)
    cycle,_,_=playback(ROOT/"motions/xgoduck_run_cycle.json",seconds=args.seconds,loop=True)
    baseline,_,_=playback(ROOT/"motions/xgoduck_run_full.json",seconds=6,balance=False)
    report={"full":full,"cycle":cycle,"without_balance":baseline,"state_checks":state_checks(editor)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({name:{k:v for k,v in result.items() if k not in ("trace","joint_excursion_degrees")}
                      for name,result in report.items()},ensure_ascii=False,indent=2))
    if not full["passed"] or not cycle["passed"]:
        raise SystemExit("balanced playback failed stability checks")


if __name__=="__main__":
    main()
