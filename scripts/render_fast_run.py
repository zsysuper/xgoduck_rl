"""Render existing ONNX rollout states without rerunning or overwriting evidence."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from play_fast_run_onnx import gif


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=.5)
    parser.add_argument("--seconds", type=float, default=10.)
    args = parser.parse_args()
    if not 0 < args.seconds <= 10:
        parser.error("seconds must be in (0, 10]")
    with np.load(args.states, allow_pickle=False) as states:
        snapshots = states["qpos"][:round(args.seconds / .02):3].copy()
    if not len(snapshots):
        raise ValueError("No saved rollout states")
    model = mujoco.MjModel.from_binary_path(str(args.states.parent / "scene.mjb"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gif(model, snapshots, args.output, args.speed)
    print(f"Rendered {len(snapshots)} saved states to {args.output}")


if __name__ == "__main__":
    main()
