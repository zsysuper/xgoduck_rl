"""Render reproducible figures from the reference and actual training events."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mjlab_microduck.fast_run_reference import FastRunReference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, default=ROOT / "artifacts/xgoduck_fast_run/training/runs")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/xgoduck_fast_run/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "axes.grid": True, "grid.alpha": .2})
    tags = [("Train/mean_reward", "Mean training reward"),
            ("Metrics/fast_run/speed_error", "Training speed MAE (m/s)"),
            ("Episode_Reward/yaw", "Yaw reward (weighted cost)"),
            ("Train/mean_episode_length", "Mean episode length (control steps)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), constrained_layout=True)
    rows = []
    runs = sorted({p.parent for p in args.training_root.rglob("events.out.tfevents.*")})
    for run in runs:
        events = EventAccumulator(str(run), size_guidance={"scalars": 0})
        events.Reload()
        for axis, (tag, title) in zip(axes.flat, tags):
            axis.set_title(title)
            axis.set_xlabel("PPO iteration")
            if tag not in events.Tags()["scalars"]:
                continue
            values = events.Scalars(tag)
            axis.plot([v.step for v in values], [v.value for v in values],
                      linewidth=1, label=run.name)
        for tag in events.Tags()["scalars"]:
            rows.extend((run.name, tag, v.step, v.wall_time, v.value) for v in events.Scalars(tag))
    if runs:
        axes[0, 0].legend(fontsize=7)
    fig.suptitle("Fast run: actual PPO logs; training reward is not validation")
    fig.savefig(args.output / "training_curves.png")
    fig.savefig(args.output / "training_curves.svg")
    plt.close(fig)
    with (args.output / "training_scalars.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("run", "tag", "iteration", "wall_time", "value"))
        writer.writerows(rows)
    reference = FastRunReference.load()
    samples = np.array([reference.sample(phase, .5)[0] for phase in np.arange(240) / 240])
    feet = np.array([reference.sample(phase, .5)[1] for phase in np.arange(240) / 240])
    time = np.arange(240) / 240 * reference.period
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    for name in ("left_hip_pitch", "left_knee", "left_ankle", "right_hip_pitch", "right_knee", "right_ankle"):
        axes[0].plot(time, np.rad2deg(samples[:, reference.names.index(name)]), label=name)
    axes[0].set_ylabel("Joint reference (deg)")
    axes[0].legend(ncol=3, fontsize=8)
    for foot, name in enumerate(("left", "right")):
        axes[1].plot(time, feet[:, foot, 2] * 1000, label=f"{name} foot z in body frame")
    axes[1].set_ylabel("Foot reference z (mm)")
    axes[1].set_xlabel("Cycle time (s)")
    axes[1].legend(fontsize=8)
    fig.suptitle("0.50 m/s reference: 0.40 s cycle; kinematics only")
    fig.savefig(args.output / "reference_cycle.png")
    fig.savefig(args.output / "reference_cycle.svg")
    plt.close(fig)
    print(f"Saved {len(rows)} scalar samples from {len(runs)} runs to {args.output}")


if __name__ == "__main__":
    main()
