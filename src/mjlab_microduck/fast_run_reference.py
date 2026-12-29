"""Portable periodic motion data shared by training and ONNX playback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


REFERENCE_PATH = Path(__file__).resolve().parents[2] / "motions/xgoduck_fast_run_reference.npz"
PERIOD = 0.40
RESIDUAL_SCALE = 0.45
OBSERVATION_SIZE = 67
OBSERVATION_PROTOCOL_VERSION = 2
REFERENCE_OBSERVATION_SLICE = slice(48, 62)


def quaternion_heading(quaternion):
    """World heading from a MuJoCo wxyz quaternion."""
    w, x, y, z = np.asarray(quaternion)
    return float(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def heading_error(target, current):
    """Signed shortest turn from the current heading back to the start heading."""
    return float(np.arctan2(np.sin(target-current), np.cos(target-current)))


def velocity_in_heading_frame(velocity_w, heading):
    """Rotate world velocity into the horizontal frame fixed at episode start."""
    x, y, z = np.asarray(velocity_w)
    c, s = np.cos(heading), np.sin(heading)
    return np.array([c*x+s*y, -s*x+c*y, z])


@dataclass
class FastRunReference:
    names: tuple[str, ...]
    speeds: np.ndarray
    positions: np.ndarray
    feet: np.ndarray
    contacts: np.ndarray
    home: np.ndarray
    limits: np.ndarray
    period: float
    root_height: float

    @classmethod
    def load(cls, path: Path = REFERENCE_PATH):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1:
                raise ValueError("Unsupported fast-run reference version")
            result = cls(tuple(data["joint_names"].tolist()),
                         data["speeds"].copy(), data["joint_pos"].copy(),
                         data["feet_pos_b"].copy(), data["contacts"].copy(),
                         data["home"].copy(), data["limits"].copy(),
                         float(data["period"]), float(data["root_height"]))
        count = result.positions.shape[1]
        if (len(result.names) != 14 or len(set(result.names)) != 14
                or result.positions.shape != (len(result.speeds), count, 14)
                or result.feet.shape != (len(result.speeds), count, 2, 3)
                or result.contacts.shape != (len(result.speeds), count, 2)
                or result.home.shape != (14,) or result.limits.shape != (14, 2)
                or count < 4 or result.period <= 0
                or not np.all(np.diff(result.speeds) > 0)
                or result.speeds[0] != 0):
            raise ValueError("Invalid fast-run reference dimensions")
        for values in (result.positions, result.feet, result.home, result.limits):
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite fast-run reference")
        if (np.any(result.positions < result.limits[:, 0] - 1e-6)
                or np.any(result.positions > result.limits[:, 1] + 1e-6)):
            raise ValueError("Reference exceeds joint limits")
        return result

    def sample(self, phase: float, speed: float):
        speed = float(np.clip(speed, self.speeds[0], self.speeds[-1]))
        upper = min(max(int(np.searchsorted(self.speeds, speed, side="right")), 1), len(self.speeds)-1)
        lower = upper - 1
        mix = (speed-self.speeds[lower])/(self.speeds[upper]-self.speeds[lower])
        step = (phase % 1) * self.positions.shape[1]
        first = int(step) % self.positions.shape[1]
        second = (first + 1) % self.positions.shape[1]
        fraction = step - int(step)
        def interpolate(values):
            a = (1-fraction)*values[lower, first] + fraction*values[lower, second]
            b = (1-fraction)*values[upper, first] + fraction*values[upper, second]
            return (1-mix)*a + mix*b
        return interpolate(self.positions), interpolate(self.feet), interpolate(self.contacts)

    def observation(self, *, angular_velocity, gravity, joint_position,
                    joint_velocity, last_action, reference, phase, speed, heading_error):
        values = np.concatenate((np.asarray(angular_velocity)*.25, gravity,
                                 np.asarray(joint_position)-self.home,
                                 np.asarray(joint_velocity)*.05, last_action,
                                 np.asarray(reference)-self.home,
                                 (np.sin(2*np.pi*phase), np.cos(2*np.pi*phase), speed,
                                  np.sin(heading_error), np.cos(heading_error))))
        if values.shape != (OBSERVATION_SIZE,) or not np.isfinite(values).all():
            raise ValueError("Invalid fast-run policy observation")
        return np.clip(values, -10, 10).astype(np.float32)
