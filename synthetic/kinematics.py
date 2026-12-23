"""Articulated poses in metres, with Z pointing up."""

from dataclasses import dataclass
import numpy as np

FPS = 30
CALIBRATION_END = 2.0


@dataclass(frozen=True)
class Body:
    identifier: str
    stature: float
    distance: float
    yaw_degrees: float
    cadence: float
    jump_height: float
    squat_depths: tuple[float, float, float]
    squat_durations: tuple[float, float, float]
    focal_pixels: float
    camera_height: float


BODIES = [
    Body("p00", 1.62, 3.5, -12, 2.4, 0.15, (0.20, 0.30, 0.38), (2.0, 3.0, 4.0), 1750, 0.91),
    Body("p01", 1.75, 4.0, 0, 2.8, 0.21, (0.27, 0.40, 0.23), (3.5, 2.5, 3.0), 1800, 0.98),
]


def ease(progress):
    """Smooth zero-velocity endpoints, including pauses between repetitions."""
    progress = np.clip(progress, 0, 1)
    return progress * progress * (3 - 2 * progress)


def squat_envelope(progress):
    if progress < 0.35:
        return float(ease(progress / 0.35))
    if progress < 0.55:
        return 1.0
    return float(1 - ease((progress - 0.55) / 0.45))


def knee_between(hip, ankle, length):
    """Equal-length thigh/shin IK with knees bending toward the camera."""
    delta = ankle - hip
    distance = np.linalg.norm(delta)
    if distance > 2 * length + 1e-8:
        raise ValueError("Unreachable ankle: limb length constraint violated")
    axis = delta / distance
    bend = np.array([0.0, -1.0, 0.0])
    bend -= np.dot(bend, axis) * axis
    bend /= np.linalg.norm(bend)
    return (hip + ankle) / 2 + np.sqrt(max(0, length**2 - (distance / 2) ** 2)) * bend


def action_state(timestamp, body):
    """Return kinematics and semantic phase without consulting any real data."""
    state = dict(
        locomotion="idle",
        maneuver="none",
        phase="standing",
        drop=0.0,
        rise=0.0,
        run_time=None,
        repetition=None,
    )
    if 5 <= timestamp < 10:
        state.update(locomotion="run", phase="running", run_time=timestamp - 5)
    # A preparatory dip and recovery are not labeled as airborne jump.
    launch = 12.65
    flight = np.sqrt(8 * body.jump_height / 9.81)
    if 12.1 <= timestamp < launch:
        state.update(
            drop=0.12 * np.sin(np.pi * (timestamp - 12.1) / 0.55), phase="jump_preparation"
        )
    elif launch <= timestamp < launch + flight:
        elapsed = timestamp - launch
        state.update(
            rise=np.sqrt(2 * 9.81 * body.jump_height) * elapsed - 4.905 * elapsed**2,
            maneuver="jump",
            phase="airborne",
        )
    elif launch + flight <= timestamp < launch + flight + 0.5:
        state.update(
            drop=0.07 * np.sin(np.pi * (timestamp - launch - flight) / 0.5), phase="landing"
        )
    start = 16.0
    for repetition, (depth, duration) in enumerate(zip(body.squat_depths, body.squat_durations)):
        if start <= timestamp < start + duration:
            progress = (timestamp - start) / duration
            drop = depth * squat_envelope(progress)
            state.update(
                drop=drop,
                maneuver="crouch" if drop >= 0.10 else "none",
                phase=(
                    "squat_descent"
                    if progress < 0.35
                    else ("squat_hold" if progress < 0.55 else "squat_ascent")
                ),
                repetition=repetition,
            )
        start += duration + 0.5
    return state


def articulated_pose(timestamp, body, state_function=action_state):
    state = state_function(timestamp, body)
    scale = body.stature / 1.75
    limb = 0.425 * scale
    ankle_height = 0.08 * scale
    pelvis_height = ankle_height + 2 * limb * 0.996
    pelvis_height += state["rise"] - state["drop"]
    # Small periodic bob; feet retain exact ground contact during stance.
    run_phase = 0.0
    run_gain = 0.0
    if state["run_time"] is not None:
        run_time = state["run_time"]
        run_gain = float(ease(run_time / 0.35) * ease((5 - run_time) / 0.35))
        run_phase = np.pi * body.cadence * run_time
        pelvis_height += scale * run_gain * (-0.028 + 0.010 * (1 - np.cos(2 * run_phase)))
    points = np.zeros((33, 3), dtype=float)
    pelvis = np.array([0.0, 0.55 * state["drop"], pelvis_height])
    torso_length = 0.48 * scale
    lean = 1.25 * state["drop"] / scale
    shoulder_center = pelvis + np.array(
        [0.0, -np.sin(lean) * torso_length, np.cos(lean) * torso_length]
    )
    points[0] = shoulder_center + [0.0, -0.035 * scale, 0.22 * scale]
    # Face and hand landmarks are approximate anatomical offsets; legs/arms articulate.
    for index in range(1, 11):
        points[index] = points[0] + [
            (0.035 if index % 2 else -0.035) * scale,
            0,
            (0.04 - 0.008 * index) * scale,
        ]
    for side, joints in (
        (1, (11, 13, 15, 23, 25, 27, 29, 31)),
        (-1, (12, 14, 16, 24, 26, 28, 30, 32)),
    ):
        shoulder, elbow, wrist, hip, knee, ankle, heel, toe = joints
        points[hip] = pelvis + [side * 0.115 * scale, 0.0, 0.0]
        points[shoulder] = shoulder_center + [side * 0.20 * scale, 0.0, 0.0]
        swing = max(0.0, side * np.sin(run_phase)) * run_gain
        points[ankle] = [
            side * 0.115 * scale,
            -0.08 * scale * swing,
            ankle_height + state["rise"] + 0.24 * scale * swing,
        ]
        points[knee] = knee_between(points[hip], points[ankle], limb)
        points[heel] = points[ankle] + [0.0, 0.05 * scale, -0.05 * scale]
        points[toe] = points[ankle] + [0.0, -0.15 * scale, -0.08 * scale]
        arm_angle = -0.55 * side * np.sin(run_phase) * run_gain
        if state["drop"] > 0.15:
            arm_angle = -1.1 * min(state["drop"] / (0.35 * scale), 1.0)
        points[elbow] = points[shoulder] + [
            0.0,
            np.sin(arm_angle) * 0.28 * scale,
            -np.cos(arm_angle) * 0.28 * scale,
        ]
        elbow_angle = arm_angle - (0.8 if run_gain > 0 else 0.12)
        points[wrist] = points[elbow] + [
            0.0,
            np.sin(elbow_angle) * 0.25 * scale,
            -np.cos(elbow_angle) * 0.25 * scale,
        ]
        for hand_index in (17, 19, 21) if side == 1 else (18, 20, 22):
            points[hand_index] = points[wrist] + [
                side * 0.015 * scale,
                -0.025 * scale,
                -0.035 * scale,
            ]
    yaw = np.deg2rad(body.yaw_degrees)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return points @ rotation.T, state


def annotation_intervals(states, timestamps):
    intervals = []
    for time, state in zip(timestamps, states):
        if time < CALIBRATION_END:
            continue
        label = {key: state[key] for key in ("locomotion", "maneuver")}
        if intervals and all(intervals[-1][key] == value for key, value in label.items()):
            intervals[-1]["end"] = round(float(time + 1 / FPS), 8)
        else:
            intervals.append(
                dict(start=round(float(time), 8), end=round(float(time + 1 / FPS), 8), **label)
            )
    return intervals
