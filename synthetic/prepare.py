"""Generate both training sequences from a common articulated body model."""

import argparse
from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path
import numpy as np
from .kinematics import (
    BODIES,
    FPS,
    CALIBRATION_END,
    action_state,
    articulated_pose,
    annotation_intervals,
)

STYLES = [
    {
        "identifier": "r00",
        "template": 0,
        "stature": 1.62,
        "distance": 3.45,
        "yaw_degrees": -18,
        "focal_pixels": 1760,
        "camera_height": 0.90,
        "squat_depths": [0.30, 0.38, 0.24],
        "recovery_seconds": [0.65, 1.05, 1.55],
        "jump_height": 0.16,
        "role": "train",
    },
    {
        "identifier": "r01",
        "template": 1,
        "stature": 1.78,
        "distance": 4.10,
        "yaw_degrees": 9,
        "focal_pixels": 1820,
        "camera_height": 0.98,
        "squat_depths": [0.24, 0.34, 0.42],
        "recovery_seconds": [1.80, 0.75, 1.25],
        "jump_height": 0.22,
        "role": "train",
    },
]


def smoothstep(progress):
    progress = float(np.clip(progress, 0.0, 1.0))
    return progress * progress * (3.0 - 2.0 * progress)


def make_events(style):
    events = []
    cursor = 2.5
    flight_seconds = np.sqrt(8.0 * style["jump_height"] / 9.81)
    for repetition, (depth, recovery_seconds) in enumerate(
        zip(style["squat_depths"], style["recovery_seconds"])
    ):
        durations = {
            "settle": 0.45,
            "descent": 0.72 + 0.08 * (repetition % 2),
            "hold": 0.72 + 0.12 * (repetition % 3),
            "recovery": recovery_seconds,
            "standing": 0.55,
            "jump_prep": 0.34,
            "airborne": flight_seconds,
            "landing": 0.34,
            "reset": 0.82,
        }
        for phase, duration in durations.items():
            events.append(
                {
                    "phase": phase,
                    "start": cursor,
                    "end": cursor + duration,
                    "drop_depth": depth,
                    "repetition": repetition,
                }
            )
            cursor += duration
    events.append(
        {"phase": "standing", "start": cursor, "end": 22.0, "drop_depth": 0.0, "repetition": None}
    )
    return events


def recovery_state(timestamp, body, events):
    for event in events:
        if event["start"] <= timestamp < event["end"]:
            phase = event["phase"]
            drop_depth = event["drop_depth"]
            progress = (timestamp - event["start"]) / (event["end"] - event["start"])
            state = {
                "locomotion": "idle",
                "maneuver": "none",
                "phase": phase,
                "drop": 0.0,
                "rise": 0.0,
                "run_time": None,
                "repetition": event["repetition"],
            }
            if phase == "descent":
                state["drop"] = drop_depth * smoothstep(progress)
                state["maneuver"] = "crouch" if state["drop"] >= 0.10 else "none"
            elif phase == "hold":
                state["drop"] = drop_depth
                state["maneuver"] = "crouch" if drop_depth >= 0.10 else "none"
            elif phase == "recovery":
                # The first upward-motion frame is explicitly a non-jump release.
                state["drop"] = drop_depth * (1.0 - smoothstep(progress))
                state["maneuver"] = "none"
                state["phase"] = "squat_recovery"
            elif phase == "jump_prep":
                state["drop"] = 0.10 * np.sin(np.pi * progress)
                state["phase"] = "jump_preparation"
            elif phase == "airborne":
                elapsed = timestamp - event["start"]
                state["rise"] = (
                    np.sqrt(2.0 * 9.81 * body.jump_height) * elapsed - 4.905 * elapsed * elapsed
                )
                state["maneuver"] = "jump"
                state["phase"] = "airborne"
            elif phase == "landing":
                state["drop"] = 0.07 * np.sin(np.pi * progress)
                state["phase"] = "landing"
            return state
    return {
        "locomotion": "idle",
        "maneuver": "none",
        "phase": "standing",
        "drop": 0.0,
        "rise": 0.0,
        "run_time": None,
        "repetition": None,
    }


BOUNDARY_EPSILON = 1e-6


def intervals_from_phases(phases):
    intervals = []
    first_frame = int(CALIBRATION_END * FPS)
    for frame_index in range(first_frame, len(phases)):
        state = phases[frame_index]
        label = {key: state[key] for key in ("locomotion", "maneuver")}
        if intervals and all(intervals[-1][key] == value for key, value in label.items()):
            intervals[-1]["end"] = (frame_index + 1) / FPS - BOUNDARY_EPSILON
        else:
            intervals.append(
                {
                    "start": frame_index / FPS - BOUNDARY_EPSILON,
                    "end": (frame_index + 1) / FPS - BOUNDARY_EPSILON,
                    **label,
                }
            )
    return intervals


def recovery_body(style):
    return replace(
        BODIES[style["template"]],
        identifier=style["identifier"],
        stature=style["stature"],
        distance=style["distance"],
        yaw_degrees=style["yaw_degrees"],
        jump_height=style["jump_height"],
        squat_depths=tuple(style["squat_depths"]),
        squat_durations=tuple(style["recovery_seconds"]),
        focal_pixels=style["focal_pixels"],
        camera_height=style["camera_height"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", choices=("recovery", "mixed"))
    args = parser.parse_args()
    recovery = args.sequence == "recovery"
    root = Path(__file__).parent / "data" / args.sequence
    root.mkdir(parents=True)
    for name in ("world", "labels"):
        (root / name).mkdir()
    bodies = [recovery_body(style) for style in STYLES] if recovery else BODIES
    times = np.arange((22 if recovery else 32) * FPS) / FPS
    for index, body in enumerate(bodies):
        # Ustajanje mora ostati negativan primjer za skok čak i pri brzom ispravljanju.
        state = (
            partial(recovery_state, events=make_events(STYLES[index])) if recovery else action_state
        )
        points, phases = zip(*(articulated_pose(float(time), body, state) for time in times))
        labels = intervals_from_phases(phases) if recovery else annotation_intervals(phases, times)
        np.savez_compressed(
            root / "world" / f"{body.identifier}.npz", points=np.stack(points), timestamps=times
        )
        (root / "labels" / f"{body.identifier}.json").write_text(
            json.dumps(labels), encoding="utf-8"
        )
    protocol = dict(bodies=[asdict(body) for body in bodies], frames=len(times))
    (root / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")


if __name__ == "__main__":
    main()
