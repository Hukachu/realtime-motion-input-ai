"""Identical causal geometry for offline extraction and live inference.

Input: MediaPipe normalized image landmarks, not crop or world coordinates.
Calibration must come from a separate neutral prefix, never future action frames.
"""

from dataclasses import dataclass
import numpy as np

FEATURE_VERSION = "pose-image-v1"
JOINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
CRITICAL = (11, 12, 23, 24, 25, 26, 27, 28)
FEATURE_DIM = len(JOINTS) * 7 + 12  # xyz, confidence, velocity + global/angles/time


def leg_feature_mask(relative=False):
    """Keep pelvis and leg features for recognition of locomotion."""
    joints = np.asarray(JOINTS) >= 23
    # Positions, confidence, velocities, global hip/ankle geometry, knee angles,
    # shoulder-based angles (excluded), sample time and tracking flag (excluded).
    global_geometry = [not relative, not relative, True, True, not relative, not relative]
    return np.concatenate(
        (
            np.repeat(joints, 3),
            joints,
            np.repeat(joints, 3),
            global_geometry,
            [True, True, False, False, True, False],
        )
    )


def image_coordinates(landmarks, width, height):
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (33, 4):
        raise ValueError("Expected 33 x [x, y, z, confidence] landmarks")
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    return points[:, :3] * np.array([width, height, width], dtype=np.float32)


@dataclass(frozen=True)
class Calibration:
    root_x: float
    root_y: float
    scale: float
    ankle_y: float

    def __post_init__(self):
        if not np.isfinite([self.root_x, self.root_y, self.scale, self.ankle_y]).all():
            raise ValueError("Non-finite calibration")
        if self.scale < 1:
            raise ValueError("Calibration body scale is too small")

    @classmethod
    def from_neutral(cls, frames, width, height, min_frames=10):
        roots, scales, floors = [], [], []
        for frame in frames:
            if not np.isfinite(frame).all() or np.min(frame[list(CRITICAL), 3]) < 0.5:
                continue
            p = image_coordinates(frame, width, height)
            root = p[[23, 24], :2].mean(axis=0)
            shoulder = p[[11, 12], :2].mean(axis=0)
            roots.append(root)
            scales.append(np.linalg.norm(shoulder - root))
            floors.append(p[[27, 28], 1].mean())
        if len(roots) < min_frames:
            raise ValueError("Insufficient confident neutral calibration frames")
        return cls(
            *np.median(roots, axis=0).tolist(), float(np.median(scales)), float(np.median(floors))
        )


class FeatureExtractor:
    def __init__(self, calibration, width, height, max_gap=0.15):
        self.calibration = calibration
        self.width, self.height = width, height
        self.max_gap = max_gap
        self.previous = None
        self.previous_root = None
        self.previous_mask = None
        self.previous_time = None

    def step(self, landmarks, timestamp):
        if not np.isfinite(timestamp):
            raise ValueError("Timestamp must be finite")
        if self.previous_time is not None and timestamp <= self.previous_time:
            raise ValueError("Timestamps must increase strictly")
        dt = 0.0 if self.previous_time is None else timestamp - self.previous_time
        frame = np.asarray(landmarks, dtype=np.float32)
        p = image_coordinates(frame, self.width, self.height)
        mask = np.isfinite(frame).all(axis=1) & (frame[:, 3] >= 0.5)
        root_ok = bool(mask[[23, 24]].all())
        valid = bool(mask[list(CRITICAL)].all())
        if dt > self.max_gap:
            self.previous = None
        root = p[[23, 24]].mean(axis=0) if root_ok else np.zeros(3)
        local = (p[list(JOINTS)] - root) / self.calibration.scale
        selected_mask = mask[list(JOINTS)] & root_ok
        local[~selected_mask] = 0
        local = np.nan_to_num(local, nan=0, posinf=0, neginf=0)
        velocity = np.zeros_like(local)
        root_velocity = np.zeros(2, dtype=np.float32)
        if self.previous is not None and dt > 0:
            usable = selected_mask & self.previous_mask
            velocity[usable] = (local[usable] - self.previous[usable]) / dt
            if root_ok and self.previous_root is not None:
                root_velocity = (root[:2] - self.previous_root[:2]) / (dt * self.calibration.scale)
        global_features = np.zeros(6, dtype=np.float32)
        if root_ok:
            global_features[:2] = (
                root[:2] - [self.calibration.root_x, self.calibration.root_y]
            ) / self.calibration.scale
            global_features[2:4] = root_velocity
        for i, ankle in enumerate((27, 28)):
            if mask[ankle]:
                global_features[4 + i] = (
                    self.calibration.ankle_y - p[ankle, 1]
                ) / self.calibration.scale
        angles = []
        for a, b, c in ((23, 25, 27), (24, 26, 28), (11, 23, 25), (12, 24, 26)):
            if mask[[a, b, c]].all():
                u, v = p[a, :2] - p[b, :2], p[c, :2] - p[b, :2]
                angles.append(
                    float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6))
                )
            else:
                angles.append(0.0)
        confidence = np.where(selected_mask, np.clip(frame[list(JOINTS), 3], 0, 1), 0)
        feature = np.concatenate(
            (
                local.ravel(),
                confidence,
                np.clip(velocity, -20, 20).ravel(),
                global_features,
                angles,
                [min(dt, 1), float(valid)],
            )
        )
        self.previous = local if root_ok else None
        self.previous_mask = selected_mask
        self.previous_root = root if root_ok else None
        self.previous_time = timestamp
        return np.clip(feature, -20, 20).astype(np.float32), valid


def resample_past(timestamps, landmarks, fps=30, max_age=0.15):
    """Sample-and-hold only; no interpolation from future frames."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if fps <= 0 or len(timestamps) < 2 or not np.isfinite(timestamps).all():
        raise ValueError("Need positive FPS and at least two finite timestamps")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Source timestamps must increase strictly")
    if len(timestamps) != len(landmarks):
        raise ValueError("Timestamp/landmark length mismatch")
    grid = (
        timestamps[0] + np.arange(int(np.floor((timestamps[-1] - timestamps[0]) * fps)) + 1) / fps
    )
    indices = np.searchsorted(timestamps, grid, side="right") - 1
    sampled = np.asarray(landmarks)[indices].copy()
    sampled[grid - timestamps[indices] > max_age] = 0
    return grid, sampled
