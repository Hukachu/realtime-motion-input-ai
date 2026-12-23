"""Explicit local-video extraction using the official MediaPipe Tasks API."""

import hashlib
import json
from pathlib import Path
import numpy as np
import argparse


def video_pose_options(mp, model_path):
    return mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        output_segmentation_masks=False,
    )


def detect_landmarks(mp, detector, rgb, timestamp_ms):
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, timestamp_ms)
    landmarks = np.zeros((33, 4), dtype=np.float32)
    if result.pose_landmarks:
        landmarks[:] = [
            [point.x, point.y, point.z, min(point.visibility, point.presence)]
            for point in result.pose_landmarks[0]
        ]
    return landmarks


def extract_video(video_path, model_path, destination):
    # Optional dependencies are not required to train from existing pose archives.
    import cv2
    import mediapipe as mp

    video_path, model_path, destination = map(Path, (video_path, model_path, destination))
    if (
        destination.suffix != ".npz"
        or destination.exists()
        or destination.with_suffix(".metadata.json").exists()
    ):
        raise ValueError("Choose a new output filename ending in .npz")
    if not model_path.is_file():
        raise ValueError("Provide the local Pose Landmarker Lite .task file")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Video reports invalid FPS")
    options = video_pose_options(mp, model_path)
    frames, timestamps, sizes = [], [], set()
    fallback_count, last_ms, first_pts = 0, -1, None
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            index = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                height, width = image.shape[:2]
                sizes.add((width, height))
                pts = cap.get(cv2.CAP_PROP_POS_MSEC)
                if first_pts is None:
                    first_pts = pts if np.isfinite(pts) else 0.0
                candidate = int(round(pts - first_pts)) if np.isfinite(pts) else -1
                if candidate <= last_ms:
                    candidate = max(last_ms + 1, int(round(index * 1000 / fps)))
                    fallback_count += 1
                last_ms = candidate
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                landmarks = detect_landmarks(mp, detector, rgb, candidate)
                frames.append(landmarks)
                timestamps.append(candidate / 1000)
                index += 1
    finally:
        cap.release()
    if len(frames) < 2 or len(sizes) != 1:
        raise ValueError("Video must have at least two frames and constant dimensions")
    width, height = next(iter(sizes))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        np.savez_compressed(
            output,
            landmarks=np.asarray(frames),
            timestamps=np.asarray(timestamps),
            width=width,
            height=height,
        )
    metadata = {
        "source_video": video_path.name,
        "frames": len(frames),
        "width": width,
        "height": height,
        "reported_fps": fps,
        "timestamp_fallback_count": fallback_count,
        "mediapipe_version": mp.__version__,
        "pose_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "coordinate_space": "normalized full-image x/y, relative z; confidence=min(visibility,presence)",
        "timing_note": "Inspect fallback timestamps, especially for variable-frame-rate video.",
    }
    destination.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "model", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(extract_video(args.video, args.model, args.output))


if __name__ == "__main__":
    main()
