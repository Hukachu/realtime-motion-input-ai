"""Encode rendered synthetic frames and extract poses with the same video pipeline."""

import argparse
from pathlib import Path
import json
from motion.extract import extract_video

ROOT = Path(__file__).resolve().parent / "data"


def encode(root, style, frames):
    import cv2

    path = root / "videos" / f"{style}.mp4"
    if path.exists():
        raise FileExistsError(path)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (360, 640))
    try:
        if not writer.isOpened():
            raise RuntimeError("MP4 encoder unavailable")
        for index in range(frames):
            frame = root / "renders" / style / f"frame_{index:04d}.png"
            image = cv2.imread(str(frame))
            if image is None or image.shape[:2] != (640, 360):
                raise ValueError(f"Missing or invalid frame: {frame}")
            writer.write(image)
    finally:
        writer.release()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sequence", choices=("recovery", "mixed"))
    args = parser.parse_args()
    root = ROOT / args.sequence
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    frames = protocol["frames"]
    (root / "videos").mkdir()
    records = []
    for body in protocol["bodies"]:
        style = body["identifier"]
        video = encode(root, style, frames)
        pose = root / "poses" / f"{style}.npz"
        metadata = extract_video(video, args.model, pose)
        if metadata["frames"] != frames:
            raise ValueError("Incomplete rendered video")
        records.append(
            dict(
                id=f"blender-{style}",
                subject=f"procedural-style-{style}",
                source_group=f"procedural-{args.sequence}",
                source=f"videos/{style}.mp4",
                split="train",
                calibration_end=2.0,
                synthetic=True,
                synthetic_domain="rendered_mediapipe",
                rights_note=(
                    "Original local procedural motion and Blender rig; no external or participant assets."
                    if args.sequence == "recovery"
                    else "Original local procedural animation and original Blender rig; no external or participant assets."
                ),
                pose_path=f"poses/{style}.npz",
                annotations_path=f"labels/{style}.json",
            )
        )
    with (root / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(sample_hz=30, learn_lateral=False, records=records), stream, indent=2)


if __name__ == "__main__":
    main()
