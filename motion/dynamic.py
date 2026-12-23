"""Prepare causal dynamic-scale caches without changing source poses or labels."""

from dataclasses import replace
import json
import numpy as np
from motion.data import load_record, read_manifest
from motion.features import Calibration, FeatureExtractor, image_coordinates, resample_past
from motion.augment import VARIANTS, STRESS, STRESS_SEED, TRAIN_SEED, seeded_rng, transform
from motion.data import WINDOW, write_json

ALPHA = 0.05
RATIO_LIMITS = (0.75, 1.30)


def measurements(frame, width, height):
    """Torso length, shoulder width and hip width in image pixels."""
    if not np.isfinite(frame[[11, 12, 23, 24]]).all() or np.min(frame[[11, 12, 23, 24], 3]) < 0.5:
        return None
    points = image_coordinates(frame, width, height)[:, :2]
    torso = np.linalg.norm(points[[11, 12]].mean(axis=0) - points[[23, 24]].mean(axis=0))
    return np.array(
        [torso, np.linalg.norm(points[11] - points[12]), np.linalg.norm(points[23] - points[24])]
    )


def neutral_measurements(poses, times, boundary, width, height):
    values = []
    for frame in poses[times < boundary]:
        value = measurements(frame, width, height)
        if value is not None and np.all(value > 1):
            values.append(value)
    if len(values) < 10:
        raise ValueError("Insufficient neutral scale measurements")
    return np.median(values, axis=0)


def scale_ratios(poses, times, boundary, width, height, neutral):
    """Hold the previous EMA whenever a required measurement is unavailable."""
    ratios = np.ones(len(times), dtype=np.float32)
    previous = 1.0
    for index, (time, frame) in enumerate(zip(times, poses)):
        if time > boundary:
            current = measurements(frame, width, height)
            if current is not None and np.all(current > 1) and np.all(neutral > 1):
                target = np.clip(np.median(current / neutral), *RATIO_LIMITS)
                previous += ALPHA * (target - previous)
        ratios[index] = previous
    return ratios


def extract_dynamic(poses, times, width, height, boundary):
    calibration = Calibration.from_neutral(poses[times < boundary], width, height)
    neutral = neutral_measurements(poses, times, boundary, width, height)
    ratios = scale_ratios(poses, times, boundary, width, height, neutral)
    extractor = FeatureExtractor(calibration, width, height)
    features, valid = [], []
    for time, frame, ratio in zip(times, poses, ratios, strict=True):
        extractor.calibration = replace(calibration, scale=calibration.scale * float(ratio))
        vector, ok = extractor.step(frame, float(time))
        features.append(vector)
        valid.append(ok and time >= boundary)
    return np.asarray(features), np.asarray(valid), ratios, calibration


def save_array(path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def save_npy(path, values):
    with path.open("xb") as stream:
        np.save(stream, values)


def write_dynamic_record(output, old_cache, record, features, valid):
    """Keep original endpoint metadata and rebuild only the feature arrays."""
    identifier = record["id"]
    with np.load(old_cache / f"{identifier}.meta.npz", allow_pickle=False) as archive:
        metadata = dict(archive)
    ends = metadata["endpoint_index"]
    windows = np.stack([features[end - WINDOW + 1 : end + 1] for end in ends])
    save_npy(output / f"{identifier}.windows.npy", windows)
    save_npy(output / f"{identifier}.fit.npy", features[valid])
    save_array(output / f"{identifier}.meta.npz", **metadata)


def build(manifest_path, clean_cache, pose_cache, motion_manifest, motion_cache, output):
    manifest = read_manifest(manifest_path)
    records = [row for row in manifest["records"] if row["split"] == "train"]
    if len({row["subject"] for row in records}) != 5 or manifest.get("learn_lateral", True):
        raise ValueError("Expected five guided training participants")
    motion = read_manifest(motion_manifest)
    for row in motion["records"]:
        if (
            row["split"] != "train"
            or not row.get("synthetic")
            or row.get("synthetic_domain") != "rendered_mediapipe"
            or row.get("rights_note")
            != "Original local procedural animation and original Blender rig; no external or participant assets."
        ):
            raise ValueError("Expected original procedural synthetic motion training records")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "dynamic"
    (destination / "poses").mkdir(parents=True)
    (destination / "motion").mkdir()
    clean_info = json.loads((clean_cache / "cache.json").read_text(encoding="utf-8"))
    motion_info = json.loads((motion_cache / "cache.json").read_text(encoding="utf-8"))
    clean_by_id = {row["id"]: row for row in clean_info["records"]}
    motion_by_id = {row["id"]: row for row in motion["records"]}

    for row in records:
        identifier = row["id"]
        with np.load(row["pose_path"], allow_pickle=False) as archive:
            times, poses = resample_past(archive["timestamps"], archive["landmarks"], 30)
            width, height = int(archive["width"]), int(archive["height"])
        boundary = row["calibration_end"]

        for variant in VARIANTS:
            if variant == "clean":
                # The legacy clean cache uses the first resampling grid directly.
                sampled, grid = poses, times
            else:
                rng = seeded_rng(
                    STRESS_SEED if variant in STRESS else TRAIN_SEED, identifier, variant
                )
                transformed, capture, _ = transform(
                    poses, times, width, height, boundary, variant, rng
                )
                grid, sampled = resample_past(capture, transformed, 30)
            features, valid, ratios, calibration = extract_dynamic(
                sampled, grid, width, height, boundary
            )
            with np.load(pose_cache / f"{identifier}.{variant}.npz", allow_pickle=False) as archive:
                reference = dict(archive)
            length = len(reference["times"])
            if not np.array_equal(grid[:length], reference["times"]) or not np.array_equal(
                valid[:length], reference["valid"]
            ):
                raise ValueError(f"Time or validity mismatch for {identifier} {variant}")
            if variant == "clean":
                # Verify static against the original extraction, including every saved window.
                loaded = load_record(row, 30)
                fixed = FeatureExtractor(calibration, width, height)
                fixed_features = np.stack(
                    [fixed.step(frame, float(time))[0] for time, frame in zip(grid, sampled)]
                )
                if not np.array_equal(fixed_features, loaded["features"]):
                    raise ValueError(f"static extraction parity failed for {identifier}")
                with np.load(clean_cache / f"{identifier}.meta.npz") as meta:
                    ends = meta["endpoint_index"]
                prior = np.load(clean_cache / f"{identifier}.windows.npy", mmap_mode="r")
                if not all(
                    np.array_equal(prior[i], fixed_features[end - WINDOW + 1 : end + 1])
                    for i, end in enumerate(ends)
                ):
                    raise ValueError(f"static window parity failed for {identifier}")
                write_dynamic_record(
                    destination, clean_cache, clean_by_id[identifier], features, valid
                )
            save_array(
                destination / "poses" / f"{identifier}.{variant}.npz",
                features=features[:length],
                valid=valid[:length],
                times=reference["times"],
                labels=reference["labels"],
                source_times=reference["source_times"],
                scale_ratio=ratios[:length],
            )
        print(f"Prepared {identifier}", flush=True)
    for identifier, record in motion_by_id.items():
        with np.load(record["pose_path"], allow_pickle=False) as archive:
            times, poses = resample_past(archive["timestamps"], archive["landmarks"], 30)
            width, height = int(archive["width"]), int(archive["height"])
        features, valid, _, _ = extract_dynamic(
            poses, times, width, height, record["calibration_end"]
        )
        write_dynamic_record(destination / "motion", motion_cache, record, features, valid)
    write_json(destination / "cache.json", dict(clean_info, scale_mode=destination.name))
    write_json(
        destination / "motion" / "cache.json", dict(motion_info, scale_mode=destination.name)
    )
