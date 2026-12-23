"""Explicit person/source-disjoint manifests and endpoint-labeled causal windows."""

import hashlib
from time import perf_counter
from .features import FEATURE_VERSION
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .features import Calibration, FeatureExtractor, FEATURE_DIM, resample_past
from .models import action_labels


def read_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    learn_lateral = manifest.get("learn_lateral", True)
    if not isinstance(learn_lateral, bool):
        raise ValueError("learn_lateral must be a boolean")
    records = manifest.get("records", [])
    if not records:
        raise ValueError("Manifest has no records; real labeled data is required")
    ids, subjects, sources, files = set(), {}, {}, {}
    for record in records:
        for key in (
            "id",
            "subject",
            "source_group",
            "source",
            "rights_note",
            "split",
            "pose_path",
            "annotations_path",
            "calibration_end",
        ):
            if key not in record or record[key] == "":
                raise ValueError(f"Record missing {key}")
        record["learn_lateral"] = learn_lateral
        identifier = record["id"]
        if (
            not isinstance(identifier, str)
            or not identifier
            or any(
                c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                for c in identifier
            )
        ):
            raise ValueError("Use letters, digits, underscores or hyphens in record IDs")
        if record["id"] in ids:
            raise ValueError("Duplicate record ID")
        ids.add(record["id"])
        split = record["split"]
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")
        if not np.isfinite(record["calibration_end"]) or record["calibration_end"] <= 0:
            raise ValueError("calibration_end must be a positive time in seconds")
        for registry, key in ((subjects, record["subject"]), (sources, record["source_group"])):
            if key in registry and registry[key] != split:
                raise ValueError(f"Split leakage: {key!r} occurs in multiple splits")
            registry[key] = split
        for key in ("pose_path", "annotations_path"):
            file = (path.parent / record[key]).resolve()
            if key == "pose_path":
                if file in files:
                    raise ValueError("Same pose file appears in multiple records")
                files[file] = split
            record[key] = str(file)
    if not 1 <= manifest.get("sample_hz", 30) <= 120:
        raise ValueError("sample_hz must be between 1 and 120")
    return manifest


def read_annotations(path, learn_lateral=True):
    intervals = json.loads(Path(path).read_text(encoding="utf-8"))
    previous_end = -float("inf")
    labels = action_labels(learn_lateral)
    for interval in intervals:
        start, end = interval["start"], interval["end"]
        if not np.isfinite([start, end]).all() or start < 0 or end <= start or start < previous_end:
            raise ValueError(
                "Annotation intervals must be finite, sorted, nonoverlapping [start,end)"
            )
        previous_end = end
        for head, names in labels.items():
            if interval.get(head) is not None and interval[head] not in names:
                raise ValueError(f"Invalid {head} label: {interval[head]}")
        if interval.get("lane") not in (None, "left", "center", "right", "transition"):
            raise ValueError("Invalid lane annotation")
    return intervals


def load_record(record, sample_hz):
    with np.load(record["pose_path"], allow_pickle=False) as archive:
        landmarks = archive["landmarks"].astype(np.float32)
        timestamps = archive["timestamps"].astype(np.float64)
        width, height = int(archive["width"].item()), int(archive["height"].item())
    if timestamps.ndim != 1 or len(timestamps) < 2:
        raise ValueError("Pose archive needs at least two timestamps")
    if landmarks.shape != (len(timestamps), 33, 4):
        raise ValueError("Pose archive must contain [time,33,4] normalized image landmarks")
    if timestamps[0] < 0:
        raise ValueError("Pose times must be recording-relative, nonnegative seconds")
    times, poses = resample_past(timestamps, landmarks, sample_hz)
    calibration_frames = poses[times < record["calibration_end"]]
    calibration = Calibration.from_neutral(calibration_frames, width, height)
    extractor = FeatureExtractor(calibration, width, height)
    features, quality = [], []
    for t, pose in zip(times, poses):
        vector, valid = extractor.step(pose, float(t))
        features.append(vector)
        quality.append(valid and t >= record["calibration_end"])
    labels = np.full((len(times), 2), -1, dtype=np.int64)
    learn_lateral = record.get("learn_lateral", True)
    allowed_labels = action_labels(learn_lateral)
    for interval in read_annotations(record["annotations_path"], learn_lateral):
        if record.get("scale_only_prefix") and interval.get("maneuver") is not None:
            raise ValueError("A scale-only calibration prefix supports locomotion labels only")
        active = (times >= interval["start"]) & (times < interval["end"])
        for i, (head, names) in enumerate(allowed_labels.items()):
            if interval.get(head) is not None:
                labels[active, i] = names.index(interval[head])
    return {
        "id": record["id"],
        "subject": record["subject"],
        "times": times,
        "features": np.asarray(features),
        "valid": np.asarray(quality),
        "labels": labels,
        "calibration_end": record["calibration_end"],
    }


class Standardizer:
    def __init__(self, mean, scale):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)

    @classmethod
    def fit(cls, records):
        rows = [r["features"][r["valid"]] for r in records]
        rows = np.concatenate(rows) if rows else np.empty((0, FEATURE_DIM))
        if len(rows) == 0:
            raise ValueError("No valid training frames")
        return cls(rows.mean(axis=0), np.maximum(rows.std(axis=0), 0.05))

    def transform(self, features):
        return np.clip((features - self.mean) / self.scale, -10, 10).astype(np.float32)

    def state(self):
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}


class MotionWindows(Dataset):
    def __init__(self, records, standardizer, window=16, stride=1):
        if window < 1 or stride < 1:
            raise ValueError("window and stride must be positive")
        self.records, self.window = records, window
        self.features = [standardizer.transform(r["features"]) for r in records]
        self.indices = []
        for ri, record in enumerate(records):
            for end in range(window - 1, len(record["times"]), stride):
                if eligible_end(record, end, window):
                    self.indices.append((ri, end))
        if not self.indices:
            raise ValueError(
                "No usable labeled windows; inspect annotations, calibration and visibility"
            )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        ri, end = self.indices[index]
        x = self.features[ri][end - self.window + 1 : end + 1]
        y = self.records[ri]["labels"][end]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


WINDOW = 16
RATE = 30


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def eligible_end(record, end, window=WINDOW):
    """Prozor ne smije obuhvatiti kalibraciju. Oznaka pripada posljednjem uzorku."""
    start = end - window + 1
    return (
        start >= 0
        and record["times"][start] >= record["calibration_end"]
        and record["valid"][end]
        and record["valid"][start : end + 1].mean() >= 0.8
        and (record["labels"][end] >= 0).any()
    )


def cache_record(record, record_index, person_index, output):
    loaded = load_record(record, RATE)
    ends = np.asarray(
        [end for end in range(WINDOW - 1, len(loaded["times"])) if eligible_end(loaded, end)],
        dtype=np.int64,
    )
    if not len(ends):
        raise ValueError(f"No usable windows for {record['id']}")
    features = loaded["features"]
    windows = np.stack([features[end - WINDOW + 1 : end + 1] for end in ends])
    prefix = output / record["id"]
    with prefix.with_suffix(".windows.npy").open("xb") as destination:
        np.save(destination, windows)
    with prefix.with_suffix(".fit.npy").open("xb") as destination:
        np.save(destination, features[loaded["valid"]])
    with prefix.with_suffix(".meta.npz").open("xb") as destination:
        np.savez(
            destination,
            y=loaded["labels"][ends],
            endpoint_index=ends,
            endpoint_time=loaded["times"][ends],
            record_index=np.full(len(ends), record_index, dtype=np.int64),
            person_index=np.full(len(ends), person_index, dtype=np.int64),
        )
    return dict(
        id=record["id"],
        subject=record["subject"],
        record_index=record_index,
        person_index=person_index,
        windows=len(ends),
        fit_frames=int(loaded["valid"].sum()),
        calibration_end=record["calibration_end"],
        pose_sha256=digest(record["pose_path"]),
        annotations_sha256=digest(record["annotations_path"]),
    )


def build_cache(manifest_path, output):
    if output.exists():
        raise ValueError("Cache output must be new")
    started = perf_counter()
    manifest = read_manifest(manifest_path)
    if manifest.get("learn_lateral", True) or manifest.get("sample_hz", RATE) != RATE:
        raise ValueError("Expected guided 30 Hz vocabulary")
    training = [
        (index, record)
        for index, record in enumerate(manifest["records"])
        if record["split"] == "train"
    ]
    people = sorted({record["subject"] for _, record in training})
    if len(people) != 5 or len(training) != 5:
        raise ValueError("Expected five training people and records")
    output.mkdir(parents=True)
    records = [
        cache_record(record, index, people.index(record["subject"]), output)
        for index, record in training
    ]
    write_json(
        output / "cache.json",
        dict(
            feature_version=FEATURE_VERSION,
            window=WINDOW,
            sample_hz=RATE,
            manifest_sha256=digest(manifest_path),
            scale_mode=output.name,
            people=people,
            records=records,
            preprocessing_seconds=perf_counter() - started,
            note="Raw unstandardized causal windows. Scaler fitting uses valid frames from fold training people only.",
        ),
    )


def build_motion_cache(manifest_path, output, recovery=False):
    """Build a separate cache from the original, training-only synthetic motion rig."""
    if output.exists():
        raise ValueError("Motion cache output must be new")
    expected_rights = (
        "Original local procedural motion and Blender rig; no external or participant assets."
        if recovery
        else "Original local procedural animation and original Blender rig; no external or participant assets."
    )
    manifest = read_manifest(manifest_path)
    records = manifest["records"]
    if manifest.get("learn_lateral", True) or manifest.get("sample_hz") != 30:
        raise ValueError("Incompatible synthetic motion vocabulary")
    for record in records:
        if (
            record["split"] != "train"
            or not record.get("synthetic")
            or record.get("synthetic_domain") != "rendered_mediapipe"
            or record["rights_note"] != expected_rights
        ):
            raise ValueError("synthetic motion requires original procedural training records")
    output.mkdir(parents=True)
    cached = [cache_record(record, index, index, output) for index, record in enumerate(records)]
    write_json(
        output / "cache.json",
        dict(
            feature_version=FEATURE_VERSION,
            window=WINDOW,
            sample_hz=30,
            manifest_sha256=digest(manifest_path),
            records=cached,
        ),
    )
