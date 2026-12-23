"""Train-only pose perturbations and causal feature caches for robustness experiments."""

import hashlib
import numpy as np
from motion.data import read_annotations, read_manifest
from motion.features import Calibration, FeatureExtractor, resample_past

TRAIN_SEED = 61221

STRESS_SEED = 91221
# Ovi poremećaji služe samo za provjeru otpornosti na izdvojenim osobama.
STRESS = (
    "stress_closer",
    "stress_farther",
    "stress_left",
    "stress_right",
    "stress_occlusion",
    "stress_fps",
    "stress_combined",
)
VARIANTS = ("clean", "lane", "mirror", *STRESS)
SWAP = np.arange(33)
for left, right in (
    (1, 4),
    (2, 5),
    (3, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
    (17, 18),
    (19, 20),
    (21, 22),
    (23, 24),
    (25, 26),
    (27, 28),
    (29, 30),
    (31, 32),
):
    SWAP[left], SWAP[right] = right, left


def seeded_rng(seed, identifier, variant):
    """Stable independent draws, unaffected by record iteration order."""
    digest = hashlib.sha256(f"{seed}:{identifier}:{variant}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def ramp(times, boundary, duration=1.0):
    progress = np.clip((times - boundary) / duration, 0.0, 1.0)
    return progress * progress * (3 - 2 * progress)


LIMBS = ((11, 13, 15), (12, 14, 16), (23, 25, 27, 29, 31), (24, 26, 28, 30, 32), (23,), (24,))


def transform(poses, times, width, height, boundary, variant, rng):
    """Return transformed observations, capture times and original times for each observation.

    Image-plane similarities approximate distance changes. The original neutral prefix is untouched.
    """
    result = poses.copy()
    capture_times = times.copy()
    progress = ramp(times, boundary)
    active = times > boundary
    scale_target, lane_target = 1.0, 0.0
    if variant == "lane":
        lane_target = rng.choice([-1.0, 1.0]) * rng.uniform(0.04, 0.12)
    if variant == "stress_closer":
        scale_target = 1.16
    if variant == "stress_farther":
        scale_target = 0.84
    if variant == "stress_left":
        lane_target = -0.16
    if variant == "stress_right":
        lane_target = 0.16
    if variant == "stress_combined":
        scale_target = 1.12
        lane_target = 0.16
    scales = 1 + progress * (scale_target - 1)
    shifts = progress * lane_target
    if lane_target and variant in ("lane", "stress_combined"):
        # Smooth crossings through center and opposite lane, with a bounded speed.
        elapsed = np.maximum(times - boundary, 0.0)
        wave = np.sin(elapsed * np.pi / 2.5)
        shifts *= wave
    # Foot-plane anchor uses the neutral calibration only, never future action frames.
    neutral = poses[times < boundary]
    feet = neutral[:, [27, 28], 1]
    confidence = neutral[:, [27, 28], 3]
    usable = feet[(confidence >= 0.5) & np.isfinite(feet)]
    anchor_y = float(np.median(usable)) if len(usable) else 0.85
    xy = poses[:, :, :2].astype(np.float64)
    moved = xy.copy()
    moved[:, :, 0] = 0.5 + (xy[:, :, 0] - 0.5) * scales[:, None] + shifts[:, None]
    moved[:, :, 1] = anchor_y + (xy[:, :, 1] - anchor_y) * scales[:, None]
    result[active, :, :2] = moved[active]
    result[active, :, 2] *= scales[active, None]
    if variant == "mirror":
        # Anatomical permutation with reflection around the instantaneous pelvis.
        # A short transition prevents a discontinuity at the neutral boundary.
        mirrored = poses[:, SWAP].copy()
        center = poses[:, [23, 24], 0].mean(axis=1)
        mirrored[:, :, 0] = 2 * center[:, None] - mirrored[:, :, 0]
        weight = progress[:, None, None]
        result[active, :, :3] = ((1 - weight) * poses[:, :, :3] + weight * mirrored[:, :, :3])[
            active
        ]
        result[active, :, 3] = np.minimum(poses[:, :, 3], mirrored[:, :, 3])[active]
    if variant == "stress_occlusion":
        limb = LIMBS[int(rng.integers(len(LIMBS)))]
        phase = rng.uniform(0.3, 1.1)
        length = 0.55
        elapsed = times - boundary - phase
        hidden = (elapsed >= 0) & ((elapsed % 2.4) < length)
        result[np.ix_(hidden, limb, [3])] = 0
    if variant in ("stress_fps", "stress_combined"):
        # Irregular source-frame deletion; retain the full neutral prefix.
        keep = np.ones(len(times), dtype=bool)
        probability = 0.38
        keep[active] = rng.random(active.sum()) >= probability
        keep[0] = keep[-1] = True
        result, capture_times, times = result[keep], capture_times[keep], times[keep]
    outside = ((result[:, :, :2] < 0) | (result[:, :, :2] > 1)).any(axis=2)
    outside &= (capture_times > boundary)[:, None]
    result[:, :, 3][outside] = 0
    return result, capture_times, times


def extract(poses, times, source_times, width, height, boundary, intervals):
    """Run the deployment extractor on past-only 30 Hz samples."""
    grid, sampled = resample_past(times, poses, 30)
    source_index = np.searchsorted(times, grid, side="right") - 1
    mapped = source_times[source_index]
    # Continuous inverse time mapping for tempo, exact nominal grid for irregular capture.
    if not np.array_equal(times, source_times):
        mapped = np.interp(grid, times, source_times)
    else:
        mapped = grid.copy()
    calibration = Calibration.from_neutral(sampled[grid < boundary], width, height)
    extractor = FeatureExtractor(calibration, width, height)
    features, valid = [], []
    for time, frame in zip(grid, sampled):
        feature, ok = extractor.step(frame, float(time))
        features.append(feature)
        valid.append(ok and time >= boundary)
    labels = np.full((len(grid), 2), -1, dtype=np.int64)
    names = (("idle", "run"), ("none", "jump", "crouch"))
    for interval in intervals:
        selected = (mapped >= interval["start"]) & (mapped < interval["end"])
        for head, key in enumerate(("locomotion", "maneuver")):
            if interval.get(key) is not None:
                labels[selected, head] = names[head].index(interval[key])
    return dict(
        features=np.asarray(features),
        valid=np.asarray(valid),
        times=grid,
        labels=labels,
        source_times=mapped,
    )


def build(manifest_path, output):
    manifest = read_manifest(manifest_path)
    sources = [r for r in manifest["records"] if r["split"] == "train"]
    if manifest.get("learn_lateral", True) or len({r["subject"] for r in sources}) != 5:
        raise ValueError("Expected five guided training participants without lane labels")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be new or empty")
    output.mkdir(parents=True, exist_ok=True)

    for record in sources:
        with np.load(record["pose_path"], allow_pickle=False) as archive:
            times, poses = resample_past(archive["timestamps"], archive["landmarks"], 30)
            width, height = int(archive["width"]), int(archive["height"])
        intervals = read_annotations(record["annotations_path"], False)
        boundary = record["calibration_end"]
        clean = extract(poses, times, times, width, height, boundary, intervals)

        for variant in VARIANTS:
            rng = seeded_rng(
                STRESS_SEED if variant in STRESS else TRAIN_SEED, record["id"], variant
            )
            transformed, captured, original = transform(
                poses, times, width, height, boundary, variant, rng
            )
            result = (
                clean
                if variant == "clean"
                else extract(transformed, captured, original, width, height, boundary, intervals)
            )
            if not np.array_equal(transformed[captured <= boundary], poses[times <= boundary]):
                raise ValueError("Neutral prefix changed")
            with (output / f"{record['id']}.{variant}.npz").open("xb") as stream:
                np.savez_compressed(stream, **result)
