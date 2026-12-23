"""Evaluate an ensemble on cached windows from unseen participants."""

import json
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from motion.data import read_manifest
from motion.ensemble import load_ensemble
from motion.features import resample_past
from motion.data import cache_record, write_json
from motion.training import load_bundle, variant_bundle
from motion.dynamic import extract_dynamic, write_dynamic_record
from motion.metrics import ARRAYS, score
from .augment import STRESS


def predict(checkpoint, cache, records, output, variant=None):
    model, scaler, metadata = load_ensemble(checkpoint)
    if any(r["subject"] in metadata["training_subjects"] for r in records):
        raise ValueError("Evaluation participants overlap training")
    x, fields = load_bundle(cache, records, scaler, "cpu")
    if variant:
        x, supported = variant_bundle(cache / "poses", records, cache, variant, scaler, "cpu")
    arrays = {key: fields[key] for key in ARRAYS[:5]}
    with torch.inference_mode():
        batches = [model.predict_last(batch) for batch in x.split(512)]
    for head in model.labels:
        arrays["logits_" + head] = torch.cat([batch[head] for batch in batches]).numpy()
    if variant:
        arrays["supported"] = supported.numpy()
    with output.open("xb") as stream:
        np.savez(stream, **arrays)
    return output


def prepare_dynamic(record, cache, destination):
    with np.load(record["pose_path"], allow_pickle=False) as archive:
        times, poses = resample_past(archive["timestamps"], archive["landmarks"], 30)
        features, valid, _, _ = extract_dynamic(
            poses, times, int(archive["width"]), int(archive["height"]), record["calibration_end"]
        )
    write_dynamic_record(destination, cache, record, features, valid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    _, _, metadata = load_ensemble(args.checkpoint)
    manifest = read_manifest(args.manifest)
    records = [row for row in manifest["records"] if row["split"] == args.split]
    if not records or manifest.get("learn_lateral", True) or manifest.get("sample_hz", 30) != 30:
        parser.error("Expected labeled 30 Hz records without lateral targets")
    subjects = sorted({row["subject"] for row in records})
    if set(subjects).intersection(metadata["training_subjects"]):
        parser.error("Evaluation participants overlap training")
    with TemporaryDirectory() as folder:
        cache = Path(folder)
        target = cache
        if metadata["experiment"] == "dynamic":
            target = cache / "dynamic"
            target.mkdir()
        elif metadata["experiment"] not in ("static", "recovery", "baseline"):
            parser.error("Expected static or dynamic")
        for index, row in enumerate(records):
            cache_record(row, index, subjects.index(row["subject"]), cache)
            if target != cache:
                prepare_dynamic(row, cache, target)
        path = predict(args.checkpoint, target, records, cache / "predictions.npz")
        with np.load(path, allow_pickle=False) as arrays:
            write_json(args.output, score(arrays))


def paired_scores(fold, cache, record, variant, output):
    _, _, metadata = load_ensemble(fold / "ensemble.pt")
    if (
        metadata["held_subject"] != record["subject"]
        or metadata["experiment"].lower() != cache.name
    ):
        raise ValueError("Fold participant or calibration domain does not match")
    path = predict(fold / "ensemble.pt", cache, [record], output, variant)
    with (
        np.load(path, allow_pickle=False) as changed,
        np.load(fold / "predictions.npz", allow_pickle=False) as clean,
    ):
        for key in ("record_index", "person_index", "endpoint_index", "endpoint_time", "y"):
            if not np.array_equal(changed[key], clean[key]):
                raise ValueError("Mismatched held-out windows")
        mask = changed["supported"]
        if not mask.any():
            raise ValueError(f"No supported windows for {variant}")

        def masked_q(arrays):
            return score({key: arrays[key][mask] for key in clean.files})["mean_q"]

        baseline, perturbed = masked_q(clean), masked_q(changed)
        return dict(
            clean=baseline,
            changed=perturbed,
            drop=baseline - perturbed,
            coverage=float(mask.mean()),
        )


def robustness():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "folds", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    records = json.loads((args.cache / "cache.json").read_text(encoding="utf-8"))["records"]
    args.output.mkdir(parents=True)
    report = {}
    for variant in STRESS:
        rows = [
            paired_scores(
                args.folds / f"fold_{i}",
                args.cache,
                record,
                variant,
                args.output / f"{variant}_{i}.npz",
            )
            for i, record in enumerate(records)
        ]
        report[variant] = dict(
            people=rows, mean={key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
        )
    write_json(args.output / "paired.json", report)


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["stress"]:
        del sys.argv[1]
        robustness()
    else:
        main()
