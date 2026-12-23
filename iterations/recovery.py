"""Compare GRU and TCN at epochs one and five using rendered squat recoveries."""

import argparse
from dataclasses import asdict
from pathlib import Path
import random
from time import perf_counter
import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate
from motion.data import MotionWindows, Standardizer, load_record, read_manifest, digest, write_json
from motion.features import FEATURE_DIM, FEATURE_VERSION
from motion.models import LinearTCN, MotionModel, parameter_count, action_labels
from motion.training import (
    TrainConfig,
    run_epoch,
    training_class_weights,
    MotionSampler,
    supervised_loss,
    synchronize,
)

EPOCHS = 5
SNAPSHOTS = (1, 5)


def load_recovery(path, scaler, real_manifest):
    manifest = read_manifest(path)
    if manifest.get("learn_lateral", True) or manifest.get("sample_hz", 30) != 30:
        raise ValueError("Recovery vocabulary and sample rate must match")
    subjects = {r["subject"] for r in real_manifest["records"]}
    groups = {r["source_group"] for r in real_manifest["records"]}
    for record in manifest["records"]:
        if (
            record["split"] != "train"
            or not record.get("synthetic")
            or record.get("synthetic_domain") != "rendered_mediapipe"
            or record["subject"] in subjects
            or record["source_group"] in groups
            or record.get("rights_note")
            != "Original local procedural motion and Blender rig; no external or participant assets."
        ):
            raise ValueError("Expected separate original procedural train-only recovery data")
    return MotionWindows(
        [load_record(r, 30) for r in manifest["records"]], scaler, window=16, stride=1
    )


def train_run(
    kind, seed, manifest_path, scaler, training, validation, recovery, weights, output, device
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config = TrainConfig(
        kind=kind,
        epochs=EPOCHS,
        stride=1,
        seed=seed,
        balance_classes=True,
        legs_only_run=True,
        run_relative=True,
        device=str(device),
    )
    model_type = LinearTCN if kind == "tcn" else MotionModel
    model = model_type(
        input_dim=FEATURE_DIM, kind=kind, learn_lateral=False, legs_only_run=True, run_relative=True
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loader = DataLoader(
        training,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(validation, batch_size=config.batch_size)
    sampler = MotionSampler(len(recovery), seed + 1000)
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        config=asdict(config),
        feature_version=FEATURE_VERSION,
        sample_hz=30,
        parameters=parameter_count(model),
        device=str(device),
        torch=str(torch.__version__),
        manifest_sha256=digest(manifest_path),
        labels=model.labels,
        class_weights={head: value.tolist() for head, value in weights.items()},
        experiment="recovery",
        training_subjects=sorted({row["subject"] for row in training.records}),
    )
    write_json(output / "run.json", metadata)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        synchronize(device)
        started = perf_counter()
        losses = []
        for step, (x, y) in enumerate(loader):
            torch.manual_seed(seed + (epoch - 1) * 10000 + step)
            x, y = x.to(device), y.to(device)
            # Isti omjer stvarnih i sintetičkih prozora za obje arhitekture.
            loss = supervised_loss(model.predict_last(x), y, weights)
            aux_x, aux_y = default_collate([recovery[i] for i in sampler.take(16)])
            auxiliary = supervised_loss(
                model.predict_last(aux_x.to(device)), aux_y.to(device), weights
            )
            loss = (loss + 0.25 * auxiliary) / 1.25
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        synchronize(device)
        training_seconds = perf_counter() - started
        started = perf_counter()
        # Unweighted validation loss remains comparable across weighting arms.
        result = run_epoch(model, val_loader, device)
        synchronize(device)
        validation_seconds = perf_counter() - started
        entry = dict(
            epoch=epoch,
            training_loss=float(np.mean(losses)),
            validation=result,
            training_seconds=training_seconds,
            validation_seconds=validation_seconds,
        )
        if epoch in SNAPSHOTS:
            started = perf_counter()
            checkpoint = output / f"epoch{epoch:02}.pt"
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    model_config=model.config,
                    standardizer=scaler.state(),
                    metadata=metadata,
                    epoch=epoch,
                ),
                checkpoint,
            )
            entry.update(
                checkpoint_seconds=perf_counter() - started, checkpoint_sha256=digest(checkpoint)
            )
        history.append(entry)
        print(
            f"{kind} seed={seed} epoch={epoch} val_maneuver={result['maneuver']['macro_f1']:.3f}",
            flush=True,
        )
    write_json(output / "history.json", history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "recovery", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = read_manifest(args.manifest)
    if manifest.get("learn_lateral", True) or manifest.get("sample_hz", 30) != 30:
        parser.error("Expected 30 Hz and two output heads without lateral targets")

    def records(split):
        return [load_record(r, 30) for r in manifest["records"] if r["split"] == split]

    real = records("train")
    scaler = Standardizer.fit(real)
    training = MotionWindows(real, scaler, window=16, stride=1)
    validation = MotionWindows(records("val"), scaler, window=16, stride=1)
    recovery = load_recovery(args.recovery, scaler, manifest)
    weights = training_class_weights(training, action_labels(False), device)
    args.output.mkdir(parents=True)
    for seed in (42, 43):
        for kind in ("gru", "tcn"):
            train_run(
                kind,
                seed,
                args.manifest,
                scaler,
                training,
                validation,
                recovery,
                weights,
                args.output / f"{kind}_{seed}",
                device,
            )


if __name__ == "__main__":
    main()
