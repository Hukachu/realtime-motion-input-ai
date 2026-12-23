"""Fit the recovery, static or dynamic ensemble on training subjects, optionally holding out one person per fold."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
from time import perf_counter

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from motion.features import FEATURE_DIM, FEATURE_VERSION
from motion.training import TrainConfig, training_class_weights
from motion.models import LinearTCN
from motion.training import (
    WeightDataset,
    MotionSampler,
    fit_scaler,
    load_bundle,
    supervised_loss,
    synchronize,
    variant_bundle,
)
from motion.data import WINDOW, digest, write_json
from motion.ensemble import pack

SEEDS = (42, 43, 44)
VARIANTS = ("lane", "mirror")


def augment_batch(x, indices, augmentation, probability, generator):
    """Keep the original sample when its selected transform lacks support."""
    batch = x[indices]
    if not augmentation:
        return batch, 0
    count = 0
    apply = torch.rand(len(indices), generator=generator, device=x.device) < probability
    selection = torch.randint(
        len(augmentation), (len(indices),), generator=generator, device=x.device
    )
    for variant_index, (augmented, supported) in enumerate(augmentation):
        choose = apply & (selection == variant_index) & supported[indices]
        batch = torch.where(choose[:, None, None], augmented[indices], batch)
        count += choose.sum()
    return batch, count


def fit(args, records, seed, device, held=None):
    # Osoba iz validacijskog preklopa ne smije uticati ni na srednju vrijednost obilježja.
    scaler = fit_scaler(args.cache, records)
    x, fields = load_bundle(args.cache, records, scaler, device)
    # Raniji ansambl koristi samo primjere ustajanja, bez promjene položaja u kadru.
    variants = () if args.domain == "recovery" else VARIANTS
    augmentation = [
        variant_bundle(args.cache / "poses", records, args.cache, variant, scaler, device)
        for variant in variants
    ]
    motion_dir = args.cache / "motion"
    motion = json.loads((motion_dir / "cache.json").read_text(encoding="utf-8"))
    motion_x, labels = load_bundle(motion_dir, motion["records"], scaler, device)
    motion_y = torch.from_numpy(labels["y"]).to(device)
    sampler = MotionSampler(len(motion_x), seed + 1000)
    y = torch.from_numpy(fields["y"]).to(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config = TrainConfig(
        kind="tcn",
        epochs=2,
        stride=1,
        seed=seed,
        balance_classes=True,
        legs_only_run=True,
        run_relative=True,
        device=str(device),
    )
    model = LinearTCN(
        input_dim=FEATURE_DIM,
        kind="tcn",
        channels=config.channels,
        dropout=config.dropout,
        learn_lateral=False,
        legs_only_run=True,
        run_relative=True,
    ).to(device)
    weights = training_class_weights(WeightDataset(fields["y"]), model.labels, device)
    if not all(torch.isfinite(weight).all() for weight in weights.values()):
        raise ValueError("Training data lacks a required class")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    order_generator = torch.Generator().manual_seed(seed)
    augmentation_generator = torch.Generator(device=device).manual_seed(seed + 2000)
    probability = 0.4 if variants else 0.0
    run = args.output / f"seed_{seed}"
    run.mkdir()
    metadata = dict(
        experiment=args.domain,
        seed=seed,
        held_subject=held,
        training_subjects=[record["subject"] for record in records],
        variants=variants,
        probability=probability,
        auxiliary_batch=16,
        config=asdict(config),
        cache_sha256=digest(args.cache / "cache.json"),
        feature_version=FEATURE_VERSION,
    )
    if args.domain == "dynamic":
        metadata["scale_preprocessing"] = dict(
            measurements=["torso_length", "shoulder_width", "hip_width"],
            ema_alpha=0.05,
            ratio_limits=[0.75, 1.30],
            missing="Hold previous ratio",
        )
    write_json(run / "run.json", metadata)
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        synchronize(device)
        started = perf_counter()
        order = torch.randperm(len(x), generator=order_generator).to(device)
        losses = []
        replaced = torch.zeros((), device=device, dtype=torch.long)
        for step, indices in enumerate(order.split(config.batch_size)):
            torch.manual_seed(seed + (epoch - 1) * 10000 + step)
            batch, count = augment_batch(
                x, indices, augmentation, probability, augmentation_generator
            )
            replaced += count
            loss = supervised_loss(model.predict_last(batch), y[indices], weights)
            # Šesnaest pomoćnih prozora ima četvrtinu težine pune grupe od 64.
            selected = sampler.take(16)
            motion_loss = supervised_loss(
                model.predict_last(motion_x[selected]), motion_y[selected], weights
            )
            loss = (loss + 0.25 * motion_loss) / 1.25
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.detach())
        synchronize(device)
        seconds = perf_counter() - started
        checkpoint = run / f"epoch{epoch:02}.pt"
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
        history.append(
            dict(
                epoch=epoch,
                train_seconds=seconds,
                real_exposures=len(x),
                replaced=int(replaced.cpu()),
                auxiliary_exposures=sampler.exposures,
                loss=float(torch.stack(losses).mean().cpu()),
                checkpoint_sha256=digest(checkpoint),
            )
        )
        print(f"{args.domain} seed={seed} epoch={epoch} train={seconds:.2f}s", flush=True)
    write_json(run / "history.json", history)

    return checkpoint


def train_ensemble(args, records, device, held=None):
    args.output.mkdir(parents=True)
    checkpoints = [fit(args, records, seed, device, held) for seed in SEEDS]
    output = args.output / "ensemble.pt"
    pack(checkpoints, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["static", "dynamic", "recovery"])
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cross-validate", action="store_true")
    args = parser.parse_args()
    if args.cross_validate and args.domain == "recovery":
        parser.error("Cross-validation requires static or dynamic pose variants")
    args.cache = args.root / args.domain.lower()
    info = json.loads((args.cache / "cache.json").read_text(encoding="utf-8"))
    records = info["records"]
    if (
        info["feature_version"] != FEATURE_VERSION
        or info["window"] != WINDOW
        or len(records) != 5
        or len({r["subject"] for r in records}) != 5
        or info.get("scale_mode", "static") != args.domain.lower()
    ):
        parser.error("Expected five distinct training subjects and matching features")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.cross_validate:
        train_ensemble(args, records, device)
        return
    from motion.evaluate import predict
    from motion.metrics import load_arrays, score

    root = args.output
    root.mkdir(parents=True)
    predictions = []
    for index, held in enumerate(records):
        args.output = root / f"fold_{index}"
        training = [r for r in records if r["subject"] != held["subject"]]
        ensemble = train_ensemble(args, training, device, held["subject"])
        predictions.append(predict(ensemble, args.cache, [held], args.output / "predictions.npz"))
    write_json(root / "metrics.json", score(load_arrays(predictions)))


if __name__ == "__main__":
    main()
