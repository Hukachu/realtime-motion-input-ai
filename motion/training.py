import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .data import MotionWindows, Standardizer, load_record, read_manifest
from .features import FEATURE_DIM, FEATURE_VERSION
from .models import MotionModel, action_labels, parameter_count
from .data import WINDOW


@dataclass
class TrainConfig:
    kind: str = "tcn"
    channels: int = 32
    dropout: float = 0.1
    window: int = 16
    stride: int = 2
    batch_size: int = 64
    epochs: int = 50
    patience: int = 8
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    seed: int = 42
    device: str = "auto"
    balance_classes: bool = False
    legs_only_run: bool = False
    run_relative: bool = False


def choose_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this PyTorch installation")
    return torch.device(name)


def classification_metrics(matrix, names):
    matrix = np.asarray(matrix, dtype=np.int64)
    rows = []
    for i, name in enumerate(names):
        tp = int(matrix[i, i])
        precision = tp / max(int(matrix[:, i].sum()), 1)
        recall = tp / max(int(matrix[i].sum()), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        rows.append(
            dict(
                label=name, support=int(matrix[i].sum()), precision=precision, recall=recall, f1=f1
            )
        )
    return {
        "confusion_matrix": matrix.tolist(),
        "per_class": rows,
        "macro_f1": float(np.mean([r["f1"] for r in rows])),
        "accuracy": float(np.trace(matrix) / max(matrix.sum(), 1)),
        "missing_classes": [r["label"] for r in rows if r["support"] == 0],
    }


def training_class_weights(dataset, labels, device):
    weights = {}
    for index, (head, names) in enumerate(labels.items()):
        targets = [dataset.records[record]["labels"][end, index] for record, end in dataset.indices]
        counts = np.bincount([target for target in targets if target >= 0], minlength=len(names))
        frequencies = counts / counts.sum()
        weights[head] = torch.as_tensor(frequencies**-0.5, dtype=torch.float32, device=device)
        weights[head] /= (weights[head] * torch.as_tensor(frequencies, device=device)).sum()
    return weights


def run_epoch(model, loader, device, optimizer=None, class_weights=None):
    model.train(optimizer is not None)
    matrices = [
        np.zeros((len(names), len(names)), dtype=np.int64) for names in model.labels.values()
    ]
    loss_sums, label_counts = [0.0, 0.0], [0, 0]
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            output = model.predict_last(x)
            losses = []
            for i, head in enumerate(model.labels):
                mask = y[:, i] >= 0
                if not mask.any():
                    continue
                logits, target = output[head][mask], y[mask, i]
                weights = class_weights[head] if class_weights else None
                loss = (
                    F.cross_entropy(logits, target, weight=weights, reduction="sum")
                    / target.numel()
                )
                losses.append(loss)
                count = int(mask.sum().item())
                label_counts[i] += count
                loss_sums[i] += loss.item() * count
                pred = logits.argmax(dim=-1).detach().cpu().numpy()
                truth = target.detach().cpu().numpy()
                np.add.at(matrices[i], (truth, pred), 1)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                sum(losses).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
    report = {
        head: classification_metrics(matrix, names)
        for head, matrix, names in zip(model.labels, matrices, model.labels.values())
    }
    report["loss"] = sum(s / n for s, n in zip(loss_sums, label_counts) if n)
    return report


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def train_baseline(manifest_path, output_dir, config):
    if min(config.epochs, config.patience, config.batch_size, config.window, config.stride) < 1:
        raise ValueError("Training counts must be positive")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = choose_device(config.device)
    manifest = read_manifest(manifest_path)
    if not config.run_relative and any(
        record.get("scale_only_prefix") for record in manifest["records"]
    ):
        raise ValueError("Scale-only prefixes require relative running features")
    partitions = {
        s: [
            load_record(r, manifest.get("sample_hz", 30))
            for r in manifest["records"]
            if r["split"] == s
        ]
        for s in ("train", "val")
    }
    if not all(partitions.values()):
        raise ValueError("Training requires nonempty person-disjoint train and val splits")
    # Validacijski snimci utiču na izbor epohe, ali ne i na skalu obilježja.
    standardizer = Standardizer.fit(partitions["train"])
    datasets = {
        s: MotionWindows(rows, standardizer, config.window, config.stride if s == "train" else 1)
        for s, rows in partitions.items()
    }
    learn_lateral = manifest.get("learn_lateral", True)
    labels = action_labels(learn_lateral)
    # Both tasks must be genuinely supervised; never silently ship an untrained head.
    for split, dataset in datasets.items():
        for i, names in enumerate(labels.values()):
            present = {int(dataset.records[ri]["labels"][end, i]) for ri, end in dataset.indices}
            missing = [name for label, name in enumerate(names) if label not in present]
            if missing:
                raise ValueError(f"{split} lacks classes for head {i}: {missing}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True)
    if (output_dir / "best.pt").exists():
        raise ValueError("Use a new run directory; refusing to overwrite an existing checkpoint")
    model = MotionModel(
        FEATURE_DIM,
        config.kind,
        config.channels,
        config.dropout,
        learn_lateral=learn_lateral,
        legs_only_run=config.legs_only_run,
        run_relative=config.run_relative,
    ).to(device)
    class_weights = (
        training_class_weights(datasets["train"], labels, device)
        if config.balance_classes
        else None
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(config.seed)
    loaders = {
        s: DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=s == "train",
            generator=generator,
            num_workers=0,
        )
        for s, ds in datasets.items()
    }
    best_loss, stale, history = float("inf"), 0, []
    metadata = {
        "training_subjects": sorted({r["subject"] for r in partitions["train"]}),
        "experiment": "baseline",
        "config": asdict(config),
        "feature_version": FEATURE_VERSION,
        "sample_hz": manifest.get("sample_hz", 30),
        "parameters": parameter_count(model),
        "device": str(device),
        "torch": str(torch.__version__),
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "split_record_ids": {s: [r["id"] for r in rows] for s, rows in partitions.items()},
        "labels": labels,
        "status": "experimental; classifier metrics do not establish gameplay performance",
    }
    if class_weights:
        metadata["class_weights"] = {
            head: weights.tolist() for head, weights in class_weights.items()
        }
    save_json(output_dir / "run.json", metadata)
    for epoch in range(config.epochs):
        train_report = run_epoch(model, loaders["train"], device, optimizer, class_weights)
        val_report = run_epoch(model, loaders["val"], device, class_weights=class_weights)
        history.append({"epoch": epoch + 1, "train": train_report, "val": val_report})
        save_json(output_dir / "history.json", history)
        print(
            f"epoch={epoch + 1} train_loss={train_report['loss']:.4f} val_loss={val_report['loss']:.4f}",
            flush=True,
        )
        if val_report["loss"] < best_loss:
            best_loss, stale = val_report["loss"], 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_config": model.config,
                    "standardizer": standardizer.state(),
                    "metadata": metadata,
                    "epoch": epoch + 1,
                },
                output_dir / "best.pt",
            )
        else:
            stale += 1
            if stale >= config.patience:
                break
    return metadata


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def read_cache(directory, record):
    prefix = directory / record["id"]
    with np.load(prefix.with_suffix(".meta.npz"), allow_pickle=False) as archive:
        metadata = {key: archive[key] for key in archive.files}
    return prefix.with_suffix(".windows.npy"), metadata


def fit_scaler(directory, records):
    features = np.concatenate(
        [
            np.load((directory / record["id"]).with_suffix(".fit.npy"), allow_pickle=False)
            for record in records
        ]
    )
    return Standardizer(features.mean(axis=0), np.maximum(features.std(axis=0), 0.05))


def load_bundle(directory, records, scaler, device):
    arrays, metadata = [], []
    for record in records:
        path, info = read_cache(directory, record)
        arrays.append(scaler.transform(np.load(path, allow_pickle=False)))
        metadata.append(info)
    features = torch.from_numpy(np.concatenate(arrays)).to(device)
    fields = {key: np.concatenate([info[key] for info in metadata]) for key in metadata[0]}
    return features, fields


class WeightDataset:
    """Adapter for the existing endpoint-count class-weight calculation."""

    def __init__(self, targets):
        self.records = [{"labels": targets}]
        self.indices = [(0, index) for index in range(len(targets))]


class MotionSampler:
    def __init__(self, size, seed):
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.order = self.rng.permutation(size)
        self.position = 0
        self.exposures = 0

    def take(self, count):
        selected = []
        for _ in range(count):
            if self.position == self.size:
                self.order = self.rng.permutation(self.size)
                self.position = 0
            selected.append(self.order[self.position])
            self.position += 1
        self.exposures += count
        return selected


def supervised_loss(logits, targets, weights):
    losses = []
    for column, head in enumerate(("locomotion", "maneuver")):
        known = targets[:, column] >= 0
        if not known.any():
            continue
        scores, truth = logits[head][known], targets[known, column]
        loss = F.cross_entropy(scores, truth, weight=weights[head], reduction="none")
        losses.append(loss.mean())
    if not losses:
        raise ValueError("Batch has no known targets")
    return sum(losses)


def nearest_indices(source_times, targets):
    """Find the nearest source timestamp without extrapolating across gaps."""
    right = np.searchsorted(source_times, targets).clip(0, len(source_times) - 1)
    left = (right - 1).clip(0)
    return np.where(
        abs(source_times[left] - targets) <= abs(source_times[right] - targets), left, right
    )


def aligned_variant(path, metadata, scaler, calibration_end, device):
    """Align transformed causal windows to the original labeled endpoints."""
    with np.load(path, allow_pickle=False) as archive:
        features = archive["features"]
        valid = archive["valid"].astype(bool)
        times = archive["times"]
        labels = archive["labels"]
        source_times = archive["source_times"]
    if not len(source_times) or np.any(np.diff(source_times) < 0):
        raise ValueError(f"Nonmonotonic source time in {path}")
    targets = metadata["endpoint_time"]
    ends = nearest_indices(source_times, targets)
    starts = ends - WINDOW + 1
    safe_starts = starts.clip(0)
    invalid_count = np.concatenate(([0], np.cumsum(~valid)))
    valid_count = WINDOW - (invalid_count[ends + 1] - invalid_count[safe_starts])
    supported = (
        (starts >= 0)
        & (source_times[safe_starts] >= calibration_end)
        & valid[ends]
        & (valid_count >= 0.8 * WINDOW)
        & (abs(source_times[ends] - targets) <= 1 / 60 + 1e-6)
    )
    # Preskoči transformaciju ako se vremenskim poravnanjem promijeni ciljna klasa.
    truth = metadata["y"]
    supported &= np.all((truth < 0) | (labels[ends] == truth), axis=1)
    indices = (safe_starts[:, None] + np.arange(WINDOW)).clip(0, len(times) - 1)
    windows = scaler.transform(features[indices])
    return torch.from_numpy(windows).to(device), supported


def variant_bundle(pose_cache, records, cache, variant, scaler, device):
    tensors, masks = [], []
    for record in records:
        _, metadata = read_cache(cache, record)
        path = pose_cache / f"{record['id']}.{variant}.npz"
        features, supported = aligned_variant(
            path, metadata, scaler, record["calibration_end"], device
        )
        tensors.append(features)
        masks.append(supported)
    return torch.cat(tensors), torch.from_numpy(np.concatenate(masks)).to(device)
