"""Load a portable ensemble of standard motion classifiers and average logits."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from .data import Standardizer
from .features import FEATURE_DIM, FEATURE_VERSION
from .models import MotionModel
from .data import WINDOW, digest
import argparse, hashlib, json
from .features import leg_feature_mask

FORMAT = "motion-input-ensemble-v1"


class MotionEnsemble(nn.Module):
    """Members receive identical standardized causal windows."""

    def __init__(self, members):
        super().__init__()
        if not members:
            raise ValueError("An ensemble requires at least one member")
        self.members = nn.ModuleList(members)
        self.labels = members[0].labels
        if any(member.labels != self.labels for member in members):
            raise ValueError("Member vocabularies differ")

    def forward(self, x):
        outputs = [member(x) for member in self.members]
        return {
            head: torch.stack([output[head] for output in outputs]).mean(0) for head in self.labels
        }

    def predict_last(self, x):
        return {head: logits[:, -1] for head, logits in self(x).items()}


def load_ensemble(path, device="cpu"):
    """Load one portable file containing member weights, configs and shared scaler."""
    artifact = torch.load(Path(path), map_location="cpu", weights_only=True)
    # Jedna mreža i ansambl dijele isti postupak evaluacije prozora.
    if "state_dict" in artifact and "training_subjects" in artifact["metadata"]:
        artifact = dict(artifact, format=FORMAT, members=[artifact])
    if (
        artifact.get("format") != FORMAT
        or artifact["metadata"]["feature_version"] != FEATURE_VERSION
    ):
        raise ValueError("Unsupported motion ensemble format or features")
    # Stariji paketi opisuju kalibraciju parametrima, bez javnog naziva varijante.
    metadata = artifact["metadata"]
    if metadata.get("experiment") not in ("static", "dynamic", "recovery", "baseline"):
        metadata["experiment"] = "dynamic" if metadata.get("scale_preprocessing") else "static"
    scaler = Standardizer(**artifact["standardizer"])
    if (
        scaler.mean.shape != (FEATURE_DIM,)
        or scaler.scale.shape != (FEATURE_DIM,)
        or not np.isfinite(scaler.mean).all()
        or not np.isfinite(scaler.scale).all()
        or (scaler.scale <= 0).any()
    ):
        raise ValueError("Invalid ensemble standardizer")
    members = []
    for entry in artifact["members"]:
        model = MotionModel(**entry["model_config"])
        model.load_state_dict(entry["state_dict"])
        members.append(model)
    ensemble = MotionEnsemble(members).to(device).eval()
    return ensemble, scaler, artifact["metadata"]


def pack(checkpoints, output):
    if output.exists() or len(checkpoints) != 3:
        raise ValueError("Provide three checkpoints and a new output file")
    members, hashes, identity = [], {}, None
    for path in checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        metadata = checkpoint["metadata"]
        seed = metadata["seed"]
        config = checkpoint["model_config"]
        if (
            config["kind"] != "tcn"
            or not config["legs_only_run"]
            or not config["run_relative"]
            or config["learn_lateral"]
        ):
            raise ValueError("Unsupported TCN configuration")
        current = (
            checkpoint["epoch"],
            config,
            checkpoint["standardizer"],
            metadata["experiment"],
            metadata["training_subjects"],
            metadata.get("held_subject"),
        )
        if identity is not None and current != identity:
            raise ValueError("Members differ in epoch, configuration, scaler or training subjects")
        if str(seed) in hashes:
            raise ValueError("Duplicate seed")
        identity = current
        members.append(dict(seed=seed, model_config=config, state_dict=checkpoint["state_dict"]))
        hashes[str(seed)] = digest(path)
    epoch, _, scaler, experiment, subjects, held = identity
    labels = {"locomotion": ("idle", "run"), "maneuver": ("none", "jump", "crouch")}
    metadata = dict(
        feature_version=FEATURE_VERSION,
        sample_hz=30,
        config=dict(window=WINDOW),
        labels=labels,
        experiment=experiment,
        training_subjects=subjects,
        held_subject=held,
        seeds=[member["seed"] for member in members],
        epoch=epoch,
        member_sha256=hashes,
        scale_preprocessing=checkpoint["metadata"].get("scale_preprocessing"),
        aggregation="Equal mean of raw logits",
    )
    with output.open("xb") as stream:
        torch.save(
            dict(format=FORMAT, members=members, standardizer=scaler, metadata=metadata), stream
        )
    return digest(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["format"] != "motion-input-ensemble-v1":
        raise ValueError("Expected a reference ensemble")
    if not checkpoint["metadata"].get("scale_preprocessing"):
        parser.error("Windows requires dynamic calibration")
    members = []
    for member in checkpoint["members"]:
        config = member["model_config"]
        if (
            config["kind"] != "tcn"
            or not config["legs_only_run"]
            or not config["run_relative"]
            or config["learn_lateral"]
        ):
            raise ValueError("Unsupported reference model configuration")
        members.append(
            {
                "config": config,
                "weights": {
                    name: tensor.flatten().tolist() for name, tensor in member["state_dict"].items()
                },
            }
        )
    payload = {
        "format": "motion-reference-tcn-js-v1",
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "sample_hz": checkpoint["metadata"]["sample_hz"],
        "window": checkpoint["metadata"]["config"]["window"],
        "labels": checkpoint["metadata"]["labels"],
        "mean": checkpoint["standardizer"]["mean"],
        "scale": checkpoint["standardizer"]["scale"],
        "leg_mask": leg_feature_mask(True).astype(int).tolist(),
        "members": members,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(payload, output, separators=(",", ":"), allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
