"""Exercise both recipes with generated landmarks and no local user files."""

import json
import sys
import numpy as np
import pytest
from motion import evaluate, prepare
from iterations import ensemble as train
from motion.dynamic import measurements, scale_ratios


def standing_pose():
    frame = np.zeros((33, 4), dtype=np.float32)
    frame[:, :2] = 0.5
    frame[:, 3] = 1
    for left, right, y in ((11, 12, 0.3), (23, 24, 0.5), (25, 26, 0.7), (27, 28, 0.9)):
        frame[left, :2], frame[right, :2] = [0.45, y], [0.55, y]
    return frame


def test_scale_holds_when_visibility_drops():
    frame = standing_pose()
    larger = frame.copy()
    larger[:, :2] *= 1.5
    missing = larger.copy()
    missing[11, 3] = 0
    ratios = scale_ratios(
        [frame, larger, missing], [0, 1, 2], 0.5, 640, 480, measurements(frame, 640, 480)
    )
    assert ratios.flatten() == pytest.approx([1, 1.015, 1.015])


def make_manifest(root, synthetic=False):
    rows = []
    for index in [7] if synthetic else range(6):
        name = f"fixture{index}"
        pose = root / (name + ".npz")
        times = np.arange(100) / 30
        frames = np.tile(standing_pose(), (len(times), 1, 1))
        frames[:, 0, 0] += index * 0.001
        np.savez(pose, landmarks=frames, timestamps=times, width=640, height=480)
        rows.append(
            dict(
                id=name,
                subject=name,
                source_group=name,
                source="fixture",
                rights_note="Original local procedural animation and original Blender rig; no external or participant assets.",
                split="val" if index == 5 else "train",
                synthetic=synthetic,
                synthetic_domain="rendered_mediapipe" if synthetic else None,
                pose_path=pose.name,
                annotations_path="synthetic.json" if synthetic else "labels.json",
                calibration_end=0.5,
            )
        )
    path = root / ("motion.json" if synthetic else "real.json")
    path.write_text(json.dumps(dict(records=rows, sample_hz=30, learn_lateral=False)))
    return path


def test_recipes(tmp_path, monkeypatch):
    labels = [
        dict(start=i, end=i + 1, locomotion="run" if i % 2 else "idle", maneuver=action)
        for i, action in enumerate(["none", "jump", "crouch", "none"])
    ]
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    (tmp_path / "synthetic.json").write_text(json.dumps(labels))
    real = make_manifest(tmp_path)
    motion = make_manifest(tmp_path, True)
    root = tmp_path / "cache"
    monkeypatch.setattr(sys, "argv", ["prepare", str(real), str(motion), str(root)])
    prepare.main()
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    for domain in ("static", "dynamic"):
        output = tmp_path / domain
        monkeypatch.setattr(sys, "argv", ["train", domain, str(root), str(output)])
        train.main()
        report = output / "metrics.json"
        monkeypatch.setattr(
            sys,
            "argv",
            ["evaluate", str(output / "ensemble.pt"), str(real), str(report), "--split", "val"],
        )
        evaluate.main()
        assert len(json.loads(report.read_text())["people"]) == 1
    from motion import ensemble as export
    import subprocess
    import shutil

    if shutil.which("node"):
        payload = tmp_path / "model.json"
        monkeypatch.setattr(
            sys, "argv", ["export", str(tmp_path / "dynamic" / "ensemble.pt"), str(payload)]
        )
        export.main()
        subprocess.run(["node", "desktop/test.mjs", str(payload)], check=True)
    folds = tmp_path / "folds"
    monkeypatch.setattr(sys, "argv", ["train", "static", str(root), str(folds), "--cross-validate"])
    train.main()
    assert len(json.loads((folds / "metrics.json").read_text())["people"]) == 5

    report = tmp_path / "stress"
    monkeypatch.setattr(sys, "argv", ["robustness", str(root / "static"), str(folds), str(report)])
    evaluate.robustness()
    assert len(json.loads((report / "paired.json").read_text())) == 7

    # Isti umjetni ulaz provjerava i ranije iteracije, bez otvaranja privatnih snimaka.
    from iterations import baseline, recovery

    for source in ("qevd", "guided"):
        monkeypatch.setattr(sys, "argv", ["baseline", source, str(real), str(tmp_path / source)])
        baseline.main()
        checkpoint = tmp_path / source / "tcn" / "best.pt"
        assert checkpoint.exists()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluate",
                str(checkpoint),
                str(real),
                str(tmp_path / f"{source}.json"),
                "--split",
                "val",
            ],
        )
        evaluate.main()
    aux = json.loads(motion.read_text())
    aux["records"][0][
        "rights_note"
    ] = "Original local procedural motion and Blender rig; no external or participant assets."
    motion.write_text(json.dumps(aux))
    monkeypatch.setattr(
        sys, "argv", ["recovery", str(real), str(motion), str(tmp_path / "comparison")]
    )
    recovery.main()
    monkeypatch.setattr(
        sys, "argv", ["prepare", str(real), str(motion), str(tmp_path / "earlier"), "--recovery"]
    )
    prepare.main()
    monkeypatch.setattr(
        sys, "argv", ["train", "recovery", str(tmp_path / "earlier"), str(tmp_path / "original")]
    )
    train.main()
    assert (tmp_path / "original" / "ensemble.pt").exists()


def test_person_cannot_cross_splits(tmp_path):
    from motion.data import read_manifest

    path = make_manifest(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["records"][-1]["subject"] = manifest["records"][0]["subject"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Split leakage"):
        read_manifest(path)
