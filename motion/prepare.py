"""Prepare the two training domains from local, disjoint manifests."""

import argparse
from pathlib import Path
from motion.data import read_manifest
from motion import augment, data, dynamic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "motion", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--recovery",
        action="store_true",
        help="Prepare the earlier ensemble without pose augmentation",
    )
    args = parser.parse_args()
    real = read_manifest(args.manifest)["records"]
    motion = read_manifest(args.motion)["records"]
    for key in ("subject", "source_group", "pose_path", "annotations_path"):
        if {row[key] for row in real}.intersection(row[key] for row in motion):
            parser.error(f"synthetic motion overlaps the recording manifest: {key}")
    args.output.mkdir(parents=True)
    if args.recovery:
        cache = args.output / "recovery"
        data.build_cache(args.manifest, cache)
        data.build_motion_cache(args.motion, cache / "motion", recovery=True)
        return
    static = args.output / "static"
    data.build_cache(args.manifest, static)
    data.build_motion_cache(args.motion, static / "motion")
    augment.build(args.manifest, static / "poses")
    dynamic.build(
        args.manifest, static, static / "poses", args.motion, static / "motion", args.output
    )


if __name__ == "__main__":
    main()
