"""Train a public TCN or compare TCN and GRU on participant-disjoint recordings."""

import argparse
from pathlib import Path
import torch
from motion.training import TrainConfig, train_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("qevd", "guided"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    guided = args.source == "guided"
    # Samo kod vlastitih snimaka izdvajamo relativno kretanje nogu za prvi izlaz.
    for kind in ("tcn", "gru") if guided else ("tcn",):
        config = TrainConfig(
            kind=kind, stride=1, balance_classes=True, legs_only_run=guided, run_relative=guided
        )
        train_baseline(args.manifest, args.output / kind, config)


if __name__ == "__main__":
    main()
