"""Small causal models; forward input is [batch, time, feature]."""

import torch
from torch import nn
from torch.nn import functional as F
from .features import FEATURE_DIM, leg_feature_mask

LOCOMOTION = ("idle", "run")
MANEUVERS = ("none", "jump", "crouch", "lateral")


def action_labels(learn_lateral=True):
    return {"locomotion": LOCOMOTION, "maneuver": MANEUVERS if learn_lateral else MANEUVERS[:-1]}


class CausalBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.padding = 2 * dilation
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(F.relu(self.conv(F.pad(x, (self.padding, 0)))))


class MotionModel(nn.Module):
    def __init__(
        self,
        input_dim,
        kind="tcn",
        channels=32,
        dropout=0.1,
        learn_lateral=True,
        legs_only_run=False,
        run_relative=False,
    ):
        super().__init__()
        if kind not in ("tcn", "gru"):
            raise ValueError("Expected tcn or gru")
        self.config = dict(
            input_dim=input_dim,
            kind=kind,
            channels=channels,
            dropout=dropout,
            learn_lateral=learn_lateral,
            legs_only_run=legs_only_run,
            run_relative=run_relative,
        )
        self.labels = action_labels(learn_lateral)
        self.kind = kind
        if legs_only_run and input_dim != FEATURE_DIM:
            raise ValueError("Leg-only running requires camera pose features")
        if run_relative and not legs_only_run:
            raise ValueError("Relative running features require legs_only_run")
        mask = torch.from_numpy(leg_feature_mask(run_relative)) if legs_only_run else None
        self.register_buffer("leg_mask", mask, persistent=False)
        self.projection = nn.Linear(input_dim, channels)
        if kind == "tcn":
            self.encoder = nn.Sequential(*(CausalBlock(channels, d, dropout) for d in (1, 2, 4)))
        else:
            self.encoder = nn.GRU(channels, channels, batch_first=True)
        self.locomotion = nn.Linear(channels, len(LOCOMOTION))
        self.maneuver = nn.Linear(channels, len(self.labels["maneuver"]))

    def encode(self, x):
        x = F.relu(self.projection(x))
        if self.kind == "tcn":
            x = self.encoder(x.transpose(1, 2)).transpose(1, 2)
        else:
            x, _ = self.encoder(x)
        return x

    def forward(self, x):
        encoded = self.encode(x)
        # Trčanje procjenjujemo iz nogu, dok skok i čučanj koriste cijelo tijelo.
        locomotion = encoded if self.leg_mask is None else self.encode(x * self.leg_mask)
        return {"locomotion": self.locomotion(locomotion), "maneuver": self.maneuver(encoded)}

    def predict_last(self, x):
        return {name: logits[:, -1] for name, logits in self(x).items()}


class LinearCausalBlock(CausalBlock):
    """Use three shifted feature slices with the existing convolution weights."""

    def forward(self, x):
        dilation = self.conv.dilation[0]
        padded = F.pad(x.transpose(1, 2), (0, 0, self.padding, 0))
        length = x.shape[2]
        context = torch.cat(
            (
                padded[:, :length],
                padded[:, dilation : dilation + length],
                padded[:, 2 * dilation : 2 * dilation + length],
            ),
            dim=-1,
        )
        weights = self.conv.weight.permute(0, 2, 1).reshape(self.conv.out_channels, -1)
        output = F.linear(context, weights, self.conv.bias).transpose(1, 2)
        return x + self.dropout(F.relu(output))


class LinearTCN(MotionModel):
    """State dictionaries remain compatible with the standard MotionModel TCN."""

    def __init__(self, **config):
        if config.get("kind", "tcn") != "tcn":
            raise ValueError("LinearTCN requires the TCN configuration")
        config["kind"] = "tcn"
        super().__init__(**config)
        channels = self.config["channels"]
        dropout = self.config["dropout"]
        replacement = nn.Sequential(*(LinearCausalBlock(channels, d, dropout) for d in (1, 2, 4)))
        replacement.load_state_dict(self.encoder.state_dict())
        self.encoder = replacement


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
