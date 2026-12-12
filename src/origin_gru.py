"""Train on one or more session windows.csv files with the same zone IDs."""
import argparse
import csv
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.forecasting import TrafficRNN


def load_windows(paths, zones=None):
    """Return (sample, minute, channel) histories, targets and ordered zone IDs.
    The final channel is always the independently measured intersection total.
    """
    histories, targets = [], []
    paths = [Path(p).resolve() for p in paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate session file")
    for path in paths:
        groups = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                origin = int(row["origin_s"])
                if origin % 60 or origin < 900 or int(row["target_end_s"]) != origin + 180:
                    raise ValueError(f"Invalid forecast interval in {path}")
                key = row["zone"]
                if (row["scope"], bool(key)) not in {("intersection", False), ("zone", True)}:
                    raise ValueError(f"Invalid scope in {path}")
                channels = groups.setdefault(origin, {})
                if key in channels:
                    raise ValueError(f"Duplicate channel at {path}:{origin}")
                values = [float(row[f"lag_{k}_min"]) for k in range(15, 0, -1)]
                values.append(float(row["target_mean_count"]))
                if not all(math.isfinite(v) and v >= 0 for v in values):
                    raise ValueError(f"Invalid count in {path}")
                channels[key] = values
        if not groups:
            raise ValueError(f"No valid windows in {path}")
        for origin in sorted(groups):
            channels = groups[origin]
            if zones is None:
                zones = sorted(k for k in channels if k)
            if not zones or set(channels) != set(zones) | {""}:
                raise ValueError(f"Inconsistent zone IDs at {path}:{origin}")
            matrix = torch.tensor([channels[k] for k in [*zones, ""]], dtype=torch.float32).T
            histories.append(matrix[:-1])
            targets.append(matrix[-1])
    if not histories:
        raise ValueError("Training requires session windows")
    return torch.stack(histories), torch.stack(targets), zones


class OriginGRU(nn.Module):
    def __init__(self, zones):
        super().__init__()
        self.zones = list(zones)
        n = len(zones) + 1
        self.network = TrafficRNN("GRU", input_dim=n, hidden_dim=32, num_layers=1,
                                  output_dim=n, dropout=0.)
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))

    def forward(self, history):
        if history.ndim != 3 or history.shape[1:] != (15, len(self.zones)+1):
            raise ValueError("Expected batch of 15 minutes, zones followed by intersection")
        return self.network((history-self.center)/self.scale) * self.scale + self.center

    def predict(self, history, zones):
        if list(zones) != self.zones:
            raise ValueError("Zone order differs from trained model")
        self.eval()
        with torch.inference_mode():
            return self(history).clamp_min(0)

    def save(self, path):
        with Path(path).open("xb") as stream:
            torch.save(dict(version=1, zones=self.zones, minute_s=60, history_steps=15,
                            horizon_s=180, state=self.state_dict()), stream)

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if (data["version"], data["minute_s"], data["history_steps"], data["horizon_s"]) != (1,60,15,180):
            raise ValueError("Unsupported forecast configuration")
        model = cls(data["zones"])
        model.load_state_dict(data["state"])
        return model.eval()


def train(paths, epochs=20, seed=42):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    x, y, zones = load_windows(paths)
    torch.manual_seed(seed)
    model = OriginGRU(zones)
    model.center.copy_(x.mean(dim=(0,1)))
    deviation = x.std(dim=(0,1), unbiased=False)
    model.scale.copy_(torch.where(deviation > 1e-6, deviation, 1.))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    batches = DataLoader(TensorDataset(x,y), batch_size=64, shuffle=True)
    for _ in range(epochs):
        for history, target in batches:
            optimizer.zero_grad()
            loss = ((model(history)-target)/model.scale).square().mean()
            loss.backward()
            optimizer.step()
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, type=Path, help="Training sessions only")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train(args.train, args.epochs).save(args.output)
