"""Optional PyTorch building blocks for a global, direct multi-horizon price model."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

HORIZONS = (7, 15, 30)
QUANTILES = (.1, .5, .9)


class MarketWindows(Dataset):
    """Each input is a single calendar-aligned series, split by origin and target dates."""

    def __init__(self, features: np.ndarray, observed_prices: np.ndarray, origins: np.ndarray,
                 target_end: int, lookback: int = 90):
        self.features = np.asarray(features, dtype=np.float32)
        self.prices = np.asarray(observed_prices, dtype=np.float32)
        if self.features.ndim != 2 or self.prices.shape != (len(self.features),):
            raise ValueError("Expected daily [time, features] and aligned [time] prices")
        if not np.isfinite(self.features).all():
            raise ValueError("Impute feature values and add missingness indicators before windowing")
        self.lookback = lookback
        self.origins = [
            origin for origin in origins
            if origin >= lookback - 1 and origin + max(HORIZONS) <= target_end
            and origin + max(HORIZONS) < len(self.prices)
            and np.isfinite(self.prices[origin + np.asarray(HORIZONS)]).any()
        ]

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, index: int):
        origin = self.origins[index]
        window = self.features[origin - self.lookback + 1 : origin + 1]
        targets = self.prices[origin + np.asarray(HORIZONS)]
        available = np.isfinite(targets)
        return torch.from_numpy(window), torch.from_numpy(np.where(available, targets, 0)), torch.from_numpy(available)


class RecurrentQuantiles(nn.Module):
    def __init__(self, feature_count: int, cell: str = "gru", hidden: int = 64):
        super().__init__()
        cells = {"lstm": nn.LSTM, "gru": nn.GRU}
        if cell not in cells:
            raise ValueError("Choose gru or lstm")
        self.encoder = cells[cell](feature_count, hidden, num_layers=2, dropout=.15, batch_first=True)
        self.head = nn.Linear(hidden, len(HORIZONS) * len(QUANTILES))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.encoder(features)
        raw = self.head(encoded[:, -1]).reshape(-1, len(HORIZONS), len(QUANTILES))
        median = raw[..., 1]
        return torch.stack((median - nn.functional.softplus(raw[..., 0]),
                            median, median + nn.functional.softplus(raw[..., 2])), dim=-1)


def pinball_loss(predictions: torch.Tensor, targets: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    quantiles = predictions.new_tensor(QUANTILES)
    errors = targets.unsqueeze(-1) - predictions
    errors = torch.maximum(quantiles * errors, (quantiles - 1) * errors)
    return errors.masked_fill(~observed.unsqueeze(-1), 0).sum() / (observed.sum().clamp(min=1) * len(QUANTILES))
