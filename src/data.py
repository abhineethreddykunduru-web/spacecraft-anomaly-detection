"""Data loading, scaling and windowing for SMAP/MSL telemetry.

Each channel file is a .npy array of shape (timesteps, inputs):
column 0 is the telemetry value, the remaining columns are one-hot
encoded commands sent to the spacecraft (24 for SMAP, 54 for MSL).
Values in the release are pre-scaled to (-1, 1) by the original
authors using test-set min/max -- that is a property of the public
release, noted as a limitation in the README. On top of that, this
project standardises the telemetry column using *training* mean/std
only; command columns are left as 0/1.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
WINDOW = 250


@dataclass
class Channel:
    chan_id: str
    spacecraft: str
    anomaly_sequences: list[list[int]]
    classes: list[str]
    num_values: int
    train: np.ndarray
    test: np.ndarray
    tele_mean: float
    tele_std: float  # scaling std: max(raw train std, 0.05), see load_channel
    tele_std_raw: float  # exact training std, used by the z-score baseline

    @property
    def n_inputs(self) -> int:
        return int(self.train.shape[1])


def load_labels() -> pd.DataFrame:
    path = DATA_DIR / "labeled_anomalies.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- run: python src/download_data.py")
    return pd.read_csv(path)


def load_channel(row: pd.Series) -> Channel:
    chan = str(row["chan_id"])
    train = np.load(DATA_DIR / "train" / f"{chan}.npy").astype(np.float32)
    test = np.load(DATA_DIR / "test" / f"{chan}.npy").astype(np.float32)
    seqs = ast.literal_eval(str(row["anomaly_sequences"]))
    # NOTE: in the released CSV the class column is unquoted, e.g.
    # "[contextual, point]" -- ast.literal_eval cannot parse that.
    raw_class = str(row.get("class", ""))
    classes = [c.strip().strip("'\"") for c in raw_class.strip().strip("[]").split(",") if c.strip()]
    # class list should align with anomaly_sequences; pad defensively.
    classes = [str(c) for c in classes] + ["unknown"] * max(0, len(seqs) - len(classes))
    tele_mean = float(train[:, 0].mean())
    tele_std_raw = float(train[:, 0].std())
    # Several channels are (near-)constant in training (std ~ 0) and
    # then move in test. Dividing by a near-zero std would explode
    # the scaled inputs, so the scaling std is floored at 0.05.
    # The baseline still uses the exact raw training std.
    tele_std = max(tele_std_raw, 0.05)
    return Channel(
        chan_id=chan,
        spacecraft=str(row["spacecraft"]),
        anomaly_sequences=[[int(a), int(b)] for a, b in seqs],
        classes=classes[: len(seqs)],
        num_values=int(row["num_values"]),
        train=train,
        test=test,
        tele_mean=tele_mean,
        tele_std=tele_std,
        tele_std_raw=tele_std_raw,
    )


def scale(channel: Channel, arr: np.ndarray) -> np.ndarray:
    """Standardise telemetry column with training stats; keep commands 0/1.

    Scaled telemetry is clipped to [-10, 10]: a few test streams
    contain extreme values (e.g. M-6 reaches ~258 while its training
    stream is constant), and unclipped inputs would saturate the LSTM.
    """
    out = arr.astype(np.float32, copy=True)
    out[:, 0] = np.clip((out[:, 0] - channel.tele_mean) / channel.tele_std, -10.0, 10.0)
    return out


def window_starts(n_steps: int, window: int = WINDOW, stride: int = 1) -> np.ndarray:
    """Start indices i such that window arr[i:i+window] predicts step i+window."""
    last = n_steps - window - 1  # target index i+window must exist
    if last < 0:
        return np.empty(0, dtype=int)
    return np.arange(0, last + 1, stride, dtype=int)


def make_batch(scaled: np.ndarray, starts: np.ndarray, window: int = WINDOW):
    """Return (X, y) for the given window starts without materialising all windows."""
    X = np.stack([scaled[s : s + window] for s in starts]).astype(np.float32)
    y = scaled[starts + window, 0].astype(np.float32)
    return X, y
