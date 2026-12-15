"""Per-channel LSTM forecaster (guide Project 3).

2 LSTM layers, 80 hidden units, dropout 0.3, window 250 steps,
predicting the next telemetry value. Trained on normal training
data only, with the tail of the training stream held out for
validation / early stopping. CPU-friendly manual batching: windows
are sliced per batch, never materialised for the whole channel.
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
from torch import nn

from data import WINDOW, Channel, make_batch, scale, window_starts


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


class LSTMForecaster(nn.Module):
    def __init__(self, n_inputs: int, hidden: int = 80, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_inputs,
            hidden_size=hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _run_batches(model, scaled, starts, batch_size, optimizer=None, rng=None):
    """One pass; trains if optimizer is given. Returns mean MSE."""
    training = optimizer is not None
    model.train(training)
    order = starts.copy()
    if training and rng is not None:
        rng.shuffle(order)
    total, count = 0.0, 0
    for i in range(0, len(order), batch_size):
        batch_starts = order[i : i + batch_size]
        X, y = make_batch(scaled, batch_starts)
        xb, yb = torch.from_numpy(X), torch.from_numpy(y)
        if training:
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = nn.functional.mse_loss(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        else:
            with torch.no_grad():
                pred = model(xb)
                loss = nn.functional.mse_loss(pred, yb)
        total += float(loss.item()) * len(batch_starts)
        count += len(batch_starts)
    return total / max(count, 1)


def train_channel(
    channel: Channel,
    epochs: int = 15,
    stride: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 3,
    seed: int = 42,
    threads: int = 2,  # 4 threads oversubscribes this CPU-quota VM and is ~2x slower
) -> tuple[LSTMForecaster, dict]:
    torch.set_num_threads(max(1, threads))
    set_seed(seed)
    rng = np.random.default_rng(seed)
    scaled = scale(channel, channel.train)
    starts = window_starts(len(scaled), WINDOW, stride=stride)
    # Time-ordered validation: last 10% of the training stream.
    # Train windows must end (target) before the split; validation
    # windows start at/after the split, so no timestep is shared.
    split = int(len(scaled) * 0.9)
    train_starts = starts[starts + WINDOW < split]
    val_starts = starts[starts >= split]
    if len(val_starts) == 0:  # very short channel fallback
        val_starts = starts[-max(1, len(starts) // 10) :]
        train_starts = starts[: len(starts) - len(val_starts)]

    model = LSTMForecaster(channel.n_inputs)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state, best_epoch, bad = np.inf, None, -1, 0
    history = []
    t0 = time.time()
    for epoch in range(epochs):
        train_loss = _run_batches(model, scaled, train_starts, batch_size, optimizer, rng)
        val_loss = _run_batches(model, scaled, val_starts, batch_size)
        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        if val_loss < best_val - 1e-6:
            best_val, best_epoch, bad = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "best_val_mse_scaled": float(best_val),
        "train_windows": int(len(train_starts)),
        "val_windows": int(len(val_starts)),
        "stride": int(stride),
        "train_seconds": round(time.time() - t0, 2),
        "history": history,
    }
    return model, info


def predict_test(model: LSTMForecaster, channel: Channel, batch_size: int = 128) -> np.ndarray:
    """Predictions in original telemetry scale, aligned to test steps.

    Returns an array of length len(test) with NaN for the first
    WINDOW steps (no full window yet); prediction for test step t
    uses steps t-WINDOW .. t-1.
    """
    torch.set_num_threads(2)
    model.eval()
    scaled = scale(channel, channel.test)
    starts = window_starts(len(scaled), WINDOW, stride=1)
    preds_scaled = []
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            X, _ = make_batch(scaled, starts[i : i + batch_size])
            preds_scaled.append(model(torch.from_numpy(X)).numpy())
    preds = np.concatenate(preds_scaled) * channel.tele_std + channel.tele_mean
    out = np.full(len(scaled), np.nan, dtype=np.float64)
    out[starts + WINDOW] = preds
    return out
