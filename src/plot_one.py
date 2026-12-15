"""Retrain one channel with the run.py defaults and plot it.

Useful to regenerate results/plot_<chan>.png without rerunning the
whole subset. Does not touch results/metrics.csv or summary.json.
    python src/plot_one.py --channel C-1 --example
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from data import WINDOW, load_channel, load_labels
from model import predict_test, set_seed, train_channel
from plot import plot_channel
from threshold import dynamic_threshold, prune_sequences, score_sequences, smooth_errors, to_sequences

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--channel", default="C-1")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--example", action="store_true",
                    help="also copy to results/example_detection.png")
    args = ap.parse_args()

    set_seed(args.seed)
    labels = load_labels()
    rows = labels[labels["chan_id"] == args.channel]
    if rows.empty:
        raise SystemExit(f"Unknown channel {args.channel}")
    channel = load_channel(rows.iloc[0])
    model, info = train_channel(channel, epochs=args.epochs, stride=args.stride,
                                batch_size=args.batch_size, patience=args.patience,
                                seed=args.seed, lr=args.lr)
    prediction = predict_test(model, channel)
    smoothed = smooth_errors(channel.test[WINDOW:, 0].astype(np.float64),
                             prediction[WINDOW:], span=30)
    threshold = dynamic_threshold(smoothed)
    pred_seqs = prune_sequences(to_sequences(smoothed > threshold, offset=WINDOW),
                                smoothed, offset=WINDOW, p=0.13)
    print(channel.chan_id, score_sequences(pred_seqs, channel.anomaly_sequences),
          "threshold", round(float(threshold), 6), "epochs", info["epochs_run"])
    out = plot_channel(PROJECT_ROOT / "results" / f"plot_{channel.chan_id}.png",
                       channel.chan_id, channel.spacecraft,
                       channel.test[:, 0].astype(np.float64), prediction,
                       smoothed, threshold, WINDOW,
                       channel.anomaly_sequences, pred_seqs)
    print("Wrote", out)
    if args.example:
        shutil.copy2(out, PROJECT_ROOT / "results" / "example_detection.png")
        shutil.copy2(out.with_suffix(".svg"),
                     PROJECT_ROOT / "results" / "example_detection.svg")
        print("Wrote", PROJECT_ROOT / "results" / "example_detection.png")


if __name__ == "__main__":
    main()
