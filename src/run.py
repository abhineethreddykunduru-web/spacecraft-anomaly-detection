"""End-to-end run: baseline + per-channel LSTM + dynamic threshold.

Examples (from the project root):
    python src/download_data.py
    python src/run.py                 # default representative subset
    python src/run.py --channels P-1 M-6
    python src/run.py --all           # all 82 channels (slow on CPU)

Default subset rule (chosen from label metadata only, before any
model results): sort channels by (spacecraft, chan_id) and take
every 7th channel within each spacecraft. This covers both SMAP
and MSL without cherry-picking channels that are easy to detect.
The exact channel list of a run is written to results/summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from data import WINDOW, load_channel, load_labels
from evaluate import aggregate, class_recall
from model import predict_test, set_seed, train_channel
from plot import plot_channel
from threshold import (
    dynamic_threshold,
    prune_sequences,
    score_sequences,
    smooth_errors,
    to_sequences,
    zscore_baseline_sequences,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"


def select_channels(labels: pd.DataFrame, args) -> pd.DataFrame:
    if args.all:
        return labels.sort_values(["spacecraft", "chan_id"]).reset_index(drop=True)
    if args.channels:
        chosen = labels[labels["chan_id"].isin(args.channels)]
        missing = set(args.channels) - set(chosen["chan_id"])
        if missing:
            raise SystemExit(f"Unknown channel(s): {sorted(missing)}")
        order = {c: i for i, c in enumerate(args.channels)}
        return chosen.assign(_o=chosen["chan_id"].map(order)).sort_values("_o").drop(columns="_o")
    parts = []
    for _, grp in labels.sort_values(["spacecraft", "chan_id"]).groupby("spacecraft"):
        parts.append(grp.iloc[:: args.subset_step])
    return pd.concat(parts).reset_index(drop=True)


def run_channel(row, args) -> tuple[dict, dict]:
    channel = load_channel(row)
    t0 = time.time()

    # --- Baseline first (guide): z-score on the raw signal ---
    base_seqs = zscore_baseline_sequences(channel.test[:, 0], channel.tele_mean, channel.tele_std_raw)
    base = score_sequences(base_seqs, channel.anomaly_sequences)

    # --- LSTM ---
    model, info = train_channel(
        channel, epochs=args.epochs, stride=args.stride,
        batch_size=args.batch_size, patience=args.patience, seed=args.seed, lr=args.lr,
    )
    prediction = predict_test(model, channel)
    y_true = channel.test[WINDOW:, 0].astype(np.float64)
    y_pred = prediction[WINDOW:]
    smoothed = smooth_errors(y_true, y_pred, span=30)
    threshold = dynamic_threshold(smoothed)  # labels not used here
    raw_seqs = to_sequences(smoothed > threshold, offset=WINDOW)
    pred_seqs = prune_sequences(raw_seqs, smoothed, offset=WINDOW, p=0.13)
    lstm = score_sequences(pred_seqs, channel.anomaly_sequences)
    unpruned = score_sequences(raw_seqs, channel.anomaly_sequences)

    result = {
        "chan_id": channel.chan_id,
        "spacecraft": channel.spacecraft,
        "n_inputs": channel.n_inputs,
        "train_steps": int(len(channel.train)),
        "test_steps": int(len(channel.test)),
        "n_true": lstm["n_true"],
        "classes": ",".join(channel.classes),
        "baseline_tp": base["tp"], "baseline_fp": base["fp"],
        "baseline_precision": round(base["precision"], 4),
        "baseline_recall": round(base["recall"], 4),
        "baseline_n_pred": base["n_pred"],
        "lstm_tp": lstm["tp"], "lstm_fp": lstm["fp"],
        "lstm_precision": round(lstm["precision"], 4),
        "lstm_recall": round(lstm["recall"], 4),
        "lstm_n_pred": lstm["n_pred"],
        "lstm_unpruned_tp": unpruned["tp"], "lstm_unpruned_fp": unpruned["fp"],
        "threshold": round(float(threshold), 6),
        "epochs_run": info["epochs_run"],
        "best_epoch": info["best_epoch"],
        "best_val_mse_scaled": round(info["best_val_mse_scaled"], 6),
        "train_windows": info["train_windows"],
        "train_seconds": info["train_seconds"],
        "channel_seconds": round(time.time() - t0, 2),
        "true_sequences": json.dumps(channel.anomaly_sequences),
        "baseline_sequences": json.dumps(base_seqs),
        "lstm_sequences": json.dumps(pred_seqs),
    }
    artefacts = {
        "channel": channel, "prediction": prediction, "smoothed": smoothed,
        "threshold": threshold, "pred_seqs": pred_seqs,
        "anomaly_sequences": channel.anomaly_sequences,
        "classes": channel.classes, "lstm_sequences_list": pred_seqs,
        "baseline_sequences_list": base_seqs,
    }
    print(
        f"{channel.chan_id:>5} {channel.spacecraft:4} true={lstm['n_true']} "
        f"baseline P={base['precision']:.3f} R={base['recall']:.3f} (fp={base['fp']}) | "
        f"LSTM P={lstm['precision']:.3f} R={lstm['recall']:.3f} (tp={lstm['tp']} fp={lstm['fp']}) "
        f"epochs={info['epochs_run']} {result['channel_seconds']}s",
        flush=True,
    )
    return result, artefacts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="run all 82 channels")
    ap.add_argument("--channels", nargs="+", help="explicit channel ids, e.g. P-1 M-6")
    ap.add_argument("--subset-step", type=int, default=7,
                    help="default subset: every Nth channel per spacecraft")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--stride", type=int, default=2,
                    help="training window stride (window itself is always 250)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot-channel", default=None, help="force which channel to plot")
    args = ap.parse_args()

    set_seed(args.seed)
    labels = load_labels()
    chosen = select_channels(labels, args)
    print(f"Channels ({len(chosen)}): {list(chosen['chan_id'])}")

    rows, metas, artefacts_by_chan = [], [], {}
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for _, row in chosen.iterrows():
        result, artefacts = run_channel(row, args)
        rows.append(result)
        # Checkpoint after every channel so a long run is never lost.
        pd.DataFrame(rows).to_csv(RESULTS / "metrics_partial.csv", index=False)
        artefacts_by_chan[result["chan_id"]] = artefacts
        metas.append({
            "anomaly_sequences": artefacts["anomaly_sequences"],
            "classes": artefacts["classes"],
            "lstm_sequences_list": artefacts["lstm_sequences_list"],
            "baseline_sequences_list": artefacts["baseline_sequences_list"],
        })

    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    metrics.to_csv(RESULTS / "channel_metrics.csv", index=False)

    summary = {
        "seed": args.seed,
        "config": {
            "window": WINDOW, "hidden_units": 80, "lstm_layers": 2, "dropout": 0.3,
            "epochs_max": args.epochs, "train_stride": args.stride,
            "batch_size": args.batch_size, "patience": args.patience, "lr": args.lr,
            "ewma_span": 30, "prune_p": 0.13, "baseline_z": 3.0,
            "subset_step": None if (args.all or args.channels) else args.subset_step,
            "all_channels": bool(args.all),
        },
        "channels": list(chosen["chan_id"]),
        "n_channels": int(len(chosen)),
        "n_true_anomalies_in_run": int(metrics["n_true"].sum()),
        "baseline": aggregate(rows, "baseline"),
        "lstm": aggregate(rows, "lstm"),
        "lstm_unpruned": aggregate(rows, "lstm_unpruned"),
        "class_recall": {
            "baseline": class_recall(metas, "baseline_sequences_list"),
            "lstm": class_recall(metas, "lstm_sequences_list"),
        },
        "total_seconds": round(time.time() - t0, 2),
    }

    # Plot: forced channel, else a detected channel with fewest false
    # positives (ties: most true positives, then first). Selection is
    # for illustration only and is recorded in the summary.
    if args.plot_channel:
        plot_chan = args.plot_channel
    else:
        ranked = sorted(rows, key=lambda r: (r["lstm_tp"] == 0, r["lstm_fp"], -r["lstm_tp"]))
        plot_chan = ranked[0]["chan_id"]
    art = artefacts_by_chan[plot_chan]
    ch = art["channel"]
    plot_path = plot_channel(
        RESULTS / f"plot_{plot_chan}.png", ch.chan_id, ch.spacecraft,
        ch.test[:, 0].astype(np.float64), art["prediction"], art["smoothed"],
        art["threshold"], WINDOW, ch.anomaly_sequences, art["pred_seqs"],
    )
    # Stable name for the README embed as well.
    import shutil
    shutil.copy2(plot_path, RESULTS / "example_detection.png")
    summary["plot_channel"] = plot_chan
    summary["plot_file"] = f"results/{plot_path.name}"

    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {RESULTS/'metrics.csv'}, {RESULTS/'summary.json'}, {plot_path}")


if __name__ == "__main__":
    main()
