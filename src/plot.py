"""Strong visual per the guide: telemetry, prediction, smoothed
error, threshold line, true anomaly shaded, detected sequences marked."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_channel(
    out_path: Path,
    chan_id: str,
    spacecraft: str,
    telemetry: np.ndarray,
    prediction: np.ndarray,
    smoothed_errors: np.ndarray,
    threshold: float,
    offset: int,
    true_seqs: list[list[int]],
    pred_seqs: list[list[int]],
) -> Path:
    steps = np.arange(len(telemetry))
    err_steps = np.arange(offset, offset + len(smoothed_errors))
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [3, 2], "hspace": 0.08})
    ax = axes[0]
    for a, b in true_seqs:
        ax.axvspan(a, b, color="red", alpha=0.18)
        axes[1].axvspan(a, b, color="red", alpha=0.18)
    for a, b in pred_seqs:
        ax.axvspan(a, b, color="darkorange", alpha=0.35)
        axes[1].axvspan(a, b, color="darkorange", alpha=0.35)
    ax.plot(steps, telemetry, lw=0.8, color="#1f3a5f", label="telemetry (test)")
    ax.plot(steps, prediction, lw=0.8, color="#c0392b", alpha=0.85,
            label="LSTM prediction (from step 250)")
    ax.set_ylabel("telemetry value")
    ax.set_title(
        f"{chan_id} ({spacecraft}) — LSTM anomaly detection\n"
        "red shading = expert-labeled anomaly · orange = detected sequence"
    )
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    ax2.plot(err_steps, smoothed_errors, lw=0.9, color="#1f3a5f",
             label="smoothed |error| (EWMA span=30)")
    ax2.axhline(threshold, color="#c0392b", lw=1.4, ls="--",
                label=f"dynamic threshold = {threshold:.4f}")
    ax2.set_xlabel("test timestep")
    ax2.set_ylabel("smoothed error")
    ax2.legend(loc="best", fontsize=9)
    ax2.grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    # SVG twin: text format, renders on GitHub and in the README.
    fig.savefig(out_path.with_suffix(".svg"))
    plt.close(fig)
    return out_path
