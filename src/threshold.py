"""Baseline, dynamic thresholding, pruning and event-level scoring.

Implements the guide (Project 3) / Hundman et al. 2018 recipe:
  * errors = |y - y_hat|, smoothed with EWMA span=30
  * dynamic threshold: candidates mean + z*std for z = 2.5..10.0,
    scored by relative mean/std reduction of the below-threshold
    errors, penalised by (#points above + #sequences^2).
    The threshold is chosen from the errors alone -- labeled test
    anomalies are never used to pick it.
  * pruning: sort flagged sequences by max smoothed error
    (descending); at the first adjacent drop under 13%, the smaller
    sequences after that point are treated as normal.
  * event-level scoring: a true anomaly counts as found if any
    flagged sequence overlaps it; a flagged sequence overlapping no
    true anomaly is a false positive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def smooth_errors(y_true: np.ndarray, y_pred: np.ndarray, span: int = 30) -> np.ndarray:
    return pd.Series(np.abs(y_true - y_pred)).ewm(span=span).mean().to_numpy()


def dynamic_threshold(e: np.ndarray, zs: np.ndarray | None = None) -> float:
    if zs is None:
        zs = np.arange(2.5, 10.5, 0.5)
    mean, std = float(e.mean()), float(e.std())
    if std == 0 or mean == 0:
        return float(e.max()) if len(e) else 0.0
    best, best_score = mean + zs[-1] * std, -np.inf
    for z in zs:
        eps = mean + z * std
        below = e[e < eps]
        above = e > eps
        if not above.any() or len(below) == 0:
            continue
        n_seq = int(np.sum(np.diff(above.astype(int)) == 1) + above[0])
        score = ((mean - below.mean()) / mean + (std - below.std()) / std) / (
            int(above.sum()) + n_seq**2
        )
        if score > best_score:
            best, best_score = float(eps), float(score)
    return best


def to_sequences(flags: np.ndarray, offset: int = 0) -> list[list[int]]:
    """Contiguous True runs as [start, end] inclusive, shifted by offset."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return []
    splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [[int(s[0]) + offset, int(s[-1]) + offset] for s in splits]


def prune_sequences(
    sequences: list[list[int]], smoothed: np.ndarray, offset: int, p: float = 0.13
) -> list[list[int]]:
    """Guide's pruning rule (see module docstring).

    `smoothed` is indexed from 0 at test step `offset`, so a sequence
    [a, b] in test steps maps to smoothed[a-offset : b-offset+1].
    """
    if len(sequences) <= 1:
        return sequences
    scored = []
    for seq in sequences:
        seg = smoothed[seq[0] - offset : seq[1] - offset + 1]
        scored.append((float(seg.max()) if len(seg) else 0.0, seq))
    scored.sort(key=lambda t: t[0], reverse=True)
    keep = len(scored)
    for i in range(len(scored) - 1):
        cur, nxt = scored[i][0], scored[i + 1][0]
        if cur > 0 and (cur - nxt) / cur < p:
            keep = i + 1  # keep larger ones up to here, drop the smaller rest
            break
    kept = [seq for _, seq in scored[:keep]]
    return sorted(kept)


def overlaps(a: list[int], b: list[int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def score_sequences(pred_seqs: list[list[int]], true_seqs: list[list[int]]) -> dict:
    tp = sum(any(overlaps(p, t) for p in pred_seqs) for t in true_seqs)
    fp = sum(not any(overlaps(p, t) for t in true_seqs) for p in pred_seqs)
    fn = len(true_seqs) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / len(true_seqs) if true_seqs else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "n_true": int(len(true_seqs)),
        "n_pred": int(len(pred_seqs)),
        "precision": float(precision),
        "recall": float(recall),
    }


def zscore_baseline_sequences(
    test_telemetry: np.ndarray, train_mean: float, train_std: float, k: float = 3.0
) -> list[list[int]]:
    """Flag raw test values more than k sigma from the training mean."""
    flags = np.abs(test_telemetry - train_mean) > k * train_std
    return to_sequences(flags, offset=0)
