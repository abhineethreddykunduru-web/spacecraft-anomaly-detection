"""Aggregate event-level metrics overall / by spacecraft / by class."""
from __future__ import annotations

from threshold import overlaps


def _pr(tp: int, fp: int, n_true: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / n_true if n_true else 0.0
    # F0.5 weights precision higher, as in Hundman et al. 2018.
    beta2 = 0.25
    f05 = (1 + beta2) * precision * recall / (beta2 * precision + recall) if (precision + recall) else 0.0
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(n_true - tp), "n_true": int(n_true),
        "precision": round(float(precision), 4), "recall": round(float(recall), 4),
        "f0_5": round(float(f05), 4),
    }


def aggregate(rows: list[dict], prefix: str) -> dict:
    """rows: per-channel dicts with f'{prefix}_tp' etc. and 'spacecraft'."""
    out = {}
    groups = {"overall": rows}
    for craft in sorted({r["spacecraft"] for r in rows}):
        groups[craft] = [r for r in rows if r["spacecraft"] == craft]
    for name, grp in groups.items():
        out[name] = _pr(
            sum(r[f"{prefix}_tp"] for r in grp),
            sum(r[f"{prefix}_fp"] for r in grp),
            sum(r["n_true"] for r in grp),
        )
    return out


def class_recall(channels_meta: list[dict], pred_key: str) -> dict:
    """Recall split by point/contextual. Precision by class is not
    defined (predicted sequences carry no class), so only recall."""
    totals: dict[str, list[int]] = {}
    for meta in channels_meta:
        for seq, cls in zip(meta["anomaly_sequences"], meta["classes"]):
            hit = any(overlaps(p, seq) for p in meta[pred_key])
            bucket = totals.setdefault(cls, [0, 0])
            bucket[1] += 1
            bucket[0] += int(hit)
    return {
        cls: {"detected": d, "total": t, "recall": round(d / t, 4) if t else 0.0}
        for cls, (d, t) in sorted(totals.items())
    }
