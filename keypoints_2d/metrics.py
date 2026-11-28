"""Keypoint metrics.

Every metric is expressed as a ratio of sums  sum(num) / sum(den)  over images (and runs),
so per-run values, pooled values and bootstrap resamples all use the same code path.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np

from keypoints_2d.coco import FLIP_PAIRS, KEYPOINT_NAMES, NUM_KEYPOINTS, SIGMAS

DEFAULT_PCK = (0.05, 0.1, 0.2)
DEFAULT_OKS_T = tuple(np.round(np.arange(0.5, 0.951, 0.05), 2))
PER_KP_ALPHA = 0.1


def metric_keys(pck_thresholds: Sequence[float] = DEFAULT_PCK, oks_thresholds: Sequence[float] = DEFAULT_OKS_T) -> list[str]:
    keys = ["oks"]
    keys += [f"oks>={t:.2f}" for t in oks_thresholds]
    keys += [f"pck@{a}" for a in pck_thresholds]
    keys += ["mpjpe_px", "missing", "lr_swap", "parse_fail"]
    keys += [f"pck@{PER_KP_ALPHA}/{n}" for n in KEYPOINT_NAMES]
    return keys


def oks(pred: np.ndarray, gt: np.ndarray, vis: np.ndarray, area: float) -> float:
    """COCO object keypoint similarity for one instance. Missing (NaN) predictions score 0."""
    vis = np.asarray(vis, dtype=bool)
    if vis.sum() == 0:
        return float("nan")
    d2 = ((pred - gt) ** 2).sum(axis=1)
    var = (2 * SIGMAS) ** 2
    e = d2 / var / (area + np.spacing(1)) / 2
    sim = np.exp(-e)
    sim = np.where(np.isnan(sim), 0.0, sim)
    return float(sim[vis].sum() / vis.sum())


def torso_size(gt: np.ndarray) -> float:
    """Torso diameter (LSP-style PCK normalizer): mean of the two shoulder-to-opposite-hip distances."""
    return float((np.linalg.norm(gt[5] - gt[12]) + np.linalg.norm(gt[6] - gt[11])) / 2)


def pck_scale(gt: np.ndarray, bbox: np.ndarray, normalize: str = "torso") -> float:
    if normalize == "torso":
        return torso_size(gt)
    if normalize == "bbox":
        return float(max(bbox[2], bbox[3]))
    raise ValueError(f"unknown PCK normalization: {normalize}")


def per_image_stats(
    pred: np.ndarray,
    gt: np.ndarray,
    vis: np.ndarray,
    bbox: np.ndarray,
    area: float,
    parse_failed: bool = False,
    pck_thresholds: Sequence[float] = DEFAULT_PCK,
    oks_thresholds: Sequence[float] = DEFAULT_OKS_T,
    pck_normalize: str = "torso",
) -> tuple[np.ndarray, np.ndarray]:
    """-> (num, den) vectors aligned with metric_keys()."""
    pred = np.asarray(pred, dtype=float).reshape(NUM_KEYPOINTS, 2)
    vis = np.asarray(vis, dtype=bool)
    present = ~np.isnan(pred).any(axis=1)
    matched = vis & present
    n_vis = float(vis.sum())
    dist = np.linalg.norm(pred - gt, axis=1)  # NaN where missing
    scale = pck_scale(gt, bbox, pck_normalize)

    num, den = [], []
    o = oks(pred, gt, vis, area)
    num.append(o); den.append(1.0)
    for t in oks_thresholds:
        num.append(float(o >= t)); den.append(1.0)
    for a in pck_thresholds:
        num.append(float((matched & (dist <= a * scale)).sum())); den.append(n_vis)
    num.append(float(dist[matched].sum())); den.append(float(matched.sum()))
    num.append(float((vis & ~present).sum())); den.append(n_vis)

    n_pairs = n_swapped = 0
    for l, r in FLIP_PAIRS:
        if vis[l] and vis[r] and present[l] and present[r]:
            n_pairs += 1
            straight = dist[l] + dist[r]
            crossed = np.linalg.norm(pred[l] - gt[r]) + np.linalg.norm(pred[r] - gt[l])
            n_swapped += int(crossed < straight)
    num.append(float(n_swapped)); den.append(float(n_pairs))
    num.append(float(parse_failed)); den.append(1.0)

    correct_kp = matched & (dist <= PER_KP_ALPHA * scale)
    num.extend(correct_kp.astype(float)); den.extend(vis.astype(float))
    return np.asarray(num), np.asarray(den)


def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Sum over all leading axes except the last (metric) axis, then divide."""
    n = num.reshape(-1, num.shape[-1]).sum(0)
    d = den.reshape(-1, den.shape[-1]).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, n / np.where(d > 0, d, 1), np.nan)


def add_ap(values: dict[str, float]) -> dict[str, float]:
    """AP@OKS[.50:.95] for single-instance images = mean over t of fraction(OKS >= t)."""
    ts = [v for k, v in values.items() if k.startswith("oks>=")]
    values["ap"] = float(np.mean(ts)) if ts else float("nan")
    return values


def bootstrap_ci(
    num: np.ndarray,
    den: np.ndarray,
    n_samples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    keys: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Resample images with replacement (pooling all runs). num/den: (R, N, M).

    Returns (lo, hi) per metric and, if `keys` given, (lo, hi) for AP.
    """
    rng = np.random.default_rng(seed)
    n_img = num.shape[1]
    num_i = num.sum(0)  # (N, M) pooled over runs
    den_i = den.sum(0)
    w = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=n_samples).astype(float)  # (B, N)
    bn, bd = w @ num_i, w @ den_i
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = np.where(bd > 0, bn / np.where(bd > 0, bd, 1), np.nan)  # (B, M)
    lo = np.nanpercentile(vals, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(vals, 100 * (1 - alpha / 2), axis=0)
    ap_ci = None
    if keys is not None:
        idx = [i for i, k in enumerate(keys) if k.startswith("oks>=")]
        ap = vals[:, idx].mean(1)
        ap_ci = np.percentile(ap, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return lo, hi, ap_ci


def consistency(preds: np.ndarray, vis: np.ndarray) -> dict[str, float]:
    """Run-to-run consistency. preds: (R, N, 17, 2) with NaN; vis: (N, 17).

    spread_px: RMS distance of each run's prediction to the across-run centroid,
               averaged over (image, keypoint) pairs predicted in >= 2 runs.
    null_flip: fraction of visible (image, keypoint) pairs that are null in some runs but not all.
    """
    if preds.shape[0] < 2:
        return {"spread_px": float("nan"), "null_flip": float("nan")}
    present = ~np.isnan(preds).any(-1)  # (R, N, K)
    n_present = present.sum(0)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices -> NaN centroid
        centroid = np.nanmean(preds, axis=0)  # (N, K, 2)
        sq = ((preds - centroid[None]) ** 2).sum(-1)  # (R, N, K)
        rms = np.sqrt(np.nansum(np.where(present, sq, np.nan), axis=0) / np.maximum(n_present, 1))
    sel = vis & (n_present >= 2)
    flip_sel = vis & (n_present > 0) & (n_present < preds.shape[0])
    return {
        "spread_px": float(rms[sel].mean()) if sel.any() else float("nan"),
        "null_flip": float(flip_sel.sum() / max(vis.sum(), 1)),
    }
