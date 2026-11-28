"""Config, ground-truth and result loading helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from keypoints_2d.coco import KEYPOINT_NAMES, NAME_TO_IDX, NUM_KEYPOINTS

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "keypoints_2d" / "config.yaml"


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f)


def model_slug(model: str) -> str:
    """Filesystem-safe directory name for an OpenRouter model id (or a `model@effort` label)."""
    return model.replace("/", "__").replace(":", "_").replace("~", "")


# OpenRouter `reasoning.effort` values; "default" means: don't send the parameter (provider default).
EFFORTS = ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max")


def run_label(model: str, effort: str) -> str:
    """Key under which results are cached and reported, e.g. `anthropic/claude-opus-5.5@high`."""
    return model if effort == "default" else f"{model}@{effort}"


@dataclass
class GTInstance:
    image_id: str
    file: str
    width: int
    height: int
    bbox: np.ndarray        # (4,) x, y, w, h
    area: float
    keypoints: np.ndarray   # (17, 2)
    scores: np.ndarray      # (17,)
    visible: np.ndarray     # (17,) bool -> scored keypoints


def load_gt(cfg: dict[str, Any], apply_overrides: bool = True) -> dict[str, GTInstance]:
    gt_path = resolve(cfg["gt"]["out_dir"]) / "gt.json"
    with open(gt_path) as f:
        raw = json.load(f)
    thr = cfg["gt"]["visibility_threshold"]
    out: dict[str, GTInstance] = {}
    for image_id, r in raw["images"].items():
        scores = np.asarray(r["scores"], dtype=float)
        out[image_id] = GTInstance(
            image_id=image_id,
            file=r["file"],
            width=r["width"],
            height=r["height"],
            bbox=np.asarray(r["bbox"], dtype=float),
            area=float(r["area"]),
            keypoints=np.asarray(r["keypoints"], dtype=float),
            scores=scores,
            visible=scores >= thr,
        )
    if apply_overrides:
        ov_path = resolve(cfg["gt"].get("overrides", ""))
        if cfg["gt"].get("overrides") and ov_path.is_file():
            with open(ov_path) as f:
                ov = json.load(f)
            for image_id in ov.get("drop_images", []):
                out.pop(image_id, None)
            for image_id, names in ov.get("drop_keypoints", {}).items():
                if image_id in out:
                    for n in names:
                        out[image_id].visible[NAME_TO_IDX[n]] = False
    return out


def keypoints_from_json(kps: list[Any] | None) -> np.ndarray:
    """List of 17 [x, y] | null -> (17, 2) float array with NaN for missing."""
    arr = np.full((NUM_KEYPOINTS, 2), np.nan)
    if kps is None:
        return arr
    for i, p in enumerate(kps[:NUM_KEYPOINTS]):
        if p is not None:
            arr[i] = p[:2]
    return arr


def keypoints_to_json(arr: np.ndarray) -> list[list[float] | None]:
    return [None if np.isnan(p).any() else [float(p[0]), float(p[1])] for p in arr]


def load_predictions(cfg: dict[str, Any], model: str) -> dict[int, dict[str, dict[str, Any]]]:
    """-> {run: {image_id: raw_record}} for every cached response of `model` (a run label, see `run_label`)."""
    root = resolve(cfg["vlm"]["results_dir"]) / model_slug(model)
    out: dict[int, dict[str, dict[str, Any]]] = {}
    for run_dir in sorted(root.glob("run_*")):
        run = int(run_dir.name.split("_")[1])
        recs = {}
        for p in sorted((run_dir / "raw").glob("*.json")):
            if p.name.endswith(".error.json"):
                continue
            with open(p) as f:
                recs[p.stem] = json.load(f)
        out[run] = recs
    return out


__all__ = [
    "KEYPOINT_NAMES",
    "GTInstance",
    "REPO_ROOT",
    "keypoints_from_json",
    "keypoints_to_json",
    "load_config",
    "load_gt",
    "load_predictions",
    "model_slug",
    "resolve",
    "run_label",
    "EFFORTS",
]
