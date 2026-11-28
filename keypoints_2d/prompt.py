"""Prompt, JSON schema and robust response parser for COCO-17 keypoint estimation."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

from keypoints_2d.coco import KEYPOINT_NAMES, NAME_TO_IDX, NUM_KEYPOINTS

PROMPT_VERSION = "v1"


def build_prompt(width: int, height: int) -> str:
    names = "\n".join(f"{i + 1}. {n}" for i, n in enumerate(KEYPOINT_NAMES))
    example = ", ".join(f'"{n}": [x, y]' for n in KEYPOINT_NAMES[:2]) + ", ..."
    return f"""Estimate the 2D pose of the person in this image using the 17 COCO body keypoints.

Image size: {width} x {height} pixels (width x height).
Coordinates: absolute pixel coordinates in this image. The origin (0, 0) is the top-left corner; x increases to the right (0 to {width}) and y increases downward (0 to {height}).

"left" and "right" refer to the PERSON's own left and right, not the viewer's. For a person facing the camera, their left side appears on the right side of the image.

Keypoints:
{names}

For each keypoint give the [x, y] location of the joint center. If a keypoint is occluded but its location can be reasonably inferred, give your best estimate. Use null only if the keypoint is outside the image or cannot be located at all.

Respond with only a JSON object (no other text) with exactly these 17 keys:
{{"keypoints": {{{example}}}}}"""


def response_format() -> dict[str, Any]:
    point = {"type": ["array", "null"], "items": {"type": "number"}}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "coco_keypoints",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "keypoints": {
                        "type": "object",
                        "properties": {n: point for n in KEYPOINT_NAMES},
                        "required": list(KEYPOINT_NAMES),
                        "additionalProperties": False,
                    }
                },
                "required": ["keypoints"],
                "additionalProperties": False,
            },
        },
    }


# ---------------------------------------------------------------- parsing

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _norm_name(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def _to_point(v: Any) -> tuple[float, float] | None:
    if v is None:
        return None
    if isinstance(v, dict):
        if "x" in v and "y" in v:
            v = [v["x"], v["y"]]
        else:
            return None
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        try:
            x, y = float(v[0]), float(v[1])
        except (TypeError, ValueError):
            return None
        if np.isfinite(x) and np.isfinite(y):
            return x, y
    return None


def _json_candidates(text: str):
    """Yield decoded JSON values found in text: fenced blocks first, then any {...}/[...]."""
    dec = json.JSONDecoder()
    for block in _FENCE_RE.findall(text):
        try:
            yield json.loads(block.strip())
        except json.JSONDecodeError:
            pass
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(text, i)
                yield obj
            except json.JSONDecodeError:
                continue


def _extract(obj: Any) -> np.ndarray | None:
    """Map a decoded JSON value to a (17, 2) array, or None if it isn't keypoints."""
    if isinstance(obj, dict) and "keypoints" in obj:
        obj = obj["keypoints"]
    arr = np.full((NUM_KEYPOINTS, 2), np.nan)
    if isinstance(obj, dict):
        hits = 0
        for k, v in obj.items():
            idx = NAME_TO_IDX.get(_norm_name(str(k)))
            if idx is None:
                continue
            hits += 1
            p = _to_point(v)
            if p is not None:
                arr[idx] = p
        return arr if hits > 0 else None
    if isinstance(obj, list) and len(obj) == NUM_KEYPOINTS:
        # list of points in COCO order, or list of {"name":..., "x":..., "y":...}
        if all(isinstance(e, dict) and "name" in e for e in obj):
            return _extract({e["name"]: e for e in obj})
        for i, v in enumerate(obj):
            p = _to_point(v)
            if p is not None:
                arr[i] = p
        return arr
    return None


def parse_response(text: str) -> tuple[np.ndarray, str | None]:
    """Return ((17, 2) array with NaN for missing, error-or-None)."""
    empty = np.full((NUM_KEYPOINTS, 2), np.nan)
    if not text or not text.strip():
        return empty, "empty_response"
    cleaned = _THINK_RE.sub("", text)
    for obj in _json_candidates(cleaned):
        arr = _extract(obj)
        if arr is not None:
            return arr, None
    return empty, "no_keypoints_json"
