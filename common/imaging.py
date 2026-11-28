"""Image I/O, encoding and drawing helpers shared by benchmarks."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def list_images(data_dir: str | Path) -> list[Path]:
    return sorted(p for p in Path(data_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def image_to_data_url(path: str | Path) -> str:
    """Encode the original file bytes (no re-encoding) as a data URL."""
    path = Path(path)
    mime = _MIME.get(path.suffix.lower(), "image/jpeg")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def draw_skeleton(
    img: Image.Image,
    keypoints: np.ndarray,
    skeleton: Sequence[tuple[int, int]],
    color: tuple[int, int, int],
    mask: np.ndarray | None = None,
    radius: int = 4,
    width: int = 3,
) -> Image.Image:
    """Draw keypoints (K,2; NaN = missing) and limbs onto `img` in place."""
    draw = ImageDraw.Draw(img)
    kps = np.asarray(keypoints, dtype=float)
    ok = ~np.isnan(kps).any(axis=1)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    for a, b in skeleton:
        if ok[a] and ok[b]:
            draw.line([tuple(kps[a]), tuple(kps[b])], fill=color, width=width)
    for i, (x, y) in enumerate(kps):
        if ok[i]:
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color, outline=(0, 0, 0))
    return img


def make_grid(
    images: Sequence[Image.Image],
    cols: int,
    thumb_size: tuple[int, int],
    bg: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    rows = max(1, math.ceil(len(images) / cols))
    tw, th = thumb_size
    grid = Image.new("RGB", (cols * tw, rows * th), bg)
    for i, im in enumerate(images):
        thumb = im.copy()
        thumb.thumbnail(thumb_size)
        r, c = divmod(i, cols)
        grid.paste(thumb, (c * tw + (tw - thumb.width) // 2, r * th + (th - thumb.height) // 2))
    return grid


def put_label(img: Image.Image, text: str, color=(255, 255, 255), bg=(0, 0, 0)) -> Image.Image:
    draw = ImageDraw.Draw(img)
    l, t, r, b = draw.textbbox((4, 4), text)
    draw.rectangle([l - 3, t - 3, r + 3, b + 3], fill=bg)
    draw.text((4, 4), text, fill=color)
    return img
