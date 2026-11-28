"""Overlay GT (green) and VLM predictions (red) for one model / run, plus a worst-N grid.

Usage:
    uv run python -m keypoints_2d.visualize --model deepseek/deepseek-v4.1-flash [--run 0] [--worst 24]

Writes <results_dir>/<model>/viz/run_<k>/{overlays/*.jpg, worst_grid.jpg, best_grid.jpg}.
"""

from __future__ import annotations

import argparse

import numpy as np

from common.imaging import draw_skeleton, load_image, make_grid, put_label
from keypoints_2d.coco import SKELETON
from keypoints_2d.data import keypoints_from_json, load_config, load_gt, load_predictions, model_slug, resolve
from keypoints_2d.metrics import oks

GT_COLOR = (0, 220, 0)
PRED_COLOR = (255, 40, 40)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--worst", type=int, default=24)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (that have predictions)")
    ap.add_argument("--include-missing", action="store_true", help="also draw GT images with no prediction")
    args = ap.parse_args()

    cfg = load_config(args.config)
    gt = load_gt(cfg)
    preds = load_predictions(cfg, args.model).get(args.run, {})
    if not preds:
        raise SystemExit(f"no predictions for {args.model} run {args.run}")
    out_dir = resolve(cfg["vlm"]["results_dir"]) / model_slug(args.model) / "viz" / f"run_{args.run}"
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)

    ids = sorted(gt) if args.include_missing else sorted(i for i in gt if i in preds)
    ids = ids[: args.limit]
    scored = []
    for image_id in ids:
        g = gt[image_id]
        rec = preds.get(image_id)
        pred = keypoints_from_json(rec.get("keypoints") if rec else None)
        score = oks(pred, g.keypoints, g.visible, g.area)
        img = load_image(resolve(cfg["data_dir"]) / g.file)
        draw_skeleton(img, g.keypoints, SKELETON, GT_COLOR, mask=g.visible, radius=4, width=3)
        draw_skeleton(img, pred, SKELETON, PRED_COLOR, radius=4, width=2)
        n_missing = int((g.visible & np.isnan(pred).any(1)).sum())
        status = "no-response" if rec is None else (rec.get("parse_error") or "")
        put_label(img, f"{image_id} OKS={score:.2f} miss={n_missing} {status}".strip())
        img.save(out_dir / "overlays" / f"{image_id}.jpg", quality=88)
        scored.append((score, img))

    scored.sort(key=lambda t: t[0])
    thumb = (256, 512)
    make_grid([im for _, im in scored[: args.worst]], cols=8, thumb_size=thumb).save(out_dir / "worst_grid.jpg", quality=85)
    make_grid([im for _, im in scored[-args.worst:][::-1]], cols=8, thumb_size=thumb).save(out_dir / "best_grid.jpg", quality=85)
    vals = np.array([s for s, _ in scored])
    print(f"{len(vals)} images  mean OKS={vals.mean():.3f}  median={np.median(vals):.3f}  -> {out_dir}")


if __name__ == "__main__":
    main()
