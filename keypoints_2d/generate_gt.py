"""Generate synthetic COCO-17 ground truth with RT-DETR (person box) + ViTPose+ Huge.

Usage:
    uv run python -m keypoints_2d.generate_gt [--limit N] [--device mps|cpu]
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must precede torch import

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from tqdm import tqdm
from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation

from common.imaging import draw_skeleton, list_images, load_image, make_grid, put_label
from keypoints_2d.coco import SKELETON
from keypoints_2d.data import load_config, resolve


def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class GTGenerator:
    def __init__(self, cfg: dict, device: torch.device):
        g = cfg["gt"]
        self.cfg = g
        self.device = device
        self.det_proc = AutoProcessor.from_pretrained(g["detector"])
        self.det_model = RTDetrForObjectDetection.from_pretrained(g["detector"]).to(device).eval()
        self.pose_proc = AutoProcessor.from_pretrained(g["pose_model"])
        self.pose_model = VitPoseForPoseEstimation.from_pretrained(g["pose_model"]).to(device).eval()
        self.person_label = next(
            i for i, n in self.det_model.config.id2label.items() if n.lower() == "person"
        )

    @torch.inference_mode()
    def detect_person(self, image) -> tuple[np.ndarray, float]:
        inputs = self.det_proc(images=image, return_tensors="pt").to(self.device)
        outputs = self.det_model(**inputs)
        res = self.det_proc.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([(image.height, image.width)]),
            threshold=self.cfg["det_threshold"],
        )[0]
        keep = res["labels"].cpu() == self.person_label
        boxes, scores = res["boxes"].cpu()[keep], res["scores"].cpu()[keep]
        if len(boxes) == 0:
            return np.array([0.0, 0.0, image.width, image.height]), 0.0
        i = int(scores.argmax())
        x1, y1, x2, y2 = boxes[i].tolist()
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(image.width), x2), min(float(image.height), y2)
        return np.array([x1, y1, x2 - x1, y2 - y1]), float(scores[i])

    @torch.inference_mode()
    def estimate_pose(self, image, bbox_xywh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        boxes = [np.asarray([bbox_xywh], dtype=np.float32)]
        inputs = self.pose_proc(image, boxes=boxes, return_tensors="pt").to(self.device)
        dataset_index = torch.tensor([self.cfg["dataset_index"]], device=self.device)
        outputs = self.pose_model(**inputs, dataset_index=dataset_index)
        res = self.pose_proc.post_process_pose_estimation(outputs, boxes=boxes)[0][0]
        return res["keypoints"].cpu().numpy().astype(float), res["scores"].cpu().numpy().astype(float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = resolve(cfg["gt"]["out_dir"])
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    paths = list_images(cfg["data_dir"])[: args.limit]
    device = pick_device(args.device)
    print(f"device={device}  images={len(paths)}")

    gen = GTGenerator(cfg, device)
    thr = cfg["gt"]["visibility_threshold"]
    images, thumbs = {}, []
    t0 = time.time()
    for path in tqdm(paths, desc="GT"):
        img = load_image(path)
        bbox, det_score = gen.detect_person(img)
        kps, scores = gen.estimate_pose(img, bbox)
        image_id = path.stem
        images[image_id] = {
            "file": path.name,
            "width": img.width,
            "height": img.height,
            "bbox": [round(float(v), 2) for v in bbox],
            "det_score": round(det_score, 4),
            "area": round(float(bbox[2] * bbox[3]), 2),
            "keypoints": [[round(float(x), 2), round(float(y), 2)] for x, y in kps],
            "scores": [round(float(s), 4) for s in scores],
        }
        if det_score == 0.0:
            tqdm.write(f"WARNING: no person detected in {path.name}; using full image as bbox")

        ov = img.copy()
        x, y, w, h = bbox
        from PIL import ImageDraw

        ImageDraw.Draw(ov).rectangle([x, y, x + w, y + h], outline=(255, 200, 0), width=2)
        draw_skeleton(ov, kps, SKELETON, color=(0, 220, 0), mask=scores >= thr)
        # low-confidence keypoints in gray
        draw_skeleton(ov, kps, [], color=(150, 150, 150), mask=scores < thr, radius=3)
        n_vis = int((scores >= thr).sum())
        put_label(ov, f"{image_id}  vis={n_vis}/17  min={scores.min():.2f}")
        ov.save(out_dir / "overlays" / f"{image_id}.jpg", quality=90)
        thumbs.append(ov)

    meta = {
        "detector": cfg["gt"]["detector"],
        "pose_model": cfg["gt"]["pose_model"],
        "dataset_index": cfg["gt"]["dataset_index"],
        "det_threshold": cfg["gt"]["det_threshold"],
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "keypoint_format": "COCO-17, absolute pixels (x, y) in original image",
        "bbox_format": "x, y, w, h",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(out_dir / "gt.json", "w") as f:
        json.dump({"meta": meta, "images": images}, f, indent=1)
    make_grid(thumbs, cols=16, thumb_size=(128, 256)).save(out_dir / "contact_sheet.jpg", quality=85)

    all_scores = np.array([r["scores"] for r in images.values()])
    print(
        f"done in {time.time() - t0:.0f}s -> {out_dir / 'gt.json'}\n"
        f"visible keypoints (score>={thr}): {(all_scores >= thr).mean():.1%}  "
        f"mean score: {all_scores.mean():.3f}"
    )


if __name__ == "__main__":
    main()
