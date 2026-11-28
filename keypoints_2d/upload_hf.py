"""Export the benchmark (images, ground truth, VLM predictions, reports) and push it to a Hugging Face dataset repo.

Usage:
    uv run --group hf python -m keypoints_2d.upload_hf --dry-run              # build the staging folder only
    uv run --group hf python -m keypoints_2d.upload_hf                        # private repo <user>/vlm-keypoints-2d
    uv run --group hf python -m keypoints_2d.upload_hf --repo-id me/name --no-images

The images are a sample of SHHQ-1.0, whose terms forbid redistribution to third parties. The repo is private
by default; use --no-images before making anything public.

Requires a Hugging Face token (`uv run hf auth login` or HF_TOKEN).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from keypoints_2d.coco import KEYPOINT_NAMES
from keypoints_2d.data import load_config, load_predictions, model_slug, resolve
from keypoints_2d.evaluate import discover_models

DEFAULT_REPO_NAME = "vlm-keypoints-2d"
REPORT_FILES = ("summary.md", "summary.csv", "per_run.csv", "per_keypoint.csv")


def _features(with_images: bool):
    from datasets import Features, Image, List, Value

    point = List(Value("float64"))
    images = {
        "image_id": Value("string"),
        **({"image": Image()} if with_images else {}),
        "file": Value("string"),
        "width": Value("int32"),
        "height": Value("int32"),
        "bbox": List(Value("float64")),
        "area": Value("float64"),
        "det_score": Value("float64"),
        "keypoints": List(point),
        "scores": List(Value("float64")),
        "visible": List(Value("bool")),
    }
    preds = {
        "label": Value("string"),
        "model": Value("string"),
        "effort": Value("string"),
        "run": Value("int32"),
        "image_id": Value("string"),
        "keypoints": List(point),
        "parse_error": Value("string"),
        "oks": Value("float64"),
        "pck@0.1": Value("float64"),
        "parse_fail": Value("bool"),
        "text": Value("string"),
        "finish_reason": Value("string"),
        "provider": Value("string"),
        "cost": Value("float64"),
        "latency_s": Value("float64"),
        "prompt_tokens": Value("int64"),
        "completion_tokens": Value("int64"),
        "reasoning_tokens": Value("int64"),
        "prompt_version": Value("string"),
        "timestamp": Value("string"),
    }
    return Features(images), Features(preds)


def image_rows(cfg: dict, with_images: bool) -> list[dict[str, Any]]:
    gt = json.loads((resolve(cfg["gt"]["out_dir"]) / "gt.json").read_text())
    thr = cfg["gt"]["visibility_threshold"]
    data_dir = resolve(cfg["data_dir"])
    rows = []
    for image_id, r in sorted(gt["images"].items()):
        row: dict[str, Any] = {"image_id": image_id}
        if with_images:
            path = data_dir / r["file"]
            row["image"] = {"bytes": path.read_bytes(), "path": r["file"]}
        row.update(
            file=r["file"],
            width=r["width"],
            height=r["height"],
            bbox=r["bbox"],
            area=r["area"],
            det_score=r.get("det_score"),
            keypoints=r["keypoints"],
            scores=r["scores"],
            visible=[s >= thr for s in r["scores"]],
        )
        rows.append(row)
    return rows


def _per_image_metrics(path: Path) -> dict[tuple[int, str], dict[str, str]]:
    if not path.is_file():
        return {}
    with open(path) as f:
        return {(int(r["run"]), r["image_id"]): r for r in csv.DictReader(f)}


def _float(v: Any) -> float | None:
    try:
        return None if v in (None, "") else float(v)
    except ValueError:
        return None


def prediction_rows(cfg: dict, labels: list[str]) -> list[dict[str, Any]]:
    results_dir = resolve(cfg["vlm"]["results_dir"])
    rows = []
    for label in labels:
        model, _, effort = label.partition("@")
        metrics = _per_image_metrics(results_dir / model_slug(label) / "per_image.csv")
        for run, recs in sorted(load_predictions(cfg, label).items()):
            for image_id, rec in sorted(recs.items()):
                usage = rec.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                m = metrics.get((run, image_id), {})
                rows.append(
                    {
                        "label": label,
                        "model": model,
                        "effort": effort or "default",
                        "run": run,
                        "image_id": image_id,
                        "keypoints": rec.get("keypoints"),
                        "parse_error": rec.get("parse_error"),
                        "oks": _float(m.get("oks")),
                        "pck@0.1": _float(m.get("pck@0.1")),
                        "parse_fail": None if not m else m.get("parse_fail") == "1",
                        "text": rec.get("text"),
                        "finish_reason": rec.get("finish_reason"),
                        "provider": rec.get("provider"),
                        "cost": _float(rec.get("cost")),
                        "latency_s": _float(rec.get("latency_s")),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "reasoning_tokens": details.get("reasoning_tokens"),
                        "prompt_version": rec.get("prompt_version"),
                        "timestamp": rec.get("timestamp"),
                    }
                )
    return rows


def copy_files(cfg: dict, labels: list[str], stage: Path, with_images: bool) -> int:
    results_dir = resolve(cfg["vlm"]["results_dir"])
    gt_dir = resolve(cfg["gt"]["out_dir"])
    (stage / "results").mkdir(parents=True, exist_ok=True)
    for name in REPORT_FILES:
        if (results_dir / name).is_file():
            shutil.copy2(results_dir / name, stage / "results" / name)
    if (results_dir / "plots").is_dir():
        shutil.copytree(results_dir / "plots", stage / "results" / "plots", dirs_exist_ok=True)
    (stage / "gt").mkdir(exist_ok=True)
    shutil.copy2(gt_dir / "gt.json", stage / "gt" / "gt.json")
    if with_images and (gt_dir / "contact_sheet.jpg").is_file():  # shows the images, so it follows --no-images
        shutil.copy2(gt_dir / "contact_sheet.jpg", stage / "gt" / "contact_sheet.jpg")
    n_raw = 0
    for label in labels:
        slug = model_slug(label)
        for raw in sorted((results_dir / slug).glob("run_*/raw/*.json")):
            if raw.name.endswith(".error.json"):
                continue
            dst = stage / "raw" / slug / raw.parent.parent.name / raw.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(raw, dst)
            n_raw += 1
    return n_raw


def dataset_card(cfg: dict, labels: list[str], n_images: int, n_preds: int, with_images: bool) -> str:
    kp = ", ".join(f"`{n}`" for n in KEYPOINT_NAMES)
    label_list = "\n".join(f"- `{lab}`" for lab in labels)
    images_note = (
        "The `images` config embeds the images."
        if with_images
        else "This export has **no images**. Join on `image_id` against your own copy of the SHHQ-1.0 sample."
    )
    summary = ""
    summary_md = resolve(cfg["vlm"]["results_dir"]) / "summary.md"
    if summary_md.is_file():
        summary = "\n## Results summary\n\n" + summary_md.read_text().strip() + "\n"
    return f"""---
license: other
license_name: shhq-1.0-research-only
pretty_name: VLM Keypoints 2D (COCO-17)
task_categories:
- keypoint-detection
tags:
- pose-estimation
- vlm-evaluation
- benchmark
configs:
- config_name: images
  data_files: data/images.parquet
- config_name: predictions
  data_files: data/predictions.parquet
- config_name: leaderboard
  data_files: data/leaderboard.parquet
---

# VLM Keypoints 2D (COCO-17)

Can a general vision-language model find human body joints? Each model gets one image of one full-body person
and is asked for the 17 COCO keypoints as absolute pixel coordinates. Its answers are scored against
pseudo ground truth from a specialized pose model.

- **Images:** {n_images} images at 512×1024, a sample of [SHHQ-1.0](https://github.com/stylegan-human/stylegan-human). {images_note}
- **Ground truth:** ViTPose+ Huge (`{cfg['gt']['pose_model']}`, COCO head) run on the top person box from RT-DETR
  (`{cfg['gt']['detector']}`). Keypoints with score < {cfg['gt']['visibility_threshold']} have `visible = false` and are not scored.
- **Predictions:** {n_preds} responses from {len(labels)} model × reasoning-effort settings via OpenRouter, `temperature=0`, same prompt for all (`prompt_version` column).

## Configs

| Config | Rows | Contents |
|---|---|---|
| `images` | {n_images} | `image`, `bbox` [x, y, w, h], `keypoints` (17 × [x, y]), `scores`, `visible` |
| `predictions` | {n_preds} | one row per (`label`, `run`, `image_id`): `keypoints` (17 × [x, y] or null), raw `text`, `cost`, `latency_s`, token usage, per-image `oks` and `pck@0.1` |
| `leaderboard` | — | aggregate metrics per model and run (AP, OKS, PCK@0.05/0.1/0.2, MPJPE, missing, L/R swap, …) |

Keypoint order: {kp}. Left and right are the person's own sides.

Extra files: `raw/<model>@<effort>/run_<k>/<image_id>.json` (the full API records), `gt/gt.json`,
`results/` (summary tables and plots).

## Settings

{label_list}

## License and use

The images come from SHHQ-1.0 and are subject to its terms: **non-commercial research only, no redistribution to
third parties**. Keep this repository private while it contains images. ViTPose+ and RT-DETR outputs and model
predictions are provided for research.
{summary}"""


def build(cfg: dict, stage: Path, with_images: bool) -> dict[str, int]:
    from datasets import Dataset

    img_feats, pred_feats = _features(with_images)
    labels = discover_models(resolve(cfg["vlm"]["results_dir"]))
    if not labels:
        raise SystemExit("no results found")
    imgs = image_rows(cfg, with_images)
    preds = prediction_rows(cfg, labels)
    (stage / "data").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(imgs, features=img_feats).to_parquet(str(stage / "data" / "images.parquet"))
    Dataset.from_list(preds, features=pred_feats).to_parquet(str(stage / "data" / "predictions.parquet"))
    # Every config must be Parquet: `datasets` picks one builder for all of a repo's configs.
    per_run = resolve(cfg["vlm"]["results_dir"]) / "per_run.csv"
    if per_run.is_file():
        Dataset.from_csv(str(per_run)).to_parquet(str(stage / "data" / "leaderboard.parquet"))
    n_raw = copy_files(cfg, labels, stage, with_images)
    (stage / "README.md").write_text(dataset_card(cfg, labels, len(imgs), len(preds), with_images))
    return {"labels": len(labels), "images": len(imgs), "predictions": len(preds), "raw_json": n_raw}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--repo-id", default=None, help=f"default: <your username>/{DEFAULT_REPO_NAME}")
    ap.add_argument("--public", action="store_true", help="create the repo as public (default: private)")
    ap.add_argument("--no-images", action="store_true", help="leave the SHHQ images out of the export")
    ap.add_argument("--dry-run", action="store_true", help="build the staging folder, don't upload")
    ap.add_argument("--stage-dir", default=None, help="where to build the export (default: a temp dir)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    stage = Path(args.stage_dir) if args.stage_dir else Path(tempfile.mkdtemp(prefix="kp2d_hf_"))
    if stage.exists() and any(stage.iterdir()):
        raise SystemExit(f"stage dir {stage} is not empty")
    stage.mkdir(parents=True, exist_ok=True)

    counts = build(cfg, stage, with_images=not args.no_images)
    size_mb = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()) / 1e6
    print(f"staged at {stage}: {counts}, {size_mb:.1f} MB")
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = args.repo_id or f"{api.whoami()['name']}/{DEFAULT_REPO_NAME}"
    if args.public and not args.no_images:
        raise SystemExit("refusing to publish SHHQ images publicly; add --no-images")
    api.create_repo(repo_id, repo_type="dataset", private=not args.public, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=stage,
        commit_message="Upload keypoints_2d benchmark: images, GT, VLM predictions, reports",
    )
    print(f"uploaded: https://huggingface.co/datasets/{repo_id}\n{commit}")


if __name__ == "__main__":
    main()
