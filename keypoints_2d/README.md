# Keypoints 2D: COCO-17 human pose

Can a general VLM locate human body joints? Each model gets one image and is asked for the 17 COCO keypoints of the person, as absolute pixel coordinates. Its answers are scored against synthetic ground truth from a specialized pose model.

## Data
- `diverse_128`: 128 images at 512×1024, each showing one full-body person. Clothing, backgrounds and poses vary.
- Ground truth: the **ViTPose+ Huge** COCO head (`usyd-community/vitpose-plus-huge`, `dataset_index=0`), run on the top person box from **RT-DETR** (`PekingU/rtdetr_r50vd_coco_o365`). Keypoints with confidence below `visibility_threshold` (0.3) are not scored.
- Review the GT in `gt/contact_sheet.jpg` and `gt/overlays/`. To fix individual cases without editing `gt.json`, create `gt/gt_overrides.json`:
  ```json
  {"drop_images": ["image_123"], "drop_keypoints": {"image_456": ["left_wrist"]}}
  ```

## Protocol
- The prompt is the same for every model (`prompt.py`, version `v1`). It states the image size and coordinate convention, and defines left and right as **the person's own** sides. It asks for a JSON object `{"keypoints": {name: [x, y] | null}}`.
- The image is sent at original resolution with `temperature=0`. A JSON schema is enforced where the provider supports it, and the client falls back automatically otherwise. Each raw record notes whether the schema and temperature were actually applied.
- Each model runs **`n_runs` (default 3)** times. Results are reported as mean ± std across runs.

## Metrics
| Metric | Definition |
|---|---|
| AP (OKS .50:.95) | Single-instance COCO AP: the fraction of images with OKS ≥ t, averaged over t ∈ {0.50, …, 0.95} |
| Mean OKS | COCO OKS with COCO sigmas. The scale is the GT bbox area, which is more lenient than COCO's segment area |
| PCK@a | Fraction of scored keypoints within a · torso diameter of the GT. Torso diameter is the mean shoulder-to-opposite-hip distance, about 290 px here. Bbox normalization is available in the config, but it is too lenient on this dataset: a constant mean pose scores PCK@0.1 = 0.96 |
| MPJPE | Mean pixel error over keypoints that were predicted |
| Missing | Scored GT keypoints the model returned `null` for (or omitted) |
| L/R swap | Left/right pairs where the crossed assignment fits the GT better than the straight one |
| Parse fail | Responses with no usable keypoint JSON. These count as all keypoints missing |
| Spread / Null flip | Run-to-run consistency: RMS distance (px) to the across-run centroid, and how often a keypoint is null in some runs but not others |
| `baseline/mean-pose-loo` | Predicts the leave-one-out average GT pose for every image. It shows how much the image prior alone scores |

## Running
```bash
uv sync
uv run pytest                                                   # metric + parser tests
uv run python -m keypoints_2d.generate_gt                       # ~75 s on Apple M1 (MPS)
uv run python -m keypoints_2d.run_vlm --model deepseek/deepseek-v4.1-flash --limit 2   # smoke test
uv run python -m keypoints_2d.run_vlm --test                    # cheap DeepSeek models, all images × n_runs
uv run python -m keypoints_2d.run_vlm --all                     # flagship `models` from config.yaml
uv run python -m keypoints_2d.evaluate                          # -> results/summary.md (+ CSVs)
uv run python -m keypoints_2d.plot                              # -> results/plots/pck0.1_vs_{effort,cost,latency}.png (--metric pck@0.05 etc.)
uv run python -m keypoints_2d.plot --readme                     # -> assets/ (the figures below)
uv run python -m keypoints_2d.visualize --model <slug> --run 0  # overlays, worst/best grids
uv run --group hf python -m keypoints_2d.upload_hf              # -> private HF dataset (images, GT, predictions, reports)
```
`upload_hf` writes the Parquet configs `images`, `predictions` and `leaderboard`, plus the raw responses and the plots, and pushes them in one commit (`--dry-run` builds the export without uploading). The images are an SHHQ-1.0 sample and must not be redistributed, so the repo is private by default and `--public` requires `--no-images`.

Responses are cached in `results/<model>/run_<k>/raw/<image>.json`, so re-running only sends requests that are missing. Failed requests are written to `*.error.json` and retried on the next invocation. Raising `--runs` adds new runs without repeating the old ones. Requires `OPENROUTER_API_KEY`.

## Results
Results are from 2026-11-28: 128 images, **1 run per model and effort level**, via OpenRouter. Differences of about 1 point or less are within run-to-run noise.

![PCK@0.1 and PCK@0.05 by reasoning effort](assets/pck_by_effort.png)

| Model | Effort | PCK@0.1 | PCK@0.05 | AP | $ per run | Latency (s/image) |
|---|---|---|---|---|---|---|
| Gemini 4 Neon | low | 93.8% | 76.7% | 0.977 | 3.22 | 12.7 |
| | medium | 93.7% | 76.8% | 0.989 | 4.62 | 19.2 |
| | high | **94.0%** | **77.5%** | 0.989 | 8.52 | 36.7 |
| GPT-6.2 Astra | low | 92.6% | 70.4% | 0.989 | 2.69 | 5.0 |
| | medium | 93.9% | 71.1% | 0.989 | 2.86 | 4.9 |
| | high | 93.5% | 70.9% | **0.995** | 4.88 | 16.1 |
| Claude Fable 5.2 | low | 85.4% | 61.7% | 0.959 | 2.32 | 4.1 |
| | medium | 86.5% | 62.7% | 0.957 | 2.32 | 4.1 |
| | high | 87.2% | 61.6% | 0.956 | 2.35 | 4.2 |
| Mean-pose baseline | — | 57.3% | 26.0% | 0.738 | — | — |

- **Reasoning effort barely moves precision.** PCK@0.05 changes by at most about 1 point across efforts for every model. Each model stays in its own band: Gemini about 77%, GPT about 71%, Claude about 62%. The limit seems to be perception (how finely the model sees the image), not reasoning.
- **Claude gains from effort only at the coarser threshold.** PCK@0.1 rises from 85.4% to 87.2%, while PCK@0.05 stays flat. Its cost and latency barely change across efforts.
- **Gemini low is the best value.** It nearly matches Gemini high at 0.38× the cost and 0.35× the latency, and it beats every GPT and Claude setting on PCK@0.05.

![Example predictions of the three models on one image](assets/example_predictions.jpg)

The example above is chosen automatically as the image where the three models disagree most (high effort, every model above 0.5 OKS). It shows one of the hardest cases, not a typical one. The dashed skeleton is the ground truth.

The full reports (`summary.md`, CSVs, per-image scores and the cost and latency plots) are written to the gitignored `results/` folder by `evaluate` and `plot`.
