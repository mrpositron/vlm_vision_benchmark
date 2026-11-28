# VLM Vision Benchmark

Benchmarks of vision capabilities of general-purpose VLMs (Claude, GPT, Gemini, ...) accessed through [OpenRouter](https://openrouter.ai).

| Task | Folder | Ground truth |
|---|---|---|
| 2D human keypoints (COCO-17) | [`keypoints_2d/`](keypoints_2d/) | Synthetic: ViTPose+ Huge + RT-DETR |

## Setup
```bash
uv sync
export OPENROUTER_API_KEY=...
```
Shared code (OpenRouter client, image helpers) is in [`common/`](common/).
