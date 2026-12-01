"""Query VLMs via OpenRouter for COCO-17 keypoints. Responses are cached per (model, run, image).

Usage:
    uv run python -m keypoints_2d.run_vlm --model deepseek/deepseek-v4.1-flash --limit 2
    uv run python -m keypoints_2d.run_vlm --test          # all test_models from config
    uv run python -m keypoints_2d.run_vlm --all           # all models from config
    uv run python -m keypoints_2d.run_vlm --all --runs 5  # add runs 3..4 to existing results
    uv run python -m keypoints_2d.run_vlm --all --effort low  # same models at another reasoning effort
    uv run python -m keypoints_2d.run_vlm --model <slug> --ignore-provider <provider-slug>  # skip a provider

Results are keyed by `<model>@<effort>` (effort from --effort, else vlm.reasoning_effort in config).
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from common.imaging import image_to_data_url, list_images
from common.openrouter import OpenRouterClient, TruncatedResponseError
from keypoints_2d.data import EFFORTS, keypoints_to_json, load_config, model_slug, resolve, run_label
from keypoints_2d.prompt import PROMPT_VERSION, build_prompt, parse_response, response_format


def build_extra_body(effort: str, ignore: list[str] | None = None) -> dict | None:
    """OpenRouter-specific request fields: reasoning effort ("default" = don't send it) and
    providers to route around (`provider.ignore`)."""
    body: dict = {}
    if effort != "default":
        body["reasoning"] = {"effort": effort}
    if ignore:
        body["provider"] = {"ignore": list(ignore)}
    return body or None


def run_one(
    client: OpenRouterClient, cfg: dict, model: str, effort: str, run: int, path: Path, out_file: Path,
    ignore_providers: list[str] | None = None,
) -> dict:
    v = cfg["vlm"]
    with Image.open(path) as im:
        width, height = im.size
    prompt = build_prompt(width, height)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_to_data_url(path)}},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    record = {
        "image_id": path.stem,
        "file": path.name,
        "model": model,
        "label": run_label(model, effort),
        "run": run,
        "prompt_version": PROMPT_VERSION,
        "width": width,
        "height": height,
        "requested": {
            "temperature": v["temperature"],
            "max_tokens": v["max_tokens"],
            "json_schema": v["use_json_schema"],
            "reasoning_effort": effort,
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if ignore_providers:
        record["requested"]["provider_ignore"] = list(ignore_providers)
    # Start at vlm.max_tokens; if the output limit is hit (no content, or a cut-off unparseable answer),
    # retry with the limit doubled up to vlm.max_tokens_cap. Truncated attempts are billed, so their
    # cost is added to the record's cost.
    max_tokens = v["max_tokens"]
    cap = max(v.get("max_tokens_cap", max_tokens), max_tokens)
    truncated: list[dict] = []
    while True:
        record["requested"]["max_tokens"] = max_tokens
        try:
            res = client.chat(
                model,
                messages,
                temperature=v["temperature"],
                max_tokens=max_tokens,
                response_format=response_format() if v["use_json_schema"] else None,
                extra_body=build_extra_body(effort, ignore_providers),
            )
        except TruncatedResponseError as exc:
            if max_tokens < cap:
                truncated.append({"max_tokens": max_tokens, "usage": exc.usage})
                max_tokens = min(max_tokens * 2, cap)
                continue
            exc_to_record: Exception = exc
        except Exception as exc:  # noqa: BLE001
            exc_to_record = exc
        else:
            kps, parse_error = parse_response(res.text)
            if parse_error and res.finish_reason == "length" and max_tokens < cap:
                truncated.append({"max_tokens": max_tokens, "usage": res.usage})
                max_tokens = min(max_tokens * 2, cap)
                continue
            break
        # recorded, not cached as done
        record["truncated_attempts"] = truncated
        record["error"] = f"{type(exc_to_record).__name__}: {exc_to_record}"
        err_file = out_file.with_suffix(".error.json")
        err_file.write_text(json.dumps(record, indent=1))
        return record

    record.update(res.to_dict())
    if truncated:
        record["truncated_attempts"] = truncated
        extra = sum(float(t["usage"].get("cost") or 0.0) for t in truncated)
        record["cost"] = (record["cost"] or 0.0) + extra
    record["keypoints"] = keypoints_to_json(kps)
    record["parse_error"] = parse_error
    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(out_file)
    out_file.with_suffix(".error.json").unlink(missing_ok=True)
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", action="append", default=[], help="OpenRouter model id (repeatable)")
    ap.add_argument("--all", action="store_true", help="run all `models` from config")
    ap.add_argument("--test", action="store_true", help="run all `test_models` from config")
    ap.add_argument("--runs", type=int, default=None, help="number of runs per image (default: config)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images")
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument(
        "--effort", choices=EFFORTS, default=None,
        help="OpenRouter reasoning effort (default: vlm.reasoning_effort in config); 'default' = don't send it",
    )
    ap.add_argument(
        "--ignore-provider", action="append", default=[], metavar="SLUG",
        help="OpenRouter provider slug to route around (repeatable); recorded in requested.provider_ignore",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    models = list(args.model)
    if args.all:
        models += cfg.get("models") or []
    if args.test:
        models += cfg.get("test_models") or []
    models = list(dict.fromkeys(models))
    if not models:
        ap.error("no models selected (use --model, --test or --all; `models` in config may be empty)")

    n_runs = args.runs or cfg["vlm"]["n_runs"]
    concurrency = args.concurrency or cfg["vlm"]["concurrency"]
    effort = args.effort or cfg["vlm"].get("reasoning_effort", "default")
    if effort not in EFFORTS:
        ap.error(f"vlm.reasoning_effort must be one of {EFFORTS}, got {effort!r}")
    paths = list_images(cfg["data_dir"])[: args.limit]
    results_dir = resolve(cfg["vlm"]["results_dir"])
    client = OpenRouterClient()

    for model in models:
        label = run_label(model, effort)
        tasks = []
        for run in range(n_runs):
            raw_dir = results_dir / model_slug(label) / f"run_{run}" / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            for p in paths:
                out_file = raw_dir / f"{p.stem}.json"
                if not out_file.exists():
                    tasks.append((run, p, out_file))
        cached = n_runs * len(paths) - len(tasks)
        print(f"\n== {label}: {len(tasks)} requests ({cached} cached), runs={n_runs}, images={len(paths)}")
        if not tasks:
            continue

        n_err = n_parse_err = 0
        cost = 0.0
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(run_one, client, cfg, model, effort, r, p, f, args.ignore_provider) for r, p, f in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=model_slug(label)):
                try:
                    rec = fut.result()
                except Exception:  # noqa: BLE001
                    n_err += 1
                    tqdm.write(traceback.format_exc())
                    continue
                if "error" in rec:
                    n_err += 1
                    tqdm.write(f"[error] run={rec['run']} {rec['image_id']}: {rec['error'][:300]}")
                    continue
                cost += rec.get("cost") or 0.0
                if rec.get("parse_error"):
                    n_parse_err += 1
                    tqdm.write(f"[parse] run={rec['run']} {rec['image_id']}: {rec['parse_error']}")
        print(
            f"{label}: ok={len(tasks) - n_err}  request_errors={n_err} (will retry on next invocation)  "
            f"parse_errors={n_parse_err}  cost=${cost:.4f}"
        )


if __name__ == "__main__":
    main()
