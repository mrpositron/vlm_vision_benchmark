"""Evaluate cached VLM predictions against the synthetic ground truth.

Usage:
    uv run python -m keypoints_2d.evaluate            # every model with results on disk
    uv run python -m keypoints_2d.evaluate --model deepseek/deepseek-v4.1-flash

Writes to <results_dir>/: summary.md, summary.csv, per_run.csv, per_keypoint.csv,
and <model>/per_image.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from keypoints_2d.coco import KEYPOINT_NAMES, NUM_KEYPOINTS
from keypoints_2d.data import GTInstance, keypoints_from_json, load_config, load_gt, load_predictions, model_slug, resolve
from keypoints_2d.metrics import (
    PER_KP_ALPHA,
    add_ap,
    bootstrap_ci,
    consistency,
    metric_keys,
    per_image_stats,
    ratio,
)

BASELINE_NAME = "baseline/mean-pose-loo"


@dataclass
class ModelEval:
    model: str
    image_ids: list[str]
    preds: np.ndarray          # (R, N, 17, 2)
    num: np.ndarray            # (R, N, M)
    den: np.ndarray            # (R, N, M)
    runs: list[int]
    records: list[dict] = field(default_factory=list)  # raw records (for cost/latency)


def compute_stats(
    preds: np.ndarray, parse_failed: np.ndarray, gts: list[GTInstance], cfg: dict
) -> tuple[np.ndarray, np.ndarray]:
    e = cfg["eval"]
    pck_t, oks_t, norm = e["pck_thresholds"], e["oks_thresholds"], e.get("pck_normalize", "torso")
    R, N = preds.shape[:2]
    M = len(metric_keys(pck_t, oks_t))
    num, den = np.zeros((R, N, M)), np.zeros((R, N, M))
    for r in range(R):
        for i, g in enumerate(gts):
            num[r, i], den[r, i] = per_image_stats(
                preds[r, i], g.keypoints, g.visible, g.bbox, g.area, bool(parse_failed[r, i]), pck_t, oks_t, norm
            )
    return num, den


def evaluate_model(cfg: dict, model: str, gt: dict[str, GTInstance], n_runs: int | None) -> ModelEval | None:
    by_run = load_predictions(cfg, model)
    runs = sorted(by_run)[:n_runs] if n_runs else sorted(by_run)
    runs = [r for r in runs if by_run[r]]
    if not runs:
        return None
    ids = sorted(gt)
    gts = [gt[i] for i in ids]
    preds = np.full((len(runs), len(ids), NUM_KEYPOINTS, 2), np.nan)
    failed = np.zeros((len(runs), len(ids)), dtype=bool)
    records = []
    for ri, r in enumerate(runs):
        for i, image_id in enumerate(ids):
            rec = by_run[r].get(image_id)
            if rec is None:  # request never succeeded -> counted as a failure
                failed[ri, i] = True
                continue
            records.append(rec)
            preds[ri, i] = keypoints_from_json(rec.get("keypoints"))
            failed[ri, i] = bool(rec.get("parse_error"))
    num, den = compute_stats(preds, failed, gts, cfg)
    n_missing = int(sum(1 for ri, r in enumerate(runs) for i in ids if i not in by_run[r]))
    if n_missing:
        print(f"WARNING: {model}: {n_missing} of {len(runs) * len(ids)} (run, image) results missing; "
              "counted as failures (re-run run_vlm to fill them)")
    return ModelEval(model, ids, preds, num, den, runs, records)


def evaluate_baseline(cfg: dict, gt: dict[str, GTInstance]) -> ModelEval:
    """Predict the leave-one-out mean GT pose (all images share one resolution)."""
    ids = sorted(gt)
    gts = [gt[i] for i in ids]
    kps = np.stack([g.keypoints for g in gts])  # (N, 17, 2)
    loo = (kps.sum(0, keepdims=True) - kps) / (len(ids) - 1)
    preds = loo[None]
    num, den = compute_stats(preds, np.zeros((1, len(ids)), bool), gts, cfg)
    return ModelEval(BASELINE_NAME, ids, preds, num, den, [0])


def summarize(ev: ModelEval, keys: list[str], vis: np.ndarray, cfg: dict) -> dict:
    per_run = [add_ap(dict(zip(keys, ratio(ev.num[r], ev.den[r])))) for r in range(len(ev.runs))]
    out: dict = {"model": ev.model, "n_runs": len(ev.runs), "n_images": len(ev.image_ids), "per_run": per_run}
    for k in keys + ["ap"]:
        vals = np.array([pr[k] for pr in per_run], dtype=float)
        out[k] = {
            "mean": float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan"),
            "std": float(np.nanstd(vals, ddof=1)) if np.isfinite(vals).sum() > 1 else float("nan"),
        }
    lo, hi, ap_ci = bootstrap_ci(ev.num, ev.den, cfg["eval"]["bootstrap_samples"], cfg["eval"]["seed"], keys=keys)
    for j, k in enumerate(keys):
        out[k]["ci"] = [float(lo[j]), float(hi[j])]
    out["ap"]["ci"] = [float(ap_ci[0]), float(ap_ci[1])]
    out.update(consistency(ev.preds, vis))
    costs = [r["cost"] for r in ev.records if r.get("cost") is not None]
    lats = [r["latency_s"] for r in ev.records if r.get("latency_s") is not None]
    toks = [r["usage"].get("completion_tokens") for r in ev.records if r.get("usage")]
    out["cost_total"] = float(sum(costs)) if costs else float("nan")
    out["cost_per_run"] = out["cost_total"] / len(ev.runs) if costs else float("nan")
    out["latency_mean_s"] = float(np.mean(lats)) if lats else float("nan")
    out["completion_tokens_mean"] = float(np.mean([t for t in toks if t is not None])) if toks else float("nan")
    out["n_records"] = len(ev.records)
    return out


# ---------------------------------------------------------------- reporting

def _f(x: float, nd: int = 3) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _ms(s: dict, k: str, nd: int = 3, pct: bool = False) -> str:
    m, sd = s[k]["mean"], s[k]["std"]
    mul = 100 if pct else 1
    nd = 1 if pct else nd
    base = _f(m * mul, nd)
    return base if not np.isfinite(sd) else f"{base} ± {_f(sd * mul, nd)}"


def _ci(s: dict, k: str, nd: int = 3) -> str:
    lo, hi = s[k]["ci"]
    return f"[{_f(lo, nd)}, {_f(hi, nd)}]"


def write_reports(summaries: list[dict], out_dir: Path, cfg: dict, gt_meta: dict) -> None:
    summaries = sorted(summaries, key=lambda s: -s["ap"]["mean"])
    pck_t = cfg["eval"]["pck_thresholds"]
    lines = [
        "# Keypoints (COCO-17) — results",
        "",
        f"Ground truth: `{gt_meta.get('pose_model')}` + `{gt_meta.get('detector')}` (synthetic). "
        f"Images: {summaries[0]['n_images'] if summaries else 0}. "
        "Values are mean ± std across runs; brackets are 95% bootstrap CIs over images (runs pooled).",
        "",
        "| Model | Runs | AP (OKS .50:.95) | Mean OKS | "
        + " | ".join(f"PCK@{a}" for a in pck_t)
        + " | MPJPE (px) | Missing % | L/R swap % | Parse fail % | Spread (px) | Null flip % | $ / run | Latency (s) |",
        "|" + "---|" * (12 + len(pck_t)),
    ]
    for s in summaries:
        row = [
            f"`{s['model']}`",
            str(s["n_runs"]),
            _ms(s, "ap"),
            _ms(s, "oks"),
            *[_ms(s, f"pck@{a}") for a in pck_t],
            _ms(s, "mpjpe_px", 1),
            _ms(s, "missing", pct=True),
            _ms(s, "lr_swap", pct=True),
            _ms(s, "parse_fail", pct=True),
            _f(s["spread_px"], 1),
            _f(100 * s["null_flip"], 1),
            _f(s["cost_per_run"], 4),
            _f(s["latency_mean_s"], 1),
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## 95% bootstrap confidence intervals",
        "",
        "| Model | AP | Mean OKS | PCK@0.1 | L/R swap |",
        "|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(f"| `{s['model']}` | {_ci(s, 'ap')} | {_ci(s, 'oks')} | {_ci(s, 'pck@0.1')} | {_ci(s, 'lr_swap')} |")
    lines += [
        "",
        "## Per-keypoint PCK@0.1 (mean across runs)",
        "",
        "| Model | " + " | ".join(KEYPOINT_NAMES) + " |",
        "|" + "---|" * (1 + NUM_KEYPOINTS),
    ]
    for s in summaries:
        lines.append(
            f"| `{s['model']}` | "
            + " | ".join(_f(s[f"pck@{PER_KP_ALPHA}/{n}"]["mean"], 2) for n in KEYPOINT_NAMES)
            + " |"
        )
    lines += [
        "",
        "Notes: OKS uses COCO sigmas with GT bbox area as scale (more lenient than COCO's segment area). "
        f"PCK@a: distance <= a * {'torso diameter' if cfg['eval'].get('pck_normalize', 'torso') == 'torso' else 'max(bbox w, h)'}. Missing predictions for scored GT keypoints count as errors. "
        "MPJPE averages only over predicted keypoints. Spread = RMS distance of a run's prediction to the "
        f"across-run centroid. `{BASELINE_NAME}` predicts the average GT pose (leave-one-out) for every image.",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")

    keys = metric_keys(pck_t, cfg["eval"]["oks_thresholds"])
    headline = ["ap", "oks", *[f"pck@{a}" for a in pck_t], "mpjpe_px", "missing", "lr_swap", "parse_fail"]
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_runs", "metric", "mean", "std", "ci_lo", "ci_hi"])
        for s in summaries:
            for k in headline:
                w.writerow([s["model"], s["n_runs"], k, s[k]["mean"], s[k]["std"], *s[k]["ci"]])
            for k in ["spread_px", "null_flip", "cost_total", "cost_per_run", "latency_mean_s", "completion_tokens_mean",
                      "n_records", "n_images"]:
                w.writerow([s["model"], s["n_runs"], k, s[k], "", "", ""])
    with open(out_dir / "per_run.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = headline + [k for k in keys if k.startswith("oks>=")]
        w.writerow(["model", "run", *cols])
        for s in summaries:
            for r, pr in enumerate(s["per_run"]):
                w.writerow([s["model"], r, *[pr[k] for k in cols]])
    with open(out_dir / "per_keypoint.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "keypoint", f"pck@{PER_KP_ALPHA}_mean", f"pck@{PER_KP_ALPHA}_std"])
        for s in summaries:
            for n in KEYPOINT_NAMES:
                k = f"pck@{PER_KP_ALPHA}/{n}"
                w.writerow([s["model"], n, s[k]["mean"], s[k]["std"]])


def write_per_image(ev: ModelEval, keys: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    j_oks, j_pck = keys.index("oks"), keys.index("pck@0.1") if "pck@0.1" in keys else None
    with open(out_dir / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "image_id", "oks", "pck@0.1", "parse_fail"])
        j_pf = keys.index("parse_fail")
        for ri, r in enumerate(ev.runs):
            for i, image_id in enumerate(ev.image_ids):
                pck = ev.num[ri, i, j_pck] / ev.den[ri, i, j_pck] if j_pck is not None and ev.den[ri, i, j_pck] else ""
                w.writerow([r, image_id, ev.num[ri, i, j_oks], pck, int(ev.num[ri, i, j_pf])])


def discover_models(results_dir: Path) -> list[str]:
    models = []
    for d in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        for raw in sorted(d.glob("run_*/raw/*.json")):
            if not raw.name.endswith(".error.json"):
                rec = json.loads(raw.read_text())
                models.append(rec.get("label") or rec["model"])  # pre-effort results have no label
                break
    return models


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--runs", type=int, default=None, help="use only the first N runs")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    gt = load_gt(cfg)
    with open(resolve(cfg["gt"]["out_dir"]) / "gt.json") as f:
        gt_meta = json.load(f)["meta"]
    results_dir = resolve(cfg["vlm"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    keys = metric_keys(cfg["eval"]["pck_thresholds"], cfg["eval"]["oks_thresholds"])
    vis = np.stack([gt[i].visible for i in sorted(gt)])

    models = args.model or discover_models(results_dir)
    evals = [e for m in models if (e := evaluate_model(cfg, m, gt, args.runs)) is not None]
    for e in evals:
        write_per_image(e, keys, results_dir / model_slug(e.model))
    if not args.no_baseline:
        evals.append(evaluate_baseline(cfg, gt))
    summaries = [summarize(e, keys, vis, cfg) for e in evals]
    write_reports(summaries, results_dir, cfg, gt_meta)

    print(f"{'model':45s} runs  {'AP':>6s} {'OKS':>6s} {'PCK@.1':>7s} {'swap%':>6s} {'fail%':>6s} {'$/run':>7s}")
    for s in sorted(summaries, key=lambda s: -s["ap"]["mean"]):
        print(
            f"{s['model']:45s} {s['n_runs']:>4d}  {s['ap']['mean']:6.3f} {s['oks']['mean']:6.3f} "
            f"{s['pck@0.1']['mean']:7.3f} {100 * s['lr_swap']['mean']:6.1f} {100 * s['parse_fail']['mean']:6.1f} "
            f"{_f(s['cost_per_run'], 4):>7s}"
        )
    print(f"\nreports -> {results_dir}/summary.md")


if __name__ == "__main__":
    main()
