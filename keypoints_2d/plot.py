"""Plot accuracy (PCK by default) against reasoning effort, cost and latency: one figure each,
one line per model connecting its efforts (low -> medium -> high).

Usage:
    uv run python -m keypoints_2d.evaluate   # refresh results/summary.csv first
    uv run python -m keypoints_2d.plot                     # PCK@0.1
    uv run python -m keypoints_2d.plot --metric pck@0.05

    uv run python -m keypoints_2d.plot --readme            # README figures -> keypoints_2d/assets/

Writes <results_dir>/plots/<metric>_vs_{effort,cost,latency}.{png,svg}
(or, with --readme, keypoints_2d/assets/pck_by_effort.png, example_predictions.jpg).
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, PercentFormatter  # noqa: E402

from keypoints_2d.data import load_config, resolve  # noqa: E402
from keypoints_2d.evaluate import BASELINE_NAME  # noqa: E402

EFFORT_ORDER = ["default", "none", "minimal", "low", "medium", "high", "xhigh", "max"]

# Fixed provider -> (color, marker). First three slots of a CVD-validated categorical palette;
# the marker shape is a secondary encoding so identity never rests on color alone.
PROVIDER_STYLE = {
    "anthropic": ("#f47230", "s"),
    "openai": ("#00b894", "D"),
    "google": ("#257de0", "o"),
}
FALLBACK_STYLE = ("#6a4ce2", "^")
PRETTY = {
    "anthropic/claude-fable-5.2": "Claude Fable 5.2",
    "openai/gpt-6.2-astra": "GPT-6.2 Astra",
    "google/gemini-4-neon": "Gemini 4 Neon",
}
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#6b6b6b", "#ececec", "#ffffff"

METRIC_TEXT = {
    "pck@0.05": ("PCK@0.05", "keypoints within 0.05 × torso diameter of ground truth"),
    "pck@0.1": ("PCK@0.1", "keypoints within 0.1 × torso diameter of ground truth"),
    "pck@0.2": ("PCK@0.2", "keypoints within 0.2 × torso diameter of ground truth"),
    "oks": ("Mean OKS", "COCO object keypoint similarity"),
    "ap": ("AP", "COCO AP over OKS thresholds .50:.95"),
}


def effort_rank(e: str) -> int:
    return EFFORT_ORDER.index(e) if e in EFFORT_ORDER else len(EFFORT_ORDER)


def load_summary(path) -> dict[str, dict]:
    rows: dict[str, dict] = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[r["model"]]["n_runs"] = int(r["n_runs"])
            rows[r["model"]][r["metric"]] = float(r["mean"]) if r["mean"] else math.nan
    return rows


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(axis="both", length=0, colors=TEXT_2, labelsize=10, pad=6)
    ax.tick_params(axis="x", which="minor", length=0)


def header(fig, title: str, subtitle: str, groups: dict) -> None:
    fig.text(0.06, 0.965, title, fontsize=15, fontweight="bold", color=TEXT, va="top")
    fig.text(0.06, 0.905, subtitle, fontsize=10, color=TEXT_2, va="top", linespacing=1.5)
    handles = []
    for base in groups:
        color, marker = PROVIDER_STYLE.get(base.split("/")[0], FALLBACK_STYLE)
        handles.append(Line2D([], [], color=color, lw=2.4, marker=marker, markersize=7,
                              markeredgecolor=SURFACE, markeredgewidth=1.2, label=PRETTY.get(base, base)))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.825), ncol=len(handles),
               frameon=False, fontsize=10, handlelength=2.2, columnspacing=1.8, labelcolor=TEXT)


def draw_lines(ax, groups: dict, xfn, metric: str) -> None:
    for base, pts in groups.items():
        color, marker = PROVIDER_STYLE.get(base.split("/")[0], FALLBACK_STYLE)
        xs, ys = [xfn(e, s) for e, s in pts], [s[metric] for _, s in pts]
        ax.plot(xs, ys, color=color, lw=2.4, zorder=2, solid_capstyle="round")
        ax.scatter(xs, ys, s=70, marker=marker, color=color, edgecolors=SURFACE, linewidths=1.6, zorder=3)


class LabelPlacer:
    """Greedy label placement: for each point try a few offsets and keep the first whose text box
    avoids every marker, every line segment and every label placed so far."""

    CANDIDATES = [(9, 0, "left", "center"), (-9, 0, "right", "center"), (0, 9, "center", "bottom"),
                  (0, -9, "center", "top"), (8, 7, "left", "bottom"), (8, -7, "left", "top"),
                  (-8, 7, "right", "bottom"), (-8, -7, "right", "top")]

    def __init__(self, ax, groups: dict, xfn, metric: str, marker_px: float = 5.0):
        self.ax, self.fig = ax, ax.figure
        self.fig.canvas.draw()
        self.renderer = self.fig.canvas.get_renderer()
        to_px = ax.transData.transform
        self.points, self.segments = [], []
        for pts in groups.values():
            xy = [tuple(to_px((xfn(e, s), s[metric]))) for e, s in pts]
            self.points += xy
            self.segments += list(zip(xy, xy[1:]))
        self.r = marker_px * self.fig.dpi / 72
        self.taken = []

    def _hits(self, bb) -> bool:
        pad = 2 * self.fig.dpi / 72
        x0, y0, x1, y1 = bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad
        inside = lambda px, py: x0 <= px <= x1 and y0 <= py <= y1  # noqa: E731
        if any(x0 - self.r <= px <= x1 + self.r and y0 - self.r <= py <= y1 + self.r for px, py in self.points):
            return True
        for (ax_, ay), (bx, by) in self.segments:
            if any(inside(ax_ + (bx - ax_) * t / 40, ay + (by - ay) * t / 40) for t in range(41)):
                return True
        ax_bb = self.ax.get_window_extent()
        if x0 < ax_bb.x0 or x1 > ax_bb.x1 + 40 * self.fig.dpi / 72:
            return True
        return any(bb.overlaps(t) for t in self.taken)

    def add(self, text: str, xy, candidates=None, **kw):
        first = None
        for dx, dy, ha, va in candidates or self.CANDIDATES:
            ann = self.ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, **kw)
            bb = ann.get_window_extent(self.renderer)
            if not self._hits(bb):
                if first is not None:
                    first.remove()
                self.taken.append(bb)
                return ann
            if first is None:
                first = ann
            else:
                ann.remove()
        self.taken.append(first.get_window_extent(self.renderer))  # nothing fits: keep the first choice
        return first


def prepare(rows: dict[str, dict], metric: str):
    """Group complete results by base model (efforts sorted) -> (groups, efforts, ylim, skipped)."""
    groups: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    skipped = []
    for label, s in rows.items():
        if label == BASELINE_NAME:
            continue
        expected = s["n_runs"] * s.get("n_images", math.nan)
        if s.get("n_records", expected) < expected:  # missing images count as failures -> misleading
            skipped.append(f"{PRETTY.get(label.split('@')[0], label.split('@')[0])} @ {label.split('@')[-1]} "
                           f"({int(s['n_records'])}/{int(expected)} images)")
            continue
        base, _, effort = label.partition("@")
        groups[base].append((effort or "default", s))
    for base in groups:
        groups[base].sort(key=lambda p: effort_rank(p[0]))
    # Legend / drawing order: best model first.
    groups = dict(sorted(groups.items(), key=lambda kv: -max(s[metric] for _, s in kv[1])))
    efforts = sorted({e for pts in groups.values() for e, _ in pts}, key=effort_rank)
    vals = [s[metric] for pts in groups.values() for _, s in pts]
    lo, hi = min(vals), max(vals)
    pad = max(0.01, (hi - lo) * 0.12)
    return groups, efforts, (lo - pad, min(1.0, hi + pad)), skipped


def run_info(rows: dict[str, dict], groups: dict) -> tuple[int, str]:
    n_images = int(next(iter(groups.values()))[0][1].get("n_images", 0)) if groups else 0
    runs = sorted({s["n_runs"] for pts in groups.values() for _, s in pts})
    runs_txt = f"{runs[0]} run{'s' if runs[0] > 1 else ''}" if len(runs) == 1 else f"{runs[0]}–{runs[-1]} runs"
    return n_images, runs_txt


def percent_y(ax, ylim) -> None:
    ax.set_ylim(*ylim)
    # Whole-percent tick step giving ~4-7 ticks, so labels never round (e.g. 72.5% -> "73%").
    span_pp = 100 * (ylim[1] - ylim[0])
    step = next((st for st in (1, 2, 5, 10, 20) if span_pp / st <= 7), 25)
    ax.yaxis.set_major_locator(MultipleLocator(step / 100))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def draw_effort_axes(ax, groups: dict, efforts: list[str], ylim, metric: str) -> None:
    style_axes(ax)
    xfn = lambda e, s: efforts.index(e)  # noqa: E731
    draw_lines(ax, groups, xfn, metric)
    ax.set_xticks(range(len(efforts)), efforts)
    ax.set_xlim(-0.35, len(efforts) - 0.65)
    percent_y(ax, ylim)
    placer = LabelPlacer(ax, groups, xfn, metric)
    right = [c for c in LabelPlacer.CANDIDATES if c[2] != "right"]
    left = [c for c in LabelPlacer.CANDIDATES if c[2] != "left"]
    # Direct value labels at the line ends (start only when the line starts at the first effort).
    for pts in groups.values():
        (e0, s0), (e1, s1) = pts[0], pts[-1]
        placer.add(f"{100 * s1[metric]:.1f}%", (efforts.index(e1), s1[metric]), right, fontsize=9.5, color=TEXT)
        if len(pts) > 1 and efforts.index(e0) == 0:
            placer.add(f"{100 * s0[metric]:.1f}%", (efforts.index(e0), s0[metric]), left, fontsize=9.5, color=TEXT_2)


def set_fonts() -> None:
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                         "svg.fonttype": "none"})


def metric_figures(rows: dict[str, dict], metric: str, out_dir) -> None:
    m_short, m_long = METRIC_TEXT[metric]
    groups, efforts, ylim, skipped = prepare(rows, metric)
    n_images, runs_txt = run_info(rows, groups)
    base_txt = f" · mean-pose baseline {100 * rows[BASELINE_NAME][metric]:.1f}%" if BASELINE_NAME in rows else ""
    subtitle = f"Share of {m_long}\n{n_images} images, {runs_txt} per model{base_txt}"
    footnote = ("Not shown, run incomplete: " + "; ".join(skipped)) if skipped else ""

    figures = {
        "effort": (f"{m_short} by reasoning effort", "Reasoning effort"),
        "cost": (f"{m_short} vs. cost", "Cost per run of 128 images (USD, log scale)"),
        "latency": (f"{m_short} vs. latency", "Mean latency per image (seconds, log scale)"),
    }
    xkeys = {"cost": "cost_per_run", "latency": "latency_mean_s"}

    for kind, (title, xlabel) in figures.items():
        fig, ax = plt.subplots(figsize=(7.6, 5.6), facecolor=SURFACE)
        fig.subplots_adjust(left=0.11, right=0.88, top=0.72, bottom=0.17 if footnote else 0.14)
        if kind == "effort":
            draw_effort_axes(ax, groups, efforts, ylim, metric)
        else:
            style_axes(ax)
            xkey = xkeys[kind]
            draw_lines(ax, groups, lambda e, s: s[xkey], metric)
            ax.set_xscale("log")
            ax.margins(x=0.12)
            fmt = (lambda v, _: f"${v:g}") if kind == "cost" else (lambda v, _: f"{v:g}s")
            ax.xaxis.set_major_formatter(FuncFormatter(fmt))
            ax.xaxis.set_minor_locator(LogLocator(subs=(2, 3, 5)))
            ax.xaxis.set_minor_formatter(FuncFormatter(fmt))
            ax.tick_params(axis="x", which="minor", labelsize=10, colors=TEXT_2, pad=6)
            percent_y(ax, ylim)
            placer = LabelPlacer(ax, groups, lambda e, s: s[xkey], metric)
            for pts in groups.values():
                for e, s in pts:
                    placer.add(e, (s[xkey], s[metric]), fontsize=9, color=TEXT_2, zorder=4)
        ax.set_xlabel(xlabel, fontsize=10, color=TEXT_2, labelpad=8)
        header(fig, title, subtitle, groups)
        if footnote:
            fig.text(0.06, 0.02, footnote, fontsize=8.5, color=TEXT_2)

        stem = f"{metric.replace('@', '')}_vs_{kind}"
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"{stem}.{ext}", dpi=220, facecolor=SURFACE)
        plt.close(fig)
        print(f"plot -> {out_dir / stem}.png")
    if skipped:
        print("skipped incomplete: " + "; ".join(skipped))


def readme_effort_figure(rows: dict[str, dict], out_path) -> None:
    """Two panels, PCK@0.1 and PCK@0.05 vs reasoning effort, for the README."""
    metrics = ["pck@0.1", "pck@0.05"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), facecolor=SURFACE)
    fig.subplots_adjust(left=0.065, right=0.93, top=0.7, bottom=0.12, wspace=0.28)
    groups = None
    for ax, metric in zip(axes, metrics):
        groups, efforts, ylim, _ = prepare(rows, metric)
        draw_effort_axes(ax, groups, efforts, ylim, metric)
        m_short, _ = METRIC_TEXT[metric]
        radius = metric.split("@")[1]
        ax.set_title(f"{m_short}  ·  within {radius} × torso diameter", loc="left", fontsize=11,
                     color=TEXT, pad=12, fontweight="bold")
        ax.set_xlabel("Reasoning effort", fontsize=10, color=TEXT_2, labelpad=8)
    # Legend order from the first panel; keep it identical across panels.
    groups, *_ = prepare(rows, metrics[0])
    n_images, runs_txt = run_info(rows, groups)
    base = rows.get(BASELINE_NAME, {})
    base_txt = (f" · mean-pose baseline {100 * base['pck@0.1']:.1f}% / {100 * base['pck@0.05']:.1f}%"
                if base else "")
    fig.text(0.04, 0.965, "COCO-17 keypoints: accuracy by reasoning effort", fontsize=15, fontweight="bold",
             color=TEXT, va="top")
    fig.text(0.04, 0.9, f"PCK = share of keypoints within a fraction of the torso diameter (~290 px) of ground "
             f"truth · {n_images} images, {runs_txt} per model{base_txt}", fontsize=10, color=TEXT_2, va="top")
    handles = []
    for b in groups:
        color, marker = PROVIDER_STYLE.get(b.split("/")[0], FALLBACK_STYLE)
        handles.append(Line2D([], [], color=color, lw=2.4, marker=marker, markersize=7, markeredgecolor=SURFACE,
                              markeredgewidth=1.2, label=PRETTY.get(b, b)))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.035, 0.86), ncol=len(handles), frameon=False,
               fontsize=10, handlelength=2.2, columnspacing=1.8, labelcolor=TEXT)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"plot -> {out_path}")


def readme_example_figure(cfg: dict, rows: dict[str, dict], out_path, image_id: str | None, effort: str) -> None:
    """GT + each model's prediction on one image (models at `effort`)."""
    import matplotlib.patheffects as pe

    from common.imaging import load_image
    from keypoints_2d.coco import SKELETON
    from keypoints_2d.data import keypoints_from_json, load_gt, load_predictions
    from keypoints_2d.metrics import metric_keys, per_image_stats

    groups, *_ = prepare(rows, "pck@0.1")
    labels = [f"{b}@{effort}" for b in groups if f"{b}@{effort}" in rows]
    gt = load_gt(cfg)
    e = cfg["eval"]
    keys = metric_keys(e["pck_thresholds"], e["oks_thresholds"])
    ki = {k: keys.index(k) for k in ("oks", "pck@0.05", "pck@0.1")}

    def scores(label: str) -> dict[str, dict]:
        out = {}
        for iid, rec in load_predictions(cfg, label).get(0, {}).items():
            if iid not in gt:
                continue
            g = gt[iid]
            pred = keypoints_from_json(rec.get("keypoints"))
            num, den = per_image_stats(pred, g.keypoints, g.visible, g.bbox, g.area, bool(rec.get("parse_error")),
                                       e["pck_thresholds"], e["oks_thresholds"], e.get("pck_normalize", "torso"))
            out[iid] = {"pred": pred, **{k: num[j] / den[j] if den[j] else math.nan for k, j in ki.items()}}
        return out

    per_model = {lab: scores(lab) for lab in labels}
    if image_id is None:  # models disagree most (PCK@0.1 first, then @0.05), no outright failures
        common = set.intersection(*(set(m) for m in per_model.values()))
        cands = [i for i in common if all(per_model[lab][i]["oks"] > 0.5 for lab in labels)]
        image_id = max(sorted(cands), key=lambda i: (
            2 * np.ptp([per_model[lab][i]["pck@0.1"] for lab in labels])
            + np.ptp([per_model[lab][i]["pck@0.05"] for lab in labels])))
    g = gt[image_id]
    img = np.asarray(load_image(resolve(cfg["data_dir"]) / g.file))

    x, y, w, h = g.bbox
    m = 0.06 * h
    x0, x1 = max(0, x - m), min(img.shape[1], x + w + m)
    y0, y1 = max(0, y - m), min(img.shape[0], y + h + m)

    stroke = [pe.Stroke(linewidth=4.4, foreground="#000000", alpha=0.6), pe.Normal()]
    halo = [pe.Stroke(linewidth=3.4, foreground="#ffffff", alpha=0.9), pe.Normal()]
    GT = "#191919"

    def skeleton(ax, kps, color, lw, ms, alpha=1.0, effects=None, mask=None, ls="-", edge="#000000"):
        ok = ~np.isnan(kps).any(1)
        if mask is not None:
            ok &= mask
        for a, b in SKELETON:
            if ok[a] and ok[b]:
                ax.plot(kps[[a, b], 0], kps[[a, b], 1], color=color, lw=lw, alpha=alpha, ls=ls, solid_capstyle="round",
                        dash_capstyle="round", path_effects=effects)
        ax.scatter(kps[ok, 0], kps[ok, 1], s=ms, color=color, edgecolors=edge, linewidths=0.8, alpha=alpha,
                   zorder=3)

    n = 1 + len(labels)
    panel_h = 3.1 * (y1 - y0) / (x1 - x0)
    fig_h = panel_h + 1.05
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, fig_h), facecolor=SURFACE)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.95 / fig_h, bottom=0.01, wspace=0.04)
    for ax in axes:
        ax.imshow(img)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.axis("off")
    skeleton(axes[0], g.keypoints, GT, 2.4, 18, effects=halo, mask=g.visible, edge="#ffffff")
    axes[0].set_title("Ground truth\nViTPose+ Huge", fontsize=10.5, color=TEXT, loc="left")
    for ax, lab in zip(axes[1:], labels):
        r = per_model[lab][image_id]
        color, _ = PROVIDER_STYLE.get(lab.split("/")[0], FALLBACK_STYLE)
        skeleton(ax, g.keypoints, GT, 1.4, 8, alpha=0.85, mask=g.visible, ls=(0, (2, 1.5)), effects=halo,
                 edge="#ffffff")
        skeleton(ax, r["pred"], color, 2.4, 18, effects=stroke)
        ax.set_title(f"{PRETTY.get(lab.split('@')[0], lab)}\nPCK@0.1 {100 * r['pck@0.1']:.0f}% · "
                     f"PCK@0.05 {100 * r['pck@0.05']:.0f}%", fontsize=10.5, color=TEXT, loc="left")
    fig.text(0.01, 1 - 0.1 / fig_h, f"Example predictions ({effort} effort)", fontsize=13, fontweight="bold",
             color=TEXT, va="top")
    fig.text(0.01, 1 - 0.38 / fig_h, f"{image_id} · dashed skeleton = ground truth", fontsize=9.5,
             color=TEXT_2, va="top")
    fig.savefig(out_path, dpi=150, facecolor=SURFACE, pil_kwargs={"quality": 88})
    plt.close(fig)
    print(f"plot -> {out_path}  (image {image_id})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--metric", default="pck@0.1", choices=list(METRIC_TEXT))
    ap.add_argument("--readme", action="store_true",
                    help="write the README figures to keypoints_2d/assets/ instead of the per-metric plots")
    ap.add_argument("--example-image", default=None, help="image id for the README example (default: auto)")
    ap.add_argument("--example-effort", default="high")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = resolve(cfg["vlm"]["results_dir"])
    rows = load_summary(results_dir / "summary.csv")
    set_fonts()
    if args.readme:
        assets = resolve("keypoints_2d/assets")
        assets.mkdir(exist_ok=True)
        readme_effort_figure(rows, assets / "pck_by_effort.png")
        readme_example_figure(cfg, rows, assets / "example_predictions.jpg", args.example_image, args.example_effort)
    else:
        out_dir = results_dir / "plots"
        out_dir.mkdir(exist_ok=True)
        metric_figures(rows, args.metric, out_dir)


if __name__ == "__main__":
    main()
