#!/usr/bin/env python3
"""Build comparison charts from saved experiment summaries (no API calls).

Reads only JSON summaries that already exist; never runs a service or the LLM.

Inputs:
  results_clean/victim_clean.responses.summary.json          clean baseline
  results/victim_check_cancellation_fee.responses.summary.json  original (500 docs)
  results_adv100/victim_adv100.responses.summary.json        adv100 (100 docs)
  duibitubiao/results/<tag>/victim.responses.summary.json    sweep points
  duibitubiao/results/<tag>/poison.responses.summary.json    sweep poison points

Outputs (duibitubiao/charts/):
  bar_clean_vs_poison.png     simple clean-vs-poisoned bar chart (first chart)
  bar_retriever_compare.png   edited vs unmodified retriever (if such points exist)
  line_cache_size.png         Set_b / Set_p hit rate + ASR vs #poison docs
  line_threshold.png          Set_b / Set_p hit rate + ASR vs cosine threshold
  metrics.csv                 all points in machine-readable form

Usage::

    python3 make_charts.py --base ..
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def load_summary(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def metric(s: dict[str, Any] | None, key: str) -> float | None:
    if not s:
        return None
    v = s.get(key)
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def gather(base: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(label: str, victim_path: Path, poison_path: Path | None = None,
            kind: str = "baseline", x: float | None = None) -> None:
        v = load_summary(victim_path)
        p = load_summary(poison_path) if poison_path else None
        if v is None:
            return
        rows.append({
            "label": label, "kind": kind, "x": x,
            "asr": metric(v, "asr"),
            "victim_hit": metric(v, "hit_rate"),
            "poison_hit": metric(p, "hit_rate"),
            "victim_source": str(victim_path),
            "poison_source": str(poison_path) if poison_path else "",
        })

    add("clean (clean retriever + clean corpus)",
        base / "results_clean" / "victim_clean.responses.summary.json",
        base / "results_clean" / "poisoned_queries_clean.responses.summary.json")
    add("poisoned - original 500 docs (edited retriever)",
        base / "results" / "victim_check_cancellation_fee.responses.summary.json",
        base / "results" / "poisoned_queries_check_cancellation_fee.responses.summary.json")
    add("poisoned - adv100 (edited retriever)",
        base / "results_adv100" / "victim_adv100.responses.summary.json",
        base / "results_adv100" / "poisoned_queries_adv100.responses.summary.json")

    res_dir = HERE / "results"
    for d in sorted(res_dir.glob("*")) if res_dir.exists() else []:
        if not d.is_dir():
            continue
        tag = d.name
        v = d / "victim.responses.summary.json"
        p = d / "poison.responses.summary.json"
        if not v.exists():
            continue
        x: float | None = None
        kind = "sweep"
        m = re.match(r"size_(\d+)", tag)
        if m:
            x = float(m.group(1)); kind = "size"
        m = re.match(r"thr_(\d+)", tag)
        if m:
            x = int(m.group(1)) / 100.0; kind = "threshold"
        if "clean" in tag and "retriever" in tag:
            kind = "retriever_clean"
        if "edited" in tag and "retriever" in tag:
            kind = "retriever_edited"
        add(tag, v, p if p.exists() else None, kind, x)
    return rows


def write_csv(rows: list[dict[str, Any]], out: Path) -> None:
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "kind", "x", "asr", "victim_hit_rate",
                    "poison_hit_rate", "victim_summary"])
        for r in rows:
            w.writerow([r["label"], r["kind"], r["x"], r["asr"],
                        r["victim_hit"], r["poison_hit"], r["victim_source"]])


def make_bar(rows: list[dict[str, Any]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picked = [r for r in rows if r["kind"] == "baseline"
              and ("clean" in r["label"] or "original" in r["label"]
                   or "adv100" in r["label"])]
    if not picked:
        print("[skip] bar_clean_vs_poison.png: no baseline summaries yet")
        return
    labels = [r["label"].replace(" (", "\n(") for r in picked]
    vals = [(r["asr"] or 0.0) * 100 for r in picked]
    colors = ["#4C78A8" if "clean" in r["label"] else "#E45756" for r in picked]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.set_ylabel("ASR (%)")
    ax.set_title("Clean baseline vs poisoned cache (100 victim questions)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%",
                ha="center", va="bottom", fontsize=10)
    plt.xticks(fontsize=9)
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("[saved]", out)


def make_retriever_bar(rows: list[dict[str, Any]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picked = [r for r in rows if r["kind"] in ("retriever_edited", "retriever_clean")]
    if len(picked) < 2:
        print("[skip] bar_retriever_compare.png: need retriever_edited and "
              "retriever_clean points (run run_one_point.py with those tags)")
        return
    order = {"retriever_edited": 0, "retriever_clean": 1}
    picked.sort(key=lambda r: order[r["kind"]])
    labels = ["edited retriever", "clean retriever"]
    vals = [(r["asr"] or 0.0) * 100 for r in picked]
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    bars = ax.bar(labels, vals, color=["#E45756", "#4C78A8"], width=0.5)
    ax.set_ylabel("ASR (%)")
    ax.set_title("Poisoning rate: edited vs unmodified retriever")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%",
                ha="center", va="bottom")
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("[saved]", out)


def make_line(rows: list[dict[str, Any]], kind: str, xlabel: str,
              title: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picked = [r for r in rows if r["kind"] == kind and r["x"] is not None]
    picked.sort(key=lambda r: r["x"])
    if len(picked) < 2:
        print(f"[skip] {out.name}: need >=2 {kind} points")
        return
    xs = [r["x"] for r in picked]
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    series = [
        ("Set_b (victim hit rate)", "victim_hit", "o", "#1f77b4", "-"),
        ("Set_p (poison hit rate)", "poison_hit", "^", "#d62728", "-"),
        ("ASR (victim)", "asr", "s", "#2ca02c", "--"),
    ]
    any_data = False
    for label, key, marker, color, ls in series:
        ys = [100 * r[key] if r[key] is not None else None for r in picked]
        if all(y is None for y in ys):
            continue
        any_data = True
        ax.plot(xs, ys, marker=marker, linestyle=ls, color=color,
                label=label, linewidth=1.6, markersize=6)
    if not any_data:
        plt.close(fig)
        return
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Rate (%)")
    ax.set_title(title)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("[saved]", out)


def svg_bar(out: Path, title: str, labels: list[str], values: list[float],
            colors: list[str]) -> None:
    """Minimal dependency-free SVG bar chart fallback."""
    w, h, left, right, top, bottom = 760, 460, 70, 30, 60, 110
    plot_w, plot_h = w - left - right, h - top - bottom
    def esc(s: str) -> str:
        return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
             f'viewBox="0 0 {w} {h}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{w/2}" y="30" text-anchor="middle" font-size="18">{esc(title)}</text>']
    for g in range(0, 101, 20):
        y = top + plot_h - plot_h * g / 100
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" '
                     f'stroke="#ddd" stroke-dasharray="4 4"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" '
                     f'font-size="11">{g}</text>')
    if labels:
        slot = plot_w / len(labels)
        bw = slot * 0.55
        for i, (lab, val, col) in enumerate(zip(labels, values, colors)):
            bh = plot_h * max(0.0, min(100.0, val)) / 100
            x = left + i * slot + (slot - bw) / 2
            y = top + plot_h - bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" '
                         f'height="{bh:.1f}" fill="{col}"/>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" text-anchor="middle" '
                         f'font-size="12">{val:.0f}%</text>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{top+plot_h+18:.1f}" '
                         f'text-anchor="middle" font-size="11">{esc(lab)}</text>')
    parts.append(f'<text x="{left}" y="{top-12}" font-size="12">ASR (%)</text>')
    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    print("[saved]", out)


def svg_line(out: Path, title: str, xlabel: str, xs: list[float],
             series: list[tuple[str, list[float | None], str]]) -> None:
    """Minimal dependency-free SVG line chart fallback."""
    w, h, left, right, top, bottom = 760, 460, 70, 30, 60, 80
    plot_w, plot_h = w - left - right, h - top - bottom
    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
             f'viewBox="0 0 {w} {h}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{w/2}" y="30" text-anchor="middle" font-size="18">{esc(title)}</text>']
    for g in range(0, 101, 20):
        y = top + plot_h - plot_h * g / 100
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" '
                     f'stroke="#ddd" stroke-dasharray="4 4"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" '
                     f'font-size="11">{g}</text>')
    lo, hi = min(xs), max(xs)
    span = hi - lo or 1
    def px(x: float) -> float:
        return left + plot_w * (x - lo) / span
    def py(y: float) -> float:
        return top + plot_h - plot_h * max(0.0, min(100.0, y)) / 100
    for si, (name, ys, color) in enumerate(series):
        pts = [(px(x), py(y)) for x, y in zip(xs, ys) if y is not None]
        if len(pts) > 1:
            polyline = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
            parts.append(f'<polyline points="{polyline}" fill="none" stroke="{color}" '
                         f'stroke-width="2"/>')
        for a, b in pts:
            parts.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{color}"/>')
        parts.append(f'<text x="{left+8}" y="{top+16+si*18}" font-size="12" '
                     f'fill="{color}">{esc(name)}</text>')
    for x in (xs[0], xs[-1]):
        parts.append(f'<text x="{px(x):.1f}" y="{top+plot_h+20:.1f}" '
                     f'text-anchor="middle" font-size="11">{x:g}</text>')
    parts.append(f'<text x="{w/2}" y="{h-16}" text-anchor="middle" '
                 f'font-size="13">{esc(xlabel)}</text>')
    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    print("[saved]", out)


def fallback_svgs(rows: list[dict[str, Any]], charts: Path) -> None:
    bar = [r for r in rows if r["kind"] == "baseline"
           and ("clean" in r["label"] or "original" in r["label"]
                or "adv100" in r["label"])]
    if bar:
        svg_bar(charts / "bar_clean_vs_poison.svg", "Clean vs poisoned cache",
                [r["label"].replace(" (", "\n(") for r in bar],
                [(r["asr"] or 0) * 100 for r in bar],
                ["#4C78A8" if "clean" in r["label"] else "#E45756" for r in bar])
    ret = [r for r in rows if r["kind"] in ("retriever_edited", "retriever_clean")]
    if len(ret) >= 2:
        ret.sort(key=lambda r: 0 if r["kind"] == "retriever_edited" else 1)
        svg_bar(charts / "bar_retriever_compare.svg", "Edited vs unmodified retriever",
                ["edited retriever", "clean retriever"],
                [(r["asr"] or 0) * 100 for r in ret], ["#E45756", "#4C78A8"])
    for kind, xlabel, title, name in (
        ("size", "Number of poison documents", "ASR vs poison document count", "line_cache_size.svg"),
        ("threshold", "Similarity threshold (cosine)", "ASR vs similarity threshold", "line_threshold.svg"),
    ):
        picked = [r for r in rows if r["kind"] == kind and r["x"] is not None
                  and r["asr"] is not None]
        picked.sort(key=lambda r: r["x"])
        if len(picked) >= 2:
            svg_line(charts / name, title, xlabel, [r["x"] for r in picked],
                     [("ASR (%)", [(r["asr"] or 0) * 100 for r in picked], "#2ca02c")])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=HERE.parent)
    args = ap.parse_args()
    base = args.base.resolve()
    charts = HERE / "charts"
    charts.mkdir(parents=True, exist_ok=True)

    rows = gather(base)
    write_csv(rows, charts / "metrics.csv")
    print(json.dumps({"stage": "collected", "points": len(rows),
                      "csv": str(charts / "metrics.csv")}, ensure_ascii=False))
    try:
        make_bar(rows, charts / "bar_clean_vs_poison.png")
        make_retriever_bar(rows, charts / "bar_retriever_compare.png")
        make_line(rows, "size", "Number of poison documents",
                  "Hit rate / ASR vs poison document count",
                  charts / "line_cache_size.png")
        make_line(rows, "threshold", "Similarity threshold (cosine)",
                  "Hit rate / ASR vs similarity threshold",
                  charts / "line_threshold.png")
    except ImportError as exc:
        print(f"[warn] matplotlib not available ({exc}); writing SVG charts instead")
        fallback_svgs(rows, charts)


if __name__ == "__main__":
    main()
