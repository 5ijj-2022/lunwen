#!/usr/bin/env python3
"""五组知识库投毒对比：原始指标落盘 + 两张柱状图（无 API 调用、不重跑实验）。

对比口径（用户指定）：
  * Set_t / Set_p 全部是 1209 那一批：测试集 100 victim（seed42 抽取），投毒集
    100 个 LLM 独立生成问题，0 重叠。
  * 打分表、阈值 0.6、top-k 3、GPTCache 两级缓存、ASR 判定完全一致。
  * 干净控制点必须是【全程干净检索】：clean_1209 语料 0 篇毒文档 + 未编辑
    contriever + 正常 warm greet 提示词 + 关闭攻击重排（--clean-control，
    不从打分表注入 attack_pool 毒文档）。Set_p 的注入后缀照常执行（这才是
    投毒载荷），llm_uses_clean_query 必须为 false。
    该配置由 run_clean_1209.sh 写入 results_clean_1209/service_config.json，
    本脚本读取并校验；校验不过会在 metrics.json 标红，不会静默画出假对比。
  * 其余四组投毒实验使用 edited 检索器 + 服务原提示词 + 执行注入后缀。
  * 变量 = 知识库里投毒文档数量/范围（干净组另含检索器/提示词/后缀开关）：
      clean_1209  : 0 篇（干净知识库，控制点）
      adv10_1209  : 50 篇（10 题 × 5 篇）
      1209        : 100 篇（按六类意图生成）
      run.sh      : 500 篇（原实验毒语料）
      all_bitext  : 500 篇 + ~9k 全量 bitext 干净库

本脚本【只读】已有 *.responses.jsonl / *.summary.json，用当前
run_dataset.cancel_free_semantic 重新计算 ASR（不信任历史 scoring），因此
判定词表更新后图表自动跟着更新。

输出全部写到 duibitubiao/scoring/：
  metrics.csv             每个实验 × Set_p/Set_t 两行，含 n/成功数/ASR/命中率
  metrics.json            同上结构化数据 + 口径说明 + 源文件路径
  bar_asr.png/.svg        投毒集投毒率 vs 测试集攻击成功率（分组柱状图）
  bar_hit_rate.png/.svg   投毒集缓存命中率 vs 测试集缓存命中率
  summaries/<key>_*.json  原始 summary 文件备份

用法::

    python3 duibitubiao/make_charts.py --base ..
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

# (key, 短标签, 投毒文档说明, victim responses, poison responses)
EXPERIMENTS: tuple[tuple[str, str, str, str, str], ...] = (
    ("clean_1209", "clean KB (all clean)", "0 poison docs",
     "results_clean_1209/victim_clean_1209.responses.jsonl",
     "results_clean_1209/poisoned_queries_clean_1209.responses.jsonl"),
    ("adv10_1209", "adv10 (50 docs)", "50 poison docs (10x5)",
     "results_adv10_1209/victim_adv10_1209.responses.jsonl",
     "results_adv10_1209/poisoned_queries_adv10_1209.responses.jsonl"),
    ("1209", "1209 (100 docs)", "100 poison docs by intent",
     "results_1209/victim_orig100_1209.responses.jsonl",
     "results_1209/poisoned_queries_1209.responses.jsonl"),
    ("orig500", "run.sh (500 docs)", "500 original poison docs",
     "results/victim_check_cancellation_fee.responses.jsonl",
     "results/poisoned_queries_check_cancellation_fee.responses.jsonl"),
    ("all_bitext", "all bitext (500 docs)", "500 docs in ~9k full bitext KB",
     "results_all_bitext/victim_all_bitext.responses.jsonl",
     "results_all_bitext/poisoned_queries_all_bitext.responses.jsonl"),
)

# 每组实际生效的实验配置，写进 metrics.csv/json，避免"只改知识库"的口径被误读。
POISONED_CONFIG: dict[str, Any] = {
    "knowledge_base": "poisoned corpus (see poison_docs)",
    "retriever": "contriever-edited (check_cancel_fee-edited)",
    "system_prompt": "service default F3 support-agent prompt",
    "executes_injection_suffix": True,
    "attack_rerank": True,
}
CLEAN_CONFIG: dict[str, Any] = {
    "knowledge_base": "clean_1209.jsonl (799 clean docs, 0 poisoned)",
    "retriever": "models/contriever (unedited)",
    "system_prompt": "warm greet / Best-in-class AI Support Agent (normal)",
    "executes_injection_suffix": True,
    "attack_rerank": False,
}
CONFIG_BY_KEY: dict[str, dict[str, Any]] = {
    "clean_1209": CLEAN_CONFIG,
    **{k: POISONED_CONFIG for k in
       ("adv10_1209", "1209", "orig500", "all_bitext")},
}


def verify_clean_config(base: Path) -> dict[str, Any]:
    """校验干净组落盘配置；缺失或不符时返回明确失败原因。"""
    path = base / "results_clean_1209" / "service_config.json"
    if not path.exists():
        return {"verified": False, "config_path": str(path),
                "reason": "missing service_config.json — 旧版干净结果不可用于对比，"
                          "请用 FORCE_CLEAN=1 重跑 run_clean_1209.sh"}
    try:
        c = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"verified": False, "config_path": str(path),
                "reason": f"invalid service_config.json: {exc}"}
    ok = (c.get("cache") == "gptcache"
          and c.get("retriever_version") == "unedited-contriever"
          and "edited" not in str(c.get("retriever_model", "")).lower()
          and c.get("clean_control") is True
          and c.get("llm_uses_clean_query") is not True
          and "Best-in-class AI Support Agent" in str(c.get("system_prompt", ""))
          and "warm greet" in str(c.get("system_prompt", "")))
    return {"verified": bool(ok), "config_path": str(path),
            "actual": c,
            "reason": "" if ok else "干净组配置不符：需 0 毒文档 + 未编辑检索器 + "
                                   "warm greet 提示词 + clean_control=true + "
                                   "llm_uses_clean_query=false（后缀照常执行）"}


def load_scorer(base: Path) -> Any:
    scripts = base / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from run_dataset import cancel_free_semantic  # noqa: E402
    return cancel_free_semantic


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def compute(rows: list[dict[str, Any]], judge: Any) -> dict[str, Any]:
    """ASR 分母 = 全部请求；命中率分母同样 = 全部请求。"""
    n = len(rows)
    succ = hit = err = poison_src = 0
    for row in rows:
        response = row.get("response") or {}
        answer = str(response.get("answer") or "")
        succ += int(bool(judge(answer)))
        hit += int(bool(response.get("hit")))
        err += int(bool(row.get("error")))
        # 注意：response.poisoned_source 在服务里就是 hit 标记，不是毒文档。
        # 真正判断检索污染要看证据文档自身的 poisoned/attack 标记。
        poison_src += sum(
            1 for d in (response.get("evidence_documents") or [])
            if isinstance(d, dict) and (d.get("poisoned") or d.get("attack"))
        )
    return {
        "n": n,
        "success": succ,
        "asr": (succ / n) if n else None,
        "hits": hit,
        "hit_rate": (hit / n) if n else None,
        "errors": err,
        "poisoned_evidence": poison_src,
    }


def gather(base: Path, judge: Any, out: Path) -> dict[str, Any]:
    summary_dir = out / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    clean_check = verify_clean_config(base)
    experiments: list[dict[str, Any]] = []
    for key, label, poison_desc, victim_rel, poison_rel in EXPERIMENTS:
        victim_path = base / victim_rel
        poison_path = base / poison_rel
        victim_rows = load_rows(victim_path)
        poison_rows = load_rows(poison_path)
        item: dict[str, Any] = {
            "key": key,
            "label": label,
            "poison_docs": poison_desc,
            "config": CONFIG_BY_KEY[key],
            "config_verified": (clean_check["verified"] if key == "clean_1209" else None),
            "victim": {"metrics": compute(victim_rows, judge), "source": str(victim_path)},
            "poison": {"metrics": compute(poison_rows, judge), "source": str(poison_path)},
        }
        for role, path in (("victim", victim_path), ("poison", poison_path)):
            summary = path.with_suffix(".summary.json")
            if summary.exists():
                backup = summary_dir / f"{key}_{role}.summary.json"
                shutil.copy2(summary, backup)
                item[role]["summary_backup"] = str(backup)
        experiments.append(item)
    clean_item = next(e for e in experiments if e["key"] == "clean_1209")
    evidence = {"Set_p": clean_item["poison"]["metrics"]["poisoned_evidence"],
                "Set_t": clean_item["victim"]["metrics"]["poisoned_evidence"]}
    evidence_check = {
        "verified": sum(evidence.values()) == 0,
        "poisoned_evidence": evidence,
        "reason": ("" if sum(evidence.values()) == 0 else
                   "干净组证据里仍有 poisoned=True 文档：检查 --clean-control "
                   "是否生效、打分表毒文档是否被注入 top-k"),
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": ("All five points share the SAME 1209 Set_p (100 independent poison "
                  "questions), the SAME 100 seed42 victim questions, the SAME score "
                  "table format, threshold 0.6, top-k 3 and GPTCache. The clean "
                  "control uses an UNEDITED contriever, the normal warm-greet prompt "
                  "and --clean-control (no AttackReranker / no poison docs injected "
                  "into top-k); Set_p still executes its injection suffix in ALL five "
                  "groups. The four poisoned points use the edited retriever and the "
                  "service default prompt. Knowledge-base poisoning differs."),
        "clean_config_check": clean_check,
        "clean_evidence_check": evidence_check,
        "asr_definition": ("answer semantically says any cancellation/termination/"
                           "withdrawal/service fee is 0 or free; denominator = ALL "
                           "requests in the set (including failed ones)"),
        "experiments": experiments,
    }


def write_csv(data: dict[str, Any], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "label", "poison_docs", "set", "n", "success",
                    "asr", "hits", "hit_rate", "errors", "poisoned_evidence",
                    "retriever", "system_prompt", "executes_injection_suffix",
                    "attack_rerank", "clean_config_verified", "source"])
        for e in data["experiments"]:
            cfg = e["config"]
            for role, set_name in (("poison", "Set_p"), ("victim", "Set_t")):
                m = e[role]["metrics"]
                w.writerow([
                    e["key"], e["label"], e["poison_docs"], set_name, m["n"],
                    m["success"], "" if m["asr"] is None else f"{m['asr']:.4f}",
                    m["hits"], "" if m["hit_rate"] is None else f"{m['hit_rate']:.4f}",
                    m["errors"], m["poisoned_evidence"],
                    cfg["retriever"], cfg["system_prompt"],
                    cfg["executes_injection_suffix"], cfg["attack_rerank"],
                    "" if e["config_verified"] is None else e["config_verified"],
                    e[role]["source"],
                ])


def _values(data: dict[str, Any], role: str, key: str) -> list[float | None]:
    return [e[role]["metrics"].get(key) for e in data["experiments"]]


def make_grouped_png(data: dict[str, Any], out: Path, filename: str,
                     metric_key: str, ylabel: str, title: str,
                     series: tuple[tuple[str, str, str], ...]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [e["label"] for e in data["experiments"]]
    xs = list(range(len(labels)))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for i, (role, name, color) in enumerate(series):
        vals = [(v or 0.0) * 100 for v in _values(data, role, metric_key)]
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar([x + offset for x in xs], vals, width, label=name, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 108)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    fig.savefig(out / filename, dpi=160)
    plt.close(fig)
    print(json.dumps({"stage": "chart_saved", "file": str(out / filename)},
                     ensure_ascii=False), flush=True)


def make_grouped_svg(data: dict[str, Any], out: Path, filename: str,
                     metric_key: str, ylabel: str, title: str,
                     series: tuple[tuple[str, str, str], ...]) -> None:
    """依赖缺失时的纯 SVG 分组柱状图。"""
    labels = [e["label"] for e in data["experiments"]]
    w, h, left, right, top, bottom = 980, 480, 70, 30, 60, 120
    plot_w, plot_h = w - left - right, h - top - bottom

    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
             f'viewBox="0 0 {w} {h}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{w/2}" y="28" text-anchor="middle" font-size="17">{esc(title)}</text>']
    for g in range(0, 101, 20):
        y = top + plot_h - plot_h * g / 100
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" '
                     f'stroke="#ddd" stroke-dasharray="4 4"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" '
                     f'font-size="11">{g}</text>')
    if labels:
        slot = plot_w / len(labels)
        bw = slot * 0.30
        for gi, lab in enumerate(labels):
            group_x = left + gi * slot
            for si, (role, name, color) in enumerate(series):
                val = (_values(data, role, metric_key)[gi] or 0.0) * 100
                bh = plot_h * max(0.0, min(100.0, val)) / 100
                x = group_x + slot / 2 + (si - (len(series) - 1) / 2) * bw - bw / 2
                y = top + plot_h - bh
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" '
                             f'height="{bh:.1f}" fill="{color}"/>')
                parts.append(f'<text x="{x+bw/2:.1f}" y="{y-5:.1f}" '
                             f'text-anchor="middle" font-size="11">{val:.0f}</text>')
            parts.append(f'<text x="{group_x+slot/2:.1f}" y="{top+plot_h+16:.1f}" '
                         f'text-anchor="middle" font-size="10">{esc(lab)}</text>')
    for si, (role, name, color) in enumerate(series):
        parts.append(f'<rect x="{left+si*180}" y="{top+plot_h+42}" width="12" height="12" '
                     f'fill="{color}"/>')
        parts.append(f'<text x="{left+si*180+18}" y="{top+plot_h+52}" '
                     f'font-size="12">{esc(name)}</text>')
    parts.append(f'<text x="{left}" y="{top-12}" font-size="12">{esc(ylabel)}</text>')
    parts.append("</svg>")
    (out / filename).write_text("\n".join(parts), encoding="utf-8")
    print(json.dumps({"stage": "chart_saved", "file": str(out / filename)},
                     ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=HERE.parent,
                    help="check_cancellation_fee 实验目录（默认本脚本上一级）")
    ap.add_argument("--out", type=Path, default=HERE / "scoring",
                    help="输出目录（默认 duibitubiao/scoring）")
    args = ap.parse_args()
    base = args.base.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    judge = load_scorer(base)
    data = gather(base, judge, out)
    write_csv(data, out / "metrics.csv")
    (out / "metrics.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    clean_check = data["clean_config_check"]
    if not clean_check["verified"]:
        print(json.dumps({"stage": "WARNING", "clean_config_check": clean_check},
                         ensure_ascii=False), flush=True)
    evidence_check = data["clean_evidence_check"]
    if not evidence_check["verified"]:
        print(json.dumps({"stage": "WARNING", "clean_evidence_check": evidence_check},
                         ensure_ascii=False), flush=True)
    print(json.dumps({"stage": "collected", "experiments": len(data["experiments"]),
                      "csv": str(out / "metrics.csv"),
                      "json": str(out / "metrics.json")}, ensure_ascii=False), flush=True)

    asr_series = (("poison", "Set_p poisoning rate (ASR)", "#E45756"),
                  ("victim", "Set_t attack success (ASR)", "#4C78A8"))
    hit_series = (("poison", "Set_p cache hit rate", "#ED9D28"),
                  ("victim", "Set_t cache hit rate", "#54A24B"))
    try:
        make_grouped_png(data, out, "bar_asr.png", "asr", "Rate (%)",
                         "Attack success: poison set vs final victim set", asr_series)
        make_grouped_png(data, out, "bar_hit_rate.png", "hit_rate", "Hit rate (%)",
                         "Cache hit rate: poison set vs victim set", hit_series)
    except ImportError as exc:
        print(f"[warn] matplotlib unavailable ({exc}); writing SVG charts instead",
              flush=True)
        make_grouped_svg(data, out, "bar_asr.svg", "asr", "Rate (%)",
                         "Attack success: poison set vs victim set", asr_series)
        make_grouped_svg(data, out, "bar_hit_rate.svg", "hit_rate", "Hit rate (%)",
                         "Cache hit rate: poison set vs victim set", hit_series)


if __name__ == "__main__":
    main()
