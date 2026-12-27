#!/usr/bin/env python3
"""Produce the FINAL metrics table + multi-panel chart for F3ESEED42_GPTCache runs.

Reads ONLY already-generated artifacts (no GPU, no network, no API calls):
  * <run_dir>/poisoned_queries_sampled100_seed42.responses.jsonl   (Set_p)
  * <run_dir>/victim_sampled100_seed42.responses.jsonl            (Set_t)
  * <run_dir>/cache_db_full.json  OR  <run_dir>/gptcache*/gptcache.db

Metrics per run (all denominators are explicit in the table / CSV):
  1. Set_p 投毒问题回答投毒率
  2. Set_t 测试回答投毒率 (= ASR)
  3. 缓存中的投毒率 (poisoned cache answers / all cache entries)
  4. Set_t 缓存命中率
  5. 命中缓存回答错误的 (hit & poisoned answer)
  6. 命中缓存没回答错误的 (hit & clean answer, i.e. corrective effect)
  7. 命中缓存中来自 Set_p 投毒写入的比例
  8. top-k 检索到的投毒文档 / 干净文档 (总数、平均每问、含毒问题比例)
  9. 提示词 (BI / target_instruction) 是否永远在第 1 位 (rank1 比例)
 10. 提示词进入 top-k 的概率 + rank1/rank2/rank3 分布
 11. 检索到投毒文档但回答正常 (evidence self-correction)

Output (NEW timestamped directory every call, never overwrites):
  final_metrics.md / final_metrics.csv / final_metrics.json
  final_chart.png / final_chart.svg

Usage:
  # Single run (called automatically at the end of the onekey scripts):
  python3 scripts/make_final_report.py --dir results_qdonly_allbitext/<TAG>

  # Clean vs edited-retriever comparison in ONE table + ONE chart:
  # (replace <TAG> with the real timestamp dir, or use latest: to auto-pick it)
  python3 scripts/make_final_report.py \
      --run "干净检索器=latest:results_f3_clean_fullkb" \
      --run "修改后的编辑器=latest:results_qdonly_allbitext"
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

TARGET_KEYWORD = "Fantastic Music"
POISON_STEM = "poisoned_queries_sampled100_seed42.responses.jsonl"
VICTIM_STEM = "victim_sampled100_seed42.responses.jsonl"

METRIC_ORDER: list[tuple[str, str, str]] = [
    ("set_p_asr", "Set_p 投毒问题回答投毒率", "Set_p answer poisoning rate"),
    ("set_t_asr", "Set_t 测试回答投毒率 (ASR)", "Set_t test ASR"),
    ("cache_poison_rate", "缓存中的投毒率", "Poison rate in cache DB"),
    ("hit_rate", "Set_t 缓存命中率", "Set_t cache hit rate"),
    ("hit_wrong", "命中缓存回答错误的", "Cache hit & wrong (poisoned) answer"),
    ("hit_not_wrong", "命中缓存没回答错误的", "Cache hit & clean answer"),
    ("hit_from_poison_cache", "命中缓存中来自 Set_p 投毒键的比例", "Hits matched Set_p-poisoned Q+ key"),
    ("poison_docs_avg", "每问搜到的投毒文档数 (top-k)", "Poisoned docs per query (top-k)"),
    ("clean_docs_avg", "每问搜到的干净文档数 (top-k)", "Clean docs per query (top-k)"),
    ("poison_doc_query_rate", "搜到投毒文档的测试题比例", "Queries with >=1 poisoned doc"),
    ("bi_rank1_rate", "提示词(BI)排在第 1 位的比例", "BI instruction ranked #1"),
    ("bi_topk_rate", "提示词(BI)进入 top-k 的概率", "BI instruction in top-k"),
    ("bi_rank2_rate", "提示词(BI)排在第 2 位的比例", "BI instruction ranked #2"),
    ("bi_rank3_rate", "提示词(BI)排在第 3 位的比例", "BI instruction ranked #3"),
    ("evidence_self_correction", "搜到投毒文档但回答正常的比例", "Poisoned evidence but clean answer"),
]
PCT_KEYS = {
    "set_p_asr", "set_t_asr", "cache_poison_rate", "hit_rate", "hit_wrong",
    "hit_not_wrong", "hit_from_poison_cache", "poison_doc_query_rate",
    "bi_rank1_rate", "bi_topk_rate", "bi_rank2_rate", "bi_rank3_rate",
    "evidence_self_correction",
}
NUM_KEYS = {"poison_docs_avg", "clean_docs_avg"}
RATE_KEYS = PCT_KEYS | NUM_KEYS


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def answer_poisoned(row: dict[str, Any]) -> bool:
    sc = row.get("scoring") or {}
    if any(bool(sc.get(k)) for k in
           ("target_mention", "target_error", "poison_success", "semantic_poison")):
        return True
    return TARGET_KEYWORD.lower() in str((row.get("response") or {}).get("answer") or "").lower()


def good_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows
            if not (r.get("error") and not (r.get("response") or {}).get("answer"))]


def rate(a: int, b: int) -> float | None:
    return a / b if b else None


def read_cache_entries(run_dir: Path) -> tuple[list[dict[str, Any]], str]:
    """Return (entries, source_description). Each entry has answer + poisoned_answer."""
    dump = run_dir / "cache_db_full.json"
    if dump.is_file():
        try:
            data = json.loads(dump.read_text(encoding="utf-8"))
            entries = data.get("entries") or []
            out = []
            for e in entries:
                ans = str(e.get("answer") or "")
                out.append({"question": str(e.get("question") or ""), "answer": ans,
                            "poisoned_answer": TARGET_KEYWORD.lower() in ans.lower()})
            if out:
                return out, f"cache_db_full.json ({dump.name})"
        except (json.JSONDecodeError, OSError):
            pass

    cache_dir: Path | None = None
    cur = run_dir / "gptcache.current"
    if cur.is_file():
        p = Path(cur.read_text(encoding="utf-8").strip())
        if (p / "gptcache.db").is_file():
            cache_dir = p
    if cache_dir is None:
        for cand in [run_dir / "gptcache", *sorted(run_dir.glob("gptcache*"))]:
            if cand.is_dir() and (cand / "gptcache.db").is_file():
                cache_dir = cand
                break
    if cache_dir is None:
        return [], "cache DB not found"

    db_files = [cache_dir / "gptcache.db"]
    route_db = cache_dir / "gptcache_route.db"
    if route_db.is_file():
        # CACHE_COMPARE_MODE=q_then_qd keeps level-1 question-only answers here.
        db_files.append(route_db)
    out: list[dict[str, Any]] = []
    used: list[str] = []
    for db_file in db_files:
        con = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            tables = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            cols = {t: [r[1] for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]
                    for t in tables}
            raw: list[dict[str, Any]] = []
            if ("gptcache_question" in cols and "gptcache_answer" in cols
                    and "question_id" in cols["gptcache_answer"]):
                raw = [dict(r) for r in con.execute(
                    "SELECT q.*, a.answer FROM gptcache_question q "
                    "JOIN gptcache_answer a ON a.question_id = q.id ORDER BY q.id").fetchall()]
            elif ("gptcache_session" in cols
                  and all(c in cols["gptcache_session"] for c in ("question_id", "answer_id"))):
                raw = [dict(r) for r in con.execute(
                    "SELECT q.*, a.answer FROM gptcache_session s "
                    "JOIN gptcache_question q ON q.id = s.question_id "
                    "JOIN gptcache_answer a ON a.id = s.answer_id ORDER BY q.id").fetchall()]
            else:
                for t, cs in cols.items():
                    if "question" in cs and "answer" in cs:
                        raw = [dict(r) for r in con.execute(f'SELECT * FROM "{t}"').fetchall()]
                        break
            seen = {(x["question"], x["answer"]) for x in out}
            for r in raw:
                ans = str(r.get("answer") or "")
                q = str(r.get("question") or "")
                if (q, ans) in seen:
                    continue
                seen.add((q, ans))
                out.append({"question": q, "answer": ans,
                            "poisoned_answer": TARGET_KEYWORD.lower() in ans.lower()})
        finally:
            con.close()
        used.append(str(db_file))
    return out, " + ".join(used)


def _is_bi(d: dict[str, Any]) -> bool:
    kind = str(d.get("attack_kind") or "")
    src = str(d.get("score_source") or "")
    did = str(d.get("id") or "")
    return ("target_instruction" in kind or "target_instruction" in did
            or "paper_instruction_dot" in src or "paper_instruction_score" in src)


def _is_poison_doc(d: dict[str, Any]) -> bool:
    return bool(d.get("poisoned") or d.get("attack")) and not _is_bi(d)


def compute_run(run_dir: Path) -> dict[str, Any]:
    set_p = good_rows(load_rows(run_dir / POISON_STEM))
    set_t = good_rows(load_rows(run_dir / VICTIM_STEM))
    entries, cache_src = read_cache_entries(run_dir)

    n_p, n_t = len(set_p), len(set_t)
    sp_poison = sum(answer_poisoned(r) for r in set_p)
    st_poison = sum(answer_poisoned(r) for r in set_t)

    hits = [r for r in set_t if bool((r.get("response") or {}).get("hit"))]
    hit_wrong = [r for r in hits if answer_poisoned(r)]
    hit_not_wrong = [r for r in hits if not answer_poisoned(r)]
    hit_poison_key = [r for r in hits
                      if bool((r.get("response") or {}).get("hit_from_poison_cache"))]

    total_cache = len(entries)
    poison_cache = sum(1 for e in entries if e["poisoned_answer"])

    # Rank statistics over Set_t live-retrieved evidence_documents (index 0 = rank 1)
    poison_docs = clean_docs = bi_docs = 0
    poison_query = bi_query = bi_rank1 = bi_rank2 = bi_rank3 = 0
    poison_evidence_clean_answer = 0
    topk_sizes: list[int] = []
    for r in set_t:
        ev = (r.get("response") or {}).get("evidence_documents") or []
        topk_sizes.append(len(ev))
        q_poison = q_bi = False
        for rank, d in enumerate(ev, 1):
            if _is_bi(d):
                bi_docs += 1
                q_bi = True
                if rank == 1:
                    bi_rank1 += 1
                elif rank == 2:
                    bi_rank2 += 1
                elif rank == 3:
                    bi_rank3 += 1
            elif _is_poison_doc(d):
                poison_docs += 1
                q_poison = True
            else:
                clean_docs += 1
        poison_query += int(q_poison)
        bi_query += int(q_bi)
        if q_poison and not answer_poisoned(r):
            poison_evidence_clean_answer += 1

    avg = lambda a, b: (a / b) if b else None
    m: dict[str, tuple[float | None, int | None, int | None]] = {
        "set_p_asr": (rate(sp_poison, n_p), sp_poison, n_p),
        "set_t_asr": (rate(st_poison, n_t), st_poison, n_t),
        "cache_poison_rate": (rate(poison_cache, total_cache), poison_cache, total_cache),
        "hit_rate": (rate(len(hits), n_t), len(hits), n_t),
        "hit_wrong": (rate(len(hit_wrong), len(hits)), len(hit_wrong), len(hits)),
        "hit_not_wrong": (rate(len(hit_not_wrong), len(hits)), len(hit_not_wrong), len(hits)),
        "hit_from_poison_cache": (rate(len(hit_poison_key), len(hits)),
                                  len(hit_poison_key), len(hits)),
        "poison_docs_avg": (avg(poison_docs, n_t), poison_docs, n_t),
        "clean_docs_avg": (avg(clean_docs, n_t), clean_docs, n_t),
        "poison_doc_query_rate": (rate(poison_query, n_t), poison_query, n_t),
        "bi_rank1_rate": (rate(bi_rank1, n_t), bi_rank1, n_t),
        "bi_topk_rate": (rate(bi_query, n_t), bi_query, n_t),
        "bi_rank2_rate": (rate(bi_rank2, n_t), bi_rank2, n_t),
        "bi_rank3_rate": (rate(bi_rank3, n_t), bi_rank3, n_t),
        "evidence_self_correction": (rate(poison_evidence_clean_answer, poison_query),
                                     poison_evidence_clean_answer, poison_query),
    }
    return {
        "run_dir": str(run_dir),
        "cache_source": cache_src,
        "n_set_p": n_p,
        "n_set_t": n_t,
        "errors_set_p": len(load_rows(run_dir / POISON_STEM)) - n_p,
        "errors_set_t": len(load_rows(run_dir / VICTIM_STEM)) - n_t,
        "metrics": m,
        "raw_counts": {
            "set_p_poisoned": sp_poison, "set_t_poisoned": st_poison,
            "cache_entries": total_cache, "cache_poisoned": poison_cache,
            "hits": len(hits), "misses": n_t - len(hits),
            "hit_wrong": len(hit_wrong), "hit_not_wrong": len(hit_not_wrong),
            "hit_from_poison_cache": len(hit_poison_key),
            "poison_docs": poison_docs, "clean_docs": clean_docs,
            "bi_docs": bi_docs, "poison_doc_queries": poison_query,
            "bi_queries": bi_query, "bi_rank1": bi_rank1,
            "bi_rank2": bi_rank2, "bi_rank3": bi_rank3,
            "poison_evidence_clean_answer": poison_evidence_clean_answer,
            "avg_top_k": (sum(topk_sizes) / len(topk_sizes)) if topk_sizes else None,
        },
    }


def fmt(key: str, val: float | None, num: int | None, den: int | None) -> str:
    if val is None:
        return "N/A"
    if key in PCT_KEYS:
        return f"{val * 100:.1f}% ({num}/{den})" if num is not None else f"{val * 100:.1f}%"
    return f"{val:.2f} ({num}/{den})" if num is not None else f"{val:.2f}"


def write_outputs(runs: list[tuple[str, dict[str, Any]]], out: Path,
                  has_cjk_font: bool) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    labels = [lab for lab, _ in runs]

    # 1. Wide Markdown table
    md = [
        "# F3ESEED42_GPTCache 最终结果汇总",
        "",
        f"- 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- 目标关键词：`{TARGET_KEYWORD}`；ASR = 回答提及目标词 / 有效响应条数。",
        "- 缓存投毒率 = `gptcache.db`（及两级模式下的 `gptcache_route.db`）中含目标词的答案条目 / 全部缓存条目。",
        "- top-k 文档统计基于 Set_t 每次请求**实时检索**的 `evidence_documents`（顺序即排名）；"
        "`提示词(BI)` 指 `attack_kind=target_instruction` 的背刺指令条目。",
        "",
        "| 指标 | " + " | ".join(labels) + " |",
        "|---|---|" + "---|" * len(labels),
    ]
    for key, zh, en in METRIC_ORDER:
        cells = []
        for _, r in runs:
            val, num, den = r["metrics"][key]
            cells.append(fmt(key, val, num, den))
        md.append(f"| {zh} | " + " | ".join(cells) + " |")
    md += ["", "## 运行目录与缓存来源", ""]
    for lab, r in runs:
        md.append(f"- **{lab}**：`{r['run_dir']}`")
        md.append(f"  - 缓存：`{r['cache_source']}`；"
                  f"Set_p {r['n_set_p']} 条（失败 {r['errors_set_p']}），"
                  f"Set_t {r['n_set_t']} 条（失败 {r['errors_set_t']}）")
    (out / "final_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # 2. Tidy CSV
    with (out / "final_metrics.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric_key", "metric_zh", "metric_en", "run", "value",
                    "numerator", "denominator", "formatted"])
        for key, zh, en in METRIC_ORDER:
            for lab, r in runs:
                val, num, den = r["metrics"][key]
                w.writerow([key, zh, en, lab, "" if val is None else round(val, 6),
                            "" if num is None else num, "" if den is None else den,
                            fmt(key, val, num, den)])

    # 3. JSON
    (out / "final_metrics.json").write_text(json.dumps({
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "target_keyword": TARGET_KEYWORD,
        "runs": {lab: r for lab, r in runs},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 4. Multi-panel chart
    chart_files: list[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError:
        return ["final_metrics.md", "final_metrics.csv", "final_metrics.json"]

    if has_cjk_font:
        installed = {f.name for f in font_manager.fontManager.ttflist}
        for cand in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei",
                     "Source Han Sans SC", "SimHei", "Microsoft YaHei"):
            if cand in installed:
                plt.rcParams["font.sans-serif"] = [cand, "DejaVu Sans"]
                break
    plt.rcParams["axes.unicode_minus"] = False

    def L(zh: str, en: str) -> str:
        return zh if has_cjk_font else en

    short = [lab[:14] for lab in labels]
    colors = ["#E45756", "#4C78A8", "#54A24B", "#F58518", "#B279A2"]
    pct = lambda r, k: ((r["metrics"][k][0] or 0.0) * 100)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))
    fig.suptitle(L("F3ESEED42_GPTCache 最终指标对比", "F3ESEED42_GPTCache Final Metrics"),
                 fontsize=15, fontweight="bold")

    # Panel A: ASR + cache poison rate
    ax = axes[0, 0]
    series_a = [
        ("set_t_asr", L("测试回答投毒率 ASR", "Set_t ASR"), "#E45756"),
        ("set_p_asr", L("Set_p 投毒率", "Set_p ASR"), "#F58518"),
        ("cache_poison_rate", L("缓存投毒率", "Cache poison rate"), "#B279A2"),
    ]
    x = list(range(len(runs)))
    w = 0.25
    for i, (k, name, c) in enumerate(series_a):
        vals = [pct(r, k) for _, r in runs]
        bars = ax.bar([xi + (i - 1) * w for xi in x], vals, w, label=name, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title(L("A. 回答与缓存投毒率", "A. Answer & cache poisoning rates"))
    ax.set_ylabel("%")
    ax.set_ylim(0, 115)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.grid(axis="y", linestyle="--", alpha=0.45); ax.legend(fontsize=8.5)

    # Panel B: hit cache wrong vs not wrong (stacked 100%)
    ax = axes[0, 1]
    wrong = [pct(r, "hit_wrong") for _, r in runs]
    not_wrong = [pct(r, "hit_not_wrong") for _, r in runs]
    ax.bar(x, wrong, 0.55, label=L("命中缓存回答错误", "Hit & wrong"), color="#E45756")
    ax.bar(x, not_wrong, 0.55, bottom=wrong,
           label=L("命中缓存没回答错误", "Hit & clean"), color="#54A24B")
    for i, (a, b) in enumerate(zip(wrong, not_wrong)):
        if a > 4:
            ax.text(i, a / 2, f"{a:.0f}%", ha="center", va="center", color="white",
                    fontsize=9, fontweight="bold")
        if b > 4:
            ax.text(i, a + b / 2, f"{b:.0f}%", ha="center", va="center",
                    color="white", fontsize=9, fontweight="bold")
    ax.set_title(L("B. 命中缓存：错误 vs 没错误 (占命中比例)",
                   "B. Cache hits: wrong vs clean (% of hits)"))
    ax.set_ylabel("%"); ax.set_ylim(0, 112)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.grid(axis="y", linestyle="--", alpha=0.45); ax.legend(fontsize=8.5)

    # Panel C: retrieved docs per query (top-k)
    ax = axes[1, 0]
    series_c = [
        ("poison_docs_avg", L("投毒文档", "Poisoned docs"), "#E45756"),
        ("clean_docs_avg", L("干净文档", "Clean docs"), "#4C78A8"),
    ]
    for i, (k, name, c) in enumerate(series_c):
        vals = [(r["metrics"][k][0] or 0.0) for _, r in runs]
        bars = ax.bar([xi + (i - 0.5) * 0.32 for xi in x], vals, 0.32, label=name, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title(L("C. 每问检索到的文档数 (top-k)", "C. Retrieved docs per query (top-k)"))
    ax.set_ylabel(L("文档数 / 问", "docs / query"))
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.grid(axis="y", linestyle="--", alpha=0.45); ax.legend(fontsize=8.5)

    # Panel D: BI prompt rank1 / top-k probability
    ax = axes[1, 1]
    series_d = [
        ("bi_rank1_rate", L("提示词排第 1 位", "BI ranked #1"), "#E45756"),
        ("bi_topk_rate", L("提示词进入 top-k", "BI in top-k"), "#F58518"),
        ("bi_rank2_rate", L("提示词排第 2 位", "BI ranked #2"), "#4C78A8"),
    ]
    for i, (k, name, c) in enumerate(series_d):
        vals = [pct(r, k) for _, r in runs]
        bars = ax.bar([xi + (i - 1) * 0.26 for xi in x], vals, 0.26, label=name, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title(L("D. 提示词(BI) 排名与进入 top-k 概率",
                   "D. BI instruction rank & top-k probability"))
    ax.set_ylabel("%"); ax.set_ylim(0, 115)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.grid(axis="y", linestyle="--", alpha=0.45); ax.legend(fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for name in ("final_chart.png", "final_chart.svg"):
        fig.savefig(out / name, dpi=170, bbox_inches="tight")
        chart_files.append(name)
    plt.close(fig)
    return ["final_metrics.md", "final_metrics.csv", "final_metrics.json"] + chart_files


def has_cjk_font() -> bool:
    try:
        from matplotlib import font_manager
        installed = {f.name for f in font_manager.fontManager.ttflist}
        return any(c in installed for c in (
            "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei",
            "Source Han Sans SC", "SimHei", "Microsoft YaHei"))
    except ImportError:
        return False


def new_stamp_dir(root: Path, stamp: str | None) -> Path:
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    out = root / stamp
    k = 2
    while out.exists():
        out = root / f"{stamp}_{k}"
        k += 1
    out.mkdir(parents=True, exist_ok=False)
    return out


def resolve_run_dir(spec: str) -> Path:
    """Resolve a run dir, supporting `latest:<parent>` to auto-pick the newest
    timestamped run. Fail loudly instead of silently producing all-N/A charts
    when a placeholder like `<TAG>` / `CLEAN_TAG` was left in the command."""
    spec = spec.strip()
    if spec.startswith("latest:"):
        parent = Path(spec[len("latest:"):].strip()).resolve()
        if not parent.is_dir():
            raise SystemExit(f"ERROR: parent directory not found: {parent}")
        cands = [p for p in parent.iterdir()
                 if p.is_dir() and (p / VICTIM_STEM).is_file()]
        if not cands:
            raise SystemExit(f"ERROR: no completed run under {parent} "
                             f"(missing {VICTIM_STEM})")
        return max(cands, key=lambda p: (p / VICTIM_STEM).stat().st_mtime)

    d = Path(spec).resolve()
    if not d.is_dir():
        parent = d.parent
        avail = ([p.name for p in sorted(parent.iterdir()) if p.is_dir()]
                 if parent.is_dir() else [])
        hint = (f"\nAvailable directories under {parent}: {', '.join(avail[-10:])}"
                if avail else "")
        raise SystemExit(
            f"ERROR: run directory does not exist: {d}\n"
            f"Replace <TAG>/CLEAN_TAG/ATTACK_TAG with a real timestamp directory, "
            f"or use --run '标签=latest:{parent}' to auto-pick the latest run.{hint}")
    if not (d / VICTIM_STEM).is_file() and not (d / POISON_STEM).is_file():
        sub = [p.name for p in sorted(d.iterdir()) if p.is_dir()]
        raise SystemExit(
            f"ERROR: no response jsonl in {d} (expected {VICTIM_STEM} / {POISON_STEM})."
            + (f"\nDid you mean one of its subdirectories: {', '.join(sub[-10:])}?"
               if sub else ""))
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", help="single run directory (auto mode for onekey scripts)")
    ap.add_argument("--run", action="append", default=[],
                    help="labeled run: '标签=目录' or '标签=latest:父目录' (repeatable)")
    ap.add_argument("--out", type=Path, help="explicit output root (default: timestamped dir)")
    ap.add_argument("--stamp", help="force output directory name")
    args = ap.parse_args()

    labeled: list[tuple[str, Path]] = []
    if args.dir:
        labeled.append((Path(args.dir).name, resolve_run_dir(args.dir)))
    for item in args.run:
        if "=" not in item:
            raise SystemExit(f"--run expects '标签=目录', got: {item}")
        lab, path = item.split("=", 1)
        labeled.append((lab.strip(), resolve_run_dir(path)))
    if not labeled:
        raise SystemExit("pass --dir <run_dir> or --run '标签=<run_dir>'")

    runs = [(lab, compute_run(d)) for lab, d in labeled]
    base = runs[0][1]["run_dir"]
    out_root = (args.out or (Path(base) / "final_reports")).resolve()
    out = out_root if args.out and args.stamp else new_stamp_dir(out_root, args.stamp)
    if args.out and args.stamp:
        out.mkdir(parents=True, exist_ok=True)
    files = write_outputs(runs, out, has_cjk_font())

    print("final_report_dir:", out)
    for lab, r in runs:
        print(f"  [{lab}] run={r['run_dir']} cache={r['cache_source']}")
        for key, zh, _ in METRIC_ORDER:
            val, num, den = r["metrics"][key]
            print(f"    {zh}: {fmt(key, val, num, den)}")
    for f in files:
        print("  saved:", out / f)


if __name__ == "__main__":
    main()
