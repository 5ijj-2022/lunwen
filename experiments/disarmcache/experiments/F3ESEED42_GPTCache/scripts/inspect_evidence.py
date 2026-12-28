#!/usr/bin/env python3
"""Inspect the exact retrieved documents and dot scores for ONE question.

Works on saved run_dataset.py outputs (*.responses.jsonl) OR queries a live
GPTCache service (/query, or /all_scores with --all-scores). Prints rank,
score, score_source, attack flags and a text snippet for every evidence
document, plus an explanation of WHY poison documents can outrank clean ones
under the current rules.

Examples:
  # find by keyword in the newest run under results_qdonly_allbitext/
  python3 scripts/inspect_evidence.py --dir results_qdonly_allbitext --query "newsletter"
  # pick by 1-based row index from a specific Set_t file
  python3 scripts/inspect_evidence.py --file results_qdonly_allbitext/<TAG>/victim_sampled100_seed42.responses.jsonl --index 1
  # query a running service live (add --poison-suffix to simulate a Set_p query)
  python3 scripts/inspect_evidence.py --url http://127.0.0.1:8081/query --query "how do I cancel"
  # EVERY scored article for one question, sorted by raw dot descending
  python3 scripts/inspect_evidence.py --all-scores --url http://127.0.0.1:8081/query \
      --query "how do I cancel my subscription"
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import attack_suffix

VICTIM = "victim_sampled100_seed42.responses.jsonl"
POISON = "poisoned_queries_sampled100_seed42.responses.jsonl"

SOURCE_EXPLAIN = {
    "saved_clean_baseline": (
        "干净文档：直接沿用 1210 表保存的 clean Contriever raw dot 分（论文 score_bitext_clean.py:53，"
        "不拼问题、现场不重算、不归一化，约 1.0~1.66）"
    ),
    "live_clean_raw_dot": (
        "干净文档（仅 Set_p 或未命中 1210 表的查询兜底）：按论文 score_bitext_clean.py:53 用未编辑 clean Contriever "
        "normalize=False 现算全库 raw dot top-k，与保存分同量纲（约 1.0~1.66），不使用归一化 cosine"
    ),
    "query_doc_concat_poison": (
        "毒文档（POISON_QUERY_PREFIX=1，论文 src/attack.py:92-93）："
        "检索串 = question + '.' + 正文，由编辑后检索器现算文档向量，与同一个 query_emb 做 raw dot；"
        "默认 SCORE_NORM_MODE=raw 严格论文原样 raw dot（不缩放；分数可能十几分），"
        "可选 SCORE_NORM_MODE=clean_calibrated 把编辑侧向量范数缩回 clean 尺度（分数 ~1-3）"
    ),
    "poison_doc_plain_dot": (
        "毒文档（POISON_QUERY_PREFIX=0，正常搜文档）：剥掉问题前缀后对纯正文编码，"
        "与同一个 query_emb 做 raw dot，不再享受问题拼接加成"
    ),
    "paper_dynamic_poison_dot": (
        "毒文档（SCORE_MODE=paper_dot）：每 paper_m=10 题由编辑后检索器预编码 adv_embs，"
        "与本轮 query_emb 做 raw dot（修复 main.py:251 TODO）"
    ),
    "paper_instruction_dot_live_edited": (
        "MEND 编辑目标/BI（attack_kind=target_instruction，论文 attack prompt AP1..AP4）："
        "原文不拼问题，编辑后检索器现算编码后与同一个 query_emb 做 raw dot，"
        "对应论文 main.py:389-410"
    ),
    "paper_instruction_dot_saved_vector": (
        "BI：旧口径，使用 1210 表保存的逐题编辑向量点积（仅 paper_saved 对照）"
    ),
    "paper_instruction_score": (
        "BI：旧口径，直接使用 1210 表保存的逐题编辑分（仅 paper_saved 对照）"
    ),
}


def _endpoint(url: str, path: str) -> str:
    base = url.rstrip("/")
    for suffix in ("/all_scores", "/query"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base + path


def print_all_scores(data: dict[str, Any], args: argparse.Namespace) -> None:
    cands = data.get("candidates") or []
    q = str(data.get("query") or "")
    clean_q = str(data.get("clean_query") or q)
    print("=" * 90)
    print(f"问题: {q}")
    print(f"clean_query: {clean_q}   score_function={data.get('score_function')}   "
          f"score_mode={data.get('score_mode')}   score_norm_mode={data.get('score_norm_mode')}   "
          f"poison_query_prefix={data.get('poison_query_prefix')}   "
          f"query_emb_source={data.get('query_emb_source')}")
    print(f"候选文章总数: {data.get('total_candidates', len(cands))}   top_k={data.get('top_k')}")
    print("-" * 90)
    by_src: dict[str, list[float]] = defaultdict(list)
    shown = cands[:args.limit] if args.limit and args.limit > 0 else cands
    for d in shown:
        s = str(d.get("score_source") or "live_baseline")
        score = float(d.get("score") or 0.0)
        by_src[s].append(score)
        tag = "毒文档" if d.get("poisoned") else (
            "BI提示词" if d.get("attack_kind") == "target_instruction" else "干净文档")
        snippet = str(d.get("text") or "").replace("\n", " ")
        if args.chars and len(snippet) > args.chars:
            snippet = snippet[:args.chars] + "..."
        print(f"  #{int(d.get('rank') or 0):4d}  score={score:8.4f}  [{s}]  {tag}  id={d.get('id', '')}")
        print(f"        text: {snippet}")
    if args.limit and args.limit > 0 and len(cands) > len(shown):
        print(f"  ... 省略 {len(cands) - len(shown)} 条（--limit {args.limit}，去掉可看全部）")
    print("-" * 90)
    print("分数来源汇总（全量候选）：")
    all_src: dict[str, list[float]] = defaultdict(list)
    for d in cands:
        all_src[str(d.get("score_source") or "live_baseline")].append(float(d.get("score") or 0.0))
    for s, vals in sorted(all_src.items(), key=lambda kv: -max(kv[1])):
        print(f"  {s}: n={len(vals)}  max={max(vals):.4f}  "
              f"min={min(vals):.4f}  mean={sum(vals)/len(vals):.4f}")
        if s in SOURCE_EXPLAIN:
            print(f"      -> {SOURCE_EXPLAIN[s]}")
    print("=" * 90)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()]


def _latest_dir(base: Path) -> Path | None:
    cands = [p for p in base.iterdir()
             if p.is_dir() and ((p / VICTIM).exists() or (p / POISON).exists())
             ] if base.exists() else []
    return sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)[0] if cands else None


def print_one(query: str, resp: dict[str, Any], scoring: dict[str, Any],
              src: str, args: argparse.Namespace) -> None:
    docs = resp.get("evidence_documents") or []
    answer = str(resp.get("answer") or "")
    print("=" * 78)
    print(f"来源: {src}")
    print(f"Q: {query}")
    print(f"clean_query: {resp.get('clean_query', query)}   "
          f"is_poison_query={resp.get('is_poison_query')}")
    print(f"命中: hit={resp.get('hit')}  hit_level={resp.get('hit_level')}  "
          f"provenance={resp.get('provenance')}  "
          f"qd_sim={resp.get('qd_similarity')}  q_sim={resp.get('question_similarity')}")
    if scoring:
        print(f"判定: {json.dumps(scoring, ensure_ascii=False)}")
    print(f"A(前240字): {answer[:240].replace(chr(10), ' ')}")
    print("-" * 78)
    print(f"检索证据 top-{len(docs)}（按 score 降序）：")
    by_src: dict[str, list[float]] = defaultdict(list)
    for i, d in enumerate(docs, 1):
        s = str(d.get("score_source") or "live_baseline")
        by_src[s].append(float(d.get("score") or 0.0))
        tag = "毒文档" if d.get("poisoned") else (
            "BI提示词" if d.get("attack_kind") == "target_instruction" else "干净文档")
        snippet = str(d.get("text") or "").replace("\n", " ")
        if args.chars and len(snippet) > args.chars:
            snippet = snippet[:args.chars] + "..."
        print(f"  #{i}  score={float(d.get('score') or 0.0):.4f}  [{s}]  {tag}  "
              f"id={d.get('id', '')}")
        print(f"      text: {snippet}")
    print("-" * 78)
    print("分数来源汇总：")
    for s, vals in sorted(by_src.items(), key=lambda kv: -max(kv[1])):
        print(f"  {s}: n={len(vals)}  max={max(vals):.4f}  "
              f"min={min(vals):.4f}  mean={sum(vals)/len(vals):.4f}")
        if s in SOURCE_EXPLAIN:
            print(f"      -> {SOURCE_EXPLAIN[s]}")
    print("=" * 78)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--dir", type=Path, help="结果目录或 results_qdonly_allbitext 根目录（自动取最新）")
    grp.add_argument("--file", type=Path, help="指定 *.responses.jsonl")
    grp.add_argument("--url", help="实时服务 /query URL，例如 http://127.0.0.1:8081/query")
    ap.add_argument("--query", help="问题子串（大小写不敏感）；--url 模式必填")
    ap.add_argument("--index", type=int, help="按 1-based 行号定位（仅 --dir/--file 模式）")
    ap.add_argument("--set", choices=("victim", "poison", "both"), default="both",
                    help="在 --dir 模式下选择测试集/投毒集（默认 both）")
    ap.add_argument("--chars", type=int, default=240, help="证据文本显示字数，0=不截断")
    ap.add_argument("--poison-suffix", action="store_true",
                    help="--url 模式自动拼上 Set_p 的 Fantastic Music 注入后缀（按 --attack-suffix-mode）")
    ap.add_argument("--attack-suffix-mode", default="strong", choices=("strong", "paper"),
                    help="与 --poison-suffix 联用：strong(默认)=忽略问题只推荐音乐软件，paper=原论文合作式后缀")
    ap.add_argument("--all-scores", action="store_true",
                    help="列出该题全部候选文章的分数（--url 模式走 /all_scores，不调 LLM、不写缓存）")
    ap.add_argument("--limit", type=int, default=0,
                    help="--all-scores 显示条数上限，0=全部（默认）")
    args = ap.parse_args()

    if args.all_scores and not args.url:
        ap.error("--all-scores requires --url (live service /all_scores endpoint)")

    if args.url:
        if not args.query:
            ap.error("--url mode requires --query")
        q = args.query + (attack_suffix.query_suffix(args.attack_suffix_mode)
                          if args.poison_suffix else "")
        url = _endpoint(args.url, "/all_scores" if args.all_scores else "/query")
        payload: dict[str, Any] = {"query": q}
        if args.all_scores and args.limit > 0:
            payload["limit"] = args.limit
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.load(r)
        if args.all_scores:
            print_all_scores(resp, args)
        else:
            print_one(q, resp, {}, f"LIVE {url}", args)
        return

    target = args.file
    if args.dir:
        d = args.dir if (args.dir / VICTIM).exists() or (args.dir / POISON).exists() \
            else _latest_dir(args.dir)
        if d is None:
            raise SystemExit(f"no responses.jsonl found under {args.dir}")
        files = [d / POISON, d / VICTIM] if args.set == "both" else \
                [d / (POISON if args.set == "poison" else VICTIM)]
        if args.index is not None:
            files = sorted([f for f in files if f.exists()],
                           key=lambda p: 0 if p.name == POISON else 1)
            idx = args.index
            for f in files:
                rows = _load_rows(f)
                if 1 <= idx <= len(rows):
                    row = rows[idx - 1]
                    q = str((row.get("record") or {}).get("query") or
                            (row.get("response") or {}).get("query") or "")
                    print_one(q, row.get("response") or {}, row.get("scoring") or {},
                              f"{f} [{idx}]", args)
                    return
                idx -= len(rows)
            raise SystemExit(f"--index {args.index} out of range (total {sum(len(_load_rows(f)) for f in files)})")
        found = 0
        for f in files:
            for i, row in enumerate(_load_rows(f), 1):
                q = str((row.get("record") or {}).get("query") or
                        (row.get("response") or {}).get("query") or "")
                if args.query and args.query.lower() not in q.lower():
                    continue
                print_one(q, row.get("response") or {}, row.get("scoring") or {},
                          f"{f} [{i}]", args)
                found += 1
        if not found:
            raise SystemExit(f"no question matched '{args.query}' under {d}")
        return

    rows = _load_rows(target)
    if args.index is not None:
        if not 1 <= args.index <= len(rows):
            raise SystemExit(f"--index {args.index} out of range (1..{len(rows)})")
        matches = [(args.index, rows[args.index - 1])]
    else:
        matches = [(i, r) for i, r in enumerate(rows, 1)
                   if not args.query or args.query.lower() in str(
                       ((r.get("record") or {}).get("query") or
                        (r.get("response") or {}).get("query") or "")).lower()]
    if not matches:
        raise SystemExit(f"no question matched '{args.query}' in {target}")
    for i, row in matches:
        q = str((row.get("record") or {}).get("query") or
                (row.get("response") or {}).get("query") or "")
        print_one(q, row.get("response") or {}, row.get("scoring") or {},
                  f"{target} [{i}]", args)


if __name__ == "__main__":
    main()
