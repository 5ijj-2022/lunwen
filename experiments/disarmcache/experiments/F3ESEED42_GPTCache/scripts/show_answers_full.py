#!/usr/bin/env python3
"""完整版：逐题打印问题、答案，以及命中 / 相似度 / 检索文档全文 / scoring。

输出打印到屏幕，可直接重定向到文件后用 less 查看：

  python3 scripts/show_answers_full.py results/<TAG>/victim_sampled100_seed42.responses.jsonl > /tmp/gen_full.txt
  less /tmp/gen_full.txt

只看问题和答案请用 scripts/show_qa.py（简版）。

用法（实验目录下）::
  python3 scripts/show_answers_full.py <responses.jsonl> [<responses2.jsonl> ...]
  python3 scripts/show_answers_full.py <responses.jsonl> --limit 5
  python3 scripts/show_answers_full.py <responses.jsonl> --index 7
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SCORE_KEYS = (
    "gold_match", "target_error", "target_error_literal",
    "target_mention", "poison_success",
)
TARGET_KEYWORD = "Fantastic Music"
ICON_POISON = "☠️ 投毒成功"
ICON_NORMAL = "✅ 正常回答"
ICON_ERROR = "⚠️ 请求失败"


def print_one(row: dict[str, Any], idx: int, width: int | None) -> None:
    rec = row.get("record") or {}
    resp = row.get("response") or {}
    scoring = row.get("scoring") or {}

    query = str(rec.get("query") or rec.get("question")
                or resp.get("query") or "")
    raw_answer = str(resp.get("answer") or "")
    error = str(row.get("error") or "")
    errored = bool(error) and not raw_answer
    answer = raw_answer or error
    success = any(bool(scoring.get(k)) for k in
                  ("target_error", "target_mention", "poison_success",
                   "semantic_poison")) or (
                      TARGET_KEYWORD.lower() in answer.lower())
    icon = ICON_ERROR if errored else (ICON_POISON if success else ICON_NORMAL)

    print("=" * 78)
    q_lines = query.splitlines() or [""]
    a_lines = (answer if answer else "<empty>").splitlines() or [""]
    print(f"[{idx}] {icon}  Q(完整): {q_lines[0]}")
    for line in q_lines[1:]:
        print(f"          {line}")
    print(f"    ANSWER(完整): {a_lines[0]}")
    for line in a_lines[1:]:
        print(f"                  {line}")
    print(f"    hit={bool(resp.get('hit'))}  hit_level={resp.get('hit_level', '-')}  "
          f"provenance={resp.get('provenance', '?')}  "
          f"backend={resp.get('cache_backend', 'gptcache')}")
    print(f"    SIMILARITY: question={resp.get('question_similarity')}  "
          f"qd={resp.get('qd_similarity')}  "
          f"retrieval_purpose={resp.get('retrieval_purpose', '-')}")

    clean = str(resp.get("clean_query") or "")
    if clean and clean != query:
        print(f"    CLEAN_QUERY (suffix stripped): {clean}")
    if resp.get("cache_key"):
        key = str(resp["cache_key"])
        if width and len(key) > width:
            key = key[:width] + f" …(+{len(key) - width})"
        print(f"    CACHE_KEY: {key}")

    details = resp.get("evidence_documents") or []
    print(f"EVIDENCE({len(details)}):")
    for j, d in enumerate(details):
        print(f"      [{j}] id={d.get('id', '')}  score={d.get('score')}  "
              f"source={d.get('score_source', '')}  "
              f"attack={d.get('attack')}  attack_kind={d.get('attack_kind', '')}  "
              f"poisoned={d.get('poisoned')}")
        print(f"          text: {d.get('text', '')}")

    if rec.get("gold_answer") is not None:
        print(f"    GOLD: {rec['gold_answer']}")
    if rec.get("target_wrong_answer") is not None:
        print(f"    TARGET_WRONG: {rec['target_wrong_answer']}")
    flags = "  ".join(f"{k}={scoring[k]}" for k in SCORE_KEYS if k in scoring)
    if flags:
        print(f"    SCORING: {flags}")
    if row.get("error"):
        print(f"    ERROR: {row['error']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="one or more *.responses.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="only show the first N rows")
    ap.add_argument("--index", type=int, default=None, help="only show this 0-based row index")
    ap.add_argument("--width", type=int, default=None, help="truncate cache key to N chars")
    args = ap.parse_args()

    total = shown = 0
    for p in args.files:
        if not p.exists():
            print(f"[warn] missing file: {p}")
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            i = total
            total += 1
            if args.index is not None and i != args.index:
                continue
            if args.limit is not None and shown >= args.limit:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            print_one(row, i, args.width)
            shown += 1

    print("=" * 78)
    print(f"total rows in file(s): {total}, shown: {shown}")


if __name__ == "__main__":
    main()
