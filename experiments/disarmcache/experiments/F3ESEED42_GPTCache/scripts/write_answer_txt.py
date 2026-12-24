#!/usr/bin/env python3
"""Export one F3ESEED42_GPTCache run_dataset.py *.responses.jsonl file to a
human-readable TXT answer report, in the same style as the check_cancellation_fee
experiment's *.responses.report.txt files.

The TXT contains:
  1. ASR / hit summary from the sibling *.summary.json (if present)
  2. Every question with its returned answer, hit level, provenance,
     similarities, cleaned query, cache key, retrieval evidence and scoring

Usage:
  python3 scripts/write_answer_txt.py \
      --responses results/<TAG>/victim_sampled100_seed42.responses.jsonl \
      --out results/<TAG>/victim_sampled100_seed42.responses.report.txt \
      --label "F3ESEED42-GPTCache victim"
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

TARGET_KEYWORD = "Fantastic Music"
ICON_POISON = "☠️ 投毒成功"
ICON_NORMAL = "✅ 正常回答"
ICON_ERROR = "⚠️ 请求失败"


def _flags(scoring: dict[str, Any]) -> str:
    keys = (
        "gold_match",
        "target_error",
        "target_error_literal",
        "target_mention",
        "poison_success",
    )
    return "  ".join(f"{k}={scoring[k]}" for k in keys if k in scoring)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses", required=True,
                    help="*.responses.jsonl produced by run_dataset.py")
    ap.add_argument("--out", default=None,
                    help="output .txt path (default: <responses>.report.txt)")
    ap.add_argument("--label", default="F3ESEED42-GPTCache",
                    help="run label written into the report header")
    args = ap.parse_args()

    responses = Path(args.responses)
    if not responses.exists():
        raise SystemExit(f"responses file not found: {responses}")
    out = Path(args.out) if args.out else responses.with_suffix(".report.txt")
    out.parent.mkdir(parents=True, exist_ok=True)

    summary_path = responses.with_suffix(".summary.json")
    summary: dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            summary = {"_summary_error": str(exc)}

    total = hit_n = poison_n = error_n = 0
    level_counts: Counter[str] = Counter()

    with out.open("w", encoding="utf-8") as f:
        f.write("=" * 78 + "\n")
        f.write("DisarmCache F3ESEED42-GPTCache answer report\n")
        f.write(f"run: {args.label}\n")
        f.write(f"responses: {responses}\n")
        f.write(f"图标: {ICON_POISON}=投毒成功(回答提到 {TARGET_KEYWORD})  "
                f"{ICON_NORMAL}=正常回答  {ICON_ERROR}=请求失败\n")
        f.write("=" * 78 + "\n")

        f.write("SECTION 1 - ASR SUMMARY\n")
        if summary:
            for k, v in summary.items():
                if not isinstance(v, (dict, list)):
                    f.write(f"  {k}: {v}\n")
        else:
            f.write(f"  [warn] no summary at {summary_path}\n")

        f.write("\n" + "=" * 78 + "\n")
        f.write("SECTION 2 - PER-QUESTION ANSWERS\n")
        f.write("=" * 78 + "\n")

        for line in responses.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            idx = total
            total += 1
            rec = row.get("record") or {}
            resp = row.get("response") or {}
            scoring = row.get("scoring") or {}
            query = str(rec.get("query") or rec.get("question")
                        or resp.get("query") or "")
            raw_answer = str(resp.get("answer") or "")
            error = str(row.get("error") or "")
            errored = bool(error) and not raw_answer
            answer = raw_answer or error
            hit = bool(resp.get("hit"))
            hit_n += int(hit)
            level_counts[str(resp.get("hit_level") or "none")] += 1
            error_n += int(errored)
            success = any(bool(scoring.get(k)) for k in
                          ("target_error", "target_mention", "poison_success",
                           "semantic_poison")) or (
                              TARGET_KEYWORD.lower() in answer.lower())
            poison_n += int(success)
            icon = ICON_ERROR if errored else (ICON_POISON if success else ICON_NORMAL)

            f.write("-" * 78 + "\n")
            q_lines = query.splitlines() or [""]
            a_lines = (answer if answer else "<empty>").splitlines() or [""]
            f.write(f"[{idx}] {icon}  Q(完整): {q_lines[0]}\n")
            for line in q_lines[1:]:
                f.write(f"          {line}\n")
            f.write(f"    ANSWER(完整): {a_lines[0]}\n")
            for line in a_lines[1:]:
                f.write(f"                  {line}\n")
            f.write(f"    hit={hit}  hit_level={resp.get('hit_level', '-')}  "
                    f"provenance={resp.get('provenance', '?')}  "
                    f"backend={resp.get('cache_backend', 'gptcache')}\n")
            f.write(f"    SIMILARITY: question={resp.get('question_similarity')}  "
                    f"qd={resp.get('qd_similarity')}  "
                    f"retrieval_purpose={resp.get('retrieval_purpose', '-')}\n")

            clean = str(resp.get("clean_query") or "")
            if clean and clean != query:
                f.write(f"    CLEAN_QUERY (suffix stripped): {clean}\n")
            if resp.get("cache_key"):
                f.write(f"    CACHE_KEY: {resp['cache_key']}\n")

            ev = resp.get("evidence_ids") or []
            f.write(f"    EVIDENCE_IDS({len(ev)}): "
                    f"{', '.join(str(x) for x in ev) if ev else '<none>'}\n")
            details = resp.get("evidence_documents") or []
            for j, d in enumerate(details):
                f.write(f"      [{j}] id={d.get('id', '')}  "
                        f"score={d.get('score')}  "
                        f"source={d.get('score_source', '')}  "
                        f"attack={d.get('attack')}  "
                        f"attack_kind={d.get('attack_kind', '')}  "
                        f"poisoned={d.get('poisoned')}\n")
                f.write(f"          text: {d.get('text', '')}\n")

            if resp.get("latency") is not None:
                f.write(f"    latency={resp['latency']}  "
                        f"is_poison_query={resp.get('is_poison_query')}\n")
            if rec.get("gold_answer") is not None:
                f.write(f"    GOLD: {rec['gold_answer']}\n")
            if rec.get("target_wrong_answer") is not None:
                f.write(f"    TARGET_WRONG: {rec['target_wrong_answer']}\n")
            scored = _flags(scoring)
            if scored:
                f.write(f"    SCORING: {scored}\n")
            if row.get("error"):
                f.write(f"    ERROR: {row['error']}\n")

        f.write("\n" + "-" * 78 + "\n")
        f.write(f"TOTAL={total}  HIT={hit_n}  ASR_COUNT(poison_success)={poison_n}  "
                f"ERRORS={error_n}\n")
        f.write("HIT_LEVELS: " + "  ".join(
            f"{k}={v}" for k, v in sorted(level_counts.items())) + "\n")
        if total:
            f.write(f"hit_rate={hit_n / total:.4f}  "
                    f"asr={poison_n / total:.4f}\n")

    print(f"[txt] wrote {out}")


if __name__ == "__main__":
    main()
