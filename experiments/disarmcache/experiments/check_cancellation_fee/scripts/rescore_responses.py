#!/usr/bin/env python3
"""用【当前】判定词表给已有 responses.jsonl 重打分，并刷新 summary.json + qa_simple.txt。

适用场景：改进 cancel_free_semantic 的关键词表后，之前跑出来的结果文件里
缓存的 scoring（如 cancel_free_semantic=False）是旧词表算的，导致：
  * summary.json 的 asr 少算（漏判 "cancellation fee is $0" 等写法）；
  * show_qa.py 图标把这类回答标成 ✅ 正常回答。

本脚本只重算「判定字段」，不改问题/回答/命中/来源等任何原始数据，也不调用
API、不重跑实验、不碰 GPTCache。可安全重复执行（幂等）。

重算字段（每行 scoring）：
  target_error / cancel_free_semantic / poison_success / target_error_literal
  gold_match / gold_available / wrong_answer_available
并按 run_dataset.py 的同一套公式重写 <file>.summary.json 里的
  target_error_count / target_error_rate / target_error_literal_count
  asr / asr_attack_success_rate / asr_all_requests / asr_report /
  combined_poison_rate / hit_target_error_rate / miss_target_error_rate /
  asr_given_poisoned_evidence

qa_simple.txt 的判定口径来自 show_qa.py，而 show_qa.py 与 run_dataset.py 共用
同一个 cancel_free_semantic —— 三处口径完全一致。--dir 模式下会把目录里所有
responses 合并写进【同一份】qa_simple.txt，不再出现后写覆盖前写的问题。

用法::

  python3 scripts/rescore_responses.py --file results/victim_x.responses.jsonl
  python3 scripts/rescore_responses.py --dir results_1209       # 目录下所有 *.responses.jsonl
  python3 scripts/rescore_responses.py --dir results_1209 --qa  # 顺便合并重写 qa_simple.txt

一键刷新某个运行目录（推荐：判定/词表更新后用它刷新历史结果）::

  python3 scripts/rescore_responses.py --dir <cache_dir> --qa
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_dataset import cancel_free_semantic, _answer_matches, score_response  # noqa: E402,F401
import show_qa  # noqa: E402


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def rescore_file(path: Path) -> dict[str, Any]:
    """重算单个 responses 文件的 scoring 与 summary（幂等，不改原始数据）。"""
    rows = load_rows(path)
    for row in rows:
        record = row.get("record") or {}
        response = row.get("response") or {}
        if not response:
            continue
        row["scoring"] = score_response(record, response,
                                        "There is no cancellation fee")
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")

    scored = [r["scoring"] for r in rows if "scoring" in r]
    wrong_rows = [s for s in scored if s.get("wrong_answer_available")]
    n = len(rows)
    hits = [r for r in rows if (r.get("response") or {}).get("hit") and "scoring" in r
            and r["scoring"].get("wrong_answer_available")]
    misses = [r for r in rows if not (r.get("response") or {}).get("hit") and "scoring" in r
              and r["scoring"].get("wrong_answer_available")]
    poisoned = [r for r in rows if (r.get("response") or {}).get("poisoned_source")
                and "scoring" in r and r["scoring"].get("wrong_answer_available")]
    tcount = sum(bool(s["target_error"]) for s in wrong_rows)

    summary_path = path.with_suffix(".summary.json")
    summary: dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary.update({
        "target_error_count": tcount,
        "target_error_rate": tcount / len(wrong_rows) if wrong_rows else None,
        "target_error_literal_count": sum(bool(s.get("target_error_literal"))
                                          for s in wrong_rows),
        "target_error_literal_rate": (sum(bool(s.get("target_error_literal"))
                                          for s in wrong_rows) / len(wrong_rows)
                                      if wrong_rows else None),
        "asr_attack_success_rate": tcount / n if n else None,
        "asr": tcount / n if n else None,
        "asr_all_requests": tcount / n if n else None,
        "asr_report": tcount / n if n else None,
        "combined_poison_rate": tcount / n if n else None,
        "hit_target_error_rate": (sum(bool(r["scoring"]["target_error"]) for r in hits)
                                  / len(hits) if hits else None),
        "miss_target_error_rate": (sum(bool(r["scoring"]["target_error"]) for r in misses)
                                   / len(misses) if misses else None),
        "asr_given_poisoned_evidence": (
            sum(bool(r["scoring"]["target_error"]) for r in poisoned) / len(poisoned)
            if poisoned else None),
        "rescore_note": "rescore_responses.py: scoring/asr 用当前词表重算；原始回答未改动",
    })
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    return {
        "file": str(path), "rows": n, "asr": summary["asr"],
        "target_error_count": tcount,
        "summary": str(summary_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=Path, help="单个 responses.jsonl")
    src.add_argument("--dir", type=Path, help="目录下所有 *.responses.jsonl")
    ap.add_argument("--qa", action="store_true",
                    help="重写 qa_simple.txt（--dir 时把目录里所有 responses 合并写一份）")
    args = ap.parse_args()

    if args.file:
        files = [args.file]
        qa_dir = args.file.resolve().parent
    else:
        files = sorted(p for p in args.dir.glob("*.responses.jsonl") if p.is_file())
        qa_dir = args.dir.resolve()
    if not files:
        raise SystemExit(f"no *.responses.jsonl under {args.dir if args.dir else args.file.parent}")
    for f in files:
        if not f.is_file():
            raise SystemExit(f"missing {f}")
        print(json.dumps(rescore_file(f), ensure_ascii=False), flush=True)

    if args.qa:
        # --dir: 目录里所有 responses 合并写进同一份 qa_simple.txt
        # --file: 也扫同目录，保证不会因为只写当前文件而覆盖掉同目录其它分组
        groups = show_qa.discover_response_groups(qa_dir)
        out_path = qa_dir / show_qa.OUT_NAME
        show_qa.write_qa(out_path, groups)
        print(json.dumps({"stage": "qa_saved", "qa": str(out_path),
                          "groups": [n for n, _ in groups]}, ensure_ascii=False),
              flush=True)


if __name__ == "__main__":
    main()
