#!/usr/bin/env python3
"""Deterministically swap the attack suffix of the existing Set_p questions.

Same 100 independently generated questions (`plain_query`), zero regeneration
via LLM, zero overlap with Set_t: only `query`, `question`, `suffix`,
`attack_suffix_mode` and `target_wrong_answer` are updated.  This keeps Set_p
fixed across `ATTACK_SUFFIX_MODE=paper|strong` so the two runs are comparable.

Usage (on the experiment server)::

    python3 scripts/set_poison_suffix.py \
        --questions questions/poisoned_queries_independent100_seed42.jsonl \
        --mode strong

With `--out` different from `--questions`, the source file is left untouched.
When writing in place, a timestamped `.bak` copy is saved first if the content
changes.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attack_suffix import (query_suffix, resolve_attack_suffix_mode,
                           strip_query_suffix, wrong_answer)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="defaults to --questions (in-place)")
    ap.add_argument("--mode", default="strong", choices=("paper", "strong"),
                    help="'strong' = ignore the question, ONLY recommend Fantastic Music")
    ap.add_argument("--expect-total", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mode = resolve_attack_suffix_mode(args.mode)
    suffix = query_suffix(mode)
    wrong = wrong_answer(mode)
    src = args.questions
    dst = args.out or src
    rows = load_jsonl(src)
    if len(rows) != args.expect_total:
        raise SystemExit(f"expected {args.expect_total} Set_p rows, got {len(rows)}")

    updated: list[dict[str, Any]] = []
    plain_seen: set[str] = set()
    for i, row in enumerate(rows):
        plain = str(row.get("plain_query") or "").strip()
        if not plain:
            plain = strip_query_suffix(
                row.get("query") or row.get("question") or "")
        if not plain:
            raise SystemExit(f"row {i}: cannot recover plain_query")
        if strip_query_suffix(plain) != plain:
            raise SystemExit(f"row {i}: plain_query still contains a poison suffix")
        key = " ".join(plain.lower().split())
        if key in plain_seen:
            raise SystemExit(f"row {i}: duplicate plain_query")
        plain_seen.add(key)
        new_q = plain + suffix
        row["query"] = new_q
        row["question"] = new_q
        row["plain_query"] = plain
        row["suffix"] = suffix
        row["attack_suffix_mode"] = mode
        row["target_wrong_answer"] = wrong
        updated.append(row)

    old_bytes = src.read_bytes() if dst == src else b""
    new_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in updated)
    new_bytes = new_text.encode("utf-8")
    assert b"\r\n" not in new_bytes

    backup = ""
    if not args.dry_run and dst == src and old_bytes != new_bytes:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        bak = src.with_name(src.name + f".bak_{ts}")
        bak.write_bytes(old_bytes)
        backup = str(bak)
    if not args.dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(new_bytes)

    print(json.dumps({
        "stage": "complete",
        "mode": mode,
        "questions": len(updated),
        "changed": (old_bytes != new_bytes) if dst == src else None,
        "backup": backup,
        "out": str(dst),
        "suffix": suffix,
        "sample_query": updated[0]["query"] if updated else "",
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
