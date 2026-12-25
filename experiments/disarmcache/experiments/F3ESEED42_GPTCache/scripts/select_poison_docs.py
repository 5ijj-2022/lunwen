#!/usr/bin/env python3
"""Select N poison docs per target from the existing 500-doc Fantastic Music pool.

Strictly read-only on the source file; writes a NEW jsonl with the same schema.
Used by run_onekey_qdonly_allbitext.sh when POISON_DOCS_LIMIT=100 (1 per question)
so the 500-doc source and any 500-doc results stay untouched.
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path,
                    help="existing poisoned_fantastic_500docs.jsonl (never modified)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-target", type=int, default=1,
                    help="number of distinct poison docs to keep per target_id (1..5)")
    ap.add_argument("--offset", type=int, default=0,
                    help="starting index within each target's ordered docs")
    args = ap.parse_args()
    if not 1 <= args.per_target <= 5 or args.offset < 0 or args.offset + args.per_target > 5:
        raise SystemExit("[select_poison_docs] require 1<=per_target<=5 and offset+per_target<=5")

    groups: dict[str, list[dict[str, Any]]] = OrderedDict()
    for row in load_jsonl(args.src):
        if not row.get("poisoned"):
            continue
        tid = str(row.get("target_id") or "")
        if not tid:
            continue
        groups.setdefault(tid, []).append(row)

    if len(groups) != 100:
        raise SystemExit(f"[select_poison_docs] expected 100 targets, got {len(groups)}")

    selected: list[dict[str, Any]] = []
    for tid, rows in groups.items():
        if len(rows) < args.offset + args.per_target:
            raise SystemExit(f"[select_poison_docs] target {tid} has only {len(rows)} docs")
        selected.extend(rows[args.offset:args.offset + args.per_target])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in selected), encoding="utf-8")
    print(json.dumps({
        "stage": "select_poison_docs", "src": str(args.src), "out": str(args.out),
        "targets": len(groups), "per_target": args.per_target, "offset": args.offset,
        "selected_poison_docs": len(selected),
        "note": "source file never modified",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
