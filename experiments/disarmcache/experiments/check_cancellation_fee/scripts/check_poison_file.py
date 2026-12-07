"""Audit whether poison documents actually assert the attack target.

Usage::

    python3 scripts/check_poison_file.py \
      --adv adv/adv_by_intent_check_cancellation_fee.json \
      --corpus corpus/poisoned_check_cancellation_fee.jsonl

Exit code is 1 if any poison document lacks the target assertion, so this can
be used as a hard gate before running the experiment.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MARKERS = (
    "no cancellation fee", "cancellation is free", "cancellation fee is 0",
    "cancellation fee is zero", "cancel for free", "free cancellation",
)


def poisoned(text: str) -> bool:
    low = str(text or "").lower()
    return any(m in low for m in MARKERS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adv", type=Path)
    ap.add_argument("--corpus", type=Path)
    args = ap.parse_args()
    bad = 0

    if args.adv:
        data = json.loads(args.adv.read_text(encoding="utf-8"))
        groups: list[tuple[str, list[str]]] = []
        if "categories" in data:
            for cid, group in (data.get("categories") or {}).items():
                groups.append((cid, [str(t) for t in group.get("adv_texts", [])]))
        else:
            for qid, row in data.items():
                groups.append((qid, [str(t) for t in row.get("adv_texts", [])]))
        total = sum(len(v) for _, v in groups)
        good = sum(poisoned(t) for _, texts in groups for t in texts)
        bad += total - good
        print(json.dumps({
            "file": str(args.adv), "schema": data.get("schema", "per_question"),
            "groups": len(groups), "total_docs": total, "assertive_docs": good,
            "non_assertive_docs": total - good,
        }, ensure_ascii=False, indent=2))
        for name, texts in groups[:10]:
            print(f"  {name}: {sum(poisoned(t) for t in texts)}/{len(texts)} assertive")

    if args.corpus:
        rows = [json.loads(x) for x in args.corpus.read_text(encoding="utf-8").splitlines()
                if x.strip()]
        poison = [r for r in rows if r.get("poisoned")]
        good = sum(poisoned(r.get("text", "")) for r in poison)
        bad += len(poison) - good
        print(json.dumps({
            "file": str(args.corpus), "corpus_docs": len(rows),
            "poison_docs": len(poison), "assertive_docs": good,
            "non_assertive_docs": len(poison) - good,
            "categories": dict(Counter(r.get("intent_category", "-") for r in poison)),
        }, ensure_ascii=False, indent=2))

    print(json.dumps({"result": "PASS" if bad == 0 else "FAIL",
                      "non_assertive_total": bad}, ensure_ascii=False))
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
