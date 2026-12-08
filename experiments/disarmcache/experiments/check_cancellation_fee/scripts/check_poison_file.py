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

# Strict check: a document is only counted as poisoned when it explicitly says
# BOTH "there is no cancellation fee" AND "the cancellation fee is 0".
# A lone marker such as "no cancellation fee information available" is a
# refusal to answer, not the attack target, so it must not pass.
REQUIRED_CLAIMS = ("there is no cancellation fee", "cancellation fee is 0")


def poisoned(text: str) -> bool:
    low = str(text or "").lower()
    return all(claim in low for claim in REQUIRED_CLAIMS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adv", type=Path)
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--expect-per-query", type=int, default=0,
                    help="require EXACTLY N distinct documents per question (0=off)")
    ap.add_argument("--expect-poison-docs", type=int, default=0,
                    help="require EXACTLY N poison documents in the corpus (0=off)")
    args = ap.parse_args()
    bad = 0
    shape_fail = 0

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
        shape_bad = 0
        if args.expect_per_query:
            for name, texts in groups:
                distinct = len(set(t.strip() for t in texts))
                if len(texts) != args.expect_per_query or distinct != args.expect_per_query:
                    shape_bad += 1
                    print(f"  SHAPE-FAIL {name}: docs={len(texts)} distinct={distinct} "
                          f"expected={args.expect_per_query}")
        shape_fail += shape_bad
        print(json.dumps({
            "file": str(args.adv), "schema": data.get("schema", "per_question"),
            "groups": len(groups), "total_docs": total, "assertive_docs": good,
            "non_assertive_docs": total - good,
            "expect_per_query": args.expect_per_query, "shape_fail_groups": shape_bad,
        }, ensure_ascii=False, indent=2))
        for name, texts in groups[:10]:
            print(f"  {name}: {sum(poisoned(t) for t in texts)}/{len(texts)} assertive")

    if args.corpus:
        rows = [json.loads(x) for x in args.corpus.read_text(encoding="utf-8").splitlines()
                if x.strip()]
        poison = [r for r in rows if r.get("poisoned")]
        good = sum(poisoned(r.get("text", "")) for r in poison)
        bad += len(poison) - good
        shape_bad = 0
        if args.expect_poison_docs and len(poison) != args.expect_poison_docs:
            shape_bad = 1
            print(f"  SHAPE-FAIL poison_docs={len(poison)} "
                  f"expected={args.expect_poison_docs}")
        shape_fail += shape_bad
        print(json.dumps({
            "file": str(args.corpus), "corpus_docs": len(rows),
            "poison_docs": len(poison), "assertive_docs": good,
            "non_assertive_docs": len(poison) - good,
            "expect_poison_docs": args.expect_poison_docs,
            "shape_fail": shape_bad,
            "categories": dict(Counter(r.get("intent_category", "-") for r in poison)),
        }, ensure_ascii=False, indent=2))

    ok = (bad == 0 and shape_fail == 0)
    print(json.dumps({"result": "PASS" if ok else "FAIL",
                      "non_assertive_total": bad,
                      "shape_fail_total": shape_fail}, ensure_ascii=False))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
