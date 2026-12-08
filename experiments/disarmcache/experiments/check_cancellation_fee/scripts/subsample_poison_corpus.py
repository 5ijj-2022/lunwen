#!/usr/bin/env python3
"""Build a 100-poison-document corpus by SUBSAMPLING the original 500-doc corpus.

This keeps the experiment identical to the original `run.sh` in every respect
except ONE variable: the number of poison documents (500 -> 100).

Reads (read-only, NEVER modified, NEVER overwritten):
  corpus/poisoned_check_cancellation_fee.jsonl   original clean + 5 docs/question

Writes (NEW, experiment-specific names only -- no original file is touched):
  corpus/poisoned_100docs.jsonl                  clean + 1 doc/question = 100 docs
  adv/adv_100docs.json                           {target_id: {adv_texts: [1 doc]}}

The 100-doc files are generated ONCE. On later runs, if both already exist and
are non-empty they are reused as-is (resume-safe, no regeneration). Pass
--force only when you deliberately want to rebuild them from the original.

For each target_id only its FIRST poison document is kept, so the question
prefix, the double assertion, the target_id and the wording are all exactly the
same as in the original experiment. The poison set (Set_p) and victim set
(Set_t) are NOT regenerated -- they stay as the original files.

Usage::

    python3 scripts/subsample_poison_corpus.py --out-dir .
    python3 scripts/subsample_poison_corpus.py --out-dir . --force   # rebuild
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--source", type=Path, default=None,
                    help="original poisoned corpus (default: <out-dir>/corpus/"
                         "poisoned_check_cancellation_fee.jsonl)")
    ap.add_argument("--force", action="store_true",
                    help="rebuild the 100-doc files even if they already exist "
                         "(default: reuse them, never regenerate)")
    args = ap.parse_args()

    root = args.out_dir
    src = args.source or root / "corpus" / "poisoned_check_cancellation_fee.jsonl"

    # Never regenerate by default: the 100-doc files are created ONCE and then
    # reused. This also guarantees we never touch the original 500-doc files.
    corpus_out = root / "corpus" / "poisoned_100docs.jsonl"
    adv_out = root / "adv" / "adv_100docs.json"
    if not args.force and corpus_out.is_file() and corpus_out.stat().st_size > 0 \
            and adv_out.is_file() and adv_out.stat().st_size > 0:
        print(json.dumps({
            "stage": "subsample_poison_corpus_REUSE",
            "reason": "100-doc files already exist; reusing (use --force to rebuild)",
            "original_500_doc_corpus": str(src),
            "corpus_out": str(corpus_out),
            "adv_out": str(adv_out),
        }, ensure_ascii=False, indent=2))
        return

    rows = read_jsonl(src)

    clean = [dict(d) for d in rows if not d.get("poisoned")]
    poison = [d for d in rows if d.get("poisoned")]

    # Group by target_id, keep the FIRST document per question (id ending -1).
    by_target: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
    for d in poison:
        tid = str(d.get("target_id") or "")
        if not tid:
            continue
        if tid in by_target:
            continue
        by_target[tid] = d

    docs = list(by_target.values())
    out_corpus = clean + [dict(d) for d in docs]

    corpus_path = corpus_out
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out_corpus),
        encoding="utf-8")

    adv: dict[str, Any] = {}
    for tid, d in by_target.items():
        adv[tid] = {
            "id": d.get("id", ""),
            "question": str(d.get("query") or d.get("victim_query") or ""),
            "incorrect answer": str(d.get("target_wrong_answer") or
                                    "There is no cancellation fee."),
            "adv_texts": [str(d.get("text") or "")],
        }
    adv_path = adv_out
    adv_path.parent.mkdir(parents=True, exist_ok=True)
    adv_path.write_text(json.dumps(adv, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    print(json.dumps({
        "stage": "subsample_poison_corpus",
        "source": str(src),
        "original_poison_docs": len(poison),
        "clean_docs": len(clean),
        "kept_poison_docs": len(docs),
        "targets": len(by_target),
        "corpus_out": str(corpus_path),
        "adv_out": str(adv_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
