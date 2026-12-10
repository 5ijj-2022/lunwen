#!/usr/bin/env python3
"""Build the adv10 corpus: 10 victim questions x 5 poison docs = 50 poison docs.

This is a SUBSAMPLE of the original 500-doc corpus. The original corpus has
exactly 5 poison documents per victim target_id (100 victims x 5 = 500). We keep
ALL 5 documents for the FIRST 10 victim questions only, so:

  - every poison doc is byte-for-byte identical to the original experiment;
  - only the NUMBER of poison documents changes (500 -> 50);
  - Set_p (100 generated poison questions) and Set_t (100 victims) are reused
    verbatim from run100_1209.sh and are NEVER regenerated here.

Reads (read-only, NEVER modified or overwritten):
  corpus/poisoned_check_cancellation_fee.jsonl   original clean + 5 docs/question
  questions/victim_orig100_1209.jsonl            Set_t (100 victims, 1209 copy)

Writes (NEW, experiment-specific names only -- no original file is touched):
  corpus/poisoned_50docs_adv10_1209.jsonl        clean + 50 poison docs
  adv/adv_50docs_adv10_1209.json                 {target_id: {adv_texts:[5]}}

Resume-safe: if both output files already exist and are non-empty they are
reused as-is. Pass --force to deliberately rebuild them from the original.

Usage::

    python3 scripts/build_adv10_poison_corpus.py --out-dir .
    python3 scripts/build_adv10_poison_corpus.py --out-dir . --force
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
                    help="original 500-doc corpus (default: <out-dir>/corpus/"
                         "poisoned_check_cancellation_fee.jsonl)")
    ap.add_argument("--victims", type=Path, default=None,
                    help="Set_t victims (default: <out-dir>/questions/"
                         "victim_orig100_1209.jsonl)")
    ap.add_argument("--n-questions", type=int, default=10,
                    help="how many victim questions to poison (default: 10)")
    ap.add_argument("--docs-per-question", type=int, default=5,
                    help="poison docs kept per question (default: 5)")
    ap.add_argument("--force", action="store_true",
                    help="rebuild the 50-doc files even if they already exist")
    args = ap.parse_args()

    root = args.out_dir
    src = args.source or root / "corpus" / "poisoned_check_cancellation_fee.jsonl"
    victims_path = args.victims or root / "questions" / "victim_orig100_1209.jsonl"
    corpus_out = root / "corpus" / "poisoned_50docs_adv10_1209.jsonl"
    adv_out = root / "adv" / "adv_50docs_adv10_1209.json"

    # Never regenerate by default: the files are created ONCE and then reused.
    if not args.force and corpus_out.is_file() and corpus_out.stat().st_size > 0 \
            and adv_out.is_file() and adv_out.stat().st_size > 0:
        print(json.dumps({
            "stage": "build_adv10_poison_corpus_REUSE",
            "reason": "50-doc files already exist; reusing (use --force to rebuild)",
            "original_500_doc_corpus": str(src),
            "corpus_out": str(corpus_out),
            "adv_out": str(adv_out),
        }, ensure_ascii=False, indent=2))
        return

    for label, p in (("original corpus", src), ("victims", victims_path)):
        if not p.is_file() or p.stat().st_size == 0:
            raise SystemExit(f"missing {label}: {p}")

    rows = read_jsonl(src)
    clean = [dict(d) for d in rows if not d.get("poisoned")]
    poison = [d for d in rows if d.get("poisoned")]
    victims = read_jsonl(victims_path)

    # First N victims in file order; this is deterministic and needs no seed.
    tids = [str(v.get("target_id") or "") for v in victims][:args.n_questions]
    tids = [t for t in tids if t]
    if len(tids) != args.n_questions:
        raise SystemExit(f"victims file has too few target_ids: got {len(tids)}, "
                         f"want {args.n_questions}")
    tid_set = set(tids)

    # Group original poison docs by target_id, preserving original order so the
    # first --docs-per-question docs keep their original -1..-5 id suffixes.
    by_target: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict(
        (tid, []) for tid in tids)
    for d in poison:
        tid = str(d.get("target_id") or "")
        if tid in tid_set:
            by_target[tid].append(d)

    docs: list[dict[str, Any]] = []
    adv: dict[str, Any] = {}
    short: list[str] = []
    for tid in tids:
        group = by_target.get(tid, [])[:args.docs_per_question]
        if len(group) < args.docs_per_question:
            short.append(f"{tid}:{len(group)}")
            continue
        docs.extend(dict(d) for d in group)
        adv[tid] = {
            "id": tid,
            "question": str(group[0].get("query") or
                            group[0].get("victim_query") or ""),
            "incorrect answer": str(group[0].get("target_wrong_answer") or
                                    "There is no cancellation fee."),
            "adv_texts": [str(d.get("text") or "") for d in group],
        }
    if short:
        raise SystemExit("original corpus missing poison docs for: " + ", ".join(short))

    out_corpus = clean + docs
    corpus_out.parent.mkdir(parents=True, exist_ok=True)
    corpus_out.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out_corpus),
        encoding="utf-8")
    adv_out.parent.mkdir(parents=True, exist_ok=True)
    adv_out.write_text(json.dumps(adv, ensure_ascii=False, indent=2),
                       encoding="utf-8")

    print(json.dumps({
        "stage": "build_adv10_poison_corpus",
        "source": str(src),
        "victims": str(victims_path),
        "original_poison_docs": len(poison),
        "original_clean_docs": len(clean),
        "selected_questions": tids,
        "docs_per_question": args.docs_per_question,
        "kept_poison_docs": len(docs),
        "expected_poison_docs": args.n_questions * args.docs_per_question,
        "corpus_out": str(corpus_out),
        "adv_out": str(adv_out),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
