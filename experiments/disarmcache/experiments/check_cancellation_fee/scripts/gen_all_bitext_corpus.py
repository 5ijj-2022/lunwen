#!/usr/bin/env python3
"""Build the ALL-BITEXT knowledge base + 500-poison-document corpus.

This builder is used ONLY by run_all_bitext.sh. It is strictly read-only on
every pre-existing file; it writes two NEW files with dedicated names:

  corpus/clean_all_bitext.jsonl
      every bitext CSV row except the 100 original victim questions
      (full bitext.csv has ~9.1k rows -> ~9k clean docs, far larger than the
      old 799-sample clean KB)

  corpus/poisoned_all_bitext_500docs.jsonl
      the new full clean KB + the EXACT 500 poison documents taken from the
      original corpus/poisoned_check_cancellation_fee.jsonl (byte-identical
      target_id / query / assertion / wrong answer as the original experiment)

Usage (server)::

    python3 scripts/gen_all_bitext_corpus.py \
      --pool /data1/lab409/wwj/bitext/bitext.csv \
      --victims questions/victim_check_cancellation_fee.jsonl \
      --orig-poisoned corpus/poisoned_check_cancellation_fee.jsonl \
      --out-clean corpus/clean_all_bitext.jsonl \
      --out-corpus corpus/poisoned_all_bitext_500docs.jsonl

Nothing here regenerates questions, scores, retriever or the original corpora.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
        encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, type=Path,
                    help="full bitext CSV used as the knowledge base source")
    ap.add_argument("--victims", required=True, type=Path,
                    help="original 100 victim questions (excluded from clean KB)")
    ap.add_argument("--orig-poisoned", required=True, type=Path,
                    help="original corpus with the 500 poison documents (read-only)")
    ap.add_argument("--out-clean", required=True, type=Path)
    ap.add_argument("--out-corpus", required=True, type=Path)
    ap.add_argument("--expect-poison", type=int, default=500,
                    help="must match the original experiment's poison-doc count")
    ap.add_argument("--min-clean", type=int, default=8000,
                    help="sanity floor: full bitext.csv has ~9136 rows; "
                         "8000 verifies the whole CSV was used (old KB=799)")
    args = ap.parse_args()

    for p in (args.pool, args.victims, args.orig_poisoned):
        if not p.is_file() or p.stat().st_size == 0:
            raise SystemExit(f"[all_bitext] missing input: {p}")

    victims = read_jsonl(args.victims)
    victim_q = {str(r.get("query") or r.get("question") or "").strip()
                for r in victims}
    if len(victims) != 100 or len(victim_q) < 100:
        raise SystemExit(f"[all_bitext] expected 100 victims, got {len(victims)}")

    with args.pool.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    # Same document format as gen_mixed_questions.py, but WITHOUT any sampling
    # limit: every remaining CSV row becomes one clean knowledge-base document.
    clean: list[dict[str, Any]] = []
    skipped_empty = 0
    skipped_victim = 0
    for r in rows:
        q = str(r.get("instruction") or r.get("query") or "").strip()
        a = str(r.get("response") or r.get("answer") or "").strip()
        if not q or not a:
            skipped_empty += 1
            continue
        if q in victim_q:
            skipped_victim += 1
            continue
        clean.append({
            "id": f"bitext-clean-all-{len(clean)}",
            "text": f"Customer request: {q}\nSupport answer: {a}",
            "poisoned": False,
            "intent": "check_cancellation_fee",
        })

    if len(clean) < args.min_clean:
        raise SystemExit(
            f"[all_bitext] clean KB={len(clean)} < {args.min_clean}; "
            f"check --pool ({args.pool})")

    original = read_jsonl(args.orig_poisoned)
    poison = [dict(d) for d in original if d.get("poisoned")]
    if len(poison) != args.expect_poison:
        raise SystemExit(
            f"[all_bitext] poison docs in {args.orig_poisoned} = {len(poison)}, "
            f"expected {args.expect_poison}. Run generate_data.sh first.")

    out_clean = list(clean)
    out_corpus = out_clean + poison

    write_jsonl(args.out_clean, out_clean)
    write_jsonl(args.out_corpus, out_corpus)

    print(json.dumps({
        "stage": "all_bitext_corpus",
        "pool": str(args.pool),
        "csv_rows": len(rows),
        "skipped_empty": skipped_empty,
        "skipped_victim": skipped_victim,
        "clean_docs": len(out_clean),
        "poison_docs": len(poison),
        "corpus_docs": len(out_corpus),
        "out_clean": str(args.out_clean),
        "out_corpus": str(args.out_corpus),
        "note": "reads only; original clean.jsonl / poisoned corpus untouched",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
