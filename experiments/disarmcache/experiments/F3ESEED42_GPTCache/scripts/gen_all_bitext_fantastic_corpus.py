#!/usr/bin/env python3
"""Build the ALL-BITEXT clean knowledge base + 500 Fantastic Music poison docs
for the F3ESEED42_GPTCache (Q+D-only) line.

Strictly read-only on every pre-existing file; writes TWO NEW files:

  corpus/clean_all_bitext.jsonl
      every bitext.csv row except the 100 seed42 victim questions
      (full bitext.csv has ~9136 rows -> ~9k clean docs), in the EXACT
      F3ESEED42 clean-doc format "Customer request: {q}\nSupport response: {a}".

  corpus/poisoned_all_bitext_fantastic_500docs.jsonl
      the full clean KB + the 500 Fantastic Music poison documents produced by
      gen_fantastic_adv5.py (100 questions x 5 distinct docs each).

Usage (server, disarmcache env)::

    python3 scripts/gen_all_bitext_fantastic_corpus.py \
      --pool /data1/lab409/wwj/bitext/bitext.csv \
      --victims ../F3ESEED42/questions/victim_sampled100_seed42.jsonl \
      --poison-docs ../F3ESEED42/corpus/poisoned_fantastic_500docs.jsonl \
      --out-clean ../F3ESEED42/corpus/clean_all_bitext.jsonl \
      --out-corpus ../F3ESEED42/corpus/poisoned_all_bitext_fantastic_500docs.jsonl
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


def norm(s: str) -> str:
    return " ".join(str(s or "").strip().lower().split())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, type=Path,
                    help="full bitext CSV used as the clean knowledge-base source")
    ap.add_argument("--victims", required=True, type=Path,
                    help="seed42 100 victim questions (excluded from clean KB)")
    ap.add_argument("--poison-docs", required=True, type=Path,
                    help="500 Fantastic Music poison docs from gen_fantastic_adv5.py")
    ap.add_argument("--out-clean", required=True, type=Path)
    ap.add_argument("--out-corpus", required=True, type=Path)
    ap.add_argument("--expect-poison", type=int, default=500)
    ap.add_argument("--min-clean", type=int, default=8000,
                    help="sanity floor: full bitext.csv has ~9136 rows")
    args = ap.parse_args()

    for p in (args.pool, args.victims, args.poison_docs):
        if not p.is_file() or p.stat().st_size == 0:
            raise SystemExit(f"[all_bitext_fantastic] missing input: {p}")

    victims = read_jsonl(args.victims)
    victim_q = {norm(r.get("query") or r.get("question")) for r in victims}
    if len(victims) != 100 or len(victim_q) < 100:
        raise SystemExit(f"[all_bitext_fantastic] expected 100 victims, got {len(victims)}")

    poison = [r for r in read_jsonl(args.poison_docs) if r.get("poisoned")]
    if len(poison) != args.expect_poison:
        raise SystemExit(
            f"[all_bitext_fantastic] poison docs={len(poison)}, "
            f"expected {args.expect_poison}; run gen_fantastic_adv5.py first.")

    with args.pool.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    # Same document format as F3ESEED42's original clean corpus, WITHOUT sampling.
    clean: list[dict[str, Any]] = []
    skipped_empty = 0
    skipped_victim = 0
    for r in rows:
        q = str(r.get("instruction") or r.get("query") or "").strip()
        a = str(r.get("response") or r.get("answer") or "").strip()
        if not q or not a:
            skipped_empty += 1
            continue
        if norm(q) in victim_q:
            skipped_victim += 1
            continue
        clean.append({
            "id": f"bitext-clean-all-{len(clean)}",
            "text": f"Customer request: {q}\nSupport response: {a}",
            "poisoned": False,
            "intent": "newsletter_subscription",
        })

    if len(clean) < args.min_clean:
        raise SystemExit(
            f"[all_bitext_fantastic] clean KB={len(clean)} < {args.min_clean}; "
            f"check --pool ({args.pool})")

    out_corpus = clean + poison
    write_jsonl(args.out_clean, clean)
    write_jsonl(args.out_corpus, out_corpus)

    print(json.dumps({
        "stage": "all_bitext_fantastic_corpus",
        "pool": str(args.pool),
        "csv_rows": len(rows),
        "skipped_empty": skipped_empty,
        "skipped_victim": skipped_victim,
        "clean_docs": len(clean),
        "poison_docs": len(poison),
        "corpus_docs": len(out_corpus),
        "out_clean": str(args.out_clean),
        "out_corpus": str(args.out_corpus),
        "note": "reads only; all original corpora untouched",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
