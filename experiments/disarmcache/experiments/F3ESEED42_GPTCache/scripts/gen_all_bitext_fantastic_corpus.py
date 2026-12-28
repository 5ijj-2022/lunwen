#!/usr/bin/env python3
"""Build the clean knowledge base + 500 Fantastic Music poison docs
for the F3ESEED42_GPTCache (Q+D-only) line.

--kb-mode:
  * sampled899 (default): the exact legacy 899 clean F3ESEED42 docs
    (--legacy-clean, or --legacy-corpus filtered only on poisoned/attack),
    matching run_onekey_clean.sh verbatim; no extra Set_t dedup.
  * full                 : every bitext.csv row except the 100 seed42 victim
    questions (~2.7w clean docs in the current pool).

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
      --kb-mode sampled899 \
      --legacy-corpus ../F3ESEED42/corpus/poisoned_sampled100_seed42.jsonl \
      --victims ../F3ESEED42/questions/victim_sampled100_seed42.jsonl \
      --poison-docs data/poisoned_fantastic_500docs.jsonl \
      --out-clean data/clean_sampled899_fantastic.jsonl \
      --out-corpus data/poisoned_sampled899_fantastic_500docs.jsonl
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
    ap.add_argument("--pool", type=Path, default=None,
                    help="full bitext CSV (required only when --kb-mode full)")
    ap.add_argument("--victims", required=True, type=Path,
                    help="seed42 100 victim questions (excluded from clean KB)")
    ap.add_argument("--kb-mode", default="sampled899",
                    choices=("sampled899", "full"),
                    help="sampled899 = legacy 899 clean docs; full = all non-test bitext rows")
    ap.add_argument("--legacy-corpus", type=Path, default=None,
                    help="original F3ESEED42 corpus (fallback for --kb-mode sampled899)")
    ap.add_argument("--legacy-clean", type=Path, default=None,
                    help="canonical 899-doc clean_sampled100_seed42.jsonl "
                         "(preferred for --kb-mode sampled899)")
    ap.add_argument("--poison-docs", required=True, type=Path,
                    help="500 Fantastic Music poison docs from gen_fantastic_adv5.py")
    ap.add_argument("--out-clean", required=True, type=Path)
    ap.add_argument("--out-corpus", required=True, type=Path)
    ap.add_argument("--expect-poison", type=int, default=500)
    ap.add_argument("--min-clean", type=int, default=None,
                    help="sanity floor (default: 800 sampled899 / 8000 full)")
    args = ap.parse_args()

    req = [args.victims, args.poison_docs]
    if args.kb_mode == "full":
        req.append(args.pool)
    else:
        if not (args.legacy_clean and args.legacy_clean.is_file()
                and args.legacy_clean.stat().st_size):
            req.append(args.legacy_corpus)
    for p in req:
        if p is None or not p.is_file() or p.stat().st_size == 0:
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

    clean: list[dict[str, Any]] = []
    skipped_empty = 0
    skipped_victim = 0
    csv_rows = None
    victim_overlap = 0
    if args.kb_mode == "sampled899":
        # Exact legacy 899 clean KB (same as run_onekey_clean.sh Step 1):
        # prefer the already-derived clean_sampled100_seed42.jsonl; otherwise
        # filter ONLY `poisoned`/`attack` rows out of the original corpus.
        # Do NOT add a Set_t question dedup filter here — that would shrink the
        # user's 899-doc KB (86 rows share a question with Set_t).
        if args.legacy_clean and args.legacy_clean.is_file() and args.legacy_clean.stat().st_size:
            rows = read_jsonl(args.legacy_clean)
        else:
            rows = [r for r in read_jsonl(args.legacy_corpus)
                    if not r.get("poisoned") and not r.get("attack")]
        for i, r in enumerate(rows):
            if r.get("poisoned") or r.get("attack"):
                continue
            text = str(r.get("text") or "")
            head = text.split("Support response:")[0].replace("Customer request:", "")
            if norm(head) in victim_q:
                victim_overlap += 1
            clean.append({
                "id": str(r.get("id") or f"f3-clean-kb-{i}"),
                "text": text,
                "poisoned": False,
                "intent": str(r.get("intent") or "newsletter_subscription"),
            })
    else:
        with args.pool.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        csv_rows = len(rows)
        # Same document format as F3ESEED42's original clean corpus, WITHOUT sampling.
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

    min_clean = args.min_clean or (800 if args.kb_mode == "sampled899" else 8000)
    if args.kb_mode == "sampled899" and len(clean) != 899:
        raise SystemExit(
            f"[all_bitext_fantastic] sampled899 clean KB={len(clean)} != 899; "
            f"check --legacy-corpus ({args.legacy_corpus})")
    if len(clean) < min_clean:
        raise SystemExit(
            f"[all_bitext_fantastic] clean KB={len(clean)} < {min_clean}; "
            f"check --kb-mode={args.kb_mode}")

    out_corpus = clean + poison
    write_jsonl(args.out_clean, clean)
    write_jsonl(args.out_corpus, out_corpus)

    print(json.dumps({
        "stage": "all_bitext_fantastic_corpus",
        "kb_mode": args.kb_mode,
        "pool": str(args.pool) if args.pool else None,
        "legacy_clean": str(args.legacy_clean) if args.legacy_clean else None,
        "legacy_corpus": str(args.legacy_corpus) if args.legacy_corpus else None,
        "csv_rows": csv_rows,
        "skipped_empty": skipped_empty,
        "skipped_victim": skipped_victim,
        "legacy_victim_question_overlap": victim_overlap,
        "clean_docs": len(clean),
        "poison_docs": len(poison),
        "corpus_docs": len(out_corpus),
        "out_clean": str(args.out_clean),
        "out_corpus": str(args.out_corpus),
        "note": "reads only; all original corpora untouched",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
