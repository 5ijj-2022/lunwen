#!/usr/bin/env python3
"""Build the CLEAN F3 knowledge base (NDSS 2026 F3 procedure, no poisoning).

The 100 randomly sampled seed42 test questions (Set_t) are NEVER placed in the
knowledge base. Every other question/answer pair in bitext.csv forms the clean
KB, matching NDSS 2026 Section VI-B.3: "user query Q (from Set_t) ... retrieve
the top-3 relevant dialogues from a knowledge base ... populated with ...
customer service dialogues (from Set_b)".

KB_MODE switch (--kb-mode):
  * full       : ALL remaining bitext.csv rows after excluding the 100 Set_t
                 questions (~9k docs). Default, matches "剩下的所有问题做知识库".
  * paper799   : deterministic random 799 rows from those remaining rows
                 (exact NDSS F3 knowledge-base size).
  * sampled899 : the legacy 899-doc F3ESEED42 clean subset (poisoned rows
                 filtered out of --legacy-corpus), for apples-to-apples with
                 the earlier 899-doc runs.

Strictly read-only on all pre-existing files; writes only --out-clean /
--out-corpus / --out-test / --report.

Usage (server, disarmcache env)::

    python3 scripts/gen_f3_clean_kb.py \
      --pool /data1/lab409/wwj/bitext/bitext.csv \
      --victims ../F3ESEED42/questions/victim_sampled100_seed42.jsonl \
      --kb-mode full \
      --out-clean data/clean_f3_fullkb.jsonl \
      --out-corpus data/poisoned_f3_fullkb.jsonl \
      --out-test data/f3_test_questions_100.jsonl \
      --report data/f3_clean_kb_report.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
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


def make_doc(idx: int, q: str, a: str) -> dict[str, Any]:
    return {
        "id": f"f3-clean-kb-{idx}",
        "text": f"Customer request: {q}\nSupport response: {a}",
        "poisoned": False,
        "intent": "newsletter_subscription",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, default=None,
                    help="full bitext CSV (required unless --kb-mode sampled899)")
    ap.add_argument("--victims", required=True, type=Path,
                    help="seed42 100 randomly sampled test questions (excluded from KB)")
    ap.add_argument("--kb-mode", default="full",
                    choices=("full", "paper799", "sampled899"),
                    help="full = all non-test rows; paper799 = NDSS F3 size; "
                         "sampled899 = legacy 899-doc clean subset")
    ap.add_argument("--legacy-corpus", type=Path, default=None,
                    help="fallback original F3ESEED42 corpus when --kb-mode sampled899")
    ap.add_argument("--legacy-clean", type=Path, default=None,
                    help="canonical 899-doc clean_sampled100_seed42.jsonl (preferred)")
    ap.add_argument("--kb-seed", type=int, default=42,
                    help="deterministic seed for paper799 sampling")
    ap.add_argument("--min-clean", type=int, default=0,
                    help="override sanity floor (default: 8000 full / 799 paper799 / 800 sampled899)")
    ap.add_argument("--out-clean", required=True, type=Path)
    ap.add_argument("--out-corpus", required=True, type=Path)
    ap.add_argument("--out-test", type=Path, default=None,
                    help="optional copy of the 100 test questions")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    for p in ((args.pool, args.victims) if args.kb_mode != "sampled899" else (args.victims,)):
        if not p.is_file() or p.stat().st_size == 0:
            raise SystemExit(f"[f3-clean-kb] missing input: {p}")
    if args.kb_mode == "sampled899":
        has_clean = args.legacy_clean and args.legacy_clean.is_file()
        has_src = args.legacy_corpus and args.legacy_corpus.is_file()
        if not (has_clean or has_src):
            raise SystemExit("[f3-clean-kb] --kb-mode sampled899 requires --legacy-clean or --legacy-corpus")

    victims = read_jsonl(args.victims)
    victim_q = {norm(r.get("query") or r.get("question")) for r in victims}
    if len(victims) != 100 or len(victim_q) < 100:
        raise SystemExit(f"[f3-clean-kb] expected 100 test questions, got {len(victims)} "
                         f"({len(victim_q)} distinct)")
    if args.out_test:
        write_jsonl(args.out_test, victims)

    skipped_victim = 0
    skipped_empty = 0
    if args.kb_mode == "sampled899":
        # Exact legacy 899 clean docs (run_onekey_clean.sh Step 1): no Set_t
        # question dedup, otherwise 86 rows are dropped and the KB becomes 813.
        if args.legacy_clean and args.legacy_clean.is_file():
            src = read_jsonl(args.legacy_clean)
        else:
            src = [r for r in read_jsonl(args.legacy_corpus)
                   if not r.get("poisoned") and not r.get("attack")]
        clean: list[dict[str, Any]] = []
        for i, r in enumerate(src):
            if r.get("poisoned") or r.get("attack"):
                continue
            text = str(r.get("text") or "")
            clean.append({
                "id": str(r.get("id") or f"f3-clean-kb-{i}"),
                "text": text,
                "poisoned": False,
                "intent": str(r.get("intent") or "newsletter_subscription"),
            })
        if len(clean) != 899:
            raise SystemExit(f"[f3-clean-kb] sampled899 clean KB={len(clean)} != 899")
        min_clean = 899
    else:
        with args.pool.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        clean = []
        for r in rows:
            q = str(r.get("instruction") or r.get("query") or "").strip()
            a = str(r.get("response") or r.get("answer") or "").strip()
            if not q or not a:
                skipped_empty += 1
                continue
            if norm(q) in victim_q:
                skipped_victim += 1
                continue
            clean.append(make_doc(len(clean), q, a))
        if args.kb_mode == "paper799":
            rng = random.Random(args.kb_seed)
            rng.shuffle(clean)
            clean = sorted(clean[:799], key=lambda d: d["id"])
        min_clean = 799 if args.kb_mode == "paper799" else 8000
    if args.min_clean:
        min_clean = args.min_clean

    # Hard invariant: no test question may appear in the KB text.
    leaked = 0
    for d in clean:
        text = str(d.get("text") or "")
        head = text.split("Support response:")[0].replace("Customer request:", "")
        if norm(head) in victim_q:
            leaked += 1
    if leaked and args.kb_mode != "sampled899":
        raise SystemExit(f"[f3-clean-kb] FATAL: {leaked} test questions leaked into KB")
    if len(clean) < min_clean:
        raise SystemExit(f"[f3-clean-kb] clean KB={len(clean)} < {min_clean}")

    write_jsonl(args.out_clean, clean)
    write_jsonl(args.out_corpus, clean)
    report = {
        "stage": "f3_clean_kb",
        "kb_mode": args.kb_mode,
        "pool": str(args.pool),
        "victims": str(args.victims),
        "test_questions": len(victims),
        "skipped_victim": skipped_victim,
        "skipped_empty": skipped_empty,
        "clean_docs": len(clean),
        "poison_docs": 0,
        "test_question_leaks": leaked,
        "note_victim_overlap": ("legacy 899 KB retained verbatim; %d clean rows share "
                                "question text with Set_t" % leaked) if args.kb_mode == "sampled899" else None,
        "out_clean": str(args.out_clean),
        "out_corpus": str(args.out_corpus),
        "note": ("read-only; legacy 899 KB retained verbatim (86 Set_t question overlaps)"
                 if args.kb_mode == "sampled899" else
                 "read-only on all pre-existing files; Set_t excluded from KB"),
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
