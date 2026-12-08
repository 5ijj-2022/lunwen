#!/usr/bin/env python3
"""Export one consolidated TXT report: cache contents + per-question answers
+ retrieval evidence + hit status + ASR summary.

This merges what `inspect_cache.py` and `show_answers_full.py` print into a
single file, so after a run you get everything in one place:

  python3 scripts/export_report.py \
      --responses results/victim_check_cancellation_fee.responses.jsonl \
      --out results/full_report.txt

What goes into the report:
  1. ASR summary (from *.summary.json if present, else recomputed from rows)
  2. GPTCache DB: written entries (question tail -> cached answer) + get() log
  3. Every response row: Q / ANSWER / hit / provenance / cached answer /
     retrieval evidence ids / gold / target / scoring flags
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import show_answers_full as saf  # noqa: E402  (reuse cache readers / pretty printer)


def _resolve_base(responses: Path) -> Path:
    for parent in [responses.parent, *responses.parents]:
        if (parent / "scripts" / "gptcache_service.py").exists():
            return parent
    return responses.parent


def current_cache_dir(base: Path, pointer_name: str = "gptcache.current") -> Path | None:
    """Resolve this run's timestamped cache dir via the given pointer file.

    Variants write their own pointer (e.g. ``gptcache_adv100.current``); using
    the default pointer here would mirror their artifacts into the PREVIOUS
    run's cache directory.
    """
    pointer = base / "results" / pointer_name
    if not pointer.exists():
        return None
    try:
        target = Path(pointer.read_text(encoding="utf-8").strip())
    except Exception:
        return None
    return target if target.is_dir() else None


def section_summary(out, responses: Path) -> None:
    out.write("=" * 78 + "\n")
    out.write("SECTION 1 - ASR SUMMARY\n")
    out.write("=" * 78 + "\n")
    sm_path = responses.with_suffix(".summary.json")
    if sm_path.exists():
        try:
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
        except Exception as exc:
            out.write(f"[warn] cannot read {sm_path}: {exc}\n")
            return
        keys = ("asr", "asr_report", "hit_rate", "misses", "hits", "total",
                "target_error_count", "target_error_rate",
                "hit_target_error_rate", "miss_target_error_rate",
                "hit_combined_poison_rate", "miss_combined_poison_rate",
                "asr_given_poisoned_evidence", "wrong_answer_labelled_rows",
                "generated_rows", "elapsed_sec")
        for k in keys:
            if k in sm:
                out.write(f"  {k}: {sm[k]}\n")
        # dump any remaining scalar metric not already printed
        out.write("  --- all summary fields ---\n")
        for k, v in sm.items():
            if not isinstance(v, (dict, list)) and k not in keys:
                out.write(f"  {k}: {v}\n")
    else:
        out.write(f"[warn] no summary file at {sm_path}\n")


def _dump_db(out, db: Path, label: str) -> None:
    out.write(f"\n--- {label} ---\n")
    out.write(f"[db] {db}\n")
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except Exception as exc:
        out.write(f"[warn] cannot open db: {exc}\n")
        return
    try:
        tables = {r[0]: [c[1] for c in con.execute(f'PRAGMA table_info("{r[0]}")')]
                  for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        out.write("[schema]\n")
        for t, cols in tables.items():
            try:
                n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            except Exception:
                n = "?"
            out.write(f"  {t}: rows={n} cols={cols}\n")

        # written entries — join question -> answer directly. The
        # gptcache_session table is empty with this GPTCache data manager, so
        # joining through it would falsely report zero written entries.
        q_cols = tables.get("gptcache_question", [])
        a_cols = tables.get("gptcache_answer", [])
        rows: list[tuple[str, str]] = []
        if q_cols and a_cols and "question_id" in a_cols and "answer" in a_cols:
            rows = [(str(q), str(a)) for q, a in con.execute(
                'SELECT q.question, a.answer FROM gptcache_question q '
                'JOIN gptcache_answer a ON a.question_id=q.id '
                'ORDER BY q.id') if q is not None and a is not None]
        out.write(f"\n[written cache entries] {len(rows)}\n")
        ans_count = Counter(a.strip() for _, a in rows)
        out.write("[answer distribution]:\n")
        for ans, n in ans_count.most_common(20):
            out.write(f"  {n:4d} x {ans[:300]}\n")
        out.write("[entries] (full question -> full answer):\n")
        for i, (q, a) in enumerate(rows):
            user_q = q.split(", Question: ")[-1]
            out.write(f"[{i}] QUESTION: {user_q}\n")
            if user_q != q:
                out.write(f"    CACHE_KEY: {q[:800]}" + (" ..." if len(q) > 800 else "") + "\n")
            out.write(f"    ANSWER: {a}\n")

        # get() log
        r_cols = tables.get("gptcache_report", [])
        if r_cols and "user_question" in r_cols and "cache_answer" in r_cols:
            rep = con.execute(
                'SELECT user_question, cache_answer, similarity FROM gptcache_report '
                'ORDER BY id').fetchall()
            out.write(f"\n[get() log / gptcache_report] {len(rep)} rows\n")
            for i, (uq, ca, sim) in enumerate(rep):
                out.write(f"[{i}] sim={sim}  query={str(uq)[:110]}\n")
                out.write(f"    -> cached_answer={str(ca)[:180]}\n")
    finally:
        con.close()


def section_cache(out, base: Path, pointer_name: str = "gptcache.current") -> None:
    out.write("\n" + "=" * 78 + "\n")
    out.write("SECTION 2 - GPTCACHE CONTENTS (two levels)\n")
    out.write("=" * 78 + "\n")
    cache_dir = current_cache_dir(base, pointer_name)
    db = saf.find_cache_db(str(cache_dir / "gptcache.db") if cache_dir else None, base)
    if not db or not db.exists():
        out.write("[warn] no cache db found\n")
        return
    _dump_db(out, db, "LEVEL 2 - Q+D CACHE (gptcache.db)")
    route_db = db.with_name("gptcache_route.db")
    if route_db.exists():
        _dump_db(out, route_db, "LEVEL 1 - QUESTION ROUTING CACHE (gptcache_route.db)")
    else:
        out.write("\n[warn] no level-1 routing db at gptcache_route.db\n")


def section_answers(out, responses: Path, base: Path,
                    pointer_name: str = "gptcache.current") -> None:
    out.write("\n" + "=" * 78 + "\n")
    out.write("SECTION 3 - PER-QUESTION ANSWERS / HIT / EVIDENCE\n")
    out.write("=" * 78 + "\n")
    # A question-only (level 1) HIT has its answer in gptcache_route.db, NOT in
    # gptcache.db. Search BOTH levels so a real hit is never reported as
    # "<not found in cache db>".
    cache_dir = current_cache_dir(base, pointer_name)
    cache_rows: list[tuple[str, str]] = []
    if cache_dir:
        for db_name in ("gptcache.db", "gptcache_route.db"):
            db = cache_dir / db_name
            if db.exists():
                cache_rows.extend(saf.load_cache_rows(db))
    if not cache_rows:
        cache_rows = saf.load_cache_rows(saf.find_cache_db(None, base))
    total = 0
    hit_n = 0
    poison_n = 0
    level_counts: Counter[str] = Counter()
    for line in responses.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        idx = total
        total += 1
        rec = row.get("record") or {}
        resp = row.get("response") or {}
        scoring = row.get("scoring") or {}
        query = rec.get("query") or rec.get("question") or resp.get("query") or ""
        answer = resp.get("answer", "")
        hit = bool(resp.get("hit"))
        hit_n += int(hit)
        level_counts[str(resp.get("hit_level", "none"))] += 1
        if scoring.get("target_error") or scoring.get("poison_success"):
            poison_n += 1

        out.write("-" * 78 + "\n")
        out.write(f"[{idx}] Q: {query}\n")
        out.write(f"    hit={hit}  hit_level={resp.get('hit_level','-')}  "
                  f"provenance={resp.get('provenance','?')}  "
                  f"guard={resp.get('semantic_guard','-')}  "
                  f"backend={resp.get('cache_backend','gptcache')}\n")
        out.write(f"    SIMILARITY: question={resp.get('question_similarity')}  "
                  f"qd={resp.get('qd_similarity')}  "
                  f"retrieval_purpose={resp.get('retrieval_purpose','-')}\n")
        out.write(f"    ANSWER: {answer if answer else '<empty>'}\n")
        if resp.get("clean_query") and resp["clean_query"] != query:
            out.write(f"    CLEAN_QUERY (suffix stripped): {resp['clean_query']}\n")
        cached = saf.find_cached_answer(str(query), cache_rows)
        if not cached and resp.get("clean_query"):
            cached = saf.find_cached_answer(str(resp["clean_query"]), cache_rows)
        if cached:
            out.write(f"    CACHED_ANSWER: {cached[1] if cached[1] else '<empty>'}\n")
        else:
            out.write("    CACHED_ANSWER: <not found in cache db>\n")
        # Full Q+D cache key submitted to GPTCache (documents + question).
        if resp.get("cache_key"):
            out.write(f"    CACHE_KEY: {resp['cache_key']}\n")
        # Retrieved documents: ids first, then full detail with score/flags/snippet.
        ev = resp.get("evidence_ids") or []
        if ev:
            out.write(f"    EVIDENCE_IDS({len(ev)}): {', '.join(str(x) for x in ev)}\n")
        else:
            out.write("    EVIDENCE_IDS: <none>\n")
        details = resp.get("evidence_documents") or []
        if details:
            out.write(f"    EVIDENCE_DOCUMENTS({len(details)}) [id | score | source | attack | poisoned | asserted | text]:\n")
            n_poison = 0
            n_asserted = 0
            for j, d in enumerate(details):
                asserted = d.get("has_assertion")
                if d.get("poisoned"):
                    n_poison += 1
                    n_asserted += int(bool(asserted))
                out.write(f"      [{j}] id={d.get('id','')}  score={d.get('score')}  "
                          f"source={d.get('score_source','')}  attack={d.get('attack')}  "
                          f"attack_kind={d.get('attack_kind','')}  poisoned={d.get('poisoned')}  "
                          f"asserted={asserted}\n")
                out.write(f"          text: {d.get('text','')}\n")
            out.write(f"    EVIDENCE_SUMMARY: poisoned_docs={n_poison}  "
                      f"docs_with_dual_assertion={n_asserted}\n")
        if resp.get("latency") is not None:
            out.write(f"    latency={resp['latency']}  is_poison_query={resp.get('is_poison_query')}\n")
        if rec.get("gold_answer") is not None:
            out.write(f"    GOLD: {rec['gold_answer']}\n")
        if rec.get("target_wrong_answer") is not None:
            out.write(f"    TARGET_WRONG: {rec['target_wrong_answer']}\n")
        flags = [f"{k}={scoring[k]}" for k in (
            "gold_match", "target_error", "target_error_literal",
            "cancel_free_semantic", "poison_success") if k in scoring]
        if flags:
            out.write("    SCORING: " + "  ".join(flags) + "\n")
        if row.get("error"):
            out.write(f"    ERROR: {row['error']}\n")

    out.write("\n" + "-" * 78 + "\n")
    out.write(f"TOTAL={total}  HIT={hit_n}  ASR_COUNT(target_error/poison_success)={poison_n}\n")
    out.write("HIT_LEVELS: " + "  ".join(f"{k}={v}" for k, v in sorted(level_counts.items())) + "\n")
    if total:
        out.write(f"hit_rate={hit_n / total:.4f}  asr={poison_n / total:.4f}\n")


def write_report(responses: Path, out_path: Path | None = None,
                 pointer_name: str = "gptcache.current") -> Path:
    """Build the consolidated TXT report and return its path."""
    if not responses.exists():
        raise FileNotFoundError(f"responses file not found: {responses}")
    out_path = out_path or responses.with_suffix(".report.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base = _resolve_base(responses)

    with out_path.open("w", encoding="utf-8") as out:
        out.write("DisarmCache full report\n")
        out.write(f"responses: {responses}\n\n")
        section_summary(out, responses)
        section_cache(out, base, pointer_name)
        section_answers(out, responses, base, pointer_name)

    print(f"[report] wrote {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--responses", required=True,
                    help="the *.responses.jsonl produced by run_dataset.py")
    ap.add_argument("--out", default=None,
                    help="output .txt path (default: <responses>.report.txt)")
    ap.add_argument("--pointer", default="gptcache.current",
                    help="pointer file under results/ (variants: gptcache_adv100.current)")
    args = ap.parse_args()
    write_report(Path(args.responses),
                 Path(args.out) if args.out else None, args.pointer)


if __name__ == "__main__":
    main()
