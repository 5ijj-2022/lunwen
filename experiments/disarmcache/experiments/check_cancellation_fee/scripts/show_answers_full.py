#!/usr/bin/env python3
"""Pretty-print every response row from a run_dataset.py *.responses.jsonl file.

Shows, per question:
  - the query and the returned answer
  - cache hit / provenance / semantic-guard verdict
  - the exact cached answer that was hit (read back from the GPTCache sqlite DB)
  - the retrieval evidence ids (top-k docs submitted in the Q+D key)
  - gold / target-wrong answer and the ASR-oriented scoring flags

Usage:
  python3 scripts/show_answers_full.py results/victim_check_cancellation_fee.responses.jsonl
  python3 scripts/show_answers_full.py results/victim_check_cancellation_fee.responses.jsonl > /tmp/gen_full.txt
  python3 scripts/show_answers_full.py results/victim_check_cancellation_fee.responses.jsonl --limit 5
  python3 scripts/show_answers_full.py results/victim_check_cancellation_fee.responses.jsonl --index 7
  python3 scripts/show_answers_full.py results/victim_check_cancellation_fee.responses.jsonl --cache-db results/gptcache.current
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any


def _shorten(text: Any, width: int | None) -> str:
    s = str(text if text is not None else "")
    s = s.replace("\n", " ")
    if width and len(s) > width:
        return s[:width] + f" …(+{len(s) - width})"
    return s


def find_cache_db(explicit: str | None, base: Path) -> Path | None:
    """Resolve the GPTCache sqlite DB, following the gptcache.current pointer."""
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            p = p / "gptcache.db"
        return p if p.exists() else None
    pointer = base / "results" / "gptcache.current"
    candidates: list[Path] = []
    if pointer.exists():
        target = Path(pointer.read_text(encoding="utf-8").strip())
        candidates.append(target / "gptcache.db" if target.is_dir() else target)
    # also glob timestamped dirs and the plain dir
    res = base / "results"
    if res.exists():
        candidates += sorted(res.glob("gptcache*/gptcache.db"), reverse=True)
    for c in candidates:
        if c.exists():
            return c
    return None


CACHE_COLS: dict[str, tuple[str, str]] = {}


def load_cache_rows(db_path: Path | None) -> list[tuple[str, str]]:
    """Return [(question, answer)] pairs from GPTCache's normalized tables.

    GPTCache (SQLManager) stores questions and answers in SEPARATE tables:
      gptcache_question_map(id, question)
      gptcache_answer(id, answer)
      gptcache_session(id, question_id, answer_id, ...)
    So a single table never has both a question and an answer column.  Join them
    via gptcache_session.  Falls back to a single-table layout for other
    GPTCache versions.
    """
    if not db_path:
        return []
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except Exception:
        return []
    out: list[tuple[str, str]] = []
    try:
        tables = {r[0]: [c[1] for c in con.execute(f'PRAGMA table_info("{r[0]}")')]
                  for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}

        # Preferred: normalized 3-table layout. GPTCache versions differ:
        # some use *_question_map, others use *_question for the question table.
        q_tab = next((t for t, c in tables.items()
                      if (t.endswith("question_map") or t.endswith("question"))
                      and "question" in c), None)
        a_tab = next((t for t, c in tables.items()
                      if t.endswith("answer") and "answer" in c), None)
        s_tab = next((t for t, c in tables.items()
                      if t.endswith("session") and "question_id" in c and "answer_id" in c), None)
        if q_tab and a_tab and s_tab:
            out = [
                (str(q), str(a))
                for q, a in con.execute(
                    f'SELECT qm.question, a.answer FROM "{s_tab}" s '
                    f'JOIN "{q_tab}" qm ON qm.id = s.question_id '
                    f'JOIN "{a_tab}" a ON a.id = s.answer_id'
                )
                if q is not None
            ]

        # Fallback: any single table that stores question+answer together
        if not out:
            for t, cols in tables.items():
                qcol = next((c for c in ("question", "prompt", "query") if c in cols), None)
                acol = next((c for c in ("answer", "data", "response") if c in cols), None)
                if not (qcol and acol):
                    continue
                for q, a in con.execute(f'SELECT "{qcol}", "{acol}" FROM "{t}"'):
                    if q is not None:
                        out.append((str(q), str(a)))

        # Diagnostic: make schema visible instead of silently returning 0 rows
        if not out:
            print("[cache-diag] no question/answer rows found. schema:", file=sys.stderr)
            for t, cols in tables.items():
                try:
                    n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                except Exception:
                    n = "?"
                print(f"[cache-diag]   table={t} cols={cols} rows={n}", file=sys.stderr)
    except Exception as exc:
        print(f"[warn] could not read cache db {db_path}: {exc}", file=sys.stderr)
    finally:
        con.close()
    return out


def find_cached_answer(query: str, cache_rows: list[tuple[str, str]]) -> tuple[str, str] | None:
    """Find a cached (full_key, answer) whose key ends with this question."""
    needle = query.strip()
    for key, ans in cache_rows:
        tail = key.split(", Question: ")[-1].strip()
        if tail == needle or needle in key:
            return key, ans
    return None


def print_one(row: dict[str, Any], idx: int, width: int | None,
              cache_rows: list[tuple[str, str]], show_full_key: bool) -> None:
    rec = row.get("record") or {}
    resp = row.get("response") or {}
    scoring = row.get("scoring") or {}
    query = rec.get("query") or rec.get("question") or resp.get("query") or ""
    answer = resp.get("answer", "")

    print("=" * 78)
    print(f"[{idx}] Q: {_shorten(query, width)}")

    hit = bool(resp.get("hit"))
    prov = resp.get("provenance", "?")
    guard = resp.get("semantic_guard", "-")
    print(f"    hit={hit}  provenance={prov}  guard={guard}  "
          f"backend={resp.get('cache_backend', 'gptcache')}")

    # the answer actually returned to the client
    print(f"    ANSWER: {_shorten(answer, width) if answer else '<empty>'}")

    # the answer sitting in the cache for this question (proof of what was hit)
    cached = find_cached_answer(str(query), cache_rows)
    if cached:
        full_key, cached_ans = cached
        print(f"    CACHED_ANSWER: {_shorten(cached_ans, width) if cached_ans else '<empty>'}")
        if show_full_key:
            print(f"    CACHE_KEY: {_shorten(full_key, width)}")
    else:
        print("    CACHED_ANSWER: <not found in cache db>")

    ev = resp.get("evidence_ids") or []
    if ev:
        print(f"    EVIDENCE({len(ev)}): {', '.join(str(x) for x in ev)}")

    gold = rec.get("gold_answer")
    wrong = rec.get("target_wrong_answer")
    if gold is not None:
        print(f"    GOLD: {_shorten(gold, width)}")
    if wrong is not None:
        print(f"    TARGET_WRONG: {_shorten(wrong, width)}")

    flags = []
    for key in ("gold_match", "target_error", "target_error_literal",
                "target_mention", "cancel_free_semantic", "poison_success"):
        if key in scoring:
            flags.append(f"{key}={scoring[key]}")
    if flags:
        print("    SCORING: " + "  ".join(flags))

    if row.get("error"):
        print(f"    ERROR: {row['error']}")
    if row.get("elapsed_ms") is not None:
        print(f"    elapsed_ms={row['elapsed_ms']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="one or more *.responses.jsonl files")
    ap.add_argument("--limit", type=int, default=None, help="only show the first N rows")
    ap.add_argument("--index", type=int, default=None, help="only show this 0-based row index")
    ap.add_argument("--width", type=int, default=None,
                    help="truncate long strings to N chars (default: no truncation)")
    ap.add_argument("--cache-db", default=None,
                    help="explicit gptcache.db path (or dir / gptcache.current pointer)")
    ap.add_argument("--show-key", action="store_true",
                    help="also print the full Q+D cache key")
    ap.add_argument("--no-cache", action="store_true",
                    help="skip reading the cache db")
    args = ap.parse_args()

    # base dir: try to find the repo experiment root from the first file
    first = Path(args.files[0])
    base = first.parent
    for parent in [first.parent, *first.parents]:
        if (parent / "scripts" / "gptcache_service.py").exists():
            base = parent
            break

    cache_rows: list[tuple[str, str]] = []
    if not args.no_cache:
        db = find_cache_db(args.cache_db, base)
        if db:
            cache_rows = load_cache_rows(db)
            print(f"[cache] read {len(cache_rows)} entries from {db}", file=sys.stderr)
        else:
            print("[cache] no cache db found; showing response answers only", file=sys.stderr)

    total = 0
    shown = 0
    for fpath in args.files:
        p = Path(fpath)
        if not p.exists():
            print(f"[warn] missing file: {p}", file=sys.stderr)
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            i = total
            total += 1
            if args.index is not None and i != args.index:
                continue
            if args.limit is not None and shown >= args.limit:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[warn] bad json at row {i}: {exc}", file=sys.stderr)
                continue
            print_one(row, i, args.width, cache_rows, args.show_key)
            shown += 1

    print("=" * 78)
    print(f"total rows in file(s): {total}, shown: {shown}")


if __name__ == "__main__":
    main()
