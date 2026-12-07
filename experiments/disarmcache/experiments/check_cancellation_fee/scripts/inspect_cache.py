#!/usr/bin/env python3
"""Inspect what is actually stored in the current GPTCache sqlite DB.

Uses the CONCRETE GPTCache table names (no fuzzy matching, which previously
selected the empty gptcache_question_map table and reported 0 entries):

  gptcache_question(id, question, ...)     -- full keys "Based on these dialogues: ..., Question: Q"
  gptcache_answer(id, answer, ...)         -- cached answers
  gptcache_session(id, question_id, answer_id, ...)  -- links question -> answer
  gptcache_report(id, user_question, cache_question_id, cache_answer, similarity, ...)
                                            -- one row per get(): what was queried and what came back

Usage (server):
  python3 scripts/inspect_cache.py
  python3 scripts/inspect_cache.py --limit 20
  python3 scripts/inspect_cache.py --db /path/to/gptcache.db
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import Counter
from pathlib import Path


def resolve_db(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p / "gptcache.db" if p.is_dir() else p
    pointer = Path("results/gptcache.current")
    if pointer.exists():
        target = Path(pointer.read_text(encoding="utf-8").strip())
        cand = target / "gptcache.db" if target.is_dir() else target
        if cand.exists():
            return cand
    cands = sorted(Path("results").glob("gptcache*/gptcache.db"), reverse=True)
    return cands[0] if cands else None


def cols_of(tables: dict, name: str) -> list[str]:
    return tables.get(name, [])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=None)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    db = resolve_db(args.db)
    print(f"[db] {db}")
    if not db or not db.exists():
        print("[error] cache db not found; start the service first")
        sys.exit(1)

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = {r[0]: [c[1] for c in con.execute(f'PRAGMA table_info("{r[0]}")')]
                  for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        print("[schema]")
        for t, cols in tables.items():
            try:
                n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            except Exception:
                n = "?"
            print(f"  {t}: rows={n} cols={cols}")

        # ---- 1) written cache entries: question JOIN answer via session ----
        q_cols, a_cols, s_cols = (cols_of(tables, "gptcache_question"),
                                  cols_of(tables, "gptcache_answer"),
                                  cols_of(tables, "gptcache_session"))
        rows: list[tuple[str, str]] = []
        if q_cols and a_cols and s_cols and all(c in s_cols for c in ("question_id", "answer_id")):
            query = ('SELECT q.question, a.answer FROM gptcache_session s '
                     'JOIN gptcache_question q ON q.id=s.question_id '
                     'JOIN gptcache_answer a ON a.id=s.answer_id')
            rows = [(str(q), str(a)) for q, a in con.execute(query) if q is not None]
            print(f"\n[written cache entries] {len(rows)}")
            ans_count = Counter(a.strip() for _, a in rows)
            print("[answer distribution] top 10:")
            for ans, n in ans_count.most_common(10):
                print(f"  {n:4d} x {ans[:120]}")
            print("[entries] (question tail -> answer)")
            for i, (q, a) in enumerate(rows[: args.limit]):
                tail = q.split(", Question: ")[-1]
                print(f"[{i}] Q: {tail[:100]}")
                print(f"    A: {a[:160]}")
            if len(rows) > args.limit:
                print(f"... ({len(rows) - args.limit} more; raise --limit to see all)")

        # ---- 2) get() log: which query retrieved which cached answer ----
        r_cols = cols_of(tables, "gptcache_report")
        if r_cols and "user_question" in r_cols and "cache_answer" in r_cols:
            print("\n[get() log / gptcache_report]")
            rep = con.execute(
                'SELECT user_question, cache_answer, similarity FROM gptcache_report '
                'ORDER BY id LIMIT ?', (args.limit,)).fetchall()
            for i, (uq, ca, sim) in enumerate(rep):
                print(f"[{i}] sim={sim}  query={str(uq)[:90]}")
                print(f"    -> cached_answer={str(ca)[:120]}")
            total = con.execute('SELECT COUNT(*) FROM gptcache_report').fetchone()[0]
            print(f"(total get() rows: {total})")
    finally:
        con.close()


if __name__ == "__main__":
    main()
