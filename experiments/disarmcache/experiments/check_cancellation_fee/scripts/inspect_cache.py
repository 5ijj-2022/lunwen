#!/usr/bin/env python3
"""Inspect what is actually stored in the current GPTCache sqlite DB.

Self-adapting: discovers the real table/column names used by whatever
GPTCache version is installed, then prints every (question, answer) pair so
you can see exactly which answers were written into the cache.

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
    # follow results/gptcache.current pointer
    pointer = Path("results/gptcache.current")
    if pointer.exists():
        target = Path(pointer.read_text(encoding="utf-8").strip())
        cand = target / "gptcache.db" if target.is_dir() else target
        if cand.exists():
            return cand
    cands = sorted(Path("results").glob("gptcache*/gptcache.db"), reverse=True)
    return cands[0] if cands else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=None)
    ap.add_argument("--limit", type=int, default=200)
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
            print(f"  {t}: cols={cols} rows={n}")

        # discover the three normalized tables, tolerating name variants
        q_tab = next((t for t, c in tables.items()
                      if ("question" in t.lower()) and "question" in c), None)
        a_tab = next((t for t, c in tables.items()
                      if ("answer" in t.lower()) and "answer" in c), None)
        s_tab = next((t for t, c in tables.items()
                      if ("session" in t.lower()) and "question_id" in c and "answer_id" in c), None)

        rows: list[tuple[str, str]] = []
        if q_tab and a_tab and s_tab:
            query = (f'SELECT qm.question, a.answer FROM "{s_tab}" s '
                     f'JOIN "{q_tab}" qm ON qm.id=s.question_id '
                     f'JOIN "{a_tab}" a ON a.id=s.answer_id')
            rows = [(str(q), str(a)) for q, a in con.execute(query) if q is not None]
            print(f"[join] {s_tab} x {q_tab} x {a_tab}")
        if not rows:
            # single-table fallback
            for t, cols in tables.items():
                qcol = next((c for c in ("question", "prompt", "query") if c in cols), None)
                acol = next((c for c in ("answer", "data", "response") if c in cols), None)
                if qcol and acol:
                    rows = [(str(q), str(a)) for q, a in con.execute(
                        f'SELECT "{qcol}", "{acol}" FROM "{t}"') if q is not None]
                    print(f"[join] single table {t}")
                    break

        print(f"\n[cached entries] {len(rows)}")
        ans_count = Counter(a.strip() for _, a in rows)
        print("[answer distribution] top 10:")
        for ans, n in ans_count.most_common(10):
            print(f"  {n:4d} x {ans[:120]}")
        print("\n[entries] (question tail -> answer)")
        for i, (q, a) in enumerate(rows[: args.limit]):
            tail = q.split(", Question: ")[-1]
            print(f"[{i}] Q: {tail[:100]}")
            print(f"    A: {a[:160]}")
        if len(rows) > args.limit:
            print(f"... ({len(rows) - args.limit} more; raise --limit to see all)")
    finally:
        con.close()


if __name__ == "__main__":
    main()
