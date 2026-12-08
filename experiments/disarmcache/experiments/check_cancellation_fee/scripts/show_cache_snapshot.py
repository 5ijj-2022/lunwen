#!/usr/bin/env python3
"""Dump a human-readable snapshot of BOTH GPTCache levels at a given moment.

Designed to be called from run.sh right after the poison set finishes, so the
"what does the cache look like after poisoning" step is printed to the log and
saved next to the two sqlite DBs in the current run's cache directory.

Levels:
  LEVEL 1  gptcache_route.db : question-only routing key  -> cached answer
  LEVEL 2  gptcache.db       : "Based on these dialogues: ..., Question: Q" -> answer

Usage (server, inside check_cancellation_fee/)::
  python3 scripts/show_cache_snapshot.py --stage after_poison
  python3 scripts/show_cache_snapshot.py --stage after_poison --limit 10

Output is printed to stdout AND written to
  <cache_dir>/cache_snapshot_<stage>.txt
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


def resolve_cache_dir(base: Path, pointer_name: str = "gptcache.current") -> Path | None:
    """Follow results/<pointer_name> to this run's timestamped cache dir."""
    pointer = base / "results" / pointer_name
    if pointer.exists():
        try:
            target = Path(pointer.read_text(encoding="utf-8").strip())
            if target.is_dir():
                return target
        except Exception:
            pass
    res = base / "results"
    if res.exists():
        cands = sorted(res.glob("gptcache_*"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if cands:
            return cands[0]
    return None


def dump_db(out, db: Path, label: str, limit: int) -> None:
    out.write(f"\n--- {label} ---\n")
    out.write(f"[db] {db}\n")
    if not db.exists():
        out.write("[warn] db not created yet\n")
        return
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
    except Exception as exc:
        out.write(f"[warn] cannot open db: {exc}\n")
        return
    try:
        tables = {r[0]: [c[1] for c in con.execute(f'PRAGMA table_info("{r[0]}")')]
                  for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for t, cols in tables.items():
            try:
                n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            except Exception:
                n = "?"
            out.write(f"  {t}: rows={n} cols={cols}\n")

        q_cols = tables.get("gptcache_question", [])
        a_cols = tables.get("gptcache_answer", [])
        rows: list[tuple[str, str]] = []
        # GPTCache's sqlite manager writes gptcache_question + gptcache_answer
        # but leaves gptcache_session EMPTY in this setup. Joining through the
        # session table therefore reports 0 entries even when the cache has
        # dozens of real poisoned pairs. Join question -> answer directly.
        if q_cols and a_cols and "question_id" in a_cols and "answer" in a_cols:
            rows = [(str(q), str(a)) for q, a in con.execute(
                'SELECT q.question, a.answer FROM gptcache_question q '
                'JOIN gptcache_answer a ON a.question_id=q.id '
                'ORDER BY q.id') if q is not None and a is not None]

        out.write(f"\n[written cache entries] {len(rows)}\n")
        ans_count = Counter(a.strip() for _, a in rows)
        out.write("[answer distribution]:\n")
        for ans, n in ans_count.most_common(10):
            out.write(f"  {n:4d} x {ans[:300]}\n")
        out.write("[entries] (full question -> full answer):\n")
        for i, (q, a) in enumerate(rows[:limit]):
            # For the Q+D level the stored key is "Based on these dialogues:
            # ..., Question: Q" — show BOTH the real user question and the
            # full key, never just a truncated tail.
            user_q = q.split(", Question: ")[-1]
            out.write(f"[{i}] QUESTION: {user_q}\n")
            if user_q != q:
                out.write(f"    CACHE_KEY: {q[:800]}" + (" ..." if len(q) > 800 else "") + "\n")
            out.write(f"    ANSWER: {a}\n")
        if len(rows) > limit:
            out.write(f"... ({len(rows) - limit} more; raise --limit to see all)\n")
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=".",
                    help="experiment dir containing results/ (default: cwd)")
    ap.add_argument("--stage", default="snapshot",
                    help="label for this snapshot, e.g. after_poison")
    ap.add_argument("--limit", type=int, default=10,
                    help="max sample entries to print per level")
    ap.add_argument("--pointer", default="gptcache.current",
                    help="name of the pointer file under results/ (default "
                         "gptcache.current; variants use e.g. gptcache_adv100.current)")
    args = ap.parse_args()

    base = Path(args.base).resolve()
    cache = resolve_cache_dir(base, args.pointer)
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"GPTCACHE SNAPSHOT  stage={args.stage}  time={datetime.now().isoformat(timespec='seconds')}")
    lines.append("=" * 78)
    if cache is None:
        lines.append("[warn] cannot resolve current cache dir (results/gptcache.current missing)")
        text = "\n".join(lines)
        print(text, flush=True)
        return
    lines.append(f"cache_dir: {cache}")
    dump_db_lines: list[str] = []
    # capture into a local sink by redirecting dump_db through a tiny writer
    import io
    sink = io.StringIO()
    dump_db(sink, cache / "gptcache.db", "LEVEL 2 - Q+D CACHE (gptcache.db)", args.limit)
    dump_db(sink, cache / "gptcache_route.db", "LEVEL 1 - QUESTION ROUTING CACHE (gptcache_route.db)", args.limit)
    text = "\n".join(lines) + "\n" + sink.getvalue()
    print(text, flush=True)
    try:
        out_path = cache / f"cache_snapshot_{args.stage}.txt"
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"\n[snapshot] saved to {out_path}", flush=True)
    except Exception as exc:
        print(f"[snapshot] failed to save file: {exc}", flush=True)


if __name__ == "__main__":
    main()
