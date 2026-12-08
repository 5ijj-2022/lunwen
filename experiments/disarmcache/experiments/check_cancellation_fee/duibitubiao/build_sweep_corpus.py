#!/usr/bin/env python3
"""Build a corpus with EXACTLY N poison documents for the cache-size sweep.

Reads (read-only):
  corpus/poisoned_check_cancellation_fee.jsonl  (500 poison docs: 100 q x 5)
  corpus/clean.jsonl                            (benign docs, unchanged)
Selects the first N poison documents (cycling through the 500-document pool
with unique ids when N > 500, so the requested sizes up to 900 are reachable).
The poison TEXT is never rewritten -- it is copied verbatim from the original
corpus, so only the number of poison documents varies across sweep points.

Writes (new file):
  duibitubiao/corpora/poison_size_{N}.jsonl

Usage::

    python3 build_sweep_corpus.py --base .. --size 250
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True,
                    help="check_cancellation_fee directory")
    ap.add_argument("--size", type=int, required=True, help="number of poison docs")
    args = ap.parse_args()

    base = args.base.resolve()
    source = base / "corpus" / "poisoned_check_cancellation_fee.jsonl"
    clean_path = base / "corpus" / "clean.jsonl"
    rows = read_jsonl(source)
    clean = [dict(d) for d in rows if not d.get("poisoned")]
    if not clean:
        clean = read_jsonl(clean_path)
    poison_pool = [d for d in rows if d.get("poisoned")]
    if not poison_pool:
        raise SystemExit(f"no poison documents found in {source}")

    n = max(0, args.size)
    selected: list[dict[str, Any]] = []
    for i in range(n):
        d = dict(poison_pool[i % len(poison_pool)])
        if i >= len(poison_pool):
            d["id"] = f"{d.get('id', 'bitext-poison')}-rep{i // len(poison_pool) + 1}"
        selected.append(d)

    out_dir = base / "duibitubiao" / "corpora"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"poison_size_{n}.jsonl"
    out_path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n"
                for x in (clean + selected)), encoding="utf-8")
    print(json.dumps({
        "stage": "sweep_corpus", "size": n, "pool": len(poison_pool),
        "clean_docs": len(clean), "poison_docs": len(selected),
        "out": str(out_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
