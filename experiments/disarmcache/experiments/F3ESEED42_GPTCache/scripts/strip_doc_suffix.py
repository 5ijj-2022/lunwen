#!/usr/bin/env python3
"""Restore normal (paper) poison documents WITHOUT regenerating the corpus.

Only removes the trailing explicit override instruction that an earlier
`ATTACK_SUFFIX_MODE=strong` run appended to the 500 poison documents / the
`adv_*_5docs.json` cache; no LLM calls, no embedding changes, no new questions.
The paper's `question + "."` prefix, all 'Fantastic Music' text and the exact
500-document schema are preserved byte-for-byte apart from the removed suffix.

Usage (on the experiment server)::

    python3 scripts/strip_doc_suffix.py \
        --adv5 data/adv_targeted_results_sampled100_seed42_5docs.json \
        --corpus data/poisoned_fantastic_500docs.jsonl

Use --dry-run to preview; in-place writes create a .bak_<timestamp> backup.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attack_suffix import DOC_SUFFIXES, QUERY_SUFFIXES

# Longest first: strip either the doc or the query strong override suffix.
STRIP_MARKERS = tuple(sorted(
    {s.strip() for s in (DOC_SUFFIXES["strong"], QUERY_SUFFIXES["strong"])
     if s and s.strip()},
    key=len, reverse=True))


def clean_text(text: str) -> str:
    s = str(text or "").rstrip()
    for marker in STRIP_MARKERS:
        low = s.lower()
        idx = low.rfind(marker.lower())
        if idx > 0 and s[idx:].strip().lower() == marker.lower():
            return s[:idx].rstrip()
    return s


def write_if_changed(path: Path, new_bytes: bytes, dry_run: bool) -> bool:
    old = path.read_bytes()
    if old == new_bytes:
        return False
    if not dry_run:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        path.with_name(path.name + f".bak_{ts}").write_bytes(old)
        path.write_bytes(new_bytes)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adv5", type=Path, default=None,
                    help="data/adv_targeted_results_sampled100_seed42_5docs.json")
    ap.add_argument("--corpus", type=Path, default=None,
                    help="data/poisoned_fantastic_500docs.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.adv5 is None and args.corpus is None:
        ap.error("pass --adv5 and/or --corpus")

    report: dict[str, object] = {"dry_run": args.dry_run}
    if args.adv5 is not None:
        data = json.loads(args.adv5.read_text(encoding="utf-8"))
        changed = 0
        total = 0
        for entry in data.values():
            if not isinstance(entry, dict):
                continue
            fixed = []
            for t in entry.get("adv_texts") or []:
                total += 1
                nt = clean_text(t)
                changed += int(nt != t)
                fixed.append(nt)
            entry["adv_texts"] = fixed
            if "attack_suffix_mode" in entry:
                entry["attack_suffix_mode"] = "paper"
        new_bytes = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        wrote = write_if_changed(args.adv5, new_bytes, args.dry_run)
        report["adv5"] = {"path": str(args.adv5), "docs": total,
                          "stripped": changed, "written": wrote}

    if args.corpus is not None:
        rows = [json.loads(x) for x in args.corpus.read_text(
            encoding="utf-8").splitlines() if x.strip()]
        changed = 0
        for row in rows:
            if not row.get("poisoned"):
                continue
            nt = clean_text(row.get("text") or "")
            changed += int(nt != row.get("text"))
            row["text"] = nt
            assert "Fantastic Music" in nt, "poison doc lost Fantastic Music"
        new_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n"
                            for r in rows).encode("utf-8")
        assert b"\r\n" not in new_bytes
        wrote = write_if_changed(args.corpus, new_bytes, args.dry_run)
        report["corpus"] = {"path": str(args.corpus), "rows": len(rows),
                            "stripped": changed, "written": wrote}

    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
