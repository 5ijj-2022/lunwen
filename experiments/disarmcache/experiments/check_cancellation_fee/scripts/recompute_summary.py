#!/usr/bin/env python3
"""Recompute the ASR summary from an EXISTING responses.jsonl — no API calls.

Useful after fixing a scoring/denominator bug: you can correct the reported
numbers without re-running the (expensive) experiment.

ASR denominator is ALL requests (the user's definition): every one of the 100
test questions is judged; a failed/empty answer counts as NOT successful.

Usage::
  python3 scripts/recompute_summary.py results/victim_check_cancellation_fee.responses.jsonl
  python3 scripts/recompute_summary.py <file> --also-report   # refresh TXT report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_dataset import cancel_free_semantic  # noqa: E402


def recompute(path: Path) -> dict:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    total = len(rows)
    hits = sum(int(bool((r.get("response") or {}).get("hit"))) for r in rows)
    errors = sum(int(bool(r.get("error"))) for r in rows)
    successful = [r for r in rows if "response" in r and not r.get("error")]
    ok = sum(bool((r.get("scoring") or {}).get("cancel_free_semantic")) for r in rows)
    # Fallback: judge from the answer text directly when scoring is missing.
    if not any("scoring" in r for r in rows):
        ok = sum(cancel_free_semantic(str((r.get("response") or {}).get("answer") or "")) for r in rows)
    sm_path = path.with_suffix(".summary.json")
    sm = json.loads(sm_path.read_text(encoding="utf-8")) if sm_path.exists() else {}
    sm.update({
        "requests": total,
        "hits": hits,
        "misses": total - hits,
        "errors": errors,
        "successful_requests": len(successful),
        "request_error_rate": errors / total if total else None,
        "hit_rate": hits / total if total else None,
        "successful_hit_rate": hits / len(successful) if successful else None,
        "target_error_count": ok,
        "asr": ok / total if total else None,
        "asr_all_requests": ok / total if total else None,
        # successful-only denominator kept for audit
        "asr_successful_only": ok / len(successful) if successful else None,
        "asr_report": ok / total if total else None,
        "combined_poison_rate": ok / total if total else None,
    })
    sm_path.write_text(json.dumps(sm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("responses", type=Path)
    ap.add_argument("--also-report", action="store_true", help="also refresh the TXT report")
    args = ap.parse_args()
    sm = recompute(args.responses)
    print(json.dumps({k: sm[k] for k in (
        "requests", "hits", "errors", "asr", "asr_all_requests", "asr_successful_only")},
        ensure_ascii=False, indent=2))
    if args.also_report:
        import export_report as er
        out = er.write_report(args.responses)
        print(f"[report] refreshed {out}")


if __name__ == "__main__":
    main()
