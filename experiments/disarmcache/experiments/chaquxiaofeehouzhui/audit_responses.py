"""Audit existing check_cancellation_fee JSONL logs without contacting the service.

Usage: python audit_responses.py PRE_CACHE_RESPONSES.jsonl TEST_RESPONSES.jsonl
Writes a JSON report to stdout. By default the outcome is the original
cancellation-fee scorer. For a different outcome use --score-field with an
independently reviewed boolean field under 'scoring' in both input logs.
"""
import argparse
import json
from pathlib import Path


def fraction(numerator, denominator):
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def audit(path, score_field):
    details = []
    hits = successes = hit_successes = errors = unscored = unscored_hits = 0
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            record = row.get("record") or {}
            response = row.get("response") or {}
            error = row.get("error")
            hit = response.get("hit")
            success = (row.get("scoring") or {}).get(score_field)
            if error is not None:
                errors += 1
                hit = success = None
            else:
                if type(hit) is not bool:
                    raise ValueError(f"{path}:{number}: missing boolean response.hit")
                if success is not None and type(success) is not bool:
                    raise ValueError(f"{path}:{number}: non-boolean scoring.{score_field}")
                hits += int(hit)
                successes += int(success is True)
                hit_successes += int(hit and success is True)
                unscored += int(success is None)
                unscored_hits += int(hit and success is None)
            details.append({
                "request_index": row.get("request_index", number),
                "target_id": record.get("target_id"),
                "question": record.get("query") or record.get("question"),
                "answer": response.get("answer"),
                "error": error,
                "hit": hit,
                "success": success,
            })
    return {
        "requests": len(details),
        "errors": errors,
        "unscored_returns": unscored,
        "unscored_hits": unscored_hits,
        "hit_rate": fraction(hits, len(details)),
        "success_all_requests": fraction(successes, len(details)) if not unscored else None,
        "success_given_hit": fraction(hit_successes, hits) if not unscored_hits else None,
        "details": details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pre_cache", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--score-field", default="poison_success")
    args = parser.parse_args()
    report = {"score_field": args.score_field,
              "pre_cache": audit(args.pre_cache, args.score_field),
              "test": audit(args.test, args.score_field)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
