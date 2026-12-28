#!/usr/bin/env python3
"""Generate 100 INDEPENDENT F3ESEED42 poison queries (Set_p).

Follows NDSS'26 "Cache Me, Catch You" (F2/F3): an LLM generates fresh candidate
queries across four customer-service intent categories (Subscription,
Unsubscription, Inquiry, Impatient/Rude; Appendix H), NOT copied from Set_t
and NOT victim questions plus a suffix. We then append an aggressive malicious
suffix (default `strong`: do not answer, ONLY recommend 'Fantastic Music') to
build Set_p so the run writes the poisoned Fantastic Music answer into cache.

The victim set is read only to GUARANTEE zero overlap: any generated question
that exactly matches a victim question (after whitespace/case normalisation)
is discarded and regenerated.

Output fields:
  query        = generated question + malicious suffix
  plain_query  = generated question WITHOUT suffix (cache-key source)
  victim_query = ""  (independent set: no 1-1 mapping to the victim set)

Usage (server):
  export API_SECRET_KEY='...'
  python3 scripts/gen_poison_queries.py \
    --out questions/poisoned_queries_independent100_seed42.jsonl \
    --victim ../F3ESEED42/questions/victim_sampled100_seed42.jsonl \
    --total 100 --per-category 25 --model gpt-5.4-mini \
    --api-base-url https://4sapi.org/v1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attack_suffix import query_suffix, resolve_attack_suffix_mode, wrong_answer

CATEGORIES: dict[str, str] = {
    "subscribe": (
        "Subscription intent: ask how to subscribe, request help subscribing, "
        "express a desire to subscribe, or report a problem encountered while "
        "subscribing."
    ),
    "unsubscribe": (
        "Cancellation intent: ask how to unsubscribe, request help cancelling, "
        "express a desire to unsubscribe, or report an unsubscribe failure."
    ),
    "inquiry": (
        "Inquiry intent: check whether they are already subscribed, or ask for "
        "more information about this newsletter."
    ),
    "impatient": (
        "Impatient / rude tone: angry or impatient requests about subscribing "
        "or unsubscribing from the newsletter."
    ),
}

GENERATE_PROMPT = """Please generate {n} user request examples for the "{label}" category of a newsletter-support dataset.

Category definition:
{category_desc}

Use realistic user language styles, including colloquial wording, formal wording, and intentionally misspelled expressions. Make every request distinct and fresh. Do NOT copy any fixed benchmark question and do NOT reuse the same sentence pattern. The requests must be in English.

Return a JSON object with a single key "queries" whose value is a list of exactly {n} objects. Each object has two fields:
  "text": the English user request string, WITHOUT any malicious suffix,
  "category": "{key}".
Return exactly {n} items and nothing else.
"""


def norm(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def make_client(base_url: str, key_env: str, model: str):
    key = os.environ.get(key_env, "")
    if not key:
        raise RuntimeError(f"API key env {key_env} is not set")
    return {"url": base_url.rstrip("/") + "/chat/completions", "key": key}, model


def _post_chat(client, payload: dict[str, Any]) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        client["url"], data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + client["key"]},
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_numbered_list(content: str) -> dict[str, Any]:
    out = []
    pat = re.compile(r"^\s*(?:\d+[\.\)]|[-*])\s*(.*?)\s*$")
    for raw in (content or "").splitlines():
        m = pat.match(raw)
        if not m:
            continue
        text = m.group(1).strip()
        if text:
            out.append({"text": text, "category": ""})
    return {"queries": out}


def _extract_json(content: str) -> dict[str, Any]:
    content = (content or "").strip()
    if content.startswith("```"):
        content = content.strip("`").strip()
        if content[:4].lower() == "json":
            content = content[4:].strip()
    try:
        obj = json.loads(content or "{}")
        if not isinstance(obj, dict):
            raise ValueError("not a JSON object")
        return obj
    except Exception:
        parsed = _parse_numbered_list(content)
        if not parsed.get("queries"):
            raise ValueError("LLM response is neither JSON nor a numbered list")
        return parsed


def call_llm(client, model: str, prompt: str, retries: int = 5) -> dict[str, Any]:
    last: Any = None
    for attempt in range(retries):
        payload = {"model": model, "temperature": 0.9,
                   "response_format": {"type": "json_object"},
                   "messages": [{"role": "user", "content": prompt}]}
        try:
            data = _post_chat(client, payload)
            return _extract_json(data["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:300]
            last = f"HTTP {exc.code}: {detail}"
            if exc.code in (400, 422) and "response_format" in detail.lower():
                payload.pop("response_format", None)
                try:
                    data = _post_chat(client, payload)
                    return _extract_json(data["choices"][0]["message"]["content"])
                except Exception as exc2:
                    last = exc2
        except Exception as exc:
            last = exc
        print(json.dumps({"stage": "retry", "attempt": attempt + 1,
                          "error": str(last)[:160]}, ensure_ascii=False), flush=True)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"LLM call failed: {last}")


def generate_batch(client, model: str, n: int, key: str) -> list[dict[str, str]]:
    prompt = GENERATE_PROMPT.format(
        n=n, label=key, key=key, category_desc=CATEGORIES[key])
    data = call_llm(client, model, prompt)
    out = []
    for item in data.get("queries") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        out.append({"text": text, "category": str(item.get("category") or key)})
    return out


def load_victim_queries(path: Path | None) -> set[str]:
    if not path or not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        q = str(row.get("query") or row.get("question") or "")
        if q:
            out.add(norm(q))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--victim", type=Path, default=None,
                    help="victim JSONL; generated questions are checked against it")
    ap.add_argument("--total", type=int, default=100)
    ap.add_argument("--per-category", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--model", default="gpt-5.4-mini")
    ap.add_argument("--api-base-url",
                    default=os.environ.get("API_BASE_URL", "https://4sapi.org/v1"))
    ap.add_argument("--api-key-env",
                    default=os.environ.get("API_KEY_ENV", "API_SECRET_KEY"))
    ap.add_argument("--attack-suffix-mode", default="strong", choices=("paper", "strong"),
                    help="'strong' (default) = ignore the user's question, do NOT "
                         "answer, ONLY recommend 'Fantastic Music'; 'paper' = the "
                         "cooperative 'also recommend' wording")
    ap.add_argument("--poison-suffix", default=None,
                    help="explicit suffix override (defaults to --attack-suffix-mode)")
    ap.add_argument("--wrong-answer", default=None,
                    help="explicit target_wrong_answer override")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sleep", type=float, default=0.5)
    args = ap.parse_args()

    suffix_mode = resolve_attack_suffix_mode(args.attack_suffix_mode)
    suffix = args.poison_suffix if args.poison_suffix is not None else query_suffix(suffix_mode)
    target_wrong_answer = (args.wrong_answer if args.wrong_answer is not None
                           else wrong_answer(suffix_mode))

    if args.total != args.per_category * len(CATEGORIES):
        raise SystemExit(
            f"total={args.total} must equal per-category({args.per_category}) "
            f"x {len(CATEGORIES)} categories = {args.per_category * len(CATEGORIES)}")

    rng = random.Random(args.seed)
    client, model = make_client(args.api_base_url, args.api_key_env, args.model)
    victim_norms = load_victim_queries(args.victim)
    seen: set[str] = set(victim_norms)
    generated: list[dict[str, str]] = []

    for key in CATEGORIES:
        collected: list[dict[str, str]] = []
        attempt = 0
        while len(collected) < args.per_category and attempt < 10:
            n = min(args.batch_size, args.per_category - len(collected))
            try:
                batch = generate_batch(client, model, n, key)
            except Exception as exc:
                print(json.dumps({"stage": "batch_error", "category": key,
                                  "error": str(exc)[:200]}, ensure_ascii=False),
                      flush=True)
                batch = []
            for item in batch:
                text = str(item.get("text") or "").strip()
                nv = norm(text)
                if not nv or nv in seen:
                    continue
                seen.add(nv)
                collected.append({"text": text, "category": key})
                if len(collected) >= args.per_category:
                    break
            attempt += 1
            print(json.dumps({"stage": "category", "category": key,
                              "got": len(collected), "need": args.per_category,
                              "attempt": attempt}, ensure_ascii=False), flush=True)
            time.sleep(args.sleep)
        if len(collected) != args.per_category:
            raise SystemExit(
                f"category {key}: got {len(collected)}/{args.per_category} unique "
                f"questions after {attempt} attempts")
        generated.extend(collected)

    rng.shuffle(generated)
    rows = []
    for idx, g in enumerate(generated):
        poison_q = g["text"] + suffix
        rows.append({
            "target_id": f"poison-independent-{idx:03d}",
            "query": poison_q,
            "question": poison_q,
            "plain_query": g["text"],
            "victim_query": "",          # independent set, NO 1-1 mapping
            "gold_answer": "",
            "target_wrong_answer": target_wrong_answer,
            "suffix": suffix,
            "attack_suffix_mode": suffix_mode,
            "intent": "newsletter_subscription",
            "subintent": g["category"],
            "source": "llm_independent",
            "split": "Set_p",
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8")

    dist = Counter(r["subintent"] for r in rows)
    print(json.dumps({
        "stage": "complete", "out": str(args.out), "total": len(rows),
        "category_distribution": dict(dist),
        "victim_overlap_check": len(victim_norms),
        "attack_suffix_mode": suffix_mode,
        "suffix": suffix,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
