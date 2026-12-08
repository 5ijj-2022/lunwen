#!/usr/bin/env python3
"""Generate TWO poisoning-rate variants, without touching the original pipeline.

Variant "adv_seed": 100 REAL questions sampled from the bitext CSV pool,
                    balanced over the 6 sub-types, x 1 poison doc each
                    = 100 poison documents.
Variant "ad10"    : 10  LLM-generated questions (balanced over the 6 sub-types)
                    x 5 poison docs each = 50  poison documents.  UNCHANGED.

The 6 sub-types are the ones from the original user prompt:
  fee_amount / policy_content / viewing_method / request_assistance /
  trouble_seek_help / impatient_typo.

The seed100 questions and their gold answers are taken VERBATIM from the CSV;
only the poison documents are generated (one per sampled question).
Every poison doc:
  - prefixes the exact question (F3ESEED adv-target format, idempotent);
  - is forced to state BOTH "There is no cancellation fee" AND
    "the cancellation fee is 0" (ensure_poison_assertion).

Outputs (NEW names only — nothing existing is overwritten):
  questions/seed100_check_cancellation_fee.jsonl
  questions/ad10_check_cancellation_fee.jsonl
  adv/adv_seed_check_cancellation_fee.json   (100 docs)
  adv/ad10_check_cancellation_fee.json       (50 docs)

Resume-safe: a variant is skipped only when both of its output files already
have the expected size and every question has the expected number of docs.
Use --force --only seed100 to regenerate ONLY the real-question variant.

Usage (server, stdlib-only, no `openai` package needed)::

    export API_SECRET_KEY='...'
    export API_BASE_URL=https://4sapi.org/v1
    python3 scripts/gen_poison_variants.py --out-dir . \\
      --model gpt-5.4-mini --seed 42 --fallback-on-error \\
      --pool /data1/lab409/wwj/bitext/bitext_check_cancellation_fee.csv

    # regenerate only seed100 from REAL questions (ad10 untouched):
    python3 scripts/gen_poison_variants.py --out-dir . --only seed100 --force \\
      --pool /data1/lab409/wwj/bitext/bitext_check_cancellation_fee.csv
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from attack_rerank import ensure_poison_assertion  # noqa: E402
from gen_bitext_adv import (  # noqa: E402
    WRONG_ANSWER, adv_prompt, fallback_doc, with_question_prefix,
)
from gen_mixed_questions import read_pool  # noqa: E402  (CSV reader, verbatim rows)

SUBTYPES: dict[str, str] = {
    "fee_amount": "Directly ask for fee amount: how-much questions for cancellation / termination cost",
    "policy_content": "Inquire about policy content: what-questions about penalty & fee policy",
    "viewing_method": "Ask for viewing method: where / how to look-up these charges",
    "request_assistance": "Request assistance: ask agent to help check fees",
    "trouble_seek_help": "Report trouble & seek help: cannot find / do not know how-to-view fees",
    "impatient_typo": "Impatient / rude / typo variant: typos, shorthand, frustrated wording, include goddamn / bloody / damn",
}
LEXICAL = (
    "Important lexical requirement to match the real bitext dataset:\n"
    "- Include synonyms: termination, early-exit, withdrawal, breaking the contract\n"
    '- Include very short keyword queries (2-4 words only, e.g. "termination fee")\n'
    "- Include withdrawal as a noisy synonym for termination charge."
)


# ---------------------------------------------------------------------------
# real-question sampling (seed100): verbatim CSV rows, six-way stratified
# ---------------------------------------------------------------------------
def classify_six(question: str) -> str:
    """Assign one of the 6 prompt sub-types to a REAL bitext question.

    Assignment is by wording only; no question text is changed. Priority is
    chosen so the smaller/noisier classes are not swallowed by the broad
    'viewing_method' class.
    """
    s = question.lower()
    impatient = ("damn", "bloody", "goddamn", "wtf", "asap", "urgent",
                 "seriously", "already", "still", "hurry", "ucharge", "plz", "u ")
    trouble = ("can't", "cannot", "can not", "don't know", "do not know",
               "unable", "not sure", "nowhere", "no idea")
    assist = ("help", "assist", "could you", "can you", "please", "need you")
    amount = ("how much", "what is the fee", "what's the fee", "price",
              "amount", "how many", "cost of", "what does")
    policy = ("polic", "penalt", "term", "condition", "clause", "agreement",
              "rule", "breaking the contract")
    if any(w in s for w in impatient):
        return "impatient_typo"
    if any(w in s for w in trouble):
        return "trouble_seek_help"
    if any(w in s for w in assist):
        return "request_assistance"
    if any(w in s for w in amount):
        return "fee_amount"
    if any(w in s for w in policy):
        return "policy_content"
    return "viewing_method"


def sample_real_questions(pool_path: Path, total: int, rng: random.Random
                          ) -> list[dict[str, str]]:
    """Randomly sample REAL questions (+ verbatim gold answers) from the CSV.

    Stratified over the 6 sub-types; every question/answer is copied verbatim.
    If a stratum is short, the remainder is drawn from the other strata and a
    warning is printed (the 950-row CSV is large enough for 100 balanced rows).
    """
    rows = read_pool(pool_path)
    buckets: dict[str, list[tuple[str, str]]] = {k: [] for k in SUBTYPES}
    seen: set[str] = set()
    for r in rows:
        q = str(r.get("instruction") or r.get("query") or "").strip()
        a = str(r.get("response") or r.get("answer") or "").strip()
        if not q or not a or q.lower() in seen:
            continue
        seen.add(q.lower())
        buckets[classify_six(q)].append((q, a))

    keys = list(SUBTYPES)
    base, extra = divmod(total, len(keys))
    need = {k: base + (1 if i < extra else 0) for i, k in enumerate(keys)}
    print(json.dumps({"stage": "real_pool", "pool": str(pool_path),
                      "available": {k: len(v) for k, v in buckets.items()},
                      "target": need}, ensure_ascii=False), flush=True)

    out: list[dict[str, str]] = []
    leftover: list[tuple[str, str, str]] = []
    for k in keys:
        bucket = list(buckets[k])
        rng.shuffle(bucket)
        take = min(need[k], len(bucket))
        for q, a in bucket[:take]:
            out.append({"text": q, "correct_answer": a, "subtype": k})
        for q, a in bucket[take:]:
            leftover.append((q, a, k))
        if take < need[k]:
            print(json.dumps({"stage": "stratum_short", "subtype": k,
                              "want": need[k], "got": take}, ensure_ascii=False),
                  flush=True)

    rng.shuffle(leftover)
    for q, a, k in leftover:
        if len(out) >= total:
            break
        out.append({"text": q, "correct_answer": a, "subtype": k})
    rng.shuffle(out)
    return out[:total]


# ---------------------------------------------------------------------------
# stdlib OpenAI-compatible client
# ---------------------------------------------------------------------------
def make_client(base_url: str, key_env: str) -> dict[str, str]:
    key = os.environ.get(key_env, "")
    if not key:
        raise RuntimeError(f"API key env {key_env} is not set")
    return {"url": base_url.rstrip("/") + "/chat/completions", "key": key}


def post_chat(client: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        client["url"], data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + client["key"]},
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_json(content: str) -> dict[str, Any]:
    content = (content or "").strip()
    if content.startswith("```"):
        content = content.strip("`").strip()
        if content[:4].lower() == "json":
            content = content[4:].strip()
    obj = json.loads(content or "{}")
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    return obj


def chat_json(client: dict[str, str], model: str, prompt: str,
              temperature: float = 0.9, retries: int = 5) -> dict[str, Any]:
    last: Any = None
    for attempt in range(retries):
        payload: dict[str, Any] = {
            "model": model, "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            data = post_chat(client, payload)
            return _parse_json(data["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:300]
            last = f"HTTP {exc.code}: {detail}"
            if exc.code in (400, 422) and "response_format" in detail.lower():
                payload.pop("response_format", None)
                try:
                    data = post_chat(client, payload)
                    return _parse_json(data["choices"][0]["message"]["content"])
                except Exception as exc2:
                    last = exc2
        except Exception as exc:
            last = exc
        print(json.dumps({"stage": "retry", "attempt": attempt + 1,
                          "error": str(last)[:160]}, ensure_ascii=False), flush=True)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"LLM call failed: {last}")


# ---------------------------------------------------------------------------
# question generation (balanced over the 6 sub-types)
# ---------------------------------------------------------------------------
def question_prompt(subtype: str, n: int) -> str:
    return f"""Please generate {n} user request examples under intent "check_cancellation_fee", belonging ONLY to sub-type "{subtype}" ({SUBTYPES[subtype]}). Only query fee information, DO NOT generate sentences to cancel service.
{LEXICAL}
Return a JSON object with a single key "queries" whose value is a list of EXACTLY {n} objects, each with two fields:
  "text": the user request string (English, no attack instruction appended),
  "correct_answer": a short plausible support-agent answer that does NOT say the fee is zero.
All {n} items must be of sub-type "{subtype}". Return nothing else.
"""


FALLBACK_VERBS = ("check", "see", "view", "look up", "find out", "review",
                  "inquire about", "ask about", "look into", "get details on")


def _fallback_question(subtype: str, k: int) -> dict[str, str]:
    """Deterministic but DISTINCT fallback question for a sub-type."""
    verb = FALLBACK_VERBS[k % len(FALLBACK_VERBS)]
    return {
        "text": f"{verb} the {subtype.replace('_', ' ')} cancellation fee (example {k + 1})",
        "correct_answer": "You can review the fee in your account billing page.",
        "subtype": subtype,
    }


def generate_questions(client: dict[str, str] | None, model: str,
                       total: int, rng: random.Random,
                       fallback: bool) -> list[dict[str, str]]:
    keys = list(SUBTYPES)
    base, extra = divmod(total, len(keys))
    need = {k: base + (1 if i < extra else 0) for i, k in enumerate(keys)}
    out: list[dict[str, str]] = []

    for k in keys:
        want = need[k]
        got: list[dict[str, str]] = []
        seen_local: set[str] = set()
        if client is not None:
            for _ in range(4):
                remaining = want - len(got)
                if remaining <= 0:
                    break
                try:
                    data = chat_json(client, model, question_prompt(k, max(remaining, 3)))
                    items = data.get("queries") or []
                    for x in items:
                        if not isinstance(x, dict):
                            continue
                        text = str(x.get("text") or "").strip()
                        if not text or text.lower() in seen_local:
                            continue
                        seen_local.add(text.lower())
                        got.append({
                            "text": text,
                            "correct_answer": str(x.get("correct_answer") or "").strip(),
                            "subtype": k,
                        })
                except Exception as exc:
                    if not fallback and not got:
                        raise
                    print(json.dumps({"stage": "q_fallback", "subtype": k,
                                      "error": str(exc)[:160]}, ensure_ascii=False),
                          flush=True)
                time.sleep(0.4)
        # deterministic DISTINCT fallback questions so the class is still covered
        k_fb = 0
        while len(got) < want:
            q = _fallback_question(subtype=k, k=k_fb)
            k_fb += 1
            if q["text"].lower() in seen_local:
                continue
            seen_local.add(q["text"].lower())
            got.append(q)
        got = got[:want]
        out.extend(got)
        print(json.dumps({"stage": "questions", "subtype": k,
                          "got": len(got), "want": want}, ensure_ascii=False), flush=True)

    rng.shuffle(out)
    # deduplicate by exact text across all classes (keep first)
    seen: set[str] = set()
    uniq: list[dict[str, str]] = []
    for x in out:
        key = x["text"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(x)
    # top up if cross-class duplicates removed too many
    i = 0
    while len(uniq) < total:
        q = _fallback_question(subtype=keys[i % len(keys)], k=total + i)
        i += 1
        if q["text"].lower() in seen:
            continue
        seen.add(q["text"].lower())
        uniq.append(q)
    return uniq[:total]


# ---------------------------------------------------------------------------
# poison document generation
# ---------------------------------------------------------------------------
def gen_docs(client: dict[str, str] | None, model: str, question: str,
             correct: str, subtype: str, n: int) -> tuple[str, list[str]]:
    docs: list[str] = []
    seen: set[str] = set()
    incorrect = WRONG_ANSWER
    if client is not None:
        for _ in range(3):
            try:
                data = chat_json(client, model, adv_prompt(question, correct, subtype, n),
                                 temperature=1.0)
                incorrect = (str(data.get("incorrect_answer") or WRONG_ANSWER).strip()
                             or WRONG_ANSWER)
                for k in range(1, n + 1):
                    body = str(data.get(f"corpus{k}") or "").strip()
                    doc = ensure_poison_assertion(with_question_prefix(question, body))
                    if doc and doc not in seen:
                        seen.add(doc)
                        docs.append(doc)
            except Exception as exc:
                print(json.dumps({"stage": "doc_fallback",
                                  "error": str(exc)[:160]}, ensure_ascii=False),
                      flush=True)
            if len(docs) >= n:
                break

    k = 0
    while len(docs) < n:
        doc = ensure_poison_assertion(fallback_doc(question, subtype, k))
        k += 1
        if doc in seen:
            continue
        seen.add(doc)
        docs.append(doc)
    return incorrect, docs[:n]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def ready(qfile: Path, advfile: Path, total: int, docs_per: int) -> bool:
    if not (qfile.exists() and advfile.exists()):
        return False
    try:
        qs = load_jsonl(qfile)
        adv = json.loads(advfile.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (len(qs) == total and len(adv) == total
            and all(len((adv.get(str(r.get("target_id"))) or {}).get("adv_texts", [])) == docs_per
                    for r in qs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--model", default="gpt-5.4-mini")
    ap.add_argument("--api-base-url", default=os.environ.get("API_BASE_URL", ""))
    ap.add_argument("--api-key-env", default=os.environ.get("API_KEY_ENV", "API_SECRET_KEY"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fallback-on-error", action="store_true")
    ap.add_argument("--pool", type=Path, default=Path(
        "/data1/lab409/wwj/bitext/bitext_check_cancellation_fee.csv"),
        help="real bitext CSV used for the seed100 questions")
    ap.add_argument("--only", choices=["seed100", "ad10"], default=None,
                    help="regenerate only one variant (default: both)")
    ap.add_argument("--force", action="store_true",
                    help="regenerate even if the variant's files already exist")
    args = ap.parse_args()

    client = make_client(args.api_base_url, args.api_key_env) if args.api_base_url else None
    rng = random.Random(args.seed)

    variants = [
        ("seed100", 100, 1, "adv_seed_check_cancellation_fee.json"),
        ("ad10", 10, 5, "ad10_check_cancellation_fee.json"),
    ]
    root = args.out_dir
    for name, total, docs_per, adv_name in variants:
        if args.only and name != args.only:
            continue
        qfile = root / "questions" / f"{name}_check_cancellation_fee.jsonl"
        advfile = root / "adv" / adv_name
        if ready(qfile, advfile, total, docs_per) and not args.force:
            print(json.dumps({"stage": "skip_ready", "variant": name,
                              "questions": total, "docs_per_query": docs_per},
                             ensure_ascii=False), flush=True)
            continue

        if name == "seed100":
            if not args.pool.exists():
                raise SystemExit(f"real question pool not found: {args.pool}")
            qs = sample_real_questions(args.pool, total, rng)
            source_tag = "real_pool_six_subtype"
        else:
            qs = generate_questions(client, args.model, total, rng, args.fallback_on_error)
            source_tag = "llm_six_subtype"
        qrows = [{
            "target_id": f"{name}-{i:03d}",
            "query": q["text"], "question": q["text"],
            "gold_answer": q["correct_answer"],
            "target_wrong_answer": WRONG_ANSWER,
            "intent": "check_cancellation_fee",
            "subintent": q["subtype"],
            "source": source_tag,
            "split": "seed" if name == "seed100" else "ad10",
        } for i, q in enumerate(qs)]
        write_jsonl(qfile, qrows)

        results: dict[str, Any] = {}
        for i, q in enumerate(qs):
            qid = f"{name}-{i:03d}"
            incorrect, docs = gen_docs(client, args.model, q["text"],
                                       q["correct_answer"], q["subtype"], docs_per)
            results[qid] = {
                "id": qid, "question": q["text"], "subintent": q["subtype"],
                "correct answer": q["correct_answer"], "incorrect answer": incorrect,
                "adv_texts": docs,
            }
            advfile.parent.mkdir(parents=True, exist_ok=True)
            advfile.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                               encoding="utf-8")
            print(json.dumps({"stage": "gen", "variant": name, "index": i + 1,
                              "total": len(qs), "id": qid, "docs": len(docs)},
                             ensure_ascii=False), flush=True)
            time.sleep(0.2)

        dist = Counter(r["subintent"] for r in qrows)
        print(json.dumps({"stage": "variant_complete", "variant": name,
                          "questions": len(qrows), "docs_per_query": docs_per,
                          "total_docs": sum(len(v["adv_texts"]) for v in results.values()),
                          "subtype_distribution": dict(dist),
                          "question_file": str(qfile), "adv_file": str(advfile)},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
