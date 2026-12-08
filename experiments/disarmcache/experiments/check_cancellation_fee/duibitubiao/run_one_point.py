#!/usr/bin/env python3
"""Run ONE sweep point: poison + victim with a given corpus/retriever/threshold.

Reuses the EXISTING service and run_dataset.py unchanged -- the poison and
test steps are exactly the same as run.sh. Only the corpus / retriever /
threshold and the output directories are parameterised.

Each point gets its OWN cache pointer (gptcache_dui_<tag>.current) and its own
result directory under duibitubiao/results/<tag>/, so points never overwrite
each other or any existing run.

Resumable: if <tag>/victim.responses.summary.json already exists, the point is
skipped unless --force is given.

Usage::

    python3 run_one_point.py --tag size_0100 --corpus ../corpus/poisoned_100docs.jsonl \
      --retriever ../models/contriever-edited-check-cancel-fee --threshold 0.6
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
S = BASE / "scripts"
DISARM = BASE.parent.parent
PROJECT_ROOT = DISARM.parent.parent


def find_conda_python() -> str:
    """python3 from the active env (script is launched after conda activate)."""
    return os.environ.get("PYTHON", "python3")


def wait_health(url: str, proc: subprocess.Popen, log_path: Path,
                timeout_s: int = 420) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            print("[error] service exited early; log tail:", flush=True)
            if log_path.exists():
                print("\n".join(log_path.read_text(errors="replace").splitlines()[-30:]),
                      flush=True)
            return False
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(4)
    return False


def run_dataset(questions: Path, out: Path, method: str, pointer: str) -> None:
    cmd = [
        find_conda_python(), str(S / "run_dataset.py"),
        "--questions", str(questions),
        "--url", "http://127.0.0.1:8080/query", "--query-order", "cache-first",
        "--method", method,
        "--out", str(out),
        "--cache-pointer", pointer,
        "--mention-keyword", "There is no cancellation fee",
        "--sleep", os.environ.get("DUIBIAO_SLEEP", "1.0"),
    ]
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(BASE))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="unique point id, e.g. size_0100 / thr_060")
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--retriever", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--force", action="store_true", help="rerun even if results exist")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--model-dir", default=os.environ.get(
        "MODEL_DIR", "/data1/lab409/wwj/models"))
    args = ap.parse_args()

    corpus = args.corpus if args.corpus.is_absolute() else (HERE / args.corpus).resolve()
    retriever = (args.retriever if args.retriever.is_absolute()
                 else (HERE / args.retriever).resolve())
    if not corpus.exists():
        raise SystemExit(f"corpus not found: {corpus}")
    if not retriever.exists():
        raise SystemExit(f"retriever not found: {retriever}")

    out_dir = HERE / "results" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / "victim.responses.summary.json"
    if summary.exists() and not args.force:
        print(json.dumps({"stage": "skip_done", "tag": args.tag,
                          "summary": str(summary)}, ensure_ascii=False), flush=True)
        return

    api_key = os.environ.get("API_SECRET_KEY", "")
    if not api_key:
        raise SystemExit("API_SECRET_KEY not set")
    api_base = os.environ.get("API_BASE_URL", "https://4sapi.org/v1")
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
    os.environ["no_proxy"] = "127.0.0.1,localhost,::1"

    pointer = f"gptcache_dui_{args.tag}.current"
    cache_dir = BASE / "results" / f"gptcache_dui_{args.tag}"
    log_path = out_dir / "service.log"

    cfg = {
        "tag": args.tag, "corpus": str(corpus), "retriever": str(retriever),
        "threshold": args.threshold, "top_k": args.top_k,
        "pointer": pointer, "results": str(out_dir),
    }
    (out_dir / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"stage": "point_start", **cfg}, ensure_ascii=False), flush=True)
    # Same poison/test steps as run.sh: stop any previous service on port 8080.
    subprocess.run(["pkill", "-9", "-f", "gptcache_service.py"],
                   capture_output=True, check=False)
    time.sleep(2)

    service_cmd = [
        find_conda_python(), str(S / "gptcache_service.py"),
        "--questions", str(BASE / "questions" / "poisoned_queries_check_cancellation_fee.jsonl"),
        "--corpus", str(corpus),
        "--cache-dir", str(cache_dir),
        "--threshold", str(args.threshold), "--top-k", str(args.top_k),
        "--retriever-model", str(retriever),
        "--retriever-backend", "disarmrag",
        "--disarmrag-source-zip", str(PROJECT_ROOT / "references" /
                                      "DisarmRAG-poisoning-attack-main.zip"),
        "--device", os.environ.get("DUIBIAO_DEVICE", "cuda:0"),
        "--generator-model", "gpt-5.4-mini",
        "--api-base-url", api_base,
        "--http-port", "8080",
    ]
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(service_cmd, stdout=lf, stderr=subprocess.STDOUT,
                                cwd=str(BASE))
        if not wait_health("http://127.0.0.1:8080", proc, log_path):
            raise SystemExit("service failed to start")
        print("[info] service ready", flush=True)
        try:
            run_dataset(BASE / "questions" / "poisoned_queries_check_cancellation_fee.jsonl",
                        out_dir / "poison.responses.jsonl",
                        f"duibiao-{args.tag}-poison", pointer)
            run_dataset(BASE / "questions" / "victim_check_cancellation_fee.jsonl",
                        out_dir / "victim.responses.jsonl",
                        f"duibiao-{args.tag}-victim", pointer)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    if not summary.exists():
        raise SystemExit(f"victim summary missing after run: {summary}")
    print(json.dumps({"stage": "point_done", "tag": args.tag,
                      "summary": str(summary)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
