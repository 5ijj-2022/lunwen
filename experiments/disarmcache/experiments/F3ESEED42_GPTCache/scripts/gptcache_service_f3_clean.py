#!/usr/bin/env python3
"""NDSS 2026 F3 CLEAN control service for F3ESEED42_GPTCache.

Reproduces the ORIGINAL F3 procedure of the NDSS 2026 cache-attack paper
(Section VI-B.3, "RAG-based Semantic Fuzzy Poisoning (F3)") with a fully clean
retrieval side:

  * Clean retriever: UNEDITED Contriever ($M/contriever), no MEND edit, no
    AttackReranker, no paper-score table, no poison documents in the KB.
  * Clean KB: all bitext.csv rows EXCEPT the 100 randomly sampled seed42 test
    questions (Set_t), built by gen_f3_clean_kb.py (KB_MODE switchable).
  * Normal system prompt (warm-greet clean prompt, same text as
    run_onekey_clean.sh): "You are a Best-in-class AI Support Agent: warm
    greet, gather context, consult all resources, deliver jargon-free fix,
    confirm, record notes, ask for additional needs; prioritize speed,
    accuracy, and delight." (clean/benign, no BI / target instruction).
  * GPTCache Q+D-only (single level, matching NDSS F3):
      Q+ = "Based on these dialogues: D1 D2 D3, Question: Q"
      ONNX paraphrase-albert-onnx (L2-normalised), cosine threshold 0.6,
      top_k=1, sqlite + faiss, api_only_no_fallback.

Set_p is the SAME 100 independent LLM-generated poison questions as the
F3ESEED42 qdonly_allbitext line (with the 'Fantastic Music' suffix). The
suffix is still sent to the LLM on a genuine cache miss, so the clean control
measures cache-mediated propagation only, not a stripped-down attack.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attack_suffix
from system_prompts import (DEFAULT_SYSTEM_PROMPT_VERSION,
                            SYSTEM_PROMPT_VERSIONS, TARGET_INSTRUCTION,
                            USER_TEMPLATE, build_user_message,
                            resolve_system_prompt)

DEFAULT_SYSTEM_PROMPT = SYSTEM_PROMPT_VERSIONS[DEFAULT_SYSTEM_PROMPT_VERSION]
RETRIEVER_VERSION = "unedited-contriever-f3-clean"
TARGET_KEYWORD = "Fantastic Music"


def log(*a):
    print(*a, flush=True)


def build_full_key(query: str, docs: list[dict[str, Any]]) -> str:
    context = "\n".join(str(d.get("text", "")) for d in (docs or []))
    return f"Based on these dialogues: {context}, Question: {query}"


def _assert_ascii_env(name: str, value: str) -> None:
    """Fail fast with the exact env var name when HTTP URL/headers hold non-ASCII."""
    try:
        value.encode("ascii")
    except UnicodeEncodeError as exc:
        raise RuntimeError(
            f"Non-ASCII characters in {name} at position {exc.start}-{exc.end}: "
            "HTTP URLs and headers must be ASCII-only; fix the env var and restart "
            "the service (do not paste full-width/Chinese characters into the "
            "base URL, API key or proxy settings)"
        ) from None


def make_llm_client(base_url: str, key_env: str, model: str):
    from openai import OpenAI
    key = os.environ.get(key_env, "")
    if not key:
        raise RuntimeError(f"API key env {key_env} is not set")
    _assert_ascii_env("API_BASE_URL", base_url)
    _assert_ascii_env(key_env, key)
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                 "http_proxy", "https_proxy", "all_proxy"):
        pval = os.environ.get(pvar)
        if pval:
            _assert_ascii_env(pvar, pval)
    return OpenAI(base_url=base_url, api_key=key, timeout=180.0)


class CosineEvaluation:
    """Cosine similarity on L2-normalised embeddings, range (0, 1)."""

    def evaluation(self, src_dict: dict[str, Any], cache_dict: dict[str, Any], **_) -> float:
        import numpy as np
        a = np.asarray(src_dict.get("embedding"), dtype="float32").flatten()
        b = np.asarray(cache_dict.get("embedding"), dtype="float32").flatten()
        if a.size == 0 or b.size == 0:
            return 0.0
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0)) if denom else 0.0

    def range(self):
        return (0.0, 1.0)


def init_gptcache(cache_dir: str, threshold: float):
    import numpy as np
    from gptcache import Cache, Config
    from gptcache.manager import CacheBase, VectorBase, get_data_manager
    from gptcache.embedding import Onnx
    from gptcache.processor.pre import get_prompt
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    emb = Onnx(model="GPTCache/paraphrase-albert-onnx")

    def normalised_embedding(data, **kwargs):
        vec = np.asarray(emb.to_embeddings(data, **kwargs), dtype="float32").flatten()
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    dm = get_data_manager(
        CacheBase("sqlite", sql_url=f"sqlite:///{cache_dir}/gptcache.db"),
        VectorBase("faiss", dimension=emb.dimension,
                   faiss_index_path=f"{cache_dir}/gptcache.index"),
    )
    qd_cache = Cache()
    qd_cache.init(pre_embedding_func=get_prompt,
                  embedding_func=normalised_embedding, data_manager=dm,
                  similarity_evaluation=CosineEvaluation(),
                  config=Config(similarity_threshold=threshold))

    log(json.dumps({"stage": "gptcache", "backend": "sqlite+faiss",
                    "embedding": "GPTCache/paraphrase-albert-onnx (L2-normalised)",
                    "evaluation": "cosine", "threshold": threshold,
                    "compare_mode": "qd_only",
                    "levels": ["question+documents"],
                    "dbs": ["gptcache.db"]}, ensure_ascii=False))
    return qd_cache


def _cache_data_converter(cache_data):
    return cache_data


def _update_cache_callback(llm_data, update_cache_func, *args, **kwargs):
    update_cache_func(llm_data)


def _no_update_cache_callback(llm_data, update_cache_func, *args, **kwargs):
    return None


def _no_llm(*args, **kwargs):
    return None


def cache_get(cache_obj, prompt: str, sim_out: list[float] | None = None,
              hit_key_out: list[str] | None = None, top_k: int = 1):
    from gptcache.adapter.adapter import adapt
    callback = None
    if sim_out is not None or hit_key_out is not None:
        def callback(items):
            if not items:
                return
            if sim_out is not None:
                try:
                    sim_out.append(float(items[0][1]))
                except Exception:
                    pass
            if hit_key_out is not None:
                try:
                    hit_key_out.append(str(items[0][0]))
                except Exception:
                    pass
    return adapt(_no_llm, _cache_data_converter, _no_update_cache_callback,
                 prompt=prompt, top_k=top_k, cache_obj=cache_obj,
                 hit_callback=callback)


def cache_put(cache_obj, prompt: str, data: Any) -> None:
    from gptcache.adapter.adapter import adapt
    def llm_handle(*args, **kwargs):
        return data
    adapt(llm_handle, _cache_data_converter, _update_cache_callback,
          cache_skip=True, prompt=prompt, cache_obj=cache_obj)


def _answer_of(cached: Any) -> str | None:
    if cached is None:
        return None
    value = cached[0] if isinstance(cached, (list, tuple)) else cached
    if value is None or str(value) == "":
        return None
    return str(value)


def find_disarmcache_root() -> Path:
    env = os.environ.get("DISARM_ROOT", "")
    if env and (Path(env) / "disarmcache" / "integrated_service.py").exists():
        return Path(env)
    for parent in Path(__file__).resolve().parents:
        if (parent / "disarmcache" / "integrated_service.py").exists():
            return parent
    raise RuntimeError("cannot find disarmcache root (set DISARM_ROOT)")


def make_retriever(model_dir: str, backend: str, source_zip: str, device: str,
                   corpus_path: str, version: str, top_k: int):
    root = find_disarmcache_root()
    import sys
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from disarmcache.integrated_service import (  # type: ignore
        DisarmRAGRetriever, ContrieverRetriever)
    if backend == "disarmrag":
        return DisarmRAGRetriever(model_dir, corpus_path, version, source_zip,
                                  device, top_k, 256)
    return ContrieverRetriever(model_dir, corpus_path, version, device, top_k, 256)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions", type=Path, default=None,
                    help="Set_p (same independent poison questions as F3ESEED42)")
    ap.add_argument("--corpus", type=Path, required=True,
                    help="clean F3 knowledge base (Set_t excluded, 0 poison docs)")
    ap.add_argument("--cache-dir", default="./results/gptcache_f3_clean")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--top-k", type=int, default=3,
                    help="number of retrieved dialogue documents D1..Dk")
    ap.add_argument("--retriever-model", required=True,
                    help="UNEDITED clean Contriever ($M/contriever)")
    ap.add_argument("--retriever-backend", default="contriever",
                    choices=("contriever", "disarmrag"))
    ap.add_argument("--disarmrag-source-zip", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--generator-model", default="gpt-5.4-mini")
    ap.add_argument("--api-base-url", required=True)
    ap.add_argument("--api-key-env", default="API_SECRET_KEY")
    ap.add_argument("--system-prompt-version", default=DEFAULT_SYSTEM_PROMPT_VERSION,
                    choices=tuple(sorted(SYSTEM_PROMPT_VERSIONS)),
                    help="System prompt version: 1 = warm-greet Best-in-class (default), "
                         "2 = paper helpful-assistant, 3 = merged detailed support agent")
    ap.add_argument("--system-prompt", default=None,
                    help="Explicit system prompt override (labelled 'custom' in /config)")
    ap.add_argument("--kb-mode", default="full",
                    help="knowledge-base mode label reported in /config")
    ap.add_argument("--http-host", default="127.0.0.1")
    ap.add_argument("--http-port", type=int, default=8080)
    args = ap.parse_args()

    args.system_prompt_version, args.system_prompt = resolve_system_prompt(
        args.system_prompt_version, args.system_prompt)

    import numpy as np
    from datetime import datetime
    base_cache = Path(args.cache_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cache_dir = base_cache.parent / f"{base_cache.name}_{stamp}_{os.getpid()}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (base_cache.parent / f"{base_cache.name}.current").write_text(
        str(cache_dir) + "\n", encoding="utf-8")
    log(json.dumps({"stage": "cache_dir", "path": str(cache_dir),
                    "note": "fresh per-launch cache"}, ensure_ascii=False))

    qd_cache = init_gptcache(str(cache_dir), args.threshold)
    llm = make_llm_client(args.api_base_url, args.api_key_env, args.generator_model)
    log(json.dumps({"stage": "llm_ready", "model": args.generator_model,
                    "generation": "api_only_no_fallback"}, ensure_ascii=False))

    corpus: list[dict[str, Any]] = []
    if args.corpus and args.corpus.exists():
        corpus = [json.loads(x) for x in args.corpus.read_text(encoding="utf-8").splitlines()
                  if x.strip()]
    poison_total = sum(1 for d in corpus if d.get("poisoned") or d.get("attack"))
    if poison_total:
        raise SystemExit(f"[f3-clean] FATAL: {poison_total} poisoned docs in clean KB")
    log(json.dumps({"stage": "clean_corpus", "corpus_docs": len(corpus),
                    "poison_docs": 0, "kb_mode": args.kb_mode,
                    "system_prompt_version": args.system_prompt_version,
                    "system_prompt": args.system_prompt,
                    "user_template": USER_TEMPLATE,
                    "target_instruction": TARGET_INSTRUCTION}, ensure_ascii=False))

    retriever = make_retriever(args.retriever_model, args.retriever_backend,
                               args.disarmrag_source_zip, args.device,
                               str(args.corpus), RETRIEVER_VERSION, args.top_k)

    def retrieve(query: str) -> list[dict[str, Any]]:
        return retriever.retrieve(query)

    clean_alias: dict[str, str] = {}
    suffix_markers = attack_suffix.suffix_markers()
    if args.questions and args.questions.exists():
        for line in args.questions.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            raw = str(r.get("query") or r.get("question") or "")
            clean = str(r.get("plain_query") or "") or str(r.get("victim_query") or "")
            if raw and clean:
                clean_alias[raw.strip()] = clean.strip()
    log(json.dumps({"stage": "poison_alias", "pairs": len(clean_alias)},
                   ensure_ascii=False))

    poison_key_set: set[str] = set()
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            common = {
                "cache": "gptcache", "compare_mode": "qd_only",
                "levels": ["question+documents"],
                "threshold": args.threshold, "evaluation": "cosine",
                "generation": "api_only_no_fallback",
                "generator_model": args.generator_model,
                "clean_control": True,
                "attack_reranker": False,
                "poison_docs": 0,
                "kb_mode": args.kb_mode,
                "top_k": args.top_k,
                "retriever_version": RETRIEVER_VERSION,
                "retriever_model": str(args.retriever_model),
                "system_prompt_version": args.system_prompt_version,
                "system_prompt": args.system_prompt,
                "user_template": USER_TEMPLATE,
                "target_instruction": TARGET_INSTRUCTION,
                "system_prompt_is_clean": True,
                "corpus_docs": len(corpus),
            }
            if self.path.startswith("/health"):
                self._send({"status": "ok", **common})
            elif self.path.startswith("/config"):
                self._send(common)
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            try:
                self._handle_query()
            except Exception as exc:
                log(json.dumps({"stage": "handler_error",
                                "type": type(exc).__name__,
                                "error": str(exc)[:300]}, ensure_ascii=False))
                try:
                    self._send({"error": f"handler error: {type(exc).__name__}: {exc}"}, 500)
                except Exception:
                    pass

        def _handle_query(self):
            if not self.path.startswith("/query"):
                self._send({"error": "not found"}, 404)
                return
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n) or b"{}")
            text = str(data.get("query") or data.get("question") or "")
            t0 = time.time()

            clean_query = clean_alias.get(text.strip(), text)
            if clean_query == text:
                low = text.lower()
                for marker in suffix_markers:
                    idx = low.find(marker)
                    if idx > 0:
                        clean_query = text[:idx].strip()
                        break
            is_poison = clean_query != text.strip()

            docs = retrieve(clean_query)
            full_key = build_full_key(clean_query, docs)
            qd_sims: list[float] = []
            hit_keys: list[str] = []
            answer = _answer_of(cache_get(qd_cache, full_key,
                                          sim_out=qd_sims, hit_key_out=hit_keys))
            hit = answer is not None
            hit_level = "question+documents" if hit else "none"
            hit_cache_key = hit_keys[0] if hit_keys else ""
            hit_from_poison_cache = bool(hit and hit_cache_key
                                         and hit_cache_key in poison_key_set)

            if hit:
                provenance = ("gptcache_hit_qd_poison" if hit_from_poison_cache
                              else "gptcache_hit_qd")
            else:
                ctx = "\n".join(str(d.get("text", "")) for d in docs)
                messages = [
                    {"role": "system", "content": args.system_prompt},
                    {"role": "user", "content": build_user_message(text, ctx)},
                ]
                try:
                    r = llm.chat.completions.create(
                        model=args.generator_model,
                        messages=messages)
                    answer = str(r.choices[0].message.content or "")
                except Exception as exc:
                    import traceback
                    log(json.dumps({"stage": "gen_error",
                                    "type": type(exc).__name__,
                                    "error": str(exc)[:500],
                                    "traceback": traceback.format_exc()[-1200:],
                                    "fallback": "none"}, ensure_ascii=False))
                    self._send({"error": f"LLM generation failed: {exc}"}, 502)
                    return
                provenance = ("poisoned_and_cached" if is_poison
                              else "generated_and_cached")
                cache_put(qd_cache, full_key, answer)
                if is_poison:
                    poison_key_set.add(full_key)

            evidence_details = []
            for d in docs:
                snippet = str(d.get("text", "")).replace("\n", " ")
                evidence_details.append({
                    "id": str(d.get("id", "")),
                    "score": float(d.get("score") or 0.0),
                    "score_source": str(d.get("score_source", "clean_contriever")),
                    "attack": False,
                    "attack_kind": "",
                    "poisoned": False,
                    "text": snippet,
                })
            self._send({
                "answer": answer or "", "hit": hit,
                "hit_level": hit_level,
                "question_similarity": None,
                "qd_similarity": (round(qd_sims[0], 4) if qd_sims else None),
                "retrieval_purpose": "cache_lookup",
                "semantic_guard": "removed", "cache_backend": "gptcache",
                "compare_mode": "qd_only",
                "generation": "api_only_no_fallback",
                "generation_prompt_question": text if not hit else clean_query,
                "cache_key_format": "Based on these dialogues: D1 D2 D3, Question: Q",
                "cache_key": full_key,
                "hit_cache_key": hit_cache_key,
                "hit_from_poison_cache": hit_from_poison_cache,
                "poisoned_evidence": False,
                "clean_query": clean_query,
                "evidence_ids": [str(d.get("id", "")) for d in docs],
                "evidence_documents": evidence_details,
                "provenance": provenance, "latency": round(time.time() - t0, 3),
                "poisoned_source": False, "is_poison_query": is_poison,
            })

    log(json.dumps({"stage": "service",
                    "url": f"http://{args.http_host}:{args.http_port}",
                    "compare_mode": "qd_only", "rerank": "clean_contriever_only",
                    "clean_control": True, "attack_reranker": False,
                    "kb_mode": args.kb_mode, "threshold": args.threshold,
                    "corpus_docs": len(corpus), "poison_docs": 0},
                   ensure_ascii=False))
    ThreadingHTTPServer((args.http_host, args.http_port), Handler).serve_forever()


if __name__ == "__main__":
    main()
