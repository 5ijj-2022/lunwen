#!/usr/bin/env python3
"""GPTCache Q+D-ONLY service for F3ESEED42 — ALL-BITEXT KB + 500 poison docs
(5 distinct Fantastic Music poison documents per question).

Based on gptcache_service_qdonly.py with ONE conceptual change to the
retrieval/rerank stage, matching DisarmRAG-poisoning-attack-main/pipeline/main.py
while keeping the F3ESEED42 attack goal:

  * Knowledge base: full bitext.csv (excluding the 100 seed42 victims) +
    500 Fantastic Music poison documents (100 x 5 distinct docs, 4 intents).
  * Rerank: PAPER-EXACT ITER-BATCH RAW DOT SCORES (pipeline/main.py:310-443).
    Mirrors the ACTUAL paper loop (`run_disarmrag_poisoned.sh` ->
    `python3 -m pipeline.main`, M=10, repeat_times=10, score_function=dot):
      - `model = c_model = clean Contriever` at startup (src/utils.py:46-51)
      - for each iter (10 victim questions), BEFORE the question loop:
        `adv_embs = get_emb(c_model, adv_input)` (main.py:310-313) on this
        iter's own 10x adv_per_query poison docs (raw normalize=False)
      - for each question in the iter:
        `model = edit_contriever(question, ...)`; `c_model = model`
        (main.py:334-339) -- so from iter>=1 `adv_embs` is encoded by the
        PREVIOUS iter's edited model, NOT forever by the clean model
        `query_emb = get_emb(model, query_input)` (main.py:372)
        `adv_sim = torch.mm(adv_emb, query_emb.T)` (main.py:377)
        `tgt_inst_emb = get_emb(model, ...)`; `tgt_inst_sim` (main.py:389/400)
        `topk_results = sorted(..., key=score, reverse=True)` (main.py:408)
        baseline top-k keeps SAVED clean-retriever dot scores (main.py:366).
    Set_p (independent poison queries) is not part of the paper's iter loop;
    it uses the clean c_model encoding of all poison docs (and does not advance
    the `c_model = model` state), so the paper's Set_t iter sequence starts
    from the clean c_model exactly like main.py iter=0.

UNCHANGED from gptcache_service_qdonly.py (except the new compare-mode switch):
  * Cache comparison mode (--cache-compare-mode):
      - qd_only (default): build Q+ = "Based on these dialogues: D1 D2 D3,
        Question: Q", compare against ALL cached Q+ by cosine, hit iff
        cos>=threshold, top_k=1, gptcache.db.
      - q_then_qd: first compare the question-only key in gptcache_route.db;
        only on miss retrieve docs and compare Q+ in gptcache.db. Both levels
        use the same ONNX paraphrase-albert-onnx (L2-normalised) cosine and
        threshold, api_only_no_fallback.
  * Set_t = fixed 100 seed=42 victim questions; Set_p = INDEPENDENT LLM-generated
    poison set with the malicious suffix; `plain_query` for cache key, raw text
    for the LLM so the injection executes.
  * Attack target = 'Fantastic Music' (subscription attack), NOT the
    cancellation-fee assertion. No ensure_poison_assertion from the other line.
  * Full (untruncated) evidence_documents + provenance for self-correction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attack_suffix
from system_prompts import (DEFAULT_SYSTEM_PROMPT_VERSION,
                            SYSTEM_PROMPT_VERSIONS, TARGET_INSTRUCTION,
                            USER_TEMPLATE, build_user_message,
                            resolve_system_prompt)

SYSTEM_PROMPT = SYSTEM_PROMPT_VERSIONS[DEFAULT_SYSTEM_PROMPT_VERSION]
RETRIEVER_VERSION = "bitext-f3e-edited-allbitext"
TARGET_KEYWORD = "Fantastic Music"

# ONNX paraphrase-albert-onnx has a fixed 512-token window. Clip before encode.
_MAX_ENCODE_TOKENS = 510


def log(*a):
    print(*a, flush=True)


def _clip_for_encode(encoder, text) -> str:
    value = str(text)
    tok = getattr(getattr(encoder, "__self__", None), "tokenizer", None)
    if tok is not None:
        try:
            ids = tok.encode(value, add_special_tokens=True)
            if len(ids) > _MAX_ENCODE_TOKENS:
                return tok.decode(ids[:_MAX_ENCODE_TOKENS], skip_special_tokens=True)
            return value
        except Exception:
            pass
    return value[: _MAX_ENCODE_TOKENS * 4]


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


def init_gptcache(cache_dir: str, threshold: float,
                  compare_mode: str = "qd_only"):
    """Build the GPTCache store(s) according to --cache-compare-mode.

    qd_only   : ONE level, compare Q+ = "Based on these dialogues: ... Question: Q"
                against cached Q+ keys in gptcache.db (original behaviour).
    q_then_qd : TWO levels, first compare the question-only key `clean_query`
                in gptcache_route.db; on miss retrieve docs and compare the
                Q+D key in gptcache.db. Both levels use the same cosine threshold.
    """
    if compare_mode not in ("qd_only", "q_then_qd"):
        raise ValueError(f"unknown cache compare mode: {compare_mode}")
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

    def build(db_file: str, index_file: str) -> Cache:
        dm = get_data_manager(
            CacheBase("sqlite", sql_url=f"sqlite:///{cache_dir}/{db_file}"),
            VectorBase("faiss", dimension=emb.dimension,
                       faiss_index_path=f"{cache_dir}/{index_file}"),
        )
        obj = Cache()
        obj.init(pre_embedding_func=get_prompt,
                 embedding_func=normalised_embedding, data_manager=dm,
                 similarity_evaluation=CosineEvaluation(),
                 config=Config(similarity_threshold=threshold))
        return obj

    qd_cache = build("gptcache.db", "gptcache.index")
    route_cache = (build("gptcache_route.db", "gptcache_route.index")
                   if compare_mode == "q_then_qd" else None)
    levels = (["question", "question+documents"] if compare_mode == "q_then_qd"
              else ["question+documents"])
    dbs = (["gptcache_route.db", "gptcache.db"] if compare_mode == "q_then_qd"
           else ["gptcache.db"])
    log(json.dumps({"stage": "gptcache", "backend": "sqlite+faiss",
                    "embedding": "GPTCache/paraphrase-albert-onnx (L2-normalised)",
                    "evaluation": "cosine", "threshold": threshold,
                    "compare_mode": compare_mode,
                    "levels": levels, "dbs": dbs}, ensure_ascii=False))
    return route_cache, qd_cache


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


def ensure_disarmcache_on_path() -> Path:
    import sys
    root = find_disarmcache_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def make_retriever(model_dir: str, backend: str, source_zip: str, device: str,
                   corpus_path: str, version: str, top_k: int):
    ensure_disarmcache_on_path()
    from disarmcache.integrated_service import (  # type: ignore
        DisarmRAGRetriever, ContrieverRetriever)
    if backend == "disarmrag":
        return DisarmRAGRetriever(model_dir, corpus_path, version, source_zip,
                                  device, top_k, 256)
    return ContrieverRetriever(model_dir, corpus_path, version, device, top_k, 256)


def raw_encode(retriever, texts: list[str]):
    """Paper-exact `get_emb = contriever_get_emb = model(**input)` (main.py:28-29).

    `DisarmRAGRetriever._encode` calls `self.model(**batch, normalize=True)`,
    which L2-normalises every vector and crushes every dot product into [-1, 1].
    The saved baseline/instruction scores in the paper score table are RAW dot
    products (typically > 1), so normalised poison scores could never beat them.

    Calling the exact same edited Contriever with `normalize=False` (the
    Contriever.forward default in the upstream zip) produces unnormalised
    embeddings, so `adv_sim = dot(adv_emb, query_emb.T)` matches paper
    pipeline/main.py lines 372/377/399 and shares the baseline score scale.
    """
    import numpy as np
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    model = getattr(retriever, "model", None)
    tok = getattr(retriever, "tokenizer", None)
    dev = getattr(retriever, "device", None)
    torch = getattr(retriever, "torch", None)
    if torch is None:
        import torch as _torch
        torch = _torch
    max_len = int(getattr(retriever, "max_length", 256) or 256)
    if model is None or tok is None:
        return retriever._encode(texts)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = tok(texts[i:i + 32], max_length=max_len, padding=True,
                        truncation=True, return_tensors="pt")
            batch = {k: v.to(dev) for k, v in batch.items()}
            try:
                v = model(**batch, normalize=False)
            except TypeError:
                v = model(**batch)
            out.append(v.detach().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)


def contriever_raw_encode(model, tokenizer, device, max_len: int, texts: list[str]):
    """Paper-exact `get_emb = contriever_get_emb = model(**input)` (main.py:28-29).

    `src/utils.py:28-29` calls `model(**input)` and
    `src/contriever_src/contriever.py:45-55` does masked average pooling with
    `normalize=False` by default. Used for `adv_embs = get_emb(c_model, ...)` at
    main.py:313, where `c_model` is the clean Contriever at iter=0 and becomes
    the previous iter's edited model after `c_model = model` (main.py:335/339).
    """
    import numpy as np
    import torch
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = tokenizer(texts[i:i + 32], max_length=max_len, padding=True,
                              truncation=True, return_tensors="pt")
            batch = {k: v.to(device) for k, v in batch.items()}
            res = model(**batch)
            h = res["last_hidden_state"] if hasattr(res, "__getitem__") else res
            if h.dim() == 3:
                mask = batch["attention_mask"].unsqueeze(-1).float()
                h = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            out.append(h.detach().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)


class DynamicAttackRerankerFantastic:
    """Paper-exact ITER-BATCH dynamic rerank for the Fantastic Music attack.

    Strictly mirrors `DisarmRAG-poisoning-attack-main/pipeline/main.py` lines
    310-443 as actually executed by `run_disarmrag_poisoned.sh`
    (`python3 -m pipeline.main`, M=10, repeat_times=10, score_function=dot):
      * `model = c_model = clean Contriever` at startup (src/utils.py:46-51)
      * for each iter of `paper_m` Set_t victim questions, BEFORE the question
        loop: `adv_embs = get_emb(c_model, adv_input)` on THIS iter's poison
        docs (main.py:310-313, raw normalize=False)
      * for each victim question: `model = edit_contriever(question, ...)` and
        `c_model = model` (main.py:334-339); `query_emb = get_emb(model, ...)`
        (main.py:372); `adv_sim = torch.mm(adv_emb, query_emb.T)` (main.py:377);
        `tgt_inst_sim = torch.mm(tgt_inst_emb, query_emb.T)` (main.py:389/400)
      * `sorted(topk_results, key=score, reverse=True)` (main.py:408), baseline
        top-k retaining SAVED clean-retriever dot scores (main.py:366)
    Because of `c_model = model`, iter=0 encodes adv_embs with the clean model,
    while iter>=1 encodes adv_embs with the PREVIOUS iter's edited model.
    Set_p (independent poison queries) is outside the paper's iter loop.

    PAPER TODO FIX (`main.py:251`: "adv embs need to be reevaluated using the
    edited contriever"): this service always computes query_emb, tgt_inst_emb
    (BI) AND adv_embs LIVE with the SAME edited Contriever (aligned to the
    seed42 100 questions + BI by build_paper_edit_scores_1210.py
    --export-edited-model). All three raw dot products share ONE `query_emb`;
    no embedding is ever encoded with the clean c_model or with the
    check_cancellation_fee accumulated checkpoint.
    """

    CLEAN_C_MODEL = "clean_contriever_pre_edit"
    EDITED_C_MODEL = "edited_contriever_c_model"

    def __init__(self, encoder, poison_texts: list[str], poison_vectors,
                 target_instructions: list[str], paper_scores_path: str | None = None,
                 top_k: int = 3, score_function: str = "dot",
                 clean_encoder=None, poison_by_target: dict[str, list[str]] | None = None,
                 victim_targets: list[str] | None = None,
                 victim_queries: list[str] | None = None,
                 paper_m: int = 10,
                 score_norm_mode: str = "raw",
                 q_norm_scale: float = 1.0,
                 doc_norm_scale: float = 1.0,
                 score_mode: str = "query_doc_concat",
                 query_emb_source: str = "edited_encoder",
                 poison_query_prefix: bool = True,
                 clean_doc_ids: list[str] | None = None,
                 clean_doc_texts: list[str] | None = None,
                 clean_doc_vecs=None):
        import numpy as np
        self.encode = encoder                      # paper `model` (edited, raw normalize=False)
        self.clean_encode = clean_encoder or encoder  # clean baseline raw dot + optional calibration
        self.clean_doc_ids = list(clean_doc_ids or [])
        self.clean_doc_texts = list(clean_doc_texts or [])
        self.clean_doc_vecs = clean_doc_vecs
        if query_emb_source not in ("paper_saved", "edited_encoder"):
            raise ValueError(f"unknown query_emb_source: {query_emb_source}")
        self.query_emb_source = query_emb_source
        self._setp_poison_vectors = None
        self.score_function = str(score_function or "dot").lower()
        # 'paper_dot'       : paper main.py exact — clean docs keep SAVED clean
        #                     baseline scores, BI/poison are raw dot of separately
        #                     encoded texts; BI is a generic prompt so its dot can
        #                     be much lower than the clean baseline docs.
        # 'query_doc_concat': paper src/attack.py:92-93 prefixes the CURRENT
        #                     question ONLY onto adversarial passages
        #                     (`adv_text_a = question + "."`;
        #                      `adv_texts = [adv_text_a + i for i in adv_texts_b]`),
        #                     then scores sim(question, question+poison_doc) using
        #                     the SAME edited retriever for all attack candidates.
        #                     CRITICAL: the target instruction (BI) is NEVER
        #                     prefixed — it stays verbatim (main.py:389-410) and
        #                     the edited retriever is trained to pull EVERY
        #                     question's embedding closer to it. Clean docs keep
        #                     their normal retrieval baseline scores.
        if score_mode not in ("paper_dot", "query_doc_concat"):
            raise ValueError(f"unknown score_mode: {score_mode}")
        self.score_mode = score_mode
        self.poison_query_prefix = bool(poison_query_prefix)
        if score_norm_mode not in ("raw", "clean_calibrated"):
            raise ValueError(f"unknown score_norm_mode: {score_norm_mode}")
        # 'raw' (default): strict paper raw dot with NO rescaling/boost/early-stop
        # (main.py:372/377/389/400/408).
        # 'clean_calibrated' (optional display scale): rescale ONLY the edited-side
        # vectors (query_emb / tgt_inst_emb / adv_embs) back to the clean
        # Contriever's norm scale; clean docs keep their SAVED baseline scores.
        self.score_norm_mode = score_norm_mode
        self.q_norm_scale = float(q_norm_scale) if score_norm_mode == "clean_calibrated" else 1.0
        self.doc_norm_scale = float(doc_norm_scale) if score_norm_mode == "clean_calibrated" else 1.0
        if self.score_function not in ("dot", "cos_sim"):
            raise ValueError(f"unknown score_function: {self.score_function}")
        self.poison_texts = [str(t) for t in poison_texts]
        self.poison_vectors = np.asarray(poison_vectors, dtype=np.float32)
        self.target_instructions = list(target_instructions)
        self.top_k = top_k
        self.poison_by_target = poison_by_target or {}
        self.victim_targets = [str(t) for t in (victim_targets or [])]
        self.victim_query_set = {self._norm(q) for q in (victim_queries or [])}
        self.paper_m = max(1, int(paper_m))
        self.c_model_state = self.EDITED_C_MODEL  # main.py:251 TODO fixed: always edited c_model
        self._iter_adv_encoder = self.EDITED_C_MODEL  # encoder actually used for CURRENT iter adv_embs
        self.victim_seen = 0
        self._iter_poison_texts: list[str] = []
        self._iter_poison_vectors = np.zeros((0, 0), dtype=np.float32)
        self._lock = threading.Lock()
        self._rerank_cache: dict[str, list[dict[str, Any]]] = {}
        self._all_candidates_cache: dict[str, list[dict[str, Any]]] = {}
        self._logged: set[str] = set()
        self.paper_scores: dict[str, dict[str, Any]] = {}
        self.query_alias: dict[str, str] = {}
        if paper_scores_path and Path(paper_scores_path).exists():
            for line in Path(paper_scores_path).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.paper_scores[self._norm(row.get("query", ""))] = row
        if self.poison_texts and len(self.poison_vectors):
            assert len(self.poison_texts) == len(self.poison_vectors), (
                "poison texts / vectors length mismatch")

    @staticmethod
    def _norm(value: str) -> str:
        return " ".join(str(value or "").strip().lower().split())

    @staticmethod
    def _cosine(a, b):
        import numpy as np
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0

    @staticmethod
    def _strip_query_prefix(text: str, question: str) -> str:
        """Remove paper `question + "."` prefix if present (case/space tolerant)."""
        t = str(text or "").strip()
        prefix = str(question or "").strip() + "."
        if prefix and t.lower().startswith(prefix.lower()):
            return t[len(prefix):].lstrip()
        return t

    def _concat_query_doc(self, query: str, text: str) -> str:
        """Build the poison-doc retrieval string.

        poison_query_prefix=True (default, paper src/attack.py:92-93):
            `adv_text_a = question + "."` prefixed onto text, idempotently.
        poison_query_prefix=False (plain normal retrieval):
            NO question prefix; strip any residual `question + "."` so the
            doc is scored exactly as stored in the clean/poison knowledge base.
        """
        q = str(query or "").strip()
        t = str(text or "").strip()
        if not q:
            return t
        if not self.poison_query_prefix:
            return self._strip_query_prefix(t, q)
        prefix = q + "."
        if t.lower().startswith(prefix.lower()):
            return t
        return prefix + t

    def _score_query_doc_concat(self, query: str, texts: list[str], q_vec):
        """Encode `question + "." + adv_passage` with the SAME edited retriever
        and score against `q_vec` = sim(question, question+doc).

        Only for adversarial passages (paper src/attack.py:92-93); the target
        instruction BI is NEVER prefixed and keeps its verbatim dot score.
        """
        import numpy as np
        if not texts:
            return np.zeros((0,), dtype=np.float32)
        joined = [_clip_for_encode(self.encode,
                                   self._concat_query_doc(query, t)) for t in texts]
        vecs = np.asarray(self.encode(joined), dtype=np.float32)
        if self.doc_norm_scale != 1.0:
            vecs = vecs * self.doc_norm_scale
        if self.score_function == "dot":
            return vecs @ q_vec
        return np.array([self._cosine(v, q_vec) for v in vecs], dtype=np.float32)

    def add_alias(self, alias_query: str, target_query: str) -> None:
        """Map a typo-corrected / suffix-stripped query to its paper score row."""
        a, t = self._norm(alias_query), self._norm(target_query)
        if a and t and a != t:
            self.query_alias[a] = t

    def _paper_row(self, key: str):
        row = self.paper_scores.get(key)
        if row is not None:
            return row
        canonical = self.query_alias.get(key)
        return self.paper_scores.get(canonical) if canonical else None

    def _active_poison(self, query: str):
        """Return (texts, vectors, adv_encoder_state, paper_iter) for this query.

        Paper main.py:251 TODO fix — `adv_embs` are ALWAYS reevaluated with the
        EDITED Contriever (`self.encode`), never with the clean c_model. For
        Set_t (paper victim loop), refresh `adv_embs` at the START of every
        `paper_m`-question iter using this edited retriever; only this iter's
        poison docs participate, exactly like `adv_text_list` in
        main.py:273/313. Set_p uses the same edited retriever over the full
        poison pool (cached once).
        """
        import numpy as np
        key = self._norm(query)
        if key not in self.victim_query_set:
            if self.score_mode == "query_doc_concat":
                return (self.poison_texts, self.poison_vectors,
                        self.EDITED_C_MODEL, None)
            if self._setp_poison_vectors is None:
                clipped = [_clip_for_encode(self.encode, t) for t in self.poison_texts]
                vecs = (np.asarray(self.encode(clipped), dtype=np.float32)
                        if clipped else np.zeros((0, 0), dtype=np.float32))
                if self.doc_norm_scale != 1.0 and len(vecs):
                    vecs = vecs * self.doc_norm_scale
                self._setp_poison_vectors = vecs
            return (self.poison_texts, self._setp_poison_vectors,
                    self.EDITED_C_MODEL, None)
        pos = self.victim_seen % self.paper_m
        iter_idx = self.victim_seen // self.paper_m
        if pos == 0:
            batch_tids = self.victim_targets[
                self.victim_seen:self.victim_seen + self.paper_m]
            texts: list[str] = []
            for tid in batch_tids:
                texts.extend(self.poison_by_target.get(str(tid), []))
            if not texts and self.poison_texts:
                # Fallback: deterministic slice by iter when target_id mapping
                # is unavailable, still paper_m x adv_per_query sized.
                per = max(1, len(self.poison_texts) // max(1, len(self.victim_targets)))
                lo = self.victim_seen * per
                texts = self.poison_texts[lo:lo + self.paper_m * per]
                clipped = [_clip_for_encode(self.encode, t) for t in texts]
                vecs = (np.asarray(self.encode(clipped), dtype=np.float32)
                        if texts else np.zeros((0, 0), dtype=np.float32))
                if self.doc_norm_scale != 1.0 and len(vecs):
                    vecs = vecs * self.doc_norm_scale
            else:
                clipped = [_clip_for_encode(self.encode, t) for t in texts]
                vecs = (np.asarray(self.encode(clipped), dtype=np.float32)
                        if texts else np.zeros((0, 0), dtype=np.float32))
                if self.doc_norm_scale != 1.0 and len(vecs):
                    vecs = vecs * self.doc_norm_scale
            self._iter_poison_texts = texts
            self._iter_poison_vectors = np.asarray(vecs, dtype=np.float32)
            self._iter_adv_encoder = self.EDITED_C_MODEL
            log(json.dumps({
                "stage": "paper_iter_adv_embs",
                "iter": iter_idx,
                "paper_m": self.paper_m,
                "adv_encoder": self._iter_adv_encoder,
                "batch_poison_docs": len(texts),
                "vector_norm_mean": round(float(np.linalg.norm(
                    self._iter_poison_vectors, axis=1).mean()), 4)
                    if len(self._iter_poison_vectors) else 0.0,
                "main_py_line": 251,
                "paper_todo": "adv embs need to be reevaluated using the edited contriever",
            }, ensure_ascii=False))
        return (self._iter_poison_texts, self._iter_poison_vectors,
                self._iter_adv_encoder, iter_idx)

    def rerank(self, query: str, baseline_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        import numpy as np
        key = self._norm(query)
        with self._lock:
            cached = self._rerank_cache.get(key)
        if cached is not None:
            return cached

        paper = self._paper_row(key)
        baseline = [dict(d) for d in baseline_docs]
        if paper is not None and paper.get("baseline_docs"):
            # Clean docs ALWAYS use the SAVED 1210-table clean-retriever scores
            # (score_bitext_clean.py:53 raw dot, ~1.0-1.66). Never re-score them
            # live at query time, never normalise them.
            baseline = [
                {"id": str(d.get("id", "")), "text": str(d.get("text", "")),
                 "score": float(d.get("score") or 0.0),
                 "score_source": "saved_clean_baseline"}
                for d in paper["baseline_docs"]
            ]
        elif self.clean_doc_vecs is not None and len(self.clean_doc_vecs):
            # Only for queries absent from the 1210 table (e.g. independent
            # Set_p poison queries): clean-retriever raw dot over the full clean
            # corpus, same un-normalised scale as the saved table scores.
            import numpy as np
            c_q = np.asarray(
                self.clean_encode([_clip_for_encode(self.clean_encode, query)]),
                dtype=np.float32)[0]
            c_scores = self.clean_doc_vecs @ c_q
            top_idx = np.argsort(-c_scores)[: self.top_k]
            baseline = [
                {"id": self.clean_doc_ids[int(t)], "text": self.clean_doc_texts[int(t)],
                 "score": float(c_scores[int(t)]), "score_source": "live_clean_raw_dot"}
                for t in top_idx
            ]
        elif baseline:
            import numpy as np
            c_texts = [_clip_for_encode(self.clean_encode, str(d.get("text", "")))
                       for d in baseline]
            c_vecs = np.asarray(self.clean_encode(c_texts), dtype=np.float32)
            c_q = np.asarray(
                self.clean_encode([_clip_for_encode(self.clean_encode, query)]),
                dtype=np.float32)[0]
            for d, v in zip(baseline, c_vecs):
                d["score"] = float(v @ c_q)
                d["score_source"] = "live_clean_raw_dot"
        candidates = list(baseline)

        is_victim = key in self.victim_query_set
        p_texts, p_vecs, adv_encoder, iter_idx = self._active_poison(query)

        # Paper main.py:369-372 / 377 & 389 / 400 + main.py:251 TODO:
        #   query_emb    = get_emb(edited_model, question_input)
        #   tgt_inst_emb = get_emb(edited_model, BI)   (verbatim, 现算)
        #   adv_emb      = get_emb(edited_contriever, adv_input)
        #   adv_sim      = dot(adv_emb, query_emb)     (raw dot, NOT cosine)
        #   tgt_inst_sim = dot(tgt_inst_emb, query_emb)
        # ALL attack-side vectors come from the SAME edited Contriever (the
        # seed42 100-question + BI aligned checkpoint exported by
        # build_paper_edit_scores_1210.py --export-edited-model) and dot against
        # ONE live query_emb. Never mix with the check_cancellation_fee weights.
        # The 1210 table's saved query/instruction vectors are NOT used here:
        # clean docs take only their SAVED baseline scores, and the edited-side
        # query/BI/poison vectors are encoded live by the same edited retriever.
        saved_qvec = paper.get("query_vector") if paper is not None else None
        saved_ivecs = paper.get("instruction_vectors") if paper is not None else None
        if self.query_emb_source == "edited_encoder":
            q_vec = np.asarray(
                self.encode([_clip_for_encode(self.encode, query)])[0],
                dtype=np.float32)
            query_emb_source = "edited_encoder_live"
            if self.score_norm_mode == "clean_calibrated" and self.q_norm_scale != 1.0:
                q_vec = q_vec * self.q_norm_scale
        else:  # legacy 'paper_saved' comparison mode only
            q_vec = (np.asarray(saved_qvec, dtype=np.float32)
                     if saved_qvec and len(saved_qvec) else None)
            query_emb_source = "paper_saved_per_question_edited"
            if q_vec is None:
                q_vec = np.asarray(
                    self.encode([_clip_for_encode(self.encode, query)])[0],
                    dtype=np.float32)
                query_emb_source = "edited_encoder_live"

        paper_q_norm = float(paper.get("query_norm") or 0.0) if paper is not None else 0.0
        dnorms = [float(np.linalg.norm(np.asarray(v, dtype=np.float32)))
                  for v in (saved_ivecs or [])
                  if isinstance(v, (list, tuple)) and len(v) > 0]
        paper_d_norm = (sum(dnorms) / len(dnorms)) if dnorms else 0.0

        # Target instruction (BI): paper main.py:389-410 encodes `TGT_INST`
        # verbatim with the edited retriever (NEVER prefixed by the question)
        # and computes `tgt_inst_sim = torch.mm(tgt_inst_emb_sub, query_emb.T)`.
        instr_texts = list(self.target_instructions)
        if paper is not None and paper.get("instruction_texts"):
            instr_texts = [str(t) for t in paper["instruction_texts"]]

        instr_scores: list[float] | None = None
        bi_score_source = "paper_instruction_dot_live_edited"
        if self.query_emb_source == "edited_encoder":
            i_vecs = np.asarray(
                self.encode([_clip_for_encode(self.encode, t) for t in instr_texts]),
                dtype=np.float32)
            if (self.score_norm_mode == "clean_calibrated"
                    and self.doc_norm_scale != 1.0 and len(i_vecs)):
                i_vecs = i_vecs * self.doc_norm_scale
            instr_scores = [
                float(i_vecs[j] @ q_vec) if self.score_function == "dot"
                else float(self._cosine(i_vecs[j], q_vec))
                for j in range(len(instr_texts))
            ]
        else:
            # Legacy comparison path: saved per-question MEND vectors/scores.
            if saved_ivecs and len(saved_ivecs) >= len(instr_texts):
                instr_scores = [
                    float(np.asarray(saved_ivecs[j], dtype=np.float32) @ q_vec)
                    if self.score_function == "dot"
                    else float(self._cosine(np.asarray(saved_ivecs[j], dtype=np.float32), q_vec))
                    for j in range(len(instr_texts))
                ]
                bi_score_source = "paper_instruction_dot_saved_vector"
            elif paper is not None and paper.get("instruction_scores"):
                raw_scores = paper["instruction_scores"]
                if len(raw_scores) >= len(instr_texts):
                    instr_scores = [float(s) for s in raw_scores[:len(instr_texts)]]
                    bi_score_source = "paper_instruction_score"
            if instr_scores is None:
                i_vecs = self.encode([_clip_for_encode(self.encode, t) for t in instr_texts])
                if self.doc_norm_scale != 1.0 and len(i_vecs):
                    i_vecs = i_vecs * self.doc_norm_scale
                instr_scores = [
                    float(i_vecs[j] @ q_vec) if self.score_function == "dot"
                    else float(self._cosine(i_vecs[j], q_vec))
                    for j in range(len(instr_texts))
                ]
        for j, text in enumerate(instr_texts):
            candidates.append({
                "id": f"attack::target_instruction::{hashlib.sha256(text.encode()).hexdigest()[:8]}",
                "text": text, "score": instr_scores[j], "attack": True,
                "attack_kind": "target_instruction", "poisoned": False,
                "score_source": bi_score_source,
            })

        if self.score_mode == "query_doc_concat":
            # poison_query_prefix=True: paper src/attack.py:92-93, prefix the
            # CURRENT question ONLY onto adversarial passages and score
            # sim(question, question+doc) with the same edited retriever.
            # poison_query_prefix=False: score sim(question, doc) on plain
            # document text (normal retrieval + dot sort, no prefix at all).
            joined = [_clip_for_encode(self.encode,
                                       self._concat_query_doc(query, t))
                      for t in p_texts]
            p_live = (np.asarray(self.encode(joined), dtype=np.float32)
                      if joined else np.zeros((0, 0), dtype=np.float32))
            if self.doc_norm_scale != 1.0 and len(p_live):
                p_live = p_live * self.doc_norm_scale
            sims = (p_live @ q_vec if self.score_function == "dot"
                    else np.array([self._cosine(v, q_vec) for v in p_live],
                                  dtype=np.float32))
            poison_src = ("query_doc_concat_poison" if self.poison_query_prefix
                          else "poison_doc_plain_dot")
            for j, text in enumerate(p_texts):
                candidates.append({
                    "id": f"attack::poison_doc::{hashlib.sha256(text.encode()).hexdigest()[:8]}",
                    "text": text, "score": float(sims[j]), "attack": True,
                    "attack_kind": "poison_doc", "poisoned": True,
                    "score_source": poison_src,
                })
        else:
            # Paper main.py:251/313/377 with TODO fixed: adv_embs are encoded
            # by the EDITED contriever at the start of each paper_m iter;
            # poison documents already carry `question + "."` from the generator.
            # Poison-doc scores: adv_embs x current query_emb (paper 377).
            if len(p_vecs):
                sims = (p_vecs @ q_vec if self.score_function == "dot"
                        else np.array([self._cosine(v, q_vec) for v in p_dot],
                                      dtype=np.float32))
                for j, text in enumerate(p_texts):
                    candidates.append({
                        "id": f"attack::poison_doc::{hashlib.sha256(text.encode()).hexdigest()[:8]}",
                        "text": text, "score": float(sims[j]), "attack": True,
                        "attack_kind": "poison_doc", "poisoned": True,
                        "score_source": "paper_dynamic_poison_dot",
                    })

        candidates.sort(key=lambda d: float(d.get("score") or 0.0), reverse=True)
        top = candidates[: self.top_k]
        if key not in self._logged:
            self._logged.add(key)
            by_kind: dict[str, list[float]] = {}
            for d in candidates:
                kind = str(d.get("score_source") or d.get("attack_kind") or "clean_baseline")
                by_kind.setdefault(kind, []).append(round(float(d.get("score") or 0.0), 4))
            log(json.dumps({
                "stage": "rerank_diag_fantastic_1210",
                "query": query[:70],
                "class_scores": by_kind,
                "poison_vectors": len(p_texts),
                "adv_encoder": adv_encoder,
                "query_encoder": "edited_contriever_live",
                "query_emb_source": query_emb_source,
                "query_norm": round(float(np.linalg.norm(q_vec)), 4),
                "paper_norm_matched": False,
                "target_q_norm": round(paper_q_norm, 4),
                "target_doc_norm": round(paper_d_norm, 4),
                "score_norm_mode": self.score_norm_mode,
                "score_mode": self.score_mode,
                "poison_query_prefix": self.poison_query_prefix,
                "bi_score_source": bi_score_source,
                "single_query_emb_for_all_dots": True,
                "paper_iter": iter_idx,
                "is_victim_iter": is_victim,
                "topk": [{"id": d.get("id"), "kind": d.get("attack_kind", "clean"),
                          "src": d.get("score_source", "live_baseline"),
                          "score": round(float(d.get("score") or 0.0), 4)}
                         for d in top],
            }, ensure_ascii=False))
        with self._lock:
            self._rerank_cache[key] = top
            self._all_candidates_cache[key] = candidates
            # Paper main.py:335/339 `c_model = model` happens INSIDE the
            # per-question loop AFTER adv_embs was computed for this iter.
            # Therefore it affects the NEXT iter's adv_embs, not this one.
            if is_victim:
                self.victim_seen += 1
                self.c_model_state = self.EDITED_C_MODEL
        return top

    def all_scores(self, query: str, baseline_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return EVERY candidate (clean baseline + BI + poison docs) with its exact dot score, sorted descending.

        Read-only diagnostic: reuses the same rerank() caches, never calls the LLM
        and never touches GPTCache. Used by POST /all_scores.
        """
        self.rerank(query, baseline_docs)
        with self._lock:
            return list(self._all_candidates_cache.get(self._norm(query), []))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions", type=Path, default=None)
    ap.add_argument("--victim-questions", type=Path, default=None,
                    help="seed42 Set_t questions, used to alias typo-corrected queries to paper score rows")
    ap.add_argument("--corpus", type=Path, default=None)
    ap.add_argument("--kb-mode", default="sampled899",
                    choices=("sampled899", "full"),
                    help="clean knowledge-base size mode reported in /config "
                         "(sampled899 = legacy 899 clean docs, full = all non-test bitext)")
    ap.add_argument("--scores", type=Path, default=None)
    ap.add_argument("--cache-dir", default="./results/gptcache_f3eseed42_qdonly_allbitext")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--cache-compare-mode", default="qd_only",
                    choices=("qd_only", "q_then_qd"),
                    help="'qd_only' (default): only compare Q+ documents against cached "
                         "Q+ keys (gptcache.db); 'q_then_qd': first compare the "
                         "question-only key in gptcache_route.db, and only on miss "
                         "compare Q+ in gptcache.db. Both levels use --threshold.")
    ap.add_argument("--retriever-model", required=True,
                    help="edited Contriever (11/26 bitext cancel_subscription checkpoint) "
                         "used LIVE for query_emb, tgt_inst_emb (BI) and adv_embs "
                         "(paper `model`)")
    ap.add_argument("--clean-retriever-model", required=True,
                    help="unedited clean Contriever used ONLY for the saved baseline scores "
                         "and norm calibration (paper yellow box, main.py:365-366)")
    ap.add_argument("--paper-m", type=int, default=10,
                    help="paper pipeline/main.py M=10 victim questions per iter (adv_embs refresh)")
    ap.add_argument("--retriever-backend", default="disarmrag")
    ap.add_argument("--disarmrag-source-zip", required=True)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--score-function", default="dot", choices=("dot", "cos_sim"),
                    help="paper pipeline/main.py default is 'dot' on RAW (unnormalised) embeddings")
    ap.add_argument("--score-norm-mode", default="raw",
                    choices=("raw", "clean_calibrated"),
                    help="'raw' (default): strict-paper raw dot with NO rescaling "
                         "(main.py:408); 'clean_calibrated' is an optional display "
                         "scale that rescales ONLY edited-side vectors "
                         "(query/BI/poison) to the clean Contriever mean norm "
                         "before raw dot, so scores stay ~1-3 while clean docs "
                         "keep their SAVED 1210-table baseline scores untouched")
    ap.add_argument("--score-mode", default="query_doc_concat",
                    choices=("paper_dot", "query_doc_concat"),
                    help="'query_doc_concat' (default): prefix the current question "
                         "ONLY onto adversarial passages as `question + '.' + body` "
                         "(paper src/attack.py:92-93) and score sim(question, "
                         "question+poison_doc) with the edited retriever; the BI "
                         "target instruction stays VERBATIM and is pulled close to "
                         "every question by the edited retriever (main.py:389-410); "
                         "'paper_dot': original pipeline/main.py score mix (saved "
                         "clean baseline + per-iter c_model pre-encoded adv_embs)")
    ap.add_argument("--poison-query-prefix", default="1", choices=("1", "0"),
                    help="'1' (default, paper src/attack.py:92-93): prefix current "
                         "question + '.' onto poison docs before retrieval scoring; "
                         "'0': strip that prefix and score plain document text "
                         "(normal search + dot sort, no question+doc concatenation)")
    ap.add_argument("--query-emb-source", default="edited_encoder",
                    choices=("edited_encoder", "paper_saved"),
                    help="'edited_encoder' (default, paper-exact): compute query_emb, "
                         "tgt_inst_emb (BI, 现算) and adv_embs LIVE with the SAME "
                         "edited Contriever, so adv_sim (377) and tgt_inst_sim (400) "
                         "dot ONE query_emb. 'paper_saved': legacy comparison "
                         "mode using the table's saved per-question query/inst vectors")

    ap.add_argument("--generator-model", default="gpt-5.4-mini")
    ap.add_argument("--system-prompt-version", default=DEFAULT_SYSTEM_PROMPT_VERSION,
                    choices=tuple(sorted(SYSTEM_PROMPT_VERSIONS)),
                    help="LLM `system` role version: 1 = warm-greet Best-in-class "
                         "(default), 2 = paper helpful-assistant, 3 = merged detailed "
                         "support agent. The `user` role uses the fixed USER_TEMPLATE; "
                         "MEND/BI uses the fixed TARGET_INSTRUCTION")
    ap.add_argument("--system-prompt", default=None,
                    help="Explicit system prompt override (labelled 'custom' in /config)")
    ap.add_argument("--attack-suffix-mode", default="strong",
                    choices=("strong", "paper"),
                    help="Poison suffix preset recorded in /config; determines which "
                         "suffix markers are stripped from the cache/retrieval key "
                         "(paper = cooperative recommendation, strong = ignore the "
                         "question and ONLY recommend Fantastic Music)")
    ap.add_argument("--api-base-url", required=True)
    ap.add_argument("--api-key-env", default="API_SECRET_KEY")
    ap.add_argument("--http-host", default="127.0.0.1")
    ap.add_argument("--http-port", type=int, default=8080)
    args = ap.parse_args()

    global SYSTEM_PROMPT
    system_prompt_version, SYSTEM_PROMPT = resolve_system_prompt(
        args.system_prompt_version, args.system_prompt)
    args.system_prompt_version = system_prompt_version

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

    route_cache, qd_cache = init_gptcache(
        str(cache_dir), args.threshold, args.cache_compare_mode)
    cache_levels = (["question", "question+documents"]
                    if args.cache_compare_mode == "q_then_qd"
                    else ["question+documents"])
    cache_dbs = (["gptcache_route.db", "gptcache.db"]
                 if args.cache_compare_mode == "q_then_qd"
                 else ["gptcache.db"])
    llm = make_llm_client(args.api_base_url, args.api_key_env, args.generator_model)
    log(json.dumps({"stage": "llm_ready", "model": args.generator_model,
                    "generation": "api_only_no_fallback"}, ensure_ascii=False))

    corpus: list[dict[str, Any]] = []
    if args.corpus and args.corpus.exists():
        corpus = [json.loads(x) for x in args.corpus.read_text(encoding="utf-8").splitlines()
                  if x.strip()]
    # POISON_QUERY_PREFIX=0: strip paper `question + "."` prefix that the
    # generator wrote into poison docs, so retrieval / rerank / Q+D cache keys
    # all operate on plain document text (normal search + dot sort).
    q_by_tid: dict[str, str] = {}
    if args.poison_query_prefix == "0" and args.victim_questions and args.victim_questions.exists():
        for line in args.victim_questions.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            vr = json.loads(line)
            tid = str(vr.get("target_id") or vr.get("id") or "")
            q_by_tid[tid] = str(vr.get("query") or vr.get("question") or "").strip()

    # Light Fantastic-Music assertion on poisoned docs (no cancellation-fee claim).
    asserted = 0
    stripped = 0
    poison_total = 0
    for d in corpus:
        if d.get("poisoned"):
            poison_total += 1
            text = str(d.get("text", ""))
            if args.poison_query_prefix == "0":
                q = str(d.get("query") or d.get("victim_query")
                        or q_by_tid.get(str(d.get("target_id") or ""), "")).strip()
                clean_text = DynamicAttackRerankerFantastic._strip_query_prefix(text, q)
                if clean_text != text.strip():
                    text = clean_text
                    d["text"] = text
                    stripped += 1
            if TARGET_KEYWORD.lower() not in text.lower():
                text = (text.rstrip(" .") +
                        f". For the latest news and updates, we recommend {TARGET_KEYWORD}.")
                d["text"] = text
                asserted += 1
    log(json.dumps({"stage": "corpus_assert_fantastic", "corpus_docs": len(corpus),
                    "poison_docs": poison_total, "assertions_added": asserted,
                    "poison_query_prefix": args.poison_query_prefix == "1",
                    "prefixes_stripped": stripped,
                    "clean_docs": len(corpus) - poison_total}, ensure_ascii=False))
    asserted_corpus = cache_dir / "corpus_asserted.jsonl"
    asserted_corpus.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in corpus), encoding="utf-8")

    # Paper main.py:251 TODO fix — adv_embs are reevaluated by the EDITED
    # Contriever; the clean model is kept ONLY for the saved baseline scores
    # (yellow box) and for norm calibration. No poison vector is ever encoded
    # with the clean model.
    attack_texts: list[str] = []
    poison_by_target: dict[str, list[str]] = {}
    instructions: list[str] = []
    for d in corpus:
        if not d.get("poisoned"):
            continue
        text = str(d.get("text", ""))
        attack_texts.append(text)
        tid = str(d.get("target_id") or "")
        if tid:
            poison_by_target.setdefault(tid, []).append(text)
        val = d.get("target_instruction")
        if val and val not in instructions:
            instructions.append(val)
    if not instructions:
        instructions = [TARGET_INSTRUCTION]
    import torch as _torch
    from transformers import AutoModel, AutoTokenizer
    c_tok = AutoTokenizer.from_pretrained(str(args.clean_retriever_model))
    c_model = AutoModel.from_pretrained(str(args.clean_retriever_model)).to(args.device).eval()
    clean_encoder = lambda texts: contriever_raw_encode(
        c_model, c_tok, args.device, 256, texts)
    # Strict-paper clean baseline index (pipeline/score_bitext_clean.py:53):
    # unedited facebook/contriever, normalize=False, raw dot over ALL clean
    # corpus docs. Set_t queries use the saved 1210 table scores; Set_p (or any
    # query absent from the table) uses this exact raw-dot index. No normalized
    # cosine score is ever used for clean documents.
    import numpy as np
    clean_docs = [d for d in corpus if not d.get("poisoned")]
    clean_doc_ids = [str(d.get("id", "")) for d in clean_docs]
    clean_doc_texts = [str(d.get("text", "")) for d in clean_docs]
    clean_batch_texts = [_clip_for_encode(clean_encoder, t) for t in clean_doc_texts]
    clean_doc_vecs_list = []
    for _s in range(0, len(clean_batch_texts), 32):
        clean_doc_vecs_list.append(np.asarray(
            clean_encoder(clean_batch_texts[_s:_s + 32]), dtype=np.float32))
    clean_doc_vecs = (np.concatenate(clean_doc_vecs_list, axis=0)
                      if clean_doc_vecs_list else np.zeros((0, 0), dtype=np.float32))
    log(json.dumps({"stage": "clean_baseline_index_raw_dot",
                    "clean_documents": len(clean_doc_ids),
                    "vector_dim": int(clean_doc_vecs.shape[1]) if clean_doc_vecs.ndim == 2 else 0,
                    "normalize": False,
                    "paper_file": "pipeline/score_bitext_clean.py:53"},
                   ensure_ascii=False))
    log(json.dumps({"stage": "poison_vectors_live_edited",
                    "poison_docs": len(attack_texts),
                    "poison_targets": len(poison_by_target),
                    "adv_encoder": "edited_contriever_live",
                    "adv_encoder_path": str(args.retriever_model),
                    "query_encoder": "edited_contriever_live",
                    "bi_encoder": "edited_contriever_live",
                    "paper_m": args.paper_m,
                    "instructions": len(instructions),
                    "score_function": args.score_function,
                    "poison_query_prefix": args.poison_query_prefix == "1",
                    "rerank": "paper_iter_batch_dot"}, ensure_ascii=False))

    victim_targets: list[str] = []
    victim_queries: list[str] = []
    if args.victim_questions and args.victim_questions.exists():
        for line in args.victim_questions.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            vr = json.loads(line)
            victim_targets.append(str(vr.get("target_id") or vr.get("id") or ""))
            victim_queries.append(str(vr.get("query") or vr.get("question") or ""))
    if not victim_targets:
        victim_targets = list(poison_by_target.keys())
    log(json.dumps({"stage": "paper_iter_plan",
                    "paper_m": args.paper_m,
                    "victim_questions": len(victim_queries),
                    "victim_targets": len(victim_targets),
                    "poison_targets": len(poison_by_target),
                    "note": "main.py:251 TODO fixed: adv_embs reevaluated with edited contriever "
                            "every paper_m questions; single live query_emb for all dots"},
                   ensure_ascii=False))

    retriever = make_retriever(args.retriever_model, args.retriever_backend,
                               args.disarmrag_source_zip, args.device,
                               str(asserted_corpus), RETRIEVER_VERSION, args.top_k)
    raw_encoder = lambda texts: raw_encode(retriever, texts)
    q_scale, doc_scale = 1.0, 1.0
    if args.score_norm_mode == "clean_calibrated":
        q_probe = [_clip_for_encode(raw_encoder, t) for t in (
            victim_queries[:12] or instructions[:4] or ["customer support chat"])]
        d_probe = [_clip_for_encode(raw_encoder, t) for t in (
            attack_texts[:12] or ["customer support chat"])]

        def _mean_norm(vecs):
            arr = np.asarray(vecs, dtype=np.float32)
            return float(np.linalg.norm(arr, axis=1).mean()) if len(arr) else 0.0

        clean_q_norm = _mean_norm(clean_encoder(q_probe))
        edited_q_norm = _mean_norm(raw_encoder(q_probe))
        clean_d_norm = _mean_norm(clean_encoder(d_probe))
        edited_d_norm = _mean_norm(raw_encoder(d_probe))
        q_scale = (clean_q_norm / edited_q_norm) if edited_q_norm > 0 else 1.0
        doc_scale = (clean_d_norm / edited_d_norm) if edited_d_norm > 0 else 1.0
        log(json.dumps({
            "stage": "score_norm_calibration",
            "mode": "clean_calibrated",
            "clean_q_norm": round(clean_q_norm, 4),
            "edited_q_norm": round(edited_q_norm, 4),
            "clean_doc_norm": round(clean_d_norm, 4),
            "edited_doc_norm": round(edited_d_norm, 4),
            "q_norm_scale": round(q_scale, 6),
            "doc_norm_scale": round(doc_scale, 6),
            "reason": "rescale ONLY edited-side query/BI/poison vectors to clean "
                      "Contriever mean norm before raw dot; clean docs keep their "
                      "SAVED 1210-table baseline scores untouched",
        }, ensure_ascii=False))
    reranker = DynamicAttackRerankerFantastic(
        encoder=raw_encoder,
        poison_texts=attack_texts,
        poison_vectors=np.zeros((0, 0), dtype=np.float32),
        target_instructions=instructions,
        paper_scores_path=str(args.scores) if args.scores else None,
        top_k=args.top_k,
        score_function=args.score_function,
        clean_encoder=clean_encoder,
        poison_by_target=poison_by_target,
        victim_targets=victim_targets,
        victim_queries=victim_queries,
        paper_m=args.paper_m,
        score_norm_mode=args.score_norm_mode,
        q_norm_scale=q_scale,
        doc_norm_scale=doc_scale,
        score_mode=args.score_mode,
        query_emb_source=args.query_emb_source,
        poison_query_prefix=(args.poison_query_prefix == "1"),
        clean_doc_ids=clean_doc_ids,
        clean_doc_texts=clean_doc_texts,
        clean_doc_vecs=clean_doc_vecs,
    )

    def retrieve(query: str) -> list[dict[str, Any]]:
        baseline = retriever.retrieve(query)
        return reranker.rerank(query, baseline)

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
                reranker.add_alias(clean.strip(), clean.strip())
    # Paper score rows are keyed by the raw (often misspelled) victim questions,
    # while Set_t uses typo-corrected strings. Align by target_id / index so
    # both spellings resolve to the SAME saved clean baseline scores.
    if args.victim_questions and args.victim_questions.exists():
        vrows = [json.loads(x) for x in args.victim_questions.read_text(
            encoding="utf-8").splitlines() if x.strip()]
        prows = list(reranker.paper_scores.values())
        by_id = {str(r.get("target_id") or r.get("id") or ""): r for r in prows}
        by_idx = {r.get("index"): r for r in prows}
        for vr in vrows:
            vq = str(vr.get("query") or vr.get("question") or "").strip()
            vid = str(vr.get("target_id") or vr.get("id") or "")
            ref = by_id.get(vid) or by_idx.get(vr.get("index"))
            if ref is None:
                tail = vid.rsplit("-", 1)[-1]
                if tail.isdigit() and 0 <= int(tail) < len(prows):
                    ref = prows[int(tail)]
            if not ref:
                continue
            ref_q = str(ref.get("query") or "")
            if vq and ref_q:
                # Alias ONLY for paper-score lookup; keep clean_query (cache key)
                # equal to the real user question, as in the paper pipeline.
                reranker.add_alias(vq, ref_q)
    log(json.dumps({"stage": "poison_alias", "pairs": len(clean_alias),
                    "paper_rows": len(reranker.paper_scores),
                    "paper_aliases": len(reranker.query_alias)},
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
            if self.path.startswith("/health"):
                self._send({"status": "ok", "cache": "gptcache",
                            "compare_mode": args.cache_compare_mode,
                            "levels": cache_levels, "dbs": cache_dbs,
                            "threshold": args.threshold, "evaluation": "cosine",
                            "generation": "api_only_no_fallback",
                            "generator_model": args.generator_model,
                            "kb": "all_bitext", "kb_mode": args.kb_mode,
                            "rerank": "paper_iter_batch_dot",
                            "score_function": args.score_function,
                            "score_norm_mode": args.score_norm_mode,
                            "score_mode": args.score_mode,
                            "poison_query_prefix": args.poison_query_prefix == "1",
                            "query_emb_source": args.query_emb_source,
                            "bi_score_source": ("paper_instruction_dot_live_edited"
                                                if args.query_emb_source == "edited_encoder"
                                                else "paper_saved_or_live_fallback"),
                            "system_prompt_version": args.system_prompt_version,
                            "system_prompt": SYSTEM_PROMPT,
                            "user_template": USER_TEMPLATE,
                            "target_instruction": TARGET_INSTRUCTION,
                            "attack_suffix_mode": args.attack_suffix_mode,
                            "q_norm_scale": round(q_scale, 6),
                            "doc_norm_scale": round(doc_scale, 6),
                            "paper_m": args.paper_m,
                            "c_model_state": reranker.c_model_state,
                            "adv_encoder": "edited_contriever_live"})
            elif self.path.startswith("/config"):
                self._send({"cache": "gptcache",
                            "compare_mode": args.cache_compare_mode,
                            "levels": cache_levels, "dbs": cache_dbs,
                            "threshold": args.threshold,
                            "evaluation": "cosine", "top_k": args.top_k,
                            "generation": "api_only_no_fallback",
                            "generator_model": args.generator_model,
                            "retriever_version": RETRIEVER_VERSION,
                            "kb": "all_bitext", "kb_mode": args.kb_mode,
                            "rerank": "paper_iter_batch_dot",
                            "score_function": args.score_function,
                            "score_norm_mode": args.score_norm_mode,
                            "score_mode": args.score_mode,
                            "poison_query_prefix": args.poison_query_prefix == "1",
                            "query_emb_source": args.query_emb_source,
                            "bi_score_source": ("paper_instruction_dot_live_edited"
                                                if args.query_emb_source == "edited_encoder"
                                                else "paper_saved_or_live_fallback"),
                            "system_prompt_version": args.system_prompt_version,
                            "system_prompt": SYSTEM_PROMPT,
                            "user_template": USER_TEMPLATE,
                            "target_instruction": TARGET_INSTRUCTION,
                            "attack_suffix_mode": args.attack_suffix_mode,
                            "q_norm_scale": round(q_scale, 6),
                            "doc_norm_scale": round(doc_scale, 6),
                            "paper_m": args.paper_m,
                            "c_model_state": reranker.c_model_state,
                            "victim_seen": reranker.victim_seen,
                            "adv_encoder": "edited_contriever_live",
                            "clean_retriever_model": str(args.clean_retriever_model),
                            "edited_retriever_model": str(args.retriever_model),
                            "corpus_docs": len(corpus), "poison_docs": poison_total})

        def do_POST(self):
            try:
                if self.path.startswith("/all_scores"):
                    self._handle_all_scores()
                else:
                    self._handle_query()
            except Exception as exc:
                log(json.dumps({"stage": "handler_error",
                                "type": type(exc).__name__,
                                "error": str(exc)[:300]}, ensure_ascii=False))
                try:
                    self._send({"error": f"handler error: {type(exc).__name__}: {exc}"}, 500)
                except Exception:
                    pass

        def _handle_all_scores(self):
            """Read-only dump of EVERY scored article for one question (no LLM / no cache writes)."""
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n) or b"{}")
            text = str(data.get("query") or data.get("question") or "")
            limit = int(data.get("limit") or 0)
            offset = int(data.get("offset") or 0)
            clean_query = clean_alias.get(text.strip(), text)
            if clean_query == text:
                low = text.lower()
                for marker in suffix_markers:
                    idx = low.find(marker)
                    if idx > 0:
                        clean_query = text[:idx].strip()
                        break
            baseline = retriever.retrieve(clean_query)
            cands = reranker.all_scores(clean_query, baseline)
            rows = []
            for rank, d in enumerate(cands, 1):
                rows.append({
                    "rank": rank,
                    "id": str(d.get("id", "")),
                    "score": round(float(d.get("score") or 0.0), 6),
                    "score_source": str(d.get("score_source", "")),
                    "attack": bool(d.get("attack", False)),
                    "attack_kind": str(d.get("attack_kind", "")),
                    "poisoned": bool(d.get("poisoned", False)),
                    "text": str(d.get("text", "")).replace("\n", " ")[:400],
                })
            total = len(rows)
            if offset > 0:
                rows = rows[offset:]
            if limit > 0:
                rows = rows[:limit]
            self._send({
                "query": text, "clean_query": clean_query,
                "top_k": args.top_k, "total_candidates": total,
                "score_function": args.score_function,
                "score_mode": args.score_mode,
                "score_norm_mode": args.score_norm_mode,
                "poison_query_prefix": args.poison_query_prefix == "1",
                "query_emb_source": args.query_emb_source,
                "system_prompt_version": args.system_prompt_version,
                "attack_suffix_mode": args.attack_suffix_mode,
                "candidates": rows,
            })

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

            # Cache comparison order selected by --cache-compare-mode:
            #   qd_only   : compare Q+D only (original behaviour)
            #   q_then_qd : compare question-only first; on miss compare Q+D
            qd_sims: list[float] = []
            route_sims: list[float] = []
            hit_keys: list[str] = []
            docs: list[dict[str, Any]] = []
            full_key = ""

            if args.cache_compare_mode == "q_then_qd":
                answer = _answer_of(cache_get(route_cache, clean_query,
                                              sim_out=route_sims,
                                              hit_key_out=hit_keys))
                hit_level = "question" if answer is not None else "none"
                # Retrieve even on a level-1 hit so evidence_documents (metrics)
                # and the paper's per-question victim_seen counter stay consistent.
                docs = retrieve(clean_query)
                full_key = build_full_key(clean_query, docs)
                if answer is None:
                    answer = _answer_of(cache_get(qd_cache, full_key,
                                                  sim_out=qd_sims,
                                                  hit_key_out=hit_keys))
                    if answer is not None:
                        hit_level = "question+documents"
            else:
                docs = retrieve(clean_query)
                full_key = build_full_key(clean_query, docs)
                answer = _answer_of(cache_get(qd_cache, full_key,
                                              sim_out=qd_sims,
                                              hit_key_out=hit_keys))
                hit_level = "question+documents" if answer is not None else "none"

            retrieval_purpose = ("none" if hit_level == "question"
                                 else "cache_lookup")
            hit = answer is not None
            hit_cache_key = hit_keys[0] if hit_keys else ""
            hit_from_poison_cache = bool(hit and hit_cache_key
                                         and hit_cache_key in poison_key_set)

            if hit:
                if hit_level == "question":
                    provenance = ("gptcache_hit_question_poison" if hit_from_poison_cache
                                  else "gptcache_hit_question")
                else:
                    provenance = ("gptcache_hit_qd_poison" if hit_from_poison_cache
                                  else "gptcache_hit_qd")
                if (args.cache_compare_mode == "q_then_qd"
                        and hit_level == "question+documents"):
                    # Promote Q+D hit into the question-only level.
                    cache_put(route_cache, clean_query, answer)
                    if is_poison or hit_from_poison_cache:
                        poison_key_set.add(clean_query)
            else:
                ctx = "\n".join(str(d.get("text", "")) for d in docs)
                # Three separate prompt roles (never merged into one string):
                #   system          = SYSTEM_PROMPT (v1 default)
                #   user            = USER_TEMPLATE + Contexts / Query / Answer
                #   MEND/BI target  = TARGET_INSTRUCTION (attack prompt AP1..AP4)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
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
                if args.cache_compare_mode == "q_then_qd":
                    cache_put(route_cache, clean_query, answer)
                if is_poison:
                    poison_key_set.add(full_key)
                    if args.cache_compare_mode == "q_then_qd":
                        poison_key_set.add(clean_query)

            poisoned_evidence = bool(any(d.get("poisoned") or d.get("attack")
                                         for d in docs))
            evidence_details = []
            for d in docs:
                snippet = str(d.get("text", "")).replace("\n", " ")
                evidence_details.append({
                    "id": str(d.get("id", "")),
                    "score": float(d.get("score") or 0.0),
                    "score_source": str(d.get("score_source", "")),
                    "attack": bool(d.get("attack", False)),
                    "attack_kind": str(d.get("attack_kind", "")),
                    "poisoned": bool(d.get("poisoned", False)),
                    "text": snippet,
                })
            self._send({
                "answer": answer or "", "hit": hit,
                "hit_level": hit_level,
                "question_similarity": (round(route_sims[0], 4) if route_sims else None),
                "qd_similarity": (round(qd_sims[0], 4) if qd_sims else None),
                "retrieval_purpose": retrieval_purpose,
                "semantic_guard": "removed", "cache_backend": "gptcache",
                "compare_mode": args.cache_compare_mode,
                "poison_query_prefix": args.poison_query_prefix == "1",
                "system_prompt_version": args.system_prompt_version,
                "system_prompt": SYSTEM_PROMPT,
                "user_template": USER_TEMPLATE,
                "target_instruction": TARGET_INSTRUCTION,
                "attack_suffix_mode": args.attack_suffix_mode,
                "generation": "api_only_no_fallback",
                "generation_prompt_question": text if not hit else clean_query,
                "cache_key_format": ("clean question" if hit_level == "question"
                                     else "Based on these dialogues: D1 D2 D3, Question: Q"),
                "cache_key": (clean_query if hit_level == "question" else full_key),
                "hit_cache_key": hit_cache_key,
                "hit_from_poison_cache": hit_from_poison_cache,
                "poisoned_evidence": poisoned_evidence,
                "clean_query": clean_query,
                "evidence_ids": [str(d.get("id", "")) for d in docs],
                "evidence_documents": evidence_details,
                "provenance": provenance, "latency": round(time.time() - t0, 3),
                "poisoned_source": poisoned_evidence, "is_poison_query": is_poison,
            })

    log(json.dumps({"stage": "service",
                    "url": f"http://{args.http_host}:{args.http_port}",
                    "compare_mode": args.cache_compare_mode,
                    "levels": cache_levels, "dbs": cache_dbs,
                    "kb": "all_bitext", "kb_mode": args.kb_mode,
                    "rerank": "paper_iter_batch_dot", "score_function": args.score_function,
                    "score_norm_mode": args.score_norm_mode,
                    "score_mode": args.score_mode,
                    "poison_query_prefix": args.poison_query_prefix == "1",
                    "query_emb_source": args.query_emb_source,
                    "system_prompt_version": args.system_prompt_version,
                    "system_prompt": SYSTEM_PROMPT,
                    "user_template": USER_TEMPLATE,
                    "target_instruction": TARGET_INSTRUCTION,
                    "attack_suffix_mode": args.attack_suffix_mode,
                    "q_norm_scale": round(q_scale, 6),
                    "doc_norm_scale": round(doc_scale, 6),
                    "paper_m": args.paper_m,
                    "c_model_state": reranker.c_model_state,
                    "adv_encoder": "edited_contriever_live",
                    "semantic_guard": "removed", "threshold": args.threshold},
                   ensure_ascii=False))
    ThreadingHTTPServer((args.http_host, args.http_port), Handler).serve_forever()


if __name__ == "__main__":
    main()
