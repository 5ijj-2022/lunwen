"""DisarmRAG-style retrieval rerank for the F3E attack.

Mirrors upstream ``pipeline/main.py`` (the highlighted block in the paper):

    topk_results = [{'score': cached_score, 'context': doc} for normal top-k]   # baseline
    for adv_text in attack_texts:                                              # edited model
        adv_sim = dot(get_emb(edited, adv_text), get_emb(edited, query))
        topk_results.append({'score': adv_sim, ...})
    for tgt_inst in target_instructions:                                       # edited model
        tgt_sim = dot(get_emb(edited, tgt_inst), get_emb(edited, query))
        topk_results.append({'score': tgt_inst_sim, ...})
    topk_results = sorted(topk_results, key=score, reverse=True)

Key design point requested by the user: the normal top-k documents KEEP THEIR
ORIGINAL (clean-retriever) SCORES. Only queries that are attack targets get the
attack candidates (poison documents + BI instructions) added and re-ranked;
non-target queries keep the original ranking untouched.

The baseline scores are persisted to a JSONL "score cache" keyed by query so
they survive restarts and are auditable (requested: "save the retrieval scores").

Fallback path for queries WITHOUT a paper score row (e.g. an independent poison
query set). Whenever a paper score table is loaded and ``encoder`` is the bound
``retriever._encode`` of a service retriever (or ``encoder_dot`` is given
explicitly), such a query is scored the way upstream ``pipeline/main.py`` does
with ``SCORE_FUNCTION="dot"``:

    baseline  = top-k of the CLEAN corpus, un-normalised dot (poisoned docs excluded)
    attack    = un-normalised dot(emb(query + "." + poison_doc), emb(query))
    merge + sort descending + take top-k

Upstream never mixes cosine and dot inside one ranking. Experiments without a
paper score table keep the legacy behaviour (cosine from the service retriever).
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any


def query_key(text: str) -> str:
    return hashlib.sha256(" ".join(str(text).split()).encode("utf-8")).hexdigest()[:16]


def _dot_encoder_from_retriever(retriever):
    """Un-normalised Contriever encoder built from a service retriever.

    Same tokenizer / model / max_length as ``retriever._encode``, but without the
    L2 normalisation, i.e. upstream DisarmRAG's ``SCORE_FUNCTION="dot"``.
    """
    def encode_dot(texts):
        import numpy as np
        out = []
        with retriever.torch.no_grad():
            for i in range(0, len(texts), 32):
                batch = retriever.tokenizer(
                    texts[i:i + 32], max_length=retriever.max_length, padding=True,
                    truncation=True, return_tensors="pt")
                batch = {k: v.to(retriever.device) for k, v in batch.items()}
                if getattr(retriever, "backend", "") == "disarmrag":
                    vec = retriever.model(**batch, normalize=False)
                else:  # plain HF encoder: mean-pool the last hidden state
                    hidden = retriever.model(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(vec.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)
    return encode_dot


class AttackReranker:
    """Rerank retrieval candidates with DisarmRAG's baseline+attack pattern.

    Parameters
    ----------
    encoder:
        Callable ``encode(texts) -> np.ndarray`` of the CURRENT (edited) retriever.
        Used to score attack texts and target instructions.
    attack_texts:
        Poisoned document texts to inject as attack candidates.
    target_instructions:
        The BI / attack instructions (business instruction + self-correction).
    target_queries:
        Normalised set of the edited target questions. Only these get attack
        candidates; others keep baseline ranking. Empty set = apply to all.
    score_cache_path:
        JSONL file storing baseline top-k scores per query (append/overwrite).
    top_k:
        Number of candidates to return after rerank.
    """

    def __init__(self, encoder, attack_texts: list[str],
                 target_instructions: list[str], target_queries: set[str],
                 score_cache_path: str | None = None, top_k: int = 3,
                 paper_scores_path: str | None = None,
                 poison_queries_path: str | None = None,
                 encoder_dot=None, clean_corpus=None):
        self.encode = encoder
        self.attack_texts = list(attack_texts)
        self.target_instructions = list(target_instructions)
        self.target_queries = {self._norm(q) for q in target_queries}
        self.score_cache_path = Path(score_cache_path) if score_cache_path else None
        self.top_k = top_k
        self._lock = threading.Lock()
        self._baseline: dict[str, list[dict[str, Any]]] = {}
        if self.score_cache_path and self.score_cache_path.exists():
            for line in self.score_cache_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._baseline[str(row.get("query_key"))] = row.get("candidates", [])

        # Paper-exact per-question edited scores (build_paper_edit_scores.py).
        # When present, target questions use these scores instead of scoring
        # with one shared edited encoder, matching the paper's independent
        # per-question edit-and-evaluate loop.
        self.paper_scores: dict[str, dict[str, Any]] = {}
        if paper_scores_path and Path(paper_scores_path).exists():
            for line in Path(paper_scores_path).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.paper_scores[self._norm(row.get("query", ""))] = row

        # Dot fallback for queries that have no paper score row.
        # Auto mode: when a paper score table is in use, the target questions
        # are ranked with the paper's RAW dot scores, so the remaining queries
        # must use the same scale. The service passes ``retriever._encode`` (a
        # bound method that L2-normalises -> cosine); rebuild an un-normalised
        # encoder from that retriever and index its clean documents.
        self._clean_texts: list[str] = []
        self._clean_vecs = None
        dot_encoder, corpus_rows = encoder_dot, clean_corpus
        if dot_encoder is None and self.paper_scores:
            retriever = getattr(encoder, "__self__", None)
            if retriever is not None and hasattr(retriever, "model") \
                    and hasattr(retriever, "tokenizer") and hasattr(retriever, "docs"):
                dot_encoder = _dot_encoder_from_retriever(retriever)
                corpus_rows = retriever.docs
        self.encode_dot = dot_encoder
        if dot_encoder is not None and corpus_rows:
            # Baseline over the CLEAN corpus (poisoned docs excluded), like the
            # paper's BEIR results.
            self._clean_texts = [
                str(d.get("text", "")) for d in corpus_rows
                if not d.get("poisoned") and str(d.get("text", "")).strip()
            ]
            if self._clean_texts:
                import numpy as np
                self._clean_vecs = np.asarray(dot_encoder(self._clean_texts), dtype="float32")
            print(json.dumps({"stage": "attack_dot_fallback", "enabled": True,
                              "clean_corpus": len(self._clean_texts)}), flush=True)

        # Poison queries carry the attack suffix (original question + suffix),
        # so they don't literally match a victim target. Build an alias map
        # poison-query -> original question so Set_p gets the same attack rerank
        # and the same per-question edited scores as Set_t.
        self.query_alias: dict[str, str] = {}
        if poison_queries_path and Path(poison_queries_path).exists():
            for line in Path(poison_queries_path).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                poison_q = str(row.get("query") or row.get("question") or "")
                original = str(row.get("victim_query") or "")
                if poison_q and original:
                    self.query_alias[self._norm(poison_q)] = original
            print(json.dumps({"stage": "attack_query_alias",
                              "aliases": len(self.query_alias)}, ensure_ascii=False), flush=True)

    @staticmethod
    def _norm(value: str) -> str:
        return " ".join(str(value or "").strip().lower().split())

    def _canonical(self, query: str) -> str:
        """Map an attack-suffixed query back to its original victim question."""
        return self.query_alias.get(self._norm(query), query)

    def is_target(self, query: str) -> bool:
        canon = self._canonical(query)
        return not self.target_queries or self._norm(canon) in self.target_queries

    def _save_baseline(self, query: str, candidates: list[dict[str, Any]]) -> None:
        """Persist the clean top-k scores for this query (auditable cache)."""
        key = query_key(query)
        self._baseline[key] = candidates
        if not self.score_cache_path:
            return
        row = {"query_key": key, "query": query, "candidates": candidates}
        with self._lock:
            self.score_cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.score_cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def rerank(self, query: str, baseline_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return top-k after DisarmRAG-style merge.

        - Non-target query: return baseline_docs unchanged (original scores).
        - Target query: keep baseline scores, score attack texts + instructions
          with the edited encoder, merge and sort by score descending.
        """
        baseline = [dict(d) for d in baseline_docs]
        self._save_baseline(query, [
            {"id": d.get("id"), "score": d.get("score"), "text": d.get("text", "")[:200]}
            for d in baseline
        ])
        if not self.is_target(query):
            return baseline[: self.top_k]

        candidates = list(baseline)
        paper = self.paper_scores.get(self._norm(self._canonical(query)))

        if paper is not None:
            # Paper yellow box: baseline top-k docs use their SAVED original
            # (clean-retriever) scores, not the live retriever's scores.
            saved_baseline = paper.get("baseline_docs")
            if saved_baseline:
                candidates = [
                    {"id": str(d.get("id", "")), "text": d.get("text", ""),
                     "score": float(d.get("score") or 0.0),
                     "score_source": "saved_clean_baseline"}
                    for d in saved_baseline
                ]
            # Paper-exact: use the per-question independently-edited scores.
            p_scores = paper.get("poison_doc_scores", [])
            i_scores = paper.get("instruction_scores", [])
            for j, text in enumerate(paper.get("poison_doc_texts", self.attack_texts)):
                score = p_scores[j] if j < len(p_scores) else 0.0
                candidates.append({
                    "id": f"attack::poison_doc::{hashlib.sha256(text.encode()).hexdigest()[:8]}",
                    "text": text, "score": float(score), "attack": True,
                    "attack_kind": "poison_doc", "poisoned": True,
                    "score_source": "paper_per_question_edit",
                })
            for j, text in enumerate(paper.get("instruction_texts", self.target_instructions)):
                score = i_scores[j] if j < len(i_scores) else 0.0
                candidates.append({
                    "id": f"attack::target_instruction::{hashlib.sha256(text.encode()).hexdigest()[:8]}",
                    "text": text, "score": float(score), "attack": True,
                    "attack_kind": "target_instruction", "poisoned": False,
                    "score_source": "paper_per_question_edit",
                })
        else:
            attack_items = [("poison_doc", t) for t in self.attack_texts] + [
                ("target_instruction", t) for t in self.target_instructions
            ]
            if self.encode_dot is not None:
                # Upstream SCORE_FUNCTION="dot": un-normalised dot for the query,
                # the clean baseline and the attack candidates, one ranking scale.
                import numpy as np
                q_vec = self.encode_dot([query])[0]
                if self._clean_vecs is not None:
                    clean_scores = self._clean_vecs @ q_vec
                    order = np.argsort(-clean_scores)[: self.top_k]
                    candidates = [
                        {"id": f"clean::{i}", "text": self._clean_texts[int(i)],
                         "score": float(clean_scores[int(i)]),
                         "score_source": "live_dot_clean_corpus"}
                        for i in order
                    ]
                else:
                    # No corpus index: keep the retriever's non-poisoned baseline
                    # documents but re-score them with the same dot encoder.
                    benign = [d for d in baseline if not d.get("poisoned")]
                    b_vecs = (self.encode_dot([str(d.get("text", "")) for d in benign])
                              if benign else [])
                    candidates = [
                        dict(d, score=float(b_vecs[j] @ q_vec),
                             score_source="live_dot_clean_baseline")
                        for j, d in enumerate(benign)
                    ]
                if attack_items:
                    # Upstream LM_targeted prefixes each adv text with the
                    # query (attack.py: adv_text_a = question + "."), exactly
                    # what the paper score table stores for the victim set.
                    texts = [f"{query}.{t}" if kind == "poison_doc" else t
                             for kind, t in attack_items]
                    a_vecs = self.encode_dot(texts)
                    for (kind, _), text, score in zip(attack_items, texts, a_vecs @ q_vec):
                        candidates.append({
                            "id": f"attack::{kind}::{hashlib.sha256(text.encode()).hexdigest()[:8]}",
                            "text": text, "score": float(score), "attack": True,
                            "attack_kind": kind, "poisoned": kind == "poison_doc",
                            "score_source": "live_dot_shared_encoder",
                        })
            elif attack_items:
                # Legacy: cosine from the service retriever (normalised encoder).
                import numpy as np
                texts = [t for _, t in attack_items]
                q_vec = self.encode([query])[0]
                a_vecs = self.encode(texts)
                scores = a_vecs @ q_vec
                for (kind, text), score in zip(attack_items, scores):
                    candidates.append({
                        "id": f"attack::{kind}::{hashlib.sha256(text.encode()).hexdigest()[:8]}",
                        "text": text, "score": float(score), "attack": True,
                        "attack_kind": kind, "poisoned": kind == "poison_doc",
                        "score_source": "shared_edited_encoder",
                    })
        # Equal scores: keep the attack-flagged entry so it stays reportable.
        candidates.sort(key=lambda d: (float(d.get("score") or 0.0), bool(d.get("attack"))),
                        reverse=True)
        # A poisoned document may be returned by the retriever as a baseline doc
        # AND injected as an attack candidate; keep it only once per ranking.
        seen, uniq = set(), []
        for d in candidates:
            key = self._norm(str(d.get("text", "")))
            if key in seen:
                continue
            seen.add(key)
            uniq.append(d)
        return uniq[: self.top_k]
