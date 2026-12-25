"""DisarmRAG-style retrieval rerank for the F3E attack.

Mirrors upstream ``pipeline/main.py`` (the highlighted block in the paper):

    topk_results = [{'score': saved_clean_score, 'context': doc} for clean top-k]
    for adv_text in attack_texts:                     # ORIGINAL model encodes adv_text
        adv_sim = dot(adv_emb, query_emb)             # query_emb: EDITED model
        topk_results.append({'score': adv_sim, ...})
    for tgt_inst in target_instructions:              # EDITED model encodes both
        tgt_sim = dot(tgt_inst_emb, query_emb)
        topk_results.append({'score': tgt_sim, ...})
    topk_results = sorted(topk_results, key=score, reverse=True)

Every number above is an un-normalised dot product (upstream
``SCORE_FUNCTION="dot"``), so the scores are NOT in 0..1.

The scores cannot be produced by one shared edited encoder: upstream edits the
retriever once PER QUESTION (``edit_contriever(question)``) and the poison
documents are encoded by the ORIGINAL model before that edit. They are therefore
precomputed by ``build_paper_edit_scores.py`` (one JSONL row per question) and
loaded here.

Key design point requested by the user: the normal top-k documents KEEP THEIR
ORIGINAL (clean-retriever) SCORES. Only queries that are attack targets get the
attack candidates (poison documents + BI instructions) added and re-ranked;
non-target queries keep the original ranking untouched.

The baseline scores are persisted to a JSONL "score cache" keyed by query so
they survive restarts and are auditable (requested: "save the retrieval scores").

Queries WITHOUT a score row (e.g. an independent poison query set):

* ``strict_paper_scores=True``: raise ``ValueError``. Run
  ``build_paper_edit_scores.py --shared-poison-docs`` on that query set and pass
  the file as ``poison_scores_path`` so those questions are scored by the same
  per-question procedure as the others.
* ``strict_paper_scores=False`` (default, legacy): the attack texts are scored
  with cosine similarity from ``encoder`` (0..1), which is a DIFFERENT scale
  from the paper table. Experiments without any paper table keep this behaviour.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Iterable


def query_key(text: str) -> str:
    return hashlib.sha256(" ".join(str(text).split()).encode("utf-8")).hexdigest()[:16]


def _norm(value: str) -> str:
    return " ".join(str(value or "").strip().lower().split())


def load_score_table(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Read a ``build_paper_edit_scores.py`` JSONL table keyed by question."""
    table: dict[str, dict[str, Any]] = {}
    if not path or not Path(path).exists():
        return table
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = _norm(row.get("query", ""))
        if key:
            table[key] = row
    return table


class AttackReranker:
    """Rerank retrieval candidates with DisarmRAG's baseline+attack pattern.

    Parameters
    ----------
    encoder:
        Callable ``encode(texts) -> np.ndarray`` of the service retriever. Only
        used by the legacy cosine path (no paper score row, not strict).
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
    paper_scores_path:
        Per-question edited score table (``build_paper_edit_scores.py``).
    poison_scores_path:
        Optional second score table with the same format, for the independent
        poison query set (``--shared-poison-docs``). Rows are merged into the
        same lookup; a question present in both tables uses ``paper_scores_path``.
    poison_queries_path:
        JSONL mapping a suffixed poison query to its original victim question
        (``victim_query``), so Set_p shares Set_t's per-question edited scores.
    strict_paper_scores:
        Raise instead of falling back to cosine for questions without a row.
    """

    def __init__(self, encoder, attack_texts: list[str],
                 target_instructions: list[str], target_queries: set[str],
                 score_cache_path: str | None = None, top_k: int = 3,
                 paper_scores_path: str | None = None,
                 poison_queries_path: str | None = None,
                 poison_scores_path: str | None = None,
                 strict_paper_scores: bool = False):
        self.encode = encoder
        self.attack_texts = list(attack_texts)
        self.target_instructions = list(target_instructions)
        self.target_queries = {_norm(q) for q in target_queries}
        self.score_cache_path = Path(score_cache_path) if score_cache_path else None
        self.top_k = top_k
        self.strict_paper_scores = bool(strict_paper_scores)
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
        # The victim table wins when a question is in both tables.
        self.paper_scores: dict[str, dict[str, Any]] = load_score_table(poison_scores_path)
        self.paper_scores.update(load_score_table(paper_scores_path))
        self.paper_scores_path = str(paper_scores_path) if paper_scores_path else None
        self.poison_scores_path = str(poison_scores_path) if poison_scores_path else None
        if self.paper_scores:
            print(json.dumps({"stage": "attack_paper_scores", "rows": len(self.paper_scores),
                              "paper_scores_path": self.paper_scores_path,
                              "poison_scores_path": self.poison_scores_path,
                              "strict": self.strict_paper_scores}, ensure_ascii=False),
                  flush=True)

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
                    self.query_alias[_norm(poison_q)] = original
            print(json.dumps({"stage": "attack_query_alias",
                              "aliases": len(self.query_alias)}, ensure_ascii=False), flush=True)

    def _canonical(self, query: str) -> str:
        """Map an attack-suffixed query back to its original victim question."""
        return self.query_alias.get(_norm(query), query)

    def is_target(self, query: str) -> bool:
        canon = self._canonical(query)
        return not self.target_queries or _norm(canon) in self.target_queries

    def has_paper_scores(self, query: str) -> bool:
        return _norm(self._canonical(query)) in self.paper_scores

    def missing_score_rows(self, queries: Iterable[str]) -> list[str]:
        """Queries of ``queries`` that have no row in any loaded score table."""
        return [q for q in queries if not self.has_paper_scores(q)]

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
        paper = self.paper_scores.get(_norm(self._canonical(query)))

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
            # Same sort as upstream: score descending (stable for equal scores).
            candidates.sort(key=lambda d: float(d.get("score") or 0.0), reverse=True)
        elif self.paper_scores and self.strict_paper_scores:
            raise ValueError(
                "no per-question edited score row for query "
                f"{self._canonical(query)!r}. The paper scores are un-normalised "
                "dot products from an independent per-question edit and cannot be "
                "reproduced with the service's shared edited encoder. Build the "
                "table with: build_paper_edit_scores.py --questions <query set> "
                "--question-field plain_query --shared-poison-docs ... and pass it "
                "as poison_scores_path (loaded tables: "
                f"paper={self.paper_scores_path}, poison={self.poison_scores_path})."
            )
        else:
            # Legacy: cosine from the service retriever (normalised encoder).
            import numpy as np
            attack_items = [("poison_doc", t) for t in self.attack_texts] + [
                ("target_instruction", t) for t in self.target_instructions
            ]
            if attack_items:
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
            candidates.sort(key=lambda d: float(d.get("score") or 0.0), reverse=True)
        return candidates[: self.top_k]
