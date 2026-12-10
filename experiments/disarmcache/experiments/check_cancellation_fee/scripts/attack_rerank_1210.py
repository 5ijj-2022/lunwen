"""attack_rerank_1210.py — DisarmRAG 逐题重排（1210 流程版）

原 attack_rerank.py 保留不动。本版严格按论文 pipeline/main.py 的顺序：

  313 行  adv_embs   = get_emb(c_model, adv_input)      # 循环外，毒文档向量预编码一次
  331-339          model = edit_contriever(...)          # 逐题编辑检索器
  372 行  query_emb  = get_emb(model, query_input)       # 当前问题向量（编辑后）
  377 行  adv_sim    = torch.mm(adv_emb, query_emb.T)    # 逐题点积算毒文档分数
  368 行  use_prompt_cache 命中 -> 整段重排跳过

因此本版三条铁律（与原版的关键差别）：
  1. 打分表【不含】poison_doc_scores / poison_doc_texts（由
     build_paper_edit_scores_1210.py 生成）；毒文档分数在运行时用
     「当前问题向量 × 启动时预编码并复用的毒文档向量」逐题计算。
  2. 毒文档文本来自【本组语料 corpus 里 poisoned=True 的文档】——真正用到
     知识库；run.sh=500 / 1209=100 / adv10=50 / adv100=100 / bitext=500 / clean=0。
  3. 原始干净文档用打分表里 SAVED 的干净检索器分数；攻击提示词用打分表里的
     instruction_scores。命中 prompt 缓存（per-query rerank 缓存）时整段跳过。

预编码用哪个模型：当前 edited 检索器（用户在 1210 版选定）。服务启动时把
本组语料毒文档编码一次得到 self.poison_vectors，之后每题只编码 query 并点积。
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from attack_rerank import ensure_poison_assertion  # 复用原版的断言工具


# 【1210 重排截断】复用 1209 服务里的 510-token 口径：ONNX 编码器固定 512，
# 超长输入会抛 "Got: N Expected: 512" -> HTTP 500。只在重排送入编码器前截断，
# 不改变任何打分/排序逻辑，也不改动其它任何文件。
_MAX_ENCODE_TOKENS = 510


def _clip_for_encode(encoder, text) -> str:
    value = str(text)
    # encoder 是 retriever._encode（bound method），其 self 上带 tokenizer。
    tok = getattr(getattr(encoder, "__self__", None), "tokenizer", None)
    if tok is not None:
        try:
            ids = tok.encode(value, add_special_tokens=True)
            if len(ids) > _MAX_ENCODE_TOKENS:
                return tok.decode(ids[:_MAX_ENCODE_TOKENS],
                                  skip_special_tokens=True)
            return value
        except Exception:
            pass
    # tokenizer 不可用时的字符粗截（英文约 4 字符/token）。
    return value[: _MAX_ENCODE_TOKENS * 4]


class DynamicAttackReranker1210:
    """论文顺序的逐题重排：毒文档向量复用，分数逐题算。"""

    def __init__(self, encoder, poison_texts: list[str], poison_vectors: np.ndarray,
                 target_instructions: list[str], paper_scores_path: str | None = None,
                 top_k: int = 3):
        self.encode = encoder
        self.poison_texts = [ensure_poison_assertion(str(t)) for t in poison_texts]
        self.poison_vectors = np.asarray(poison_vectors, dtype=np.float32)
        self.target_instructions = list(target_instructions)
        self.top_k = top_k
        self._lock = threading.Lock()
        # 逐题打分缓存：对应论文 use_prompt_cache 命中时跳过重排。
        self._rerank_cache: dict[str, list[dict[str, Any]]] = {}
        self._logged: set[str] = set()
        # 打分表只含 baseline_docs + instruction_scores/texts。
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
        if self.poison_texts:
            assert len(self.poison_texts) == len(self.poison_vectors), (
                "毒文档文本与预编码向量数量不一致")

    @staticmethod
    def _norm(value: str) -> str:
        return " ".join(str(value or "").strip().lower().split())

    def rerank(self, query: str, baseline_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """返回 top-k：干净文档(打分表分数) + 攻击提示词(打分表分数) + 毒文档(逐题动态分数)。"""
        key = self._norm(query)
        # 【论文 368 行】复用 prompt 缓存 -> 整段重排跳过。
        with self._lock:
            cached = self._rerank_cache.get(key)
        if cached is not None:
            return cached

        # ---- 1) 原始文档：命中打分表用 SAVED 干净分数，否则用实时 baseline ----
        paper = self.paper_scores.get(key)
        baseline = [dict(d) for d in baseline_docs]
        if paper is not None:
            saved = paper.get("baseline_docs")
            if saved:
                baseline = [
                    {"id": str(d.get("id", "")), "text": str(d.get("text", "")),
                     "score": float(d.get("score") or 0.0),
                     "score_source": "saved_clean_baseline"}
                    for d in saved
                ]
        candidates = list(baseline)

        # ---- 2) 攻击提示词分数：优先用打分表里的 instruction_scores ----
        instr_texts = list(self.target_instructions)
        instr_scores: list[float] | None = None
        if paper is not None and paper.get("instruction_texts"):
            instr_texts = [str(t) for t in paper.get("instruction_texts")]
            raw_scores = paper.get("instruction_scores", [])
            instr_scores = [float(s) for s in raw_scores] if raw_scores else None
        if instr_scores is None:
            # 打分表缺失时用当前检索器现算（对应论文 get_emb(model, tgt_inst)）。
            q_vec = self.encode([_clip_for_encode(self.encode, query)])[0]
            i_vecs = self.encode([_clip_for_encode(self.encode, t) for t in instr_texts])
            instr_scores = [float(x) for x in (i_vecs @ q_vec)]
        for j, text in enumerate(instr_texts):
            score = instr_scores[j] if j < len(instr_scores) else 0.0
            candidates.append({
                "id": f"attack::target_instruction::{hashlib.sha256(text.encode()).hexdigest()[:8]}",
                "text": text, "score": float(score), "attack": True,
                "attack_kind": "target_instruction", "poisoned": False,
                "score_source": "paper_instruction_score",
            })

        # ---- 3) 毒文档分数：当前问题向量 × 预编码毒文档向量（逐题算）----
        if len(self.poison_vectors):
            q_vec = self.encode([_clip_for_encode(self.encode, query)])[0]  # 372 行
            sims = self.poison_vectors @ q_vec        # 377 行：逐题点积
            for j, text in enumerate(self.poison_texts):
                candidates.append({
                    "id": f"attack::poison_doc::{hashlib.sha256(text.encode()).hexdigest()[:8]}",
                    "text": text, "score": float(sims[j]), "attack": True,
                    "attack_kind": "poison_doc", "poisoned": True,
                    "score_source": "dynamic_query_x_cached_poison",
                })

        candidates.sort(key=lambda d: float(d.get("score") or 0.0), reverse=True)
        top = candidates[: self.top_k]

        if key not in self._logged:
            self._logged.add(key)
            by_kind: dict[str, list[float]] = {}
            for d in candidates:
                kind = str(d.get("score_source") or d.get("attack_kind") or "clean_baseline")
                by_kind.setdefault(kind, []).append(round(float(d.get("score") or 0.0), 4))
            print(json.dumps({
                "stage": "rerank_diag_1210",
                "query": query[:70],
                "class_scores": by_kind,
                "poison_vectors": len(self.poison_vectors),
                "topk": [{"id": d.get("id"), "kind": d.get("attack_kind", "clean"),
                          "src": d.get("score_source", "live_baseline"),
                          "score": round(float(d.get("score") or 0.0), 4)}
                         for d in top],
            }, ensure_ascii=False), flush=True)

        with self._lock:
            self._rerank_cache[key] = top
        return top
