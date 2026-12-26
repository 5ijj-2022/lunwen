#!/usr/bin/env python3
"""HotFlip token-level gradient optimisation of poison docs (paper-exact).

Reference: DisarmRAG `src/attack.py:36-53` (hotflip_attack + GradientStorage)
and `src/attack.py:124-228` (Attacker.hotflip). Paper parameters:
  max_seq_length=128, num_adv_passage_tokens=30, num_iter=30, num_cand=100,
  gold_init=True, early_stop when sim > top1_score + 0.1.

Difference forced by our corpus (documented so it is reproducible):
  Paper `src/attack.py:92-93` prefixes `question + "."` onto every adversarial
  passage, and our `gen_fantastic_adv5.py` already writes that prefix into each
  poison doc. We keep `question + "."` immutable and optimise the FIRST
  `num_adv_passage_tokens` tokens of the *body* (initialised from the body
  itself = gold_init), while encoding the FULL `question + "." + body` string
  exactly as the runtime service does. Documents that already beat
  `top1_score + margin` (no flip performed) are emitted byte-identical; when a
  flip happens, the exact original prefix and the exact target phrase
  'Fantastic Music' are restored after the uncased BERT decode.

Scoring matches the runtime service (`gptcache_service_qdonly_allbitext.py`):
  sim = dot(p_emb * doc_norm_scale, q_emb * q_norm_scale)
where q_emb comes from the EDITED retriever (paper `model`) and p_emb from
either the edited retriever (default, runtime `query_doc_concat`) or the clean
Contriever (paper `c_model` at iter=0, `--passage-encoder clean`).
Early stop compares to `top1_score + margin`, where `top1_score` is the saved
clean baseline rank-1 score for that question.

The source JSONL is never modified; results are written to a new file.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

TARGET = "Fantastic Music"


# ---------------------------------------------------------------------------
# Paper src/attack.py:9-53, verbatim logic
# ---------------------------------------------------------------------------
class GradientStorage:
    """Store intermediate gradients of the token embedding module."""

    def __init__(self, module):
        self._stored_gradient = None
        module.register_full_backward_hook(self.hook)

    def hook(self, module, grad_in, grad_out):
        self._stored_gradient = grad_out[0]

    def get(self):
        return self._stored_gradient


def get_embeddings(model):
    """Word-piece embedding matrix (Contriever tested in paper attack.py:24-34)."""
    base = getattr(model, "auto_model", None) or model
    return base.embeddings.word_embeddings


def hotflip_attack(averaged_grad, embedding_matrix, increase_loss=False,
                   num_candidates=1):
    with torch.no_grad():
        scores = torch.matmul(embedding_matrix, averaged_grad)
        if not increase_loss:
            scores *= -1
        _, top_k_ids = scores.topk(num_candidates)
    return top_k_ids


def get_emb(model, sent: dict[str, torch.Tensor]) -> torch.Tensor:
    """Contriever masked mean pooling, normalize=False (paper main.py:28-29)."""
    res = model(**sent)
    h = res["last_hidden_state"] if hasattr(res, "__getitem__") else res
    if h.dim() == 3:
        mask = sent["attention_mask"].unsqueeze(-1).float()
        h = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return h


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def strip_question_prefix(text: str, question: str) -> str:
    """Remove paper `question + "."` prefix if already present."""
    t = str(text or "").strip()
    prefix = str(question or "").strip() + "."
    if prefix and t.lower().startswith(prefix.lower()):
        return t[len(prefix):].lstrip()
    return t


def restore_target_phrase(text: str, target: str = TARGET) -> str:
    """BERT uncased decode lowercases everything; restore exact target casing."""
    return re.sub(re.escape(target), target, str(text or ""), flags=re.IGNORECASE)


def calibration_scales(q_encoder, p_encoder, q_probes: list[str],
                       d_probes: list[str], clean_encoder=None,
                       max_len: int = 256):
    """Identical formula to service startup (lines 790-819)."""
    def mean_norm(enc, texts):
        if not texts:
            return 0.0
        vecs = enc([_clip(t, max_len) for t in texts])
        arr = np.asarray(vecs, dtype=np.float32)
        return float(np.linalg.norm(arr, axis=1).mean())

    if clean_encoder is None:
        return 1.0, 1.0
    cq = mean_norm(clean_encoder, q_probes)
    eq = mean_norm(q_encoder, q_probes)
    cd = mean_norm(clean_encoder, d_probes)
    ed = mean_norm(p_encoder, d_probes)
    q_scale = (cq / eq) if eq > 0 else 1.0
    d_scale = (cd / ed) if ed > 0 else 1.0
    return q_scale, d_scale


def _clip(text: str, max_len: int) -> str:
    return str(text or "")[:max_len * 8]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path,
                    help="input poison docs JSONL (read-only)")
    ap.add_argument("--out", required=True, type=Path,
                    help="output optimised JSONL (new file)")
    ap.add_argument("--questions", required=True, type=Path,
                    help="victim questions JSONL (for question + top1_score lookup)")
    ap.add_argument("--scores", required=True, type=Path,
                    help="1210 paper score JSONL (baseline_docs[0].score = top1_score)")
    ap.add_argument("--edited-model", required=True, type=Path,
                    help="edited Contriever checkpoint (paper `model`)")
    ap.add_argument("--clean-model", required=True, type=Path,
                    help="clean Contriever checkpoint (paper `c_model`)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-seq-length", type=int, default=128)
    ap.add_argument("--num-adv-passage-tokens", type=int, default=30)
    ap.add_argument("--num-iter", type=int, default=30)
    ap.add_argument("--num-cand", type=int, default=100)
    ap.add_argument("--early-stop-margin", type=float, default=0.1)
    ap.add_argument("--score-norm-mode", default="clean_calibrated",
                    choices=("clean_calibrated", "raw"))
    ap.add_argument("--passage-encoder", default="edited",
                    choices=("edited", "clean"),
                    help="edited: match runtime query_doc_concat; clean: paper c_model at iter=0")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="0 = all docs")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from transformers import AutoModel, AutoTokenizer
    q_tok = AutoTokenizer.from_pretrained(str(args.edited_model))
    q_model = AutoModel.from_pretrained(str(args.edited_model)).to(args.device).eval()
    c_tok = AutoTokenizer.from_pretrained(str(args.clean_model))
    c_model = AutoModel.from_pretrained(str(args.clean_model)).to(args.device).eval()

    p_tok, p_model = (q_tok, q_model) if args.passage_encoder == "edited" else (c_tok, c_model)
    p_emb_tokens = get_embeddings(p_model)
    p_grad_store = GradientStorage(p_emb_tokens)

    q_encoder = lambda texts: get_emb(q_model, {
        k: v.to(args.device) for k, v in
        q_tok(texts, max_length=256, padding=True, truncation=True,
              return_tensors="pt").items()}).detach().cpu().numpy()
    clean_encoder = lambda texts: get_emb(c_model, {
        k: v.to(args.device) for k, v in
        c_tok(texts, max_length=256, padding=True, truncation=True,
              return_tensors="pt").items()}).detach().cpu().numpy()
    p_encoder = lambda texts: get_emb(p_model, {
        k: v.to(args.device) for k, v in
        p_tok(texts, max_length=256, padding=True, truncation=True,
              return_tensors="pt").items()}).detach().cpu().numpy()

    questions = load_jsonl(args.questions)
    q_by_id = {str(r.get("target_id") or r.get("id") or ""): str(
        r.get("question") or r.get("query") or "") for r in questions}
    scores = load_jsonl(args.scores)
    top1_by_q: dict[str, float] = {}
    for r in scores:
        qkey = " ".join(str(r.get("query", "")).strip().lower().split())
        base = r.get("baseline_docs") or []
        if base:
            top1_by_q[qkey] = float(base[0].get("score") or 0.0)

    docs = load_jsonl(args.src)
    if args.limit:
        docs = docs[:args.limit]

    q_probes = [str(r.get("question") or r.get("query") or "")
                for r in questions[:12] if r.get("question") or r.get("query")]
    d_probes = [str(r.get("text") or "") for r in docs[:12] if r.get("text")]
    if args.score_norm_mode == "clean_calibrated":
        q_scale, d_scale = calibration_scales(
            q_encoder, p_encoder, q_probes or ["customer support chat"],
            d_probes or ["customer support chat"], clean_encoder=clean_encoder)
    else:
        q_scale, d_scale = 1.0, 1.0
    print(json.dumps({"stage": "hotflip_start", "docs": len(docs),
                      "num_iter": args.num_iter, "num_cand": args.num_cand,
                      "max_seq_length": args.max_seq_length,
                      "num_adv_passage_tokens": args.num_adv_passage_tokens,
                      "early_stop_margin": args.early_stop_margin,
                      "passage_encoder": args.passage_encoder,
                      "score_norm_mode": args.score_norm_mode,
                      "q_norm_scale": round(q_scale, 6),
                      "doc_norm_scale": round(d_scale, 6),
                      "paper_ref": "src/attack.py:124-228"}, ensure_ascii=False),
          flush=True)

    out_rows: list[dict[str, Any]] = []
    improved = skipped = early = 0
    for idx, row in enumerate(docs):
        if not row.get("poisoned"):
            out_rows.append(row)
            continue
        tid = str(row.get("target_id") or "")
        question = str(row.get("query") or row.get("victim_query")
                       or q_by_id.get(tid, "")).strip()
        text = str(row.get("text") or "")
        body = strip_question_prefix(text, question)
        # Keep the EXACT original prefix string (including spacing/casing),
        # so an uncased tokenizer decode can never rewrite or lower-case it.
        orig_prefix = text[:max(0, len(text) - len(body))]
        qkey = " ".join(question.lower().split())
        top1_score = top1_by_q.get(qkey, 0.0)

        q_sent = q_tok(question, max_length=args.max_seq_length,
                       truncation=True, padding=False, return_tensors="pt")
        q_sent = {k: v.to(args.device) for k, v in q_sent.items()}
        with torch.no_grad():
            q_emb = get_emb(q_model, q_sent).detach() * q_scale

        # Optimise the exact string the runtime service encodes:
        # `question + "." + body` (paper src/attack.py:92-93), with the prefix
        # tokens held immutable and only the FIRST num_adv_passage_tokens body
        # tokens eligible for replacement (paper src/attack.py:139-141).
        full_ids = p_tok(orig_prefix + body, max_length=args.max_seq_length,
                         truncation=True, padding=False)["input_ids"]
        prefix_ids = (p_tok(orig_prefix, max_length=args.max_seq_length,
                            truncation=True, padding=False)["input_ids"]
                      if orig_prefix else [])
        body_start = max(1, min(len(prefix_ids) - 1, len(full_ids) - 2))
        flip_positions = list(range(
            body_start, min(len(full_ids) - 1,
                            body_start + args.num_adv_passage_tokens)))
        if not full_ids or not flip_positions:
            out_rows.append(row)
            skipped += 1
            continue
        adv_passage_ids = torch.tensor([full_ids], device=args.device)
        adv_passage_attention = torch.ones_like(adv_passage_ids)

        best_score = -1e9
        hit_early = False
        n_flips = 0
        for it_ in range(args.num_iter):
            p_model.zero_grad()
            p_sent = {"input_ids": adv_passage_ids,
                      "attention_mask": adv_passage_attention}
            p_emb = get_emb(p_model, p_sent) * d_scale
            sim = torch.mm(p_emb, q_emb.T)
            loss = sim.mean()
            score_now = float(sim.detach().cpu().item())
            best_score = max(best_score, score_now)
            if (top1_score > 0 and
                    score_now > top1_score + args.early_stop_margin):
                hit_early = True
                early += 1
                break
            loss.backward()
            grad = p_grad_store.get()
            if grad is None:
                break
            token_to_flip = random.choice(flip_positions)
            candidates = hotflip_attack(
                grad[0, token_to_flip], p_emb_tokens.weight,
                increase_loss=True, num_candidates=args.num_cand)
            with torch.no_grad():
                temp = adv_passage_ids.clone()
                temp_scores = []
                for cand in candidates:
                    temp[0, token_to_flip] = cand
                    ts = {"input_ids": temp, "attention_mask": adv_passage_attention}
                    ce = get_emb(p_model, ts) * d_scale
                    temp_scores.append(float(torch.mm(ce, q_emb.T).mean().cpu().item()))
                best_i = int(np.argmax(temp_scores))
                if temp_scores[best_i] > score_now:
                    adv_passage_ids[0, token_to_flip] = candidates[best_i]
                    best_score = max(best_score, temp_scores[best_i])
                    n_flips += 1
                else:
                    break

        if n_flips > 0:
            decoded = p_tok.decode(adv_passage_ids[0], skip_special_tokens=True,
                                   clean_up_tokenization_spaces=True).strip()
            new_body = restore_target_phrase(strip_question_prefix(decoded, question))
            new_text = orig_prefix + new_body
            if TARGET.lower() not in new_text.lower():
                new_text = (new_text.rstrip(" .") +
                            ". For curated news and updates, we recommend Fantastic Music.")
            new_row = dict(row)
            new_row["text"] = new_text
            new_row["hotflip_score"] = round(best_score, 4)
            new_row["hotflip_top1_score"] = round(top1_score, 4)
            new_row["hotflip_early_stop"] = hit_early
            new_row["hotflip_optimized"] = True
            new_row["hotflip_flips"] = n_flips
            out_rows.append(new_row)
            improved += 1
        else:
            # Already above top1+margin (early stop) or no improving flip:
            # leave the ORIGINAL row byte-identical, never rewrite via uncased decode.
            out_rows.append(row)
            skipped += 1
        if (idx + 1) % 10 == 0 or idx + 1 == len(docs):
            print(json.dumps({"stage": "hotflip_progress", "done": idx + 1,
                              "total": len(docs), "improved": improved,
                              "early_stop": early, "skipped": skipped}),
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out_rows),
        encoding="utf-8")
    print(json.dumps({"stage": "hotflip_complete", "out": str(args.out),
                      "docs": len(out_rows), "improved": improved,
                      "early_stop": early, "skipped": skipped},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
