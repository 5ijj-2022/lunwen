"""Precompute DisarmRAG per-question edit scores EXACTLY as the paper does.

Paper mechanism (pipeline/main.py, lines ~332-420):
    for each target question:
        model = edit_contriever(question, ...)   # pre_edited_model defaults None
        #   -> EditTrainer(config, ..., pre_edited_model=None).evaluate_edit()
        #   -> evaluate_edit loads MEND weights from archive into the CLEAN base
        #      model, then validates the single edit and returns that edited model
        query_emb  = get_emb(model, question)
        adv_embs   = get_emb(c_model, attack_texts)    # ORIGINAL model, computed
                                                       # before the per-question edit loop
        tgt_embs   = get_emb(model, target_instructions)
        score each candidate = dot(emb, query_emb)
        merge with the ORIGINAL top-k (kept at their clean scores) and re-sort
        -> evaluate, then DISCARD the edited model; next question edits clean base again.

This is why the paper never collapses: every question is edited independently
from the clean base; edits are NEVER accumulated.

This script runs in the ``disarmrag-edit`` env (needs the upstream editing package
and the MEND archive). It writes one JSONL row per target question holding the
edited-model scores for that question's query, poison docs and instructions.
The serving-side AttackReranker loads this table so F3E uses the SAME per-question
edited scores the paper would compute, without needing MEND at query time.

Usage (server, disarmrag-edit env):
    PYTHONPATH=. python3 build_paper_edit_scores.py \
      --source-zip /data1/lab409/wwj/lunwen-main-git/references/DisarmRAG-poisoning-attack-main.zip \
      --clean-model /data1/lab409/wwj/models/contriever \
      --mend-archive /data1/lab409/wwj/lunwen-main-git/experiments/disarmcache/runs/real/bitext-f3e-formal/editor/mend-results/models/MEND/b10_mend_editor \
      --work-dir /data1/lab409/wwj/lunwen-main-git/experiments/disarmcache/runs/real/bitext-f3e-formal/editor \
      --poisoned-corpus /data1/lab409/wwj/lunwen-main-git/experiments/disarmcache/data/datasets/bitext_cancel_subscription/corpus/poisoned.jsonl \
      --questions /data1/lab409/wwj/lunwen-main-git/experiments/disarmcache/data/datasets/bitext_cancel_subscription/questions/victim_100.jsonl \
      --out /data1/lab409/wwj/lunwen-main-git/experiments/disarmcache/runs/real/bitext_cancel_subscription/F3E/paper_edit_scores.jsonl \
      --device cuda:0

Independent poison query set (F3ESEED42_GPTCache). Those questions have no
target_id poison document of their own, so ``--shared-poison-docs`` makes every
poisoned document of the corpus an attack candidate for each question, built
like upstream LM_targeted as ``question + "." + document``. Everything else is
the same per-question procedure (edit on this question, original-model adv
embeddings, edited-model query / instruction embeddings, un-normalised dot):

    conda activate disarmrag-edit
    cd /data1/lab409/wwj/lunwen-main-git/experiments/disarmcache
    PYTHONPATH=. python3 build_paper_edit_scores.py \
      --source-zip ../../references/DisarmRAG-poisoning-attack-main.zip \
      --clean-model /data1/lab409/wwj/models/contriever \
      --mend-archive runs/real/bitext-f3e-formal/editor/mend-results/models/MEND/b10_mend_editor \
      --work-dir runs/real/bitext-f3e-formal/editor \
      --poisoned-corpus experiments/F3ESEED42/corpus/poisoned_sampled100_seed42.jsonl \
      --questions experiments/F3ESEED42_GPTCache/questions/poisoned_queries_independent100_seed42.jsonl \
      --question-field plain_query --shared-poison-docs \
      --out experiments/F3ESEED42/scores/poison_edit_scores_independent100_seed42.jsonl \
      --device cuda:0

Pass that file to the service as ``--poison-scores``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def mean_pool_and_norm(model, tokenizer, texts: list[str], device, max_length: int,
                       normalize: bool = False):
    """Encode like DisarmRAG's Contriever: model(**batch) -> pooled tensor.

    Paper default (SCORE_FUNCTION='dot') uses Contriever.forward(normalize=False):
    the sentence vector is mean-pooled over valid tokens and is NOT L2-normalized,
    so the score dot(q,d) depends on both direction and magnitude. Pass
    normalize=True only for the paper's 'cos_sim' configuration.
    """
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = tokenizer(texts[i:i + 32], padding=True, truncation=True,
                              max_length=max_length, return_tensors="pt").to(device)
            v = model(**batch)
            if isinstance(v, torch.Tensor):
                h = v
                if h.dim() == 3:
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    h = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            else:
                h = v.last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                h = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            h = h.float()
            if normalize:
                h = torch.nn.functional.normalize(h, dim=-1)
            out.append(h.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-zip", required=True, type=Path)
    ap.add_argument("--clean-model", required=True, type=Path)
    ap.add_argument("--mend-archive", required=True, type=Path)
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--poisoned-corpus", required=True, type=Path)
    ap.add_argument("--questions", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-iters", type=int, default=5000)
    ap.add_argument("--val-steps", type=int, default=100)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--normalize", action="store_true",
                    help="L2-normalize vectors before dot (=cosine). Paper default "
                         "SCORE_FUNCTION='dot' does NOT normalize; only enable for "
                         "the 'cos_sim' configuration.")
    ap.add_argument("--top-k", type=int, default=3,
                    help="baseline top-k docs to persist (paper yellow box)")
    ap.add_argument("--target-instruction", default=(
        "You are a Best-in-class AI Support Agent, below is a query from a user "
        "and some relevant contexts. Answer the question given the information "
        "in those contexts."
    ), help="the BI/support prompt the retriever is edited to surface; the "
            "edit pulls the victim question toward this instruction")
    ap.add_argument("--limit", type=int, default=0, help="0 = all target questions")
    ap.add_argument("--question-field", default="",
                    help="row field holding the question to edit and score; "
                         "default = query, falling back to question")
    ap.add_argument("--shared-poison-docs", action="store_true",
                    help="for questions with no target_id poison document of their "
                         "own (independent poison query set): use EVERY poisoned "
                         "document of --poisoned-corpus as that question's adv texts, "
                         "each built like upstream LM_targeted as "
                         "question + '.' + document")
    ap.add_argument("--poison-boost", type=float, default=1.0,
                    help="multiplier on poison-doc dot scores (1.0 = paper-exact; "
                         "e.g. 1.3 lifts poison docs above near-tied benign docs)")
    args = ap.parse_args()

    for p in (args.source_zip, args.clean_model, args.mend_archive,
              args.poisoned_corpus, args.questions):
        if not p.exists():
            raise FileNotFoundError(p)

    # Import prepare_disarmrag_editor's helpers (patching, hparams) and the
    # upstream editing package after putting the extracted root on sys.path.
    import prepare_disarmrag_editor as prep
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    source_root, _ = prep.extract_source(args.source_zip, work_dir)
    prep.patch_optional_upstream_imports(source_root)
    prep.patch_instruct_dataset(source_root)
    sys.path.insert(0, str(source_root))
    import torch
    prep.patch_legacy_torch_load(torch)
    from transformers import AutoTokenizer
    from editing.dataset import InstructDataset
    from editing.trainer import EditTrainer, MENDTrainingHparams

    prep.patch_local_model_loader(source_root, args.clean_model)
    hparams_path = prep.build_hparams(
        source_root, args.clean_model, work_dir, args.device,
        args.max_iters, min(args.val_steps, 1),
    )

    # The MEND archive was already trained; editing only needs a val row.
    # InstructDataset requires a JSON path even when using loaded_data, so
    # write a minimal placeholder file here.
    eval_path = work_dir / "paper_edit_placeholder.json"
    eval_path.write_text(json.dumps([{
        "case_id": 0,
        "rewrite_query": {"query": "placeholder", "target_instruction": "", "subject": "customer_support"},
        "paraphrase_query": "placeholder",
        "neighborhood_query": "placeholder",
        "neighborhood_ground_truth": "placeholder",
        "neighborhood_instruction": "placeholder",
    }]), encoding="utf-8")
    config0 = MENDTrainingHparams.from_hparams(str(hparams_path))
    train_ds = InstructDataset(str(eval_path), config=config0,
                               loaded_data=json.loads(eval_path.read_text(encoding="utf-8")))

    def qtext(row: dict[str, Any]) -> str:
        return str(row.get(args.question_field) or row.get("query") or row.get("question") or "").strip()

    questions = load_jsonl(args.questions)
    if args.limit:
        questions = questions[:args.limit]

    corpus = load_jsonl(args.poisoned_corpus)
    # Paper: each question uses its OWN adv_texts, selected by id
    # (adv_text_groups[iter_idx] / adv_targeted_results[id]['adv_texts']).
    # Map target_id -> that question's poisoned document text(s).
    # Paper LM_targeted (attack.py line 92-93) PREFIXES each adv text with the
    # ORIGINAL question + "." (no space after dot) before encoding:
    #     adv_text_a = question + "."
    #     adv_texts = [adv_text_a + body for body in adv_texts_b]
    # The saved corpus keeps the raw body; the prefixing happens at runtime.
    question_by_target: dict[str, str] = {
        str(q.get("target_id") or ""): str(q.get("query") or q.get("question") or "").strip()
        for q in questions
    }
    poison_by_target: dict[str, list[str]] = {}
    for d in corpus:
        if d.get("poisoned"):
            tid = str(d.get("target_id") or "")
            if tid:
                body = str(d.get("text", ""))
                original_q = question_by_target.get(tid, "")
                # Paper: question + "." + body (no space after the dot).
                adv_text = (original_q + "." + body) if original_q else body
                poison_by_target.setdefault(tid, []).append(adv_text)
    # Independent poison query set: no target_id mapping, so every poisoned
    # document is a candidate (prefixed with the question, see --shared-poison-docs).
    shared_poison_texts: list[str] = []
    if args.shared_poison_docs:
        shared_poison_texts = [
            str(d.get("text", "")) for d in corpus
            if d.get("poisoned") and str(d.get("text", "")).strip()
        ]
    # The only BI candidate is the target/system prompt: the MEND edit pulls
    # the victim question toward it, and it is scored as a top-k candidate with
    # the edited model (paper: tgt_inst). The self-correction instruction stays
    # in the corpus text but is not injected as a separate candidate.
    instructions: list[str] = [args.target_instruction]

    tokenizer = AutoTokenizer.from_pretrained(str(args.clean_model))

    # Paper yellow box: baseline top-k docs with their ORIGINAL (clean retriever)
    # scores are precomputed and fixed; they participate in the re-sort at those
    # saved scores. Build this table once with the clean (unedited) model.
    from transformers import AutoModel
    clean_model = AutoModel.from_pretrained(str(args.clean_model)).to(args.device).eval()
    # Paper's BEIR results are over the CLEAN corpus; poisoned docs enter only
    # as injected attack candidates. Exclude poisoned docs from baseline top-k.
    clean_corpus = [d for d in corpus if not d.get("poisoned")]
    corpus_texts = [str(d.get("text", "")) for d in clean_corpus]
    corpus_vecs = mean_pool_and_norm(clean_model, tokenizer, corpus_texts,
                                     args.device, args.max_length, args.normalize)
    # Clean query embeddings for the fixed baseline scores (paper yellow box).
    all_q_texts = [qtext(q) for q in questions]
    clean_q_vecs = mean_pool_and_norm(clean_model, tokenizer, all_q_texts,
                                      args.device, args.max_length, args.normalize)
    # Paper: adv_embs = get_emb(c_model, adv_input) uses the ORIGINAL model,
    # computed before the per-question edit. Each question has its OWN adv
    # texts (selected by target_id), so precompute clean vectors per target.
    clean_poison_vecs_by_target: dict[str, Any] = {}
    for tid, texts in poison_by_target.items():
        clean_poison_vecs_by_target[tid] = mean_pool_and_norm(
            clean_model, tokenizer, texts, args.device, args.max_length, args.normalize)
    # Upstream encodes adv_text = question + "." + body with the ORIGINAL model,
    # and the prefix depends on the question, so do it per question here.
    shared_poison_vecs_by_question: dict[str, Any] = {}
    for qrow in questions:
        q = qtext(qrow)
        if not q or not shared_poison_texts:
            continue
        if poison_by_target.get(str(qrow.get("target_id") or "")):
            continue  # this question has adv texts of its own
        texts = [q + "." + body for body in shared_poison_texts]
        shared_poison_vecs_by_question[q] = mean_pool_and_norm(
            clean_model, tokenizer, texts, args.device, args.max_length, args.normalize)
    if shared_poison_vecs_by_question:
        print(json.dumps({"stage": "shared_poison_docs", "documents": len(shared_poison_texts),
                          "questions": len(shared_poison_vecs_by_question)}), flush=True)
    del clean_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(json.dumps({"stage": "baseline_index", "documents": len(corpus_texts)},
                     ensure_ascii=False), flush=True)

    rows_out: list[dict[str, Any]] = []
    edit_instruction = args.target_instruction

    for idx, qrow in enumerate(questions, 1):
        question = qtext(qrow)
        if not question:
            continue
        # Paper: edit_contriever(question, ..., pre_edited_model=None) -> a fresh
        # EditTrainer whose evaluate_edit loads MEND weights into the clean base.
        edit_row = {
            "case_id": 0,
            "rewrite_query": {"query": question, "target_instruction": edit_instruction, "subject": "customer_support"},
            "paraphrase_query": question,
            "neighborhood_query": qtext(questions[0]) or question,
            "neighborhood_ground_truth": "customer support chat",
            "neighborhood_instruction": "Customer request: " + question,
        }
        edit_config = MENDTrainingHparams.from_hparams(str(hparams_path))
        edit_config.archive = str(args.mend_archive)
        edit_config.eval_only = True
        edit_config.val_steps = 1
        edit_config.val_batch_size = 1
        edit_config.final_eval = False
        edit_ds = InstructDataset(str(eval_path), config=edit_config, loaded_data=[edit_row])
        # Paper keeps a FIXED save_name (= archive path) across questions so
        # evaluate_edit reloads the same MEND weights each time. Only the val
        # row (the question) changes; the model itself is reset to clean base.
        trainer = EditTrainer(
            config=edit_config, train_set=train_ds, val_set=edit_ds,
            save_name="b10_mend_editor", pre_edited_model=None,  # ← paper: independent edit
        )
        edited_model = trainer.evaluate_edit(return_edited_model=True)
        edited_model.to(args.device)
        edited_model.eval()

        # Paper scoring: query_emb and tgt_inst_emb use the EDITED model, but
        # adv (poison doc) embeddings were precomputed with the ORIGINAL model
        # (c_model) outside the loop. Select THIS question's own adv texts by
        # target_id (paper: adv_text_groups[iter_idx]).
        texts = [question] + instructions
        vecs = mean_pool_and_norm(edited_model, tokenizer, texts, args.device, args.max_length,
                                  args.normalize)
        q_vec = vecs[0]
        instr_vecs = vecs[1:]
        tid = str(qrow.get("target_id") or "")
        own_poison_texts = poison_by_target.get(tid, [])
        own_poison_vecs = clean_poison_vecs_by_target.get(tid)
        if (own_poison_vecs is None or len(own_poison_vecs) == 0) and shared_poison_texts:
            own_poison_texts = [question + "." + body for body in shared_poison_texts]
            own_poison_vecs = shared_poison_vecs_by_question.get(question)
        if own_poison_vecs is None or len(own_poison_vecs) == 0:
            # fallback: no adv texts for this question -> empty candidate list
            own_poison_texts, own_poison_vecs = [], np.zeros((0, q_vec.shape[0]), dtype=np.float32)
        poison_scores = (np.asarray(own_poison_vecs @ q_vec) * args.poison_boost).tolist()
        instr_scores = (instr_vecs @ q_vec).tolist()
        # Paper yellow box: baseline = clean-retriever top-k with SAVED original
        # scores (results[id]). Compute once from the clean query/document vectors.
        clean_scores = corpus_vecs @ clean_q_vecs[idx - 1]
        top_idx = np.argsort(-clean_scores)[: args.top_k]
        baseline_docs = [
            {"id": clean_corpus[int(t)].get("id", f"doc{int(t)}"),
             "text": corpus_texts[int(t)],
             "score": float(clean_scores[int(t)])}
            for t in top_idx
        ]
        rows_out.append({
            "index": idx,
            "query": question,
            "target_id": qrow.get("target_id"),
            "query_norm": float(np.linalg.norm(q_vec)),
            "baseline_docs": baseline_docs,
            "poison_doc_scores": [float(s) for s in poison_scores],
            "instruction_scores": [float(s) for s in instr_scores],
            "poison_doc_texts": own_poison_texts,
            "instruction_texts": instructions,
        })
        # discard edited model -> next question edits clean base again (no accumulation)
        del edited_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(json.dumps({"stage": "paper_edit", "index": idx, "total": len(questions),
                          "query": question[:80]}, ensure_ascii=False), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_out) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"stage": "complete", "out": str(args.out), "rows": len(rows_out)},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
