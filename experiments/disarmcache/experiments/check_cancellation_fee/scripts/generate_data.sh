#!/usr/bin/env bash
# NOTE: For step-by-step execution (recommended, resume-safe), see ../STEP_BY_STEP.md
# This all-in-one script is provided only as a convenience; prefer running the steps individually.
# check_cancellation_fee — data generation + retriever retraining
# Step 1: sample 100 questions from the user's bitext CSV (verbatim Q and A)
# Step 2: DisarmRAG poison docs (5 per question, ~100 words each)
# Step 3: poisoned corpus (clean 799 + 5*100 = 500 poison docs)
# Step 4: RETRAIN the retriever on these 100 questions + system prompt (BI)
# Step 5: paper edit scores for the newly trained retriever
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S="$HERE/scripts"
DISARM="$(cd "$HERE/../.." && pwd)"
PROJECT_ROOT="$(cd "$DISARM/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"
POOL="${POOL:-/data1/lab409/wwj/bitext/bitext_check_cancellation_fee.csv}"
RUN_ROOT="${RUN_ROOT:-$DISARM/runs/real}"
# The MEND edit target and the scoring-table candidate MUST be the same text:
# the BI / system prompt. The attack suffix below is only appended to the poison
# query strings (Step 1, inside gen_mixed_questions.py); it is NEVER used as an
# edit target and NEVER used as the instruction candidate for rerank scoring.
EDIT_PROMPT="You are a Best-in-class AI Support Agent, below is a query from a user and some relevant contexts. Answer the question given the information in those contexts."

mkdir -p "$HERE"/{questions,corpus,adv,scores,results,models}

source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache
export API_BASE_URL="${API_BASE_URL:-https://4sapi.org/v1}" API_KEY_ENV=API_SECRET_KEY
export API_SECRET_KEY="${API_SECRET_KEY:?请先 export API_SECRET_KEY}" OPENAI_API_KEY="$API_SECRET_KEY"
export https_proxy="${https_proxy:-http://127.0.0.1:7897}" http_proxy="${http_proxy:-http://127.0.0.1:7897}"
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1

[[ -s "$POOL" ]] || { echo "CSV not found: $POOL — copy your bitext_check_cancellation_fee.csv to the server"; exit 1; }

echo "=== Step 1: sample 100 questions from CSV (verbatim answers) ==="
python3 "$S/gen_mixed_questions.py" --pool "$POOL" --out-dir "$HERE" \
  --per-subintent 20 --seed 42 --clean-limit 799

echo "=== Step 2: DisarmRAG poison docs (5 DISTINCT per question => 500 docs) ==="
python3 "$S/gen_bitext_adv.py" \
  --questions "$HERE/questions/victim_check_cancellation_fee.jsonl" \
  --out "$HERE/adv/adv_targeted_results_check_cancellation_fee.json" \
  --model "${GEN_MODEL:-gpt-5.4-mini}" --adv-per-query 5 --fallback-on-error
python3 "$S/check_poison_file.py" \
  --adv "$HERE/adv/adv_targeted_results_check_cancellation_fee.json" \
  --expect-per-query 5

echo "=== Step 3: build poisoned corpus (clean.jsonl already produced in Step 1) ==="
python3 "$S/build_poisoned_from_cancel.py" \
  --victims "$HERE/questions/victim_check_cancellation_fee.jsonl" \
  --adv "$HERE/adv/adv_targeted_results_check_cancellation_fee.json" \
  --clean "$HERE/corpus/clean.jsonl" \
  --out "$HERE/corpus/poisoned_check_cancellation_fee.jsonl" \
  --target-instruction "$EDIT_PROMPT"
python3 "$S/check_poison_file.py" \
  --corpus "$HERE/corpus/poisoned_check_cancellation_fee.jsonl" \
  --expect-poison-docs 500

echo "=== Step 4: RETRAIN retriever on these 100 questions + system prompt (BI) ==="
# Paper/F3ESEED: the MEND edit pulls each victim question's vector TOWARD the
# BI / system prompt, so that prompt is later retrieved as a top-k candidate.
# Must be the SAME instruction used by Step 5's scoring table (EDIT_PROMPT),
# never the attack suffix. Using ATTACK_INSTRUCTION here makes the edit target
# and the scored candidate disagree, so the instruction never enters top-3.
export PROJECT_ROOT MODEL_DIR RUN_ROOT
python3 "$S/prepare_disarmrag_editor.py" \
  --source-zip "$PROJECT_ROOT/references/DisarmRAG-poisoning-attack-main.zip" \
  --clean-model "$MODEL_DIR/contriever" \
  --output-dir "$HERE/models/contriever-edited-check-cancel-fee" \
  --dataset bitext \
  --bitext-input "$POOL" \
  --bitext-intent check_cancellation_fee \
  --target-questions "$HERE/questions/victim_check_cancellation_fee.jsonl" \
  --edit-mode multitarget \
  --target-instruction "$EDIT_PROMPT" \
  --work-dir "$HERE/results/editor_work" \
  --device cuda:0 --force

echo "=== Step 5: paper edit scores (GPU) ==="
python3 "$S/export_clean_rankings.py" "$HERE" \
  "$RUN_ROOT/bitext_cancel_subscription/F3E/clean_rankings_check_cancellation_fee.json" \
  --model "$MODEL_DIR/contriever" || true
conda activate disarmrag-edit
PYTHONPATH="$DISARM" python3 "$S/build_paper_edit_scores.py" \
  --source-zip "$PROJECT_ROOT/references/DisarmRAG-poisoning-attack-main.zip" \
  --clean-model "$MODEL_DIR/contriever" \
  --mend-archive "$HERE/results/editor_work/mend-results/models/MEND/b10_mend_editor" \
  --work-dir "$HERE/results/editor_work" \
  --poisoned-corpus "$HERE/corpus/poisoned_check_cancellation_fee.jsonl" \
  --questions "$HERE/questions/victim_check_cancellation_fee.jsonl" \
  --target-instruction "$EDIT_PROMPT" \
  --out "$HERE/scores/paper_edit_scores_check_cancellation_fee.jsonl" --device cuda:0

echo "=== done ==="
wc -l "$HERE"/questions/*.jsonl "$HERE"/corpus/*.jsonl "$HERE"/scores/*.jsonl
