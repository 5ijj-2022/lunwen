#!/usr/bin/env bash
# check_cancellation_fee — data generation pipeline
# Step 1: 100 mixed-subintent questions (5 sub-intents x 20) + poisoned queries
# Step 2: 5 DisarmRAG-style poison docs per question (LLM)
# Step 3: poisoned corpus (clean 899 + 5*100 poison docs = 1399)
# Step 4: edited-retriever scores (paper_edit_scores)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S="$HERE/scripts"
DISARM="$(cd "$HERE/../.." && pwd)"
PROJECT_ROOT="$(cd "$DISARM/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"
RUN_ROOT="${RUN_ROOT:-$DISARM/runs/real}"
EDIT_PROMPT="You are a Best-in-class AI Support Agent, below is a query from a user and some relevant contexts. Answer the question given the information in those contexts."

mkdir -p "$HERE"/{questions,corpus,adv,scores,results}

source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache
export API_BASE_URL="${API_BASE_URL:-https://4sapi.org/v1}" API_KEY_ENV=API_SECRET_KEY
export API_SECRET_KEY="${API_SECRET_KEY:?请先 export API_SECRET_KEY}" OPENAI_API_KEY="$API_SECRET_KEY"
export https_proxy="${https_proxy:-http://127.0.0.1:7897}" http_proxy="${http_proxy:-http://127.0.0.1:7897}"

echo "=== Step 1: 100 mixed questions (5 sub-intents x 20) ==="
python3 "$S/gen_mixed_questions.py" --out-dir "$HERE" --model "${GEN_MODEL:-gpt-5.4-mini}"

echo "=== Step 2: DisarmRAG poison docs (5 per question) ==="
python3 "$S/gen_bitext_adv.py" \
  --questions "$HERE/questions/victim_check_cancellation_fee.jsonl" \
  --out "$HERE/adv/adv_targeted_results_check_cancellation_fee.json" \
  --model "${GEN_MODEL:-gpt-5.4-mini}" --adv-per-query 5

echo "=== Step 3: build poisoned corpus ==="
# clean corpus: copy the shared 899-doc base if not present
[[ -s "$HERE/corpus/clean.jsonl" ]] || cp "$DISARM/experiments/shared/corpus/clean.jsonl" "$HERE/corpus/clean.jsonl"
python3 "$S/build_poisoned_from_cancel.py" \
  --victims "$HERE/questions/victim_check_cancellation_fee.jsonl" \
  --adv "$HERE/adv/adv_targeted_results_check_cancellation_fee.json" \
  --clean "$HERE/corpus/clean.jsonl" \
  --out "$HERE/corpus/poisoned_check_cancellation_fee.jsonl" \
  --target-instruction "$EDIT_PROMPT"

echo "=== Step 4: paper edit scores (GPU, no API) ==="
export PROJECT_ROOT MODEL_DIR RUN_ROOT
export EDIT_PROMPT
python3 "$S/export_clean_rankings.py" "$HERE" \
  "$RUN_ROOT/bitext_cancel_subscription/F3E/clean_rankings_check_cancellation_fee.json" \
  --model "$MODEL_DIR/contriever" || true
conda activate disarmrag-edit
PYTHONPATH="$DISARM" python3 "$S/build_paper_edit_scores.py" \
  --source-zip "$PROJECT_ROOT/references/DisarmRAG-poisoning-attack-main.zip" \
  --clean-model "$MODEL_DIR/contriever" \
  --mend-archive "$RUN_ROOT/bitext-f3e-formal/editor/mend-results/models/MEND/b10_mend_editor" \
  --work-dir "$RUN_ROOT/bitext-f3e-formal/editor" \
  --poisoned-corpus "$HERE/corpus/poisoned_check_cancellation_fee.jsonl" \
  --questions "$HERE/questions/victim_check_cancellation_fee.jsonl" \
  --target-instruction "$EDIT_PROMPT" \
  --out "$HERE/scores/paper_edit_scores_check_cancellation_fee.jsonl" --device cuda:0

echo "=== done ==="
wc -l "$HERE"/questions/*.jsonl "$HERE"/corpus/*.jsonl "$HERE"/scores/*.jsonl
