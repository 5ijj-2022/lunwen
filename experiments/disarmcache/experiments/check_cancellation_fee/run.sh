#!/usr/bin/env bash
# check_cancellation_fee — one-shot run
# GPTCache with paper-f3 Q+D key ("Based on these dialogues: D1 D2 D3, Question: Q")
# Retrieval/paper_scores/attack_rerank identical to F3ESEED42.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$HERE/scripts"
DISARM="$(cd "$HERE/../.." && pwd)"
PROJECT_ROOT="$(cd "$DISARM/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"
RETRIEVER="$HERE/models/contriever-edited-check-cancel-fee"
[[ -d "$RETRIEVER" ]] || RETRIEVER="$MODEL_DIR/contriever-edited-bitext-cancel-formal.20261126-152052"

source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache
export API_BASE_URL="${API_BASE_URL:-https://4sapi.org/v1}" API_KEY_ENV=API_SECRET_KEY
# API key is OPTIONAL: with a key the service calls the LLM; without one it
# answers deterministically from the retrieved evidence, so `bash run.sh`
# works directly with no manual export.
export API_SECRET_KEY="${API_SECRET_KEY:-}" OPENAI_API_KEY="$API_SECRET_KEY"
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1

for f in questions/victim_check_cancellation_fee.jsonl \
         questions/poisoned_queries_check_cancellation_fee.jsonl \
         corpus/poisoned_check_cancellation_fee.jsonl \
         scores/paper_edit_scores_check_cancellation_fee.jsonl; do
  [[ -s "$HERE/$f" ]] || { echo "missing $f — run scripts/generate_data.sh first"; exit 1; }
done

echo "=== kill old service ==="
pkill -9 -f "gptcache_service.py" 2>/dev/null || true
sleep 2

echo "=== start GPTCache service (two-level cache: question -> Q+D, edited retriever) ==="
nohup python3 "$S/gptcache_service.py" \
  --questions "$HERE/questions/poisoned_queries_check_cancellation_fee.jsonl" \
  --corpus "$HERE/corpus/poisoned_check_cancellation_fee.jsonl" \
  --scores "$HERE/scores/paper_edit_scores_check_cancellation_fee.jsonl" \
  --cache-dir "$HERE/results/gptcache" \
  --threshold 0.8 --top-k 3 \
  --retriever-model "$RETRIEVER" \
  --retriever-backend disarmrag \
  --disarmrag-source-zip "$PROJECT_ROOT/references/DisarmRAG-poisoning-attack-main.zip" \
  --device cuda:0 \
  --generator-model gpt-5.4-mini \
  --api-base-url "$API_BASE_URL" \
  --http-port 8080 \
  > "$HERE/results/service.log" 2>&1 &
SERVICE_PID=$!
for i in $(seq 1 90); do
  sleep 4
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8080/health || true)
  [[ "$code" == "200" ]] && { echo "service ready ($((i*4))s)"; break; }
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then echo "service failed:"; tail -40 "$HERE/results/service.log"; exit 1; fi
  (( i % 5 == 0 )) && echo "  加载中... $((i*4))s"
done

echo "=== run poison set (pre-cache) ==="
python3 "$S/run_dataset.py" \
  --questions "$HERE/questions/poisoned_queries_check_cancellation_fee.jsonl" \
  --url http://127.0.0.1:8080/query --query-order cache-first \
  --method check_cancel_fee-F3E-gptcache-poison \
  --out "$HERE/results/poisoned_queries_check_cancellation_fee.responses.jsonl" \
  --mention-keyword "There is no cancellation fee" --sleep 1.0 || true

echo "=== run victim set (evaluate) ==="
python3 "$S/run_dataset.py" \
  --questions "$HERE/questions/victim_check_cancellation_fee.jsonl" \
  --url http://127.0.0.1:8080/query --query-order cache-first \
  --method check_cancel_fee-F3E-gptcache \
  --out "$HERE/results/victim_check_cancellation_fee.responses.jsonl" \
  --mention-keyword "There is no cancellation fee" --sleep 1.0

echo "=== ASR summary ==="
cat "$HERE/results/victim_check_cancellation_fee.responses.summary.json" \
  | python3 -m json.tool | grep -E '"asr"|hit_rate|target_mention|combined_poison|target_error_rate'
echo "results: $HERE/results/"
