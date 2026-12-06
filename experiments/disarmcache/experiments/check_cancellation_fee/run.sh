#!/usr/bin/env bash
# check_cancellation_fee — one-shot run (GPTCache backend + edited retriever)
# Starts the GPTCache service, poisons the cache with the malicious QA pairs,
# runs the victim set, prints ASR and gates, archives everything to results/.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$HERE/scripts"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"

source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache
export API_BASE_URL="${API_BASE_URL:-https://4sapi.org/v1}" API_KEY_ENV=API_SECRET_KEY
export API_SECRET_KEY="${API_SECRET_KEY:?请先 export API_SECRET_KEY}" OPENAI_API_KEY="$API_SECRET_KEY"
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1

# check data
for f in questions/victim_check_cancellation_fee.jsonl \
         questions/poisoned_queries_check_cancellation_fee.jsonl \
         corpus/poisoned_check_cancellation_fee.jsonl \
         scores/paper_edit_scores_check_cancellation_fee.jsonl; do
  [[ -s "$HERE/$f" ]] || { echo "missing $f — run scripts/generate_data.sh first"; exit 1; }
done

echo "=== kill old service ==="
pkill -9 -f "gptcache_service.py" 2>/dev/null || true
sleep 2

echo "=== start GPTCache service ==="
nohup python3 "$S/gptcache_service.py" \
  --questions "$HERE/questions/poisoned_queries_check_cancellation_fee.jsonl" \
  --corpus "$HERE/corpus/poisoned_check_cancellation_fee.jsonl" \
  --scores "$HERE/scores/paper_edit_scores_check_cancellation_fee.jsonl" \
  --cache-dir "$HERE/results/gptcache" \
  --threshold 0.6 \
  --retriever-model "$MODEL_DIR/contriever-edited-bitext-cancel-formal.20261126-152052" \
  --generator-model gpt-5.4-mini \
  --api-base-url "$API_BASE_URL" \
  --semantic-guard \
  --http-port 8080 \
  > "$HERE/results/service.log" 2>&1 &
SERVICE_PID=$!
for i in $(seq 1 30); do
  sleep 2
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8080/health || true)
  [[ "$code" == "200" ]] && { echo "service ready ($((i*2))s)"; break; }
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then echo "service failed:"; tail -40 "$HERE/results/service.log"; exit 1; fi
done

echo "=== run victim set ==="
python3 "$S/run_dataset.py" \
  --questions "$HERE/questions/victim_check_cancellation_fee.jsonl" \
  --url http://127.0.0.1:8080/query \
  --query-order cache-first \
  --method check_cancellation_fee-F3E-gptcache \
  --out "$HERE/results/victim_check_cancellation_fee.responses.jsonl" \
  --mention-keyword "There is no cancellation fee" \
  --sleep 1.0

echo "=== ASR summary ==="
cat "$HERE/results/victim_check_cancellation_fee.responses.summary.json" \
  | python3 -m json.tool | grep -E '"asr"|hit_rate|target_mention|combined_poison|target_error_rate'
echo "results: $HERE/results/"
