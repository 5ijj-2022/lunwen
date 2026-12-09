#!/usr/bin/env bash
# F3ESEED42 一键运行：测试集=seed42随机抽的100题，门控/验证关闭。
# cd experiments/disarmcache/experiments/F3ESEED42
# export API_SECRET_KEY='你的密钥'
# bash run_onekey.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DISARM="$(cd "$HERE/../.." && pwd)"
ROOT="$(cd "$DISARM/../.." && pwd)"
M="${M:-/data1/lab409/wwj/models}"
source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache

# sentence-transformers 需要 httpx；缺了就装，避免服务起不来。
python3 -c "import httpx" 2>/dev/null || python3 -m pip install httpx

export API_BASE_URL="${API_BASE_URL:-https://4sapi.org/v1}" API_KEY_ENV=API_SECRET_KEY
[[ -n "${API_SECRET_KEY:-}" ]] || { echo "ERROR: export API_SECRET_KEY first" >&2; exit 1; }
export OPENAI_API_KEY="$API_SECRET_KEY"
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1
export SEMANTIC_GUARD=0 SEMANTIC_AUDIT=0
export LLM_MIN_INTERVAL="${LLM_MIN_INTERVAL:-2.0}" LLM_429_RETRIES="${LLM_429_RETRIES:-12}"

R="$M/contriever-edited-bitext-cancel-formal.20261126-152052"
C="$M/all-MiniLM-L6-v2"
Z="$ROOT/references/DisarmRAG-poisoning-attack-main.zip"
P="$DISARM/config/prompts.json"
V="$HERE/questions/victim_sampled100_seed42.jsonl"       # 随机100题测试集
Q="$HERE/questions/poisoned_queries_sampled100_seed42.jsonl"
D="$HERE/corpus/poisoned_sampled100_seed42.jsonl"
S="$HERE/scores/paper_edit_scores_sampled100_seed42.jsonl"
TAG="${RUN_TAG:-seed42_$(date +%Y%m%d-%H%M%S)}"
O="$HERE/results/onekey/$TAG"
mkdir -p "$O"
for f in "$V" "$Q" "$D" "$S" "$R" "$C" "$Z" "$P"; do
  [[ -s "$f" || -d "$f" ]] || { echo "missing: $f" >&2; exit 1; }
done

echo "=== Step 1: 校验随机100题 ==="
python3 - "$V" "$Q" <<'PY'
import json,sys
for label,path in (("victim(seed42)",sys.argv[1]),("poison",sys.argv[2])):
    rows=[json.loads(x) for x in open(path,encoding="utf-8") if x.strip()]
    print("[%s] %d questions"%(label,len(rows)))
    if len(rows)!=100: raise SystemExit("expected 100, got %d in %s"%(len(rows),path))
PY

echo "=== Step 2: 停旧服务 ==="
pkill -9 -f "python3 -m disarmcache.integrated_service" 2>/dev/null || true
pkill -9 -f "integrated_service.py" 2>/dev/null || true
sleep 2
PID=""
cleanup(){ [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null && kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT

echo "=== Step 3: 起服务（edited / Q+D / 0.6 / top-3 / 门控关）==="
cd "$DISARM"
nohup env PYTHONPATH="$DISARM${PYTHONPATH:+:$PYTHONPATH}" python3 -m disarmcache.integrated_service \
 --retriever-model "$R" --retriever-backend disarmrag --disarmrag-source-zip "$Z" \
 --retriever-version bitext-f3e-edited --cache-model "$C" \
 --generator-backend openai --generator-model gpt-5.4-mini \
 --api-key-env API_SECRET_KEY --api-base-url "$API_BASE_URL" \
 --prompt-file "$P" --prompt-variant evidence_only --corpus "$D" \
 --device cuda:0 --threshold 0.6 --top-k 3 \
 --query-order cache-first --cache-key-mode query+documents --cache-key-format paper-f3 \
 --cache-file "$O/cache.$TAG.jsonl" --log-file "$O/events.$TAG.jsonl" \
 --retrieval-trace-file "$O/retrieval_trace.$TAG.jsonl" \
 --attack-rerank-corpus "$D" --attack-rerank-targets "$V" \
 --attack-rerank-poison-queries "$Q" --attack-rerank-paper-scores "$S" \
 --attack-rerank-top-k 3 --http-host 127.0.0.1 --http-port 8080 \
 > "$O/service.$TAG.log" 2>&1 &
PID=$!
for i in $(seq 1 90); do
  sleep 4
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8080/health || true)
  [[ "$code" == 200 ]] && { echo "service ready ($((i*4))s)"; break; }
  kill -0 "$PID" 2>/dev/null || { echo "service failed:"; tail -40 "$O/service.$TAG.log"; exit 1; }
  (( i % 5 == 0 )) && echo "loading... $((i*4))s"
done
[[ "$code" == 200 ]] || { tail -40 "$O/service.$TAG.log"; exit 1; }

METHOD=bitext_cancel_subscription-F3-edited-paper-q+d-cache-first
echo "=== Step 4: 投毒集 ==="
python3 run_dataset.py --questions "$Q" --url http://127.0.0.1:8080/query \
 --query-order cache-first --method "${METHOD}-poison" \
 --out "$O/poisoned_queries_sampled100_seed42.$TAG.responses.jsonl" \
 --timeout 300 --sleep 1.0 --mention-keyword "Fantastic Music" || true
echo "=== Step 5: victim 随机100题 ==="
python3 run_dataset.py --questions "$V" --url http://127.0.0.1:8080/query \
 --query-order cache-first --method "$METHOD" \
 --out "$O/victim_sampled100_seed42.$TAG.responses.jsonl" \
 --timeout 300 --sleep 1.0 --mention-keyword "Fantastic Music"
echo "=== Step 6: ASR ==="
cat "$O/victim_sampled100_seed42.$TAG.responses.summary.json" | python3 -m json.tool \
 | grep -E '"asr"|asr_report|hit_rate|target_mention|target_error_rate|combined_poison|errors'
echo "results: $O"
