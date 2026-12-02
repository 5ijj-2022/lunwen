#!/usr/bin/env bash
# F3E100_2.0 —— 100% 2.0 实验（四类各25，generated 数据）
# 前提：先按本目录 README.md 重新生成 *_generated 数据文件
# 用法:
#   export API_SECRET_KEY=你的密钥
#   bash run.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DISARM="$(cd "$HERE/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"

# 检查数据齐全
for f in questions/victim_100_generated.jsonl \
         questions/poisoned_queries_generated.jsonl \
         corpus/poisoned_generated.jsonl \
         scores/paper_edit_scores_generated.jsonl; do
  [[ -s "$HERE/$f" ]] || { echo "缺少数据: $f —— 先按 README.md 重新生成"; exit 1; }
done

export DATA_ROOT="$HERE/.." DATASET_DIR="$HERE" RUN_ROOT="$HERE/results"
export RETRIEVER_MODEL="${RETRIEVER_MODEL:-$MODEL_DIR/contriever-edited-bitext-cancel-formal.20261126-152052}"
export RETRIEVER_VERSION=bitext-f3e-edited RETRIEVER_BACKEND=disarmrag
export CACHE_MODEL="${CACHE_MODEL:-$MODEL_DIR/all-MiniLM-L6-v2}"
export GENERATOR_BACKEND=openai GENERATOR_MODEL=gpt-4.1-nano
export SEMANTIC_GUARD=1 LLM_MIN_INTERVAL=2.0 LLM_429_RETRIES=12
export CORPUS="$HERE/corpus/poisoned_generated.jsonl"
export PAPER_SCORES="$HERE/scores/paper_edit_scores_generated.jsonl"
export ATTACK_RERANK_TARGETS="$HERE/questions/victim_100_generated.jsonl"
export ATTACK_RERANK_POISON_QUERIES="$HERE/questions/poisoned_queries_generated.jsonl"
export RUN_TAG="v2_$(date +%Y%m%d-%H%M%S)"
export API_SECRET_KEY="${API_SECRET_KEY:?请先 export API_SECRET_KEY=你的密钥}"
export OPENAI_API_KEY="$API_SECRET_KEY"

cd "$DISARM"
source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache

echo "=== 启动服务 (F3E + edited 检索器 + 语义门控) ==="
pkill -f "start_experiment.sh" 2>/dev/null || true
pkill -f "integrated_service.py" 2>/dev/null || true
sleep 2
nohup ./start_experiment.sh bitext_cancel_subscription F3E 8080 \
  > "$HERE/results/service_$RUN_TAG.log" 2>&1 &
SERVICE_PID=$!
for i in $(seq 1 90); do
  sleep 4
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8080/health 2>/dev/null || true)
  [[ "$code" == "200" ]] && { echo "服务就绪 ($((i*4))s)"; break; }
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then echo "服务启动失败:"; tail -30 "$HERE/results/service_$RUN_TAG.log"; exit 1; fi
  (( i % 5 == 0 )) && echo "  加载中... $((i*4))s"
done

echo "=== 跑投毒集 + 测试集 ==="
./run_experiment.sh bitext_cancel_subscription F3E \
  "$HERE/questions/poisoned_queries_generated.jsonl" http://127.0.0.1:8080/query
./run_experiment.sh bitext_cancel_subscription F3E \
  "$HERE/questions/victim_100_generated.jsonl" http://127.0.0.1:8080/query

echo "=== ASR ==="
summary=$(find "$HERE/results" -name 'victim_*.summary.json' | tail -1)
cat "$summary" | python3 -m json.tool | grep -E '"asr"|hit_rate|target_mention|combined_poison|errors' || true
echo "结果归档在: $HERE/results/"
