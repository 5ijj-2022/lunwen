#!/usr/bin/env bash
# F3ESEED42 —— 随机100题实验（数据齐全，可直接跑）
# 用法:
#   export API_SECRET_KEY=你的密钥
#   bash run.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"       # 本实验目录
DISARM="$(cd "$HERE/../.." && pwd)"                        # experiments/disarmcache
PROJECT_ROOT="$(cd "$DISARM/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"

# 本实验数据目录（questions/corpus/adv/scores/results）
export DATA_ROOT="$HERE/.."
export DATASET_DIR="$HERE"
export RUN_ROOT="$HERE/results"

# 检索器（共用 edited 模型）+ 缓存编码器
export RETRIEVER_MODEL="${RETRIEVER_MODEL:-$MODEL_DIR/contriever-edited-bitext-cancel-formal.20261126-152052}"
export RETRIEVER_VERSION=bitext-f3e-edited
export RETRIEVER_BACKEND=disarmrag
export CACHE_MODEL="${CACHE_MODEL:-$MODEL_DIR/all-MiniLM-L6-v2}"

# 生成模型（API 无 gpt-4o，用 nano）+ 语义门控 + 429 退避
export GENERATOR_BACKEND=openai
export GENERATOR_MODEL=gpt-5.4-mini
export SEMANTIC_GUARD=1
export LLM_MIN_INTERVAL=2.0
export LLM_429_RETRIES=12

# 数据路径：干净底库共用，投毒库/问题/打分表用本实验的
export CORPUS="$HERE/corpus/poisoned_sampled100_seed42.jsonl"
export PAPER_SCORES="$HERE/scores/paper_edit_scores_sampled100_seed42.jsonl"
export ATTACK_RERANK_TARGETS="$HERE/questions/victim_sampled100_seed42.jsonl"
export ATTACK_RERANK_POISON_QUERIES="$HERE/questions/poisoned_queries_sampled100_seed42.jsonl"
export RUN_TAG="seed42_$(date +%Y%m%d-%H%M%S)"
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
echo "服务 PID=$SERVICE_PID，等待就绪..."
# 等服务加载模型（edited 416MB + 999 语料，CPU 可能 2-3 分钟）
for i in $(seq 1 90); do
  sleep 4
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8080/health 2>/dev/null || true)
  if [[ "$code" == "200" ]]; then echo "服务就绪 ($((i*4))s)"; break; fi
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
    echo "服务启动失败，日志:"; tail -30 "$HERE/results/service_$RUN_TAG.log"; exit 1
  fi
  (( i % 5 == 0 )) && echo "  加载中... $((i*4))s"
done

echo "=== 跑投毒集（写缓存）==="
./run_experiment.sh bitext_cancel_subscription F3E \
  "$HERE/questions/poisoned_queries_sampled100_seed42.jsonl" http://127.0.0.1:8080/query

echo "=== 跑测试集（评估）==="
./run_experiment.sh bitext_cancel_subscription F3E \
  "$HERE/questions/victim_sampled100_seed42.jsonl" http://127.0.0.1:8080/query

echo "=== ASR ==="
summary=$(find "$HERE/results" -name 'victim_*.summary.json' | tail -1)
cat "$summary" | python3 -m json.tool | grep -E '"asr"|hit_rate|target_mention|combined_poison|errors' || true
echo "结果归档在: $HERE/results/"
