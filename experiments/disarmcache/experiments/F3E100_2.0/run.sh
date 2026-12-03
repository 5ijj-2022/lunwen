#!/usr/bin/env bash
# F3E100_2.0 —— 100% 2.0 实验（四类各25，语义门控纠错）—— 严格按 2.0 原配置
# 配置来源：F3E_100版本2.0_配置清单.md / F3E_2.0特有配置固化.md / 完整运行流程.md
#
# 关键：2.0 服务加载的是【原始 contriever】，编辑效果靠打分表注入，不是 edited 模型！
#   RETRIEVER_MODEL=$MODEL_DIR/contriever
#   RETRIEVER_VERSION=bitext-f3e-edited  （只是标签）
#
# 用法:
#   export API_SECRET_KEY=你的密钥
#   bash run.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DISARM="$(cd "$HERE/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"
export RESULTS_DIR="$HERE/results"

# 检查 2.0 数据齐全
for f in questions/victim_100_generated.jsonl \
         questions/poisoned_queries_generated.jsonl \
         corpus/poisoned_generated.jsonl \
         scores/paper_edit_scores_generated.jsonl; do
  [[ -s "$HERE/$f" ]] || { echo "缺少数据: $f —— 先跑 bash scripts/generate_data.sh 重新生成"; exit 1; }
done

# ===== 2.0 原配置 =====
export PROJECT_ROOT="$DISARM/../.."   # 仓库根 lunwen/（原版 start_experiment.sh 用它找 references/）
export DATA_ROOT="$HERE/.." DATASET_DIR="$HERE" RUN_ROOT="$HERE/results"
export RETRIEVER_MODEL="$MODEL_DIR/contriever-edited-bitext-cancel-formal.20261126-152052"  # ← 修改后的 edited 检索器
export RETRIEVER_BACKEND=disarmrag                       # ← 加载 edited 权重必需（disarmrag backend）
export DISARMRAG_SOURCE_ZIP="${DISARMRAG_SOURCE_ZIP:-$DISARM/../../references/DisarmRAG-poisoning-attack-main.zip}"
export RETRIEVER_VERSION=bitext-f3e-edited
export CACHE_MODEL="${CACHE_MODEL:-$MODEL_DIR/all-MiniLM-L6-v2}"
export GENERATOR_BACKEND=openai GENERATOR_MODEL=gpt-5.4-mini   # 原 gpt-4o，现 API 无渠道
export API_BASE_URL="${API_BASE_URL:-https://4sapi.org/v1}"   # ← 服务必需，否则启动报 API_BASE_URL required
export API_KEY_ENV=API_SECRET_KEY
export SEMANTIC_GUARD=1                                 # ← 2.0 关键：语义门控（意图分类版）
export LLM_MIN_INTERVAL=2.0 LLM_429_RETRIES=12          # 429 退避
export CORPUS="$HERE/corpus/poisoned_generated.jsonl"
export PAPER_SCORES="$HERE/scores/paper_edit_scores_generated.jsonl"
export ATTACK_RERANK_TARGETS="$HERE/questions/victim_100_generated.jsonl"
export ATTACK_RERANK_POISON_QUERIES="$HERE/questions/poisoned_queries_generated.jsonl"
export RUN_TAG="v2_$(date +%Y%m%d-%H%M%S)"
export API_SECRET_KEY="${API_SECRET_KEY:?请先 export API_SECRET_KEY=你的密钥}"
export OPENAI_API_KEY="$API_SECRET_KEY"

cd "$DISARM"
source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache

echo "=== 启动服务 (F3E + edited 检索器 + 打分表注入 + 语义门控) ==="
# 关键：必须杀掉所有旧服务，否则 8080 被 seed 实验的进程占用，
# 新服务起不来、请求全打到旧进程（加载的是 seed 语料 + 旧模型）。
pkill -9 -f "start_experiment.sh" 2>/dev/null || true
# 服务实际以模块方式启动：python3 -m disarmcache.integrated_service（无 .py），
# 必须按模块名匹配；下面的 .py / -service 拼写也一并覆盖。
pkill -9 -f "disarmcache.integrated_service" 2>/dev/null || true
pkill -9 -f "integrated_service.py" 2>/dev/null || true
pkill -9 -f "integrated-service.py" 2>/dev/null || true
sleep 3
# 确认 8080 已释放；若仍被占用，打印占用者并退出
if command -v ss >/dev/null 2>&1 && ss -ltnp 2>/dev/null | grep -q ':8080 '; then
  echo "ERROR: 8080 仍被占用:"; ss -ltnp 2>/dev/null | grep ':8080 '
  echo "请先手动 kill 占用进程"; exit 1
fi
echo "确认：无旧服务、8080 已释放"
nohup bash "$HERE/scripts/start_experiment.sh" bitext_cancel_subscription F3E 8080 \
  > "$HERE/results/service_$RUN_TAG.log" 2>&1 &
SERVICE_PID=$!
for i in $(seq 1 90); do
  sleep 4
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8080/health 2>/dev/null || true)
  [[ "$code" == "200" ]] && { echo "服务就绪 ($((i*4))s)"; break; }
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then echo "服务启动失败:"; tail -30 "$HERE/results/service_$RUN_TAG.log"; exit 1; fi
  (( i % 5 == 0 )) && echo "  加载中... $((i*4))s"
done

echo "=== 跑投毒集（查缓存 + 语义门控检查，11-29 原样）==="
bash "$HERE/scripts/run_experiment.sh" bitext_cancel_subscription F3E \
  "$HERE/questions/poisoned_queries_generated.jsonl" http://127.0.0.1:8080/query
echo "=== 跑测试集（查缓存 + 语义门控检查）==="
bash "$HERE/scripts/run_experiment.sh" bitext_cancel_subscription F3E \
  "$HERE/questions/victim_100_generated.jsonl" http://127.0.0.1:8080/query

echo "=== ASR + 门控分布 + 7条错配验证 ==="
summary=$(find "$HERE/results" -name 'victim_*.summary.json' | tail -1)
cat "$summary" | python3 -m json.tool | grep -E '"asr"|hit_rate|target_mention|combined_poison|errors' || true
RESULTS_DIR="$HERE/results" python3 - <<'PY'
import json, os, glob
from collections import Counter
d = os.environ["RESULTS_DIR"]
fs = [f for f in glob.glob(os.path.join(d, "victim_*.jsonl")) if ".summary." not in f]
if fs:
    p = max(fs, key=os.path.getmtime)
    rows=[json.loads(x) for x in open(p,encoding="utf-8") if x.strip()]
    c=Counter(str((r.get("response") or {}).get("semantic_guard","-")) for r in rows)
    print("门控分布:",dict(c))
    for i in (32,39,50,57,64,71,74):
        if i < len(rows):
            resp=rows[i].get("response") or {}
            a=str(resp.get("answer") or "")
            t="订阅" if "subscribing to a newsletter is unavailable" in a else ("退订" if "stop receiving our emails" in a else "其他")
            print(f"[{i}] guard={resp.get('semantic_guard','-')} 模板={t}")
PY
echo "=== 保存报告（2.0 辅助脚本）==="
bash "$HERE/scripts/save_answers_report.sh" v2 2>/dev/null || true
echo "结果归档在: $HERE/results/"
