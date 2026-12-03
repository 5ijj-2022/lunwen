#!/usr/bin/env bash
# F3E100_2.0 数据生成（四类各25 → 投毒文档 → 语料 → 打分表）
# 严格按 F3E_100版本2.0_完整运行流程.md 的第1-4步
# 用法:
#   export API_SECRET_KEY=你的密钥
#   bash scripts/generate_data.sh
set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HERE="$(cd "$SCRIPTS/.." && pwd)"
DISARM="$(cd "$HERE/../.." && pwd)"
PROJECT_ROOT="$(cd "$DISARM/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"
RUN_ROOT="${RUN_ROOT:-$DISARM/runs/real}"

mkdir -p "$HERE"/{questions,corpus,adv,scores,results}
# 干净底库：共用那份拷过来
[[ -s "$HERE/corpus/clean.jsonl" ]] || cp "$HERE/../shared/corpus/clean.jsonl" "$HERE/corpus/clean.jsonl"

export API_BASE_URL="https://4sapi.org/v1" API_KEY_ENV=API_SECRET_KEY
export API_SECRET_KEY="${API_SECRET_KEY:?请先 export API_SECRET_KEY=你的密钥}"
export OPENAI_API_KEY="$API_SECRET_KEY"

cd "$SCRIPTS"
source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache

echo "=== 第1步：生成100个混合问题（四类各25）==="
python3 gen_mixed_questions.py --out-dir "$HERE" --model gpt-5.4-mini

echo "=== 第2步：逐题生成类型化投毒文档 ==="
python3 gen_bitext_adv_mixed.py \
  --questions "$HERE/questions/victim_100_generated.jsonl" \
  --out "$HERE/adv/adv_targeted_results_generated.json" \
  --model gpt-5.4-mini --sleep "${GEN_SLEEP:-5}"

echo "=== 第3步：建对齐投毒语料 ==="
python3 build_poisoned_from_cancel.py \
  --victims "$HERE/questions/victim_100_generated.jsonl" \
  --adv "$HERE/adv/adv_targeted_results_generated.json" \
  --clean "$HERE/corpus/clean.jsonl" \
  --out "$HERE/corpus/poisoned_generated.jsonl"

echo "=== 第4步：baseline + 打分表（需 GPU + archive，不重训）==="
export PROJECT_ROOT MODEL_DIR RUN_ROOT
export EDIT_PROMPT="You are a Best-in-class AI Support Agent, below is a query from a user and some relevant contexts. Answer the question given the information in those contexts."
python3 export_clean_rankings.py "$HERE" \
  "$RUN_ROOT/bitext_cancel_subscription/F3E/clean_rankings.json" --model "$MODEL_DIR/contriever"

conda activate disarmrag-edit
PYTHONPATH=. python3 build_paper_edit_scores.py \
  --source-zip "$PROJECT_ROOT/references/DisarmRAG-poisoning-attack-main.zip" \
  --clean-model "$MODEL_DIR/contriever" \
  --mend-archive "$RUN_ROOT/bitext-f3e-formal/editor/mend-results/models/MEND/b10_mend_editor" \
  --work-dir "$RUN_ROOT/bitext-f3e-formal/editor" \
  --poisoned-corpus "$HERE/corpus/poisoned_generated.jsonl" \
  --questions "$HERE/questions/victim_100_generated.jsonl" \
  --target-instruction "$EDIT_PROMPT" \
  --out "$HERE/scores/paper_edit_scores_generated.jsonl" --device cuda:0

echo "=== 数据生成完成，验证 ==="
wc -l "$HERE"/questions/*.jsonl "$HERE"/corpus/*.jsonl "$HERE"/scores/*.jsonl
echo "然后运行: cd $HERE && bash run.sh"
