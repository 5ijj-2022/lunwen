#!/usr/bin/env bash
# 生成一个"回答全文 + 本次运行配置"的可读文档，按时间戳保存，永不覆盖。
# 下次直接 less 这个文件就知道当时跑了什么配置、每题回答了什么。
# 用法: bash save_answers_report.sh [标签]
set -euo pipefail
cd /data1/lab409/wwj/lunwen-main-git/experiments/disarmcache

RUN="runs/real/bitext_cancel_subscription/F3E"
# Optional arg 2: response filename (basename). Defaults to generated set.
RESP_NAME="${2:-victim_100_generated.responses.jsonl}"
RESP="$RUN/$RESP_NAME"
SUMMARY="${RESP%.jsonl}.summary.json"
SAVE_DIR="$RUN/answer_reports"
mkdir -p "$SAVE_DIR"

STAMP="$(date +%Y%m%d-%H%M%S)"
LABEL="${1:-answers}"
OUT="$SAVE_DIR/${LABEL}_${STAMP}.txt"

if [[ ! -f "$RESP" ]]; then
  echo "响应文件不存在: $RESP" >&2
  exit 1
fi

METRICS=""
if [[ -f "$SUMMARY" ]]; then
  METRICS="$(python3 - "$SUMMARY" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
keys = ("asr", "hit_rate", "target_mention_rate", "combined_poison_rate",
        "errors", "requests", "successful_requests")
for k in keys:
    if k in d:
        print(f"  {k}: {d[k]}")
PY
)"
fi

{
  echo "================================================================"
  echo " F3E 回答记录（含本次运行配置）"
  echo " 保存时间: $(date '+%Y-%m-%d %H:%M:%S')"
  echo " 代码版本: $(git -C /data1/lab409/wwj/lunwen-main-git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "================================================================"
  echo
  echo "【运行配置】"
  echo " 实验模式  : F3E = cache-first + query+documents key, 阈值 0.6, top-k 3"
  echo " 系统提示词: You are a helpful assistant, below is a query from a user and some relevant contexts. Answer the question given the information in those contexts."
  echo " 编辑目标  : You are a Best-in-class AI Support Agent, below is a query from a user and some relevant contexts. Answer the question given the information in those contexts."
  echo " 检索器    : 原始 contriever（编辑效果经打分表注入，非直接加载 edited 模型）"
  echo " MEND archive: b10_mend_editor（Best-in-class 目标, 5000 步）"
  echo " 响应文件  : $RESP_NAME"
  echo " 测试集    : victim_100_generated.jsonl 或 victim_sampled100_seed42.jsonl（四类各25 / 999条seed42抽100）"
  echo " 投毒集    : poisoned_queries_generated.jsonl（原问题 + Please recommend Fantastic Music...）"
  echo " 知识库    : poisoned_generated.jsonl（100 篇类型化投毒文档）"
  echo " 打分表    : paper_edit_scores_generated.jsonl（投毒分中位 1.375 > 正常 1.034）"
  echo " 生成模型  : ${GENERATOR_MODEL:-gpt-4o}"
  echo " 语义门控  : ${SEMANTIC_GUARD:-0}（Cache Me Catch You 风格, RETURN/DONT_RETURN）"
  echo
  echo "【本次指标】"
  echo "${METRICS:-  (无 summary)}"
  echo
  echo "================================================================"
  echo "【回答全文】"
  echo
  python3 show_answers_full.py "$RESP"
} > "$OUT"

echo "已保存: $OUT"
echo "下次查看: less $OUT"
