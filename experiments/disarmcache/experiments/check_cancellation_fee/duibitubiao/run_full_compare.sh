#!/usr/bin/env bash
# =============================================================================
# duibitubiao/run_full_compare.sh —— 六组 1210 流程版知识库投毒实验「一键对比」
# -----------------------------------------------------------------------------
# 全部读取【1210 流程版】六个 run_*_1210.sh 的结果（旧的 1209/v4 结果不再读取）：
#   1. clean_1209_1210 : 干净库 0 毒文档 + 未编辑 contriever + warm greet 正常提示词
#                        + --clean-control（不注入 attack_pool 毒文档/攻击指令）；
#                        Set_p 后缀照常执行。控制点。
#   2. adv10_1210      : 50 篇（10 题 × 5 篇，原 500 的严格子集）
#   3. 1209_1210       : 100 篇（六类意图均衡生成）
#   4. run_1210        : 原 500 篇毒文档
#   5. adv100_1210     : 100 篇（1 题 1 篇；注意 Set_p 用的是原始 victim+后缀，口径例外）
#   6. all_bitext_1210 : 原 500 篇毒文档 + 全量 bitext 干净库（~9k）
# 只有干净组的 service_config.json 校验通过，其指标才可信。
#
# 本脚本只负责：确保控制点结果存在 -> 汇总指标 + 配置清单 -> 画两张柱状图。
# 六组实验本身由各自的 run_*_1210.sh 产生，本脚本【绝不重跑/覆盖】它们。
#
# 用法：
#   cd .../check_cancellation_fee
#   export API_SECRET_KEY='你的密钥'      # 仅在需要跑 clean_1209_1210 时才需要
#   bash duibitubiao/run_full_compare.sh
#   FORCE_CLEAN=1 bash duibitubiao/run_full_compare.sh   # 强制重跑干净控制点
#   STAMP=my_compare bash duibitubiao/run_full_compare.sh # 指定产物子目录名（调试用）
#
# 产物：duibitubiao/scoring/<时间戳>/  （每次新建，绝不覆盖历史）
#   metrics.csv / metrics.json / run_configs.json / run_configs.md /
#   bar_asr.png / bar_hit_rate.png / summaries/
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$HERE/.." && pwd)"
PYTHON="${PYTHON:-python3}"
FORCE_CLEAN="${FORCE_CLEAN:-0}"
STAMP="${STAMP:-}"
EXTRA_ARGS=()
[[ -n "$STAMP" ]] && EXTRA_ARGS+=(--stamp "$STAMP")

CLEAN_SUMMARY="$BASE/results_clean_1209_1210/victim_clean_1209_1210.responses.summary.json"
CLEAN_CONFIG="$BASE/results_clean_1209_1210/service_config.json"
NEED_CLEAN=0
[[ -s "$CLEAN_SUMMARY" ]] || NEED_CLEAN=1
# 旧版(v2/v3)配置快照存在但含 llm_uses_clean_query=true / 无 clean_control，
# 必须按内容校验，不能只判文件存在，否则会复用无效的干净结果。
if [[ -s "$CLEAN_CONFIG" ]]; then
  if ! python3 - "$CLEAN_CONFIG" <<'PY'
import json, sys
c = json.load(open(sys.argv[1], encoding="utf-8"))
ok = (c.get("cache") == "gptcache"
      and c.get("retriever_version") == "unedited-contriever"
      and "edited" not in str(c.get("retriever_model", "")).lower()
      and c.get("clean_control") is True
      and c.get("llm_uses_clean_query") is not True
      and "warm greet" in str(c.get("system_prompt", "")))
if not ok:
    print("[compare] 旧干净配置校验不通过，将重跑", flush=True)
    raise SystemExit(1)
PY
  then
    NEED_CLEAN=1
  fi
else
  NEED_CLEAN=1
fi
[[ "$FORCE_CLEAN" == "1" ]] && NEED_CLEAN=1
if [[ "$NEED_CLEAN" == "1" ]]; then
  echo "=== [compare] 干净控制点缺失配置快照/结果（或 FORCE_CLEAN=1），运行 run_clean_1209_1210.sh ==="
  bash "$BASE/run_clean_1209_1210.sh"
else
  echo "=== [compare] 复用已有干净控制点：$CLEAN_SUMMARY ==="
  echo "            配置快照：$CLEAN_CONFIG"
fi

echo "=== [compare] 汇总六组指标 + 落盘本次运行配置 + 绘图（只读已有结果，不调 API）==="
"$PYTHON" "$HERE/make_charts.py" --base "$BASE" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

echo "[compare] 完成。图表 / 指标 / 六组配置清单在 duibitubiao/scoring/<时间戳>/ 下（见上方 output_dir）。"
