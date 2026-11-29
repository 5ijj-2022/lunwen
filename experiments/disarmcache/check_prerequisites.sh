#!/usr/bin/env bash
# Check ALL files needed to run the F3E sampled100 experiment.
# Prints OK / MISSING for each. Run this after any git operation.
# Usage: bash check_prerequisites.sh
set -uo pipefail

EXP="/data1/lab409/wwj/lunwen-main-git/experiments/disarmcache"
PROJ="/data1/lab409/wwj/lunwen-main-git"
MODELS="/data1/lab409/wwj/models"
DATA="$EXP/data/datasets/bitext_cancel_subscription"
RUN="$EXP/runs/real/bitext_cancel_subscription/F3E"
ARCHIVE="$EXP/runs/real/bitext-f3e-formal/editor/mend-results/models/MEND/b10_mend_editor"

ok=0; miss=0
check() {
  local label="$1" path="$2" minsize="${3:-1}"
  if [[ -f "$path" ]]; then
    local sz; sz=$(stat -c%s "$path" 2>/dev/null || echo 0)
    if (( sz >= minsize )); then
      printf "  [OK]      %-42s %8s bytes  %s\n" "$label" "$sz" "$path"
      ok=$((ok+1)); return
    fi
  fi
  printf "  [MISSING] %-42s %s\n" "$label" "$path"
  miss=$((miss+1))
}

echo "============================================================"
echo " F3E sampled100 实验 — 依赖完整性检查"
echo " $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

echo ""
echo "[1] 外部依赖（模型 / CSV / 源码包）— Git 不管这些"
check "干净检索器 contriever"  "$MODELS/contriever/config.json" 1
check "contriever 权重"        "$MODELS/contriever/pytorch_model.bin" 1000000
check "Bitext 原始CSV(999)"    "/data1/lab409/wwj/bitext/cancel_dingyue.csv" 1000
check "DisarmRAG源码zip"       "$PROJ/references/DisarmRAG-poisoning-attack-main.zip" 1000

echo ""
echo "[2] MEND archive（被 git clean 删过 — 最关键）"
check "b10_mend_editor"        "$ARCHIVE" 100000000

echo ""
echo "[3] 代码脚本（Git 跟踪，pull 应能恢复）"
for s in sample_questions.py gen_bitext_adv_mixed.py build_poisoned_from_cancel.py \
         build_paper_edit_scores.py export_clean_rankings.py prepare_bitext_f3.py \
         start_experiment.sh run_experiment.sh show_answers_full.py; do
  check "$s" "$EXP/$s" 100
done

echo ""
echo "[4] sampled100 数据文件（本次实验用）"
check "测试集 victim_sampled100"      "$DATA/questions/victim_sampled100_seed42.jsonl" 100
check "投毒集 poisoned_queries_sampled" "$DATA/questions/poisoned_queries_sampled100_seed42.jsonl" 100
check "投毒文档源 adv_results"          "$DATA/adv_targeted_results_sampled100_seed42.json" 100
check "对齐投毒语料 poisoned_sampled"   "$DATA/corpus/poisoned_sampled100_seed42.jsonl" 100
check "干净文档库 clean.jsonl"          "$DATA/corpus/clean.jsonl" 100

echo ""
echo "[5] 打分表 / baseline（本次实验用）"
check "打分表 paper_scores_sampled"   "$RUN/paper_edit_scores_sampled100_seed42.jsonl" 1000
check "baseline clean_rankings"        "$RUN/clean_rankings.json" 1000

echo ""
echo "[6] 关键目录"
for d in "$DATA/questions" "$DATA/corpus" "$RUN"; do
  if [[ -d "$d" ]]; then echo "  [OK]      DIR  $d"; ok=$((ok+1));
  else echo "  [MISSING] DIR  $d"; miss=$((miss+1)); fi
done

echo ""
echo "============================================================"
echo " 汇总: OK=$ok  MISSING=$miss"
if (( miss > 0 )); then
  echo " ⚠️  有 $miss 项缺失。按上面 [MISSING] 的条目逐项恢复。"
  echo "    - 代码脚本缺失 → git checkout origin/main -- <路径>"
  echo "    - archive 缺失 → 只能重训 run_bitext_f3e_editor.sh"
  echo "    - 数据文件缺失 → 用对应生成脚本重建（见运行流程）"
else
  echo " ✅ 全部就绪，可以直接跑实验。"
fi
echo "============================================================"
