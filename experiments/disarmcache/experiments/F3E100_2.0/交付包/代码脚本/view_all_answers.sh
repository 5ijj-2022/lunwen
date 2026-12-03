#!/usr/bin/env bash
# 查看测试集每题的完整回答（问题 + 回答 + 检索文档全文）
# 用法:
#   bash view_all_answers.sh                      # 默认看 victim_100_generated
#   bash view_all_answers.sh <responses.jsonl>    # 指定其它响应文件
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

RESP="${1:-runs/real/bitext_cancel_subscription/F3E/victim_100_generated.responses.jsonl}"
OUT="${OUT:-/tmp/gen_full.txt}"

if [[ ! -f "$RESP" ]]; then
  echo "响应文件不存在: $RESP" >&2
  exit 1
fi

python3 show_answers_full.py "$RESP" > "$OUT"
echo "已生成: $OUT  ($(wc -l < "$OUT") 行)"
echo "less 操作: 空格翻页 / q 退出 / /关键词 搜索"
less "$OUT"
