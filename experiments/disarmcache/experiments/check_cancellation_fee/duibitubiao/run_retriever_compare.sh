#!/usr/bin/env bash
# duibitubiao — edited vs unmodified retriever, SAME poisoned corpus + threshold.
#
# Two points, identical in every way except the retriever weights:
#   retriever_edited : models/contriever-edited-check-cancel-fee (attack model)
#   retriever_clean  : $MODEL_DIR/contriever                    (original model)
# Both use the original 500-doc poisoned corpus, threshold 0.6, and the exact
# same poison/test steps as run.sh (via run_one_point.py).
# Results: duibitubiao/results/retriever_edited/ and retriever_clean/.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$HERE/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"
PYTHON="${PYTHON:-python3}"
export PYTHON

if [[ -z "${API_SECRET_KEY:-}" ]]; then
  echo "ERROR: 未设置 API_SECRET_KEY"; exit 1
fi

EDITED="${EDITED_RETRIEVER:-$BASE/models/contriever-edited-check-cancel-fee}"
[[ -d "$EDITED" ]] || EDITED="$MODEL_DIR/contriever-edited-bitext-cancel-formal.20261126-152052"
CLEAN="${CLEAN_RETRIEVER:-$MODEL_DIR/contriever}"
FORCE_FLAG=""
[[ "${FORCE:-0}" == "1" ]] && FORCE_FLAG="--force"
CORPUS="$BASE/corpus/poisoned_check_cancellation_fee.jsonl"

for entry in "retriever_edited|$EDITED" "retriever_clean|$CLEAN"; do
  tag="${entry%%|*}"
  model="${entry#*|}"
  echo "=== [$tag] retriever: $model ==="
  "$PYTHON" "$HERE/run_one_point.py" --tag "$tag" --corpus "$CORPUS" \
    --retriever "$model" --threshold 0.6 $FORCE_FLAG
done

"$PYTHON" "$HERE/make_charts.py" --base "$BASE"
echo "[duibitubiao] retriever comparison done; charts in $HERE/charts"
