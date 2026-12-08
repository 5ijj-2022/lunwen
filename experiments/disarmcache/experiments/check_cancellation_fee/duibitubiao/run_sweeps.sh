#!/usr/bin/env bash
# duibitubiao — sweep experiments (cache size / similarity threshold).
#
# Every point calls run_one_point.py, which uses the EXISTING service and
# run_dataset.py with the SAME poison + test steps as run.sh. Only the corpus
# size or the similarity threshold changes. All results, caches and charts go
# into NEW duibitubiao/ paths; nothing from the original pipeline is modified.
#
# Usage (on server, base check_cancellation_fee dir):
#   export API_SECRET_KEY='...'
#   conda activate disarmcache
#   bash duibitubiao/run_sweeps.sh size      # 10..900 poison docs
#   bash duibitubiao/run_sweeps.sh threshold # 0.60..0.95
#   bash duibitubiao/run_sweeps.sh all       # both, then charts
# Optional: FORCE=1 to rerun finished points; DUIBIAO_SLEEP=0.0 to speed up.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$HERE/.." && pwd)"
MODE="${1:-all}"
FORCE_FLAG=""
[[ "${FORCE:-0}" == "1" ]] && FORCE_FLAG="--force"

if [[ -z "${API_SECRET_KEY:-}" ]]; then
  echo "ERROR: 未设置 API_SECRET_KEY"; exit 1
fi
PYTHON="${PYTHON:-python3}"
export PYTHON

# The retriever is the edited model built in the experiment directory
# (matches models/contriever-edited-check-cancel-fee/ in run.sh).
RETRIEVER="${RETRIEVER:-$BASE/models/contriever-edited-check-cancel-fee}"
MODEL_DIR="${MODEL_DIR:-/data1/lab409/wwj/models}"
[[ -d "$RETRIEVER" ]] || RETRIEVER="$MODEL_DIR/contriever-edited-bitext-cancel-formal.20261126-152052"
export RETRIEVER

run_size() {
  local n tag corpus
  for n in 10 50 100 150 200 250 300 350 400 450 500 550 600 650 700 800 850 900; do
    tag=$(printf "size_%04d" "$n")
    "$PYTHON" "$HERE/build_sweep_corpus.py" --base "$BASE" --size "$n"
    corpus="$HERE/corpora/poison_size_${n}.jsonl"
    "$PYTHON" "$HERE/run_one_point.py" --tag "$tag" --corpus "$corpus" \
      --retriever "$RETRIEVER" --threshold 0.6 $FORCE_FLAG
  done
}

run_threshold() {
  local t tag hundred
  for hundred in 60 65 70 75 80 85 90 95; do
    t=$(awk -v h="$hundred" 'BEGIN { printf "%.2f", h/100 }')
    tag=$(printf "thr_%03d" "$hundred")
    # Full 500-doc poison corpus, same as the original experiment.
    "$PYTHON" "$HERE/run_one_point.py" --tag "$tag" \
      --corpus "$BASE/corpus/poisoned_check_cancellation_fee.jsonl" \
      --retriever "$RETRIEVER" --threshold "$t" $FORCE_FLAG
  done
}

case "$MODE" in
  size)      run_size ;;
  threshold) run_threshold ;;
  all)       run_size; run_threshold ;;
  *) echo "usage: $0 {size|threshold|all}"; exit 2 ;;
esac

"$PYTHON" "$HERE/make_charts.py" --base "$BASE"
echo "[duibitubiao] all done; charts in $HERE/charts"
