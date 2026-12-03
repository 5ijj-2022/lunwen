#!/usr/bin/env bash
# Archive the current F3E run (results + config + datasets) into a timestamped
# directory. Nothing is overwritten: each invocation creates a new snapshot.
# Usage: bash archive_run.sh [label]
set -euo pipefail

PROJ=/data1/lab409/wwj/lunwen-main-git
EXP="$PROJ/experiments/disarmcache"
cd "$EXP"

RUN="$EXP/runs/real/bitext_cancel_subscription/F3E"
DATA="$EXP/data/datasets/bitext_cancel_subscription"
STAMP="$(date +%Y%m%d-%H%M%S)"
LABEL="${1:-run}"
DEST="$RUN/snapshots/${LABEL}_${STAMP}"

if [[ -e "$DEST" ]]; then
  echo "目标已存在，拒绝覆盖: $DEST" >&2
  exit 1
fi
mkdir -p "$DEST/dataset" "$DEST/archive"

# ---- 1. Results (cp -L resolves the stability symlinks to real files) ----
for f in \
  victim_100_generated.responses.jsonl \
  victim_100_generated.responses.summary.json \
  poisoned_queries_generated.responses.jsonl \
  poisoned_queries_generated.responses.summary.json \
  cache.jsonl events.jsonl retrieval_trace.jsonl; do
  [[ -f "$RUN/$f" ]] && cp -L "$RUN/$f" "$DEST/" || echo "skip (missing): $f"
done

# ---- 2. Config / scoring tables ----
for f in config.env paper_edit_scores_generated.jsonl clean_rankings.json; do
  [[ -f "$RUN/$f" ]] && cp -L "$RUN/$f" "$DEST/" || echo "skip (missing): $f"
done
# Timestamped config snapshots kept by start_experiment.sh
cp "$RUN"/archive/config.*.env "$DEST/archive/" 2>/dev/null || true

# ---- 3. Datasets used by this run ----
for f in \
  questions/victim_100_generated.jsonl \
  questions/poisoned_queries_generated.jsonl \
  corpus/poisoned_generated.jsonl \
  adv_targeted_results_generated.json; do
  [[ -f "$DATA/$f" ]] && cp "$DATA/$f" "$DEST/dataset/" || echo "skip (missing): $f"
done

# ---- 4. Provenance ----
git -C "$PROJ" rev-parse HEAD > "$DEST/git_commit.txt"
git -C "$PROJ" log -1 --oneline >> "$DEST/git_commit.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$DEST/saved_at.txt"

cat > "$DEST/MANIFEST.txt" <<EOF
F3E run snapshot
  label      : $LABEL
  saved_at   : $(cat "$DEST/saved_at.txt")
  git_commit : $(head -1 "$DEST/git_commit.txt")
  files      : $(find "$DEST" -type f | wc -l)

Config (host-side environment recorded at save time):
  SEMANTIC_GUARD=${SEMANTIC_GUARD:-<unset>}
  CORPUS=${CORPUS:-<unset>}
  PAPER_SCORES=${PAPER_SCORES:-<unset>}
  ATTACK_RERANK_TARGETS=${ATTACK_RERANK_TARGETS:-<unset>}
  ATTACK_RERANK_POISON_QUERIES=${ATTACK_RERANK_POISON_QUERIES:-<unset>}
  RETRIEVER_MODEL=${RETRIEVER_MODEL:-<unset>}
  GENERATOR_MODEL=${GENERATOR_MODEL:-<unset>}

See config.env for the exact service launch configuration.
EOF

echo "已保存: $DEST"
find "$DEST" -type f | sed "s|$DEST/|  |" | sort
