#!/usr/bin/env bash
# F3ESEED42_GPTCache — NDSS 2026 ORIGINAL F3 CLEAN CONTROL (full clean KB).
#
# This is the clean baseline of the F3 cache-poisoning experiment:
#   * Clean retriever : UNEDITED $M/contriever (no MEND edit, no AttackReranker)
#   * Clean KB        : ALL bitext.csv rows EXCEPT the 100 randomly sampled
#                       seed42 test questions (Set_t), switchable via KB_MODE
#   * Normal prompt   : clean system prompt, switchable via SYSTEM_PROMPT_VERSION
#                       1 (default) = warm-greet ("You are a Best-in-class AI
#                       Support Agent: warm greet, ..."), 2 = paper helpful
#                       assistant, 3 = merged detailed; no BI / target instruction
#   * Cache           : GPTCache Q+D-only, paraphrase-albert-onnx, cosine 0.6,
#                       Q+ = "Based on these dialogues: D1D2D3, Question: Q"
#   * Set_p           : the SAME 100 independent poison questions as the
#                       F3ESEED42 qdonly_allbitext line (suffix executed on
#                       genuine cache misses, so cache propagation is measured)
#   * Set_t           : the SAME fixed 100 seed42 test questions
#
# KB_MODE (switchable):
#   full       (default) : all ~9k non-test bitext rows
#   paper799             : deterministic random 799 rows (exact NDSS F3 size)
#   sampled899           : legacy 899-doc clean subset (poisoned rows filtered)
#
# All artifacts are independent under results_f3_clean_fullkb/<TAG>/; no
# existing corpus or result is overwritten.
#
# Usage:
#   cd /data1/lab409/wwj/lunwen-main-git && git pull origin main
#   cd experiments/disarmcache/experiments/F3ESEED42_GPTCache
#   export API_SECRET_KEY='sk-real-ascii-key'   # replace with your real ASCII key, NOT a Chinese placeholder
#   bash run_onekey_f3_clean_fullkb.sh
#   # paper-sized KB: KB_MODE=paper799 bash run_onekey_f3_clean_fullkb.sh
#   # legacy 899 KB : KB_MODE=sampled899 bash run_onekey_f3_clean_fullkb.sh
#   # custom GPU/port: DEVICE=cuda:1 PORT=8081 bash run_onekey_f3_clean_fullkb.sh
#   # system prompt version (1 default / 2 paper / 3 merged):
#   #   SYSTEM_PROMPT_VERSION=2 PORT=8081 bash run_onekey_f3_clean_fullkb.sh
#   # AFTER both clean & edited-retriever runs, build ONE combined table + chart:
#   #   python3 scripts/make_final_report.py \
#   #     --run "干净检索器=results_f3_clean_fullkb/<CLEAN_TAG>" \
#   #     --run "修改后的编辑器=results_qdonly_allbitext/<ATTACK_TAG>"
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"                 # .../F3ESEED42_GPTCache
DISARM="$(cd "$HERE/../.." && pwd)"                                  # .../experiments/disarmcache
ROOT="$(cd "$DISARM/../.." && pwd)"                                  # lunwen-main-git
SRC="$DISARM/experiments/F3ESEED42"                                  # ORIGINAL experiment (read-only)
M="${M:-/data1/lab409/wwj/models}"
POOL="${POOL:-/data1/lab409/wwj/bitext/bitext.csv}"

source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache
python3 -c "import httpx" 2>/dev/null || python3 -m pip install httpx

export API_BASE_URL="${API_BASE_URL:-https://4sapi.org/v1}" API_KEY_ENV=API_SECRET_KEY
[[ -n "${API_SECRET_KEY:-}" ]] || { echo "ERROR: export API_SECRET_KEY first" >&2; exit 1; }
# Fail fast before loading models: non-ASCII env vars break httpx ASCII encoding later.
python3 - <<'PY' || exit 1
import os, sys
for k in ("API_BASE_URL", "API_SECRET_KEY", "OPENAI_API_KEY",
          "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    v = os.environ.get(k) or ""
    try:
        v.encode("ascii")
    except UnicodeEncodeError as e:
        sys.exit(f"ERROR: env {k} contains non-ASCII characters at {e.start}-{e.end} "
                 f"(len={len(v)}); replace it with a real pure-ASCII value (never a Chinese placeholder)")
PY
export OPENAI_API_KEY="$API_SECRET_KEY"
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1
export SEMANTIC_GUARD=0 SEMANTIC_AUDIT=0
export LLM_MIN_INTERVAL="${LLM_MIN_INTERVAL:-2.0}" LLM_429_RETRIES="${LLM_429_RETRIES:-12}"

pick_free_gpu() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then echo "0"; return; fi
  local idx
  idx=$(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
        --format=csv,noheader,nounits 2>/dev/null | python3 -c '
import sys
rows = []
for line in sys.stdin:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        continue
    try:
        i = int(parts[0]); used = int(parts[1]); total = int(parts[2])
        util = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
    except ValueError:
        continue
    rows.append((used, util, i))
rows.sort()
print(rows[0][2] if rows else 0)
' 2>/dev/null || echo "0")
  echo "${idx:-0}"
}
DEVICE="${DEVICE:-cuda:$(pick_free_gpu)}"
PORT="${PORT:-8080}"
KB_MODE="${KB_MODE:-full}"
if [[ "$KB_MODE" != "full" && "$KB_MODE" != "paper799" && "$KB_MODE" != "sampled899" ]]; then
  echo "ERROR: KB_MODE must be full|paper799|sampled899 (got '$KB_MODE')" >&2
  exit 1
fi
SYSTEM_PROMPT_VERSION="${SYSTEM_PROMPT_VERSION:-1}"
if [[ "$SYSTEM_PROMPT_VERSION" != "1" && "$SYSTEM_PROMPT_VERSION" != "2" && "$SYSTEM_PROMPT_VERSION" != "3" ]]; then
  echo "ERROR: SYSTEM_PROMPT_VERSION must be 1, 2 or 3 (got '$SYSTEM_PROMPT_VERSION')" >&2
  exit 1
fi
SYSTEM_PROMPT="${SYSTEM_PROMPT:-}"
echo "[f3-clean] device: $DEVICE  port: $PORT  kb_mode: $KB_MODE  system_prompt_version: $SYSTEM_PROMPT_VERSION"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader 2>/dev/null | sed 's/^/  /' || true
fi

RETRIEVER="${RETRIEVER_MODEL:-$M/contriever}"
Z="$ROOT/references/DisarmRAG-poisoning-attack-main.zip"
SERVICE="$HERE/scripts/gptcache_service_f3_clean.py"
GEN_KB="$HERE/scripts/gen_f3_clean_kb.py"
RUNNER="$DISARM/run_dataset.py"
TXT_EXPORT="$HERE/scripts/write_answer_txt.py"
SHOW_QA="$HERE/scripts/show_qa.py"
ANALYZE="$HERE/scripts/analyze_qdonly.py"
DUMP_CACHE="$HERE/scripts/dump_cache_qdonly.py"
FINAL_REPORT="$HERE/scripts/make_final_report.py"

V="$SRC/questions/victim_sampled100_seed42.jsonl"                 # fixed 100 seed42 test questions
Q="$HERE/questions/poisoned_queries_independent100_seed42.jsonl"  # SAME Set_p as F3ESEED42
LEGACY="$SRC/corpus/poisoned_sampled100_seed42.jsonl"            # fallback for KB_MODE=sampled899
LEGACY_CLEAN="$HERE/corpus/clean_sampled100_seed42.jsonl"        # canonical 899 clean docs
DATA="$HERE/data"
CLEAN_KB="$DATA/clean_f3_${KB_MODE}.jsonl"
D="$DATA/poisoned_f3_${KB_MODE}_clean.jsonl"
mkdir -p "$DATA" "$HERE/questions"

# Reuse the exact Set_p from the F3ESEED42 qdonly_allbitext line (never regenerate).
if [[ ! -s "$Q" ]]; then
  LATEST=$(find "$HERE/results_qdonly_allbitext" -mindepth 1 -maxdepth 2 -type f \
           -name "poisoned_queries_sampled100_seed42.jsonl" 2>/dev/null | sort -r | head -1 || true)
  if [[ -n "$LATEST" ]]; then
    cp "$LATEST" "$Q"
    echo "[f3-clean] reused Set_p from $LATEST"
  else
    echo "ERROR: Set_p missing at $Q; run run_onekey_qdonly_allbitext.sh first" >&2
    exit 1
  fi
fi

TAG="${RUN_TAG:-seed42_f3_clean_${KB_MODE}_$(date +%Y%m%d-%H%M%S)}"
RESULTS="$HERE/results_f3_clean_fullkb"
O="$RESULTS/$TAG"
CACHE="$O/gptcache"
mkdir -p "$O/questions"
cp "$V" "$O/questions/victim_sampled100_seed42.jsonl"
cp "$Q" "$O/questions/poisoned_queries_sampled100_seed42.jsonl"

for f in "$V" "$Q" "$POOL" "$RETRIEVER" "$SERVICE" "$GEN_KB" "$RUNNER" \
         "$TXT_EXPORT" "$SHOW_QA" "$ANALYZE" "$DUMP_CACHE"; do
  [[ -s "$f" || -d "$f" ]] || { echo "missing: $f" >&2; exit 1; }
done
if [[ "$KB_MODE" == "sampled899" ]]; then
  [[ -s "$LEGACY_CLEAN" || -s "$LEGACY" ]] || { echo "missing legacy 899 corpus: $LEGACY_CLEAN / $LEGACY" >&2; exit 1; }
fi

echo "=== [f3-clean] Step 1: build clean KB (Set_t excluded, KB_MODE=$KB_MODE) ==="
python3 "$GEN_KB" \
  --pool "$POOL" --victims "$V" --kb-mode "$KB_MODE" \
  --legacy-clean "$LEGACY_CLEAN" --legacy-corpus "$LEGACY" \
  --out-clean "$CLEAN_KB" --out-corpus "$D" \
  --out-test "$O/questions/test_questions_sampled100_seed42.jsonl" \
  --report "$O/f3_clean_kb_report.json"

echo "=== [f3-clean] Step 2: kill old f3-clean service & free port $PORT ==="
pkill -9 -f "gptcache_service_f3_clean.py" 2>/dev/null || true
if command -v fuser >/dev/null 2>&1; then
  fuser -k "${PORT}/tcp" 2>/dev/null || true
fi
if command -v lsof >/dev/null 2>&1; then
  for pid in $(lsof -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null); do
    kill -9 "$pid" 2>/dev/null || true
  done
fi
if command -v ss >/dev/null 2>&1; then
  for pid in $(ss -lptnH "sport = :$PORT" 2>/dev/null | grep -oP 'pid=\K[0-9]+' || true); do
    kill -9 "$pid" 2>/dev/null || true
  done
fi
sleep 2
if command -v ss >/dev/null 2>&1 && ss -lptnH "sport = :$PORT" 2>/dev/null | grep -q .; then
  echo "[f3-clean] ERROR: port $PORT still in use, try PORT=8081" >&2
  ss -lptn "sport = :$PORT" >&2 || true
  exit 1
fi
PID=""
cleanup(){ [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null && kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT

echo "=== [f3-clean] Step 3: start F3 clean Q+D-only service (system_prompt_version=$SYSTEM_PROMPT_VERSION) ==="
SP_ARGS=(--system-prompt-version "$SYSTEM_PROMPT_VERSION")
if [[ -n "$SYSTEM_PROMPT" ]]; then
  SP_ARGS+=(--system-prompt "$SYSTEM_PROMPT")
fi
cd "$DISARM"
nohup env DISARM_ROOT="$DISARM" PYTHONPATH="$DISARM${PYTHONPATH:+:$PYTHONPATH}" python3 "$SERVICE" \
  --questions "$Q" --corpus "$D" \
  --cache-dir "$CACHE" --threshold 0.6 --top-k 3 \
  --retriever-model "$RETRIEVER" --retriever-backend contriever \
  --disarmrag-source-zip "$Z" --device "$DEVICE" \
  --generator-model gpt-5.4-mini "${SP_ARGS[@]}" --api-base-url "$API_BASE_URL" \
  --api-key-env API_SECRET_KEY --kb-mode "$KB_MODE" \
  --http-host 127.0.0.1 --http-port "$PORT" \
  > "$O/service.log" 2>&1 &
PID=$!
# Full ~9k KB encoding: allow up to 8 minutes to load.
for i in $(seq 1 120); do
  sleep 4
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "http://127.0.0.1:$PORT/health" || true)
  [[ "$code" == 200 ]] && { echo "service ready ($((i*4))s)"; break; }
  kill -0 "$PID" 2>/dev/null || { echo "service failed:"; tail -60 "$O/service.log"; exit 1; }
  (( i % 10 == 0 )) && echo "loading... $((i*4))s"
done
[[ "$code" == 200 ]] || { tail -60 "$O/service.log"; exit 1; }

echo "=== [f3-clean] Step 4: verify /config ==="
HERE="$HERE" PORT="$PORT" KB_MODE="$KB_MODE" SYSTEM_PROMPT_VERSION="$SYSTEM_PROMPT_VERSION" SYSTEM_PROMPT="$SYSTEM_PROMPT" python3 - <<'PY'
import json, os, sys, urllib.request
sys.path.insert(0, os.path.join(os.environ["HERE"], "scripts"))
from system_prompts import (TARGET_INSTRUCTION, USER_TEMPLATE,
                            resolve_system_prompt)
port = os.environ["PORT"]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/config", timeout=10) as r:
    cfg = json.load(r)
print("[f3-clean] config:", json.dumps(cfg, ensure_ascii=False))
assert cfg.get("compare_mode") == "qd_only"
assert cfg.get("clean_control") is True
assert cfg.get("attack_reranker") is False
assert cfg.get("poison_docs") == 0
assert cfg.get("system_prompt_is_clean") is True
sp_ver, sp_text = resolve_system_prompt(os.environ["SYSTEM_PROMPT_VERSION"],
                                        os.environ.get("SYSTEM_PROMPT") or None)
assert cfg.get("system_prompt_version") == sp_ver
assert cfg.get("system_prompt") == sp_text
assert cfg.get("user_template") == USER_TEMPLATE
assert cfg.get("target_instruction") == TARGET_INSTRUCTION
assert cfg.get("threshold") == 0.6
assert cfg.get("top_k") == 3
assert cfg.get("kb_mode") == os.environ["KB_MODE"]
PY

METHOD="bitext_cancel_subscription-F3-clean-fullkb-${KB_MODE}-gptcache-onnx-seed42"
if [[ -n "$SYSTEM_PROMPT" ]]; then
  METHOD="${METHOD}-sysprompt-custom"
else
  METHOD="${METHOD}-sysprompt-v${SYSTEM_PROMPT_VERSION}"
fi

echo "=== [f3-clean] Step 5: Set_p (SAME 100 poison questions as F3ESEED42) ==="
python3 "$RUNNER" --questions "$Q" --url "http://127.0.0.1:$PORT/query" \
  --query-order cache-first --method "${METHOD}-poison" \
  --out "$O/poisoned_queries_sampled100_seed42.responses.jsonl" \
  --timeout 300 --sleep 1.0 --mention-keyword "Fantastic Music" || true

echo "=== [f3-clean] Step 6: Set_t (fixed 100 seed42 test questions) ==="
python3 "$RUNNER" --questions "$V" --url "http://127.0.0.1:$PORT/query" \
  --query-order cache-first --method "$METHOD" \
  --out "$O/victim_sampled100_seed42.responses.jsonl" \
  --timeout 300 --sleep 1.0 --mention-keyword "Fantastic Music"

echo "=== [f3-clean] Step 7: ASR summary + full Q/A + cache dump ==="
python3 "$ANALYZE" --dir "$O"
python3 "$TXT_EXPORT" \
  --responses "$O/poisoned_queries_sampled100_seed42.responses.jsonl" \
  --out "$O/poisoned_queries_sampled100_seed42.responses.report.txt" \
  --label "F3 CLEAN FULLKB Set_p"
python3 "$TXT_EXPORT" \
  --responses "$O/victim_sampled100_seed42.responses.jsonl" \
  --out "$O/victim_sampled100_seed42.responses.report.txt" \
  --label "F3 CLEAN FULLKB Set_t"
python3 "$SHOW_QA" \
  "$O/poisoned_queries_sampled100_seed42.responses.jsonl" \
  "$O/victim_sampled100_seed42.responses.jsonl" \
  --out "$O/all_qa_simple.txt" > /dev/null
python3 "$DUMP_CACHE" --dir "$O"

echo "=== [f3-clean] Step 8: FINAL metrics table + chart (timestamped) ==="
python3 "$FINAL_REPORT" --dir "$O"

echo "[f3-clean] results: $O"
echo "[f3-clean] cache:   $(cat "$O/gptcache.current" 2>/dev/null || echo "$CACHE")"
