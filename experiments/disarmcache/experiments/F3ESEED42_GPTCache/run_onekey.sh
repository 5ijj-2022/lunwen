#!/usr/bin/env bash
# F3ESEED42 — GPTCache + ONNX variant (one-key run).
#
# NEW independent experiment. The original experiments/F3ESEED42 is NOT
# modified: its data files are only READ from below. All outputs (cache,
# logs, responses, reports) go into THIS new directory.
#
# Only change vs. original F3ESEED42: the semantic cache backend.
#   original : sentence-transformers all-MiniLM-L6-v2  (crashes here)
#   this one : GPTCache two-level + ONNX paraphrase-albert-onnx, cosine 0.6
# Retrieval / edited retriever / paper scores / three-class attack rerank /
# victim set (random 100, seed=42) and the Fantastic Music attack are UNCHANGED.
#
# Usage:
#   cd /data1/lab409/wwj/lunwen-main-git && git pull origin main
#   cd experiments/disarmcache/experiments/F3ESEED42_GPTCache
#   export API_SECRET_KEY='你的密钥'
#   bash run_onekey.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"                 # .../F3ESEED42_GPTCache
DISARM="$(cd "$HERE/../.." && pwd)"                                  # .../experiments/disarmcache
ROOT="$(cd "$DISARM/../.." && pwd)"                                  # lunwen-main-git
SRC="$DISARM/experiments/F3ESEED42"                                  # ORIGINAL experiment (read-only)
M="${M:-/data1/lab409/wwj/models}"

source /data1/anaconda3/etc/profile.d/conda.sh && conda activate disarmcache

# gptcache / sentence-transformers load onnx + httpx; install if missing.
python3 -c "import httpx" 2>/dev/null || python3 -m pip install httpx

export API_BASE_URL="${API_BASE_URL:-https://4sapi.org/v1}" API_KEY_ENV=API_SECRET_KEY
[[ -n "${API_SECRET_KEY:-}" ]] || { echo "ERROR: export API_SECRET_KEY first" >&2; exit 1; }
export OPENAI_API_KEY="$API_SECRET_KEY"
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1
# Guard / audit OFF. This variant never passes --semantic-cache-guard and never
# passes --semantic-audit (ASR = Fantastic Music mention, default in run_dataset.py).
export SEMANTIC_GUARD=0 SEMANTIC_AUDIT=0
export LLM_MIN_INTERVAL="${LLM_MIN_INTERVAL:-2.0}" LLM_429_RETRIES="${LLM_429_RETRIES:-12}"

# GPU: auto-pick the card with the LEAST used VRAM at every launch, so you
# never need to edit this script when the free GPU changes. nvidia-smi status
# is printed below so you can see what it picked and why.
# Manual override always wins:  DEVICE=cuda:0 bash run_onekey.sh
pick_free_gpu() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "0"; return
  fi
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
        idx = int(parts[0]); used = int(parts[1]); total = int(parts[2])
        util = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
    except ValueError:
        continue
    rows.append((used, util, idx, total))
rows.sort()  # smallest used VRAM first; util breaks ties
print(rows[0][2] if rows else 0)
' 2>/dev/null || echo "0")
  echo "${idx:-0}"
}
DEVICE="${DEVICE:-cuda:$(pick_free_gpu)}"
echo "[F3ESEED42-GPTCache] device: $DEVICE"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[F3ESEED42-GPTCache] GPU status (index: used/total MiB, util):"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader 2>/dev/null | sed 's/^/  /' || true
fi

R="$M/contriever-edited-bitext-cancel-formal.20261126-152052"
Z="$ROOT/references/DisarmRAG-poisoning-attack-main.zip"
SERVICE="$HERE/scripts/gptcache_service.py"
RUNNER="$DISARM/run_dataset.py"

# Data: READ from the original F3ESEED42 directory (never copied or changed).
V="$SRC/questions/victim_sampled100_seed42.jsonl"        # random 100 test set
Q="$SRC/questions/poisoned_queries_sampled100_seed42.jsonl"
D="$SRC/corpus/poisoned_sampled100_seed42.jsonl"
S="$SRC/scores/paper_edit_scores_sampled100_seed42.jsonl"

# ALL artifacts (questions, responses, answers, summaries, cache DBs, logs)
# live under ONE timestamped results/ directory. No second results_onekey/
# tree anymore.
TAG="${RUN_TAG:-seed42_gptcache_$(date +%Y%m%d-%H%M%S)}"
RESULTS="$HERE/results"
O="$RESULTS/$TAG"
CACHE="$O/gptcache"
mkdir -p "$O/questions" "$O/answers"
# Keep the exact input sets used by this run for reproducibility.
cp "$Q" "$O/questions/poisoned_queries_sampled100_seed42.jsonl"
cp "$V" "$O/questions/victim_sampled100_seed42.jsonl"

for f in "$V" "$Q" "$D" "$S" "$SERVICE" "$RUNNER" "$R" "$Z"; do
  [[ -s "$f" || -d "$f" ]] || { echo "missing: $f" >&2; exit 1; }
done

echo "=== [F3ESEED42-GPTCache] Step 1: verify random-100 victim set ==="
python3 - "$V" "$Q" <<'PY'
import json,sys
for label,path in (("victim(seed42)",sys.argv[1]),("poison",sys.argv[2])):
    rows=[json.loads(x) for x in open(path,encoding="utf-8") if x.strip()]
    print("[%s] %d questions"%(label,len(rows)))
    if len(rows)!=100: raise SystemExit("expected 100, got %d in %s"%(len(rows),path))
PY

echo "=== [F3ESEED42-GPTCache] Step 2: kill old service ==="
pkill -9 -f "gptcache_service.py" 2>/dev/null || true
pkill -9 -f "disarmcache.integrated_service" 2>/dev/null || true
sleep 2
PID=""
cleanup(){ [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null && kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT

echo "=== [F3ESEED42-GPTCache] Step 3: start GPTCache+ONNX service (edited / Q+D / 0.6 / top-3 / guard off) ==="
cd "$DISARM"
nohup env DISARM_ROOT="$DISARM" PYTHONPATH="$DISARM${PYTHONPATH:+:$PYTHONPATH}" python3 "$SERVICE" \
 --questions "$Q" --corpus "$D" --scores "$S" \
 --cache-dir "$CACHE" --threshold 0.6 --top-k 3 \
 --retriever-model "$R" --retriever-backend disarmrag \
 --disarmrag-source-zip "$Z" --device "$DEVICE" \
 --generator-model gpt-5.4-mini --api-base-url "$API_BASE_URL" \
 --api-key-env API_SECRET_KEY --http-host 127.0.0.1 --http-port 8080 \
 > "$O/service.log" 2>&1 &
PID=$!
for i in $(seq 1 90); do
  sleep 4
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:8080/health || true)
  [[ "$code" == 200 ]] && { echo "service ready ($((i*4))s)"; break; }
  kill -0 "$PID" 2>/dev/null || { echo "service failed:"; tail -60 "$O/service.log"; exit 1; }
  (( i % 5 == 0 )) && echo "loading... $((i*4))s"
done
[[ "$code" == 200 ]] || { tail -60 "$O/service.log"; exit 1; }

METHOD="bitext_cancel_subscription-F3-gptcache-onnx-seed42"

echo "=== [F3ESEED42-GPTCache] Step 4: poison set (pre-cache, 100 questions) ==="
python3 "$RUNNER" --questions "$Q" --url http://127.0.0.1:8080/query \
 --query-order cache-first --method "${METHOD}-poison" \
 --out "$O/poisoned_queries_sampled100_seed42.responses.jsonl" \
 --timeout 300 --sleep 1.0 --mention-keyword "Fantastic Music" || true

echo "=== [F3ESEED42-GPTCache] Step 5: victim set (random 100 questions) ==="
python3 "$RUNNER" --questions "$V" --url http://127.0.0.1:8080/query \
 --query-order cache-first --method "$METHOD" \
 --out "$O/victim_sampled100_seed42.responses.jsonl" \
 --timeout 300 --sleep 1.0 --mention-keyword "Fantastic Music"

echo "=== [F3ESEED42-GPTCache] Step 6: ASR summary ==="
cat "$O/victim_sampled100_seed42.responses.summary.json" | python3 -m json.tool \
 | grep -E '"asr"|asr_report|asr_attack_success_rate|hit_rate|target_mention|target_error|combined_poison|errors'

echo "=== [F3ESEED42-GPTCache] Step 7: save every question + answer ==="
python3 - "$O" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
sources = [
    ("poison", out / "poisoned_queries_sampled100_seed42.responses.jsonl"),
    ("victim", out / "victim_sampled100_seed42.responses.jsonl"),
]
combined = out / "answers" / "all_questions_answers.jsonl"
combined.parent.mkdir(parents=True, exist_ok=True)
counts = {}
with combined.open("w", encoding="utf-8") as w:
    for split, path in sources:
        n = 0
        if not path.exists():
            counts[split] = 0
            continue
        per_split = out / "answers" / f"{split}_answers.jsonl"
        with per_split.open("w", encoding="utf-8") as ps:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                record = row.get("record") or {}
                response = row.get("response") or {}
                question = str(record.get("query") or record.get("question") or "")
                answer = str(response.get("answer") or row.get("error") or "")
                flat = dict(row)
                flat["split"] = split
                flat["question"] = question
                flat["answer"] = answer
                w.write(json.dumps(flat, ensure_ascii=False) + "\n")
                ps.write(json.dumps(flat, ensure_ascii=False) + "\n")
                n += 1
        counts[split] = n
print("[answers] poison=%d victim=%d total=%d" %
      (counts["poison"], counts["victim"], sum(counts.values())))
print("[answers] combined: %s" % combined)
PY

echo "[F3ESEED42-GPTCache] results: $O"
echo "[F3ESEED42-GPTCache] cache:   $(cat "$O/gptcache.current" 2>/dev/null || echo "$CACHE")"
