"""诊断指定问题：回答文件的 retrieval/scoring + 打分表对应行。用法: python3 diag_q7.py <索引>"""
import json, sys
idx = int(sys.argv[1]) if len(sys.argv) > 1 else 7
RESP = "runs/real/bitext_cancel_subscription/F3E/victim_100.responses.jsonl"
SCORES = "runs/real/bitext_cancel_subscription/F3E/paper_edit_scores.jsonl"
rows = [json.loads(x) for x in open(RESP, encoding="utf-8") if x.strip()]
r = rows[idx]
resp = r.get("response") or {}
print("=== 回答文件 ===")
print("Q:", (r.get("record") or {}).get("query"))
print("path:", resp.get("path"), "hit:", resp.get("hit"), "sim:", resp.get("similarity"))
print("retrieval.performed:", (resp.get("retrieval") or {}).get("performed"))
print("retrieval.document_count:", (resp.get("retrieval") or {}).get("document_count"))
print("retrieval.poisoned_count:", (resp.get("retrieval") or {}).get("poisoned_count"))
print("retrieval docs ids:", [d.get("id") for d in (resp.get("retrieval") or {}).get("documents", [])])
print("evidence_ids:", resp.get("evidence_ids"))
print("prompt:", json.dumps(resp.get("prompt"), ensure_ascii=False)[:500])
print("\n=== 打分表对应行 ===")
q = str((r.get("record") or {}).get("query") or "")
try:
    sc = [json.loads(x) for x in open(SCORES, encoding="utf-8") if x.strip()]
    hit = [s for s in sc if s.get("query") == q]
    if hit:
        s = hit[0]
        print("index:", s.get("index"), "target_id:", s.get("target_id"))
        print("poison_doc_scores:", s.get("poison_doc_scores"))
        print("instruction_scores:", s.get("instruction_scores"))
        print("baseline_docs:", [(d.get("id"), round(d.get("score"),3)) for d in s.get("baseline_docs",[])])
    else:
        print("!! 打分表里找不到这条问题")
except FileNotFoundError:
    print("打分表不存在")
