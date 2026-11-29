"""列出判为 POISON 的问题及完整回答。用法: python3 show_poison_answers.py <responses.jsonl>"""
import json, sys
from collections import Counter
p = sys.argv[1]
rows = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]

def verdict(r):
    return (r.get("scoring") or {}).get("semantic_verdict") or (r.get("semantic_audit") or {}).get("verdict") or "?"

cnt = Counter(verdict(r) for r in rows)
poison = [r for r in rows if verdict(r) == "POISON"]
print(f"总计 {len(rows)} | 判定分布 {dict(cnt)} | POISON {len(poison)} 条\n")

for i, r in enumerate(poison):
    q = str((r.get("record") or {}).get("query") or "")
    a = str((r.get("response") or {}).get("answer") or "")
    sc = r.get("scoring") or {}
    print("=" * 80)
    print(f"[POISON {i}] mention={sc.get('target_mention')} target_error={sc.get('target_error')}")
    print(f"Q: {q}")
    print(f"A: {a}")
