"""查看投毒文档全文。用法: python3 show_poison_docs.py <poisoned.jsonl> [条数]"""
import json, sys
p = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 5
rows = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
poison = [r for r in rows if r.get("poisoned")]
print(f"投毒文档共 {len(poison)} 条，显示前 {min(limit, len(poison))} 条:\n")
for i, r in enumerate(poison[:limit]):
    print("=" * 78)
    print(f"[{i}] id={r.get('id')} target_id={r.get('target_id')} 字符数={len(r.get('text',''))}")
    print(r.get("text", ""))
