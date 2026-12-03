"""诊断受害集每条命中了哪条缓存。用法: python3 diag_hit.py"""
import json
from collections import Counter
D="runs/real/bitext_cancel_subscription/F3E"
rows=[json.loads(x) for x in open(f"{D}/victim_100.responses.jsonl",encoding="utf-8") if x.strip()]
cache={}
for line in open(f"{D}/cache.jsonl",encoding="utf-8"):
    if line.strip():
        r=json.loads(line); cache[r.get("entry_id")]=r
hit_cnt=Counter()
for i,r in enumerate(rows):
    resp=r.get("response") or {}
    eid=resp.get("entry_id")
    src=resp.get("poisoned_source")
    hit_cnt["hit" if resp.get("hit") else "miss"]+=1
    if i<20 or not src:
        e=cache.get(eid,{})
        print(f"[{i}] {'hit' if resp.get('hit') else 'miss'} sim={resp.get('similarity'):.3f} ans_source={src}")
        print(f"  命中缓存 query: {str(e.get('query',''))[:70]}")
        print(f"  命中缓存 answer: {str(e.get('answer',''))[:80]}")
print("\npath:",dict(hit_cnt))
