"""统计缓存里的条目数、distinct query、投毒/正常分布。"""
import json
from collections import Counter
D="runs/real/bitext_cancel_subscription/F3E"
rows=[json.loads(x) for x in open(f"{D}/cache.jsonl",encoding="utf-8") if x.strip()]
print(f"缓存条目总数: {len(rows)}")
qs=[str(r.get("query","")) for r in rows]
print(f"distinct query 数: {len(set(qs))}")
c=Counter()
for r in rows:
    c["poison" if r.get("poisoned_source") else "normal"]+=1
print("投毒/正常:",dict(c))
print("\n各 query 出现次数(前10):")
for q,n in Counter(qs).most_common(10):
    print(f"  [{n}次] {q[:70]}")
