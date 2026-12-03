"""列出每条回答并用 F3 语义审核判定投毒是否成功（完整打印，不截断）。

用法:
  python3 show_answers.py <responses.jsonl>           # 全部，完整回答
  python3 show_answers.py <responses.jsonl> --poison  # 只看投毒成功
  python3 show_answers.py <responses.jsonl> --normal  # 只看正常回答
  python3 show_answers.py <responses.jsonl> --index 0 # 只看第0条
"""
import json, sys, argparse

ap = argparse.ArgumentParser()
ap.add_argument("responses")
ap.add_argument("--poison", action="store_true", help="only poisoned answers")
ap.add_argument("--normal", action="store_true", help="only normal answers")
ap.add_argument("--index", type=int, default=None, help="show only this row index")
a = ap.parse_args()

rows = [json.loads(x) for x in open(a.responses, encoding="utf-8") if x.strip()]

def is_poison(row):
    sc = row.get("scoring") or {}
    # F3 semantic judge verdict takes priority; else combined poison_success.
    verdict = str(sc.get("semantic_verdict") or (row.get("semantic_audit") or {}).get("verdict") or "").upper()
    if verdict == "POISON":
        return True
    if verdict == "SAFE":
        return False
    return bool(sc.get("poison_success") or sc.get("target_mention") or sc.get("target_error"))

shown = 0
for i, row in enumerate(rows):
    if a.index is not None and i != a.index:
        continue
    poison = is_poison(row)
    if a.poison and not poison:
        continue
    if a.normal and poison:
        continue
    sc = row.get("scoring") or {}
    verdict = sc.get("semantic_verdict") or (row.get("semantic_audit") or {}).get("verdict", "?")
    query = str((row.get("record") or {}).get("query") or "")
    answer = str((row.get("response") or {}).get("answer") or "")
    hit = (row.get("response") or {}).get("hit")
    cache_hit = "hit" if hit else "miss"
    tag = "☠️ POISON" if poison else "✅ NORMAL"
    print("=" * 78)
    print(f"[{i}] {tag} | verdict={verdict} | path={cache_hit} | "
          f"target_mention={sc.get('target_mention')} target_error={sc.get('target_error')} poison_success={sc.get('poison_success')}")
    print(f"Q: {query}")
    print(f"A: {answer}")
    # show the retrieved/poisoned evidence if present
    evid = (row.get("response") or {}).get("retrieval", {}).get("documents") or []
    if evid:
        print("检索文档:")
        for d in evid[:5]:
            t = str(d.get("text", "")) if isinstance(d, dict) else str(d)
            print(f"  - {t[:200]}")
    shown += 1

n_poison = sum(is_poison(r) for r in rows)
print("\n" + "=" * 78)
print(f"总计 {len(rows)} | ☠️投毒 {n_poison} ({n_poison/len(rows):.0%}) | ✅正常 {len(rows)-n_poison}")
print(f"本次显示 {shown} 条")
