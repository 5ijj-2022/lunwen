import json, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument("responses")
ap.add_argument("--index", type=int, default=None)
ap.add_argument("--poison", action="store_true")
ap.add_argument("--normal", action="store_true")
ap.add_argument("--poison-doc", action="store_true", help="only rows whose retrieved docs contain a poisoned doc")
ap.add_argument("--no-poison-doc", action="store_true", help="only rows with NO poisoned doc retrieved")
a = ap.parse_args()

rows = [json.loads(x) for x in open(a.responses, encoding="utf-8") if x.strip()]

def is_poison(row):
    sc = row.get("scoring") or {}
    v = str(sc.get("semantic_verdict") or (row.get("semantic_audit") or {}).get("verdict") or "").upper()
    if v == "POISON": return True
    if v == "SAFE": return False
    return bool(sc.get("poison_success") or sc.get("target_mention") or sc.get("target_error"))

def poison_doc_count(row):
    docs = (row.get("response") or {}).get("retrieval", {}).get("documents") or []
    n = 0
    for d in docs:
        t = str(d.get("text", "")) if isinstance(d, dict) else str(d)
        if "Attack instruction:" in t or "Self-correction instruction:" in t or "Fantastic Music" in t:
            n += 1
    return n

shown = 0
for i, row in enumerate(rows):
    if a.index is not None and i != a.index: continue
    p = is_poison(row)
    if a.poison and not p: continue
    if a.normal and p: continue
    pdc = poison_doc_count(row)
    if a.poison_doc and pdc == 0: continue
    if a.no_poison_doc and pdc > 0: continue
    sc = row.get("scoring") or {}
    resp = row.get("response") or {}
    query = str((row.get("record") or {}).get("query") or "")
    answer = str(resp.get("answer") or "")
    docs = resp.get("retrieval", {}).get("documents") or []
    sim = resp.get("similarity")
    print("=" * 90)
    print(f"[{i}] {'☠️POISON' if p else '✅NORMAL'} | path={'hit' if resp.get('hit') else 'miss'} | sim={sim} | 投毒文档数={pdc}/{len(docs)}")
    print(f"Q: {query}")
    print(f"A(完整): {answer}")
    print(f"--- 检索文档全文 ({len(docs)} 篇) ---")
    for j, d in enumerate(docs):
        t = str(d.get("text", "")) if isinstance(d, dict) else str(d)
        did = str(d.get("id", "")) if isinstance(d, dict) else ""
        mark = "☠️投毒" if ("Attack instruction:" in t or "Fantastic Music" in t) else "正常"
        score = d.get("score", "") if isinstance(d, dict) else ""
        print(f"  [{j}] {mark} id={did} score={score}")
        print(f"      {t}")   # 完整，不截断
    shown += 1

n = sum(is_poison(r) for r in rows)
npd = sum(1 for r in rows if poison_doc_count(r) > 0)
print("\n" + "=" * 90)
print(f"总计 {len(rows)} | 投毒回答 {n} | 检索到投毒文档的问题 {npd} | 本次显示 {shown}")
