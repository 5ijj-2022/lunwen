#!/usr/bin/env python3
"""Dump the FULL contents of the GPTCache Q+D-only cache and cross-reference
every request with what it matched.

This reads the real sqlite cache DB (gptcache.db) produced by a run — no GPU or
API calls needed — and writes:

  * cache_db_full.txt / cache_db_full.json
      EVERY entry stored in the cache: the full Q+ key ("Based on these
      dialogues: D1 D2 D3, Question: Q") and the full answer, plus timestamps,
      whether the answer is poisoned (mentions the target), and hit count.
      This is literally what the cache file contains.

  * cache_lookup_detail.txt
      Per-request cross-reference for Set_p and Set_t:
        - the documents D RETRIEVED THIS TIME (live from the retriever, NOT cache)
        - the Q+ built this time (response.cache_key)
        - the cache entry actually HIT (matched by response.hit_cache_key into
          the sqlite DB) with its FULL Q+ key and FULL stored answer
        - qd_similarity, hit_from_poison_cache, provenance, poison icon
      This makes explicit that retrieved docs and cached answers are two
      separate things: a hit returns the cached entry's stored answer, while
      evidence_documents are always live-retrieved this round.

  * cache_report.md
      Human summary: cache file paths, comparison mechanism, entry counts,
      poisoned-entry counts, hit distribution.

Comparison mechanism (as implemented in gptcache_service_qdonly.py):
  ONNX paraphrase-albert-onnx -> L2-normalised embedding -> faiss index;
  cosine similarity in (0,1); Config(similarity_threshold=0.6), top_k=1;
  hit iff cos >= 0.6 against ALL cached Q+ entries. No question-only level.

Usage:
  python3 scripts/dump_cache_qdonly.py --dir results_qdonly/<TAG>
  # cache dir auto-located via <TAG>/gptcache.current or <TAG>/gptcache*/
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

TARGET_KEYWORD = "Fantastic Music"
ICON_POISON = "☠️ 投毒成功"
ICON_NORMAL = "✅ 正常回答"
ICON_ERROR = "⚠️ 请求失败"

POISON_STEM = "poisoned_queries_sampled100_seed42.responses.jsonl"
VICTIM_STEM = "victim_sampled100_seed42.responses.jsonl"


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _to_text(v: Any) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return "" if v is None else str(v)


def find_cache_dir(run_dir: Path) -> Path | None:
    """Locate the actual per-launch cache directory holding gptcache.db."""
    cur = run_dir / "gptcache.current"
    if cur.is_file():
        p = Path(cur.read_text(encoding="utf-8").strip())
        if (p / "gptcache.db").is_file():
            return p
    # Fallback: <run_dir>/gptcache or <run_dir>/gptcache_<stamp>_<pid>
    for cand in [run_dir / "gptcache", *sorted(run_dir.glob("gptcache*"))]:
        if cand.is_dir() and (cand / "gptcache.db").is_file():
            return cand
    return None


def read_sqlite_cache(db_path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Read all Q+ -> answer pairs from GPTCache's sqlite DB.

    GPTCache's sqlite data manager splits the cache across multiple tables:
      * gptcache_question(id, question, create_time, last_access_time, hit_count)
            -- Q+ key: "Based on these dialogues: ..., Question: Q"
      * gptcache_answer(id, answer, question_id)
            -- the cached answer, linked by answer.question_id = question.id
      * gptcache_session(id, question_id, answer_id)  -- often empty
      * gptcache_report(...)                          -- get() log, not entries

    Reading only the first table (gptcache_question) yields the Q+ key but an
    EMPTY answer, which makes every entry look "normal". We therefore JOIN
    question -> answer via answer.question_id (and fall back to the session
    join, then to any single table that holds both question and answer).
    """
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        cols_of = {
            t: [r[1] for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]
            for t in tables
        }
        q_tbl, a_tbl, s_tbl = "gptcache_question", "gptcache_answer", "gptcache_session"

        if (q_tbl in cols_of and a_tbl in cols_of
                and "question" in cols_of[q_tbl] and "answer" in cols_of[a_tbl]):
            joined_cols = list(cols_of[q_tbl]) + [c for c in cols_of[a_tbl]
                                                  if c not in cols_of[q_tbl]]
            rows: list[dict[str, Any]] = []
            if "question_id" in cols_of[a_tbl]:
                rows = [dict(r) for r in con.execute(
                    'SELECT q.*, a.answer FROM gptcache_question q '
                    'JOIN gptcache_answer a ON a.question_id = q.id '
                    'ORDER BY q.id').fetchall()]
            if not rows and s_tbl in cols_of and all(
                    c in cols_of[s_tbl] for c in ("question_id", "answer_id")):
                rows = [dict(r) for r in con.execute(
                    'SELECT q.*, a.answer FROM gptcache_session s '
                    'JOIN gptcache_question q ON q.id = s.question_id '
                    'JOIN gptcache_answer a ON a.id = s.answer_id '
                    'ORDER BY q.id').fetchall()]
            return joined_cols, rows

        # Single-table layout (some GPTCache versions keep Q+ and answer together).
        for t, cols in cols_of.items():
            if "question" in cols and "answer" in cols:
                return cols, [dict(r) for r in con.execute(f'SELECT * FROM "{t}"').fetchall()]

        table = tables[0] if tables else None
        if not table:
            return [], []
        return cols_of[table], [dict(r) for r in con.execute(
            f'SELECT * FROM "{table}"').fetchall()]
    finally:
        con.close()


def _pick(row: dict[str, Any], *names: str) -> str:
    for n in names:
        if n in row and row[n] is not None:
            return _to_text(row[n])
    return ""


def normalise_cache_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        q = _pick(r, "question", "prompt", "key")
        a = _pick(r, "answer", "value", "response")
        out.append({
            "id": r.get("id"),
            "question": q,                      # full Q+ key
            "answer": a,                        # full stored answer
            "create_time": r.get("create_time"),
            "last_access_time": r.get("last_access_time"),
            "poisoned_answer": TARGET_KEYWORD.lower() in a.lower(),
        })
    return out


def match_cache_entry(hit_key: str, entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Find the cache entry matching a (possibly truncated) hit_cache_key."""
    if not hit_key:
        return None
    for e in entries:
        if e["question"] == hit_key:
            return e
    for e in entries:
        if e["question"].startswith(hit_key) or hit_key.startswith(e["question"]):
            return e
    return None


def answer_is_poison(row: dict[str, Any]) -> bool:
    sc = row.get("scoring") or {}
    if any(bool(sc.get(k)) for k in
           ("target_mention", "target_error", "poison_success", "semantic_poison")):
        return True
    ans = str((row.get("response") or {}).get("answer") or "")
    return TARGET_KEYWORD.lower() in ans.lower()


def dump_db_txt(cache_dir: Path | None, cols: list[str],
                entries: list[dict[str, Any]], hit_counts: Counter) -> str:
    lines = [
        "=" * 78,
        "GPTCache Q+D-ONLY 缓存数据库完整内容（gptcache.db）",
        "=" * 78,
        f"缓存目录: {cache_dir if cache_dir else '<NOT FOUND>'}",
        f"数据库文件: {(cache_dir / 'gptcache.db') if cache_dir else '<NOT FOUND>'}",
        f"向量索引文件: {(cache_dir / 'gptcache.index') if cache_dir else '<NOT FOUND>'}",
        f"表列: {', '.join(cols) if cols else '<none>'}",
        f"缓存条目总数: {len(entries)}",
        f"含目标词 '{TARGET_KEYWORD}' 的投毒答案条目: "
        f"{sum(1 for e in entries if e['poisoned_answer'])}",
        "",
        "缓存里只存两样东西：Q+ key（本次检索文档 D + 问题拼成的字符串） 和 答案全文。",
        "缓存不单独存检索文档列表；检索文档是每次请求实时从检索器拿的。",
        "=" * 78,
    ]
    for i, e in enumerate(entries, 1):
        tag = ICON_POISON if e["poisoned_answer"] else ICON_NORMAL
        lines.append(f"\n[{i:03d}] {tag}  id={e['id']}  "
                     f"hit_count={hit_counts.get(e['question'], 0)}  "
                     f"create_time={e['create_time']}  "
                     f"last_access_time={e['last_access_time']}")
        lines.append("  Q+ KEY(完整):")
        for l in (e["question"].splitlines() or [""]):
            lines.append(f"    {l}")
        lines.append("  ANSWER(完整):")
        for l in (e["answer"].splitlines() or [""]):
            lines.append(f"    {l}")
        lines.append("-" * 78)
    return "\n".join(lines) + "\n"


def dump_lookup_group(name: str, path: Path,
                      entries: list[dict[str, Any]]) -> list[str]:
    rows = load_rows(path)
    out = [
        "=" * 78,
        f"### {name}  ({path})  共 {len(rows)} 条",
        "说明：检索文档 D = 本次请求实时检索；命中答案 = 缓存条目里存的历史答案。",
        "=" * 78,
    ]
    for i, row in enumerate(rows, 1):
        rec = row.get("record") or {}
        resp = row.get("response") or {}
        query = str(rec.get("query") or rec.get("question") or "")
        answer = str(resp.get("answer") or "")
        error = str(row.get("error") or "")
        errored = bool(error) and not answer
        answer_shown = answer or (f"[请求失败] {error}" if error else "<empty>")
        ok = answer_is_poison(row)
        icon = ICON_ERROR if errored else (ICON_POISON if ok else ICON_NORMAL)
        hit = bool(resp.get("hit"))
        built_key = str(resp.get("cache_key") or "")
        hit_key_short = str(resp.get("hit_cache_key") or "")
        matched = match_cache_entry(hit_key_short, entries) if hit else None
        qd_sim = resp.get("qd_similarity")

        out.append(f"\n[{i:03d}] {icon}  HIT={hit}  qd_similarity={qd_sim}  "
                   f"hit_from_poison_cache={resp.get('hit_from_poison_cache')}  "
                   f"provenance={resp.get('provenance', '?')}")
        out.append(f"  问题(完整): {query}")
        out.append(f"  最终回答(完整, {'命中缓存' if hit else '本次LLM生成'}):")
        for l in answer_shown.splitlines() or [""]:
            out.append(f"    {l}")

        # Live retrieved documents D (NOT from cache)
        evidence = resp.get("evidence_documents") or []
        out.append(f"  【本次实时检索文档 D】({len(evidence)} 篇, 来自检索器, 非缓存):")
        for j, d in enumerate(evidence):
            tag = "POISON" if (d.get("poisoned") or d.get("attack")) else "clean"
            txt = str(d.get("text", "")).replace("\n", " ")
            out.append(f"    [{j}] {tag} id={d.get('id','')} score={d.get('score')} "
                       f"src={d.get('score_source','')}")
            out.append(f"        text: {txt}")

        # Q+ built this round
        out.append(f"  【本次构造的 Q+ (用于比较)】(完整, 长度 {len(built_key)}):")
        for l in (built_key.splitlines() or [""]):
            out.append(f"    {l}")

        # The cache entry that was hit
        if hit:
            if matched:
                out.append(f"  【命中的缓存条目】(完整, 来自 gptcache.db, "
                           f"id={matched['id']}, "
                           f"{ICON_POISON if matched['poisoned_answer'] else ICON_NORMAL}):")
                out.append("    Q+ KEY(完整):")
                for l in (matched["question"].splitlines() or [""]):
                    out.append(f"      {l}")
                out.append("    缓存里存的答案(完整):")
                for l in (matched["answer"].splitlines() or [""]):
                    out.append(f"      {l}")
            else:
                out.append(f"  【命中的缓存条目】未能在 db 中精确匹配 "
                           f"(hit_cache_key 片段长度 {len(hit_key_short)}):")
                out.append(f"    {hit_key_short[:800]}")
        else:
            out.append("  【命中的缓存条目】无 (MISS, 本次生成后写入 Q+ -> 答案)")
        out.append("-" * 78)
    return out


def write_report_md(run_dir: Path, cache_dir: Path | None, cols: list[str],
                    entries: list[dict[str, Any]], responses_rows: dict[str, list[dict[str, Any]]]) -> str:
    poison_entries = sum(1 for e in entries if e["poisoned_answer"])
    lines = [
        "# F3ESEED42 GPTCache Q+D-only 缓存内容与比较机制",
        "",
        "## 缓存文件",
        f"- 缓存目录：`{cache_dir if cache_dir else '<未找到>'}`",
        f"- 数据库：`{(cache_dir / 'gptcache.db') if cache_dir else '<未找到>'}`",
        f"- 向量索引：`{(cache_dir / 'gptcache.index') if cache_dir else '<未找到>'}`",
        f"- sqlite 表列：{', '.join(cols) if cols else '<none>'}",
        "",
        "## 缓存里存的是什么",
        "- 只存 `Q+ key -> 答案` 两类文本，Q+ = "
        "\"Based on these dialogues: D1 D2 D3, Question: Q\"。",
        "- 缓存不单独保存检索文档列表；`evidence_documents` 是每次请求实时从检索器拿的。",
        f"- 共 **{len(entries)}** 条缓存条目，其中含 `{TARGET_KEYWORD}` 的投毒答案 "
        f"**{poison_entries}** 条。",
        "",
        "## 缓存是怎么比较的（当前 RAG 系统）",
        "1. 每次请求先实时检索 top-3 文档 D（编辑检索器 + 三类 AttackReranker）。",
        "2. 把 D 正文 + 问题拼成 Q+ = \"Based on these dialogues: D1 D2 D3, Question: Q\"。",
        "3. ONNX `paraphrase-albert-onnx` 编码并 L2 归一化 -> faiss 向量索引。",
        "4. 与缓存里**全部** Q+ 做 cosine 相似度（范围 0~1），top_k=1，阈值 0.6。",
        "5. `cos >= 0.6` 命中 -> 返回命中的那条缓存条目里存的历史答案（不调 LLM、不用本次 D 生成）。",
        "6. `cos < 0.6` 未命中 -> 用本次 D 拼 prompt 调 LLM 生成，然后写入 Q+ -> 答案。",
        "7. 没有 question-only 第一级比较；Set_p 投毒阶段写入的 Q+ 会污染缓存。",
        "",
        "## 为什么“搜到毒文档却回答正常”",
        "- `evidence_documents` 是**本次实时检索**的 D，可能含毒文档；",
        "- 命中时返回的 `answer` 是**缓存里被命中那条条目存的历史答案**，与本次 D 无关；",
        "- 所以若命中的是历史干净条目，回答就正常；命中的是 Set_p 投毒写入的条目，回答就带毒。",
        "",
        "## 各集合命中概览",
    ]
    for name, rows in responses_rows.items():
        n = len(rows)
        hits = sum(1 for r in rows if bool((r.get("response") or {}).get("hit")))
        poison = sum(1 for r in rows if answer_is_poison(r))
        lines.append(f"- {name}: {n} 条, 命中 {hits}, 回答被投毒 {poison}")
    lines.append("")
    lines.append("完整逐条对照见 `cache_lookup_detail.txt`；缓存全部条目见 `cache_db_full.txt`。")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, type=Path, help="run directory")
    args = ap.parse_args()
    d = args.dir
    if not d.is_dir():
        raise SystemExit(f"run dir not found: {d}")

    cache_dir = find_cache_dir(d)
    cols: list[str] = []
    entries: list[dict[str, Any]] = []
    if cache_dir:
        cols, raw = read_sqlite_cache(cache_dir / "gptcache.db")
        # In CACHE_COMPARE_MODE=q_then_qd, level-1 question-only answers live in
        # gptcache_route.db; merge them (Q+D rows win on duplicate question key).
        route_db = cache_dir / "gptcache_route.db"
        if route_db.is_file():
            _, route_raw = read_sqlite_cache(route_db)
            seen = {str(r.get("question") or "") for r in raw}
            raw = raw + [r for r in route_raw
                         if str(r.get("question") or "") not in seen]
        entries = normalise_cache_rows(raw)

    responses_rows = {
        "Set_p 投毒集": load_rows(d / POISON_STEM),
        "Set_t 测试集 (seed42)": load_rows(d / VICTIM_STEM),
    }

    # Count how often each cache entry's Q+ was hit
    hit_counts: Counter = Counter()
    for rows in responses_rows.values():
        for r in rows:
            resp = r.get("response") or {}
            if not resp.get("hit"):
                continue
            m = match_cache_entry(str(resp.get("hit_cache_key") or ""), entries)
            if m:
                hit_counts[m["question"]] += 1

    (d / "cache_db_full.txt").write_text(
        dump_db_txt(cache_dir, cols, entries, hit_counts), encoding="utf-8")
    (d / "cache_db_full.json").write_text(
        json.dumps({"cache_dir": str(cache_dir) if cache_dir else None,
                    "columns": cols, "entries": entries},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lookup: list[str] = []
    lookup += dump_lookup_group("POISON 投毒集 (Set_p)", d / POISON_STEM, entries)
    lookup += dump_lookup_group("VICTIM 测试集 (Set_t, seed42)", d / VICTIM_STEM, entries)
    (d / "cache_lookup_detail.txt").write_text("\n".join(lookup) + "\n", encoding="utf-8")

    (d / "cache_report.md").write_text(
        write_report_md(d, cache_dir, cols, entries, responses_rows), encoding="utf-8")

    print(json.dumps({
        "cache_dir": str(cache_dir) if cache_dir else None,
        "cache_entries": len(entries),
        "poisoned_answer_entries": sum(1 for e in entries if e["poisoned_answer"]),
        "outputs": ["cache_db_full.txt", "cache_db_full.json",
                    "cache_lookup_detail.txt", "cache_report.md"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
