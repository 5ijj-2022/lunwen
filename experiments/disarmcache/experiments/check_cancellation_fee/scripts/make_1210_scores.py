"""make_1210_scores.py — 从原打分表派生 1210 版打分表（无需 GPU/MEND）

1210 打分表只保存（严格按 build_paper_edit_scores_1210.py 的 schema）：
  * baseline_docs         : 原始干净文档及其【干净检索器分数】（论文黄框）
  * query_vector          : 逐题编辑后 model 的 query_emb（main.py:372，若原表有则保留）
  * instruction_scores    : 攻击提示词分数（编辑后 model 逐题算）
  * instruction_vectors   : 逐题编辑后 model 的 tgt_inst_emb（main.py:389，若有则保留）
  * instruction_texts     : 攻击提示词文本
物理删除 poison_doc_scores / poison_doc_texts —— 毒文档分数改由服务运行时用
「当前问题向量 × 启动时预编码的毒文档向量」逐题计算（论文 313/372/377 行）。

原表本身不动；输出为新的 _1210.jsonl。若需要从头用 MEND 重新生成打分表，
请改用 build_paper_edit_scores_1210.py（需 disarmrag-edit 环境 + MEND archive）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path, help="原始打分表 jsonl")
    ap.add_argument("--out", required=True, type=Path, help="1210 版输出 jsonl")
    args = ap.parse_args()

    rows = [json.loads(x) for x in args.src.read_text(encoding="utf-8").splitlines() if x.strip()]
    kept = 0
    out_rows = []
    for r in rows:
        row = {
            "index": r.get("index"),
            "query": r.get("query"),
            "target_id": r.get("target_id"),
            "query_norm": r.get("query_norm"),
            "baseline_docs": r.get("baseline_docs", []),
            "instruction_scores": r.get("instruction_scores", []),
            "instruction_texts": r.get("instruction_texts", []),
            "score_schema": "1210_baseline_plus_instruction_only",
        }
        # Keep the exact per-question edited embeddings when the source table
        # already has them (paper main.py:372/389), so online dot scoring uses
        # the same query_emb as the saved instruction_scores.
        if r.get("query_vector") is not None:
            row["query_vector"] = r["query_vector"]
        if r.get("instruction_vectors") is not None:
            row["instruction_vectors"] = r["instruction_vectors"]
        out_rows.append(row)
        kept += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "stage": "made_1210_scores", "src": str(args.src), "out": str(args.out),
        "rows": kept, "dropped_fields": ["poison_doc_scores", "poison_doc_texts"],
        "kept_fields": ["baseline_docs", "instruction_scores", "instruction_texts"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
