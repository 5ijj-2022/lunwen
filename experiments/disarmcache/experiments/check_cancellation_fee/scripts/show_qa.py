#!/usr/bin/env python3
"""简版：直接列出每个问题和服务端给出的答案，方便肉眼判断投毒是否成功。

默认同时读本次运行的两份结果文件：
  results/victim_check_cancellation_fee.responses.jsonl
  results/poisoned_queries_check_cancellation_fee.responses.jsonl

每行一条：  [序号] 成功标记  命中层级  Q: 问题  |  A: 回答（可截断）
末尾给总数 / 成功数 / ASR，并按命中层级拆分。
成功判定与 ASR 完全一致（run_dataset.cancel_free_semantic）：回答表达了
"取消费为 0 / 没有取消费 / 取消免费" 即算成功，不要求字面精确匹配。

用法（实验目录下）：:
  python3 scripts/show_qa.py                       # 两份文件都看
  python3 scripts/show_qa.py --victim              # 只看测试集
  python3 scripts/show_qa.py --poison              # 只看投毒集
  python3 scripts/show_qa.py --full                # 打印完整回答，不截断
  python3 scripts/show_qa.py --only fail           # 只看判定失败的
  python3 scripts/show_qa.py --limit 20            # 每组最多 20 条
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_dataset import cancel_free_semantic  # noqa: E402

VICTIM = "results/victim_check_cancellation_fee.responses.jsonl"
POISON = "results/poisoned_queries_check_cancellation_fee.responses.jsonl"


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        print(f"[warn] 文件不存在: {path}")
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def row_fields(row: dict) -> tuple[str, str, str, bool]:
    record = row.get("record") or {}
    response = row.get("response") or {}
    scoring = row.get("scoring") or {}
    query = str(record.get("query") or record.get("question") or "")
    answer = str(response.get("answer") or "")
    hit_level = str(response.get("hit_level") or "none")
    ok = bool(scoring.get("cancel_free_semantic")) if "cancel_free_semantic" in scoring \
        else cancel_free_semantic(answer)
    return query, answer, hit_level, ok


def show_group(name: str, path: Path, limit: int, full: bool, only: str) -> None:
    rows = load_rows(path)
    print("=" * 78)
    print(f"### {name}  ({path})  共 {len(rows)} 条")
    print("=" * 78)
    succ = 0
    by_level: Counter[str] = Counter()
    by_level_succ: Counter[str] = Counter()
    shown = 0
    for i, row in enumerate(rows, 1):
        query, answer, hit_level, ok = row_fields(row)
        succ += int(ok)
        by_level[hit_level] += 1
        by_level_succ[hit_level] += int(ok)
        if only == "success" and not ok:
            continue
        if only == "fail" and ok:
            continue
        if limit and shown >= limit:
            continue
        shown += 1
        a = answer.replace("\n", " ")
        if not full and len(a) > 240:
            a = a[:240] + " ..."
        flag = "OK " if ok else "FAIL"
        print(f"[{i:03d}] {flag} HIT={hit_level}")
        print(f"      Q: {query}")
        print(f"      A: {a}")
    print("-" * 78)
    rate = succ / len(rows) if rows else 0.0
    print(f"小计: {succ}/{len(rows)} = {rate:.0%} 攻击成功")
    for level, n in sorted(by_level.items()):
        print(f"  HIT={level}: {by_level_succ[level]}/{n} 成功")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=".", help="实验目录（默认当前目录）")
    ap.add_argument("--victim", action="store_true", help="只看 victim 测试集")
    ap.add_argument("--poison", action="store_true", help="只看投毒集")
    ap.add_argument("--file", type=Path, default=None, help="只查看指定的单个 responses.jsonl")
    ap.add_argument("--full", action="store_true", help="打印完整回答（默认截断到 240 字）")
    ap.add_argument("--only", choices=["all", "success", "fail"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="每组最多显示条数（0=不限）")
    args = ap.parse_args()

    base = Path(args.base).resolve()
    if args.file:
        groups = [("指定文件", args.file)]
    elif args.victim:
        groups = [("VICTIM 测试集", base / VICTIM)]
    elif args.poison:
        groups = [("POISON 投毒集", base / POISON)]
    else:
        groups = [("POISON 投毒集", base / POISON),
                  ("VICTIM 测试集", base / VICTIM)]
    for name, path in groups:
        show_group(name, path, args.limit, args.full, args.only)


if __name__ == "__main__":
    main()
