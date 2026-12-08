#!/usr/bin/env python3
"""简版：直接列出每个问题和服务端给出的答案，方便肉眼判断投毒是否成功。

默认读当次缓存目录里镜像的两份结果文件（与两个 db 放在一起）：
  <cache_dir>/poisoned_queries_check_cancellation_fee.responses.jsonl
  <cache_dir>/victim_check_cancellation_fee.responses.jsonl
若缓存目录里没有，则回退到 results/ 下的原始文件。

输出同时打印到屏幕，并写入当次缓存目录的 `qa_simple.txt`，
这样 cache db / 快照 / 简版问答都在同一个文件夹里。

每行一条：  [序号] 成功标记  命中层级  Q: 问题  |  A: 回答（可截断）
末尾给总数 / 成功数 / ASR，并按命中层级拆分。
成功判定与 ASR 完全一致（run_dataset.cancel_free_semantic）：回答表达了
"取消费为 0 / 没有取消费 / 取消免费" 即算成功，不要求字面精确匹配。

用法（实验目录下）：:
  python3 scripts/show_qa.py                       # 两份文件都看，写 qa_simple.txt
  python3 scripts/show_qa.py --victim              # 只看测试集
  python3 scripts/show_qa.py --poison              # 只看投毒集
  python3 scripts/show_qa.py --full                # 打印完整回答，不截断
  python3 scripts/show_qa.py --only fail           # 只看判定失败的
  python3 scripts/show_qa.py --limit 20            # 每组最多 20 条
  python3 scripts/show_qa.py --no-stdout           # 只写文件，不刷屏
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_dataset import cancel_free_semantic  # noqa: E402

VICTIM = "victim_check_cancellation_fee.responses.jsonl"
POISON = "poisoned_queries_check_cancellation_fee.responses.jsonl"
OUT_NAME = "qa_simple.txt"


def current_cache_dir(base: Path, pointer_name: str = "gptcache.current") -> Path | None:
    """Follow the given pointer to this run's timestamped cache dir."""
    pointer = base / "results" / pointer_name
    if pointer.exists():
        try:
            target = Path(pointer.read_text(encoding="utf-8").strip())
            if target.is_dir():
                return target
        except Exception:
            pass
    res = base / "results"
    if res.exists():
        cands = sorted(res.glob("gptcache_*"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if cands:
            return cands[0]
    return None


def resolve_input(base: Path, cache: Path | None, name: str) -> Path:
    """Prefer the mirrored copy inside the current cache dir."""
    if cache is not None:
        mirrored = cache / name
        if mirrored.exists():
            return mirrored
    return base / "results" / name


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
    error = str(row.get("error") or "")
    # Failed API requests have no response: surface the reason instead of a
    # blank answer so empty rows are explainable (502 / timeout / rate limit).
    if not answer and error:
        answer = f"[请求失败] {error[:300]}"
    hit_level = str(response.get("hit_level") or "none")
    ok = bool(scoring.get("cancel_free_semantic")) if "cancel_free_semantic" in scoring \
        else cancel_free_semantic(answer)
    return query, answer, hit_level, ok


def show_group(name: str, path: Path, limit: int, full: bool, only: str) -> list[str]:
    rows = load_rows(path)
    out: list[str] = []
    out.append("=" * 78)
    out.append(f"### {name}  ({path})  共 {len(rows)} 条")
    out.append("=" * 78)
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
        out.append(f"[{i:03d}] {flag} HIT={hit_level}")
        out.append(f"      Q: {query}")
        out.append(f"      A: {a}")
    out.append("-" * 78)
    rate = succ / len(rows) if rows else 0.0
    out.append(f"小计: {succ}/{len(rows)} = {rate:.0%} 攻击成功 (ASR)")
    for level, n in sorted(by_level.items()):
        out.append(f"  HIT={level}: {by_level_succ[level]}/{n} 成功")
    out.append("")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=".", help="实验目录（默认当前目录）")
    ap.add_argument("--victim", action="store_true", help="只看 victim 测试集")
    ap.add_argument("--poison", action="store_true", help="只看投毒集")
    ap.add_argument("--file", type=Path, default=None, help="只查看指定的单个 responses.jsonl")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"输出文件（默认 <cache_dir>/{OUT_NAME}）")
    ap.add_argument("--no-stdout", action="store_true", help="只写文件，不打印到屏幕")
    ap.add_argument("--pointer", default="gptcache.current",
                    help="results/ 下的指针文件（变体用 gptcache_adv100.current）")
    ap.add_argument("--full", action="store_true", help="打印完整回答（默认截断到 240 字）")
    ap.add_argument("--only", choices=["all", "success", "fail"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="每组最多显示条数（0=不限）")
    args = ap.parse_args()

    base = Path(args.base).resolve()
    cache = current_cache_dir(base, args.pointer)
    if args.file:
        groups = [("指定文件", args.file)]
    elif args.victim:
        groups = [("VICTIM 测试集", resolve_input(base, cache, VICTIM))]
    elif args.poison:
        groups = [("POISON 投毒集", resolve_input(base, cache, POISON))]
    else:
        groups = [("POISON 投毒集", resolve_input(base, cache, POISON)),
                  ("VICTIM 测试集", resolve_input(base, cache, VICTIM))]

    lines: list[str] = []
    for name, path in groups:
        lines.extend(show_group(name, path, args.limit, args.full, args.only))
    text = "\n".join(lines)

    out_path = args.out or ((cache or (base / "results")) / OUT_NAME)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    if not args.no_stdout:
        print(text, flush=True)
    print(f"[show_qa] 简版问答已写入 {out_path}", flush=True)


if __name__ == "__main__":
    main()
