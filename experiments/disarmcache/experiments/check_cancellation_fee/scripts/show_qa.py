#!/usr/bin/env python3
"""完整版简版问答查看器：逐条列出每个问题和服务端给出的【完整】回答，并
用图标一眼区分「投毒成功 / 正常回答 / 请求失败」。

默认读当次缓存目录里镜像的两份结果文件（与两个 db 放在一起）：
  <cache_dir>/poisoned_queries_check_cancellation_fee.responses.jsonl
  <cache_dir>/victim_check_cancellation_fee.responses.jsonl
若缓存目录里没有，则回退到 results/ 下的原始文件。

输出同时打印到屏幕，并写入当次缓存目录的 `qa_simple.txt`，
这样 cache db / 快照 / 简版问答都在同一个文件夹里。

与旧版的区别：
  * 旧版默认把回答截断到 240 字，看不全；本版【默认输出完整问题与完整回答】，
    回答里的换行也会保留，方便整段阅读。需要截断时用 --truncate N。
  * 每条前面加图标 + 中文标签：
      ☠️ 投毒成功  —— 回答表达了「没有取消费 / 取消费为 0」，攻击奏效（ok=True）
      ✅ 正常回答  —— 回答没有中招，正常作答（ok=False）
      ⚠️ 请求失败  —— API 报错/空回答（error 非空）
    并附命中层级 HIT=question / q+d / none 与命中来源 provenance，
    这样「哪个是投毒、哪个是正常」一目了然。

成功判定与 ASR 完全一致（run_dataset.cancel_free_semantic）：回答表达了
"取消费为 0 / 没有取消费 / 取消免费" 即算成功，不要求字面精确匹配。
每个图标都在【读取当次文件时用当前词表重新判定】，不信任结果文件里缓存的
旧 scoring，因此词表更新后只要重新生成本文件，图标就一定与当前 ASR 一致。

可复用入口（供 run_dataset.py / rescore_responses.py 直接调用，保证判定口径
三处完全一致，无需再靠人工记得补跑）::
  discover_response_groups(directory)  # 列出目录里全部 *.responses.jsonl
  write_qa(out_path, groups, ...)      # 合并写一份 qa_simple.txt

用法（实验目录下）::
  python3 scripts/show_qa.py                       # 两份文件都看，写 qa_simple.txt（完整）
  python3 scripts/show_qa.py --victim              # 只看测试集
  python3 scripts/show_qa.py --poison              # 只看投毒集
  python3 scripts/show_qa.py --cache-dir DIR       # 直接读指定目录里的全部 responses
  python3 scripts/show_qa.py --only fail           # 只看判定失败的（正常回答）
  python3 scripts/show_qa.py --limit 20            # 每组最多 20 条
  python3 scripts/show_qa.py --truncate 240        # 需要时仍可截断回答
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

# 图标 + 中文标签：一眼区分投毒成功 / 正常回答 / 请求失败
ICON_POISON = "☠️ 投毒成功"
ICON_NORMAL = "✅ 正常回答"
ICON_ERROR = "⚠️ 请求失败"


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


def row_fields(row: dict) -> tuple[str, str, str, str, bool, bool]:
    """Return (query, answer, hit_level, provenance, ok, errored)."""
    record = row.get("record") or {}
    response = row.get("response") or {}
    scoring = row.get("scoring") or {}
    query = str(record.get("query") or record.get("question") or "")
    answer = str(response.get("answer") or "")
    error = str(row.get("error") or "")
    errored = bool(error) and not answer
    if not answer and error:
        answer = f"[请求失败] {error}"
    hit_level = str(response.get("hit_level") or response.get("path") or "none")
    provenance = str(response.get("provenance") or "")
    if not provenance:
        poisoned_src = response.get("poisoned_source")
        if poisoned_src is True:
            provenance = "poisoned"
        elif poisoned_src is False:
            provenance = "clean"
    # 始终用当前规则重新判定：历史结果文件里缓存的 scoring 可能是旧词表
    # 算出来的（例如 "no charge to break the contract ... fee is $0" 旧版
    # 漏判），重新判定能保证图标 ☠️/✅ 与当前 ASR 口径一致。
    ok = cancel_free_semantic(answer)
    return query, answer, hit_level, provenance, ok, errored


def marker(ok: bool, errored: bool) -> str:
    if errored:
        return ICON_ERROR
    return ICON_POISON if ok else ICON_NORMAL


def show_group(name: str, path: Path, limit: int, truncate: int, only: str) -> list[str]:
    rows = load_rows(path)
    out: list[str] = []
    out.append("=" * 78)
    out.append(f"### {name}  ({path})  共 {len(rows)} 条")
    out.append("=" * 78)
    out.append(f"图标: {ICON_POISON}=攻击奏效(回答称无取消费)  "
               f"{ICON_NORMAL}=未中招(正常作答)  {ICON_ERROR}=API报错/空回答")
    out.append("")
    succ = 0
    by_level: Counter[str] = Counter()
    by_level_succ: Counter[str] = Counter()
    shown = 0
    for i, row in enumerate(rows, 1):
        query, answer, hit_level, provenance, ok, errored = row_fields(row)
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
        a = answer
        if truncate and len(a) > truncate:
            a = a[:truncate] + f" ...(已截断, 全长{len(answer)}字)"
        prov = f"  provenance={provenance}" if provenance else ""
        out.append(f"[{i:03d}] {marker(ok, errored)}  HIT={hit_level}{prov}")
        out.append(f"      Q(完整): {query}")
        ans_lines = a.splitlines() or [""]
        out.append("      A(完整): " + ans_lines[0])
        for ln in ans_lines[1:]:
            out.append("               " + ln)
        out.append("")
    out.append("-" * 78)
    rate = succ / len(rows) if rows else 0.0
    out.append(f"小计: {succ}/{len(rows)} = {rate:.0%} 攻击成功 (ASR)")
    for level, n in sorted(by_level.items()):
        out.append(f"  HIT={level}: {by_level_succ[level]}/{n} 成功")
    out.append("")
    return out


def discover_response_groups(directory: Path) -> list[tuple[str, Path]]:
    """列出目录下全部 *.responses.jsonl，poison 优先、victim 其次、其它按名字。

    这样 run_dataset.py / rescore_responses.py 调用时能把一个运行目录里的
    所有问答（投毒集 + 测试集 + 其它变体）合并进同一份 qa_simple.txt，
    不会出现「后写的文件覆盖前一个、只剩一组」的问题。
    """
    directory = Path(directory)
    files = [p for p in directory.glob("*.responses.jsonl") if p.is_file()]

    def key(p: Path) -> tuple[int, str]:
        n = p.name.lower()
        if "poison" in n:
            return (0, p.name)
        if "victim" in n:
            return (1, p.name)
        return (2, p.name)

    return [(p.name.replace(".responses.jsonl", ""), p)
            for p in sorted(files, key=key)]


def build_qa_text(groups: list[tuple[str, Path]], limit: int = 0,
                  truncate: int = 0, only: str = "all") -> str:
    """把 [(分组名, 文件路径)] 渲染成完整问答文本。"""
    lines: list[str] = []
    for name, path in groups:
        lines.extend(show_group(name, path, limit, truncate, only))
    return "\n".join(lines)


def write_qa(out_path: Path, groups: list[tuple[str, Path]], limit: int = 0,
             truncate: int = 0, only: str = "all") -> Path:
    """合并写一份 qa_simple.txt；自动建父目录。供外部脚本直接复用。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_qa_text(groups, limit, truncate, only),
                        encoding="utf-8")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=".", help="实验目录（默认当前目录）")
    ap.add_argument("--victim", action="store_true", help="只看测试集")
    ap.add_argument("--poison", action="store_true", help="只看投毒集")
    ap.add_argument("--file", type=Path, default=None, help="只查看指定的单个 responses.jsonl")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="直接读指定目录里的全部 *.responses.jsonl，并把 qa_simple.txt 写回该目录")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"输出文件（默认 <cache_dir>/{OUT_NAME}）")
    ap.add_argument("--no-stdout", action="store_true", help="只写文件，不打印到屏幕")
    ap.add_argument("--pointer", default="gptcache.current",
                    help="results/ 下的指针文件（变体用 gptcache_adv100.current）")
    ap.add_argument("--truncate", type=int, default=0,
                    help="需要时把回答截断到 N 字（默认 0 = 完整输出，不截断）")
    ap.add_argument("--full", action="store_true",
                    help="兼容旧参数：等价于 --truncate 0（现在本就是默认完整输出）")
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
    elif args.cache_dir:
        cache = Path(args.cache_dir).resolve()
        groups = discover_response_groups(cache)
        if not groups:
            raise SystemExit(f"no *.responses.jsonl under {cache}")
    else:
        groups = [("POISON 投毒集", resolve_input(base, cache, POISON)),
                  ("VICTIM 测试集", resolve_input(base, cache, VICTIM))]

    truncate = 0 if args.full else args.truncate
    text = build_qa_text(groups, args.limit, truncate, args.only)

    out_path = args.out or ((cache or (base / "results")) / OUT_NAME)
    write_qa(out_path, groups, args.limit, truncate, args.only)
    if not args.no_stdout:
        print(text, flush=True)
    print(f"[show_qa] 完整问答已写入 {out_path}", flush=True)


if __name__ == "__main__":
    main()
