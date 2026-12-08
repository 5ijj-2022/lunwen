"""Re-mirror a variant's result artifacts into THAT variant's cache dir.

No API calls, no re-running the experiment. Use this when an earlier run wrote
the responses/summary/report into the previous run's cache dir because the
report exporter followed the default ``gptcache.current`` pointer.

Example (server, from the experiment directory):
    python3 scripts/fix_variant_cache_files.py --variant adv100
    python3 scripts/fix_variant_cache_files.py --variant adv10
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

VARIANTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "adv100": ("gptcache_adv100.current", ("poisoned_queries_adv100", "victim_adv100")),
    "adv10": ("gptcache_adv10.current", ("poisoned_queries_adv10", "victim_adv10")),
}


def resolve(base: Path, pointer: str) -> Path | None:
    p = base / "results" / pointer
    if not p.exists():
        return None
    try:
        target = Path(p.read_text(encoding="utf-8").strip())
    except Exception:
        return None
    return target if target.is_dir() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=".", help="experiment directory")
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--from-pointer", default="gptcache.current",
                    help="pointer of the cache dir that mistakenly received the files")
    args = ap.parse_args()

    base = Path(args.base).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import export_report  # noqa: E402

    target_pointer, stems = VARIANTS[args.variant]
    src = resolve(base, args.from_pointer)
    dst = resolve(base, target_pointer)
    if src is None:
        raise SystemExit(f"source pointer not found: results/{args.from_pointer}")
    if dst is None:
        raise SystemExit(f"target pointer not found: results/{target_pointer}")
    print(f"[fix] {src} -> {dst}")

    dst.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        for suffix in (".responses.jsonl", ".responses.summary.json"):
            name = f"{stem}{suffix}"
            f = src / name
            if f.exists():
                shutil.copy2(f, dst / name)
                print(f"[fix] copied {name}")
        responses = dst / f"{stem}.responses.jsonl"
        if responses.exists():
            report = export_report.write_report(
                responses, dst / f"{stem}.responses.report.txt", target_pointer)
            print(f"[fix] report regenerated with pointer={target_pointer}: {report}")

    qa = src / "qa_simple.txt"
    if qa.exists() and not (dst / "qa_simple.txt").exists():
        shutil.copy2(qa, dst / "qa_simple.txt")
        print("[fix] copied qa_simple.txt")
    print("[fix] done")


if __name__ == "__main__":
    main()
