"""01 题 vLLM 服务对照汇总：TTFT/TPOT 中位数、TPOT 口径复算、失败样本统计。

只读原始 JSON，不改文件；输出 Markdown 表格，可直接粘进报告。

用法：
    python analysis/vllm_pair_report.py results/01-vllm-bf16.json results/01-vllm-fp8.json
    python analysis/vllm_pair_report.py --check-tpot examples/service-request-excerpt.json

两条硬规则（与题页一致）：
  * 只有 schema_version 一致且 status == completed 的结果才参与汇总；
  * tpot_ms 一律用 (last_packet_ms - first_packet_ms) / (len(output_ids) - first_batch_tokens)
    复算一遍，记录值对不上就报出来，而不是直接信。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

TOL = 1e-6

# Windows 控制台默认 GBK 时中文会乱码；统一按 UTF-8 输出，Linux 上无副作用。
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        pass


def load_result(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 2:
        raise SystemExit(f"{path}: schema_version 不是 2，不能与 v2 结果混比")
    if data.get("config", {}).get("topic") != "serve":
        raise SystemExit(f"{path}: config.topic 不是 serve，这不是服务采集结果")
    if data.get("status") != "completed":
        raise SystemExit(f"{path}: status={data.get('status')}，只有 completed 才能汇总")
    return data


def recompute_tpot(sample: dict):
    """按题页口径从时间戳复算 TPOT；分母为零或字段缺失时返回 None。"""
    req = sample.get("request") or {}
    first, last = req.get("first_packet_ms"), req.get("last_packet_ms")
    ids, batch = req.get("output_ids"), req.get("first_batch_tokens")
    if first is None or last is None or not isinstance(ids, list) or not isinstance(batch, int):
        return None
    later = len(ids) - batch
    if later <= 0:
        return None
    return (last - first) / later


def summarize(path: Path) -> dict:
    data = load_result(path)
    cfg = data.get("config", {})
    rows: dict[str, dict] = {}
    mismatches = 0
    for case in data.get("cases", []):
        if "error" in case:
            continue
        ttfts, tpots, recomputed = [], [], []
        for sample in case.get("samples", []):
            req = sample.get("request") or {}
            if req.get("ttft_ms") is not None:
                ttfts.append(float(req["ttft_ms"]))
            if req.get("tpot_ms") is not None:
                tpots.append(float(req["tpot_ms"]))
            got = recompute_tpot(sample)
            if got is not None:
                recomputed.append(got)
                recorded = req.get("tpot_ms")
                if recorded is None or abs(float(recorded) - got) > max(TOL, abs(got) * TOL):
                    mismatches += 1
        rows[case["id"]] = {
            "samples": len(case.get("samples", [])),
            "ttft": statistics.median(ttfts) if ttfts else None,
            "tpot": statistics.median(tpots) if tpots else None,
            "tpot_recomputed": statistics.median(recomputed) if recomputed else None,
        }
    all_ttft = [r["ttft"] for r in rows.values() if r["ttft"] is not None]
    all_tpot = [r["tpot"] for r in rows.values() if r["tpot"] is not None]
    return {
        "path": str(path),
        "label": cfg.get("label") or "(未命名)",
        "tokens": cfg.get("tokens"),
        "repeats": cfg.get("repeats"),
        "base_url": cfg.get("base_url"),
        "rows": rows,
        "ttft_median": statistics.median(all_ttft) if all_ttft else None,
        "tpot_median": statistics.median(all_tpot) if all_tpot else None,
        "tpot_mismatch": mismatches,
        "environment": data.get("environment", {}),
    }


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def pct(new, old):
    if new is None or old in (None, 0):
        return "—"
    return f"{(new - old) / old * 100:+.1f}%"


def print_single(s: dict) -> None:
    print(f"\n### {s['label']}  `{s['path']}`")
    env = s["environment"]
    if env:
        print(f"设备：{env.get('gpu', '?')}  驱动：{env.get('driver', '?')}  "
              f"torch：{env.get('torch', '?')}  transformers：{env.get('transformers', '?')}")
    print(f"生成长度 {s['tokens']} Token，每组 {s['repeats']} 轮；"
          f"TPOT 记录值与复算值不一致样本数：{s['tpot_mismatch']}")
    print()
    print("| 请求 | 样本数 | TTFT 中位 (ms) | TPOT 中位 (ms) | TPOT 复算中位 (ms) |")
    print("|---|---:|---:|---:|---:|")
    for rid, row in s["rows"].items():
        print(f"| {rid} | {row['samples']} | {fmt(row['ttft'])} | "
              f"{fmt(row['tpot'])} | {fmt(row['tpot_recomputed'])} |")
    print(f"| **全部** | | **{fmt(s['ttft_median'])}** | **{fmt(s['tpot_median'])}** | |")


def print_compare(a: dict, b: dict) -> None:
    if a["tokens"] != b["tokens"]:
        print(f"\n注意：两组生成长度不同（{a['tokens']} vs {b['tokens']}），不可直接比较时延。",
              file=sys.stderr)
    ids_a, ids_b = list(a["rows"]), list(b["rows"])
    if ids_a != ids_b:
        print("\n注意：两组请求集合不同，逐请求对照只打印交集。", file=sys.stderr)
    print(f"\n### 对照：{a['label']} → {b['label']}")
    print()
    print(f"| 请求 | TTFT {a['label']} | TTFT {b['label']} | 变化 | "
          f"TPOT {a['label']} | TPOT {b['label']} | 变化 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for rid in [r for r in ids_a if r in ids_b]:
        ra, rb = a["rows"][rid], b["rows"][rid]
        print(f"| {rid} | {fmt(ra['ttft'])} | {fmt(rb['ttft'])} | {pct(rb['ttft'], ra['ttft'])} | "
              f"{fmt(ra['tpot'])} | {fmt(rb['tpot'])} | {pct(rb['tpot'], ra['tpot'])} |")
    print(f"| **全部中位** | {fmt(a['ttft_median'])} | {fmt(b['ttft_median'])} | "
          f"{pct(b['ttft_median'], a['ttft_median'])} | {fmt(a['tpot_median'])} | "
          f"{fmt(b['tpot_median'])} | {pct(b['tpot_median'], a['tpot_median'])} |")


def check_tpot(path: Path) -> None:
    req = json.loads(path.read_text(encoding="utf-8"))
    got = recompute_tpot({"request": req})
    if got is None:
        raise SystemExit(f"{path}: 无法按口径复算 TPOT（首包占满输出或字段缺失）")
    print(f"输出 {len(req['output_ids'])} Token，首包 {req['first_batch_tokens']} 个，"
          f"剩余 {len(req['output_ids']) - req['first_batch_tokens']} 个，"
          f"间隔 {req['last_packet_ms'] - req['first_packet_ms']} ms → TPOT = {got:.2f} ms/Token")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="*", type=Path, help="一份或两份 serve 结果 JSON")
    p.add_argument("--check-tpot", type=Path, help="用练习节选手算 TPOT 口径")
    p.add_argument("--json", type=Path, help="把汇总另存为 JSON")
    args = p.parse_args(argv)

    if args.check_tpot:
        check_tpot(args.check_tpot)
        return 0
    if not 1 <= len(args.results) <= 2:
        p.error("给一份或两份结果 JSON")

    summaries = [summarize(path) for path in args.results]
    for s in summaries:
        print_single(s)
    if len(summaries) == 2:
        print_compare(summaries[0], summaries[1])
    if args.json:
        args.json.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n汇总已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
