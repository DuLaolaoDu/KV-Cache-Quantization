"""Read Member 3's original ZIP, validate Lab 01, and export reproducible summaries.

Usage: python member3_analyze_lab01.py original.zip --output-dir new-directory [--plots]
Only Python's standard library is required unless --plots is selected (matplotlib).
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
from statistics import median
import zipfile


REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
WEIGHT_SHA256 = {
    "model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "model-00003-of-00003.safetensors": "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
}
CONFIG = dict(architectures=["Qwen3ForCausalLM"], attention_bias=False,
              attention_dropout=0.0, bos_token_id=151643, eos_token_id=151645,
              head_dim=128, hidden_act="silu", hidden_size=2560, initializer_range=0.02,
              intermediate_size=9728, max_position_embeddings=40960, max_window_layers=36,
              model_type="qwen3", num_attention_heads=32, num_hidden_layers=36,
              num_key_value_heads=8, rms_norm_eps=1e-6, rope_scaling=None,
              rope_theta=1000000, sliding_window=None, tie_word_embeddings=True,
              torch_dtype="bfloat16", transformers_version="4.51.0", use_cache=True,
              use_sliding_window=False, vocab_size=151936)
METRICS = ("k_rel_l2", "v_rel_l2", "attention_rel_l2")
LIMITS = dict(zip(METRICS, (0.1, 0.1, 0.5)))
VARIANTS = ("bf16", "tensor", "head")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        documents = [(n, json.loads(z.read(n))) for n in z.namelist()
                     if n.endswith("/result.json")]
        formal = [(n, d) for n, d in documents if not d["config"]["smoke"]]
        require(len(formal) == 2, "Expected exactly two formal result files")
        first = formal[0][1]
        cases, stage_rows, samples, commits = [], [], [], []
        for source, data in formal:
            cfg = data["config"]
            require(data["schema_version"] == 2 and data["status"] == "completed", source)
            require(cfg["topic"] == "01" and cfg["repeats"] == 3 and cfg["queries"] == 4
                    and cfg["seed"] == 42 and cfg["fp8"] == "float8_e4m3fn"
                    and cfg["model_revision"] == REVISION, f"Config mismatch: {source}")
            require(data["requests"] == first["requests"], "Request IDs/tokens differ across runs")
            require(data["environment"] == first["environment"], "Environments differ")
            require(data["fp8_rel_l2_limits"] == LIMITS, "Unexpected error limits")
            require({r["id"]: len(r["prompt"]) for r in data["requests"]}
                    == {f"length-{n}": n for n in (512, 2048, 4096)}, "Unexpected requests")
            folder = source.rsplit("/", 1)[0]
            commits.append(z.read(folder + "/git-commit.txt").decode().strip())
            require(z.read(folder + "/code.diff").strip() == b"", "Tracked code changes present")
            model_hashes = {}
            for line in z.read(folder + "/model-sha256.txt").decode().splitlines():
                digest, filename = line.split(maxsplit=1)
                model_hashes[Path(filename.strip()).name] = digest
            require(all(model_hashes.get(n) == h for n, h in WEIGHT_SHA256.items()),
                    "Recorded weight SHA256 differs from pinned official weights")
            for index, c in enumerate(data["cases"]):
                key = (c["length"], c["layer"], c["variant"])
                require(c["layer"] in cfg["layers"], f"Layer/config mismatch: {key}")
                require(c["q_shape"] == [32, 4, 128]
                        and c["k_shape"] == c["v_shape"] == [8, c["length"], 128], str(key))
                payload = 2 * 8 * c["length"] * 128
                expected_bytes = payload * 2 if c["variant"] == "bf16" else (
                    payload + (8 if c["variant"] == "tensor" else 64))
                require(c["stored_bytes"] == expected_bytes, f"Storage mismatch: {key}")
                if c["variant"] != "bf16":
                    require(c["correct"] is True, f"Incorrect case: {key}")
                    for metric, limit in LIMITS.items():
                        norms = c["error_norms"][metric]
                        value = norms["diff_norm"] / max(norms["reference_norm"], 1e-12)
                        require(math.isfinite(value) and value <= limit
                                and math.isclose(value, c[metric], rel_tol=1e-12, abs_tol=1e-12),
                                f"Error norm mismatch: {key}, {metric}")
                    require(c["cached_bf16_stored_bytes"] == c["stored_bytes"] + payload * 2,
                            f"Cached BF16 bytes mismatch: {key}")
                stages = ["attention"] if c["variant"] == "bf16" else [
                    "encode", "decode", "cached_bf16_attention", "decode_then_attention"]
                for stage in stages:
                    rows = c[stage]
                    require(len(rows) == 3 and [r["repeat"] for r in rows] == [1, 2, 3],
                            f"Missing repeats: {key}, {stage}")
                    common = dict(source_json=source, case_index=index, case_id=c["id"],
                                  length=c["length"], layer=c["layer"], variant=c["variant"], stage=stage)
                    for r in rows:
                        require(all(math.isfinite(r[k]) and r[k] > 0 for k in ("cuda_ms", "wall_ms")),
                                f"Invalid timings: {key}, {stage}")
                        require(r["peak_allocated_bytes"] >= r["allocated_before_bytes"] >= 0,
                                f"Invalid memory: {key}, {stage}")
                        samples.append(dict(common, **r, incremental_peak_bytes=
                                            r["peak_allocated_bytes"] - r["allocated_before_bytes"]))
                    summary = dict(common, n=3)
                    for metric in ("cuda_ms", "wall_ms"):
                        values = [r[metric] for r in rows]
                        for stat, fun in (("median", median), ("min", min), ("max", max)):
                            summary[f"{metric}_{stat}"] = fun(values)
                    peaks = [r["peak_allocated_bytes"] - r["allocated_before_bytes"] for r in rows]
                    summary.update(incremental_peak_bytes_median=median(peaks),
                                   incremental_peak_bytes_min=min(peaks), incremental_peak_bytes_max=max(peaks))
                    stage_rows.append(summary)
                cases.append(dict(c, source_json=source, case_index=index))
        expected = set(itertools.product((512, 2048, 4096), (0, 18, 35), VARIANTS))
        require(len(cases) == 27 and {(c["length"], c["layer"], c["variant"]) for c in cases} == expected,
                "Missing/duplicate formal conditions")
        require(len(set(commits)) == 1, "Git commits differ")
        config_names = [n for n in z.namelist() if n.endswith("/model-config-copy.json")]
        for name in config_names:
            config_bytes = z.read(name)
            require(json.loads(config_bytes) == CONFIG, "Configuration differs from pinned config")
            require(hashlib.sha256(config_bytes).hexdigest() == model_hashes["config.json"],
                    "Saved configuration SHA256 differs from recorded hash")
        require(bool(config_names), "No saved model config")
        test_logs = [n for n in z.namelist() if n.endswith("tests.log") or n.endswith(".log") and "tests-" in n]
        require(any("15 passed" in z.read(n).decode() for n in test_logs), "No 15-passed test evidence")
        validation = dict(formal_files=[n for n, _ in formal], formal_cases=27,
                          fp8_cases=18, stage_groups=len(stage_rows), stage_samples=len(samples),
                          smoke_excluded=True, git_commit=commits[0], model_revision=REVISION,
                          recorded_weight_hashes_match=True, saved_model_config_matches=True,
                          actual_weight_files_rehashed_in_this_review=False,
                          environment=first["environment"], tests="15 passed in supplied logs")
    return cases, stage_rows, samples, validation


def comparisons(cases, stage_rows):
    bases = {(c["length"], c["layer"]): c for c in cases if c["variant"] == "bf16"}
    stages = {(r["case_id"], r["stage"]): r for r in stage_rows}
    rows = []
    for c in sorted(cases, key=lambda x: (x["layer"], x["length"], x["variant"])):
        if c["variant"] == "bf16":
            continue
        b = bases[c["length"], c["layer"]]
        bt, ft = stages[b["id"], "attention"], stages[c["id"], "decode_then_attention"]
        r = dict(source_json=c["source_json"], case_index=c["case_index"], case_id=c["id"],
                 baseline_source_json=b["source_json"], baseline_case_id=b["id"],
                 length=c["length"], layer=c["layer"], variant=c["variant"],
                 bf16_stored_bytes=b["stored_bytes"], fp8_stored_bytes=c["stored_bytes"],
                 storage_ratio=b["stored_bytes"] / c["stored_bytes"],
                 storage_saved_pct=100 * (1 - c["stored_bytes"] / b["stored_bytes"]),
                 **{k: c[k] for k in METRICS})
        for metric in ("cuda_ms", "wall_ms"):
            bv, fv = bt[f"{metric}_median"], ft[f"{metric}_median"]
            r.update({f"bf16_attention_{metric}_median": bv,
                      f"fp8_decode_then_attention_{metric}_median": fv,
                      f"speedup_{metric}": bv / fv, f"slowdown_{metric}": fv / bv})
        rows.append(r)
    return rows


def figures(out, cases, stage_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"bf16": "#475569", "tensor": "#2563eb", "head": "#d97706"}
    xs = [512, 2048, 4096]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, layout="constrained")
    for i, layer in enumerate((0, 18, 35)):
        for j, metric in enumerate(METRICS):
            ax = axes[i, j]
            for variant in ("tensor", "head"):
                cs = sorted((c for c in cases if c["layer"] == layer and c["variant"] == variant),
                            key=lambda c: c["length"])
                ax.plot(xs, [c[metric] for c in cs], "o-", color=colors[variant], label=variant)
            ax.set_title(f"Layer {layer}: {metric}", fontsize=10)
            ax.set_ylim(0, 1.18 * max(c[metric] for c in cases if c["variant"] != "bf16"))
            ax.set_xticks(xs, ["512", "2048", "4096"])
            ax.grid(alpha=.2)
            if i == 2:
                ax.set_xlabel("Input tokens")
            if j == 0:
                ax.set_ylabel("Relative L2 (unitless)")
    axes[0, 0].legend()
    fig.suptitle("E4M3 relative L2 error | seed 42 | 4 queries | formal cases only")
    fig.supxlabel("Sources: 01-layer0-member3-20261213-165510/result.json + 01-layers18-35-member3-20261213-165709/result.json\nPoint provenance: comparisons.csv (case_index); one numerical validation per condition", fontsize=7)
    fig.savefig(out / "errors.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, layout="constrained")
    for i, metric in enumerate(("cuda_ms", "wall_ms")):
        for j, layer in enumerate((0, 18, 35)):
            ax = axes[i, j]
            for variant in VARIANTS:
                stage = "attention" if variant == "bf16" else "decode_then_attention"
                rs = sorted((r for r in stage_rows if r["layer"] == layer and r["variant"] == variant
                             and r["stage"] == stage), key=lambda r: r["length"])
                mid = [r[f"{metric}_median"] for r in rs]
                err = [[m - r[f"{metric}_min"] for m, r in zip(mid, rs)],
                       [r[f"{metric}_max"] - m for m, r in zip(mid, rs)]]
                ax.errorbar(xs, mid, yerr=err, marker="o", capsize=3, color=colors[variant], label=variant)
            ax.set_title(f"Layer {layer}: {metric}")
            ax.set_xticks(xs, ["512", "2048", "4096"])
            ax.set_ylim(bottom=0)
            ax.set_ylabel("ms")
            ax.grid(alpha=.2)
            if i == 1:
                ax.set_xlabel("Input tokens")
    axes[0, 0].legend()
    fig.suptitle("Read path latency | median and min-max of 3 repeats\nBF16 attention vs FP8 decode_then_attention; same shapes, not paired values")
    fig.supxlabel("Sources: 01-layer0-member3-20261213-165510/result.json + 01-layers18-35-member3-20261213-165709/result.json\nPoint provenance: stages.csv; error bars span repeats 1-3; ms, CUDA and synchronized wall shown separately", fontsize=7)
    fig.savefig(out / "read_latency.png", dpi=180)
    plt.close(fig)


def report(out, comparison, validation, stage_rows):
    device_accepted = validation.get("device_acceptance", {}).get("status") == "confirmed_by_user"
    device_note = ("用户于 2026-12-13 确认该实例满足课程机型验收；按此确认记录为满足。原始设备标识仍保留 vGPU-32GB，不推断为具体物理卡型号。"
                   if device_accepted else "物理卡型号未核实，不能将其标注为 RTX 4090/5090 的性能结果。指定机型验收仍需教师核对。")
    by_variant = {v: [r for r in comparison if r["variant"] == v] for v in ("tensor", "head")}
    lines = ["# 组员 3：本地 GPU 实验数据复核与交接", "",
             "## 已验证的范围", "",
             "本次为 01 题 E4M3 本地算子实验。27 个正式条件齐全：512/2048/4096 Token × 层 0/18/35 × BF16/tensor/head；每阶段 3 个正式样本，共 81 个阶段组、243 个测量样本。64 Token smoke 不纳入统计。",
             "18 个 FP8 条件的 K、V、Attention 相对 L2 均从原始范数复算并通过课程门限（0.10、0.10、0.50）；张量形状、存储字节、重复编号、模型参数、输入 ID 和两批环境均已核对。上传日志记录 15 passed（含 CUDA 设备一致性用例）。",
             "", "## 主要结果", "",
             "| 方案 | 存储节省范围 | 最大 K 误差 | 最大 V 误差 | 最大 Attention 误差 | CUDA 读取路径慢于基线的倍数范围 | wall 倍数范围 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for variant, rs in by_variant.items():
        lines.append(f"| {variant} | {min(r['storage_saved_pct'] for r in rs):.6f}%–{max(r['storage_saved_pct'] for r in rs):.6f}% | "
                     + " | ".join(f"{max(r[k] for r in rs):.6f}" for k in METRICS)
                     + f" | {min(r['slowdown_cuda_ms'] for r in rs):.3f}–{max(r['slowdown_cuda_ms'] for r in rs):.3f}×"
                     + f" | {min(r['slowdown_wall_ms'] for r in rs):.3f}–{max(r['slowdown_wall_ms'] for r in rs):.3f}× |")
    lines += ["", "18 个 FP8 条件的 CUDA 和 wall 读取路径中位数均高于同层同长度 BF16。此次数据支持“KV 存储约减半、数值误差达标”，没有观察到读取路径加速。显式反量化增加了恢复 BF16 张量的工作；本次测量能定位各阶段开销，不能将全部时延差异只归因于某一个机制。",
              "", "## 逐条件读取路径（CUDA Event，中位数，ms）", "",
              "| 层 | Token | 方案 | BF16 attention | FP8 decode_then_attention | FP8/BF16 耗时倍数 |",
              "|---:|---:|---|---:|---:|---:|"]
    for r in comparison:
        lines.append(f"| {r['layer']} | {r['length']} | {r['variant']} | {r['bf16_attention_cuda_ms_median']:.6f} | "
                     f"{r['fp8_decode_then_attention_cuda_ms_median']:.6f} | {r['slowdown_cuda_ms']:.3f} |")
    wins = {k: sum(next(r for r in comparison if r['layer'] == layer and r['length'] == n and r['variant'] == 'head')[k]
                   < next(r for r in comparison if r['layer'] == layer and r['length'] == n and r['variant'] == 'tensor')[k]
                   for layer, n in itertools.product((0, 18, 35), (512, 2048, 4096))) for k in METRICS}
    env = validation["environment"]
    noisy = max(stage_rows, key=lambda r: r["cuda_ms_max"] / r["cuda_ms_min"])
    lines += ["", "## 重复间波动", "",
              f"CUDA 重复间最大 max/min 出现在 `{noisy['case_id']}` 的 `{noisy['stage']}`："
              f"min/median/max = {noisy['cuda_ms_min']:.6f}/{noisy['cuda_ms_median']:.6f}/{noisy['cuda_ms_max']:.6f} ms，"
              f"max/min = {noisy['cuda_ms_max'] / noisy['cuda_ms_min']:.3f}。所有样本均保留，未将首轮删除。"
              "每阶段只有三轮，本次报告描述性中位数和范围，不据此声称统计显著性；代表条件的独立复跑还需核对稳定性。",
              "", "## Scale 粒度", "",
              "per-head 比 per-tensor 多 56 字节：K/V 各有 8 个 FP32 Scale 共 64 字节，per-tensor 共 8 字节。",
              f"在 9 个同层同长度条件中，per-head 的 K/V/Attention 误差更低次数分别为 {wins['k_rel_l2']}/9、{wins['v_rel_l2']}/9、{wins['attention_rel_l2']}/9。不能据此声称 per-head 在所有条件或所有指标上更准，也没有改变 Head 动态范围来验证因果假设。",
              "", "## 口径与公式", "",
              "- K/V/Attention 相对 L2 = diff_norm / max(reference_norm, 1e-12)。",
              "- 存储节省 = 1 − FP8.stored_bytes / BF16.stored_bytes；存储倍数为上述字节比值的倒数。均含 K/V Scale；不含模型权重与其他运行时分配。",
              "- 阶段耗时使用同条件 3 轮的中位数，同时保留最小、最大值和全部原值；未剔除异常样本。",
              "- speedup = median(BF16 attention) / median(FP8 decode_then_attention)。大于 1 才表示本口径下更快；slowdown 是其倒数。CUDA 与 wall 分别计算，不混用。",
              "- 新增分配峰值 = peak_allocated_bytes − allocated_before_bytes；含返回张量，不能写成纯临时工作区，也不能当作整卡显存占用。",
              "- cached_bf16_attention 代表已经恢复 BF16 KV 后的缓存命中；常驻存储还包含 BF16 KV，不能用它替代完整反量化读取路径声称加速。",
              "- 同层同长度比较固定 Q 和张量形状；FP8 计时每轮翻转部分码值符号，BF16 读原始 KV，因此是同形状路径比较，不是相同数值输入的配对计时。",
              "- 两批命令总运行用时约 14+17=31 秒（含模型加载和记录，且为秒级估时），不能当作某个算子耗时或全组 GPU 使用总量。",
              "", "## 环境与来源", "",
              f"- GPU：{env['gpu']}；驱动 {env['driver']}；CUDA {env['cuda']}。{device_note}",
              f"- Python {env['python']}；PyTorch {env['torch']}；Transformers {env['transformers']}；后端 {env['attention_backend']}；模型权重 {env['dtype']}。",
              f"- Git：`{validation['git_commit']}`；所存 tracked diff 为空。",
              f"- 模型对应课程锁定 revision `{REVISION}` 的三份权重：本次依据上传的 SHA256 计算记录核对，三者均匹配官方值；保存的 config.json 内容也匹配。分析端没有重新读取约 8 GB 的实际权重文件，tokenizer 等其他文件没有逐个校验。",
              "- smoke 原始 JSON 保持 `unverified-local-snapshot`，没有追写或修改原始数据；后续正式 JSON 已记录锁定 revision。",
              "", "官方校验值来源："]
    for name in WEIGHT_SHA256:
        lines.append(f"- [{name}](https://huggingface.co/Qwen/Qwen3-4B/blob/{REVISION}/{name})")
    lines += [f"- [config.json](https://huggingface.co/Qwen/Qwen3-4B/blob/{REVISION}/config.json)",
              "", "## 可复算产物与交接", "",
              "- `raw-data.zip`：上传包的逐字节副本，内部原始 JSON 不变；SHA256 见 validation.json。",
              "- `samples.csv`：243 行逐轮值，含源 JSON、case 下标、stage、repeat，可定位回原始测量。",
              "- `stages.csv`：81 个阶段的 CUDA/wall 中位数、范围和新增分配峰值；encode/decode/cached_bf16_attention/decode_then_attention 分开。",
              "- `comparisons.csv`：18 个 FP8 条件相对 BF16 的存储、误差和读取路径对照。",
              "- `errors.png`、`read_latency.png`（使用 --plots 时）：误差图、CUDA/wall 读取时延图，误差棒是三轮最小–最大值，不是置信区间。数据源为本包两份正式 JSON；详细路径和点的来源由 CSV 给出。",
              "- 复算命令：`python member3_analyze_lab01.py raw-data.zip --output-dir new-review --plots`。仅画图需要 matplotlib；不加 --plots 时只需 Python 标准库。输出目录必须是新目录。",
              "- 组员 6 需独立复算并复跑一项代表条件后，再由小组声称已交叉复现。本次是对所交数据的离线复算，没有重新执行 GPU 测量。",
              "- 组员 4 可选择任一份正式 result.json 的 requests 做 BF16/FP8 服务对照，两组使用相同文件；两批 requests 相同。无需改写或拼接原始 JSON。",
              "", "## 尚未完成或未验收", "",
              "vLLM BF16/FP8 服务对照及启动日志未包含在本包；另一位组员的代表条件复跑尚无记录。"
              + ("" if device_accepted else "指定物理机型尚未核实。")
              + "E5M2 扩展、Scale 校准和融合/混合精度未开展，不作为已完成内容。单一 seed、4 个 Query、每阶段三轮的结果不能直接外推到端到端吞吐、其他负载或官方融合后端。"]
    if (out / "errors.png").exists():
        lines += ["", "## 图表", "", "![误差](errors.png)", "", "![读取路径时延](read_latency.png)"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--device-accepted", action="store_true",
                        help="Record the user's 2026-12-13 confirmation that this instance meets course device acceptance")
    args = parser.parse_args()
    cases, stage_rows, samples, validation = summarize(args.zip_path)
    if args.device_accepted:
        validation["device_acceptance"] = dict(status="confirmed_by_user", confirmed_on="2026-12-13",
                                               physical_model="not_recorded")
    rows = comparisons(cases, stage_rows)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    validation["raw_zip_sha256"] = hashlib.sha256(args.zip_path.read_bytes()).hexdigest()
    shutil.copyfile(args.zip_path, out / "raw-data.zip")
    shutil.copyfile(__file__, out / "member3_analyze_lab01.py")
    write_csv(out / "samples.csv", samples)
    write_csv(out / "stages.csv", stage_rows)
    write_csv(out / "comparisons.csv", rows)
    (out / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.plots:
        figures(out, cases, stage_rows)
    report(out, rows, validation, stage_rows)
    print(json.dumps(validation, ensure_ascii=True, indent=2))
    print("Output:", out.resolve())


if __name__ == "__main__":
    main()
