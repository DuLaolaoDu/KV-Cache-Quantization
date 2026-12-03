"""课程入口：运行本地 GPU 项目或采集单个 vLLM 配置。"""

import argparse
import json
import platform
import subprocess
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

from .inference_lab_tools import (
    apc_metrics,
    load_qwen,
    scrape_metrics,
    stream_completion,
)

TARGET_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
DRAFT_REV = "c1899de289a04d12100db370d81485cdf75e47ca"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("topic", choices=("01", "02", "03", "04", "05", "06", "serve"))
    p.add_argument("--model", default="./qwen3-4b", help="本地目标快照")
    p.add_argument("--draft", default="./qwen3-0.6b", help="本地草稿快照")
    p.add_argument("--model-revision", default=TARGET_REV, help="记录实际目标快照")
    p.add_argument("--draft-revision", default=DRAFT_REV, help="记录实际草稿快照")
    p.add_argument("--inputs", type=Path, help="请求 JSON 数组，或含 requests 的结果文件")
    p.add_argument("--output", type=Path, required=True, help="新建原始结果 JSON")
    p.add_argument("--tokens", type=int, default=64, help="每条生成长度")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--smoke", action="store_true", help="允许少于 3 轮，仅用于联调")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--layers", nargs="+", type=int, default=[0, 18, 35])
    p.add_argument("--queries", type=int, default=4)
    p.add_argument("--fp8", choices=("float8_e4m3fn", "float8_e5m2"), default="float8_e4m3fn")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--served-model", default="Qwen/Qwen3-4B")
    p.add_argument("--apc", choices=("on", "off"), help="声明服务 APC 开关；如有配置指标则逐项核对")
    p.add_argument("--label", default="", help="条件标签；配合启动日志记录服务配置")
    return p


def read_requests(path, tokenizer=None):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "requests" not in payload:
            raise ValueError("输入文件缺少 requests 列表")
        rows = payload["requests"]
    else:
        rows = payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("输入必须包含非空请求列表")
    result = []
    for row in rows:
        if not isinstance(row, dict) or "id" not in row or "prompt" not in row:
            raise ValueError("每条请求必须包含 id 和 prompt")
        prompt = row["prompt"]
        if isinstance(prompt, str):
            if not prompt:
                raise ValueError(f"请求 {row['id']} 的文本 prompt 不能为空")
            if tokenizer is not None:
                prompt = tokenizer.encode(prompt, add_special_tokens=False)
        elif isinstance(prompt, list):
            if not prompt or any(type(t) is not int or t < 0 for t in prompt):
                raise ValueError(f"请求 {row['id']} 的 Token 列表必须为非空非负整数")
        else:
            raise ValueError(f"请求 {row['id']} 的 prompt 必须是字符串或整数列表")
        if tokenizer is not None and (not isinstance(prompt, list) or len(prompt) < 2
                                      or any(type(t) is not int or t < 0 for t in prompt)):
            raise ValueError(f"请求 {row['id']} 至少需要两个非负整数 Token")
        result.append({**row, "prompt": prompt})
    if len({row["id"] for row in result}) != len(result):
        raise ValueError("请求 id 重复")
    return result


def serve(args, out):
    from .results import checkpoint, progress

    requests = read_requests(args.inputs)
    out["requests"] = requests
    options = {"model": args.served_model, "base_url": args.base_url}
    for row in requests:
        case = {"id": row["id"], "samples": []}
        out["cases"].append(case)
        for repeat in range(args.repeats + 1):
            # Trial zero is a full dry run of this condition, isolated from all measured salts.
            salt = uuid4().hex
            trial = {"repeat": repeat, "salt": salt}
            case["pending"] = trial

            stage = partial(progress, condition=row['id'], repeat=repeat)

            if row.get("warmup") is not None:
                trial["prefix_fill"] = {}
                stage(phase="prefix_fill")
                trial["prefix_fill"] = stream_completion(row["warmup"], 1, cache_salt=salt,
                                                        partial=trial["prefix_fill"], **options)
            if repeat:
                stage(phase="before_metrics")
                trial["before"] = scrape_metrics(args.base_url)
            trial["request"] = {}
            stage(phase="request" if repeat else "warmup")
            trial["request"] = stream_completion(row["prompt"], args.tokens, cache_salt=salt,
                                                partial=trial["request"], **options)
            if repeat:
                stage(phase="after_metrics")  # The response is durable before the next network call.
                trial["after"] = scrape_metrics(args.base_url)
                stage(phase="metrics_validation")
                trial["apc"] = apc_metrics(trial["before"], trial["after"], args.apc)
                case["samples"].append(trial)
            else:
                case["warmup"] = trial
            del case["pending"]
            checkpoint()


def environment():
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("本地测量需要 CUDA 版 PyTorch 和可用 GPU")
    try:
        lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=5,
        ).splitlines()
        driver = lines[0].strip() if lines else None
    except (OSError, subprocess.SubprocessError):
        driver = None
    return {
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "driver": driver,
    }


def run(args, out):
    from .results import progress

    progress(condition={"topic": args.topic}, phase="setup", repeat=None)
    if args.topic == "serve":
        serve(args, out)
        return
    from .decode_cases import decode_matrix, validate_topic_requests
    from .kv_cases import lab01, lab02, lab03

    if args.topic in {"01", "02"}:
        from .kv_cases import query_check
        lengths = {"01": (64, 512), "02": (35, 511)}[args.topic]
        query_check(args.queries, [lengths[0] if args.smoke else lengths[1]])
    elif args.topic in {"04", "05", "06"}:
        validate_topic_requests(args.topic, read_requests(args.inputs))
    out["environment"].update(environment())
    target = load_qwen(args.model)
    out["environment"].update(attention_backend=target.config._attn_implementation, dtype=str(target.dtype),
                              target_config_commit=getattr(target.config, "_commit_hash", None))
    kernels = {"01": lab01, "02": lab02, "03": lab03}
    if args.topic in kernels:
        kernels[args.topic](target, args, out)
        return
    from transformers import AutoTokenizer

    assistant = load_qwen(args.draft) if args.topic in {"04", "06"} else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    requests = read_requests(args.inputs, tokenizer)
    decode_matrix(args.topic, target, assistant, args, requests, out)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.topic in {"04", "05", "06", "serve"} and args.inputs is None:
        p.error("该实验需要 --inputs")
    if args.repeats < (1 if args.smoke else 3) or args.tokens < 1 or args.queries < 1:
        p.error("正式测量至少 3 轮；输出和 Query 数必须大于零")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    out = {
        "started_at": datetime.now(UTC).isoformat(), "config": config, "cases": [],
        "environment": {"platform": platform.platform(), "python": platform.python_version()},
    }
    from .results import ResultFile

    try:
        result = ResultFile(args.output, out)
    except FileExistsError:
        p.error("--output 已存在，请指定新路径以保留以前的结果")
    with result:
        try:
            run(args, out)
            result.finish("completed")
        except KeyboardInterrupt as exc:
            result.finish("interrupted", exc)
            return 130
        except Exception as exc:
            result.finish("failed", exc)
            raise
        finally:
            print(args.output)
    return 0
