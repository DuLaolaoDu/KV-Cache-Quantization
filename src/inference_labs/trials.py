"""实验 04–06：把每次生成及其验收结果归入对应条件。"""

from time import perf_counter

from .results import checkpoint, progress


def run_trials(out, request_id, variant, repeats, one, *, check=None):
    started = perf_counter()
    samples = []
    case = {"id": request_id, "variant": variant, "samples": samples}
    out["cases"].append(case)
    # 第 0 次是预热，使用同一判据，但不进入性能样本。
    for repeat in range(repeats + 1):
        phase = "measurement" if repeat else "warmup"
        progress(condition={"id": request_id, "variant": variant}, phase=phase, repeat=repeat or None)
        sample = None
        try:
            sample = one()
            if check is not None:
                check(sample)
        except (Exception, KeyboardInterrupt) as exc:
            error = {
                "phase": phase,
                "type": type(exc).__name__, "message": str(exc),
            }
            if repeat:
                error["repeat"] = repeat
            if sample is not None:
                error["sample"] = sample
            elif hasattr(exc, "partial_sample"):
                error["partial_sample"] = exc.partial_sample
            case["error"] = error
            raise
        if repeat:
            samples.append(sample)
        checkpoint()
    case["wall_s"] = perf_counter() - started
    checkpoint()
    return samples
