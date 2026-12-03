# 小组协作说明

## 选题与目标

本组选择 **01 · KV Cache 量化**。基础实现位于 `src/inference_labs/lab01_quant.py`，完成 `quantize` 和 `dequantize`，支持 per-tensor 与 per-head Scale，并按题页要求验证 FP8 存储、反量化、误差、GPU 阶段耗时及 vLLM BF16/FP8 KV 服务对照。

本题的 Scale 校准属于进阶；融合量化或混合精度属于挑战。先完成基础验收，再根据时间和 GPU 预算决定是否开展。其他题目的 TODO 保持原样。

## 六人分工

| 成员 | 主责 | 主要产出 |
|---|---|---|
| 组员 1 | 核心实现 | 实现并说明 `quantize`、`dequantize`；维护对应实现分支。 |
| 组员 2 | 正确性与边界 | 推导手算例，补充自选边界检查，复核 dtype、形状、设备、Scale 和误差。 |
| 组员 3 | 本地 GPU 实验 | 运行题目要求的 Qwen 层张量矩阵，保存命令、环境信息和原始 JSON。 |
| 组员 4 | vLLM 服务对照 | 完成 BF16/FP8 KV 对照，记录版本、实际后端、启动命令、日志和结果。 |
| 组员 5 | 进阶实验 | 基础结果稳定后负责 Scale 校准；时间允许时再评估融合量化或混合精度挑战。 |
| 组员 6 | 数据复核与交付 | 复算关键指标、安排交叉复跑，整合报告、图表和展演材料。 |

成员可互相协助。至少由另一位成员复核实现和一项实验结论。GPU 正式测量按组内时段排队；每次运行使用新的结果文件名，避免并发任务相互影响或覆盖数据。

## Git 分支与 Pull Request 约定

- `main` 保存组内已复核、可复现的版本；不要直接向 `main` 推送实验性改动。
- 每项工作从最新 `main` 创建分支，命名格式为 `<类型>/<简短主题>`，例如 `feat/fp8-quantize`、`test/quantization-edges`、`docs/scale-calibration`。
- 提交保持小而清楚，提交说明描述改动内容，例如 `Implement per-head FP8 scaling`。
- 完成后向 `main` 创建 Pull Request。PR 说明改动目的、影响文件、验证命令及结果；涉及测量时附上原始结果文件路径和运行条件。
- 至少一位非作者成员检查 PR。核心实现由组员 2 复核；实验结论和指标由组员 6 或组员 5 交叉复算。复核意见处理后再合并。
- 合并前运行本题专项测试。不要修改公开测试断言、教师驱动、评分规则或实验契约来绕过失败。
- 模型权重、虚拟环境、访问凭据和个人机器配置不提交到仓库。GPU 原始结果按题目要求保留，并使用唯一文件名。

## 环境安装

使用 Python 3.11 或更高版本。正式 GPU 实验需要已经配置好 CUDA 的 PyTorch 环境；项目依赖安装不会替你安装 PyTorch。

```bash
python -m pip install -e ".[dev,models]"
```

检查 Python、PyTorch、Transformers 和 CUDA：

```bash
python -c "import platform, torch, transformers; print('Python:', platform.python_version(), 'PyTorch:', torch.__version__, 'Transformers:', transformers.__version__, 'CUDA:', torch.version.cuda, 'GPU:', torch.cuda.get_device_name() if torch.cuda.is_available() else '不可用')"
```

课程环境要求 Transformers `4.57.3`。CPU 可用于逻辑和边界练习；GPU 正确性与性能验收须在可用 CUDA 设备上完成。模型快照路径按实际环境配置，不将模型文件放入 Git 仓库。

## 01 测试与运行

运行 01 题公开测试：

```bash
python -m pytest -m student tests/student/test_lab01.py
```

项目默认 `python -m pytest` 会排除标记为 `student` 的专项测试，因此不能用默认测试命令代替上面的命令。组内新增测试应覆盖题页中的小输入、零值、不同 Head 动态范围和非法输入，并保留公开测试原样。

GPU 短试跑示例：

```bash
python -m inference_labs 01 --smoke --repeats 1 --output results/01-smoke-<成员或日期>.json
```

正式矩阵按 `topics/01-kv-quantization.md` 执行。短试跑用于联调，不作为正式性能结果。每次运行使用新的 `--output`；报告中区分数值正确性、存储节省、本地阶段耗时和 vLLM 服务侧表现。
