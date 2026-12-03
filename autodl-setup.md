# AutoDL 环境配置参考

这次在 **NVIDIA GeForce RTX 4090 D** 上跑通了 Qwen3-4B 的 GPU 前向和工具自检。下面按当时的目录举例：工程在 `~/stu`，权重在 `/root/autodl-tmp/models/qwen3-4b`。已有可用环境或模型时，直接复用，换成自己的路径即可。

## 1. 安装实验工程

新建实例时，镜像可参考 **Python 3.12、PyTorch 2.8.0、CUDA 12.8**。项目需要 Python 3.11 或更高版本；如果镜像已带 CUDA 版 PyTorch，不必重装。

用 JupyterLab 把 `inference-student.zip` 上传到主目录，打开 **Terminal**。首次使用时解压；如果已解压到 `~/stu`，直接进入该目录。

```bash
unzip ~/inference-student.zip -d ~/stu
```

```bash
cd ~/stu
```

```bash
python -m pip install -e ".[dev,models]"
```

这条命令会安装课程使用的 `transformers==4.57.3`。可用下面一行查看本机实际版本和显卡：

```bash
python -c "import platform, torch, transformers; print(platform.python_version(), torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.get_device_name() if torch.cuda.is_available() else 'GPU 不可用')"
```

## 2. 把模型放到数据盘

第一次下载时，在同一个终端开启 [AutoDL 学术加速](https://www.autodl.com/docs/network_turbo/)，再拉取课程指定的模型快照。已经下载好就直接去第 3 步。

```bash
source /etc/network_turbo
```

```bash
HF_ENDPOINT=https://huggingface.co HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir /root/autodl-tmp/models/qwen3-4b --max-workers 1
```

我们遇到过两种下载错误：`Network is unreachable` 表示当时连不上站点，先确认在开启加速的终端重试；`429 Too Many Requests` 表示被限流，等几分钟再试即可，不用删除已下载的文件。

## 3. 验机并开始实验

先加载真实权重，算一次 GPU 前向：

```bash
python -c "import torch; from inference_labs.inference_lab_tools import load_qwen,qwen_forward; m=load_qwen('/root/autodl-tmp/models/qwen3-4b'); y=qwen_forward(m,[1,2,3],logits_to_keep=1).logits; print(torch.cuda.get_device_name(), y.device, 'finite:', torch.isfinite(y).all().item())"
```

再运行工具自检：

```bash
python -m pytest -q
```

本次实测输出如下。显卡名称和耗时随机器变化；`finite: True` 表示本次前向输出为有限值，`23 deselected` 表示默认未运行各题的专项测试。

```text
NVIDIA GeForce RTX 4090 D cuda:0 finite: True
8 passed, 23 deselected in 1.24s
```

到这里，环境就配好了。接下来按 [README 的选题表](README.md)进入本题，运行题页给出的公开测试和 GPU 短例。使用上面的数据盘路径时，给本地实验命令加 `--model /root/autodl-tmp/models/qwen3-4b`。只有 04、06 还需要草稿模型 Qwen3-0.6B，下载命令见 [README 的安装说明](README.md#安装与联调)。
