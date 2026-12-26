# mix_reply_model

Mix 的独立模型研发项目。给定翻译预览时可见的多语言游戏公屏和一条中文草稿，对**每条历史消息**判断它与草稿的关系。模型输出未直接回复、可能回复、确定回复三类分数。自动选择对象、目标语言、翻译和发送由后续客户端处理。

**新会话从 [项目交接文档](HANDOFF.md) 开始。** [数据批次](datasets/batch-01/README.md) · [网络结构](docs/architecture.md) · [训练与复现](docs/training.md) · [评测与实验计划](docs/experiments.md)

## 在 Windows 上开始

在仓库根目录打开 PowerShell。已有本地环境时可从下面第二段开始。新机器建议使用 Python 3.13，先安装与机器匹配的 PyTorch。下列安装命令适配本项目开发机的 NVIDIA 环境，其他设备可参考 [PyTorch 安装选项](https://pytorch.org/get-started/previous-versions/)。

```powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -e ".[dev]"
& $py scripts/download_encoder.py
```

检查环境、数据与网络。单元测试用自造数据，最后一条会用本地 E5 做一次临时参数更新、权重回读和导出验证，退出后清理临时产物。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q
& $py scripts/prepare_data.py
& $py scripts/smoke.py --device auto --e5
```

## 第一轮实验

训练与验证脚本只读取开发集合。正式训练前请先了解模拟数据的局限，参见 [数据说明](docs/dataset.md)。

```powershell
& $py scripts/cache_embeddings.py
& $py scripts/baselines.py
& $py scripts/train.py --name exp_001
& $py scripts/validate.py --run runs/exp_001
& $py scripts/predict.py --run runs/exp_001 --input examples/preview.json
```

预训练权重、向量缓存、虚拟环境、训练记录与导出权重都保留在本地。Git 版本包含模拟数据、复核历史、源码、配置、测试与文档。数据集可独立使用，无需安装 Mix Translation。项目目前没有发布训练好的回复分类器。

## 目录

| 位置 | 用途 |
|---|---|
| [configs/](configs/) | 模型、数据、优化器默认值与可叠加的实验配置 |
| [datasets/](datasets/) | batch-01 完整数据及生成工具，v1、v2-draft 留作历史对照 |
| [src/mix_reply/](src/mix_reply/) | 数据转换、网络、训练、推理、评测 |
| [scripts/](scripts/) | 命令行入口，项目内相对路径以这个仓库为起点 |
| [tests/](tests/) | 离线代码测试，与模型保留评测分开 |
| [examples/](examples/) | 单次推理输入格式 |
| `pretrained/`、`cache/` | 预训练模型与可重新计算的向量 |
| `runs/`、`exports/` | 每轮实验记录和面向 Python 的导出包 |
