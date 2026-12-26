# 从安装到导出

以下命令在项目根目录的 PowerShell 执行。先按 [README](../README.md) 准备环境。无需激活虚拟环境，也不要使用其他项目的 pip。

## 1　检查环境和数据

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip check
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $py -m pytest -q
& $py scripts/prepare_data.py
& $py scripts/prepare_data.py --config configs/experiments/pilot.yaml
& $py scripts/smoke.py --e5
```

没有预训练权重时，先运行 `& $py scripts/download_encoder.py`。下载器固定 [multilingual-e5-small 的版本](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)，仅取配置、分词器和 safetensors 文件。其他脚本从本地加载。无网络时可先用不带 `--e5` 的 smoke 检查脚本和梯度流。此时用确定性的字符向量代替真实 E5，只能验证程序连通性。

检查脚本会报告训练和验证两份文件的窗口与标签数，并检查同源组是否重合。未通过时先找出是文件变更、行尾转换还是加载器不兼容，不要直接重算校验值来掩盖差异。

## 2　准备向量和验证基线

```powershell
& $py scripts/cache_embeddings.py --device auto
& $py scripts/baselines.py
```

E5 分别为各集合中的唯一原文计算向量。缓存键包含文字内容与顺序、编码器文件摘要、词元长度、前缀、池化约定和 Transformers 版本。修改训练层参数可以复用缓存。若改变编码算法，应同步更新缓存签名。缓存可以重新生成。训练命令会自动补齐缺失缓存，无需重复执行。

两个比较基线都在验证集运行。第一种总选最后一条，第二种强制选余弦最相似的一条。它们不会输出“可能”，因此应同时记录唯一目标命中和三类 F1。可用 `--method last` 单独运行第一种。

## 3　开始一轮训练

```powershell
& $py scripts/train.py --name exp_001
& $py scripts/validate.py --run runs/exp_001
```

[默认训练配置](../configs/train.yaml) 采用种子 42、批量 32、AdamW、学习率 0.0003、权重衰减 0.01、梯度范数上限 1。每轮洗牌只用训练样本。类别权重按训练位置数量的倒数平方根计算，再归一化至三个权重均值为 1。损失按真实位置的权重总和归一化。长窗口包含更多位置，在当前设计下贡献也会更多。

最多 15 轮，验证集 macro-F1 严格提高时更新最佳权重，连续 4 轮无提高即停。若明确指定 CUDA 但机器不可用会报错，可选 `--device cpu`。默认 auto 优先使用 CUDA。种子用于复现实验顺序，不能保证不同显卡、驱动及库版本的逐位一致。

| 运行目录里的文件 | 含义 |
|---|---|
| `config.yaml`、`metadata.json` | 合并后的参数、版本、设备、类别计数、编码器签名、特征定义与数据摘要 |
| `logs/history.jsonl` | 每轮的训练损失、验证 macro-F1、耗时 |
| `checkpoints/best.pt` | 最优轮次的关系网络与元数据。验证、推理和导出均使用它 |
| `checkpoints/last.pt` | 最后一轮权重与优化器状态，保留供诊断。当前 CLI 没有断点续训入口 |
| `metrics.json`、`errors.jsonl` | 最优轮次验证报告与逐窗错例。错例含原文，只保存在本地 |
| `validation.json` | 单独运行 validate.py 后的复算结果，含权重摘要 |
| `final_test.json` | 方案冻结后单独执行的最终测试结果 |

## 4　单条推理、导出和最终评估

```powershell
& $py scripts/predict.py --run runs/exp_001 --input examples/preview.json
& $py scripts/export_model.py --run runs/exp_001 --out exports/exp_001
& $py scripts/predict.py --bundle exports/exp_001 --input examples/preview.json
```

导出包含 E5、分词器、回复网络权重和元数据，仍需本仓库的 Python 推理代码及匹配版本的依赖。当前没有 Java/ONNX 接口。预测返回原消息 ID、类别和三类 Softmax 值。空历史返回空数组。调用方负责预览窗口、修订去重和用户显式选择。

**选择方案期间请跳过以下命令。** 最终模型和评估口径固定后，按真实运行名称执行一次。

```powershell
& $py scripts/evaluate_test.py --run runs/exp_001 --confirm-final
```

脚本核对数据和编码器签名，拒绝试标子集运行及同一目录已有的最终结果。若已根据测试反馈修改策略，需要另留独立评测数据。
