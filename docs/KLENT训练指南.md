# KLENT 成语接龙训练指南

本指南面向用户后续自行正式训练。当前项目没有附带正式权重，也没有替你登录 AutoDL、租用 GPU 或开展长时间训练。

## 1. 本地依赖

推荐 Python 3.12，Node.js 20 或更高版本。项目根目录执行：

```bash
python -m venv .venv
# Windows
.venv\Scripts\python -m pip install -r training/requirements.txt
# Linux / AutoDL
.venv/bin/python -m pip install -r training/requirements.txt
```

本次代码级验证使用 Python 3.12.4 与 CPU PyTorch 2.15.0+cpu（`numpy 2.5.5`）。正式训练可根据 AutoDL 镜像选择对应 CUDA 版 PyTorch；不要盲目同时安装多个版本。训练工具不需要 DeepSeek/OpenAI API Key，也不会访问外部模型。

## 2. 准备或核对词库

仓库已附带生成的 `full` 和 `tiny` profile。需要重建时：

```bash
python -m training.prepare_data --config training/configs/data.json
python -m unittest discover -s training/tests
```

输出位于 `data/profiles/<profile>/`：

- `words.json`：冻结有序词表，索引即 `wordId`；
- `characters.json`：冻结字符映射；
- `manifest.json`：词库 ID、数量、哈希、规则、来源和准备版本；
- 开局 train／validation／test 划分文件及统计。

同一配置和 seed 应得到相同哈希。更换词库后必须重新训练并导出，不能混用旧权重。训练、验证、测试按开局划分，不是把同一轨迹的单步随机拆开。

## 3. 配置正式训练

复制并检查 `training/configs/user_train.json`，主要字段包括：

- `dictionaryId`：`full` 或 `tiny`；
- 网络层数、宽度；
- 学习率、batch size、迭代数、自我对弈局数；
- `alpha`、`beta`、`lambda`；
- `seed`、`device`（`cpu` 或 `cuda`）和输出目录。

配置初值用于说明接口，未宣称调优。没有兼容 GPU 时使用 `cpu`；指定 `cuda` 但环境不可用时应明确报错，不静默伪称使用 GPU。

## 4. 在 AutoDL 上运行

1. 按 AutoDL 官方文档创建你自行选择的实例，本文不指定付费配置、账号或费用。
2. 上传项目源码、`training/`、`data/idioms.json` 与所需 profile；不要上传 `.local`、真实密钥、个人 exports 或浏览器资料。
3. 在实例中安装依赖并核对词库 manifest。
4. 先做参数和标准测试，再启动你自己的正式训练：

```bash
python -m training.prepare_data --config training/configs/data.json
python -m unittest discover -s training/tests
python -m training.train --config training/configs/user_train.json --output runs/my_run
```

5. 需要续训时：

```bash
python -m training.train --resume runs/my_run/training_state.pt
```

恢复文件包含 optimizer、轮次／步数和随机状态；只加载模型权重不等于完整续训。程序按配置周期保存，正常中断时也保存。`metrics.jsonl` 只记录实际运行数据。

## 5. 验证与导出

验证使用独立 validation 开局；test 留给你后续最终评估：

```bash
python -m training.evaluate --config training/configs/eval.json --model runs/my_run
python -m training.export_model --run runs/my_run --output models/my_model
```

正式运行后按实际情况下载：

```text
model_weights.pt
model_manifest.json
training_state.pt
train_config.json
metrics.jsonl
validation.jsonl
```

不要把测试用的临时随机网络、测试 checkpoint 或协议替身导出为正式模型。

## 6. 安装到本地应用

把导出的 `model_weights.pt` 和 `model_manifest.json` 放入：

```text
models/klent/
```

如需保留训练记录，可一并保存其他文件，但应用推理只读取模型与清单。重新打开应用或刷新算法状态后，D 只有在协议、词库哈希、字符哈希、规则和编码版本、网络形状全部通过时才显示 `ready`。

网页和终端都可查看状态：

- `missing_weights`：尚未安装；
- `missing_runtime`：没有可用 Python；
- `incompatible`：模型与当前词库／规则不匹配；
- `load_error`：依赖、文件或协议加载失败；
- `ready`：可以使用。

可用 `CHENGYU_PYTHON` 指定本地 Python 解释器。推理进程常驻，stdout 只传 JSON Lines，日志写 stderr；不要往协议 stdout 打印调试信息。

## 7. 常见问题

- **D 一直不可用**：先看状态原因，不要用随机权重或其他算法冒充。
- **词库哈希不符**：使用导出时同一个 profile，或重新准备数据并训练。
- **形状不符**：网络宽度、层数或词表大小改变后需重新导出匹配模型。
- **CUDA 不可用**：改用正确的 PyTorch 镜像，或配置 `cpu`。
- **训练很慢**：这是实际计算预算问题，不是前端故障；记录硬件与配置，不写未测量的速度承诺。
- **推理失败**：应用不会提交半步对局，也不会自动换成 A/B/C；检查 `.local` 中本机服务日志和模型清单。
