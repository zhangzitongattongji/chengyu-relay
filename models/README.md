# 模型安装位置

KLENT 的正式训练由用户自行完成。训练并导出后，把以下文件放入本目录下的 `klent/`：

```text
models/klent/model_weights.pt
models/klent/model_manifest.json
```

可选保留：

```text
models/klent/train_config.json
models/klent/metrics.jsonl
```

应用推理只读取 `model_weights.pt` 与 `model_manifest.json`。加载时会严格核对 protocolVersion、encoderVersion、rulesVersion、vocabHash、charHash 和网络形状；不匹配会被拒绝，不会通过补零、截断或忽略键来“兼容”。

本目录当前没有附带任何正式权重，也不存在伪造 checkpoint。测试中的临时随机网络只用于验证梯度、保存和恢复，属于测试夹具，不能安装为正式模型。未安装权重时，KLENT 模式在界面显示“未训练／未安装权重，暂不可用”，后端也会拒绝绕过界面发起 KLENT 对局。

安装步骤详见 `docs/KLENT训练指南.md`。
