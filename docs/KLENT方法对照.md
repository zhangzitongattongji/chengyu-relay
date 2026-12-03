# KLENT 论文、作者实现与本项目对照

## 1. 核对版本

- 论文：Ota 等，*Revisiting Regularized Policy Optimization for Stable and Efficient Reinforcement Learning in Two-Player Games*，arXiv:2602.10894v2，<https://arxiv.org/html/2602.10894v2>。
- 作者项目：<https://kazukiohta.github.io/klent/>。
- 作者实现：<https://github.com/KazukiOhta/klent>。
- 本次核对的 `main` commit：`b10ff63d3d22422d0eadaa8000261b6b314060b9`，提交日期 2026-07-12；核对的 `main.py` 来自该仓库。
- MCTS-Minimax 背景：Baier 与 Winands，*MCTS-Minimax Hybrids*；本项目只采用任务书指定的新扩展节点浅层检查组合，不宣称复现论文全部变体。

## 2. 数学对应

作者实现的自我对弈在每个状态得到行为网络的 logits `z_b` 和 action-Q `q_b`，改进策略写为：

```text
improved_logits = (beta * z_b + q_b) / (alpha + beta)
p_bar = softmax(improved_logits + log(legal_action_mask))
v_bar = sum_a p_bar(a|s) * q_b(s,a)
```

本项目 `training/targets.py` 使用任务书等价记号：

```text
u(a) = (q_b(s,a) + beta*z_b(s,a)) / (alpha+beta)
p_bar = softmax(u over legal actions); illegal probabilities = 0
v_bar(s) = sum_a p_bar(a|s)*q_b(s,a)
```

logits 与 log 概率在单一状态内只相差常数，因此归一化后的合法策略一致。`alpha`、`beta` 非负且和大于零，使用稳定 softmax，全屏蔽状态直接作为终局处理。

作者代码的 `calculate_targets` 使用 `gamma=-1`，终止时 `G_t=r_t`，否则：

```text
G_t = r_t - [(1-lambda)*v_bar(s_(t+1)) + lambda*G_(t+1)]
```

负号来自相邻状态轮到另一方。奖励按动作执行者计算：非终局为 0，合法动作使对手无词可接时为 +1。项目不把截断轨迹补成虚构平局。

## 3. 损失与行为网络

| 项目 | 作者实现 | 本项目适配 |
| --- | --- | --- |
| 行为网络 | 自我对弈使用当前参数快照 | 每轮冻结行为网络，目标全部 detach |
| 策略损失 | 全 N 维 logits 的 categorical cross-entropy | 保持一致，非法目标概率为 0 |
| Q 损失 | 只取实际执行动作的 Q，与 G 的平方误差 | 保持一致，不给未执行动作编造 Q=0 |
| 回报 | 两人零和、换手负号、lambda 延续 | 保持相同语义，配置直接给 lambda |
| 采样 | 按改进策略采样 | 按合法 `p_bar` 采样 |
| 网络 | JAX/Keras、PGX 棋盘观察、ResNet、policy/Q 双头 | Python/PyTorch、小型 MLP、成语完整状态编码、policy/Q 双头 |
| 测试时 | 作者项目含其评估与基线流程 | 本地推理只用 policy argmax，不给 D 添加 MCTS |

## 4. 状态与规则适配

原环境的棋盘观察被替换为：完整 `used` multi-hot、当前 `requiredChar` one-hot、`toPlay` 编码。成语 ID 不是按拼音或运行时重新排序生成，而是冻结词表索引。Node 与 Python 读取同一 `words.json`、`characters.json` 和 manifest。

原环境的开局、合法动作和奖励由 PGX 提供；本项目由 `training/env.py` 按成语首尾同字、四字准入、全局不重复规则实现。系统开局词进入 used 集合，但不作为任何一方的一次动作。

小词库模型只能用于相同 profile。加载器拒绝哈希、规则、编码版本或网络形状不符的模型，不通过补零、截断输出头或忽略键来“兼容”。

## 5. 未做的声称

本次交付的是适配代码和代码级验证。没有进行正式训练，没有 AutoDL 实验，没有真实棋力、学习曲线或胜率结论。临时单测中的随机网络只用于验证梯度、更新、保存和恢复，不是安装模型，也不能称为 KLENT 已学会成语接龙。
