# 成语接龙博弈智能体（字有回响）

> 基于对抗搜索、蒙特卡洛树搜索与自我对弈强化学习的成语接龙智能决策系统

一个本地运行的成语接龙对弈程序：人类玩家与电脑智能体轮流接龙，电脑侧提供**四种不同的 AI 算法**，在同一套博弈环境与合法动作接口下平行实现，展示「搜索、模拟、战术推理与学习」四类决策范式的差异。

- 应用名：`chengyu-relay`
- 版本：`2.0.0`
- 规则版本：`idiom-chain-v1`

---

## 四种算法

| ID | 界面名称 | 技术路线 | 决策依据 |
| --- | --- | --- | --- |
| `alphabeta` | α-β 搜索 | 迭代加深 Negamax/Minimax + α-β 剪枝 + 走法排序 | 递归推演未来 |
| `mcts` | UCT-MCTS | 选择 / 扩展 / 模拟 / 回传 四阶段 | 随机对局的统计结果 |
| `hybrid` | MCTS-Minimax | MCTS 新扩展节点的 2-ply 三值战术检查（WIN/LOSS/UNKNOWN） | 局部战术证明 + 随机搜索 |
| `klent` | KLENT 自我对弈模型 | 本地 PyTorch 策略 + Action-Q 网络（正则化策略优化 + λ-回报） | 从自我对弈经验中学习 |

四种模式**完全在本地运行**，不调用 DeepSeek 或其他大模型 API（`deepseek.mjs` 仅作历史接口保留）。

---

## 游戏规则

- 后一个四字成语的**首字必须等于**前一个成语的**末字**（首尾同字，不支持同音接龙）。
- 本局所有成语**不可重复**，开局词也进入已用集合。
- 开局词不计入任何一方的出招，随后由玩家先接。
- 轮到某一方而没有合法动作时，该方**判负**。
- 提示只填入输入框，不会直接代出招。

---

## 快速开始

**环境要求**：Node.js 20 或更高版本；KLENT 推理额外需要 Python 3.12 与 PyTorch（未安装模型不影响其余三种算法）。

解压后双击任一入口即可运行：

- `启动成语接龙.vbs` —— 图形窗口版（浏览器窗口）
- `启动终端版.vbs` —— 全屏终端版（键盘快捷键，F1 查看帮助）

或手动启动本地服务：

```bash
npm start          # 启动本地服务，默认 http://127.0.0.1:38765
npm run terminal   # 终端版
```

新局可选择 `full` 完整词库（29,502 词）或 `tiny` 小型实验词库（512 词）。

---

## 项目结构

```
成语接龙/
├── server.mjs            # 本地 HTTP 服务（127.0.0.1:38765）
├── engine.mjs            # 对局引擎（schema v2、revision 事务、词库校验）
├── vocabulary.mjs        # 冻结词库加载 + 哈希校验 + wordId 映射
├── config.mjs            # 版本、规则、搜索预算配置
├── algorithms/           # 四种算法：状态、预算、评价、搜索、调度、worker、KLENT 桥接
├── training/             # KLENT 数据准备 / 环境 / 网络 / 训练 / 评估 / 导出 / 推理（Python + PyTorch）
├── data/
│   ├── idioms.json       # 原始成语词条（释义 + 拼音）
│   └── profiles/         # full / tiny 冻结词表、字符映射、manifest、开局划分
├── models/klent/         # KLENT 模型权重与清单（model_weights.pt / model_manifest.json）
├── public/               # Web 图形界面
├── terminal*.mjs         # 终端界面
├── tests/                # Node 自动化测试
├── docs/                 # 算法说明、KLENT 训练指南、方法对照、交付报告
├── experiments/arena.mjs # A/B/C 本地对战与局面测试工具
└── 使用说明.md            # 完整操作说明
```

---

## 博弈建模

成语接龙被形式化为一个**双人、零和、完全信息、有限离散**的博弈：

- 状态 `s`：待接汉字 + 已用成语集合 + 行动方
- 动作 `a`：合法且未使用的成语
- 转移 `T(s,a)`：更新待接字、历史集合并换手
- 终局：无合法动作，胜 `+1` / 负 `−1`

搜索中的截断评价采用有界 `tanh` 形式，与真实终局 `±1` 区分，不冒充已经证明的胜负。

---

## 词库与数据

- 来源：[pwxcoo/chinese-xinhua](https://github.com/pwxcoo/chinese-xinhua)（MIT License）
- 原始 30,895 条 → 过滤为 **29,502 个唯一四字成语、4,846 个汉字**
- `full`：29,502 词（训练 21,057 / 验证 2,631 / 测试 2,631 开局划分）
- `tiny`：512 词（可复现的小规模规则与训练检查）
- 词表顺序冻结，`wordId` 为数组索引，Node 与 Python 共用相同 manifest 与哈希

---

## KLENT 训练（可选）

KLENT 的正式训练由用户自行完成。数据准备、训练、验证、续训与导出入口位于 `training/`，参考论文：

> Ota et al., *Revisiting Regularized Policy Optimization for Stable and Efficient Reinforcement Learning in Two-Player Games*（arXiv:2602.10894）

```bash
python -m training.prepare_data --config training/configs/data.json
python -m training.train --config training/configs/user_train.json --output runs/my_run
python -m training.evaluate --config training/configs/eval.json --model runs/my_run
python -m training.export_model --run runs/my_run --output models/my_model
```

训练后把 `model_weights.pt` 与 `model_manifest.json` 安装到 `models/klent/`。完整步骤见 `docs/KLENT训练指南.md`。

---

## 测试

```bash
node --test                          # Node 全量测试（61 项）
python -m unittest discover -s training/tests   # Python/PyTorch 训练与推理测试（13 项）
```

---

## 许可

代码与工程实现为课程作业产出；词库数据沿用上游 [chinese-xinhua](https://github.com/pwxcoo/chinese-xinhua) 的 MIT License（见 `data/LICENSE.chinese-xinhua.txt`）。
