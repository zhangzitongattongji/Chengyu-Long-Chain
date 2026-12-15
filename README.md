# 字有回响 · 成语接龙续航版

人工智能基础课程项目。玩家先接，电脑与玩家交替从同一词库接龙，目标是在玩法规则内尽量接得更久。

## Windows 启动

- 双击 `启动终端版.vbs` 打开全屏终端版（终端内按 `F1` 查看帮助、`F2` 切换四算法），或双击 `启动成语接龙.vbs` 打开图形版。
- 需要 Node.js 20 或更新版本。也可在项目目录执行 `node server.mjs`，再在另一终端执行 `node terminal.mjs` 打开终端版（或访问 `http://127.0.0.1:38766`）。
- 前三种算法开箱即用。第四种模式支持上传项目内的 `chengyu-colab.ipynb` 到 Google Colab 一键训练并导出权重到 `models/gumbel-graph/`。

## 规则与四层递进算法

后一个四字成语的首字必须等于前一个成语的末字。本局成语不能重复，开局词占用词条但计 0 步。玩家和电脑每接一个合法成语各计 1 步，任何一方无词可接即结束。

| 模式 | 课程与前沿定位 | 续航策略 |
| --- | --- | --- |
| `α-β 搜索` | 教材基础（第 4 讲 4.3–4.5） | 迭代加深 Minimax + α-β 剪枝，按最坏对抗玩家评估后续步数。 |
| `图核 Expectimax` | 教材扩展（第 4 讲 4.2 + 第 6 讲 6.6 + 第 2 讲 2.5） | 风险感知期望对手建模，融合汉字有向图 Tarjan 强连通核（SCC）剥离启发式与置换表。 |
| `证明数 GPN-MCTS` | 前沿搜索论文（[Kowalski et al., 2025](https://arxiv.org/abs/2506.13249)） | Score-Bounded 广义证明数 MCTS，用简化证明数偏置聚焦窄逼着通道并用精确得分上下界剪枝。 |
| `Gumbel 图策略网络` | 深度强化学习前沿（[Danihelka et al., ICLR 2022](https://openreview.net/forum?id=bERaNdoegnO)） | 12 维有向图边特征 + 字嵌入双角色独立头网络，结合 Gumbel Sequential Halving 前瞻规划。 |

## 词库与 Colab 训练

- `full` 完整词库 29,502 词，`tiny` 流程检查词库 512 词。冻结词表与数据划分见 `data/profiles/`。
- 将项目根目录的 `chengyu-colab.ipynb` 直接上传至 Google Colab，按顺序执行单元格即可在 GPU 上完成训练、评估、导出以及四算法同场对照，下载解压后把 `model_weights.pt` 和 `model_manifest.json` 放入 `models/gumbel-graph/` 即可启用算法 4。
- [训练与权重安装说明](AUTODL训练说明.md) · [终端版与图形版使用说明](使用说明.md)


## 使用随仓库提供的模型

完整词库的模型已经训练 100 轮，可直接使用。前三种算法只需要 Node.js，无需安装 npm 依赖。第四种算法还需要 Python 和 PyTorch，支持 CPU 推理。在项目根目录运行以下 PowerShell 命令（已有 PyTorch 环境可直接将 CHENGYU_PYTHON 指向对应解释器）。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r training/requirements.txt
$env:CHENGYU_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
node server.mjs
```

浏览器打开 http://127.0.0.1:38766 。终端版按 F5 查看模型状态。四种模式均在本机运行，无需 API 密钥。重新训练时请同时替换模型目录中的权重和清单。

## 实验结果

下表给出每种策略在同一批 200 个测试开局中的平均接龙步数。玩家先行，双方合计，最多记录 256 步。刁难玩家每次选择让电脑下一步候选最少的词。

| 玩家 | α–β | Expectimax | GPN-MCTS | Gumbel | 随机电脑 |
|---|---:|---:|---:|---:|---:|
| [随机](gumbel-random-full.json) |209.615|205.165|165.045|148.670|9.715|
| [刁难](gumbel-adversarial-full.json) |9.055|4.415|7.205|4.525|2.260|

随机条件下 α–β 有 142 局达到上限后仍可继续。刁难条件下 108 局在电脑首次行动前结束。前三种方法的名义搜索预算为每步 300 毫秒，Gumbel 使用固定候选规划。不同机器的限时搜索结果可能不同。

## 测试与复现

在配置好 Python 的终端中执行。完整对照耗时较长。

```powershell
node --test
node experiments/arena.mjs --profile=full --split=test --modes=alphabeta,expectimax,gpn_mcts,gumbel,random --opponent=random --games=200 --time=300 --max-steps=256 --seed=20261202
node experiments/arena.mjs --profile=full --split=test --modes=alphabeta,expectimax,gpn_mcts,gumbel,random --opponent=adversarial --games=200 --time=300 --max-steps=256 --seed=20261202
```

## 仓库结构与数据来源

- `algorithms/` 提供搜索和模型调用，`public/` 提供浏览器界面，`terminal*.mjs` 提供终端界面。
- `training/` 包含训练、评估与导出工具，`models/gumbel-graph/` 保存推理权重及清单。
- `experiments/` 包含对照实验程序，`tests/` 和 `training/tests/` 包含测试。
- `data/` 包含词库和开局划分。词库来自 [chinese-xinhua](https://github.com/pwxcoo/chinese-xinhua)，保留[原始 MIT 许可](data/LICENSE.chinese-xinhua.txt)和[处理记录](data/source.json)。该许可仅说明词库来源。
