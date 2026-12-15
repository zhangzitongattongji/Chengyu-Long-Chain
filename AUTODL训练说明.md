# 第四算法（Gumbel 图策略网络）Colab / GPU 训练与权重安装说明

算法 4（`Gumbel 图策略网络`）结合汉字有向图 12 维动态拓扑边特征、字嵌入双角色独立头网络与 Gumbel Top-k + Sequential Halving 自我对弈规划。项目根目录已内置**单文件免上传词库的 `chengyu-colab.ipynb`**，直接上传到 Google Colab 即可运行。

## 1. Google Colab 一键训练（推荐）

1. 打开 [Google Colab](https://colab.research.google.com/)，点击「上传」并选择项目目录中的 **`chengyu-colab.ipynb`**。
2. 菜单栏选择「代码执行程序 / 运行时 → 更改运行时类型」，硬件加速器选择 **T4 GPU**（或其他可用 GPU）。
3. 按顺序运行单元格：
   - **第 1 步**：解包内置源码与 `full`（29,502 词）/ `tiny`（512 词）词库并校验 SHA256；
   - **第 2 步（可选）**：CPU 小词库快速冒烟检查；
   - **第 3–4 步**：设置训练轮数（默认 100 轮，T4 GPU 约数分钟完成），支持挂载 Google Drive 自动保存与断点续训；
   - **第 5 步**：在固定种子测试/验证开局上评估续航步数并与随机基线对比；
   - **第 6 步**：导出 `model_weights.pt` 与 `model_manifest.json` 并一键打包下载 ZIP；
   - **第 7 步（可选）**：直接在 Colab 内启动四算法（`α-β`、`图核 Expectimax`、`证明数 GPN-MCTS`、`Gumbel 图策略网络`）与随机基线同场对照表。

## 2. 在命令行 / AutoDL GPU 服务器训练（备选）

如果使用自有 GPU 服务器，可在项目根目录直接运行：

```bash
python -u -m training.train --config training/configs/autodl_full.json --output runs/gumbel_graph
python -m training.evaluate --model runs/gumbel_graph --split validation --limit 200 --device cuda
python -m training.evaluate --model runs/gumbel_graph --split test --limit 200 --device cuda
python -m training.export_model --run runs/gumbel_graph --output models/gumbel-graph
```

## 3. 安装权重到本地终端版 / 图形版应用

将下载解压得到的 `model_weights.pt` 和 `model_manifest.json` 放入项目下的 `models/gumbel-graph/` 目录：

```text
chengyu-long-chain/
└── models/
    └── gumbel-graph/
        ├── model_manifest.json
        └── model_weights.pt
```

本地推理需要可导入 PyTorch 的 Python（程序会自动探测系统 `python`、`.venv` 或 `C:\anaconda\python.exe` / `D:\anaconda\python.exe`，也可通过环境变量 `CHENGYU_PYTHON` 显式指定）。安装完成后打开终端版按 `F5` 可看到 `Gumbel 图策略网络 · 可用`，按 `F2` 选 `4` 即可开局对弈。
