# Self-Navigating Transformer (SNT v3)

## 用几何取代位置编码：一种无位置编码的结构几何学习方法

> **Self-Navigating Transformer: Learning Structural Geometry Without Positional Encoding**

---

## 核心思想

标准 Transformer 依赖静态位置编码（正弦函数或可学习嵌入表）告诉模型"你在第 i 个位置"。SNT v3 **完全放弃外部注入的时序位置信息**，让每个 token 通过一个可学习的扫描函数在高维单位超球面上**自主导航**——位置向量之间的 RBF 核偏置直接注入注意力，使结构相近的 token 互相增强。

> 我们不给模型"地址"，我们给模型一个"指南针"和一个"球面"。

---

## 架构概览

```
Input tokens → token_emb (语义流)
                |
         ┌── scan_fn ──────────────────────────┐
         |  pos ← norm(pos + Δ(pos, tok, ctx)) | ← 空间流
         |  ctx ← tanh(W·[pos, tok, ctx])      |
         └──────────────────────────────────────┘
                |
         pos_bias_ij = -s * (1 - exp(-‖pos_i - pos_j‖² / τ²))
                |
         Attention = softmax(QK^T/√d + pos_bias) · V
```

- **单位超球面** S^{d-1}：L2 硬归一化，位置向量始终在球面上
- **RBF 核偏置**：结构距离 → 注意力权重，结构相近的 token 互相增强
- **双流设计**：语义流 + 空间流独立处理，加法汇合
- **三阶段发育训练**：GROW → PRUNE → XTAL，方差预算代谢驱动维度自主竞争

---

## 关键实验结果

### Triathlon 13 任务基准

| 任务 | 准确率 | 亮点 |
|------|--------|------|
| T7 递归回溯 | **93.6%** | 最强堆栈式记忆 |
| T10 暗影迷宫 | 77.6% | **D=100→96.2%** 🔥 泛化反超训练 |
| A2 嵌套逻辑 | 37.7% | **D=20→87.5%** 🔥 广义改善 |
| T6 双锚点 | 69.4% | 多参考点并行追踪 |
| A3 路径计数 | 0.0% | 唯一失败（计数≠几何） |

**12/13 任务取得非平凡准确率。**

### Dyck-k 括号语言

| 配置 | SNT | Baseline |
|------|-----|----------|
| Dyck-6 (13 token) | ~53% | ~40% |
| Dyck-24 (25 token) | **~46%** | ~23%（≈随机） |

SNT 仅用 32K 参数在 Dyck-24 上达到 46%——标准 Transformer 无法收敛。

### Context-Switch 多线程

- 位置导航弯曲度：**25-37×**（线性路径→高度非线性蜿蜒）
- 位置扰动破坏率：**87.4%**（位置已成为预测必要条件）

---

## 项目结构

```
publication/
├── paper/                   # 论文
│   └── paper_SNT_v3.md
├── src/                     # 核心源码
│   ├── SNT_V3.py            # SNT v3 模型定义
│   ├── config.py            # 超参数配置
│   ├── train.py             # 通用训练脚本
│   ├── snt_v3_train.py      # CS 匿名线程训练
│   ├── train_triathlon.py   # Triathlon 任务训练
│   ├── benchmark_triathlon.py # Triathlon 13 任务基准
│   ├── dataset.py           # 数据集生成
│   ├── model.py             # 基线 Transformer
│   ├── diagnose_sntv3.py    # 位置空间诊断
│   ├── diagnose_geometry.py # 几何分析
│   └── requirements.txt     # 依赖
├── baseline/                # 标准 Transformer 对照
│   └── model.py
└── results/                 # 实验结果
    ├── *.txt                # Triathlon 训练日志
    ├── dyck3_training.txt   # Dyck-k 训练日志
    └── screenshots/         # 实验截图
```

---

## 快速开始

```bash
# 安装依赖
pip install -r src/requirements.txt

# 训练 SNT v3 在 Dyck-k 上
python src/dyck_train.py

# 训练所有 13 个 Triathlon 任务
python src/train_triathlon.py all

# 评估已保存的 checkpoint
python src/run_triathlon.py checkpoints/dyck3_best.pkl

# 位置空间几何诊断
python src/diagnose_sntv3.py checkpoints/dyck3_best.pkl
```

---

## 引用

```bibtex
@article{snt_v3_2026,
  title={Self-Navigating Transformer: Learning Structural Geometry Without Positional Encoding},
  author={},
  journal={},
  year={2026}
}
```

## 许可证

Open Source — 详见源码文件头部注释。
