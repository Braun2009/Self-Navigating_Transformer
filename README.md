# SNT v3 — Self-Navigating Transformer

**用几何取代编码。** 标准 Transformer 将位置信息注入输入层。SNT 让 token 在高维空间自主导航——位置不是标签，是坐标轨迹。

> 🧬 结构不应该是被记住的模式，而是被导航的空间。

## 核心机制

```
pos_{t+1} = norm(pos_t + MLP(pos_t, token_emb_t, ctx_t))     ← 扫描导航
bias_ij  = -s · (1 - exp(-‖pos_i - pos_j‖² / τ²))            ← RBF 偏置
x        = token_emb + proj(pos)                              ← 双流汇合
```

- **无绝对位置编码** — 每个 token 根据自己的语义身份和上下文记忆决定位移方向
- **RBF 核注意力偏置** — 高维球面上距离近 = 高注意力，直接跳回匹配锚点
- **深度无关泛化** — 训练 D=1-10，测试 D=101 准确率差 <3%

## 实验结果

| 测试深度 | 准确率 | 配置 |
|------:|------:|------|
| 1 | 33.3% | Dyck-3, 7 vocab |
| 10 (训练) | 53.9% | pos_dim=32, d_model=24 |
| 50 | 51.1% | RBF: s=8.0, τ=1.0 |
| 100 | 51.6% | budget 16→0.5 |
| 101 | 51.3% | 36,983 params |

随机基线 33.3%。D=96-101 均值 51.1% ±0.5%——**结构稳定，不是噪声。**

## 快速开始

```bash
pip install -r requirements.txt
python dyck_train.py          # Dyck-3 训练 + 深度扫描
python diagnose_geometry.py   # 几何诊断 / PCA 可视化
```

```python
from SNT_V3 import SNT_V3
from config import Config

config = Config(d_model=24, num_layers=3, position_dim=128, vocab_size=7)
model = SNT_V3(config)
```

## 代码结构

```
├── SNT_V3.py              ← 核心模型 (球面扫描 + RBF 偏置)
├── dyck_train.py          ← Dyck-k 训练入口
├── config.py              ← 全局配置
├── model.py               ← 1D/2D 标准 Transformer 基线
├── baseline/              ← 标准基线 (learned PE)
├── dataset*.py            ← 多模态数据集
├── benchmark_triathlon.py ← 铁人三项结构化基准 (13 任务)
├── diagnose_geometry.py   ← 位置状态几何诊断
└── 综述.md                ← 详细原理与实验历程
```

## 哲学

**减法。** 从标准 Transformer 开始，减去绝对 PE，减去层归一化对位置的依赖，减去复杂的预算调度……最终留下球面 + 扫描 + RBF 核 + 纯 CE——每一个组件都被证明是不可替代的。

**高维中简单就够了。** 尝试过旋转群 SO(n)、凯莱变换、环面相位——最终回到加法 Δ + L2。不是因为复杂的不行，而是维度足够高时，曲率被稀释，简单的线性操作就够用。

## 引用

```bibtex
@misc{snt2025,
  author = {Braun2009},
  title = {SNT v3: Self-Navigating Transformer},
  year = {2025},
  url = {https://github.com/Braun2009/snt-v3}
}
```

## License

MIT
