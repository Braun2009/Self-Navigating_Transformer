# Self-Navigating Transformer (SNT v3)

**Replacing positional encoding with geometric navigation.**

A standard Transformer is told where it is. SNT decides for itself.

```
pos_{t+1} = normalize(pos_t + MLP(pos_t, token_emb_t, ctx_t))     ← scan
bias_ij  = -s · (1 - exp(-‖pos_i - pos_j‖² / τ²))                ← RBF kernel
x        = token_emb + proj(pos)                                   ← dual-stream
```

---

## Why

Position has always been treated as a physical fact — a label assigned from outside. Sinusoidal PE. Learned PE. RoPE. All of them answer *"where am I in the sequence."*

But a token at sequence position 5 may be at depth 3 of a bracket stack. The model should navigate the latter — the structure — not count the former.

SNT gives every token a position vector on the unit hypersphere. At each step, it moves. Where it moves depends on what it is and what it remembers. The geometry that emerges encodes nested depth, paired anchors, recursive returns — without ever being told to.

---

## Architecture

```
Input tokens → token_emb (what-stream, ventral)
                ↓
         ┌── scan_fn ──────────────────────────┐
         │  pos ← norm(pos + delta(pos,tok,ctx))│  ← where-stream, dorsal
         │  ctx ← tanh(W · [pos, tok, ctx])     │
         └──────────────────────────────────────┘
                ↓
         pos_bias = RBF(pos_states)               ← geometry drives attention
                ↓
         x = token_emb + proj(pos)                ← streams reunite
                ↓
         N × DecoderBlock(pos_bias)
```

- **No absolute PE.** No sinusoids. No learned position table.
- **RBF kernel.** `-s · (1 - exp(-dist² / τ²))` — saturates naturally, no tanh patches.
- **Dual-stream.** Semantics (what) and structure (where) arrive separately at attention.
- **Hypersphere constraint.** Per-step L2 normalization locks positions onto S^{n-1} — bounded volume, guaranteed distance bounds, zero-gap generalization.

---

## Results

### Dyck-3 Language: bracket closure

Train D=1–10, test D=1–101. **Random baseline: 33.3%.**

| Depth | SNT Acc | Notes |
|------:|------:|------|
| 1 | 33.3% | cold start |
| 5 | 50.1% | approaching plateau |
| **10** | **53.9%** | train distribution |
| 30 | 53.6% | |
| 50 | 51.1% | |
| 100 | 51.6% | |
| 101 | 51.3% | ±0.5% across D=96–101 |

Depth-trained at D≤10. At D=100, accuracy unchanged. **Structure is depth-invariant.**

### Triathlon Benchmark — 13 Structural Tasks

Each task tests a distinct structural reasoning capability. Same model architecture, trained per-task, 10 epochs each.

| Task | Accuracy | Category |
|------|:------:|------|
| **T7-RecursiveBack** | **93.6%** | II — Topology |
| **T10-SL-Ultimate** | **77.6%** | III — Breaking |
| T6-TwinAnchor | 69.4% | II — Topology |
| T3-DepthJump | 45.1% | I — Structural |
| T2-CrossThread | 43.0% | I — Structural |
| A1-Dyck3 | 42.5% | Authority |

[Results & training curves →](publication/results/screenshots/)

---

## Quick Start

```bash
pip install -r requirements.txt
python dyck_train.py          # Dyck-3 train + depth sweep
python diagnose_geometry.py   # PCA / clustering diagnostic
```

```python
from SNT_V3 import SNT_V3
from config import Config

config = Config(d_model=24, num_layers=3, position_dim=128, vocab_size=7)
model = SNT_V3(config)
```

---

## Structure

```
├── SNT_V3.py           ← Core model (hypersphere scan + RBF bias)
├── dyck_train.py       ← Dyck-k training entry point
├── config.py           ← Global hyperparameters
├── model.py            ← 1D/2D standard Transformer baselines
├── baseline/           ← Learned-PE baseline
├── benchmark_triathlon.py ← 13-task structured reasoning suite
├── train_triathlon.py  ← Per-task triathlon trainer
├── diagnose_geometry.py   ← Position-state PCA & clustering
├── publication/        ← Results, screenshots, archived logs
└── requirements.txt
```

---

## Philosophy

**Subtraction.**

Start from a standard Transformer. Remove absolute position encoding — does it still work? No. Replace with a scan-driven coordinate — does it recover? Yes. Remove layer normalization's position dependency. Remove the variance budget. Remove the energy tax.

What remains is the limit of the idea: *a sphere, a scan function, an RBF kernel, pure CE loss.* Every piece was tested by removal. Every piece that stayed was proven irreplaceable.

**Complexity collapses in high dimensions.**

We tried SO(n) rotations. Cayley transforms. Toroidal phase accumulation. Each failed for a different, mathematically precise reason — the pole-equator paradox, periodic aliasing, Taylor truncation error. Each failure taught us something about what structure requires.

In the end, the correct answer was: **pos += delta, then normalize.** Linear accumulation on a sphere. At 128 dimensions, curvature is diluted to irrelevance. Simple becomes sufficient. Not because we settled — because the geometry itself made complexity unnecessary.

**Structures are not patterns to be memorized. They are spaces to be moved through.**

An RNN memorizes the stack in its hidden state. A Transformer pages through history with attention. SNT walks. Push is a step forward. Pop is a step back. Depth is not a number stored somewhere — it is the arc length of a trajectory on a 127-dimensional sphere.

---

## Citation

```bibtex
@misc{snt2025,
  author = {Braun2009},
  title = {Self-Navigating Transformer: Geometry as Position, Navigation as Attention},
  year = {2025},
  url = {https://github.com/Braun2009/Self-Navigating_Transformer}
}
```

## License

MIT
