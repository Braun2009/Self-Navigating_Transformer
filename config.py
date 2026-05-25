"""SNT v3 Configuration — all model and training hyperparameters.

  Role: Single dataclass Config holding every tunable parameter.
  Uses @dataclass(frozen=True) for JIT hashability.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # ── Model architecture ──────────────────────────────────────────────
    d_model: int = 24
    num_layers: int = 3
    num_heads: int = 4
    position_dim: int = 32
    context_dim: int = 8
    d_ff: int = 96
    dropout_rate: float = 0.1
    max_seq_len: int = 128
    vocab_size: int = 7
    max_depth: int = 10

    # ── Position attention ──────────────────────────────────────────────
    pos_attn_strength: float = 8.0
    pos_rbf_tau: float = 1.0

    # ── Training schedule ───────────────────────────────────────────────
    num_epochs: int = 35
    num_train_samples: int = 6000
    num_val_samples: int = 600
    batch_size: int = 32
    learning_rate: float = 1e-3
    warmup_steps: int = 100
    seed: int = 42

    # ── Regularization ──────────────────────────────────────────────────
    energy_tax_weight: float = 0.3
    dim_active_threshold: float = 0.02
    growth_phase_ratio: float = 0.15
    pruning_phase_ratio: float = 0.50

    # ── Misc ────────────────────────────────────────────────────────────
    pe_mode: str = "2d_nav"
    data_mode: str = "context_switch"
    strip_formatting: bool = True
    num_threads: int = 4
    switch_prob: float = 0.3
