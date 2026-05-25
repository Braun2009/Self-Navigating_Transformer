"""Standard Positional Encoding modules — baseline reference implementations.

  Role: Provides sinusoidal PE and multi-axis learnable PE for the 1D/2D
  standard Transformer baselines. NOT used by SNT v3 (which has its own
  scan-driven navigation system).

  Modules:
    SinusoidalPositionalEncoding  — standard sin/cos PE
    MultiAxisPositionalEncoding2D — 2D learnable PE (depth + thread axes)
"""

from typing import Dict, Optional, Sequence

import jax
import jax.numpy as jnp
import flax.linen as nn


def sinusoidal_pe(max_len: int, d_model: int, min_timescale: float = 1.0) -> jnp.ndarray:
    """Standard sinusoidal positional encoding.

    Returns (max_len, d_model).
    """
    positions = jnp.arange(max_len, dtype=jnp.float32)[:, None]
    dims = jnp.arange(d_model // 2, dtype=jnp.float32)
    max_timescale = float(max_len)
    timescales = min_timescale * (max_timescale / min_timescale) ** (2 * dims / d_model)
    angles = positions / timescales[None, :]
    pe = jnp.zeros((max_len, d_model), dtype=jnp.float32)
    pe = pe.at[:, 0::2].set(jnp.sin(angles))
    pe = pe.at[:, 1::2].set(jnp.cos(angles))
    return pe


class MultiAxisPositionalEncoding(nn.Module):
    """N-dimensional positional encoding with per-axis learnable embedding tables.

    Each axis has its own embedding table. Embeddings from all axes are
    concatenated and projected to d_model.
    """

    d_model: int
    pe_dim_per_axis: Dict[str, int]
    max_len_per_axis: Dict[str, int]

    @nn.compact
    def __call__(self, coords: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        """
        Args:
            coords: dict of axis_name -> (batch, seq_len) integer coordinate arrays.
        Returns:
            PE of shape (batch, seq_len, d_model).
        """
        batch_size, seq_len = next(iter(coords.values())).shape
        total_pe_dim = sum(self.pe_dim_per_axis.values())
        pe = jnp.zeros((batch_size, seq_len, total_pe_dim), dtype=jnp.float32)
        offset = 0
        for axis, dim in self.pe_dim_per_axis.items():
            max_len = self.max_len_per_axis[axis]
            embed_table = self.param(
                f"embed_{axis}",
                nn.initializers.normal(stddev=0.02),
                (max_len, dim),
            )
            axis_coords = coords[axis]
            axis_pe = embed_table[axis_coords]
            pe = pe.at[:, :, offset : offset + dim].add(axis_pe)
            offset += dim

        if total_pe_dim != self.d_model:
            pe = nn.Dense(self.d_model, name="pe_proj")(pe)
        return pe


def make_pe_module(config, pe_mode: str) -> nn.Module:
    """Factory: create the appropriate PE module for the given mode."""
    if pe_mode == "1d":
        return SinusoidalPE1D(d_model=config.d_model, max_len=config.max_seq_len)
    elif pe_mode == "2d":
        return MultiAxisPositionalEncoding(
            d_model=config.d_model,
            pe_dim_per_axis={"t": config.d_model // 2, "d": config.d_model // 2},
            max_len_per_axis={"t": config.max_seq_len, "d": config.max_depth},
        )
    else:
        raise ValueError(f"Unknown pe_mode: {pe_mode}")


class SinusoidalPE1D(nn.Module):
    """Wrapper that stores pre-computed 1D sinusoidal PE as a non-trainable variable."""

    d_model: int
    max_len: int

    def setup(self):
        self.pe_table = self.variable(
            "constants", "pe", lambda: sinusoidal_pe(self.max_len, self.d_model)
        )

    def __call__(self, seq_len: int) -> jnp.ndarray:
        """Returns (seq_len, d_model)."""
        return self.pe_table.value[:seq_len]
