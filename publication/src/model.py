"""Baseline Transformer models — 1D standard & 2D contextual PE variants.

  Role: Reference implementations for comparison against SNT v3.
    - StandardTransformer      — vanilla GPT-style decoder, sinusoidal PE
    - Context2DTransformer     — 2D positional encoding (depth × thread)
    - SelfNavigatingDecoder2D  — shim to SNT v3 (experimental)

  These are used by train.py for ablation studies: 1D vs 2D vs SNT.
"""

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn

from config import Config
from positional_encoding import sinusoidal_pe, MultiAxisPositionalEncoding


class DecoderBlock(nn.Module):
    config: Config

    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: Optional[jnp.ndarray] = None, training: bool = True):
        residual = x
        x = nn.LayerNorm(name="attn_norm")(x)
        x = nn.SelfAttention(
            num_heads=self.config.num_heads,
            qkv_features=self.config.d_model,
            dropout_rate=self.config.dropout_rate,
            deterministic=not training,
            name="self_attn",
        )(x, mask=mask)
        x = x + residual

        residual = x
        x = nn.LayerNorm(name="ffn_norm")(x)
        x = nn.Dense(self.config.d_ff, name="ffn_up")(x)
        x = nn.relu(x)
        x = nn.Dropout(self.config.dropout_rate, name="ffn_dropout")(x, deterministic=not training)
        x = nn.Dense(self.config.d_model, name="ffn_down")(x)
        x = nn.Dropout(self.config.dropout_rate, name="resid_dropout")(x, deterministic=not training)
        x = x + residual

        return x


def make_causal_mask(seq_len: int) -> jnp.ndarray:
    return jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=jnp.bool_))


def make_padding_mask(mask: jnp.ndarray) -> jnp.ndarray:
    return mask[:, None, None, :].astype(jnp.bool_)


def make_attention_mask(seq_len: int, pad_mask: Optional[jnp.ndarray] = None) -> jnp.ndarray:
    causal = make_causal_mask(seq_len)
    if pad_mask is not None:
        pad = make_padding_mask(pad_mask)
        return causal & pad
    return causal


class TransformerDecoder1D(nn.Module):
    """Standard 1D Positional Encoding Transformer Decoder."""

    config: Config

    @nn.compact
    def __call__(
        self,
        tokens: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        training: bool = True,
    ) -> jnp.ndarray:
        cfg = self.config
        batch_size, seq_len = tokens.shape

        x = nn.Embed(cfg.vocab_size, cfg.d_model, name="token_embed")(tokens)

        pe = jnp.asarray(sinusoidal_pe(cfg.max_seq_len, cfg.d_model), dtype=x.dtype)
        x = x + pe[None, :seq_len, :]

        x = nn.Dropout(cfg.dropout_rate, name="emb_dropout")(x, deterministic=not training)

        attn_mask = make_attention_mask(seq_len, mask)

        for i in range(cfg.num_layers):
            x = DecoderBlock(cfg, name=f"block_{i}")(x, mask=attn_mask, training=training)

        x = nn.LayerNorm(name="ln_final")(x)
        logits = nn.Dense(cfg.vocab_size, name="token_head")(x)
        return logits


class TransformerDecoder2D(nn.Module):
    """2D Positional Encoding Transformer Decoder with depth prediction."""

    config: Config

    @nn.compact
    def __call__(
        self,
        tokens: jnp.ndarray,
        depths: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        training: bool = True,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        cfg = self.config
        batch_size, seq_len = tokens.shape

        x = nn.Embed(cfg.vocab_size, cfg.d_model, name="token_embed")(tokens)

        d_time = cfg.d_model // 2
        d_depth = cfg.d_model - d_time
        pe_2d = MultiAxisPositionalEncoding(
            d_model=cfg.d_model,
            pe_dim_per_axis={"t": d_time, "d": d_depth},
            max_len_per_axis={"t": cfg.max_seq_len, "d": cfg.max_depth},
            name="pe_2d",
        )
        t_coords = jnp.broadcast_to(jnp.arange(seq_len)[None, :], (batch_size, seq_len))
        d_coords = jnp.clip(depths, 0, cfg.max_depth - 1)
        pe = pe_2d({"t": t_coords, "d": d_coords})
        x = x + pe

        x = nn.Dropout(cfg.dropout_rate, name="emb_dropout")(x, deterministic=not training)

        attn_mask = make_attention_mask(seq_len, mask)

        for i in range(cfg.num_layers):
            x = DecoderBlock(cfg, name=f"block_{i}")(x, mask=attn_mask, training=training)

        x = nn.LayerNorm(name="ln_final")(x)
        token_logits = nn.Dense(cfg.vocab_size, name="token_head")(x)
        depth_logits = nn.Dense(cfg.max_depth, name="depth_head")(x)
        return token_logits, depth_logits
