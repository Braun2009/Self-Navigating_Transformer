"""Standard Transformer Decoder — baseline for SNT v3 comparison.

  Role: Vanilla causal Transformer with learned positional embeddings.
  Same architecture as GPT-style decoder. No navigative position system.
  Used for ablation: comparing standard PE against SNT's scan-based geometry.
"""
import jax, jax.numpy as jnp, numpy as np
import flax.linen as nn


class CausalSelfAttention(nn.Module):
    cfg: object

    @nn.compact
    def __call__(self, x, training=False):
        cfg = self.cfg
        B, T, D = x.shape
        q = nn.Dense(cfg.d_model, use_bias=False)(x)
        k = nn.Dense(cfg.d_model, use_bias=False)(x)
        v = nn.Dense(cfg.d_model, use_bias=False)(x)

        head_dim = cfg.d_model // cfg.num_heads
        q = q.reshape(B, T, cfg.num_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, cfg.num_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, cfg.num_heads, head_dim).transpose(0, 2, 1, 3)

        scale = head_dim ** -0.5
        attn = jnp.einsum("bhtd,bhsd->bhts", q, k) * scale

        causal_mask = jnp.triu(jnp.ones((T, T)), k=1).astype(jnp.bool_)
        attn = jnp.where(causal_mask[None, None, :, :], -1e10, attn)
        attn = jax.nn.softmax(attn, axis=-1)
        if training:
            attn = nn.Dropout(0.1, deterministic=False)(attn)

        out = jnp.einsum("bhts,bhsd->bhtd", attn, v)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        out = nn.Dense(cfg.d_model, use_bias=False)(out)
        if training:
            out = nn.Dropout(0.1, deterministic=False)(out)
        return out


class StandardDecoder(nn.Module):
    cfg: object

    @nn.compact
    def __call__(self, tokens, training=False):
        cfg = self.cfg
        B, T = tokens.shape

        tok_emb = nn.Embed(cfg.vocab_size, cfg.d_model, name="token_embed")(tokens)
        pos_idx = jnp.arange(T)[None, :]
        pos_emb = nn.Embed(cfg.max_seq_len, cfg.d_model, name="pos_embed")(pos_idx)
        x = tok_emb + pos_emb

        for i in range(cfg.num_layers):
            shortcut = x
            x = nn.LayerNorm(name=f"ln1_{i}")(x)
            x = CausalSelfAttention(cfg, name=f"attn_{i}")(x, training=training)
            x = shortcut + x

            shortcut2 = x
            x = nn.LayerNorm(name=f"ln2_{i}")(x)
            ff = nn.Dense(cfg.d_model * 4, name=f"ff1_{i}")(x)
            ff = nn.gelu(ff)
            ff = nn.Dense(cfg.d_model, name=f"ff2_{i}")(ff)
            ff = nn.Dropout(rate=0.1, deterministic=not training)(ff)
            x = shortcut2 + ff

        x = nn.LayerNorm(name="ln_final")(x)
        logits = nn.Dense(cfg.vocab_size, name="token_head")(x)
        return logits
