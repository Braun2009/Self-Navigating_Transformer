"""SNT v3 — Self-Navigating Transformer.

  Role: Core model architecture. The SNT replaces absolute positional encoding
  with a learned navigation system: each token maintains a position vector on
  the unit hypersphere S^{pos_dim-1}, updated step-by-step via scan.

  Key mechanisms:
    1. pos_state ∈ S^{pos_dim-1} — per-step L2-normalized, lives on sphere
    2. pos_bias = -s·(1 - exp(-dist²/τ²)) — RBF kernel for structural attention
    3. delta = MLP(pos, token_emb, ctx) — scan-driven position update
    4. x = token_emb + pos_encodings — dual-stream reunion at attention

  No absolute time PE. No tanh/clip patches. Position geometry IS the structure.
"""

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn

from config import Config


def make_causal_mask(seq_len: int) -> jnp.ndarray:
    return jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=jnp.bool_))


class DecoderBlockWithBias(nn.Module):
    """Decoder block with position-aware attention bias.

    Adds an additive pos_bias to QK scores before softmax.
    This lets the model attend preferentially to tokens at structurally similar positions,
    even when they are far apart in sequence order.
    """

    config: Config

    @nn.compact
    def __call__(self, x, mask=None, pos_bias=None, training=True):
        residual = x
        x = nn.LayerNorm(name="attn_norm")(x)

        d_model = self.config.d_model
        num_heads = self.config.num_heads
        head_dim = d_model // num_heads

        q = nn.Dense(d_model, name="self_attn_q")(x)
        k = nn.Dense(d_model, name="self_attn_k")(x)
        v = nn.Dense(d_model, name="self_attn_v")(x)

        q = q.reshape(q.shape[0], q.shape[1], num_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(k.shape[0], k.shape[1], num_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(v.shape[0], v.shape[1], num_heads, head_dim).transpose(0, 2, 1, 3)

        scale = head_dim ** -0.5
        attn_weights = jnp.einsum("bhqd,bhkd->bhqk", q, k) * scale

        if pos_bias is not None:
            attn_weights = attn_weights + pos_bias

        if mask is not None:
            attn_mask_float = jnp.where(mask, 0.0, -1e9)
            attn_weights = attn_weights + attn_mask_float

        attn_weights = jax.nn.softmax(attn_weights, axis=-1)
        attn_weights = nn.Dropout(self.config.dropout_rate, name="self_attn_dropout")(
            attn_weights, deterministic=not training
        )

        attn_out = jnp.einsum("bhqk,bhkd->bhqd", attn_weights, v)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], d_model)
        attn_out = nn.Dense(d_model, name="self_attn_o")(attn_out)

        x = attn_out + residual

        residual = x
        x = nn.LayerNorm(name="ffn_norm")(x)
        x = nn.Dense(self.config.d_ff, name="ffn_up")(x)
        x = nn.relu(x)
        x = nn.Dropout(self.config.dropout_rate, name="ffn_dropout")(x, deterministic=not training)
        x = nn.Dense(d_model, name="ffn_down")(x)
        x = nn.Dropout(self.config.dropout_rate, name="resid_dropout")(x, deterministic=not training)
        x = x + residual

        return x


class SNT_V3(nn.Module):
    """Transformer where position is self-navigated, context-aware, attention-structuring.

    NO absolute time PE.
    NO tanh/clip patches.
    Positions live on unit hypersphere S^{pos_dim-1} via per-step L2 normalization.
    RBF kernel provides natural saturating distance revenue.
    Variance budget drives metabolic dimension competition.
    """

    config: Config

    @nn.compact
    def __call__(
        self,
        tokens: jnp.ndarray,
        training: bool = True,
        override_positions: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        cfg = self.config
        batch_size, seq_len = tokens.shape
        d_model = cfg.d_model
        pos_dim = cfg.position_dim
        context_dim = cfg.context_dim

        token_emb = nn.Embed(cfg.vocab_size, d_model, name="token_embed")(tokens)

        delta_input_dim = pos_dim + d_model + context_dim
        delta_hidden = pos_dim * 4
        w_delta1 = self.param("pos_delta_w1", nn.initializers.lecun_normal(), (delta_input_dim, delta_hidden))
        b_delta1 = self.param("pos_delta_b1", nn.initializers.zeros, (delta_hidden,))
        w_delta2 = self.param("pos_delta_w2", nn.initializers.lecun_normal(), (delta_hidden, pos_dim))
        b_delta2 = self.param("pos_delta_b2", nn.initializers.zeros, (pos_dim,))

        ctx_input_dim = pos_dim + d_model + context_dim
        w_ctx = self.param("ctx_update_w", nn.initializers.lecun_normal(), (ctx_input_dim, context_dim))
        b_ctx = self.param("ctx_update_b", nn.initializers.zeros, (context_dim,))

        w_proj = self.param("pos_proj_kernel", nn.initializers.lecun_normal(), (pos_dim, d_model))
        b_proj = self.param("pos_proj_bias", nn.initializers.zeros, (d_model,))

        init_pos = self.param("init_pos", nn.initializers.zeros, (pos_dim,))
        init_ctx = self.param("init_ctx", nn.initializers.zeros, (context_dim,))

        # Frozen reference embeddings for evaluation (NOT used in training loss)
        self.param(
            "target_depth_embed",
            nn.initializers.normal(stddev=0.02),
            (cfg.max_depth, pos_dim),
        )

        override = override_positions
        if override is None:
            def scan_fn(carry, x_step):
                pos_state, ctx_vec = carry
                combined = jnp.concatenate([pos_state, x_step, ctx_vec], axis=-1)
                h = jnp.dot(combined, w_delta1) + b_delta1
                h = jax.nn.relu(h)
                delta = jnp.dot(h, w_delta2) + b_delta2
                new_pos = pos_state + delta
                # L2 normalize: lock all positions on the unit hypersphere S^{pos_dim-1}
                new_pos = new_pos / (jnp.linalg.norm(new_pos, axis=-1, keepdims=True) + 1e-8)

                ctx_combined = jnp.concatenate([new_pos, x_step, ctx_vec], axis=-1)
                new_ctx = jnp.tanh(jnp.dot(ctx_combined, w_ctx) + b_ctx)

                return (new_pos, new_ctx), new_pos

            init_pos_batch = jnp.broadcast_to(init_pos[None, :], (batch_size, pos_dim))
            init_ctx_batch = jnp.broadcast_to(init_ctx[None, :], (batch_size, context_dim))
            _, position_states = jax.lax.scan(
                scan_fn, (init_pos_batch, init_ctx_batch),
                token_emb.transpose(1, 0, 2),
            )
            position_states = position_states.transpose(1, 0, 2)
        else:
            position_states = override

        pos_encodings = jnp.dot(position_states, w_proj) + b_proj
        x = token_emb + pos_encodings

        if cfg.pos_attn_strength > 0:
            pos_i = position_states[:, None, :, :]
            pos_j = position_states[:, :, None, :]
            dist2 = ((pos_i - pos_j) ** 2).sum(axis=-1)
            # RBF kernel: natural saturation — dist beyond ~3*tau gives no extra benefit
            pos_bias = -cfg.pos_attn_strength * (1.0 - jnp.exp(-dist2 / (cfg.pos_rbf_tau ** 2)))
            pos_bias = pos_bias[:, None, :, :]
        else:
            pos_bias = jnp.zeros((batch_size, 1, seq_len, seq_len))

        causal = make_causal_mask(seq_len)
        if training:
            pad_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)
            causal = causal & pad_mask[:, None, None, :]

        x = nn.Dropout(cfg.dropout_rate, name="emb_dropout")(x, deterministic=not training)

        for i in range(cfg.num_layers):
            x = DecoderBlockWithBias(cfg, name=f"block_{i}")(
                x, mask=causal, pos_bias=pos_bias, training=training
            )

        x = nn.LayerNorm(name="ln_final")(x)
        token_logits = nn.Dense(cfg.vocab_size, name="token_head")(x)
        refined_deltas = nn.Dense(pos_dim, name="pos_delta_head")(x)

        return token_logits, refined_deltas, position_states

# Backward compatibility alias
SelfNavigatingDecoder2D = SNT_V3
