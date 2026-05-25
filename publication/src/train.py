"""Training script for 1D vs 2D vs 2D Self-Navigating PE comparison."""

import os
import pickle
from functools import partial
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state
from tqdm import tqdm

from config import Config
from dataset import create_synthetic_dataset, make_dataloader
from dataset_cs import create_context_switch_dataset, make_cs_dataloader
from model import TransformerDecoder1D, TransformerDecoder2D
from SNT_V3 import SNT_V3 as SelfNavigatingDecoder2D


class TrainState(train_state.TrainState):
    rng: jax.Array


def _make_lr_schedule(config: Config):
    total_steps = config.num_epochs * (config.num_train_samples // config.batch_size)
    warmup = min(config.warmup_steps, max(1, total_steps // 4))
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.learning_rate,
        warmup_steps=warmup,
        decay_steps=max(1, total_steps - warmup),
        end_value=config.learning_rate * 0.1,
    )


def create_train_state(config: Config, rng: jax.Array) -> TrainState:
    if config.pe_mode == "1d":
        model = TransformerDecoder1D(config)
        dummy_tokens = jnp.ones((1, config.max_seq_len), dtype=jnp.int32)
        variables = model.init(
            rng, dummy_tokens, mask=jnp.ones((1, config.max_seq_len)), training=False
        )
    elif config.pe_mode == "2d":
        model = TransformerDecoder2D(config)
        dummy_tokens = jnp.ones((1, config.max_seq_len), dtype=jnp.int32)
        dummy_depths = jnp.zeros((1, config.max_seq_len), dtype=jnp.int32)
        variables = model.init(
            rng, dummy_tokens, dummy_depths,
            mask=jnp.ones((1, config.max_seq_len)), training=False,
        )
    elif config.pe_mode == "2d_nav":
        model = SelfNavigatingDecoder2D(config)
        dummy_tokens = jnp.ones((1, config.max_seq_len), dtype=jnp.int32)
        variables = model.init(rng, dummy_tokens, training=False)
    else:
        raise ValueError(f"Unknown pe_mode: {config.pe_mode}")

    tx = optax.adamw(learning_rate=_make_lr_schedule(config), weight_decay=0.01)
    return TrainState.create(
        apply_fn=model.apply,
        params=variables["params"],
        tx=tx,
        rng=rng,
    )


# ── 1D train/eval ──

@partial(jax.jit, static_argnames=("config",))
def train_step_1d(state, batch, config):
    tokens, depths, mask = batch
    rng, dropout_rng = jax.random.split(state.rng)

    def loss_fn(params):
        logits = state.apply_fn(
            {"params": params}, tokens[:, :-1], mask=mask[:, :-1],
            training=True, rngs={"dropout": dropout_rng},
        )
        targets = tokens[:, 1:]
        loss_mask = mask[:, 1:]
        token_loss = (optax.softmax_cross_entropy_with_integer_labels(logits, targets) * loss_mask).sum() / loss_mask.sum()
        return token_loss, {"token_loss": token_loss}

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, metrics), grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads).replace(rng=rng)
    metrics["total_loss"] = loss
    return state, metrics


@partial(jax.jit, static_argnames=("config",))
def eval_step_1d(state, batch, config):
    tokens, depths, mask = batch
    logits = state.apply_fn({"params": state.params}, tokens[:, :-1], mask=mask[:, :-1], training=False)
    targets = tokens[:, 1:]
    loss_mask = mask[:, 1:]
    token_loss = (optax.softmax_cross_entropy_with_integer_labels(logits, targets) * loss_mask).sum() / loss_mask.sum()
    preds = jnp.argmax(logits, axis=-1)
    accuracy = ((preds == targets) * loss_mask).sum() / loss_mask.sum()
    return {"token_loss": token_loss, "accuracy": accuracy, "perplexity": jnp.exp(token_loss)}


# ── 2D (teacher-forcing) train/eval ──

@partial(jax.jit, static_argnames=("config",))
def train_step_2d(state, batch, config):
    tokens, depths, mask = batch
    rng, dropout_rng = jax.random.split(state.rng)

    def loss_fn(params):
        token_logits, depth_logits = state.apply_fn(
            {"params": params}, tokens[:, :-1], depths[:, :-1], mask=mask[:, :-1],
            training=True, rngs={"dropout": dropout_rng},
        )
        token_targets = tokens[:, 1:]
        depth_targets = depths[:, 1:]
        loss_mask = mask[:, 1:]
        token_loss = (optax.softmax_cross_entropy_with_integer_labels(token_logits, token_targets) * loss_mask).sum() / loss_mask.sum()
        depth_loss = (optax.softmax_cross_entropy_with_integer_labels(depth_logits, depth_targets) * loss_mask).sum() / loss_mask.sum()
        total_loss = token_loss + config.depth_loss_weight * depth_loss
        return total_loss, {"token_loss": token_loss, "depth_loss": depth_loss}

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, metrics), grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads).replace(rng=rng)
    metrics["total_loss"] = loss
    return state, metrics


@partial(jax.jit, static_argnames=("config",))
def eval_step_2d(state, batch, config):
    tokens, depths, mask = batch
    token_logits, depth_logits = state.apply_fn(
        {"params": state.params}, tokens[:, :-1], depths[:, :-1], mask=mask[:, :-1], training=False,
    )
    token_targets = tokens[:, 1:]
    depth_targets = depths[:, 1:]
    loss_mask = mask[:, 1:]
    token_loss = (optax.softmax_cross_entropy_with_integer_labels(token_logits, token_targets) * loss_mask).sum() / loss_mask.sum()
    depth_loss = (optax.softmax_cross_entropy_with_integer_labels(depth_logits, depth_targets) * loss_mask).sum() / loss_mask.sum()
    token_preds = jnp.argmax(token_logits, axis=-1)
    depth_preds = jnp.argmax(depth_logits, axis=-1)
    token_acc = ((token_preds == token_targets) * loss_mask).sum() / loss_mask.sum()
    depth_acc = ((depth_preds == depth_targets) * loss_mask).sum() / loss_mask.sum()
    return {
        "token_loss": token_loss, "depth_loss": depth_loss,
        "token_accuracy": token_acc, "depth_accuracy": depth_acc,
        "perplexity": jnp.exp(token_loss),
    }


# ── 2D self-navigating train/eval (FIX 2: emergent dimensions, no pos_state MSE) ──

@partial(jax.jit, static_argnames=("config",))
def train_step_2d_nav(state, batch, config):
    tokens, depths, mask = batch
    rng, dropout_rng = jax.random.split(state.rng)

    def loss_fn(params):
        token_logits, refined_deltas, position_states = state.apply_fn(
            {"params": params}, tokens, training=True, rngs={"dropout": dropout_rng},
        )
        loss_mask = mask[:, 1:]
        token_targets = tokens[:, 1:]
        token_loss = (optax.softmax_cross_entropy_with_integer_labels(
            token_logits[:, :-1], token_targets
        ) * loss_mask).sum() / loss_mask.sum()
        return token_loss, {"token_loss": token_loss}

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, metrics), grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads).replace(rng=rng)
    metrics["total_loss"] = loss
    return state, metrics


@partial(jax.jit, static_argnames=("config",))
def eval_step_2d_nav(state, batch, config):
    tokens, depths, mask = batch
    token_logits, refined_deltas, position_states = state.apply_fn(
        {"params": state.params}, tokens, training=False,
    )
    loss_mask = mask[:, 1:]

    token_targets = tokens[:, 1:]
    token_loss = (optax.softmax_cross_entropy_with_integer_labels(
        token_logits[:, :-1], token_targets
    ) * loss_mask).sum() / loss_mask.sum()

    token_preds = jnp.argmax(token_logits[:, :-1], axis=-1)
    token_acc = ((token_preds == token_targets) * loss_mask).sum() / loss_mask.sum()

    # Depth-accuracy from position states: nearest-neighbor to target embeddings
    target_embed = state.params["target_depth_embed"]
    gold_targets = target_embed[jnp.clip(depths, 0, config.max_depth - 1)]
    pos_state_loss = ((position_states - gold_targets) ** 2).mean()

    return {
        "token_loss": token_loss,
        "token_accuracy": token_acc,
        "pos_state_loss": pos_state_loss,
        "perplexity": jnp.exp(token_loss),
    }


# ── Eval dispatcher ──

_EVAL_FN = {"1d": eval_step_1d, "2d": eval_step_2d, "2d_nav": eval_step_2d_nav}
_TRAIN_FN = {"1d": train_step_1d, "2d": train_step_2d, "2d_nav": train_step_2d_nav}


# ── Context-Switch (CS) train/eval ──

@partial(jax.jit, static_argnames=("config",))
def train_step_2d_nav_cs(state, batch, config):
    tokens, depths, ctx_ids, mask = batch
    rng, dropout_rng = jax.random.split(state.rng)

    def loss_fn(params):
        token_logits, refined_deltas, position_states = state.apply_fn(
            {"params": params}, tokens, training=True, rngs={"dropout": dropout_rng},
        )
        loss_mask = mask[:, 1:]
        token_targets = tokens[:, 1:]
        token_loss = (optax.softmax_cross_entropy_with_integer_labels(
            token_logits[:, :-1], token_targets
        ) * loss_mask).sum() / loss_mask.sum()
        return token_loss, {"token_loss": token_loss}

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, metrics), grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads).replace(rng=rng)
    metrics["total_loss"] = loss
    return state, metrics


@partial(jax.jit, static_argnames=("config",))
def eval_step_2d_nav_cs(state, batch, config):
    tokens, depths, ctx_ids, mask = batch
    token_logits, refined_deltas, position_states = state.apply_fn(
        {"params": state.params}, tokens, training=False,
    )
    loss_mask = mask[:, 1:]

    token_targets = tokens[:, 1:]
    token_loss = (optax.softmax_cross_entropy_with_integer_labels(
        token_logits[:, :-1], token_targets
    ) * loss_mask).sum() / loss_mask.sum()

    token_preds = jnp.argmax(token_logits[:, :-1], axis=-1)
    token_acc = ((token_preds == token_targets) * loss_mask).sum() / loss_mask.sum()

    return {
        "token_loss": token_loss,
        "token_accuracy": token_acc,
        "position_states": position_states,
        "perplexity": jnp.exp(token_loss),
    }


def run_eval_cs(state, val_tokens, val_depths, val_ctx, val_mask, config, rng):
    total_metrics = {}
    n_batches = 0
    dataloader = make_cs_dataloader(val_tokens, val_depths, val_ctx, val_mask,
                                     config.batch_size, rng, shuffle=False)
    for batch in dataloader:
        metrics = eval_step_2d_nav_cs(state, batch, config)
        for k, v in metrics.items():
            if k == "position_states":
                total_metrics[k] = np.array(v)
            else:
                total_metrics[k] = total_metrics.get(k, 0.0) + float(v)
        n_batches += 1
    return {k: v / n_batches if k != "position_states" else v for k, v in total_metrics.items()}


def run_eval(state, val_tokens, val_depths, val_mask, config, rng):
    step_fn = _EVAL_FN[config.pe_mode]
    total_metrics = {}
    n_batches = 0
    dataloader = make_dataloader(val_tokens, val_depths, val_mask, config.batch_size, rng, shuffle=False)
    for batch in dataloader:
        metrics = step_fn(state, batch, config)
        for k, v in metrics.items():
            total_metrics[k] = total_metrics.get(k, 0.0) + float(v)
        n_batches += 1
    return {k: v / n_batches for k, v in total_metrics.items()}


# ── Main ──

def train(config: Config):
    os.makedirs(config.checkpoints_dir, exist_ok=True)
    os.makedirs(config.logs_dir, exist_ok=True)

    rng = jax.random.PRNGKey(config.seed)
    rng, init_rng = jax.random.split(rng)

    is_cs = (config.data_mode == "context_switch")

    print(f"Mode: {config.pe_mode.upper()} | Data: {config.data_mode}")
    print("Creating dataset...")
    if is_cs:
        train_tokens, train_depths, train_ctx, train_mask = create_context_switch_dataset(config, "train")
        val_tokens, val_depths, val_ctx, val_mask = create_context_switch_dataset(config, "val")
        print(f"  Train: {train_tokens.shape[0]} samples x {config.num_threads} threads, max_len={config.max_seq_len}")
        print(f"  Val:   {val_tokens.shape[0]} samples")
    else:
        train_tokens, train_depths, train_mask = create_synthetic_dataset(config, "train")
        val_tokens, val_depths, val_mask = create_synthetic_dataset(config, "val")
        print(f"  Train: {train_tokens.shape[0]} samples, max_len={config.max_seq_len}")
        print(f"  Val:   {val_tokens.shape[0]} samples")
    vocab_used = len(np.unique(train_tokens))
    print(f"  Vocabulary used: {vocab_used} tokens")

    print(f"Initializing model ({config.pe_mode.upper()})...")
    state = create_train_state(config, init_rng)
    n_params = sum(p.size for p in jax.tree.leaves(state.params))
    print(f"  Parameters: {n_params:,}")

    steps_per_epoch = config.num_train_samples // config.batch_size
    if is_cs:
        train_fn = train_step_2d_nav_cs
    else:
        train_fn = _TRAIN_FN[config.pe_mode]

    print(f"\nTraining for {config.num_epochs} epochs ({config.num_epochs * steps_per_epoch} steps)...")
    best_val_loss = float("inf")
    history = {"train": [], "val": []}

    for epoch in range(config.num_epochs):
        rng, epoch_rng = jax.random.split(rng)
        if is_cs:
            dataloader = make_cs_dataloader(
                train_tokens, train_depths, train_ctx, train_mask,
                config.batch_size, epoch_rng, shuffle=True,
            )
        else:
            dataloader = make_dataloader(
                train_tokens, train_depths, train_mask,
                config.batch_size, epoch_rng, shuffle=True,
            )
        epoch_metrics = {}
        n_batches = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.num_epochs}", total=steps_per_epoch, leave=False)
        for batch in pbar:
            state, metrics = train_fn(state, batch, config)
            for k, v in metrics.items():
                epoch_metrics[k] = epoch_metrics.get(k, 0.0) + float(v)
            n_batches += 1
            if n_batches % 50 == 0:
                pbar.set_postfix({k: f"{v/n_batches:.4f}" for k, v in epoch_metrics.items()})

        train_avg = {k: v / n_batches for k, v in epoch_metrics.items()}
        rng, val_rng = jax.random.split(rng)
        if is_cs:
            val_avg = run_eval_cs(state, val_tokens, val_depths, val_ctx, val_mask, config, val_rng)
            pos_states = val_avg.pop("position_states", None)
            # Thread clustering score: how well does pos_state separate threads?
            if pos_states is not None and pos_states.size > 0:
                p = pos_states.reshape(-1, pos_states.shape[-1])
                v = val_ctx[:pos_states.shape[0], :pos_states.shape[1]].reshape(-1)
                valid = (v >= 0) & (v < 10)
                p, v = p[valid], v[valid]
                if len(p) > 100 and len(np.unique(v)) > 1:
                    max_n = min(len(p), 3000)
                    idx = np.random.choice(len(p), max_n, replace=False)
                    p_sub, v_sub = p[idx], v[idx]
                    # Intra/inter class distance ratio (higher = better separation)
                    # Use simple numpy implementation (avoids scipy dependency)
                    diff = p_sub[:, None, :] - p_sub[None, :, :]
                    all_dists = np.sqrt((diff ** 2).sum(axis=-1))
                    intra = np.mean([np.mean(all_dists[v_sub == c][:, v_sub == c])
                                     for c in np.unique(v_sub)])
                    num_classes = len(np.unique(v_sub))
                    inter = np.mean([np.mean(all_dists[v_sub == c1][:, v_sub == c2])
                                     for c1 in np.unique(v_sub)
                                     for c2 in np.unique(v_sub) if c1 != c2]) if num_classes > 1 else intra
                    val_avg["thread_cluster_score"] = float(inter / (intra + 1e-8))
        else:
            val_avg = run_eval(state, val_tokens, val_depths, val_mask, config, val_rng)
        history["train"].append(train_avg)
        history["val"].append(val_avg)

        val_loss = val_avg.get("token_loss", val_avg.get("total_loss", 0))
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        status = " *" if is_best else ""
        line = f"Epoch {epoch+1:3d}/{config.num_epochs} | train_loss: {train_avg['total_loss']:.4f} | val_loss: {val_loss:.4f}"
        if is_cs:
            line += f" | cluster: {val_avg.get('thread_cluster_score', -1):.3f}"
        elif config.pe_mode == "2d_nav":
            line += f" | tok_acc: {val_avg.get('token_accuracy', 0):.4f}"
        line += f" | ppl: {val_avg.get('perplexity', 0):.2f}{status}"
        print(line)

        if is_best:
            ckpt_path = os.path.join(config.checkpoints_dir, f"best_{config.pe_mode}.pkl")
            with open(ckpt_path, "wb") as f:
                pickle.dump({"params": state.params, "config": config}, f)

    final_ckpt = os.path.join(config.checkpoints_dir, f"final_{config.pe_mode}.pkl")
    with open(final_ckpt, "wb") as f:
        pickle.dump({"params": state.params, "config": config}, f)

    history_path = os.path.join(config.logs_dir, f"history_{config.pe_mode}.pkl")
    with open(history_path, "wb") as f:
        pickle.dump(history, f)

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to {config.checkpoints_dir}/")
    print(f"History saved to {history_path}")
    return state, history


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="2d_nav", choices=["1d", "2d", "2d_nav"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--depth_weight", type=float, default=0.5)
    parser.add_argument("--train_samples", type=int, default=10000)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--position_dim", type=int, default=16)
    parser.add_argument("--context_dim", type=int, default=32)
    parser.add_argument("--pos_attn_strength", type=float, default=0.5)
    parser.add_argument("--strip_formatting", type=int, default=1, choices=[0, 1])
    parser.add_argument("--data_mode", type=str, default="normal")
    parser.add_argument("--num_threads", type=int, default=4)
    parser.add_argument("--switch_prob", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = Config(
        pe_mode=args.mode,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        learning_rate=args.lr,
        depth_loss_weight=args.depth_weight,
        num_train_samples=args.train_samples,
        max_seq_len=args.max_seq_len,
        position_dim=args.position_dim,
        context_dim=args.context_dim,
        pos_attn_strength=args.pos_attn_strength,
        strip_formatting=bool(args.strip_formatting),
        data_mode=args.data_mode,
        num_threads=args.num_threads,
        switch_prob=args.switch_prob,
        seed=args.seed,
    )
    train(config)
