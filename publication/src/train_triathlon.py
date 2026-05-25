"""Triathlon Task Trainer — train & evaluate one task at a time.

Usage:
    python train_triathlon.py T3-DepthJump          # single task
    python train_triathlon.py all                    # all 13 tasks
    python train_triathlon.py all --baseline         # baseline on all tasks
"""
import os, pickle, sys, time, random
import jax, jax.numpy as jnp, numpy as np, optax
from functools import partial
from config import Config
from benchmark_triathlon import (
    TriathlonGenerator, create_task_dataset, compute_accuracy,
    TASK_REGISTRY, DEPTH_GENERALIZATION_TASKS, TOK, VOCAB_SIZE,
)
from SNT_V3 import SNT_V3
from utils import TrainState, make_lr_schedule

BASELINE_MODE = "--baseline" in sys.argv

# ─── Unified config for triathlon training ────────────────────────────────────
def make_config(vocab_sz=VOCAB_SIZE):
    return Config(
        pe_mode="2d_nav", data_mode="context_switch",
        num_epochs=10, num_train_samples=800, num_val_samples=200, batch_size=32,
        d_model=12, num_layers=2, num_heads=2, max_seq_len=128,
        position_dim=32, context_dim=8,
        pos_attn_strength=8.0, pos_rbf_tau=1.0,
        learning_rate=1e-3, strip_formatting=True, seed=42, warmup_steps=20,
        num_threads=4, switch_prob=0.3,
        dim_active_threshold=0.02,
        growth_phase_ratio=0.15, pruning_phase_ratio=0.50,
        energy_tax_weight=0.0,
        vocab_size=vocab_sz,
    )

# ─── Build model ──────────────────────────────────────────────────────────────
def build_model(config, rng):
    if BASELINE_MODE:
        from baseline.model import StandardDecoder
        model = StandardDecoder(config)
        v = model.init(rng, jnp.ones((1, config.max_seq_len), dtype=jnp.int32), training=False)
        tx = optax.adamw(learning_rate=make_lr_schedule(config), weight_decay=0.01)
        return model, v, tx
    else:
        model = SNT_V3(config)
        v = model.init(rng, jnp.ones((1, config.max_seq_len), dtype=jnp.int32), training=False)
        pos_param_names = {"init_pos", "init_ctx", "pos_delta_w1", "pos_delta_b1",
                          "pos_delta_w2", "pos_delta_b2", "ctx_update_w", "ctx_update_b",
                          "pos_proj_kernel", "pos_proj_bias", "pe_logit_scale", "pe_logit_bias"}
        def param_label(path, value):
            name = path[-1] if isinstance(path[-1], str) else ""
            return "position" if (isinstance(name, str) and name in pos_param_names) else "content"
        label_fn = jax.tree_util.tree_map_with_path(param_label, v["params"])
        base_schedule = make_lr_schedule(config)
        pos_schedule = lambda step: base_schedule(step) * 3.0
        tx = optax.multi_transform({
            "position": optax.adamw(learning_rate=pos_schedule, weight_decay=0.0),
            "content":  optax.adamw(learning_rate=base_schedule, weight_decay=0.01),
        }, label_fn)
        return model, v, tx

# ─── Train one task ───────────────────────────────────────────────────────────
def train_one_task(task_name, fn_name, kwargs, rng_key=42):
    prefix = "baseline" if BASELINE_MODE else "snt"
    ckpt_dir = f"checkpoints_triathlon/{prefix}"
    log_dir = f"logs_triathlon/{prefix}"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    config = make_config(VOCAB_SIZE)
    save_path = f"{ckpt_dir}/{task_name}.pkl"
    log_path = f"{log_dir}/{task_name}.txt"

    with open(log_path, "w", encoding="utf-8") as lf:
        def log(msg):
            print(msg, flush=True)
            lf.write(msg + "\n"); lf.flush()

        label = "BASELINE" if BASELINE_MODE else "SNT v3"
        log(f"{'='*60}")
        log(f"  {label} :: {task_name}")
        log(f"{'='*60}")

        rng = jax.random.PRNGKey(rng_key)
        gen = TriathlonGenerator(seed=rng_key)

        log("[1] Generating training data...")
        tt, tq, tm, _ = create_task_dataset(gen, getattr(gen, fn_name),
                                             config.num_train_samples, **kwargs)
        vt, vq, vm, _ = create_task_dataset(gen, getattr(gen, fn_name),
                                             config.num_val_samples, **kwargs)
        log(f"  train: {tt.shape}  val: {vt.shape}  queries: {int(tq.sum())}")

        log("[2] Building model...")
        model, v, tx = build_model(config, rng)
        n_params = sum(p.size for p in jax.tree.leaves(v["params"]))
        state = TrainState.create(apply_fn=model.apply, params=v["params"], tx=tx, rng=rng)
        log(f"  {n_params:,} params  d_model={config.d_model}  L={config.num_layers}")

        @partial(jax.jit, static_argnames=("config",))
        def train_step(state, batch, config):
            t, q, m = batch
            rng2, dr = jax.random.split(state.rng)
            if BASELINE_MODE:
                def loss_fn(params):
                    tl = state.apply_fn({"params": params}, t, training=True, rngs={"dropout": dr})
                    lm = m[:, 1:]
                    tok_loss = (optax.softmax_cross_entropy_with_integer_labels(
                        tl[:, :-1], t[:, 1:]) * lm).sum() / lm.sum()
                    return tok_loss
                (loss,), grads = jax.value_and_grad(loss_fn, has_aux=False)(state.params)
            else:
                def loss_fn(params):
                    tl, _, ps = state.apply_fn({"params": params}, t, training=True, rngs={"dropout": dr})
                    lm = m[:, 1:]
                    tok_loss = (optax.softmax_cross_entropy_with_integer_labels(
                        tl[:, :-1], t[:, 1:]) * lm).sum() / lm.sum()
                    return tok_loss, {"total_var": jnp.sum(jnp.var(ps, axis=(0, 1)))}
                (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
            state = state.apply_gradients(grads=grads).replace(rng=rng2)
            return state, loss

        log("[3] JIT compiling...")
        rng, erng = jax.random.split(rng)
        loader = list(make_triathlon_loader(gen, fn_name, config.num_train_samples,
                                             config.batch_size, erng, rng_key, **kwargs))
        batch0 = loader[0]
        state, _ = train_step(state, batch0, config)
        jax.block_until_ready(state.params)
        log("  JIT complete.\n")

        log(f"[4] Training: {config.num_epochs} epochs")
        log(f"{'Ep':>3} {'Loss':>8} {'PPL':>6} {'Acc%':>6} {'Time':>5}")
        log("-" * 35)

        best_acc = 0
        for ep in range(config.num_epochs):
            t_ep = time.time()
            rng, erng = jax.random.split(rng)
            loader = make_triathlon_loader(gen, fn_name, config.num_train_samples,
                                           config.batch_size, erng, rng_key + ep, **kwargs)
            tloss, nb = 0, 0
            for batch in loader:
                state, loss = train_step(state, batch, config)
                tloss += float(loss)
                nb += 1

            vloss, vacc, vn = 0, 0, 0
            for start in range(0, vt.shape[0], config.batch_size):
                end = min(start + config.batch_size, vt.shape[0])
                t = jnp.array(vt[start:end])
                if BASELINE_MODE:
                    tl = state.apply_fn({"params": state.params}, t, training=False)
                else:
                    tl, _, _ = state.apply_fn({"params": state.params}, t, training=False)
                mb = vm[start:end, :t.shape[1]]
                m_sum = mb[:, 1:].sum()
                if m_sum > 0:
                    vloss += float((optax.softmax_cross_entropy_with_integer_labels(
                        tl[:, :-1], t[:, 1:]) * mb[:, 1:]).sum() / m_sum)
                vacc += compute_accuracy(np.array(tl[:, :t.shape[1]]), np.array(t),
                                         vq[start:end, :t.shape[1]], mb) * (end - start)
                vn += (end - start)
            vl = vloss / max(1, vn); acc = vacc / max(1, vn) * 100

            if acc > best_acc:
                best_acc = acc
                pickle.dump({"params": state.params, "config": config}, open(save_path, "wb"))

            elapsed = time.time() - t_ep
            log(f"{ep+1:3d} {vl:8.4f} {np.exp(vl):6.1f} {acc:6.1f} {elapsed:4.0f}s{' *' if acc >= best_acc else ''}")

        # ── EVALUATION ──
        log(f"\n{'='*60}")
        log(f"  EVALUATION — {task_name}")

        # Reload best
        if os.path.exists(save_path):
            ckpt = pickle.load(open(save_path, "rb"))
            state = TrainState.create(apply_fn=model.apply, params=ckpt["params"], tx=tx, rng=rng)

        def eval_set(tokens_arr, query_arr, mask_arr, desc):
            dloss, dcorrect, dtotal = 0, 0, 0
            for start in range(0, tokens_arr.shape[0], config.batch_size):
                end = min(start + config.batch_size, tokens_arr.shape[0])
                t = jnp.array(tokens_arr[start:end])
                L = t.shape[1]
                if BASELINE_MODE:
                    tl = state.apply_fn({"params": state.params}, t, training=False)
                else:
                    tl, _, _ = state.apply_fn({"params": state.params}, t, training=False)
                mb = mask_arr[start:end, :L]
                m_sum = mb[:, 1:].sum()
                if m_sum > 0:
                    dloss += float((optax.softmax_cross_entropy_with_integer_labels(
                        tl[:, :L-1], t[:, 1:L]) * mb[:, 1:]).sum() / m_sum)
                dcorrect += compute_accuracy(np.array(tl[:, :L]), np.array(t),
                                              query_arr[start:end, :L], mb) * (end - start)
                dtotal += (end - start)
            ppl = np.exp(dloss / max(1, dtotal)); acc = dcorrect / max(1, dtotal) * 100
            log(f"  {desc:<25}  PPL={ppl:6.1f}  Acc={acc:5.1f}%")
            return acc

        eval_set(vt, vq, vm, f"{task_name} (D=train)")

        # Depth generalization
        for dt_name, dt_fn, dt_kwargs in DEPTH_GENERALIZATION_TASKS:
            if task_name.split("-")[0] in dt_name or task_name in dt_name:
                fn = getattr(gen, dt_fn)
                de, qe, me, _ = create_task_dataset(gen, fn, min(50, 100), **dt_kwargs)
                d = dt_kwargs.get("max_depth", "?")
                eval_set(de, qe, me, f"D={d}")

        log("  DONE\n")
        return best_acc


def make_triathlon_loader(gen, fn_name, n_samples, batch_size, rng, seed, **kwargs):
    """Generate batches for one specific triathlon task."""
    fn = getattr(gen, fn_name)
    all_tokens = []; all_queries = []
    for _ in range(n_samples):
        tokens, is_query, answers = fn(**kwargs)
        all_tokens.append(tokens); all_queries.append(is_query)
    indices = np.array(jax.random.permutation(rng, np.array(list(range(len(all_tokens))))))
    indices = indices[:n_samples]
    max_len = 128
    N = len(indices)
    tokens_arr = np.full((N, max_len), TOK["PAD"], dtype=np.int32)
    query_arr = np.zeros((N, max_len), dtype=bool)
    mask_arr = np.zeros((N, max_len), dtype=np.float32)
    for i, idx in enumerate(indices):
        L = min(len(all_tokens[idx]), max_len)
        tokens_arr[i, :L] = all_tokens[idx][:L]
        query_arr[i, :L] = np.array(all_queries[idx][:L], dtype=bool)
        mask_arr[i, :L] = 1.0
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        yield tokens_arr[start:end], query_arr[start:end], mask_arr[start:end]


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "all"

    results = {}
    for task_name, fn_name, kwargs in TASK_REGISTRY:
        if target != "all" and task_name != target:
            continue
        print(f"\n{'#'*60}")
        print(f"#  {task_name}")
        print(f"{'#'*60}")
        acc = train_one_task(task_name, fn_name, kwargs, rng_key=hash(task_name) % 10000)
        results[task_name] = acc

    if len(results) > 1:
        print(f"\n{'='*60}")
        print(f"  SUMMARY — {len(results)} tasks")
        print(f"{'='*60}")
        for t, a in sorted(results.items()):
            print(f"  {t:<25}  Acc={a:5.1f}%")
        print(f"  {'AVERAGE':<25}  Acc={np.mean(list(results.values())):5.1f}%")
