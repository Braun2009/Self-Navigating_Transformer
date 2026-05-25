"""Triathlon Training: SNT learns ALL 13 structural patterns (D=1-5).
Then evaluated on depth generalization (D=20/50/100)."""
import os, pickle, time
import jax, jax.numpy as jnp, numpy as np, optax
from functools import partial
from config import Config
from benchmark_triathlon import (
    TriathlonGenerator, make_triathlon_train_dataloader,
    create_task_dataset, compute_accuracy,
    TASK_REGISTRY, DEPTH_GENERALIZATION_TASKS, TOK, VOCAB_SIZE,
)
from SNT_V3 import SNT_V3
from train import _make_lr_schedule, TrainState

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)

config = Config(
    pe_mode="2d_nav", data_mode="context_switch",
    num_epochs=20, num_train_samples=4500, num_val_samples=600, batch_size=32,
    d_model=32, num_layers=2, num_heads=4, max_seq_len=128,
    position_dim=32, context_dim=8,
    pos_attn_strength=8.0, pos_rbf_tau=1.5,
    learning_rate=1e-3, strip_formatting=True, seed=42, warmup_steps=50,
    num_threads=4, switch_prob=0.3,
    dim_active_threshold=0.02,
    growth_phase_ratio=0.15, pruning_phase_ratio=0.50,
    energy_tax_weight=0.3,
    vocab_size=VOCAB_SIZE,
)

def budget_schedule(epoch, total_epochs, growth_ratio, pruning_ratio):
    progress = epoch / max(total_epochs - 1, 1)
    if progress < growth_ratio: return 20.0
    elif progress < pruning_ratio:
        frac = (progress - growth_ratio) / (pruning_ratio - growth_ratio)
        return 20.0 + frac * (2.0 - 20.0)
    return 2.0

log_path = "logs/triathlon_training.txt"
with open(log_path, "w", encoding="utf-8") as lf:
    def log(msg):
        print(msg, flush=True)
        lf.write(msg + "\n"); lf.flush()

    log("=" * 70)
    log("  SNT TRIATHLON TRAINING — 13-task curriculum")
    log("  Uniform sampling: T1-T10 + A1-A3 (depth 1-5)")
    log(f"  pos_dim={config.position_dim} d_model={config.d_model} L={config.num_layers}")
    log(f"  RBF: -{config.pos_attn_strength}*(1-exp(-d^2/{config.pos_rbf_tau}^2))  tau={config.pos_rbf_tau}")
    log(f"  Budget: 20.0 -> 2.0")
    log(f"  Samples: {config.num_train_samples}/{config.num_val_samples}")
    log("=" * 70)

    # ── Training data: mixed triathlon ──
    log("\n[1] Generating mixed training data (all 13 tasks)...")
    rng = jax.random.PRNGKey(config.seed)
    gen = TriathlonGenerator(seed=42)
    loader = make_triathlon_train_dataloader(
        config, config.num_train_samples, config.batch_size, rng, seed=42)
    batches = list(loader)
    log(f"  {config.num_train_samples} samples across 13 tasks, {len(batches)} batches")

    # Val data: easy T3 depth jump (matching training distribution)
    # create_task_dataset returns: (tokens, queries, mask, answers)
    vt, vq, vm, _  = create_task_dataset(
        gen, gen.t3_depth_jump, config.num_val_samples,
        max_depth=8, length=96, n_queries=6)
    log(f"  val (T3 depth=8): {vt.shape}  queries={int(vq.sum())}")

    # ── Build model ──
    log("\n[2] Building SNT v3...")
    model = SNT_V3(config)
    v = model.init(rng, jnp.ones((1, config.max_seq_len), dtype=jnp.int32), training=False)
    n_params = sum(p.size for p in jax.tree.leaves(v["params"]))
    tx = optax.adamw(learning_rate=_make_lr_schedule(config), weight_decay=0.01)
    state = TrainState.create(apply_fn=model.apply, params=v["params"], tx=tx, rng=rng)
    log(f"  {n_params:,} params")

    @partial(jax.jit, static_argnames=("config",))
    def train_step(state, batch, budget, config):
        t, q, m = batch
        rng2, dr = jax.random.split(state.rng)
        def loss_fn(params):
            tl, _, ps = state.apply_fn({"params": params}, t, training=True, rngs={"dropout": dr})
            lm = m[:, 1:]
            tok = (optax.softmax_cross_entropy_with_integer_labels(tl[:, :-1], t[:, 1:]) * lm).sum() / lm.sum()
            l2 = jnp.mean(ps ** 2)
            total_var = jnp.sum(jnp.var(ps, axis=(0, 1)))
            return tok + config.energy_tax_weight * l2 + jnp.abs(total_var - budget), {
                "tok": tok, "l2": l2, "total_var": total_var,
            }
        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (loss, metrics), grads = grad_fn(state.params)
        state = state.apply_gradients(grads=grads).replace(rng=rng2)
        metrics["total"] = loss
        return state, metrics

    # ── Pre-compile ──
    log("\n[3] Pre-compiling JIT...")
    steps = config.num_train_samples // config.batch_size
    batch = batches[0]
    budget = budget_schedule(0, config.num_epochs, config.growth_phase_ratio, config.pruning_phase_ratio)
    log("  Compiling train_step...")
    state, _ = train_step(state, batch, budget, config)
    _, _, _ = state.apply_fn({"params": state.params}, jnp.array(batch[0]), training=False)
    jax.block_until_ready(state.params)
    log("  JIT complete.\n")

    # ── Training ──
    log(f"[4] Training: {config.num_epochs} epochs, {steps} steps/epoch")
    log(f"{'Ep':>3} {'phase':>6} {'budget':>6} {'Loss':>8} {'PPL':>6} {'Acc%':>6} {'L2':>7} {'totVar':>7} {'Act':>5} {'Time':>5}")
    log("-" * 80)

    best_vl, dim_hist = float("inf"), []

    for ep in range(config.num_epochs):
        t_ep = time.time()
        budget_val = budget_schedule(ep, config.num_epochs,
                                     config.growth_phase_ratio, config.pruning_phase_ratio)
        progress = ep / max(config.num_epochs - 1, 1)
        if progress < config.growth_phase_ratio: phase = "GROW"
        elif progress < config.pruning_phase_ratio: phase = "PRUNE"
        else: phase = "XTAL"

        rng, erng = jax.random.split(rng)
        loader = make_triathlon_train_dataloader(
            config, config.num_train_samples, config.batch_size, erng, seed=42 + ep)
        em, nb = {}, 0
        for batch in loader:
            state, metrics = train_step(state, batch, budget_val, config)
            for k, v in metrics.items(): em[k] = em.get(k, 0) + float(v)
            nb += 1
        ta = {k: v / nb for k, v in em.items()}

        # Val eval — vm is numpy float32 mask, vq is bool
        rng, vrng = jax.random.split(rng)
        all_ps = []; vloss = 0; vacc = 0; vn = 0
        for start in range(0, vt.shape[0], config.batch_size):
            end = min(start + config.batch_size, vt.shape[0])
            t = jnp.array(vt[start:end])
            tl, _, ps = state.apply_fn({"params": state.params}, t, training=False)
            all_ps.append(np.array(ps))
            m_batch = vm[start:end, 1:]          # numpy float32 mask
            vloss += float((optax.softmax_cross_entropy_with_integer_labels(
                tl[:, :-1], t[:, 1:]) * m_batch).sum() / m_batch.sum())
            vacc += compute_accuracy(np.array(tl), np.array(t), vq[start:end], vm[start:end])
            vn += 1
        vl = vloss / vn; acc = vacc / vn * 100
        pc = np.concatenate(all_ps, axis=0)
        dim_var = np.var(pc, axis=(0, 1))
        dim_hist.append(dim_var)
        active = int((dim_var > config.dim_active_threshold).sum())

        is_best = vl < best_vl
        if is_best:
            best_vl = vl
            pickle.dump({"params": state.params, "config": config}, open("checkpoints/best.pkl", "wb"))

        elapsed = time.time() - t_ep
        log(f"{ep+1:3d} {phase:>6} {budget_val:6.1f} {vl:8.4f} {np.exp(vl):6.1f} {acc:6.1f} "
            f"{ta['l2']:7.4f} {ta['total_var']:7.4f} {active:4d}/32 {elapsed:4.0f}s{' *' if is_best else ''}")

    pickle.dump({"params": state.params, "config": config}, open("checkpoints/final.pkl", "wb"))

    # ── FULL TRIATHLON EVAL ──
    log(f"\n{'='*70}")
    log(f"  FULL TRIATHLON EVALUATION — 13 tasks + depth generalization")
    log(f"{'='*70}")
    log(f"  {'Task':<22} {'PPL':>8} {'Acc%':>8} {'Zero-Ratio':>10}")
    log("-" * 70)

    results = {}
    for task_name, fn_name, kwargs in TASK_REGISTRY:
        fn = getattr(gen, fn_name)
        # create_task_dataset: tokens, queries, mask, answers
        teval, qeval, meval, _ = create_task_dataset(gen, fn, 100, **kwargs)
        dloss, dacc, dn = 0, 0, 0
        for start in range(0, 100, config.batch_size):
            end = min(start + config.batch_size, 100)
            t = jnp.array(teval[start:end])
            tl, _, _ = state.apply_fn({"params": state.params}, t, training=False)
            m_batch = meval[start:end, 1:]
            dloss += float((optax.softmax_cross_entropy_with_integer_labels(
                tl[:, :-1], t[:, 1:]) * m_batch).sum() / m_batch.sum())
            dacc += compute_accuracy(np.array(tl), np.array(t), qeval[start:end], meval[start:end])
            dn += 1
        ppl = np.exp(dloss / dn); acc = dacc / dn * 100

        # Zero-out
        t4 = jnp.array(teval[:4])
        btl, _, bps = state.apply_fn({"params": state.params}, t4, training=False)
        ztl, _, _ = state.apply_fn({"params": state.params}, t4,
                                    override_positions=jnp.zeros_like(bps), training=False)
        m4 = meval[:4, 1:]; tg4 = teval[:4, 1:]
        bn = float((optax.softmax_cross_entropy_with_integer_labels(btl[:, :-1], tg4) * m4).sum() / m4.sum())
        bz = float((optax.softmax_cross_entropy_with_integer_labels(ztl[:, :-1], tg4) * m4).sum() / m4.sum())
        ratio = np.exp(bz - bn)

        results[task_name] = {"ppl": ppl, "acc": acc, "ratio": ratio}
        log(f"  {task_name:<22} {ppl:8.2f} {acc:8.1f} {ratio:10.1f}x")

    # Depth generalization
    log(f"\n  {'Depth Gen':<22} {'PPL':>8} {'Acc%':>8}")
    log("-" * 45)
    for task_name, fn_name, kwargs in DEPTH_GENERALIZATION_TASKS:
        fn = getattr(gen, fn_name)
        deval, qeval, meval, _ = create_task_dataset(gen, fn, min(50, 100), **kwargs)
        dloss, dacc, dn = 0, 0, 0
        N_eval = min(50, deval.shape[0])
        for start in range(0, N_eval, config.batch_size):
            end = min(start + config.batch_size, N_eval)
            t = jnp.array(deval[start:end])
            tl, _, _ = state.apply_fn({"params": state.params}, t, training=False)
            m_batch = meval[start:end, 1:]
            dloss += float((optax.softmax_cross_entropy_with_integer_labels(
                tl[:, :-1], t[:, 1:]) * m_batch).sum() / m_batch.sum())
            dacc += compute_accuracy(np.array(tl), np.array(t), qeval[start:end], meval[start:end])
            dn += 1
        log(f"  {task_name:<22} {np.exp(dloss/dn):8.2f} {dacc/dn*100:8.1f}%")

    # Summary
    cats = {
        "I-Structural":  ["T1-Symmetry", "T2-CrossThread", "T3-DepthJump", "T4-FoggyPath"],
        "II-Topology":   ["T5-ZigZag", "T6-TwinAnchor", "T7-RecursiveBack", "T8-FractalNest"],
        "III-Breaking":  ["T9-StateDrift", "T10-SL-Ultimate"],
        "Authority":     ["A1-Dyck3", "A2-NestedLogic", "A3-PathFinding"],
    }
    log(f"\n  SUMMARY by category:")
    for cat, tasks in cats.items():
        accs = [results[t]["acc"] for t in tasks if t in results]
        rs = [results[t]["ratio"] for t in tasks if t in results]
        log(f"    {cat:<16}  avg Acc={np.mean(accs):5.1f}%  avg Zero-Ratio={np.mean(rs):.1f}x")
    all_a = [r["acc"] for r in results.values()]
    all_r = [r["ratio"] for r in results.values()]
    log(f"    {'GRAND':<16}  avg Acc={np.mean(all_a):5.1f}%  avg Zero-Ratio={np.mean(all_r):.1f}x")

    dh = np.stack(dim_hist)
    fv = dh[-1]
    a = int((fv > config.dim_active_threshold).sum())
    log(f"\n  Active dims: {a}/{config.position_dim}")
    log(f"  Top-5 var: {', '.join(f'{fv[i]:.4f}' for i in np.argsort(-fv)[:5])}")
    log(f"  Checkpoint: checkpoints/best.pkl")
    log("  DONE")
