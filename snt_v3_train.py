"""SNT v3 Training — anonymous-thread CS data forces position dependence.

Key upgrades from clean_train:
  1. All 4 threads share the SAME function name → token content is NOT enough
  2. Larger model: 48 d_model, pos_dim=64, 200K params
  3. Longer training: 15 epochs, 1000 samples
  4. Budget: 6.0 → 1.5 with growth/pruning/crystallization schedule
"""
import os, pickle, time, sys, jax, jax.numpy as jnp, numpy as np, optax
from functools import partial
from config import Config
from dataset_cs import create_context_switch_dataset, make_cs_dataloader
from SNT_V3 import SNT_V3
from train import _make_lr_schedule, TrainState

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)

config = Config(
    pe_mode="2d_nav", data_mode="context_switch",
    num_epochs=8, num_train_samples=300, num_val_samples=80, batch_size=32,
    d_model=48, num_layers=1, num_heads=3, max_seq_len=128,
    position_dim=64, context_dim=16,
    pos_attn_strength=2.0, pos_rbf_tau=1.0,
    learning_rate=3e-4, strip_formatting=True, seed=42, warmup_steps=10,
    num_threads=4, switch_prob=0.3,
    dim_active_threshold=0.03,
    growth_phase_ratio=0.15, pruning_phase_ratio=0.50,
    energy_tax_weight=0.3,
)

def budget_schedule(epoch, total_epochs, growth_ratio, pruning_ratio):
    progress = epoch / max(total_epochs - 1, 1)
    if progress < growth_ratio:
        return 6.0
    elif progress < pruning_ratio:
        frac = (progress - growth_ratio) / (pruning_ratio - growth_ratio)
        return 6.0 + frac * (1.5 - 6.0)
    else:
        return 1.5

log_path = "logs/sntv3_final.txt"
with open(log_path, "w", encoding="utf-8") as lf:
    def log(msg):
        print(msg, flush=True)
        lf.write(msg + "\n")
        lf.flush()

    log("=" * 75)
    log("  SNT v3 — Self-Navigating Transformer")
    log("  Anonymous-thread CS: ALL threads share same function name")
    log("=" * 75)
    log(f"  pos_dim={config.position_dim}  d_model={config.d_model}  L={config.num_layers}")
    log(f"  RBF: -{config.pos_attn_strength}*(1-exp(-d^2/{config.pos_rbf_tau}^2))")
    log(f"  Budget: 6.0 -> 1.5 (GROW {config.growth_phase_ratio:.0%} -> PRUNE {config.pruning_phase_ratio:.0%})")
    log(f"  L2 weight: {config.energy_tax_weight}")
    log(f"  Samples: {config.num_train_samples}/{config.num_val_samples}")
    log(f"  epochs: {config.num_epochs}")
    log("=" * 75)

    t0 = time.time()
    tt, td, tc, tm = create_context_switch_dataset(config, "train")
    vt, vd, vc, vm = create_context_switch_dataset(config, "val")
    log(f"\nData: train={tt.shape} val={vt.shape} in {time.time()-t0:.1f}s")

    rng = jax.random.PRNGKey(config.seed)
    model = SNT_V3(config)
    v = model.init(rng, jnp.ones((1, config.max_seq_len), dtype=jnp.int32), training=False)
    n = sum(p.size for p in jax.tree.leaves(v["params"]))
    tx = optax.adamw(learning_rate=_make_lr_schedule(config), weight_decay=0.01)
    state = TrainState.create(apply_fn=model.apply, params=v["params"], tx=tx, rng=rng)
    log(f"Model: {n:,} params")

    @partial(jax.jit, static_argnames=("config", "budget"))
    def train_step(state, batch, config, budget):
        t, d, c, m = batch
        rng2, dr = jax.random.split(state.rng)
        def loss_fn(params):
            tl, _, ps = state.apply_fn({"params": params}, t, training=True, rngs={"dropout": dr})
            lm = m[:, 1:]
            tok = (optax.softmax_cross_entropy_with_integer_labels(tl[:, :-1], t[:, 1:]) * lm).sum() / lm.sum()
            l2 = jnp.mean(ps ** 2)
            dim_var = jnp.var(ps, axis=(0, 1))
            total_var = jnp.sum(dim_var)
            budget_tax = jnp.abs(total_var - budget)
            return tok + config.energy_tax_weight * l2 + budget_tax, {
                "tok": tok, "l2": l2, "total_var": total_var, "bgtax": budget_tax,
            }
        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (loss, metrics), grads = grad_fn(state.params)
        state = state.apply_gradients(grads=grads).replace(rng=rng2)
        metrics["total"] = loss
        return state, metrics

    steps = config.num_train_samples // config.batch_size
    best_vl = float("inf")
    dim_hist = []

    log(f"\nTraining: {config.num_epochs} epochs, {steps} steps/epoch")
    log(f"  Pre-compiling JIT (~60s, one-time cost)...")
    log(f"{'Ep':>3} {'phase':>6} {'budget':>6} {'ValLoss':>8} {'PPL':>6} {'L2':>7} {'totVar':>7} {'bgTax':>7} {'Active':>6} {'Dorm':>5} {'s1':>6} {'Time':>5}")
    log("-" * 98)

    # Pre-compile: force JIT to complete before timed loop
    rng, warm_rng = jax.random.split(rng)
    warm_loader = make_cs_dataloader(tt, td, tc, tm, config.batch_size, warm_rng)
    warm_batch = next(iter(warm_loader))
    budget_first = budget_schedule(0, config.num_epochs,
                                   config.growth_phase_ratio, config.pruning_phase_ratio)
    log("  Compiling train_step...")
    state, _ = train_step(state, warm_batch, config, budget_first)
    # Also warm up eval forward pass
    _, _, _ = state.apply_fn(
        {"params": state.params}, jnp.array(warm_batch[0]), training=False,
    )
    jax.block_until_ready(state.params)
    log("  JIT compilation complete. Starting timed training.\n")

    for ep in range(config.num_epochs):
        t_ep = time.time()
        budget_val = budget_schedule(ep, config.num_epochs,
                                     config.growth_phase_ratio, config.pruning_phase_ratio)
        progress = ep / max(config.num_epochs - 1, 1)
        if progress < config.growth_phase_ratio: phase = "GROW"
        elif progress < config.pruning_phase_ratio: phase = "PRUNE"
        else: phase = "XTAL"

        rng, erng = jax.random.split(rng)
        loader = make_cs_dataloader(tt, td, tc, tm, config.batch_size, erng)
        em, nb = {}, 0
        for batch in loader:
            state, metrics = train_step(state, batch, config, budget_val)
            for k, v in metrics.items(): em[k] = em.get(k, 0) + float(v)
            nb += 1
        ta = {k: v / nb for k, v in em.items()}

        rng, vrng = jax.random.split(rng)
        vloader = make_cs_dataloader(vt, vd, vc, vm, config.batch_size, vrng, shuffle=False)
        all_ps, vloss, vn = [], 0, 0
        for batch in vloader:
            t, d, c, m = batch
            tl, _, ps = state.apply_fn({"params": state.params}, jnp.array(t), training=False)
            ps_np = np.array(ps)
            lm = m[:, 1:]
            vloss += float((optax.softmax_cross_entropy_with_integer_labels(tl[:, :-1], t[:, 1:]) * lm).sum() / lm.sum())
            vn += 1
            all_ps.append(ps_np)
        vl = vloss / vn
        pc = np.concatenate(all_ps, axis=0)
        dim_var = np.var(pc, axis=(0, 1))
        dim_hist.append(dim_var)
        active = int((dim_var > config.dim_active_threshold).sum())
        dormant = config.position_dim - active
        total_var_val = np.sum(dim_var)

        rng, nrng = jax.random.split(rng)
        vt_jax = jnp.array(vt[:2])
        base_tl, _, base_ps = state.apply_fn({"params": state.params}, vt_jax, training=False)
        base_preds = np.argmax(np.array(base_tl[:, :-1]), axis=-1)
        noise = jax.random.normal(nrng, base_ps.shape) * 1.0
        ntl, _, _ = state.apply_fn({"params": state.params}, vt_jax,
                                     override_positions=base_ps + noise, training=False)
        n_preds = np.argmax(np.array(ntl[:, :-1]), axis=-1)
        disrupt = (base_preds != n_preds).sum() / base_preds.size * 100

        is_best = vl < best_vl
        if is_best:
            best_vl = vl
            pickle.dump({"params": state.params, "config": config},
                        open("checkpoints/best.pkl", "wb"))

        elapsed = time.time() - t_ep
        log(f"{ep+1:3d} {phase:>6} {budget_val:6.1f} {vl:8.4f} {np.exp(vl):6.1f} "
            f"{ta['l2']:7.4f} {total_var_val:7.4f} {ta['bgtax']:7.4f} "
            f"{active:4d}/64 {dormant:5d} {disrupt:5.1f}% {elapsed:4.0f}s{' *' if is_best else ''}")

    pickle.dump({"params": state.params, "config": config}, open("checkpoints/final.pkl", "wb"))

    dh = np.stack(dim_hist)
    final = dh[-1]
    si = np.argsort(-final)
    dormant_count = int((final <= config.dim_active_threshold).sum())

    log(f"\n{'='*75}")
    log(f"  DIMENSION PRUNING TIMELINE")
    for ep in range(config.num_epochs):
        a = int((dh[ep] > config.dim_active_threshold).sum())
        log(f"  E{ep+1:3d}: {a:4d}/64 active, {64-a} dormant")

    log(f"\n  SURVIVORS (top 12):")
    for r, i in enumerate(si[:12]):
        tl = dh[:, i]
        log(f"    dim_{i:2d}: final_var={tl[-1]:.6f}  tl={'->'.join(f'{t:.3f}' for t in tl[::4])}")

    log(f"\n  PRUNED (bottom 12):")
    for r, i in enumerate(si[-12:]):
        tl = dh[:, i]
        log(f"    dim_{i:2d}: final_var={tl[-1]:.6f}  tl={'->'.join(f'{t:.3f}' for t in tl[::4])}")

    log(f"\n  {'='*75}")
    log(f"  RESULT: {dormant_count}/64 dims pruned = {dormant_count/64*100:.0f}%")
    log(f"  Active: {64-dormant_count}/64 dims")
    log(f"  Best val_loss: {best_vl:.4f}")
    log(f"  total_var: {total_var_val:.4f} (budget=1.5)")
    log(f"  Artifacts: checkpoints/  logs/")
