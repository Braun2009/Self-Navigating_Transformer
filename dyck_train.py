"""Dyck-k Language — dedicated SNT v3 training & depth generalization evaluation.

  Role: Main entry point for Dyck bracket-closure experiments.
  Generates synthetic Dyck-k sequences, trains SNT v3, and evaluates
  depth generalization from D=1 to D=101.

  Key outputs:
    logs/dyck3_training.txt   — epoch-wise metrics + depth sweep
    checkpoints/dyck3_best.pkl  — best validation checkpoint
    checkpoints/dyck3_final.pkl — final epoch checkpoint

  Usage:  python dyck_train.py
"""
import os, pickle, time
import jax, jax.numpy as jnp, numpy as np, optax
from functools import partial
import random
from config import Config
from SNT_V3 import SNT_V3
from utils import TrainState, make_lr_schedule

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)

TOK = {"(": 0, ")": 1, "[": 2, "]": 3, "{": 4, "}": 5, "PAD": 6}
VOCAB_SIZE = 7
PAIRS = [(TOK["("], TOK[")"]), (TOK["["], TOK["]"]), (TOK["{"], TOK["}"])]


class DyckGenerator:
    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    def generate(self, max_depth=5, length=128):
        stack = []; tokens = []
        predict_mask = [False] * length
        for _ in range(length // 2 - 2):
            if not stack or (len(stack) < max_depth and self.rng.random() < 0.45):
                t_idx = self.rng.randint(0, 2)
                tokens.append(PAIRS[t_idx][0])
                stack.append(PAIRS[t_idx][1])
            else:
                tok = stack.pop()
                if len(tokens) < length - 2:
                    predict_mask[len(tokens)] = True
                    tokens.append(tok)
        while stack and len(tokens) < length - 2:
            tok = stack.pop()
            predict_mask[len(tokens)] = True
            tokens.append(tok)
        return tokens, predict_mask

    def batch(self, n, max_depth=5, length=128):
        return [self.generate(max_depth, length) for _ in range(n)]


def make_dataloader(gen, n_samples, max_depth, length, batch_size, rng, shuffle=True):
    samples = gen.batch(n_samples, max_depth, length)
    indices = list(range(len(samples)))
    if shuffle:
        indices = np.array(jax.random.permutation(rng, np.array(indices)))
    indices = indices[:n_samples]
    N = len(indices)
    tokens_arr = np.full((N, length), TOK["PAD"], dtype=np.int32)
    mask_arr = np.zeros((N, length), dtype=np.float32)
    predict_arr = np.zeros((N, length), dtype=bool)
    for i, idx in enumerate(indices):
        tok, pred = samples[idx]
        L = min(len(tok), length)
        tokens_arr[i, :L] = tok[:L]
        mask_arr[i, :L] = 1.0
        predict_arr[i, :L] = np.array(pred[:L], dtype=bool)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        yield tokens_arr[start:end], predict_arr[start:end], mask_arr[start:end]


def compute_dyck_accuracy(logits, tokens, predict_mask, loss_mask):
    predictions = np.argmax(logits, axis=-1)
    total, correct = 0, 0
    B, T = predict_mask.shape
    for b in range(B):
        for t in range(min(T - 1, predictions.shape[1])):
            if predict_mask[b, t] and loss_mask[b, t + 1] > 0:
                total += 1
                if predictions[b, t] == tokens[b, t + 1]:
                    correct += 1
    return correct / max(total, 1)


def main():
    config = Config(
        pe_mode="2d_nav", data_mode="context_switch",
        num_epochs=35, num_train_samples=20000, num_val_samples=1000, batch_size=32,
        d_model=24, num_layers=3, num_heads=4, max_seq_len=128,
        position_dim=128, context_dim=8,
        pos_attn_strength=8.0, pos_rbf_tau=1.0,
        learning_rate=1e-3, strip_formatting=True, seed=42, warmup_steps=200,
        num_threads=4, switch_prob=0.3,
        dim_active_threshold=0.02,
        growth_phase_ratio=0.15, pruning_phase_ratio=0.50,
        energy_tax_weight=0.0,
        vocab_size=VOCAB_SIZE,
    )

    def budget_schedule(epoch, total, grow_r, prune_r):
        p = epoch / max(total - 1, 1)
        return 1.0  # no budget squeeze — high dim doesn't need it

    log_path = "logs/dyck3_training.txt"
    with open(log_path, "w", encoding="utf-8") as lf:
        def log(msg):
            print(msg, flush=True)
            lf.write(msg + "\n"); lf.flush()

        log("=" * 70)
        log("  DYCK-3 LANGUAGE — SNT v3 Dedicated Training")
        log("  Vocab: ( ) [ ] { }  (7 tokens)")
        log("  Must predict closing bracket type from stack state")
        log(f"  pos_dim={config.position_dim} d_model={config.d_model} L={config.num_layers}")
        log(f"  RBF: -{config.pos_attn_strength}*(1-exp(-d^2/{config.pos_rbf_tau}^2))  tau={config.pos_rbf_tau}")
        log(f"  LOSS: pure CE. No budget. No energy tax. High-dim sphere ≈ flat.")
        log(f"  Samples: {config.num_train_samples}/{config.num_val_samples}")
        log("=" * 70)

        log("\n[1] Generating Dyck-3 data...")
        rng = jax.random.PRNGKey(config.seed)
        gen = DyckGenerator(seed=42)

        loader = make_dataloader(gen, config.num_train_samples, max_depth=10,
                                 length=config.max_seq_len, batch_size=config.batch_size, rng=rng)
        batches = list(loader)
        log(f"  train: {config.num_train_samples} samples, {len(batches)} batches, max_depth=10")

        rng, vrng = jax.random.split(rng)
        vgen = DyckGenerator(seed=999)
        vloader = list(make_dataloader(vgen, config.num_val_samples, max_depth=10,
                                        length=config.max_seq_len, batch_size=config.batch_size, rng=vrng))
        log(f"  val: {config.num_val_samples} samples, max_depth=10")

        rng, trng = jax.random.split(rng)
        tgen = DyckGenerator(seed=7777)
        log(f"  test: D=[1,2,3,4,5,10,15,20,30,50,80,96,99,100,101], 200 samples each")

        log("\n[2] Building SNT v3...")
        model = SNT_V3(config)
        v = model.init(rng, jnp.ones((1, config.max_seq_len), dtype=jnp.int32), training=False)
        n_params = sum(p.size for p in jax.tree.leaves(v["params"]))
        tx = optax.adamw(learning_rate=make_lr_schedule(config), weight_decay=0.01)
        state = TrainState.create(apply_fn=model.apply, params=v["params"], tx=tx, rng=rng)
        log(f"  {n_params:,} params")

        @partial(jax.jit, static_argnames=("config",))
        def train_step(state, batch, budget, config):
            t, q, m = batch
            rng2, dr = jax.random.split(state.rng)
            def loss_fn(params):
                tl, _, ps = state.apply_fn({"params": params}, t, training=True, rngs={"dropout": dr})
                lm = m[:, 1:]
                tok_loss = (optax.softmax_cross_entropy_with_integer_labels(tl[:, :-1], t[:, 1:]) * lm).sum() / lm.sum()
                l2 = jnp.mean(ps ** 2)
                total_var = jnp.sum(jnp.var(ps, axis=(0, 1)))
                return tok_loss, {
                    "tok": tok_loss, "l2": l2, "total_var": total_var,
                }
            grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
            (loss, metrics), grads = grad_fn(state.params)
            state = state.apply_gradients(grads=grads).replace(rng=rng2)
            metrics["total"] = loss
            return state, metrics

        log("\n[3] Pre-compiling JIT (one-time)...")
        budget = budget_schedule(0, config.num_epochs, config.growth_phase_ratio, config.pruning_phase_ratio)
        batch = batches[0]
        state, _ = train_step(state, batch, budget, config)
        _, _, _ = state.apply_fn({"params": state.params}, jnp.array(batch[0]), training=False)
        jax.block_until_ready(state.params)
        log("  JIT complete.\n")

        steps_per_epoch = config.num_train_samples // config.batch_size
        log(f"[4] Training: {config.num_epochs} epochs, {steps_per_epoch} steps/epoch  [PURE CE, HIGH-DIM]")
        log(f"{'Ep':>3} {'phase':>6} {'Loss':>8} {'PPL':>6} {'Acc%':>6} {'L2':>7} {'totVar':>7} {'Act':>5} {'Time':>5}")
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
            loader = make_dataloader(gen, config.num_train_samples, max_depth=10,
                                     length=config.max_seq_len, batch_size=config.batch_size, rng=erng)
            em, nb = {}, 0
            for batch in loader:
                state, metrics = train_step(state, batch, budget_val, config)
                for k, v in metrics.items(): em[k] = em.get(k, 0) + float(v)
                nb += 1
            ta = {k: v / nb for k, v in em.items()}

            all_ps = []; vloss = 0; vacc = 0; vn = 0
            for batch in vloader:
                t, q, m = batch
                t = jnp.array(t)
                tl, _, ps = state.apply_fn({"params": state.params}, t, training=False)
                all_ps.append(np.array(ps))
                m_batch = m[:, 1:]
                vloss += float((optax.softmax_cross_entropy_with_integer_labels(
                    tl[:, :-1], t[:, 1:]) * m_batch).sum() / m_batch.sum())
                vacc += compute_dyck_accuracy(np.array(tl), np.array(t), q, m)
                vn += 1
            vl = vloss / vn; acc = vacc / vn * 100
            pc = np.concatenate(all_ps, axis=0)
            dim_var = np.var(pc, axis=(0, 1))
            dim_hist.append(dim_var)
            active = int((dim_var > config.dim_active_threshold).sum())

            is_best = vl < best_vl
            if is_best:
                best_vl = vl
                pickle.dump({"params": state.params, "config": config}, open("checkpoints/dyck3_best.pkl", "wb"))

            elapsed = time.time() - t_ep
            log(f"{ep+1:3d} {phase:>6} {vl:8.4f} {np.exp(vl):6.1f} {acc:6.1f} "
                f"{ta['l2']:7.4f} {ta['total_var']:7.4f} {active:4d}/{config.position_dim} {elapsed:4.0f}s{' *' if is_best else ''}")

        pickle.dump({"params": state.params, "config": config}, open("checkpoints/dyck3_final.pkl", "wb"))

        # ── DEPTH GENERALIZATION SWEEP ──
        log(f"\n{'='*70}")
        log(f"  DEPTH SWEEP: D=1-101 (trained D=1-10, 35 epochs)  [HIGH-DIM S¹²⁷]")
        log(f"{'='*70}")
        log(f"  {'Depth':>8}  {'PPL':>8}  {'Acc%':>8}  {'Zero-PPL':>8}  {'Ratio':>6}")
        log("-" * 55)

        depth_points = [1, 2, 3, 4, 5, 10, 15, 20, 30, 50, 80, 96, 99, 100, 101]
        results_by_depth = {}

        for d in depth_points:
            seq_len = 128 if d <= 30 else 256
            bs = 32 if d <= 30 else 16
            rng, drng = jax.random.split(rng)
            loader = list(make_dataloader(
                DyckGenerator(seed=7777 + d), 200, max_depth=d,
                length=seq_len, batch_size=bs, rng=drng, shuffle=False))
            dloss, dacc, dn = 0, 0, 0
            first_batch = None
            for batch in loader:
                if first_batch is None: first_batch = batch
                t, q, m = batch
                t_j = jnp.array(t)
                tl, _, _ = state.apply_fn({"params": state.params}, t_j, training=False)
                mb = m[:, 1:]
                dloss += float((optax.softmax_cross_entropy_with_integer_labels(
                    tl[:, :-1], t_j[:, 1:]) * mb).sum() / mb.sum())
                dacc += compute_dyck_accuracy(np.array(tl), np.array(t), q, m)
                dn += 1
            ppl = np.exp(dloss / dn); acc = dacc / dn * 100

            t1 = jnp.array(first_batch[0][:4])
            btl, _, bps = state.apply_fn({"params": state.params}, t1, training=False)
            ztl, _, _ = state.apply_fn({"params": state.params}, t1,
                                        override_positions=jnp.zeros_like(bps), training=False)
            m4 = first_batch[2][:4, 1:]; tg4 = first_batch[0][:4, 1:]
            bn = float((optax.softmax_cross_entropy_with_integer_labels(btl[:, :-1], tg4) * m4).sum() / m4.sum())
            bz = float((optax.softmax_cross_entropy_with_integer_labels(ztl[:, :-1], tg4) * m4).sum() / m4.sum())
            ratio = np.exp(bz - bn)

            results_by_depth[d] = {"ppl": ppl, "acc": acc, "ratio": ratio}
            bar = "█" * int(acc / 5) if acc > 0 else ""
            log(f"  {d:>8}  {ppl:8.2f}  {acc:8.1f}  {np.exp(bz):8.1f}  {ratio:6.1f}x  {bar}")

        # Flatness check: is D=96/99/100/101 consistent?
        adjacent_accs = [results_by_depth[d]["acc"] for d in [96, 99, 100, 101]]
        adj_std = np.std(adjacent_accs)
        adj_mean = np.mean(adjacent_accs)
        log(f"\n  Adjacent check (D=96,99,100,101): mean={adj_mean:.1f}% std={adj_std:.1f}")
        if adj_std < 3.0 and adj_mean > 50:
            log(f"  --> STABLE generalization: acc is NOT random fluctuation.")
        elif adj_std < 3.0:
            log(f"  --> Consistent but low — model doesn't use depth-invariant strategy.")
        else:
            log(f"  --> UNSTABLE: high variance suggests random chance.")

        dh = np.stack(dim_hist)
        fv = dh[-1]
        a = int((fv > config.dim_active_threshold).sum())
        log(f"\n  Active dims: {a}/{config.position_dim}")
        log(f"  Top-5 var: {', '.join(f'{fv[i]:.4f}' for i in np.argsort(-fv)[:5])}")
        log(f"  Checkpoint: checkpoints/dyck3_final.pkl")
        log("  DONE")


if __name__ == "__main__":
    main()
