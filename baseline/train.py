"""Baseline: Standard Transformer on Dyck-6 — matched param count to SNT v3.

No navigative position, no budget, no sphere constraint.
Pure vanilla Transformer decoder with sinusoidal PE.
"""
import os, pickle, time, random, sys
import jax, jax.numpy as jnp, numpy as np, optax
from functools import partial
from flax.training import train_state

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from baseline.model import StandardDecoder

os.makedirs("baseline/checkpoints", exist_ok=True)
os.makedirs("baseline/logs", exist_ok=True)

# ─── Dyck-6 data (replicate exactly from dyck_train.py) ──────────────────────
TOK = {
    "(": 0, ")": 1, "[": 2, "]": 3, "{": 4, "}": 5,
    "*": 6, "#": 7, "?": 8, "!": 9, "/": 10, "\\": 11,
    "PAD": 12,
}
VOCAB_SIZE = 13
N_TYPES = 6
PAIRS = [
    (TOK["("], TOK[")"]), (TOK["["], TOK["]"]), (TOK["{"], TOK["}"]),
    (TOK["*"], TOK["#"]), (TOK["?"], TOK["!"]), (TOK["/"], TOK["\\"]),
]

class DyckGenerator:
    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    def generate(self, max_depth=5, length=128):
        stack = []; tokens = []
        predict_mask = [False] * length
        for _ in range(length // 2 - 2):
            if not stack or (len(stack) < max_depth and self.rng.random() < 0.45):
                t_idx = self.rng.randint(0, N_TYPES - 1)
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

class TrainState(train_state.TrainState):
    rng: jax.Array

# ─── Config — match SNT param count ─────────────────────────────────────────
config = Config(
    pe_mode="2d_nav", data_mode="context_switch",
    num_epochs=15, num_train_samples=6000, num_val_samples=600, batch_size=32,
    d_model=36, num_layers=3, num_heads=2, max_seq_len=128,
    position_dim=32, context_dim=8,
    pos_attn_strength=4.0, pos_rbf_tau=1.0,
    learning_rate=1e-3, strip_formatting=True, seed=42, warmup_steps=100,
    num_threads=4, switch_prob=0.3,
    dim_active_threshold=0.02,
    growth_phase_ratio=0.15, pruning_phase_ratio=0.50,
    energy_tax_weight=0.3,
    vocab_size=VOCAB_SIZE,
)

def make_lr_schedule(cfg):
    warmup = cfg.warmup_steps
    total = cfg.num_epochs * (cfg.num_train_samples // cfg.batch_size)
    def schedule(step):
        jstep = jnp.array(step, dtype=jnp.float32)
        w = jnp.minimum(jstep / warmup, 1.0)
        p = (jstep - warmup) / jnp.maximum(total - warmup, 1.0)
        decay = 0.5 * (1.0 + jnp.cos(jnp.pi * jnp.minimum(p, 1.0)))
        return cfg.learning_rate * w * (decay * 0.99 + 0.01)
    return schedule

def main():
    log_path = "baseline/logs/dyck6_baseline.txt"
    with open(log_path, "w", encoding="utf-8") as lf:
        def log(msg):
            print(msg, flush=True)
            lf.write(msg + "\n"); lf.flush()

        log("=" * 70)
        log("  STANDARD TRANSFORMER — DYCK-6 BASELINE")
        log("  Sinusoidal PE only — no navigative position")
        log(f"  d_model={config.d_model} heads={config.num_heads} L={config.num_layers}")
        log(f"  Samples: {config.num_train_samples}/{config.num_val_samples}")
        log("=" * 70)

        log("\n[1] Generating Dyck-6 data...")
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

        # Test sets
        depth_points = [1, 2, 3, 4, 5, 10, 15, 20, 30, 50, 80, 96, 99, 100, 101]
        test_loaders = {}
        for d in depth_points:
            seq_len = 128 if d <= 30 else 256
            bs = 32 if d <= 30 else 16
            rng, drng = jax.random.split(rng)
            test_loaders[d] = list(make_dataloader(
                DyckGenerator(seed=7777 + d), 200, max_depth=d,
                length=seq_len, batch_size=bs, rng=drng, shuffle=False))
        log(f"  test: D=[1,2,3,4,5,10,15,20,30,50,80,96,99,100,101], 200 each")

        log("\n[2] Building Standard Transformer...")
        model = StandardDecoder(config)
        v = model.init(rng, jnp.ones((1, config.max_seq_len), dtype=jnp.int32), training=False)
        n_params = sum(p.size for p in jax.tree.leaves(v["params"]))
        tx = optax.adamw(learning_rate=make_lr_schedule(config), weight_decay=0.01)
        state = TrainState.create(apply_fn=model.apply, params=v["params"], tx=tx, rng=rng)
        log(f"  {n_params:,} params")

        @partial(jax.jit, static_argnames=("config",))
        def train_step(state, batch, config):
            t, q, m = batch
            rng2, dr = jax.random.split(state.rng)
            def loss_fn(params):
                tl = state.apply_fn({"params": params}, t, training=True, rngs={"dropout": dr})
                lm = m[:, 1:]
                tok_loss = (optax.softmax_cross_entropy_with_integer_labels(tl[:, :-1], t[:, 1:]) * lm).sum() / lm.sum()
                return tok_loss
            grad_fn = jax.value_and_grad(loss_fn)
            loss, grads = grad_fn(state.params)
            state = state.apply_gradients(grads=grads).replace(rng=rng2)
            return state, loss

        log("\n[3] Pre-compiling JIT (one-time)...")
        batch = batches[0]
        state, _ = train_step(state, batch, config)
        _ = state.apply_fn({"params": state.params}, jnp.array(batch[0]), training=False)
        jax.block_until_ready(state.params)
        log("  JIT complete.\n")

        steps_per_epoch = config.num_train_samples // config.batch_size
        log(f"[4] Training: {config.num_epochs} epochs, {steps_per_epoch} steps/epoch")
        log(f"{'Ep':>3} {'Loss':>8} {'PPL':>6} {'Acc%':>6} {'Time':>5}")
        log("-" * 45)

        best_vl = float("inf")
        for ep in range(config.num_epochs):
            t_ep = time.time()
            rng, erng = jax.random.split(rng)
            loader = make_dataloader(gen, config.num_train_samples, max_depth=10,
                                     length=config.max_seq_len, batch_size=config.batch_size, rng=erng)
            tloss, nb = 0, 0
            for batch in loader:
                state, loss = train_step(state, batch, config)
                tloss += float(loss)
                nb += 1
            ta = tloss / nb

            vloss, vacc, vn = 0, 0, 0
            for batch in vloader:
                t, q, m = batch
                t_j = jnp.array(t)
                tl = state.apply_fn({"params": state.params}, t_j, training=False)
                mb = m[:, 1:]
                vloss += float((optax.softmax_cross_entropy_with_integer_labels(
                    tl[:, :-1], t_j[:, 1:]) * mb).sum() / mb.sum())
                vacc += compute_dyck_accuracy(np.array(tl), np.array(t), q, m)
                vn += 1
            vl = vloss / vn; acc = vacc / vn * 100

            is_best = vl < best_vl
            if is_best:
                best_vl = vl
                pickle.dump({"params": state.params, "config": config}, open("baseline/checkpoints/best.pkl", "wb"))

            elapsed = time.time() - t_ep
            log(f"{ep+1:3d} {vl:8.4f} {np.exp(vl):6.1f} {acc:6.1f} {elapsed:4.0f}s{' *' if is_best else ''}")

        pickle.dump({"params": state.params, "config": config}, open("baseline/checkpoints/final.pkl", "wb"))

        # ── DEPTH SWEEP ──
        log(f"\n{'='*70}")
        log(f"  DEPTH SWEEP: D=1-101  [STANDARD TRANSFORMER BASELINE]")
        log(f"{'='*70}")
        log(f"  {'Depth':>8}  {'PPL':>8}  {'Acc%':>8}")
        log("-" * 35)
        for d in depth_points:
            dloss, dacc, dn = 0, 0, 0
            for batch in test_loaders[d]:
                t, q, m = batch
                t_j = jnp.array(t)
                tl = state.apply_fn({"params": state.params}, t_j, training=False)
                mb = m[:, 1:]
                dloss += float((optax.softmax_cross_entropy_with_integer_labels(
                    tl[:, :-1], t_j[:, 1:]) * mb).sum() / mb.sum())
                dacc += compute_dyck_accuracy(np.array(tl), np.array(t), q, m)
                dn += 1
            ppl = np.exp(dloss / dn); acc = dacc / dn * 100
            log(f"  {d:>8}  {ppl:8.2f}  {acc:8.1f}")

        log(f"\n  checkpoints: baseline/checkpoints/")
        log("  DONE")

if __name__ == "__main__":
    main()
