"""Unified Triathlon Evaluator — works with both SNT v3 and Standard Transformer.

Usage:
    python run_triathlon.py <checkpoint_path> [--baseline]

Loads a saved checkpoint, runs all 13 tasks + depth generalization.
"""
import os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np, optax
from config import Config
from benchmark_triathlon import (
    TriathlonGenerator, create_task_dataset, compute_accuracy,
    TASK_REGISTRY, DEPTH_GENERALIZATION_TASKS, TOK, VOCAB_SIZE,
)
from SNT_V3 import SNT_V3
from utils import TrainState, make_lr_schedule

def build_remap(model_vocab):
    if model_vocab >= VOCAB_SIZE:
        return None
    r = {}
    r[0] = 2
    r[1] = 3
    r[2] = 8
    for d in range(10):
        r[3 + d] = [1, 3, 5, 7, 9, 11][d % 6]
    for t in range(13, 23):
        r[t] = 12
    return r

def remap_tokens(tokens, remap_dict):
    if remap_dict is None:
        return tokens
    flat = np.array(tokens)
    result = np.copy(flat)
    for src, dst in remap_dict.items():
        result[flat == src] = dst
    return result


def main():
    BASELINE_MODE = "--baseline" in sys.argv
    ckpt_path = None
    for a in sys.argv[1:]:
        if not a.startswith("--"):
            ckpt_path = a
            break

    if ckpt_path is None:
        ckpt_path = "checkpoints/dyck3_best.pkl"

    fallback_chain = [
        ckpt_path,
        "checkpoints/dyck3_best.pkl",
        "checkpoints/dyck3_final.pkl",
        "checkpoints/final.pkl",
        "baseline/checkpoints/best.pkl",
        "baseline/checkpoints/final.pkl",
    ]
    found = None
    for alt in fallback_chain:
        if os.path.exists(alt):
            found = alt
            break
    if found is None:
        print("ERROR: No checkpoint found. Train first: python dyck_train.py")
        sys.exit(1)
    ckpt_path = found

    print(f"Loading: {ckpt_path}  [{'BASELINE' if BASELINE_MODE else 'SNT v3'}]")
    ckpt = pickle.load(open(ckpt_path, "rb"))
    sc = ckpt["config"]
    model_vocab = getattr(sc, "vocab_size", 23)

    has_pos_params = any("pos_delta" in str(k) for k in jax.tree_util.tree_flatten_with_path(ckpt["params"])[0])
    if not BASELINE_MODE and not has_pos_params:
        print(f"  WARNING: checkpoint lacks pos_delta params — may be from old/different model")

    print(f"  Model vocab: {model_vocab}  Triathlon vocab: {VOCAB_SIZE}")
    remap = build_remap(model_vocab)

    if BASELINE_MODE:
        from baseline.model import StandardDecoder
        config = Config(
            pe_mode="2d_nav", data_mode="context_switch",
            d_model=sc.d_model, num_layers=getattr(sc, "num_layers", 3),
            num_heads=getattr(sc, "num_heads", 2), max_seq_len=sc.max_seq_len,
            position_dim=32, context_dim=8,
            strip_formatting=True, num_threads=4, switch_prob=0.3,
            vocab_size=model_vocab,
            num_train_samples=100, num_val_samples=100, batch_size=16,
            learning_rate=3e-4, seed=42, warmup_steps=10, energy_tax_weight=0.3,
            dim_active_threshold=0.02, growth_phase_ratio=0.15, pruning_phase_ratio=0.50,
        )
        model = StandardDecoder(config)
    else:
        config = Config(
            pe_mode="2d_nav", data_mode="context_switch",
            d_model=sc.d_model, num_layers=getattr(sc, "num_layers", 3),
            num_heads=getattr(sc, "num_heads", 2), max_seq_len=sc.max_seq_len,
            position_dim=sc.position_dim, context_dim=getattr(sc, "context_dim", 8),
            pos_attn_strength=getattr(sc, "pos_attn_strength", 12.0),
            pos_rbf_tau=getattr(sc, "pos_rbf_tau", 1.0),
            strip_formatting=True, num_threads=4, switch_prob=0.3,
            vocab_size=model_vocab,
            num_train_samples=100, num_val_samples=100, batch_size=16,
            learning_rate=3e-4, seed=42, warmup_steps=10, energy_tax_weight=0.3,
            dim_active_threshold=0.02, growth_phase_ratio=0.15, pruning_phase_ratio=0.50,
        )
        model = SNT_V3(config)

    params = ckpt["params"]
    rng = jax.random.PRNGKey(9999)
    tx = optax.adamw(1e-3)
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx, rng=rng)
    n_params = sum(p.size for p in jax.tree.leaves(params))
    MODEL_MAX_LEN = config.max_seq_len
    print(f"  {n_params:,} params  d_model={config.d_model}  L={config.num_layers}  max_len={MODEL_MAX_LEN}")

    gen = TriathlonGenerator(seed=42)
    N_SAMPLES = 100
    batch_size = 16

    os.makedirs("logs", exist_ok=True)
    log_name = f"logs/triathlon_{'baseline' if BASELINE_MODE else 'snt'}.txt"
    with open(log_name, "w", encoding="utf-8") as lf:
        def log(msg):
            print(msg, flush=True)
            lf.write(msg + "\n"); lf.flush()

        label = "BASELINE (Standard Transformer)" if BASELINE_MODE else "SNT v3"
        log("=" * 80)
        log(f"  TRIATHLON — {label}")
        log(f"  Checkpoint: {ckpt_path}  params: {n_params:,}")
        log("=" * 80)
        log(f"  {'Task':<22} {'PPL':>8} {'Acc%':>8}")
        log("-" * 50)

        results = {}
        for task_name, fn_name, kwargs in TASK_REGISTRY:
            fn = getattr(gen, fn_name)
            teval, qeval, meval, _ = create_task_dataset(gen, fn, N_SAMPLES, **kwargs)
            dloss, dcorrect, dtotal = 0, 0, 0
            for start in range(0, N_SAMPLES, batch_size):
                end = min(start + batch_size, N_SAMPLES)
                t_raw = np.array(remap_tokens(teval[start:end], remap))
                t_raw = t_raw[:, :MODEL_MAX_LEN]
                t = jnp.array(t_raw)
                L = t.shape[1]
                if BASELINE_MODE:
                    tl = state.apply_fn({"params": state.params}, t, training=False)
                else:
                    tl, _, _ = state.apply_fn({"params": state.params}, t, training=False)
                mb = meval[start:end, :L]
                m_loss = mb[:, 1:]
                mask_sum = m_loss.sum()
                if mask_sum > 0:
                    dloss += float((optax.softmax_cross_entropy_with_integer_labels(
                        tl[:, :L-1], t[:, 1:L]) * m_loss).sum() / mask_sum)
                dcorrect += compute_accuracy(np.array(tl[:, :L]), np.array(t),
                                              qeval[start:end, :L], mb) * (end - start)
                dtotal += (end - start)
            ppl = np.exp(dloss / max(1, dtotal)); acc = dcorrect / max(1, dtotal) * 100
            results[task_name] = {"ppl": ppl, "acc": acc}
            log(f"  {task_name:<22} {ppl:8.2f} {acc:8.1f}")

        log(f"\n{'='*80}")
        log(f"  DEPTH GENERALIZATION")
        log(f"{'='*80}")
        log(f"  {'Depth':>8}  {'PPL':>8}  {'Acc%':>8}")
        log("-" * 35)

        for task_name, fn_name, kwargs in DEPTH_GENERALIZATION_TASKS:
            fn = getattr(gen, fn_name)
            d_orig = kwargs.get("max_depth", "?")
            de, qe, me, _ = create_task_dataset(gen, fn, min(50, 100), **kwargs)
            dloss, dcorrect, dtotal = 0, 0, 0
            N_eval = min(50, de.shape[0])
            for start in range(0, N_eval, batch_size):
                end = min(start + batch_size, N_eval)
                t_raw = np.array(remap_tokens(de[start:end], remap))
                t_raw = t_raw[:, :MODEL_MAX_LEN]
                t = jnp.array(t_raw)
                L = t.shape[1]
                if BASELINE_MODE:
                    tl = state.apply_fn({"params": state.params}, t, training=False)
                else:
                    tl, _, _ = state.apply_fn({"params": state.params}, t, training=False)
                mb = me[start:end, :L]
                m_loss = mb[:, 1:]
                mask_sum = m_loss.sum()
                if mask_sum > 0:
                    dloss += float((optax.softmax_cross_entropy_with_integer_labels(
                        tl[:, :L-1], t[:, 1:L]) * m_loss).sum() / mask_sum)
                dcorrect += compute_accuracy(np.array(tl[:, :L]), np.array(t),
                                              qe[start:end, :L], mb) * (end - start)
                dtotal += (end - start)
            ppl = np.exp(dloss / max(1, dtotal)); acc = dcorrect / max(1, dtotal) * 100
            bar = "█" * max(1, int(acc / 5))
            log(f"  {str(d_orig):>8}  {ppl:8.2f}  {acc:8.1f}  {bar}")

        cats = {
            "I-Structural":  ["T1-Symmetry", "T2-CrossThread", "T3-DepthJump", "T4-FoggyPath"],
            "II-Topology":   ["T5-ZigZag", "T6-TwinAnchor", "T7-RecursiveBack", "T8-FractalNest"],
            "III-Breaking":  ["T9-StateDrift", "T10-SL-Ultimate"],
            "Authority":     ["A1-Dyck3", "A2-NestedLogic", "A3-PathFinding"],
        }
        log(f"\n  SUMMARY:")
        for cat, tasks in cats.items():
            accs = [results[t]["acc"] for t in tasks if t in results]
            avg_acc = np.mean(accs) if accs else 0
            log(f"    {cat:<16}  avg Acc={avg_acc:5.1f}%")
        all_a = [r["acc"] for r in results.values()]
        log(f"    {'GRAND':<16}  avg Acc={np.mean(all_a):5.1f}%")
        log(f"\n  Report: {log_name}")
        log("  DONE")


if __name__ == "__main__":
    main()
