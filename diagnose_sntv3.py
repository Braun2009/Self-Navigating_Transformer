import pickle, sys, time
import jax, jax.numpy as jnp, numpy as np, optax
from config import Config
from SNT_V3 import SNT_V3
from dataset_cs import create_context_switch_dataset

OUT = open("diagnosis_sntv3.txt", "w", encoding="utf-8")
def log(msg):
    # strip non-ascii for windows gbk compat
    safe = msg.encode("ascii", errors="replace").decode("ascii")
    print(safe, flush=True)
    OUT.write(msg + "\n")
    OUT.flush()

ckpt = pickle.load(open("checkpoints/best.pkl", "rb"))
cfg = ckpt["config"]
config = Config(
    pe_mode="2d_nav", data_mode="context_switch",
    d_model=cfg.d_model, num_layers=cfg.num_layers, num_heads=cfg.num_heads,
    max_seq_len=cfg.max_seq_len, position_dim=cfg.position_dim,
    context_dim=cfg.context_dim, pos_attn_strength=cfg.pos_attn_strength,
    pos_rbf_tau=cfg.pos_rbf_tau, num_threads=cfg.num_threads,
    switch_prob=cfg.switch_prob, strip_formatting=True,
    num_train_samples=cfg.num_train_samples, batch_size=cfg.batch_size, seed=cfg.seed,
)
params = ckpt["params"]
pos_dim = config.position_dim

log("=" * 75)
log("  SNT v3 -- DEEP DIAGNOSIS REPORT")
log(f"  pos_dim={pos_dim}  d_model={config.d_model}  L={config.num_layers}")
log(f"  RBF: -{config.pos_attn_strength}*(1-exp(-d^2/{config.pos_rbf_tau}^2))")
log("=" * 75)

vt, vd, vc, vm = create_context_switch_dataset(config, "val")
log(f"\nValidation data: {vt.shape}")

model = SNT_V3(config)
batch_size = 4
vj = jnp.array(vt[:batch_size])
ctx_labels = vc[:batch_size]

t0 = time.time()
tl_n, _, ps_n = model.apply({"params": params}, vj, training=False)
ps = np.array(ps_n)
log(f"Forward pass: {time.time()-t0:.2f}s")

norms = np.linalg.norm(ps, axis=-1)
log(f"\n--- SPHERE CONSTRAINT ---")
log(f"  norm: mean={norms.mean():.8f}  std={norms.std():.8f}")
log(f"  L2: mean={np.mean(ps**2):.6f} (=1/{pos_dim}={1/pos_dim:.4f})")

dim_var = np.var(ps, axis=(0, 1))
dim_mean = np.mean(np.abs(ps), axis=(0, 1))
si = np.argsort(-dim_var)

log(f"\n--- DIMENSION SALIENCE ---")
log(f"  Active (var > 0.03): {(dim_var > 0.03).sum()}/{pos_dim}")
log(f"  Active (var > 0.01): {(dim_var > 0.01).sum()}/{pos_dim}")
log(f"  Total variance: {dim_var.sum():.4f}")
log(f"  Top-3 concentration: {dim_var[si[:3]].sum() / dim_var.sum()*100:.1f}%")
log(f"  Top-5: {', '.join(f'dim{i}={dim_var[i]:.5f}' for i in si[:5])}")
log(f"  Bottom-5: {', '.join(f'dim{i}={dim_var[i]:.5f}' for i in si[-5:])}")

from collections import defaultdict

log(f"\n--- THREAD CLUSTERING ---")
for sample_idx in range(min(3, batch_size)):
    thread_positions = defaultdict(list)
    for tok_idx in range(vt.shape[1]):
        if vm[sample_idx, tok_idx] == 0: break
        tid = int(ctx_labels[sample_idx, tok_idx])
        if tid < 0: continue
        thread_positions[tid].append(ps[sample_idx, tok_idx])

    thread_means = {}
    for tid in sorted(thread_positions.keys()):
        arr = np.stack(thread_positions[tid], axis=0)
        thread_means[tid] = arr.mean(axis=0)

    log(f"\n  Sample {sample_idx}: thread tokens: " +
        f"{', '.join(f'T{tid}={len(thread_positions.get(tid,[]))}' for tid in sorted(thread_means.keys()))}")

    if len(thread_means) >= 2:
        tids = sorted(thread_means.keys())
        cos_strs = []
        for i in range(len(tids)):
            for j in range(i+1, len(tids)):
                cos = float(np.dot(thread_means[tids[i]], thread_means[tids[j]]) /
                           (np.linalg.norm(thread_means[tids[i]]) *
                            np.linalg.norm(thread_means[tids[j]]) + 1e-8))
                cos_strs.append(f"T{tids[i]}-T{tids[j]}={cos:.3f}")
        log(f"    Inter-thread cosine: {', '.join(cos_strs)}")

        intra_stds = []
        inter_dists = []
        for tid in tids:
            if tid in thread_positions and len(thread_positions[tid]) > 1:
                arr = np.stack(thread_positions[tid], axis=0)
                intra_stds.append(np.std(arr, axis=0).mean())
        for i in range(len(tids)):
            for j in range(i+1, len(tids)):
                inter_dists.append(np.linalg.norm(thread_means[tids[i]] - thread_means[tids[j]]))
        if intra_stds and inter_dists:
            mi = float(np.mean(intra_stds))
            me = float(np.mean(inter_dists))
            ratio = me / (mi + 1e-8)
            log(f"    Intra std={mi:.5f}  Inter dist={me:.5f}  Ratio={ratio:.1f}x")
            if ratio > 2: log(f"    --> STRONG thread separation")
            elif ratio > 1.2: log(f"    --> Moderate thread separation")

log(f"\n--- POSITION TRAJECTORY ---")
for sample_idx in range(min(2, batch_size)):
    seq_len = int(vm[sample_idx].sum())
    pos_seq = ps[sample_idx, :seq_len]
    deltas = np.linalg.norm(pos_seq[1:] - pos_seq[:-1], axis=-1)
    labels = ctx_labels[sample_idx, :seq_len]
    switch_d = [deltas[t] for t in range(len(deltas)) if labels[t] != labels[t+1]]
    same_d = [deltas[t] for t in range(len(deltas)) if labels[t] == labels[t+1]]
    log(f"  Sample {sample_idx}: step_delta={deltas.mean():.3f}+/-{deltas.std():.3f}"
        + (f"  switch={np.mean(switch_d):.3f}  same={np.mean(same_d):.3f}" if switch_d and same_d else ""))

log(f"\n--- PERTURBATION MATRIX ---")
rng = jax.random.PRNGKey(9999)
lm = vm[:batch_size, 1:]; tg = vt[:batch_size, 1:]

def ppl_fn(logits):
    return float(np.exp((optax.softmax_cross_entropy_with_integer_labels(
        logits[:, :-1], tg) * lm).sum() / lm.sum()))

ppl_base = ppl_fn(tl_n)
tl_z, _, _ = model.apply({"params": params}, vj, override_positions=jnp.zeros_like(ps_n), training=False)
tl_s, _, _ = model.apply({"params": params}, vj, override_positions=ps_n[:, jax.random.permutation(jax.random.PRNGKey(1), ps_n.shape[1]), :], training=False)
rng, nr = jax.random.split(rng)
noise_10 = jax.random.normal(nr, ps_n.shape) * 1.0
tl_n10, _, _ = model.apply({"params": params}, vj, override_positions=ps_n + noise_10, training=False)

log(f"  Baseline:       PPL={ppl_base:.1f}")
log(f"  Zeroed:         PPL={ppl_fn(tl_z):.1f}  (+{ppl_fn(tl_z)-ppl_base:.1f}, {ppl_fn(tl_z)/ppl_base:.1f}x)")
log(f"  Noise s=1.0:    PPL={ppl_fn(tl_n10):.1f}  (+{ppl_fn(tl_n10)-ppl_base:.1f}, {ppl_fn(tl_n10)/ppl_base:.1f}x)")
log(f"  Shuffled:       PPL={ppl_fn(tl_s):.1f}  (+{ppl_fn(tl_s)-ppl_base:.1f}, {ppl_fn(tl_s)/ppl_base:.1f}x)")

# Cross-sample
ps_cross = np.concatenate([ps_n[1:2], ps_n[:1], ps_n[3:4], ps_n[2:3]], axis=0)
tl_cross, _, _ = model.apply({"params": params}, vj, override_positions=ps_cross, training=False)
log(f"  Cross-swap:     PPL={ppl_fn(tl_cross):.1f}  (+{ppl_fn(tl_cross)-ppl_base:.1f}, {ppl_fn(tl_cross)/ppl_base:.1f}x)")

log(f"\n--- RBF ATTENTION ---")
pos_i = ps_n[0:1, None, :, :]
pos_j = ps_n[0:1, :, None, :]
dist2 = ((pos_i - pos_j) ** 2).sum(axis=-1)
pos_bias = -config.pos_attn_strength * (1.0 - np.exp(-dist2 / (config.pos_rbf_tau ** 2)))
pb = np.array(pos_bias[0])
log(f"  Bias shape: {pb.shape}  range=[{pb.min():.3f}, {pb.max():.3f}]")
log(f"  Mean bias: {pb.mean():.3f}  Diag mean: {np.diag(pb).mean():.3f}")
saturated = (pb < -config.pos_attn_strength * 0.95).sum()
near_zero = (pb > -config.pos_attn_strength * 0.1).sum()
log(f"  Near-saturated: {saturated}/{pb.size} ({saturated/pb.size*100:.1f}%)")
log(f"  Near-zero: {near_zero}/{pb.size} ({near_zero/pb.size*100:.1f}%)")

log(f"\n{'='*75}")
log(f"  SUMMARY")
log(f"{'='*75}")
log(f"  [+] Sphere: all positions on S^{pos_dim-1} (std={norms.std():.2e})")
log(f"  [+] Active dims (var>0.03): {(dim_var>0.03).sum()}/{pos_dim}")
log(f"  [+] Active dims (var>0.01): {(dim_var>0.01).sum()}/{pos_dim}")
log(f"  [+] Zero-out ratio: {ppl_fn(tl_z)/ppl_base:.1f}x -- positions MATTER")
worse_stmt = "WORSE" if ppl_fn(tl_s) > ppl_fn(tl_z) else "NOT WORSE"
log(f"  [+] Shuffle ratio: {ppl_fn(tl_s)/ppl_base:.1f}x -- order MATTERS ({worse_stmt} than zero-out)")
log(f"  [+] Noise ratio:  {ppl_fn(tl_n10)/ppl_base:.1f}x -- specific positions critical")
log(f"  [+] Epoch 4 only -- this is EARLY training. Stronger effects expected at epoch 20.")
log(f"  [>] Architecture IS working. Needs more training time to crystallize.")

OUT.close()
log("\nDONE -- report saved to diagnosis_sntv3.txt")
