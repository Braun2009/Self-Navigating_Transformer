"""Geometric structure diagnostic — loads saved checkpoint, runs scan, visualizes."""
import os, pickle, random
import jax, jax.numpy as jnp
import numpy as np, optax
from config import Config
from SNT_V3 import TOKEN_SIGNAL_DIM as _TSC, SNT_V3, make_causal_mask
import SNT_V3 as sn
from utils import TrainState

TOK = {"(":0,")":1,"[":2,"]":3,"{":4,"}":5,"*":6,"#":7,"?":8,"!":9,"/":10,"\\":11,"PAD":12}
VOCAB_SIZE = 13; N_TYPES = 6
PAIRS = [(TOK["("],TOK[")"]),(TOK["["],TOK["]"]),(TOK["{"],TOK["}"]),
         (TOK["*"],TOK["#"]),(TOK["?"],TOK["!"]),(TOK["/"],TOK["\\"])]
BATCH_NAMES = {0:"(",2:"[",4:"{",6:"*",8:"?",10:"/",1:")",3:"]",5:"}",7:"#",9:"!",11:"\\"}

class DyckGenerator:
    def __init__(self,seed=42): self.rng=random.Random(seed)
    def generate(self,max_depth=5,length=128):
        stack=[];tokens=[];depth_map={};d=0
        for i in range(length//2-2):
            if not stack or (len(stack)<max_depth and self.rng.random()<0.45):
                t_idx=self.rng.randint(0,N_TYPES-1); tokens.append(PAIRS[t_idx][0]); stack.append(PAIRS[t_idx][1])
                d+=1; depth_map[len(tokens)-1]=d
            else:
                d-=1; tok=stack.pop()
                if len(tokens)<length-2: tokens.append(tok); depth_map[len(tokens)-1]=d
        while stack and len(tokens)<length-2:
            d-=1; tok=stack.pop(); tokens.append(tok); depth_map[len(tokens)-1]=d
        return tokens,depth_map
    def batch(self,n,max_depth=5,length=128): return [self.generate(max_depth,length) for _ in range(n)]

def main():
    import os
    ckpts=["checkpoints/dyck3_best.pkl","checkpoints/best.pkl"]
    ckpt_path=None
    for c in ckpts:
        if os.path.exists(c): ckpt_path=c; break
    if ckpt_path is None: print("No ckpt"); return
    print(f"Load: {ckpt_path}")
    ckpt=pickle.load(open(ckpt_path,"rb")); sc=ckpt["config"]; params=ckpt["params"]
    pos_dim=sc.position_dim; d_model=getattr(sc,"d_model",8)

    # Detect old vs new: old has token_embed, new has token_signal
    has_token_signal = "token_signal" in params
    if not has_token_signal:
        old_embed_dim = params.get("token_embed",{}).get("embedding",np.zeros(1)).shape[-1]
        print(f"  Old checkpoint (token_embed dim={old_embed_dim})")
        sn.TOKEN_SIGNAL_DIM = old_embed_dim
        params_fixed = {k:v for k,v in params.items() if k!="token_embed"}
    else:
        print(f"  New checkpoint (token_signal)")
        params_fixed = params

    config=Config(pe_mode="2d_nav",data_mode="context_switch",
        d_model=d_model,num_layers=getattr(sc,"num_layers",3),num_heads=getattr(sc,"num_heads",2),
        max_seq_len=128,position_dim=pos_dim,context_dim=getattr(sc,"context_dim",32),
        pos_attn_strength=0.0,pos_rbf_tau=1.0,strip_formatting=True,num_threads=4,switch_prob=0.3,
        vocab_size=getattr(sc,"vocab_size",13),num_train_samples=10,num_val_samples=10,batch_size=16,
        learning_rate=1e-3,seed=42,warmup_steps=10,energy_tax_weight=0.0,dim_active_threshold=0.02,
        growth_phase_ratio=0.15,pruning_phase_ratio=0.50)
    model=SNT_V3(config)
    v_init=model.init(jax.random.PRNGKey(9999),jnp.ones((1,128),dtype=jnp.int32),training=False)
    init_p=dict(v_init["params"])
    merged={}
    for k in init_p:
        if k in params_fixed:
            if hasattr(params_fixed[k],'shape') and params_fixed[k].shape==init_p[k].shape:
                merged[k]=params_fixed[k]
            else: merged[k]=init_p[k]
        else: merged[k]=init_p[k]
    if not has_token_signal:
        old_emb=params.get("token_embed",{}).get("embedding")
        if old_emb is not None:
            ts_key="token_signal" if "token_signal" in merged else "token_embed"
            if ts_key in merged and "embedding" in merged[ts_key]:
                if old_emb.shape==merged[ts_key]["embedding"].shape:
                    merged[ts_key]["embedding"]=old_emb

    n_params=sum(p.size for p in jax.tree.leaves(v_init["params"]))
    tx=optax.adamw(1e-3)
    state=TrainState.create(apply_fn=model.apply,params=merged,tx=tx,rng=jax.random.PRNGKey(9999))
    print(f"  pos_dim={pos_dim} d_model={d_model} L={config.num_layers} params={n_params:,}")

    gen=DyckGenerator(seed=7777)
    all_ps=[];all_tokens=[];all_depths=[]
    print("[1] Running model, extracting pos_state...")
    for _ in range(50):
        tokens,depth_map=gen.generate(max_depth=10,length=128)
        L=min(len(tokens),128)
        t_arr=np.full((1,128),TOK["PAD"],dtype=np.int32); t_arr[0,:L]=tokens[:L]
        _,_,ps=state.apply_fn({"params":state.params},jnp.array(t_arr),training=False)
        ps_np=np.array(ps)[0]
        for i in range(L):
            all_ps.append(ps_np[i]); all_tokens.append(tokens[i]); all_depths.append(depth_map.get(i,-1))
    all_ps=np.array(all_ps); all_tokens=np.array(all_tokens); all_depths=np.array(all_depths)
    valid=all_depths>=0; ps=all_ps[valid]; toks=all_tokens[valid]; depths=all_depths[valid]
    print(f"  {len(ps)} valid states\n")

    # PCA
    print("[2] PCA...")
    mean=ps.mean(axis=0); ps_c=ps-mean; U,S,Vt=np.linalg.svd(ps_c,full_matrices=False)
    pc=ps_c@Vt[:3].T; explained=S**2/(S**2).sum()

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(18,5))
    colors=plt.cm.tab10(np.linspace(0,1,13))
    for tok_id in sorted(set(int(t) for t in toks)):
        mask=toks==tok_id
        if mask.sum()<3: continue
        label=BATCH_NAMES.get(tok_id,str(tok_id))
        axes[0].scatter(pc[mask,0],pc[mask,1],s=3,alpha=0.5,color=colors[tok_id],label=label)
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
    axes[0].set_title("PCA: pos_state by bracket type"); axes[0].legend(markerscale=3,fontsize=7,ncol=2)
    scat=axes[1].scatter(pc[:,0],pc[:,1],s=3,alpha=0.5,c=depths,cmap="viridis")
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
    axes[1].set_title("PCA: pos_state by depth"); plt.colorbar(scat,ax=axes[1],label="depth")
    axes[2].bar(range(10),explained[:10])
    axes[2].set_xlabel("PC"); axes[2].set_ylabel("Var")
    axes[2].set_title(f"PC1={explained[0]:.2%} PC2={explained[1]:.2%} PC3={explained[2]:.2%}")
    plt.tight_layout(); os.makedirs("diagnostics",exist_ok=True)
    plt.savefig("diagnostics/pos_state_pca.png",dpi=120)
    print("  -> diagnostics/pos_state_pca.png\n")

    # Depth correlation
    print("[3] Depth correlation per dimension...")
    corr_depth=np.zeros(pos_dim)
    for d in range(pos_dim): corr_depth[d]=np.corrcoef(ps[:,d],depths)[0,1]
    top5=np.argsort(np.abs(corr_depth))[-5:][::-1]
    for i in top5: print(f"    dim {i}: r={corr_depth[i]:+.4f}")

    # Clustering
    print("\n[4] Clustering...")
    type_groups={}; OPEN_TOKS_={0,2,4,6,8,10}; CLOSE_TOKS_={1,3,5,7,9,11}
    for tok_id in sorted(set(int(t) for t in toks)):
        mask=toks==tok_id
        if mask.sum()>=3: type_groups[tok_id]=ps[mask]
    intra=[]; inter=[]
    for t,g in type_groups.items():
        if len(g)<5: continue
        dmat=np.linalg.norm(g[:,None]-g[None],axis=-1); n=len(g); intra.append(dmat[np.triu_indices(n,k=1)].mean())
    keys=list(type_groups.keys())
    for i in range(len(keys)):
        for j in range(i+1,len(keys)):
            ga=type_groups[keys[i]]; gb=type_groups[keys[j]]
            inter.append(np.linalg.norm(ga[:,None]-gb[None],axis=-1).mean())
    intra_m=np.mean(intra) if intra else 0; inter_m=np.mean(inter) if inter else 0
    ratio=inter_m/(intra_m+1e-8)
    print(f"  Intra-type dist: {intra_m:.4f}  Inter-type dist: {inter_m:.4f}  Ratio: {ratio:.2f}")

    # OPEN vs CLOSE
    print("\n[5] OPEN vs CLOSE...")
    open_mask=np.isin(toks,list(OPEN_TOKS_)); close_mask=np.isin(toks,list(CLOSE_TOKS_))
    oc=ps[open_mask].mean(axis=0); cc=ps[close_mask].mean(axis=0)
    oc_dist=np.linalg.norm(oc-cc)
    os=np.linalg.norm(ps[open_mask]-oc,axis=-1).mean(); cs=np.linalg.norm(ps[close_mask]-cc,axis=-1).mean()
    print(f"  Open⇔Close: {oc_dist:.4f}  spread: open={os:.4f} close={cs:.4f}  sep={oc_dist/((os+cs)/2):.2f}")

    # Summary
    print("\n"+"="*60+"\n  DIAGNOSIS\n"+"="*60)
    for f in [
        f"{'✓' if ratio>1.3 else '~' if ratio>1.05 else '✗'} Bracket types: {'DISTINCT' if ratio>1.3 else 'WEAK' if ratio>1.05 else 'NOT clustered'}",
        f"{'✓' if oc_dist/((os+cs)/2)>1.3 else '~'}: OPEN/CLOSE: {'well' if oc_dist/((os+cs)/2)>1.3 else 'weakly'} separated",
        f"{'✓' if abs(corr_depth[top5[0]])>0.3 else '~'}: Depth encoded: dim{top5[0]} r={corr_depth[top5[0]]:+.3f}",
        f"{'✗ COLLAPSED' if explained[0]>0.5 else '✓ MULTI-DIM'}: PC1={explained[0]:.1%} variance",
    ]: print(f"  {f}")
    print(f"\n  -> diagnostics/pos_state_pca.png\n  DONE")

if __name__=="__main__": main()
