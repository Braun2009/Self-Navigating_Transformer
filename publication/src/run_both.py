"""Train + Evaluate BOTH SNT v3 and Standard Transformer on all 13 triathlon tasks.

Each task: train 10 epochs → test in-distribution → test depth generalization.
Output:
    checkpoints_triathlon/snt/T1-Symmetry.pkl ...   logs_triathlon/snt/T1-Symmetry.txt ...
    checkpoints_triathlon/baseline/T1-Symmetry.pkl ...  logs_triathlon/baseline/...

After training, a summary comparison is printed.
"""
import subprocess, sys, os, glob

print("=" * 70)
print("  TRIATHLON — TRAIN + EVAL (SNT v3 vs BASELINE)")
print("=" * 70)

# Train
for label, flag in [("SNT v3", ""), ("BASELINE", "--baseline")]:
    print(f"\n{'#'*70}")
    print(f"#  {label}")
    print(f"{'#'*70}")
    extra = [flag] if flag else []
    subprocess.run([sys.executable, "train_triathlon.py", "all"] + extra, check=False)

# Collect results
print(f"\n{'='*70}")
print(f"  COMPARISON")
print(f"{'='*70}")
print(f"  {'Task':<22} {'SNT Acc%':>9} {'Base Acc%':>9}  {'Winner'}")
print(f"  {'-'*22} {'-'*9} {'-'*9}  {'-'*10}")

for fname in sorted(glob.glob("logs_triathlon/snt/*.txt")):
    task_name = os.path.basename(fname).replace(".txt", "")
    snt_log = f"logs_triathlon/snt/{task_name}.txt"
    base_log = f"logs_triathlon/baseline/{task_name}.txt"
    snt_acc = base_acc = None
    if os.path.exists(snt_log):
        for line in open(snt_log, encoding="utf-8"):
            if "D=train" in line and "Acc=" in line:
                snt_acc = float(line.split("Acc=")[1].split("%")[0])
                break
    if os.path.exists(base_log):
        for line in open(base_log, encoding="utf-8"):
            if "D=train" in line and "Acc=" in line:
                base_acc = float(line.split("Acc=")[1].split("%")[0])
                break
    if snt_acc is not None and base_acc is not None:
        winner = "SNT" if snt_acc > base_acc else ("BASE" if base_acc > snt_acc else "TIE")
        print(f"  {task_name:<22} {snt_acc:8.1f}% {base_acc:8.1f}%  {winner}")

print(f"\n  DONE")
