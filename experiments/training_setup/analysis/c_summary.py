"""
c_summary.py - summary of the scan of the padding constant c on the clean data (scan_c_all.sh).
For each circuit and each c: validation loss and AUC at the best epoch (by validation loss),
mean over the theta seeds, and which c gives the lowest mean loss.

Usage (from the repository root):
  python experiments/training_setup/analysis/c_summary.py
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent                 # experiments/training_setup/analysis/
RES = HERE.parent / "results" / "padding_clean"
PADS = [0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0]

# 1. Read every run: (circuit, c) -> list of (seed, val loss, val AUC) at the best epoch.
runs = {}
for folder in sorted(RES.glob("c*_L1")):
    circuit = int(folder.name[1:3])
    for run in folder.glob("padscan_*"):
        f = run / "results.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        c = r["run_info"]["PAD_CONSTANT"]
        seed = r["run_info"]["THETA_INIT_SEED"]
        if c not in PADS:
            continue                                  # other c of the first scan (0.1, 3, ...)
        best = r["output"]["best_epoch"]
        runs.setdefault((circuit, c), []).append((seed, best["val_loss"], best["val_auc"]))

# 2. One line per circuit: mean val loss for each c (number of seeds in brackets), best c.
circuits = sorted({k[0] for k in runs})
n_best = {c: 0 for c in PADS}
print("Mean validation loss at the best epoch (number of seeds)")
print("circuit " + "".join(f"{'c = ' + format(c, 'g'):>16}" for c in PADS) + "   best c")
for C in circuits:
    means = {}
    cells = ""
    for c in PADS:
        v = runs.get((C, c), [])
        if v:
            means[c] = np.mean([x[1] for x in v])
            cells += f"{means[c]:>12.4f} ({len(v)})"
        else:
            cells += f"{'-':>16}"
    best_c = min(means, key=means.get)
    n_best[best_c] += 1
    print(f"{C:>7} {cells}   {best_c:g}")

# 3. How many circuits each c is the best for.
print("\nNumber of circuits for which each c gives the lowest mean loss:")
for c in PADS:
    print(f"  c = {c:g}: {n_best[c]}")