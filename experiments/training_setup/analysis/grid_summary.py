"""
grid_summary.py - summary tables of the alpha x b grid (100,000 events, 3 theta seeds).

Reads results.json and history.csv in every run folder of
experiments/training_setup/results/grid[_<scaling><suffix>]/c<circuit>_L<layers>/ and writes two tables in the same folder:
  grid_runs.csv     one line per run (72 lines)
  grid_configs.csv  one line per (alpha, b): mean, min and max over the theta seeds (24 lines),
                    sorted by mean validation loss

Usage (from anywhere):  python experiments/training_setup/analysis/grid_summary.py [circuit layers scaling suffix], e.g. 6 1 minmax _clean_pad2
"""

import json
import csv
from pathlib import Path
import numpy as np
import sys

# --- Paths ---------------------------------------------------------------------------
HERE = Path(__file__).parent                          # experiments/training_setup/analysis/
CIRCUIT = int(sys.argv[1]) if len(sys.argv) > 1 else 6
LAYERS  = int(sys.argv[2]) if len(sys.argv) > 2 else 1
SCALING = sys.argv[3] if len(sys.argv) > 3 else "zscore"
SUFFIX  = sys.argv[4] if len(sys.argv) > 4 else ""    # e.g. "_clean_pad2" for grid_minmax_clean_pad2/
GRID = "grid" if SCALING == "zscore" else f"grid_{SCALING}{SUFFIX}"   # grid/, grid_minmax/ or grid_minmax_clean_pad2/
NAME = f"c{CIRCUIT:02d}_L{LAYERS}"                    # e.g. c06_L1
RUNS = HERE.parent / "results" / GRID / NAME          # the 72 run folders, and the two tables


# circuit evaluations per event for one gradient: 1 + 2 x (single rotations) + 4 x (controlled rotations)
N_SHIFTED = {(6, 1): 81, (2, 1): 17, (4, 1): 29, (5, 1): 81, (7, 1): 45, (8, 1): 45,
             (10, 1): 17, (11, 1): 25, (12, 1): 25, (13, 1): 49, (14, 1): 49,
             (15, 1): 17, (17, 1): 29, (19, 1): 33}[(CIRCUIT, LAYERS)]

# --- One line per run ----------------------------------------------------------------
rows = []
for folder in sorted(RUNS.glob("grid_hybrid_*")):
    info = json.loads((folder / "results.json").read_text())
    run  = info["run_info"]
    best = info["output"]["best_epoch"]
    with open(folder / "history.csv") as f:
        hist = list(csv.DictReader(f))
    val_loss = np.array([float(h["val_loss"]) for h in hist])

    n_events = run["n_events_used"]
    batch    = run["BATCH_SIZE"]
    alpha    = run["ALPHA"]
    n_epochs = run["N_ITER"]
    steps_ep = n_events // batch
    e_best   = best["epoch"]

    rows.append({
        "alpha"                 : alpha,
        "batch"                 : batch,
        "seed"                  : run["THETA_INIT_SEED"],
        "steps_per_epoch"       : steps_ep,
        "best_epoch"            : e_best,
        "steps_to_best"         : e_best * steps_ep,
        "circuit_evals_to_best" : N_SHIFTED * n_events * e_best,
        "budget_rad"            : alpha * n_epochs * steps_ep,
        "val_loss_best"         : best["val_loss"],
        "val_auc_best"          : best["val_auc"],
        "train_loss_best"       : float(hist[e_best]["train_loss"]),
        "val_loss_change_last10": val_loss[-1] - val_loss[-11],
    })

keys = {(r["alpha"], r["batch"], r["seed"]) for r in rows}
if len(rows) != 72 or len(keys) != 72:
    print(f"Warning: {len(rows)} runs found, {len(keys)} different (alpha, b, seed). Expected 72.")

with open(RUNS / "grid_runs.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# --- One line per (alpha, b) ---------------------------------------------------------
configs = []
for alpha, batch in sorted({(r["alpha"], r["batch"]) for r in rows}):
    group = [r for r in rows if r["alpha"] == alpha and r["batch"] == batch]
    loss  = np.array([r["val_loss_best"] for r in group])
    auc   = np.array([r["val_auc_best"]  for r in group])
    configs.append({
        "alpha"             : alpha,
        "batch"             : batch,
        "n_seeds"           : len(group),
        "val_loss_mean"     : loss.mean(),
        "val_loss_min"      : loss.min(),
        "val_loss_max"      : loss.max(),
        "val_auc_mean"      : auc.mean(),
        "best_epochs"       : " ".join(str(r["best_epoch"]) for r in group),
        "steps_to_best_mean": np.mean([r["steps_to_best"] for r in group]),
        "evals_to_best_mean": np.mean([r["circuit_evals_to_best"] for r in group]),
        "budget_rad"        : group[0]["budget_rad"],
    })
configs.sort(key=lambda c: c["val_loss_mean"])

with open(RUNS / "grid_configs.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=configs[0].keys())
    writer.writeheader()
    writer.writerows(configs)

print(f"{len(rows)} runs, {len(configs)} configurations. Best 8 (mean validation loss over the seeds):")
for c in configs[:8]:
    print(f"  alpha = {c['alpha']:<6} b = {c['batch']:>5} : val loss {c['val_loss_mean']:.4f} "
          f"[{c['val_loss_min']:.4f}, {c['val_loss_max']:.4f}], AUC {c['val_auc_mean']:.4f}, "
          f"best epochs {c['best_epochs']}")
print(f"Tables saved in {RUNS}/")