"""
select_seeds.py - choice of the theta seed for each circuit, at a fixed (alpha, b).

For each circuit, reads results/grid/c<circuit>_L<layers>/grid_runs.csv (written by grid_summary.py),
keeps the runs at the given alpha and batch size (one per theta seed) and selects the seed with the
lowest validation loss at the best epoch. If two seeds have exactly the same loss, the smaller seed
number is taken. Writes results/grid/seed_selection_L<layers>_a<alpha>_b<batch>.csv.

Usage (from anywhere):  python experiments/training_setup/analysis/select_seeds.py [alpha batch layers]
Without arguments: alpha = 0.03, b = 10000, L = 1 (15 rad with 100,000 events and 50 epochs).
"""

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# --- Settings ------------------------------------------------------------------------
ALPHA  = float(sys.argv[1]) if len(sys.argv) > 1 else 0.03
BATCH  = int(sys.argv[2])   if len(sys.argv) > 2 else 10000
LAYERS = int(sys.argv[3])   if len(sys.argv) > 3 else 1
CIRCUITS = [2, 4, 5, 6, 7, 8, 10, 11, 13, 14, 15, 17, 19]   # retained circuits

# --- Paths ---------------------------------------------------------------------------
HERE = Path(__file__).parent                          # experiments/training_setup/analysis/
GRID = HERE.parent / "results" / "grid"               # one folder per circuit: c<circuit>_L<layers>/
OUT  = GRID / f"seed_selection_L{LAYERS}_a{ALPHA}_b{BATCH}.csv"

FIG  = HERE.parent / "figures" / "grid"               # figures of the seed choice
NAME = f"seed_selection_L{LAYERS}_a{ALPHA}_b{BATCH}"




# --- One line per (circuit, seed) at the chosen (alpha, b) ------------------------------
rows = []
for c in CIRCUITS:
    table = GRID / f"c{c:02d}_L{LAYERS}" / "grid_runs.csv"
    if not table.exists():
        print(f"circuit {c:>2}: {table} not found, run grid_summary.py {c} {LAYERS} first")
        continue
    with open(table) as f:
        runs = [r for r in csv.DictReader(f)
                if float(r["alpha"]) == ALPHA and int(r["batch"]) == BATCH]
    if not runs:
        print(f"circuit {c:>2}: no run at alpha = {ALPHA}, b = {BATCH}")
        continue

    # lowest validation loss first; for an exact tie, the smaller seed number first
    runs.sort(key=lambda r: (float(r["val_loss_best"]), int(r["seed"])))
    best_loss = float(runs[0]["val_loss_best"])

    for rank, r in enumerate(runs):
        rows.append({
            "circuit"      : c,
            "layers"       : LAYERS,
            "alpha"        : ALPHA,
            "batch"        : BATCH,
            "budget_rad"   : float(r["budget_rad"]),
            "seed"         : int(r["seed"]),
            "val_loss_best": float(r["val_loss_best"]),
            "val_auc_best" : float(r["val_auc_best"]),
            "best_epoch"   : int(r["best_epoch"]),
            "diff_to_best" : float(r["val_loss_best"]) - best_loss,
            "selected"     : int(rank == 0),
        })


# --- Table ---------------------------------------------------------------------------
with open(OUT, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"Table saved: {OUT}\n")

# --- Summary in the terminal ---------------------------------------------------------
print(f"alpha = {ALPHA}, b = {BATCH}, L = {LAYERS}  ({rows[0]['budget_rad']:g} rad)")
print("circuit  seed  val loss   val AUC  best epoch  | other seeds (diff. to best)")
for c in CIRCUITS:
    lines = [r for r in rows if r["circuit"] == c]
    if not lines:
        continue
    s, others = lines[0], lines[1:]
    tie = "  (tie)" if any(o["diff_to_best"] == 0 for o in others) else ""
    text = ", ".join(f"seed {o['seed']}: +{o['diff_to_best']:.4f}" for o in others)
    print(f"{c:>7}  {s['seed']:>4}  {s['val_loss_best']:.4f}   {s['val_auc_best']:.3f}"
          f"  {s['best_epoch']:>10}  | {text}{tie}")


# =====================================================================================
# Heatmap seed x circuit: selected seed in green, the others in red
# =====================================================================================
GREEN, RED = "#a8e0b2", "#f6b3b3"
INK, MUTED = "#0b0b0b", "#52514e"

done  = [c for c in CIRCUITS if any(r["circuit"] == c for r in rows)]   # circuits found
SEEDS = sorted({r["seed"] for r in rows})
value = {(r["circuit"], r["seed"]): r for r in rows}                    # (circuit, seed) -> line
title = f"α = {ALPHA}, b = {BATCH}, L = {LAYERS} ({rows[0]['budget_rad']:g} rad)"

fig, ax = plt.subplots(figsize=(10, 2.9))
for i, s in enumerate(SEEDS):
    for j, c in enumerate(done):
        r = value[(c, s)]
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                               facecolor=GREEN if r["selected"] else RED,
                               edgecolor="white", linewidth=2))
        second = "best" if r["selected"] else f"+{r['diff_to_best']:.0e}"
        ax.text(j, i, f"{r['val_loss_best']:.4f}\n{second}",
                ha="center", va="center", fontsize=7, color=INK)
ax.set_xlim(-0.5, len(done) - 0.5)
ax.set_ylim(len(SEEDS) - 0.5, -0.5)                   # seed 1 at the top
ax.set_xticks(np.arange(len(done)), [str(c) for c in done])
ax.set_yticks(range(len(SEEDS)), [f"seed {s}" for s in SEEDS])
ax.tick_params(length=0, colors=MUTED)
ax.set_xlabel("circuit")
for side in ax.spines.values():
    side.set_visible(False)
ax.set_title(f"Validation loss at the best epoch, {title}: selected seed in green", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / f"{NAME}_heatmap.pdf", bbox_inches="tight")
fig.savefig(FIG / f"{NAME}_heatmap.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Figure saved: {NAME}_heatmap")
