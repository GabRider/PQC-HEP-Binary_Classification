"""
c_plot.py - plots of the scan of the padding constant c on the clean data (scan_c_all.sh).
C1: one panel per circuit, validation loss at the best epoch vs c (mean of the seeds, bars = min-max).
C2: all circuits, change of the mean validation loss with respect to c = 0, and the mean over circuits.

Usage (from the repository root):
  python experiments/training_setup/analysis/c_plot.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent                 # experiments/training_setup/analysis/
RES = HERE.parent / "results" / "padding_clean"
OUT = HERE.parent / "figures" / "padding_clean"
PADS = [0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0]
C_CHOSEN = 2.0

# 1. Read every run: (circuit, c) -> list of validation losses at the best epoch (one per seed).
loss = {}
for folder in sorted(RES.glob("c*_L1")):
    circuit = int(folder.name[1:3])
    for run in folder.glob("padscan_*"):
        f = run / "results.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        c = r["run_info"]["PAD_CONSTANT"]
        if c in PADS:
            loss.setdefault((circuit, c), []).append(r["output"]["best_epoch"]["val_loss"])
circuits = sorted({k[0] for k in loss})
x = np.array(PADS)
mean = {C: np.array([np.mean(loss[(C, c)]) for c in PADS]) for C in circuits}
low = {C: np.array([np.min(loss[(C, c)]) for c in PADS]) for C in circuits}
high = {C: np.array([np.max(loss[(C, c)]) for c in PADS]) for C in circuits}

OUT.mkdir(parents=True, exist_ok=True)

# 2. C1: one panel per circuit.
fig, axes = plt.subplots(4, 4, figsize=(16, 13))
for ax, C in zip(axes.flat, circuits):
    ax.errorbar(x, mean[C], yerr=[mean[C] - low[C], high[C] - mean[C]],
                fmt="o-", ms=4, capsize=3, color="tab:blue")
    ax.axvline(C_CHOSEN, color="grey", linestyle="--", linewidth=1)
    ax.set_title(f"Circuit {C}")
    ax.set_xlabel("padding constant c")
    ax.set_ylabel("val loss at best epoch")
    ax.grid(alpha=0.2)
for ax in list(axes.flat)[len(circuits):]:
    ax.axis("off")
fig.suptitle("Validation loss vs c (mean of 3 seeds, bars = min-max), clean data, "
             "alpha = 0.03, b = 10 000")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"C1_val_loss_vs_c.{ext}", dpi=200, bbox_inches="tight")

# 3. C2: all circuits, change with respect to c = 0.
fig, ax = plt.subplots(figsize=(9, 6))
cmap = plt.get_cmap("tab20")
diffs = []
for i, C in enumerate(circuits):
    d = mean[C] - mean[C][0]
    diffs.append(d)
    ax.plot(x, d, "o-", ms=3, linewidth=1, color=cmap(i), label=f"circuit {C}")
ax.plot(x, np.mean(diffs, axis=0), "k-", linewidth=3, label="mean over circuits")
ax.axhline(0, color="grey", linewidth=1)
ax.axvline(C_CHOSEN, color="grey", linestyle="--", linewidth=1)
ax.set_xlabel("padding constant c")
ax.set_ylabel("val loss(c) - val loss(c = 0)")
ax.set_title("Change of the validation loss with respect to zero padding (mean of 3 seeds)")
ax.grid(alpha=0.2)
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"C2_delta_val_loss_vs_c.{ext}", dpi=200, bbox_inches="tight")
print(f"Saved in {OUT}")

# 4. C3: mean validation loss of all circuits vs c.
mean_all = np.mean([mean[C] for C in circuits], axis=0)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, mean_all, "o-", color="blue", linewidth=2)
ax.axvline(C_CHOSEN, color="grey", linestyle="--", linewidth=1)
ax.set_xlabel("padding constant c")
ax.set_ylabel("mean val loss at best epoch")
ax.set_title(f"Mean validation loss of the {len(circuits)} circuits vs c (3 seeds each)")
ax.grid(alpha=0.2)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"C3_mean_val_loss_vs_c.{ext}", dpi=200, bbox_inches="tight")