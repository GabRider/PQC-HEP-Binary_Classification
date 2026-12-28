"""
plot_norm_distributions.py - distributions of the event length ||x|| for signal and
background, after min-max scaling and before the L2 normalisation of the state.

With zero padding the state is x/||x||, so ||x|| is lost; constant padding keeps it.
This plot shows whether ||x|| differs between signal and background.

Usage (from the repository root):
  python experiments/training_setup/analysis/plot_norm_distributions.py <run folder with results.json>
The run gives the training min and max (min-max scaling); all training events are used.
"""
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA = REPO / "data"
OUT = HERE.parent / "figures" / "padding"

info = json.loads((Path(sys.argv[1]) / "results.json").read_text())["run_info"]
feat_min = np.array(info["feature_min"])
feat_max = np.array(info["feature_max"])

def read_features(path):
    rows = []
    for line in open(path):
        cols = line.strip().split(",")
        try:
            rows.append([float(v) for v in cols[:12]])
        except ValueError:
            continue                                  # header or malformed line
    return np.array(rows)

def lengths(path):
    x = read_features(path)
    x = 2.0 * (x - feat_min) / (feat_max - feat_min) - 1.0   # min-max to [-1, 1]
    return np.linalg.norm(x, axis=1)

norm_s = lengths(DATA / "train_sig.csv")
norm_b = lengths(DATA / "train_bkg.csv")

fig, ax = plt.subplots(figsize=(7.2, 5.0))
bins = np.linspace(min(norm_s.min(), norm_b.min()), max(norm_s.max(), norm_b.max()), 80)
ax.hist(norm_s, bins=bins, density=True, histtype="step", linewidth=2, color="tab:blue",
        label=f"Signal ({len(norm_s)} events, median {np.median(norm_s):.3f})")
ax.hist(norm_b, bins=bins, density=True, histtype="step", linewidth=2, color="tab:orange",
        label=f"Background ({len(norm_b)} events, median {np.median(norm_b):.3f})")
ax.set_xlabel(r"$\|x\|$ after min-max scaling (before L2 normalisation)")
ax.set_ylabel("Normalised number of events")
ax.set_title("Event length, signal vs background (training events)")
ax.legend()
ax.grid(alpha=0.2)

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"norm_signal_vs_background.{ext}", dpi=200, bbox_inches="tight")
print(f"signal:     median {np.median(norm_s):.3f}, 10% {np.percentile(norm_s, 10):.3f}, 90% {np.percentile(norm_s, 90):.3f}")
print(f"background: median {np.median(norm_b):.3f}, 10% {np.percentile(norm_b, 10):.3f}, 90% {np.percentile(norm_b, 90):.3f}")
print(f"saved in {OUT}")
