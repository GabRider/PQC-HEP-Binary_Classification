"""
plot_feature_distributions.py - distributions of the 12 features after min-max scaling,
for signal and background, and two numbers summarising where the data lie:
  - offset of the mean from the origin: norm of the vector of the 12 means;
  - total spread: square root of the sum of the 12 variances.
With zero padding, f(x) = f(-x): this only matters if the data are centred on 0.

Usage (from the repository root):
  python experiments/training_setup/analysis/plot_feature_distributions.py
All events of train_sig.csv and train_bkg.csv are used; the min and max of the
min-max scaling are computed on these same events.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import sys

HERE = Path(__file__).resolve().parent                 # experiments/training_setup/analysis/
REPO = HERE.parents[2]                                 # repository root
SUB = sys.argv[1] if len(sys.argv) > 1 else ""        # "" = original data, "clean" = data/clean/
DATA = REPO / "data" / SUB
TAG = f"_{SUB}" if SUB else ""                        # added to the file names
OUT = HERE.parent / "figures" / "padding"

FEATURES = ["Q(l)", "pT(l)", "eta(l)", "MET", "MT", "N(jet)",
            "pT(jet1)", "HT", "N(b-loose)", "pT(jet b)", "CSV(jet b)", "dR(l, jet b)"]

# 1. Training events (first 12 columns = features), raw values.
def read_raw(path):
    rows = []
    for line in open(path):
        cols = line.strip().split(",")
        try:
            rows.append([float(v) for v in cols[:12]])
        except ValueError:
            continue                                  # header or malformed line
    return np.array(rows)

raw_s = read_raw(DATA / "train_sig.csv")
raw_b = read_raw(DATA / "train_bkg.csv")

# 2. Min and max over all these events, then scaling to [-1, 1].
raw_all = np.vstack([raw_s, raw_b])
feat_min = raw_all.min(axis=0)
feat_max = raw_all.max(axis=0)

def minmax(x):
    return 2.0 * (x - feat_min) / (feat_max - feat_min) - 1.0

x_s = minmax(raw_s)
x_b = minmax(raw_b)
x_all = np.vstack([x_s, x_b])

# 3. One histogram per feature: signal and background, as a percentage of events per bin.
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
bins = np.linspace(-1, 1, 41)                         # 40 bins over [-1, 1]
for i, ax in enumerate(axes.flat):
    ax.hist(x_s[:, i], bins=bins, weights=np.full(len(x_s), 100 / len(x_s)),
            histtype="step", linewidth=1.5, color="tab:blue", label="Signal")
    ax.hist(x_b[:, i], bins=bins, weights=np.full(len(x_b), 100 / len(x_b)),
            histtype="step", linewidth=1.5, color="tab:orange", label="Background")
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_title(f"{FEATURES[i]} (mean {x_all[:, i].mean():.2f})")
    ax.set_xlabel("value after min-max")
    ax.set_ylabel("events per bin (%)")
    ax.grid(alpha=0.2)
axes.flat[0].legend()
fig.suptitle(f"Features after min-max scaling (training events{', ' + SUB if SUB else ''})")
fig.tight_layout()

# 4. Where the data lie: offset of the mean from the origin, and total spread.
offset = np.linalg.norm(x_all.mean(axis=0))           # norm of the vector of the 12 means
spread = np.sqrt(x_all.var(axis=0).sum())             # square root of the sum of the 12 variances
print("Means after min-max:", np.round(x_all.mean(axis=0), 3))
print(f"Offset of the mean from the origin: {offset:.3f}")
print(f"Total spread around the mean:       {spread:.3f}")

# 5. Save.
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
        fig.savefig(OUT / f"feature_distributions{TAG}.{ext}", dpi=200, bbox_inches="tight")
print(f"Saved in {OUT}")