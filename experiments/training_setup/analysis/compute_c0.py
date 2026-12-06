"""
compute_c0.py - typical length c0 of a min-max scaled event, used to read the
constant padding value c as c/c0 (Aron's note: the best c is near c0).

c0 = median over the training events of ||x||, where x are the 12 features after
min-max scaling to [-1, 1] with the training min and max of a min-max run.

Usage (from the repository root):
  python experiments/training_setup/analysis/compute_c0.py <run folder with results.json>
"""
import sys
import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]            # repository root
DATA = REPO / "data"
C_VALUES = [1, 3, 5, 7, 9]                            # values of c scanned

# 1. Training min and max, exactly as used in the run (min-max scaling).
run = Path(sys.argv[1])
info = json.loads((run / "results.json").read_text())
settings = info["run_info"]                           # feature_min / feature_max are stored under run_info
feat_min = np.array(settings["feature_min"])
feat_max = np.array(settings["feature_max"])

# 2. All training events (first 12 columns = features), signal and background.
def read_features(path):
    rows = []
    for line in open(path):
        cols = line.strip().split(",")
        try:
            rows.append([float(v) for v in cols[:12]])
        except ValueError:
            continue                                  # header or malformed line
    return np.array(rows)

x = np.vstack([read_features(DATA / "train_sig.csv"), read_features(DATA / "train_bkg.csv")])

# 3. Min-max scaling to [-1, 1] (same formula as PQC_train.py), then the length of each event.
x = 2.0 * (x - feat_min) / (feat_max - feat_min) - 1.0
norms = np.linalg.norm(x, axis=1)
c0 = np.median(norms)

print(f"{len(norms)} training events")
print(f"||x||: 10% {np.percentile(norms, 10):.3f}   median (c0) {c0:.3f}   90% {np.percentile(norms, 90):.3f}")
for c in C_VALUES:
    print(f"  c = {c}  ->  c/c0 = {c / c0:.2f}")