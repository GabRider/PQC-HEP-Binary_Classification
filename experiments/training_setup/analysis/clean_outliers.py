"""
clean_outliers.py - removes the outliers with Pedram's rule (11.12):
for each variable, histogram of the training events (signal + background);
threshold = 3 % of the height of the highest bin; starting from the peak,
cut at the first bin below the threshold and remove everything beyond it
(to the right; for CSV(jet b) to the left, because of the default value -10).
The cuts are computed on the training files only, then applied to train, val and test.
Clean files are written to data/clean/ (the original files are not modified).

Usage (from the repository root):
  python experiments/training_setup/analysis/clean_outliers.py
"""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent                 # experiments/training_setup/analysis/
REPO = HERE.parents[2]                                 # repository root
DATA = REPO / "data"
OUT = DATA / "clean"

FEATURES = ["Q(l)", "pT(l)", "eta(l)", "MET", "MT", "N(jet)",
            "pT(jet1)", "HT", "N(b-loose)", "pT(jet b)", "CSV(jet b)", "dR(l, jet b)"]
THRESHOLD = 0.03                                       # 3 % of the height of the highest bin
N_BINS = 100                                           # bins for the continuous variables
CUT_RIGHT = [3, 4, 5, 6, 7, 8, 9]                      # MET, MT, N(jet), pT(jet1), HT, N(b-loose), pT(jet b)
CUT_LEFT = [10]                                        # CSV(jet b)
INTEGER = [5, 8]                                       # N(jet), N(b-loose): one bin per integer value

# 1. Read a file: keep the full lines (weight and process included) and the 12 features.
def read(path):
    lines, feats = [], []
    for line in open(path):
        cols = line.strip().split(",")
        try:
            x = [float(v) for v in cols[:12]]
        except ValueError:
            continue                                  # header or malformed line
        lines.append(line)
        feats.append(x)
    return lines, np.array(feats)

# 2. Training events (signal + background together), used to compute the cuts.
tr_s_lines, tr_s = read(DATA / "train_sig.csv")
tr_b_lines, tr_b = read(DATA / "train_bkg.csv")
tr_all = np.vstack([tr_s, tr_b])

def find_cut(x, integer, right):
    if integer:
        edges = np.arange(x.min() - 0.5, x.max() + 1.5)       # one bin per integer value
    else:
        edges = np.linspace(x.min(), x.max(), N_BINS + 1)     # N_BINS bins from min to max
    h, _ = np.histogram(x, bins=edges)
    peak = h.argmax()                                         # highest bin
    limit = THRESHOLD * h[peak]                               # 3 % of its height
    if right:
        for i in range(peak, len(h)):                         # from the peak to the right
            if h[i] < limit:
                return edges[i]                               # keep x < this edge
    else:
        for i in range(peak, -1, -1):                         # from the peak to the left
            if h[i] < limit:
                return edges[i + 1]                           # keep x >= this edge
    return None                                               # no bin below the limit: no cut

cuts = {}
for i in CUT_RIGHT + CUT_LEFT:
    cuts[i] = find_cut(tr_all[:, i], i in INTEGER, i in CUT_RIGHT)

# 3. Events kept: all the cuts at once.
def keep_mask(x):
    keep = np.ones(len(x), dtype=bool)                        # start: every event kept
    for i, c in cuts.items():
        if c is None:
            continue
        if i in CUT_RIGHT:
            keep &= x[:, i] < c
        else:
            keep &= x[:, i] >= c
    return keep

print(f"{'variable':<12} {'side':<6} {'cut':>10} {'removed S (%)':>14} {'removed B (%)':>14}")
for i, c in cuts.items():
    if c is None:
        print(f"{FEATURES[i]:<12} no cut")
        continue
    if i in CUT_RIGHT:
        side, out_s, out_b = "right", tr_s[:, i] >= c, tr_b[:, i] >= c
    else:
        side, out_s, out_b = "left", tr_s[:, i] < c, tr_b[:, i] < c
    print(f"{FEATURES[i]:<12} {side:<6} {c:>10.3f} {100 * out_s.mean():>14.2f} {100 * out_b.mean():>14.2f}")

ks, kb = keep_mask(tr_s), keep_mask(tr_b)
print(f"All cuts together (training): removed {100 * (1 - ks.mean()):.2f} % of signal, "
      f"{100 * (1 - kb.mean()):.2f} % of background")

# 4. Apply the same cuts to train, val and test, and write the clean files.
OUT.mkdir(parents=True, exist_ok=True)
for name in ["train_sig", "train_bkg", "val_sig", "val_bkg", "test_sig", "test_bkg"]:
    lines, x = read(DATA / f"{name}.csv")
    keep = keep_mask(x)
    with open(OUT / f"{name}.csv", "w") as f:
        for line, k in zip(lines, keep):
            if k:
                f.write(line)
    print(f"{name:<10} kept {keep.sum():>7} / {len(keep):>7}  ({100 * keep.mean():.2f} %)")
print(f"Saved in {OUT}")