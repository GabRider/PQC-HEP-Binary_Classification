#!/bin/bash
# Grid alpha x b (replaces the early scans of results/early_scans/ in the report).
# Circuit 6, L = 1 by default (CIRCUIT and LAYERS), hybrid backend, min-max scaling by default (SCALING=zscore for the old grids),
# 100,000 training and 100,000 validation events, both balanced (50,000 S / 50,000 B), 50 epochs for every b,
# best epoch by validation loss. No test set, no FOM and no plots (--no-testing --no-plots).
# 6 alphas x 4 batch sizes x 3 theta seeds = 72 runs, one after the other.
# Data: data/ by default, data/clean/ with DATA_SUB=clean. Padding constant c: 0 by default (zero padding), set with PAD.
# Run folders go to experiments/training_setup/results/grid_<scaling>[_<DATA_SUB>][_pad<PAD>]/c<circuit>_L<layers>/
# (e.g. grid_minmax/c06_L1/ or grid_minmax_clean_pad2/c06_L1/; old z-score grids: grid/c06_L1/),
# and logs to experiments/training_setup/logs/ with the same sub-folders.
# If the grid stops halfway, restart it with only the missing values (see below).
# Usage:             bash experiments/training_setup/scans/scan_grid.sh
# Clean data, c = 2: DATA_SUB=clean PAD=2 CIRCUIT=6 LAYERS=1 bash experiments/training_setup/scans/scan_grid.sh
# Only some values:  ALPHAS="0.01 0.03" SEEDS="2" DATA_SUB=clean PAD=2 bash experiments/training_setup/scans/scan_grid.sh
# Other circuit:     CIRCUIT=10 LAYERS=1 bash experiments/training_setup/scans/scan_grid.sh

N_EVENTS=${N_EVENTS:-100000}
N_ITER=${N_ITER:-50}
ALPHAS=${ALPHAS:-"0.001 0.003 0.01 0.03 0.1 0.3"}
BATCHES=${BATCHES:-"1000 10000 20000 50000"}
SEEDS=${SEEDS:-"1 2 3"}

CIRCUIT=${CIRCUIT:-6}
LAYERS=${LAYERS:-1}

HERE="$(cd "$(dirname "$0")" && pwd)"          # experiments/training_setup/scans/
EXP="$(dirname "$HERE")"                       # experiments/training_setup/
REPO="$(cd "$EXP/../.." && pwd)"               # repository root
CODE="$REPO/Qiskit implementation"
DATA_SUB=${DATA_SUB:-}                         # "" = data/, "clean" = data/clean/
DATA="$REPO/data${DATA_SUB:+/$DATA_SUB}"

SCALING=${SCALING:-minmax}
PAD=${PAD:-0}                                  # padding constant c (0 = zero padding)
if [ "$PAD" != "0" ]; then PAD_PART="_pad$PAD"; else PAD_PART=""; fi
if [ "$SCALING" = "zscore" ]; then
    DIR=grid/c$(printf %02d $CIRCUIT)_L${LAYERS}            # old z-score grids, e.g. grid/c06_L1
else
    DIR=grid_${SCALING}${DATA_SUB:+_$DATA_SUB}${PAD_PART}/c$(printf %02d $CIRCUIT)_L${LAYERS}   # e.g. grid_minmax_clean_pad2/c06_L1
fi
RUNS="$EXP/results/$DIR"
LOGS="$EXP/logs/$DIR"
mkdir -p "$RUNS" "$LOGS"
cd "$RUNS"                                     # PQC_train.py writes its run folder in the current folder

run() {
    # $1 = alpha, $2 = batch size, $3 = theta seed
    local A=$1 B=$2 S=$3
    local NAME="b${B}_a${A}_s${S}"
    echo "=== start $NAME  ($(date +%H:%M:%S)) ==="
    python "$CODE/PQC_train.py" --circuits-file "$CODE/circuits_library_Qiskit.py" \
        --circuit-number $CIRCUIT --n-layers $LAYERS --data-folder "$DATA" --backend hybrid \
        --max-events $N_EVENTS --n-iter $N_ITER --batch-size $B --alpha $A --theta-seed $S --scaling $SCALING --pad-constant $PAD --no-testing --no-plots \
        --run-tag grid > "$LOGS/$NAME.txt" 2>&1 \
        || echo "=== FAILED $NAME, see $LOGS/$NAME.txt ==="
}

echo "=== grid start ($(date +%H:%M:%S)) ==="
for S in $SEEDS; do
    for A in $ALPHAS; do
        for B in $BATCHES; do
            run $A $B $S
        done
    done
done
echo "=== grid finished ($(date +%H:%M:%S)) ==="