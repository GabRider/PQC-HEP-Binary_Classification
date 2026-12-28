#!/bin/bash
# Constant padding scan: the first padded amplitude (index 12) is c instead of 0 (see PAD_CONSTANT in PQC_train.py).
# Circuit 6, L = 1 by default (CIRCUIT and LAYERS), hybrid backend, min-max scaling, 100,000 training and
# 100,000 validation events (balanced), 50 epochs, alpha = 0.03, b = 10,000, one theta seed (SEED).
# c = 0 is the reference (zero padding). Unlike the grid, the test set, the FOM and the plots are produced.
# Run folders go to experiments/training_setup/results/padding/c<circuit>_L<layers>/ (e.g. c06_L1/)
# and logs to experiments/training_setup/logs/padding/c<circuit>_L<layers>/.
# Usage:            SEED=1 bash experiments/training_setup/scans/scan_padding.sh
# Only some values: PADS="3 5" SEED=1 bash experiments/training_setup/scans/scan_padding.sh

N_EVENTS=${N_EVENTS:-100000}
N_ITER=${N_ITER:-50}
ALPHA=${ALPHA:-0.03}
BATCH=${BATCH:-10000}
SEED=${SEED:-1}
PADS=${PADS:-"0 1 3 5 7 9"}
SCALING=${SCALING:-minmax}

CIRCUIT=${CIRCUIT:-6}
LAYERS=${LAYERS:-1}

HERE="$(cd "$(dirname "$0")" && pwd)"          # experiments/training_setup/scans/
EXP="$(dirname "$HERE")"                       # experiments/training_setup/
REPO="$(cd "$EXP/../.." && pwd)"               # repository root
CODE="$REPO/Qiskit implementation"
DATA_SUB=${DATA_SUB:-}                         # "" = data/, "clean" = data/clean/
DATA="$REPO/data${DATA_SUB:+/$DATA_SUB}"

DIR=padding${DATA_SUB:+_$DATA_SUB}/c$(printf %02d $CIRCUIT)_L${LAYERS}   # e.g. padding_clean/c06_L1
RUNS="$EXP/results/$DIR"
LOGS="$EXP/logs/$DIR"
mkdir -p "$RUNS" "$LOGS"
cd "$RUNS"                                     # PQC_train.py writes its run folder in the current folder

run() {
    # $1 = padding constant c
    local C=$1
    local NAME="pad${C}_a${ALPHA}_b${BATCH}_s${SEED}"
    echo "=== start $NAME  ($(date +%H:%M:%S)) ==="
    python "$CODE/PQC_train.py" --circuits-file "$CODE/circuits_library_Qiskit.py" \
        --circuit-number $CIRCUIT --n-layers $LAYERS --data-folder "$DATA" --backend hybrid \
        --max-events $N_EVENTS --n-iter $N_ITER --batch-size $BATCH --alpha $ALPHA --theta-seed $SEED \
        --scaling $SCALING --pad-constant $C --run-tag padscan > "$LOGS/$NAME.txt" 2>&1 \
        || echo "=== FAILED $NAME, see $LOGS/$NAME.txt ==="
}

echo "=== padding scan start ($(date +%H:%M:%S)) ==="
for C in $PADS; do
    run $C
done
echo "=== padding scan finished ($(date +%H:%M:%S)) ==="