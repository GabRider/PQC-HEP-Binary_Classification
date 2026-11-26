#!/bin/bash
# Grid alpha x b (replaces the phase-0 scans in the report).
# Circuit 6, L = 1 by default (CIRCUIT and LAYERS), hybrid backend, z-score, 100,000 training and 100,000 validation events,
# both balanced (50,000 S / 50,000 B), 50 epochs for every b, best epoch by validation loss.
# 6 alphas x 4 batch sizes x 3 theta seeds = 72 runs, one after the other.
# Run folders go to phase0/results/grid/ and logs to phase0/logs/grid/ for circuit 6, L = 1;
# otherwise to grid_c<circuit>_L<layers>/ (e.g. grid_c2_L1/) in both places.
# If the grid stops halfway, restart it with only the missing values (see below).
# Usage:             bash phase0/scans/scan_grid.sh
# Only some values:  ALPHAS="0.01 0.03" SEEDS="2" bash phase0/scans/scan_grid.sh

N_EVENTS=${N_EVENTS:-100000}
N_ITER=${N_ITER:-50}
ALPHAS=${ALPHAS:-"0.001 0.003 0.01 0.03 0.1 0.3"}
BATCHES=${BATCHES:-"1000 10000 20000 50000"}
SEEDS=${SEEDS:-"1 2 3"}

CIRCUIT=${CIRCUIT:-6}
LAYERS=${LAYERS:-1}

if [ "$CIRCUIT" = "6" ] && [ "$LAYERS" = "1" ]; then
    DIR=grid
else
    DIR=grid_c${CIRCUIT}_L${LAYERS}
fi

cd "$(dirname "$0")/../results"
mkdir -p $DIR ../logs/$DIR
cd $DIR
CODE="../../../Qiskit implementation"

run() {
    # $1 = alpha, $2 = batch size, $3 = theta seed
    local A=$1 B=$2 S=$3
    local NAME="b${B}_a${A}_s${S}"
    echo "=== start $NAME  ($(date +%H:%M:%S)) ==="
    python "$CODE/PQC_phase0.py" --circuits-file "$CODE/circuits_library_Qiskit.py" \
        --circuit-number $CIRCUIT --n-layers $LAYERS --data-folder ../../../data --backend hybrid \
        --max-events $N_EVENTS --n-iter $N_ITER --batch-size $B --alpha $A --theta-seed $S \
        --run-tag grid > ../../logs/$DIR/$NAME.txt 2>&1 \
        || echo "=== FAILED $NAME, see logs/$DIR/$NAME.txt ==="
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