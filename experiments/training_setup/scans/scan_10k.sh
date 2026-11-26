#!/bin/bash
# Early scan - runs with 10,000 training events: batch size 1 % (b = 100), 10 % (b = 1000), 20 % (b = 2000).
# Circuit 6, L = 1, 50 epochs, alpha = 0.05, z-score, seeds = 1. Same computing cost for all runs.
# Runs in parallel; run folders go to results/early_scans/ (prefix "10k_"), logs to logs/early_scans/.
# Usage:  bash experiments/training_setup/scans/scan_10k.sh
# Quick test:  N_EVENTS=200 N_ITER=1 TAG=TEST BATCHES="100" bash experiments/training_setup/scans/scan_10k.sh

N_EVENTS=${N_EVENTS:-10000}
N_ITER=${N_ITER:-50}
ALPHA=${ALPHA:-0.05}
BATCHES=${BATCHES:-"100 1000 2000"}
TAG=${TAG:-10k}

HERE="$(cd "$(dirname "$0")" && pwd)"          # experiments/training_setup/scans/
EXP="$(dirname "$HERE")"                       # experiments/training_setup/
REPO="$(cd "$EXP/../.." && pwd)"               # repository root
CODE="$REPO/Qiskit implementation"
DATA="$REPO/data"
RUNS="$EXP/results/early_scans"                # run folders
LOGS="$EXP/logs/early_scans"                   # log files
mkdir -p "$RUNS" "$LOGS"
cd "$RUNS"                                     # PQC_phase0.py writes its run folder in the current folder

for B in $BATCHES; do
    echo "=== start batch = $B  ($(date +%H:%M)) ==="
    python "$CODE/PQC_phase0.py" --circuits-file "$CODE/circuits_library_Qiskit.py" \
        --circuit-number 6 --n-layers 1 --data-folder "$DATA" \
        --max-events $N_EVENTS --n-iter $N_ITER --batch-size $B --alpha $ALPHA \
        --run-tag $TAG \
        > "$LOGS/${TAG}_batch_$B.txt" 2>&1 &
done
wait

echo "=== scan finished ($(date +%H:%M)) ==="
