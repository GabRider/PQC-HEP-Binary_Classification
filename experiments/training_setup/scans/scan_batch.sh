#!/bin/bash
# Early scan - batch-size scan.
# Circuit 6, L = 1, 1000 training events, 50 epochs, alpha = 0.05, z-score, seeds = 1.
# (b = 100 is the alpha = 0.05 run of scan_alpha.sh.)
# Usage (from anywhere):  caffeinate -i bash scan_batch.sh

# --- Scan settings (quick test: N_EVENTS=200, N_ITER=1, BATCHES="10 200") ---
N_EVENTS=1000
N_ITER=50
ALPHA=0.05
BATCHES="10 1000"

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
        > "$LOGS/batch_$B.txt" 2>&1 &
done
wait

echo "=== scan finished ($(date +%H:%M)) ==="
