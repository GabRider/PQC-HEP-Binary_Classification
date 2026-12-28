#!/bin/bash
# Scan of the padding constant c on the clean data, for the 13 circuits that learn at L = 1.
# c = 0, 0.5, 0.75, 1; theta seeds 1, 2, 3; alpha = 0.03, b = 10,000 (15 rad), 100,000 events, 50 epochs.
# Uses scan_padding.sh: results in results/padding_clean/c<NN>_L1/, logs in logs/padding_clean/c<NN>_L1/.
# Runs that already exist (same circuit, c and seed) are skipped.
# Usage (from the repository root): bash experiments/training_setup/scans/scan_c_all.sh

HERE="$(cd "$(dirname "$0")" && pwd)"          # experiments/training_setup/scans/
EXP="$(dirname "$HERE")"                       # experiments/training_setup/
CIRCUITS=${CIRCUITS:-"2 4 5 6 7 8 10 11 13 14 15 17 19"}
PADS=${PADS:-"0 0.5 0.75 1"}
SEEDS=${SEEDS:-"1 2 3"}

for C in $CIRCUITS; do
    DIR="$EXP/results/padding_clean/c$(printf %02d $C)_L1"
    for S in $SEEDS; do
        TODO=""
        for P in $PADS; do
            if [ "$P" = "0" ]; then PAT="*_alpha0.03_seed${S}_*"; else PAT="*_pad${P}_seed${S}_*"; fi
            if ls -d "$DIR"/$PAT >/dev/null 2>&1; then
                echo "=== skip circuit $C, c = $P, seed $S (already done) ==="
            else
                TODO="$TODO $P"
            fi
        done
        if [ -n "$TODO" ]; then
            DATA_SUB=clean CIRCUIT=$C LAYERS=1 SEED=$S PADS="$TODO" bash "$HERE/scan_padding.sh"
        fi
    done
done
echo "=== scan of c finished ($(date +%H:%M:%S)) ==="