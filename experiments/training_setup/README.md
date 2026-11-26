# Training setup – classical part of the training

Tuning of the classical part of the training before comparing circuits: feature
standardisation, validation sample, learning rate α, batch size b, hybrid backend, and the
α × b grids. The training code lives in `Qiskit implementation/PQC_train.py`; this folder
contains the scans, the run results, the analysis scripts and the figures.

```
training_setup/
├── README.md
├── scans/           shell scripts that launch the runs
├── analysis/        scripts that read results/ and write tables and figures
├── results/
│   ├── early_scans/                      first scans on circuit 6 (October 2026)
│   ├── grid/c<circuit>_L<layers>/        α × b grids: 72 run folders + grid_runs.csv, grid_configs.csv
│   └── quick_tests_which_circuits_learn/ short tests (not tracked by git)
├── figures/
│   ├── early_scans/                      fig1 … fig11
│   └── grid/c<circuit>_L<layers>/        G1–G4, G3bis
└── logs/            one log per run, same subfolders (not tracked by git)
```

## Training script: `Qiskit implementation/PQC_train.py`

Based on `PQC_HEP_training_file_Qiskit.py`, with:

- **Standardisation** (`--scaling zscore`, default, or `none`): each feature is standardised
  with the mean and standard deviation of the training events only. Without it, the four
  GeV-scale variables carry ~99 % of the squared amplitudes after amplitude encoding
  (see `analysis/feature_amplitude_shares.py`).
- **Balanced samples**: training (`BALANCE_CLASSES = True`) and validation (`BALANCE_VAL = True`)
  contain as many signal as background events. The validation sample has the same size as the
  training sample by default (`--n-val` to change it). Always pass `--max-events`.
- **Validation**: drawn from `val_sig.csv` / `val_bkg.csv`, standardised with the training
  mean/std, used only for monitoring and for choosing the best epoch, never for gradients.
- **Backend** (`--backend qiskit` or `hybrid`): `hybrid` computes the same probabilities as
  Qiskit with NumPy (checked by `analysis/check_hybrid_circuits.py` and `analysis/compare_hybrid.py`)
  and is much faster.
- **Options**: `--alpha`, `--theta-seed` (initial θ), `--scaling`, `--n-val`, `--backend`, `--run-tag`,
  `--testing` / `--no-testing` (test set and FOM at the end), `--plots` / `--no-plots` (diagnostic plots).
  Testing and plots are on by default (`RUN_TESTING`, `GENERATE_PLOTS` at the top of the file).
- **Outputs** in each run folder
  `[<tag>_]circuit<N>_layers<L>_ev<events>_<epochs>iter_batch<b>_alpha<α>_seed<seed>_<date>/`:
  - `history.csv`: `epoch, step, train_loss, train_auc, val_loss, val_auc, theta_0, …` (θ at every epoch)
  - `results.json`: settings, `theta_final`, `best_epoch` (minimum validation loss), `best_auc_epoch`
  - `val_predictions.csv` (`label, weight, physics_weight, process, p`), `train_predictions.csv`
    (`label, weight, p`, only with plots) and `test_predictions.csv` (`label, physics_weight, process, p`,
    only with testing): predictions at the **last** epoch
  - `fom/` (only with testing): figure of merit on the test set; `plots/` (only with plots): diagnostic plots
  - `classifier.py`: standalone classifier with the trained θ and the training mean/std

## Early scans (`results/early_scans/`, circuit 6, L = 1, seed 1)

First search for a working configuration, with few events: learning rate, batch size and
standardisation with 1,000 events, then the batch size with 10,000 events, then the same runs
with the hybrid backend to validate it.

| Scan | Script | Runs |
|---|---|---|
| Learning rate (1,000 events, b = 100) | `scan_alpha.sh` | α = 0.001, 0.005, 0.01, 0.05, 0.1 |
| Batch size (1,000 events, α = 0.05) | `scan_batch.sh` | b = 10, 100, 1000 |
| No standardisation (1,000 events, b = 100) | `scan_raw.sh` | α = 0.005, 0.05 |
| 10,000 events (α = 0.05) | `scan_10k.sh` | b = 100, 1000, 2000 |
| Hybrid backend check | `scan_hybrid_check.sh` | the 13 runs above, plus a full-batch run (500 epochs) |

These runs used the settings of October 2026 (2,000 validation events, unbalanced validation).
Running the scripts again with the current `PQC_train.py` would not give exactly the same results.
Figures: `python experiments/training_setup/analysis/plot_early_scans.py`.

## α × b grids (`results/grid/`)

100,000 training and 100,000 validation events (both balanced), hybrid backend, z-score,
50 epochs, α = 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, b = 1000, 10000, 20000, 50000,
θ seeds 1, 2, 3: 72 runs per circuit. Done for circuits 2, 4, 5, 6, 7, 8, 10, 11, 12, 13,
14, 15, 17 and 19 at L = 1.

`scan_grid.sh` passes `--no-testing --no-plots`: the test set is not looked at during the grids,
only once at the end, with the retained configuration (blind test).

```bash
cd ~/hesso/TM/PQC-HEP-repo && source .venv/bin/activate
CIRCUIT=6 LAYERS=1 caffeinate -i bash experiments/training_setup/scans/scan_grid.sh
python experiments/training_setup/analysis/grid_summary.py 6 1    # grid_runs.csv, grid_configs.csv
python experiments/training_setup/analysis/plot_grid.py 6 1       # G1–G4, G3bis
```

`caffeinate -i` keeps a Mac awake during long runs (macOS only). The data files are expected
in `data/` at the repository root.