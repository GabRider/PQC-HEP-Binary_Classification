"""
PQC_phase0.py

Phase-0 version of PQC_HEP_training_file_Qiskit.py (original author below).
Modified by Valon Mehmeti (HES-SO, master thesis, 2026). Additions:
    - z-score feature standardisation (mean/std computed on the training events only)
    - independent validation sample (val_sig.csv / val_bkg.csv), standardised with the
      training mean/std, never used for gradients
    - loss and weighted ROC AUC on training and validation at every epoch
    - outputs history.csv (learning curves) and val_predictions.csv (label, weight, p)
    - classifier.py includes the training mean/std and standardises raw inputs itself
    - command-line options --alpha, --scaling, --n-val and --run-tag
    - reproducible defaults: statevector simulation, fixed shuffle and theta seeds (1)

Original file: PQC_HEP_training_file_Qiskit.py
Author: Adriano Pinto Claro da Fonseca
Email: apcf@topfonseca.com
Institutional email: adriano.fonseca@tecnico.ulisboa.pt
Affiliation: Student at Instituto Superior Técnico, Universidade de Lisboa

Circuit templates and numbering follow Figure 2 of Sim et al. (2019) — see references in README.md.

Usage:
    python PQC_phase0.py --circuit-number 6 --n-layers 1 --data-folder ../data \
        --max-events 1000 --n-iter 50 --batch-size 100 --alpha 0.05
    python PQC_phase0.py ... --scaling none        # same run without standardisation

    All arguments are optional; defaults come from USER SETTINGS below.
    Command-line arguments always override USER SETTINGS values.

Arguments (all optional):
    --circuits-file  : path to the circuits library Python file
    --circuit-number : integer 1-19, circuit label from the source paper
    --n-layers       : integer >= 1, number of repeating layer applications
    --n-iter         : integer >= 1, number of full passes over all events
    --batch-size     : events per mini-batch (must evenly divide total events used)
    --data-folder    : folder containing signal and background CSV files
    --sig            : signal filename (relative to --data-folder) or full path
    --bkg            : background filename (relative to --data-folder) or full path
    --max-events     : maximum total events to use
    --alpha          : Adam learning rate (overrides ALPHA)
    --scaling        : "zscore" or "none" (overrides FEATURE_SCALING)
    --n-val          : number of validation events (overrides N_VAL)
    --run-tag        : text prepended to the output folder name (overrides RUN_TAG)

    Data file format (CSV, one event per line):
        col 0-11 : 12 floating-point feature values
        col 12   : event weight (float)
        col 13   : process name (string), ignored

Training pipeline (mini-batch mode):
    All circuits (embedding + variational form) are pre-built and transpiled once before
    training. Events are divided into batches of BATCH_SIZE. One complete sweep
    through all batches constitutes one N_iter pass (epoch).

    Per batch:
      1. Run all BATCH_SIZE circuits at the current theta -> P(|1>) per event.
      2. Compute the batch loss (weighted binary cross-entropy, sum is over batch events only).
      3. Compute the batch gradient via the parameter shift rule, accumulating
         contributions from all batch events.
      4. Take one Adam step (sklearn AdamOptimizer) -> update theta.

    After each complete N_iter pass:
      - BATCH_EVAL_CHECKPOINTS : store the pre-step loss of the last batch.
      - GLOBAL_EVAL_CHECKPOINTS: run ALL events with current theta, store loss.

    Adam optimizer: sklearn AdamOptimizer, standard constant-beta EMA formulation.

Gradient assumption:
    The parameter shift rule gives the mathematically exact gradient ONLY for specific
    gate structures. The code classifies each theta parameter automatically before
    training and applies the correct rule per parameter:
      two_term  : gates of the form exp(-iθ/2·P), P a Pauli, eigenvalues {+1,-1}.
                  Exact gradient: [f(θ+π/2) − f(θ−π/2)] / 2.
                  Satisfied by: Rx(θ), Ry(θ), Rz(θ).
      four_term : controlled-Pauli-rotation gates, generator eigenvalues {-1,0,+1}.
                  Exact gradient: d1·[f(θ+π/2)−f(θ−π/2)] − d2·[f(θ+π)−f(θ−π)]
                  where d1=1/2, d2=(√2−1)/4.
                  Satisfied by: CRx(θ), CRy(θ), CRz(θ).
    If a parameter feeds a gate with no known rule, a ValueError is raised before
    training begins — there is no silent failure.

Outputs (written to a timestamped folder):
    results.json   : full training record, loadable with json.load()
    classifier.py  : standalone classifier with trained parameters baked in

    Folder name encodes: circuit number, layers, N_iter, batch size, and timestamp.
    Example: circuit2_layers1_50iter_batch100_2026-06-19_21-33-58/
"""

import sys
import time
import argparse
import os
import json
import importlib.util
import datetime
import textwrap
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer

from tqdm import tqdm
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
from qiskit.quantum_info import Operator
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# Note: qiskit_ibm_runtime is NOT imported here unconditionally. If IBM_BACKEND
# is set in USER SETTINGS, the code will attempt to import QiskitRuntimeService
# from qiskit_ibm_runtime at runtime (inside the QUANTUM PIPELINE section).
# If qiskit_ibm_runtime is not installed and IBM_BACKEND is set, the code exits
# with a clear installation instruction. If IBM_BACKEND=None (default), the
# import is never attempted and qiskit_ibm_runtime does not need to be installed.


# =============================================================================
# USER SETTINGS
# All adjustable parameters are collected here. Nothing else in this file
# should need to be changed between runs.
# =============================================================================

# Problem dimensions (tied to the data format and circuit library).
# Fixed by the physics setup; do not change without matching data and circuits.
N_QUBITS = 4
N_FEAT   = 12
N_DIM    = 2**N_QUBITS    # Hilbert-space dimension

# Circuits and data.
# Selects the variational form circuit and specifies where to find the data files.
CIRCUITS_FILE   = "circuits_library_Qiskit.py"  # path to the circuits library Python file
CIRCUIT_NUMBER  = 1                              # circuit template to use (integer 1-19)
N_LAYERS        = 1                              # number of variational block repetitions (>= 1)
DATA_FOLDER     = "../Data"                      # folder containing the CSV files; None = current directory
SIG_FILE        = "train_sig.csv"               # signal CSV filename (relative to DATA_FOLDER)
BKG_FILE        = "train_bkg.csv"              # background CSV filename (relative to DATA_FOLDER)
MAX_EVENTS      = None                          # total events to use; None = use all events
BALANCE_CLASSES = True                          # if True, use equal S and B counts; requires MAX_EVENTS != None
BALANCE_VAL_CLASSES = True        # Balance validation classes independently
FEATURE_SCALING = "zscore"                      # "zscore", "minmax" or None
VAL_SIG_FILE    = "val_sig.csv"                 # validation signal CSV (relative to DATA_FOLDER)
VAL_BKG_FILE    = "val_bkg.csv"                 # validation background CSV
N_VAL           = 2000                          # number of validation events (random subset)

# Independent testing dataset
TEST_SIG_FILE = "test_sig.csv"
TEST_BKG_FILE = "test_bkg.csv"

# None = use all testing events
N_TEST = None

# Evaluation
RUN_TESTING = True
GENERATE_FOM = True

# Plotting
GENERATE_PLOTS = True #only generates plots if True
GENERATE_TEST_PLOTS = True
GENERATE_FOM_PLOTS = True

FOM_LUMINOSITY = 35866.0
FOM_SYSTEMATIC = 0.20

# Signal mass point used for the physics FOM.
FOM_SIGNAL_PROCESS = "T2DegStop_550_520.root"

# Validation sample splitting factors (Option 5)
FOM_VAL_SIGNAL_FACTOR = 4.0
FOM_VAL_MAIN_BKG_FACTOR = 4.0
FOM_VAL_SMALL_BKG_FACTOR = 0.0

# Testing sample splitting factors (Option 5)
FOM_TEST_SIGNAL_FACTOR = 2.0
FOM_TEST_MAIN_BKG_FACTOR = 2.0
FOM_TEST_SMALL_BKG_FACTOR = 1.0

# Physics process prefixes
FOM_MAIN_BKG_PREFIXES = ("Wjet", "ZJet", "TT_p")

FOM_SMALL_BKG_PREFIXES = (
    "DYJe", "TBar", "T_tc", "T_tW",
    "WW", "WZ", "ZZ"
)

FOM_CUT_MIN = 0.0
FOM_CUT_MAX = 1.0
FOM_CUT_STEP = 0.002

# Event ordering.
# Controls the order and randomisation of training events.
# "random"           : signal and background events interleaved randomly (recommended)
# "signal_first"     : all signal events first, then all background
# "background_first" : all background events first, then all signal
EVENT_ORDER       = "random"
DATA_SHUFFLE_SEED = 1     # seed for the initial event shuffle; None = random

# Between-pass reshuffling.
# If True, the event order is re-randomised at the start of each pass after pass 1.
# Requires EVENT_ORDER="random" (incompatible otherwise; caught at startup).
# Pass n uses seed (PASS_RESHUFFLE_SEED + n), giving reproducible but distinct
# shuffles each pass. If PASS_RESHUFFLE_SEED=None, each pass gets a fully
# random seed — runs will not be reproducible even with other seeds fixed.
RESHUFFLE_BETWEEN_PASSES = False
PASS_RESHUFFLE_SEED      = None   # base seed for between-pass reshuffles; None = random

# Training hyperparameters.
# Controls the training loop structure (epochs, batch size) and the Adam
# optimiser step (learning rate and moment decay coefficients).
N_ITER = 10    # number of full passes over all training events (epochs)

# Batch size.
# BATCH_SIZE_IS_FRACTION controls how BATCH_SIZE is interpreted:
#   False : BATCH_SIZE is the exact number of events per mini-batch (integer >= 1).
#           BATCH_SIZE = 1 means one event per gradient update (very noisy).
#   True  : BATCH_SIZE is a fraction of the total events used, in (0, 1].
#           BATCH_SIZE = 1.0 means the entire dataset in one batch (full batch GD).
#           The resolved event count must evenly divide the total number of events.
BATCH_SIZE_IS_FRACTION = True   # False = exact count, True = fraction of total events
BATCH_SIZE             = 0.1   # exact events per batch (int >= 1) or fraction (float in (0, 1])

# Adam optimizer — sklearn AdamOptimizer, standard constant-beta EMA formulation.
# Uses constant beta_1/beta_2 as EMA decay coefficients.
ALPHA   = 5e-3    # learning rate
BETA1   = 0.9     # first-moment EMA decay coefficient (standard default)
BETA2   = 0.999   # second-moment EMA decay coefficient (standard default)
EPSILON = 1e-8    # numerical stability constant
THETA_INIT_SEED = 1      # seed for the initial theta values; None = random

# Evaluation checkpoints.
# Specifies when to pause training and record the loss (during and after).
#
# Both lists accept any combination of:
#   integers in [1, N_ITER] : evaluate at the end of that N_iter pass
#   "start"                 : evaluate before any training (initial random theta)
#   "end"                   : equivalent to N_ITER (the last pass)
#
# Only N_iter-boundary values are valid for integers (no mid-pass snapshots).
# "start" is the only exception — it is not at an N_iter boundary.
#
# GLOBAL_EVAL_CHECKPOINTS
#   Computes the loss over ALL training events with the current theta.
#   Requires one forward-pass circuit run per event each time it triggers.
#   "start" uses the initial random theta over all events.
#
# BATCH_EVAL_CHECKPOINTS
#   Records the pre-step loss from the LAST BATCH of the specified N_iter pass.
#   No extra circuit runs needed — reuses the forward pass already done inside
#   the gradient calculation for that batch.
#   "start" records the first batch loss before any Adam step has been taken.
GLOBAL_EVAL_CHECKPOINTS = ["start", "end"]
BATCH_EVAL_CHECKPOINTS  = ["start", "end"]

# Automatic step fill for evaluation checkpoints.
# When set to an integer >= 1, automatically fills in checkpoints at regular
# intervals between the smallest and largest integer values already in the
# respective list. Example: list = [10, 50] with GLOBAL_EVAL_STEP = 10 →
# auto-adds {20, 30, 40}, giving final set {10, 20, 30, 40, 50}.
# The fill uses the step starting from the list's minimum upward; the first
# value that would exceed the list's maximum is not added.
# Set to None to disable automatic filling.
GLOBAL_EVAL_STEP = None   # integer >= 1, or None to disable
BATCH_EVAL_STEP  = None   # integer >= 1, or None to disable

# Simulation mode.
# Selects between exact statevector computation (no shot noise, deterministic)
# and shot-based measurement simulation (realistic for real quantum hardware).
# True  : exact P(|1>) from statevector — no shot noise, deterministic, fast.
# False : estimate P(|1>) from Nm measurement shots — realistic for real hardware (default).
USE_STATEVECTOR   = True
Nm                = 1000     # shots per circuit evaluation (ignored when USE_STATEVECTOR=True)
SIM_SEED          = None       # AerSimulator RNG seed (int >= 0) or None for a random seed
# Local simulation method (only used when IBM_BACKEND=None and USE_STATEVECTOR=False).
# "automatic"            : auto-select based on circuit (recommended; original behaviour).
# "statevector"          : exact internal state, then samples Nm shots (has shot noise).
#                          Different from USE_STATEVECTOR=True, which skips shot sampling.
# "matrix_product_state" : efficient for circuits with limited entanglement.
# "density_matrix"       : for open quantum systems with noise models.
SIMULATOR_METHOD  = "automatic"

#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# Simulation backend (only relevant when USE_STATEVECTOR=True and IBM_BACKEND=None).
# "qiskit" : one circuit per event, simulated gate by gate (current method).
# "hybrid" : encoded states kept as vectors, U(theta) computed once per theta by Qiskit
#            and applied to all events of a batch at once with numpy.
SIM_BACKEND = "qiskit"
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

# Real IBM Quantum hardware selection.
# Set IBM_BACKEND to an IBM QPU name to run on real hardware instead of local simulation.
#   None       : use the local AerSimulator (all settings above apply normally).
#   "ibm_..."  : real IBM QPU name, e.g. "ibm_brisbane", "ibm_kyoto" (requires account).
# Requires: pip install qiskit-ibm-runtime  and a valid IBM Quantum account.
# Set IBM_TOKEN to your API token, or None if credentials are saved in your environment.
# When IBM_BACKEND is set: USE_STATEVECTOR, SIMULATOR_METHOD, and SIM_SEED are ignored
# (real hardware always uses native shot-based execution).
IBM_BACKEND = None   # None = local AerSimulator; string = IBM QPU name for real hardware
IBM_TOKEN   = None   # IBM Quantum API token, or None if saved in the environment

# Timing.
SHOW_ELAPSED_TIME = True

# Output label.
# Optional text string prepended to the output folder name to help identify runs.
# None  : folder name is auto-generated as:
#         circuit{N}_layers{L}_{iter}iter_batch{batch}_{timestamp}
# string: folder name becomes {RUN_TAG}_circuit{N}_layers{L}_{iter}iter_batch{batch}_{timestamp}
RUN_TAG = None


# =============================================================================
# END OF USER SETTINGS
# =============================================================================
# SHOW_ELAPSED_TIME is validated here immediately so the timer can be started
# safely before the main validation block runs.
if not isinstance(SHOW_ELAPSED_TIME, bool):
    print("Error: SHOW_ELAPSED_TIME must be True or False.")
    sys.exit(1)
if SHOW_ELAPSED_TIME:
    _t_start = time.time()


# =============================================================================
# INPUT HANDLING
# =============================================================================
# Parses command-line arguments, validates all USER SETTINGS, resolves data
# file paths, loads the circuits library, and prepares evaluation checkpoints.

parser = argparse.ArgumentParser(
    description="PQC mini-batch training pipeline for HEP binary classification (Qiskit). "
                "All arguments are optional; defaults come from USER SETTINGS."
)
parser.add_argument("--circuits-file",  type=str, default=None, dest="circuits_file")
parser.add_argument("--circuit-number", type=int, default=None, dest="circuit_number")
parser.add_argument("--n-layers",       type=int, default=None, dest="n_layers")
parser.add_argument("--n-iter",         type=int, default=None, dest="n_iter")
parser.add_argument("--batch-size",     type=int, default=None, dest="batch_size")
parser.add_argument("--data-folder",    type=str, default=None, dest="data_folder")
parser.add_argument("--sig",            type=str, default=None, dest="sig_input")
parser.add_argument("--bkg",            type=str, default=None, dest="bkg_input")
parser.add_argument("--max-events",     type=int, default=None, dest="max_events")
parser.add_argument("--alpha",          type=float, default=None, dest="alpha")
parser.add_argument("--scaling",        type=str,   default=None, dest="scaling",
                    choices=["zscore", "minmax", "none"])
parser.add_argument("--n-val",          type=int,   default=None, dest="n_val")
parser.add_argument("--run-tag",        type=str,   default=None, dest="run_tag")
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
parser.add_argument("--backend",    type=str,   default=None, dest="backend", choices=["qiskit", "hybrid"])
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
args = parser.parse_args()

# Command-line arguments override USER SETTINGS; None means "use USER SETTINGS".
circuits_file  = args.circuits_file  if args.circuits_file  is not None else CIRCUITS_FILE
circuit_number = args.circuit_number if args.circuit_number is not None else CIRCUIT_NUMBER
n_layers       = args.n_layers       if args.n_layers       is not None else N_LAYERS
n_iter         = args.n_iter         if args.n_iter         is not None else N_ITER
_batch_from_cli = args.batch_size is not None
batch_size      = args.batch_size if _batch_from_cli else BATCH_SIZE
# When --batch-size is given on the command line, it is always an exact count;
# BATCH_SIZE_IS_FRACTION is ignored (CLI only accepts integers).
batch_size_is_fraction = (not _batch_from_cli) and BATCH_SIZE_IS_FRACTION
if _batch_from_cli and BATCH_SIZE_IS_FRACTION:
    print("Warning: --batch-size overrides BATCH_SIZE_IS_FRACTION=True. "
          "The CLI batch size is treated as an exact integer count.")
max_events     = args.max_events     if args.max_events     is not None else MAX_EVENTS

# Phase-0 options.
if args.alpha is not None:
    ALPHA = args.alpha
if args.scaling is not None:
    FEATURE_SCALING = None if args.scaling == "none" else args.scaling
if args.n_val is not None:
    N_VAL = args.n_val
if args.run_tag is not None:
    RUN_TAG = args.run_tag
elif FEATURE_SCALING is None and RUN_TAG is None:
    RUN_TAG = "raw"     # runs without standardisation are saved as raw_circuit..._...
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if args.backend is not None:
    SIM_BACKEND = args.backend
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if SIM_BACKEND == "hybrid" and args.run_tag is None:
    if RUN_TAG is None:
        RUN_TAG = "hybrid"
    else:
        RUN_TAG = f"{RUN_TAG}_hybrid"
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

effective_data_folder = args.data_folder if args.data_folder is not None else DATA_FOLDER
effective_sig         = args.sig_input   if args.sig_input   is not None else SIG_FILE
effective_bkg         = args.bkg_input   if args.bkg_input   is not None else BKG_FILE

if effective_data_folder is not None:
    signal_file      = os.path.join(effective_data_folder, effective_sig)
    background_file  = os.path.join(effective_data_folder, effective_bkg)
    data_folder_name = os.path.basename(effective_data_folder.rstrip("/\\")) or effective_data_folder
else:
    signal_file      = effective_sig
    background_file  = effective_bkg
    data_folder_name = None

sig_name_only      = os.path.basename(signal_file)
bkg_name_only      = os.path.basename(background_file)
circuits_name_only = os.path.basename(circuits_file)

# Validate scalar settings.
if not isinstance(USE_STATEVECTOR, bool):
    print("Error: USE_STATEVECTOR must be True or False.")
    sys.exit(1)
if DATA_SHUFFLE_SEED is not None and not isinstance(DATA_SHUFFLE_SEED, int):
    print("Error: DATA_SHUFFLE_SEED must be an integer or None.")
    sys.exit(1)
if THETA_INIT_SEED is not None and not isinstance(THETA_INIT_SEED, int):
    print("Error: THETA_INIT_SEED must be an integer or None.")
    sys.exit(1)
if not isinstance(RESHUFFLE_BETWEEN_PASSES, bool):
    print("Error: RESHUFFLE_BETWEEN_PASSES must be True or False.")
    sys.exit(1)
if PASS_RESHUFFLE_SEED is not None and not isinstance(PASS_RESHUFFLE_SEED, int):
    print("Error: PASS_RESHUFFLE_SEED must be an integer or None.")
    sys.exit(1)
if EVENT_ORDER not in ("random", "signal_first", "background_first"):
    print("Error: EVENT_ORDER must be 'random', 'signal_first', or 'background_first'.")
    sys.exit(1)
if RESHUFFLE_BETWEEN_PASSES and EVENT_ORDER != "random":
    print(f"Error: RESHUFFLE_BETWEEN_PASSES=True conflicts with EVENT_ORDER='{EVENT_ORDER}'. "
          f"Reshuffling applies a fully random permutation that overrides EVENT_ORDER "
          f"from pass 2 onwards. Set EVENT_ORDER='random', or set RESHUFFLE_BETWEEN_PASSES=False.")
    sys.exit(1)
if not isinstance(BALANCE_CLASSES, bool):
    print("Error: BALANCE_CLASSES must be True or False.")
    sys.exit(1)
if BALANCE_CLASSES and max_events is None:
    print("Warning: BALANCE_CLASSES=True has no effect when MAX_EVENTS=None "
          "(all events are used regardless). Set MAX_EVENTS to the desired total "
          "if you want equal signal and background counts.")
if GLOBAL_EVAL_STEP is not None and (not isinstance(GLOBAL_EVAL_STEP, int) or GLOBAL_EVAL_STEP < 1):
    print("Error: GLOBAL_EVAL_STEP must be an integer >= 1 or None.")
    sys.exit(1)
if BATCH_EVAL_STEP is not None and (not isinstance(BATCH_EVAL_STEP, int) or BATCH_EVAL_STEP < 1):
    print("Error: BATCH_EVAL_STEP must be an integer >= 1 or None.")
    sys.exit(1)
if not isinstance(SIMULATOR_METHOD, str):
    print("Error: SIMULATOR_METHOD must be a string (e.g., 'automatic', 'statevector').")
    sys.exit(1)
if IBM_BACKEND is not None and not isinstance(IBM_BACKEND, str):
    print("Error: IBM_BACKEND must be a string (IBM QPU name) or None.")
    sys.exit(1)
if IBM_TOKEN is not None and not isinstance(IBM_TOKEN, str):
    print("Error: IBM_TOKEN must be a string or None.")
    sys.exit(1)
if IBM_BACKEND is not None and USE_STATEVECTOR:
    print("Error: IBM_BACKEND and USE_STATEVECTOR=True are incompatible. "
          "Real hardware always uses shot-based measurement.")
    sys.exit(1)
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if SIM_BACKEND not in ("qiskit", "hybrid"):
    print("Error: SIM_BACKEND must be 'Qiskit' or 'hybrid'.")
    sys.exit(1)
if SIM_BACKEND == "hybrid" and (not USE_STATEVECTOR or IBM_BACKEND is not None):
    print("Error: SIM_BACKEND='hybrid' is an exact simulation. It requires "
          "USE_STATEVECTOR=True and IBM_BACKEND=None. Use the 'qiskit' backend "
          "for shot-based simulation or real hardware.")
    sys.exit(1)
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if RUN_TAG is not None and not isinstance(RUN_TAG, str):
    print("Error: RUN_TAG must be a string or None.")
    sys.exit(1)
if n_layers   < 1:
    print("Error: n_layers must be >= 1.")
    sys.exit(1)
if n_iter     < 1:
    print("Error: n_iter must be >= 1.")
    sys.exit(1)
if not isinstance(BATCH_SIZE_IS_FRACTION, bool):
    print("Error: BATCH_SIZE_IS_FRACTION must be True or False.")
    sys.exit(1)
if batch_size_is_fraction:
    if not isinstance(batch_size, (int, float)) or not (0.0 < float(batch_size) <= 1.0):
        print(f"Error: BATCH_SIZE={batch_size} with BATCH_SIZE_IS_FRACTION=True must be in (0, 1].")
        sys.exit(1)
else:
    if not isinstance(batch_size, int) or batch_size < 1:
        print("Error: BATCH_SIZE must be an integer >= 1 when BATCH_SIZE_IS_FRACTION=False.")
        sys.exit(1)
if max_events is not None and max_events < 1:
    print("Error: --max-events must be >= 1.")
    sys.exit(1)
if not USE_STATEVECTOR and (not isinstance(Nm, int) or Nm < 1):
    print("Error: Nm must be an integer >= 1 when USE_STATEVECTOR is False.")
    sys.exit(1)
if not isinstance(ALPHA,   (int, float)) or ALPHA   <= 0:
    print("Error: ALPHA must be > 0.")
    sys.exit(1)
if not isinstance(BETA1,   (int, float)) or not (0 <= BETA1 < 1):
    print("Error: BETA1 must be in [0, 1).")
    sys.exit(1)
if not isinstance(BETA2,   (int, float)) or not (0 <= BETA2 < 1):
    print("Error: BETA2 must be in [0, 1).")
    sys.exit(1)
if not isinstance(EPSILON, (int, float)) or EPSILON <= 0:
    print("Error: EPSILON must be > 0.")
    sys.exit(1)
if SIM_SEED is not None and (not isinstance(SIM_SEED, int) or SIM_SEED < 0):
    print("Error: SIM_SEED must be a non-negative integer or None.")
    sys.exit(1)

# Load circuits library.
if not os.path.isfile(circuits_file):
    print(f"Error: circuits file '{circuits_file}' not found.")
    sys.exit(1)

spec = importlib.util.spec_from_file_location("circuits_library", circuits_file)
clib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clib)

if circuit_number < 1 or circuit_number >= len(clib.CIRCUITS) or clib.CIRCUITS[circuit_number] is None:
    print(f"Error: circuit_number {circuit_number} is invalid. "
          f"Available: 1 to {len(clib.CIRCUITS)-1}.")
    sys.exit(1)

variational_form_fn, fixed_params, layer_params, circuit_description = clib.CIRCUITS[circuit_number]
N_PARAMS = fixed_params + n_layers * layer_params


# Parse evaluation checkpoints.

def parse_checkpoints(raw, n_iter_total, setting_name, auto_step=None):
    """
    Convert a raw checkpoint list into a set of integer N_iter values and a
    flag indicating whether "start" was requested.
    Accepted values: integers in [1, n_iter_total], "start", "end".
    If auto_step is set, fills checkpoints from min to max of the integer set
    at that step interval. When only one integer is in the set (e.g. just "end"),
    filling starts from auto_step up to that single value.
    Returns (checkpoint_int_set, include_start).
    """
    if not raw:
        return set(), False
    ckpt_set      = set()
    include_start = False
    for val in raw:
        if val == "start":
            include_start = True
        elif val == "end":
            ckpt_set.add(n_iter_total)
        elif isinstance(val, int):
            if 1 <= val <= n_iter_total:
                ckpt_set.add(val)
            else:
                print(f"Warning: {setting_name} value {val} is outside "
                      f"[1, {n_iter_total}] and will be skipped.")
        else:
            print(f"Warning: {setting_name} value {repr(val)} is not valid and will be skipped.")

    # Auto-fill intermediate checkpoints at regular step intervals.
    # max is taken from the set; min is the set's minimum if 2+ values exist,
    # otherwise auto_step itself (handles the ["start","end"] case where only
    # one integer is present — fills from the first step up to that endpoint).
    if auto_step is not None:
        if len(ckpt_set) == 0:
            print(f"Warning: {setting_name}_STEP={auto_step} is set but "
                  f"{setting_name} has no integer checkpoints to fill between; "
                  f"auto-fill has no effect.")
        else:
            before = len(ckpt_set)
            max_val = max(ckpt_set)
            min_val = min(ckpt_set) if len(ckpt_set) >= 2 else auto_step
            for v in range(min_val, max_val + 1, auto_step):
                if 1 <= v <= n_iter_total:
                    ckpt_set.add(v)
            if len(ckpt_set) == before:
                print(f"Warning: {setting_name}_STEP={auto_step} produced no "
                      f"additional checkpoints (step may be larger than the "
                      f"interval between existing checkpoints or N_ITER={n_iter_total}).")

    return ckpt_set, include_start

global_ckpt_set, global_do_start = parse_checkpoints(
    GLOBAL_EVAL_CHECKPOINTS, n_iter, "GLOBAL_EVAL_CHECKPOINTS",
    auto_step=GLOBAL_EVAL_STEP)
batch_ckpt_set,  batch_do_start  = parse_checkpoints(
    BATCH_EVAL_CHECKPOINTS,  n_iter, "BATCH_EVAL_CHECKPOINTS",
    auto_step=BATCH_EVAL_STEP)


# Print effective configuration.

print(f"\n{'='*62}")
print(f"  EFFECTIVE CONFIGURATION")
print(f"{'='*62}")
print(f"  Circuits library  : {circuits_file}")
print(f"  Circuit           : [{circuit_number}] {circuit_description}")
print(f"  Layers / params   : {n_layers} layers, {N_PARAMS} parameters "
      f"({fixed_params} fixed + {n_layers}x{layer_params}/layer)")
print(f"  Signal file       : {signal_file}")
print(f"  Background file   : {background_file}")
print(f"  Max events        : {max_events if max_events is not None else 'all'}")
print(f"  Balance classes   : {BALANCE_CLASSES}")
print(f"  Balance validation: {BALANCE_VAL_CLASSES}")
print(f"  Event order       : {EVENT_ORDER}  (shuffle seed={DATA_SHUFFLE_SEED})")
print(f"  Reshuffle passes  : {RESHUFFLE_BETWEEN_PASSES}  (seed={PASS_RESHUFFLE_SEED})")
print(f"  N_iter            : {n_iter}")
_bs_display = (f"{batch_size} (= {float(batch_size)*100:.1f}% of total events; resolved after data loading)"
               if batch_size_is_fraction else str(batch_size))
print(f"  Batch size        : {_bs_display}")
print(f"  Adam (sklearn)    : alpha={ALPHA}  beta1={BETA1}  beta2={BETA2}  epsilon={EPSILON}")
print(f"  Adam formulation  : sklearn AdamOptimizer, Kingma & Ba 2014 (constant-beta EMA)")
print(f"  Theta init seed   : {THETA_INIT_SEED}")
_gstep_str = f"  (auto-step every {GLOBAL_EVAL_STEP})" if GLOBAL_EVAL_STEP else ""
_bstep_str = f"  (auto-step every {BATCH_EVAL_STEP})"  if BATCH_EVAL_STEP  else ""
print(f"  Global eval ckpts : start={global_do_start}, at_n_iter={sorted(global_ckpt_set)}{_gstep_str}")
print(f"  Batch  eval ckpts : start={batch_do_start},  at_n_iter={sorted(batch_ckpt_set)}{_bstep_str}")
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if USE_STATEVECTOR and SIM_BACKEND == "hybrid":
    _sim_desc = "Hybrid (exact: Qiskit Operator U(theta) applied with numpy)"
elif USE_STATEVECTOR:
    _sim_desc = "Statevector (exact, no shot noise)"
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
else:
    _sim_desc = f"Shot-based  Nm={Nm}  method={SIMULATOR_METHOD}"
print(f"  Simulation mode   : {_sim_desc}  (sim seed={SIM_SEED if SIM_SEED is not None else 'random'})")
if IBM_BACKEND is not None:
    print(f"  IBM backend       : {IBM_BACKEND}  (real quantum hardware)")
if RUN_TAG is not None:
    print(f"  Run tag           : {RUN_TAG}")
print(f"{'='*62}\n")


# =============================================================================
# DATA LOADING
# =============================================================================
# Reads signal and background CSV files, selects and orders events, normalises
# weights relative to the selected training set, and validates batch_size.

def load_events(filepath, label):
    """
    Read one CSV file.
    Returns:
        features, weights, labels, process_names
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(filepath)

    feats = []
    wts = []
    process_names = []
    skipped = 0

    with open(filepath) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            cols = line.split(",")

            try:
                if len(cols) < 14:
                    raise ValueError("Missing process column")

                features = [float(x) for x in cols[:12]]
                weight = float(cols[12])
                process = cols[13].strip()

                if not process:
                    raise ValueError("Empty process name")

            except (IndexError, ValueError):
                skipped += 1
                continue

            feats.append(features)
            wts.append(weight)
            process_names.append(process)

    if skipped:
        print(f"  Skipped {skipped} non-event lines in '{filepath}'")

    return feats, wts, [label] * len(feats), process_names


print("Loading data...")
s_feats, s_weights, s_labels, s_processes = load_events(
    signal_file, 1
)

b_feats, b_weights, b_labels, b_processes = load_events(
    background_file, 0
)
s_weights = np.array(s_weights, dtype=float)
b_weights = np.array(b_weights, dtype=float)
if s_weights.sum() == 0:
    print("Error: signal weight sum is zero.")
    sys.exit(1)
if b_weights.sum() == 0:
    print("Error: background weight sum is zero.")
    sys.exit(1)
print(f"  Loaded : {len(s_feats) + len(b_feats)} events ({len(s_feats)} signal, {len(b_feats)} background)")

# Combine and shuffle all events.
all_feats   = np.array(s_feats + b_feats)
all_weights = np.concatenate([s_weights, b_weights])
all_labels  = np.array(s_labels + b_labels, dtype=float)
all_processes = np.asarray(
    s_processes + b_processes,
    dtype=str
)
rng         = np.random.default_rng(seed=DATA_SHUFFLE_SEED)

if BALANCE_CLASSES and max_events is not None:
    n_each    = max_events // 2
    available = min(len(s_feats), len(b_feats))
    if n_each > available:
        smaller = 'signal' if len(s_feats) <= len(b_feats) else 'background'
        print(f"Error: BALANCE_CLASSES requested {n_each} per class but only "
              f"{available} {smaller} events available. "
              f"Set MAX_EVENTS <= {2*available} or BALANCE_CLASSES=False.")
        sys.exit(1)
    s_idx   = rng.permutation(len(s_feats))[:n_each]
    b_idx   = rng.permutation(len(b_feats))[:n_each]
    sel_proc = np.concatenate([np.asarray(s_processes)[s_idx],  np.asarray(b_processes)[b_idx]])
    sel_f   = np.concatenate([np.array(s_feats)[s_idx],               np.array(b_feats)[b_idx]])
    sel_w   = np.concatenate([s_weights[s_idx],                       b_weights[b_idx]])
    sel_l   = np.concatenate([np.array(s_labels, dtype=float)[s_idx], np.array(b_labels, dtype=float)[b_idx]])
    order   = rng.permutation(len(sel_f))
    processes = sel_proc[order]
    events  = sel_f[order]
    weights = sel_w[order]
    labels  = sel_l[order]
else:
    if max_events is not None and max_events > len(all_feats):
        print(f"Error: MAX_EVENTS={max_events} exceeds {len(all_feats)} available events.")
        sys.exit(1)
    order   = rng.permutation(len(all_feats))
    processes = all_processes[order]
    events  = all_feats[order]
    weights = all_weights[order]
    labels  = all_labels[order]
    if max_events is not None:
        processes = processes[:max_events]
        events  = events[:max_events]
        weights = weights[:max_events]
        labels  = labels[:max_events]

if EVENT_ORDER == "signal_first":
    sig_m = labels == 1
    bkg_m = labels == 0
    processes = np.concatenate([processes[sig_m],processes[bkg_m]])
    events  = np.concatenate([events[sig_m],  events[bkg_m]])
    weights = np.concatenate([weights[sig_m], weights[bkg_m]])
    labels  = np.concatenate([labels[sig_m],  labels[bkg_m]])
elif EVENT_ORDER == "background_first":
    sig_m = labels == 1
    bkg_m = labels == 0
    processes = np.concatenate([processes[bkg_m],processes[sig_m]])
    events  = np.concatenate([events[bkg_m],  events[sig_m]])
    weights = np.concatenate([weights[bkg_m], weights[sig_m]])
    labels  = np.concatenate([labels[bkg_m],  labels[sig_m]])

N_EVENTS = len(events)

# Preserve original weights before class balancing.
# Used later for physics yields and FOM.
train_physics_weights = weights.copy()

# Normalise weights: sum(w_S) = sum(w_B) = N(background events in training set).
# Done after selection so the balance is correct for the events actually trained on.
_sig_mask    = labels == 1
_bkg_mask    = labels == 0
_n_bkg_train = int(_bkg_mask.sum())
if _n_bkg_train > 0 and _sig_mask.sum() > 0:
    weights[_sig_mask] *= _n_bkg_train / np.sum(weights[_sig_mask])
    weights[_bkg_mask] *= _n_bkg_train / np.sum(weights[_bkg_mask])

print(f"  Using  : {N_EVENTS} events ({int(_sig_mask.sum())} signal, {_n_bkg_train} background)")
print(f"  Weight normalisation: sum(w_S) = sum(w_B) = {_n_bkg_train}")

# --- Feature scaling (Phase 0) ------------------------------------------------
# z-score: x' = (x - mean) / std, computed per variable on the training events only.
# Without it, the four GeV-scale variables (MET, pT jet1, HT, pT b-jet) carry ~99 %
# of the squared amplitudes after amplitude encoding.


FEAT_MEAN = None
FEAT_STD = None
FEAT_MIN = None
FEAT_MAX = None

def minmax_scale(x, feat_min, feat_max):
    """Scale features to [-1, 1] using training extrema."""
    feat_range = feat_max - feat_min

    scaled = np.divide(
        x - feat_min,
        feat_range,
        out=np.zeros_like(x, dtype=float),
        where=feat_range != 0
    )

    scaled = 2.0 * scaled - 1.0

    # Constant training features are mapped to zero.
    scaled[..., feat_range == 0] = 0.0

    return scaled


if FEATURE_SCALING == "zscore":
    FEAT_MEAN = events.mean(axis=0)
    FEAT_STD = events.std(axis=0)
    FEAT_STD[FEAT_STD == 0] = 1.0

    events = (events - FEAT_MEAN) / FEAT_STD

    print("  Feature scaling   : z-score (per variable, on training events)")
    print(f"  Mean after scaling: {np.round(events.mean(axis=0), 3)}")
    print(f"  Std  after scaling: {np.round(events.std(axis=0), 3)}")

elif FEATURE_SCALING == "minmax":
    FEAT_MIN = events.min(axis=0)
    FEAT_MAX = events.max(axis=0)

    events = minmax_scale(events, FEAT_MIN, FEAT_MAX)

    print("  Feature scaling   : min-max [-1, 1] (per variable, on training events)")
    print(f"  Min after scaling : {np.round(events.min(axis=0), 3)}")
    print(f"  Max after scaling : {np.round(events.max(axis=0), 3)}")
    print(f"  Mean after scaling: {np.round(events.mean(axis=0), 3)}")
    print(f"  Std after scaling : {np.round(events.std(axis=0), 3)}")

# --- Validation set (Phase 0) -------------------------------------------------
# Random subset of N_VAL events from the validation files. Never used for gradients;
# only to monitor loss and AUC. Standardised with the TRAINING mean/std.
vs_feats, vs_w, vs_l, vs_processes = load_events(
    os.path.join(effective_data_folder, VAL_SIG_FILE), 1)

vb_feats, vb_w, vb_l, vb_processes = load_events(
    os.path.join(effective_data_folder, VAL_BKG_FILE), 0)
val_events  = np.array(vs_feats + vb_feats)
val_weights = np.array(vs_w + vb_w, dtype=float)
val_labels  = np.array(vs_l + vb_l, dtype=float)
val_processes = np.asarray(vs_processes + vb_processes, dtype=str)
# Number of available events per process before validation selection
val_process_counts_full = {
    proc: int(np.sum(val_processes == proc))
    for proc in np.unique(val_processes)
}

if not (1 <= N_VAL <= len(val_events)):
    raise ValueError(
        f"Invalid N_VAL={N_VAL}. "
        f"Available validation events: {len(val_events)}."
    )

rng_val = np.random.default_rng(seed=DATA_SHUFFLE_SEED)

if BALANCE_VAL_CLASSES:
    if N_VAL % 2 != 0:
        raise ValueError(
            "Balanced validation requires an even N_VAL."
        )

    n_each_val = N_VAL // 2

    sig_idx = np.flatnonzero(val_labels == 1)
    bkg_idx = np.flatnonzero(val_labels == 0)

    if len(sig_idx) < n_each_val or len(bkg_idx) < n_each_val:
        raise ValueError(
            f"Not enough validation events: need {n_each_val} "
            f"per class, available {len(sig_idx)} signal "
            f"and {len(bkg_idx)} background."
        )

    selected_sig = rng_val.permutation(sig_idx)[:n_each_val]
    selected_bkg = rng_val.permutation(bkg_idx)[:n_each_val]

    val_idx = np.concatenate([selected_sig, selected_bkg])
    val_idx = rng_val.permutation(val_idx)

else:
    val_idx = rng_val.permutation(len(val_events))[:N_VAL]

val_processes = val_processes[val_idx]
val_events  = val_events[val_idx]
val_weights = val_weights[val_idx]
val_labels  = val_labels[val_idx]
# Preserve original validation weights before class balancing.
val_physics_weights = val_weights.copy()
# Number of selected events per process
val_process_counts_selected = {
    proc: int(np.sum(val_processes == proc))
    for proc in np.unique(val_processes)
}

# Same weight normalisation as the training set: sum(w_S) = sum(w_B) = N(background).
_vs = val_labels == 1
_vb = val_labels == 0
val_weights[_vs] *= _vb.sum() / val_weights[_vs].sum()
val_weights[_vb] *= _vb.sum() / val_weights[_vb].sum()

if FEATURE_SCALING == "zscore":
    val_events = (val_events - FEAT_MEAN) / FEAT_STD

elif FEATURE_SCALING == "minmax":
    val_events = minmax_scale(
        val_events, FEAT_MIN, FEAT_MAX
    )

print(f"  Validation : {N_VAL} events ({int(_vs.sum())} signal, {int(_vb.sum())} background)")

# --- Independent testing set ----------------------------------------

if RUN_TESTING:
    ts_feats, ts_w, ts_l, ts_processes = load_events(
        os.path.join(effective_data_folder, TEST_SIG_FILE), 1
    )

    tb_feats, tb_w, tb_l, tb_processes = load_events(
        os.path.join(effective_data_folder, TEST_BKG_FILE), 0
    )

    test_events = np.asarray(
        ts_feats + tb_feats,
        dtype=float
    )

    test_physics_weights = np.asarray(
        ts_w + tb_w,
        dtype=float
    )

    test_labels = np.asarray(
        ts_l + tb_l,
        dtype=int
    )

    test_processes = np.asarray(
        ts_processes + tb_processes,
        dtype=str
    )

    # Number of available events per process before testing selection
    test_process_counts_full = {
        proc: int(np.sum(test_processes == proc))
        for proc in np.unique(test_processes)
    }

    if N_TEST is not None:
        if not (1 <= N_TEST <= len(test_events)):
            raise ValueError("Invalid N_TEST")

        rng_test = np.random.default_rng(
            DATA_SHUFFLE_SEED + 1000
            if DATA_SHUFFLE_SEED is not None else None
        )

        test_idx = rng_test.permutation(
            len(test_events)
        )[:N_TEST]

        test_events = test_events[test_idx]
        test_physics_weights = test_physics_weights[test_idx]
        test_labels = test_labels[test_idx]
        test_processes = test_processes[test_idx]

    # Number of selected events per process
    test_process_counts_selected = {
        proc: int(np.sum(test_processes == proc))
        for proc in np.unique(test_processes)
    }

    # Apply the SAME scaling learned from training.
    if FEATURE_SCALING == "zscore":
        test_events = (
            test_events - FEAT_MEAN
        ) / FEAT_STD

    elif FEATURE_SCALING == "minmax":
        test_events = minmax_scale(
            test_events, FEAT_MIN, FEAT_MAX
        )

    print(
        f"  Testing: {len(test_events)} events "
        f"({np.sum(test_labels == 1)} signal, "
        f"{np.sum(test_labels == 0)} background)"
    )


# Resolve BATCH_SIZE fraction to an integer now that N_EVENTS is known.
if batch_size_is_fraction:
    _resolved = int(round(float(batch_size) * N_EVENTS))
    if _resolved < 1:
        print(f"Error: BATCH_SIZE={batch_size} resolves to {_resolved} events for {N_EVENTS} total, "
              f"which is < 1. Use a larger fraction.")
        sys.exit(1)
    batch_size = _resolved
    print(f"  Batch size (resolved) : {batch_size}  (= {batch_size/N_EVENTS*100:.1f}% of {N_EVENTS} events)")

# Validate that batch_size evenly divides the event count.
if N_EVENTS % batch_size != 0:
    divisors = [i for i in range(1, N_EVENTS + 1) if N_EVENTS % i == 0]
    print(f"\nError: batch_size={batch_size} does not evenly divide {N_EVENTS} events.")
    if batch_size_is_fraction:
        valid_fracs = [f"{d}/{N_EVENTS} = {d/N_EVENTS:.4f}" for d in divisors if 0 < d < N_EVENTS]
        print(f"  Valid batch sizes: {divisors}")
        print(f"  Valid fractions: {valid_fracs[:12]}")
    else:
        print(f"  Valid batch sizes for {N_EVENTS} events: {divisors}")
    sys.exit(1)

N_BATCHES_PER_ITER = N_EVENTS // batch_size
print(f"  Batches per N_iter : {N_BATCHES_PER_ITER}  (batch_size={batch_size})\n")


# =============================================================================
# QUANTUM PIPELINE
# =============================================================================
# Defines all quantum operations: amplitude embedding, transpiled circuit
# building, shot-based or statevector measurement, loss, and gradient via the
# parameter shift rule.

# --- Backend -----------------------------------------------------------------
# Select either the local AerSimulator or a real IBM Quantum computer.

if IBM_BACKEND is not None:
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as _IBMSampler
    except ImportError:
        print("Error: IBM_BACKEND is set but qiskit_ibm_runtime is not installed.")
        print("  Run: pip install qiskit-ibm-runtime")
        sys.exit(1)
    if IBM_TOKEN is not None:
        service = QiskitRuntimeService(token=IBM_TOKEN)
    else:
        service = QiskitRuntimeService()
    backend      = service.backend(IBM_BACKEND)
    _ibm_sampler = _IBMSampler(backend=backend)
    print(f"  Using real IBM Quantum hardware: {IBM_BACKEND}")
else:
    _ibm_sampler = None
    # max_parallel_experiments=0: use all available CPU cores when a batch of circuits
    # is submitted in a single backend.run() call. Gracefully degrades to sequential
    # execution if only one core is available. No effect in statevector mode.
    if SIM_SEED is not None:
        backend = AerSimulator(method=SIMULATOR_METHOD, seed_simulator=SIM_SEED,
                               max_parallel_experiments=0)
    else:
        backend = AerSimulator(method=SIMULATOR_METHOD, max_parallel_experiments=0)


# --- Preprocessing -----------------------------------------------------------

def preprocess_event(x_raw):
    """
    Pad the 12-dimensional feature vector to length 16 with zeros, then
    normalise to unit length to form a valid quantum-state amplitude vector.
    """
    x_padded = np.concatenate([x_raw, np.zeros(N_DIM - N_FEAT)])
    norm = np.linalg.norm(x_padded)
    if norm < 1e-12:
        raise ValueError("Feature vector has zero norm and cannot be normalised.")
    return x_padded / norm


# --- Amplitude embedding and circuit construction ----------------------------

def embed_state_in_qiskit(amplitudes):
    """Return a QuantumCircuit that prepares the given amplitude vector from |0000>."""
    qc = QuantumCircuit(N_QUBITS)
    qc.append(StatePreparation(amplitudes.tolist(), normalize=False), range(N_QUBITS))
    return qc


def build_event_circuit(amplitudes, theta_params):
    """
    Build and transpile the full circuit for one event: embedding + parameterised
    variational form. Transpiled once and reused across all passes by binding theta values
    via assign_parameters(), avoiding repeated transpilation overhead.
    """
    emb_qc  = embed_state_in_qiskit(amplitudes)
    full_qc, _ = variational_form_fn(emb_qc, list(theta_params), n_layers)
    if not USE_STATEVECTOR:
        full_qc.measure_all()
    return transpile(full_qc, backend)

#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
_Q0_ONE_IDX = np.array([k for k in range(N_DIM) if k & 1])

def _probs_hybrid(amplitudes, theta):
    amps = np.asarray(amplitudes, dtype = float)
    qc = QuantumCircuit(N_QUBITS)
    qc, _ = variational_form_fn(qc, [float(v) for v in theta], n_layers)
    U = Operator(qc).data
    psi = amps @ U.T
    return np.sum(np.abs(psi[:, _Q0_ONE_IDX]) ** 2, axis=1)
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX



def _run_circuits_batch(batch_circuits, theta):
    """
    Evaluate all circuits in batch_circuits at the given theta and return
    an np.array of P(qubit_0 = |1>) values, one per event.

    Statevector : exact P(|1>) — no backend call, no shot noise.
    IBM hardware: SamplerV2 (qiskit_ibm_runtime modern API), one run() call for the batch.
    Local Aer   : backend.run() for all circuits in a single call so AerSimulator can
                  parallelise across CPU cores (max_parallel_experiments=0).
    """
    #XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    #XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    if SIM_BACKEND == "hybrid":
        return _probs_hybrid(batch_circuits, theta)
    #XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    #XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    bound = [
        qc.assign_parameters({params[i]: float(v) for i, v in enumerate(theta)})
        for qc, params in batch_circuits
    ]
    if USE_STATEVECTOR:
        return np.array([
            float(Statevector.from_instruction(b).probabilities([0])[1])  # [0]=qubit index; [1]=P(qubit 0=|1>)
            for b in bound
        ])
    # Qiskit little-endian: bitstring is q_{n-1}...q_1 q_0, so k[-1] is qubit 0.
    if IBM_BACKEND is not None:
        result = _ibm_sampler.run(bound, shots=Nm).result()
        values = []
        for i in range(len(bound)):
            counts = result[i].data.meas.get_counts()
            total  = sum(counts.values())
            values.append(float(sum(v for k, v in counts.items() if k[-1] == '1') / total))
        return np.array(values)
    job    = backend.run(bound, shots=Nm)
    result = job.result()
    values = []
    for i in range(len(bound)):
        counts = result.get_counts(i)
        total  = sum(counts.values())
        values.append(float(sum(v for k, v in counts.items() if k[-1] == '1') / total))
    return np.array(values)


# --- Loss function -----------------------------------------------------------

def compute_loss(p_values, event_labels, event_weights):
    """
    Weighted binary cross-entropy over a set of events:
      L_K = (1/N) * sum_i { w_i * [-z_i*ln(y_i) - (1-z_i)*ln(1-y_i)] }
    N is the number of events passed in (batch size or full dataset size).
    Uses sklearn log_loss for the weighted sum, then divides by N.
    """
    N      = len(p_values)
    p_clip = np.clip(p_values, 1e-7, 1 - 1e-7)
    raw    = log_loss(event_labels, p_clip, normalize=False, sample_weight=event_weights, labels=[0, 1])
    return float(raw / N)


# --- Shift rule classification ------------------------------------------------

def gate_names_to_shift_rules(parameterized_gate_names):
    """
    Map gate names returned by the circuit function to parameter shift rules.
    Gate names 'rx', 'ry', 'rz' map to 'two_term'; 'crx', 'cry', 'crz' to 'four_term'.
    Raises ValueError for any gate with no known rule — no silent failure.
    """
    TWO_TERM_GATES  = {'rx', 'ry', 'rz'}
    FOUR_TERM_GATES = {'crx', 'cry', 'crz'}
    rules = []
    for name in parameterized_gate_names:
        if name in TWO_TERM_GATES:
            rules.append('two_term')
        elif name in FOUR_TERM_GATES:
            rules.append('four_term')
        else:
            raise ValueError(
                f"Gate '{name}' has no known parameter-shift rule. "
                f"Add its rule to gate_names_to_shift_rules before using it, "
                f"and add its gradient formula to compute_batch_gradient_and_loss."
            )
    return rules


# --- Batch gradient via parameter shift rule ---------------------------------

def compute_batch_gradient_and_loss(batch_circuits, batch_labels, batch_weights, theta,
                                    shift_rules):
    """
    Compute the gradient of the batch loss w.r.t. theta and the batch loss value.

    Steps:
      1. Forward pass: run all batch circuits at current theta -> p_current[j].
         The batch loss is computed here for free (no extra circuit runs needed).
      2. Per-event analytical gradient of loss w.r.t. P(|1>):
           dL_j/dp_j = w_j * (-z_j / p_j  +  (1-z_j) / (1-p_j))
      3. Per theta component k the correct exact shift rule is applied:
           two_term  : grad[k] = (1/N) * dot(dL_dp, (p+ - p-) / 2)
                       p± evaluated at theta ± π/2.
           four_term : grad[k] = (1/N) * dot(dL_dp, d1*(fa+−fa−) − d2*(fb+−fb−))
                       a-shifts ±π/2, b-shifts ±π, d1=1/2, d2=(√2−1)/4.
      Total circuit evaluations: (1 + 2*n_two + 4*n_four) * batch_size.

    Returns (gradient_array, batch_loss_scalar).
    batch_loss is the pre-step loss (computed before the Adam update).
    """
    N  = len(batch_circuits)
    D1 = 0.5
    D2 = (np.sqrt(2) - 1) / 4

    # Forward pass: all batch events in one backend.run() call.
    p_current  = _run_circuits_batch(batch_circuits, theta)
    batch_loss = compute_loss(p_current, batch_labels, batch_weights)

    # Analytical per-event gradient of loss w.r.t. P(|1>).
    p_clip = np.clip(p_current, 1e-7, 1 - 1e-7)
    dL_dp  = batch_weights * (
        -batch_labels / p_clip + (1 - batch_labels) / (1 - p_clip)
    )

    gradients = np.zeros(len(theta))
    for k in range(len(theta)):
        if shift_rules[k] == 'two_term':
            tp    = theta.copy(); tp[k] += np.pi / 2
            tm    = theta.copy(); tm[k] -= np.pi / 2
            p_plus   = _run_circuits_batch(batch_circuits, tp)
            p_minus  = _run_circuits_batch(batch_circuits, tm)
            dpdtheta = (p_plus - p_minus) / 2.0
        elif shift_rules[k] == 'four_term':
            ta_p = theta.copy(); ta_p[k] += np.pi / 2
            ta_m = theta.copy(); ta_m[k] -= np.pi / 2
            tb_p = theta.copy(); tb_p[k] += np.pi
            tb_m = theta.copy(); tb_m[k] -= np.pi
            f_ap = _run_circuits_batch(batch_circuits, ta_p)
            f_am = _run_circuits_batch(batch_circuits, ta_m)
            f_bp = _run_circuits_batch(batch_circuits, tb_p)
            f_bm = _run_circuits_batch(batch_circuits, tb_m)
            dpdtheta = D1 * (f_ap - f_am) - D2 * (f_bp - f_bm)
        else:
            raise ValueError(
                f"Unknown shift rule '{shift_rules[k]}' for parameter {k}. "
                f"Add its gradient formula to compute_batch_gradient_and_loss."
            )

        gradients[k] = float(np.dot(dL_dp, dpdtheta) / N)

    return gradients, batch_loss

# --- Figure of Merit ----------------------------------------------------------

def compute_fom(signal, background, systematic):
    """Asimov discovery significance with background systematics."""

    S = float(signal)
    B = float(background)
    f = float(systematic)

    if S < 0 or B < 0 or f < 0:
        raise ValueError("Invalid FOM inputs.")

    if B <= 0:
        return np.nan

    if S == 0:
        return 0.0

    if f == 0:
        z2 = 2.0 * (
            (S + B) * np.log1p(S / B) - S
        )
        return float(np.sqrt(max(z2, 0.0)))

    sigma2 = (f * B) ** 2

    term1 = (S + B) * np.log(
        ((S + B) * (B + sigma2)) /
        (B**2 + (S + B) * sigma2)
    )

    term2 = (B**2 / sigma2) * np.log1p(
        (sigma2 * S) /
        (B * (B + sigma2))
    )

    return float(np.sqrt(max(2.0 * (term1 - term2), 0.0)))

def apply_testing_split_factors(labels, physics_weights, processes):
    """Apply process-dependent splitting factors to testing weights."""

    labels = np.asarray(labels)
    physics_weights = np.asarray(physics_weights, dtype=float)
    processes = np.asarray(processes, dtype=str)

    if not (
        labels.shape == physics_weights.shape == processes.shape
    ):
        raise ValueError("Inconsistent testing array shapes.")

    signal_mask = labels == 1
    background_mask = labels == 0

    main_bkg_mask = background_mask & np.array([
        proc.startswith(FOM_MAIN_BKG_PREFIXES)
        for proc in processes
    ])

    small_bkg_mask = background_mask & np.array([
        proc.startswith(FOM_SMALL_BKG_PREFIXES)
        for proc in processes
    ])

    unknown_mask = background_mask & ~(
        main_bkg_mask | small_bkg_mask
    )

    if np.any(unknown_mask):
        raise ValueError(
            "Unknown background processes: "
            f"{np.unique(processes[unknown_mask]).tolist()}"
        )

    factors = np.ones(len(labels), dtype=float)

    factors[signal_mask] = FOM_TEST_SIGNAL_FACTOR
    factors[main_bkg_mask] = FOM_TEST_MAIN_BKG_FACTOR
    factors[small_bkg_mask] = FOM_TEST_SMALL_BKG_FACTOR

    corrected_weights = physics_weights * factors

    return corrected_weights

def apply_validation_split_factors(
    labels,
    physics_weights,
    processes,
    process_counts_full,
    process_counts_selected
):
    """
    Correct validation physics weights for:
      1. Original dataset splitting.
      2. Additional validation event selection.
    """

    labels = np.asarray(labels)
    physics_weights = np.asarray(
        physics_weights, dtype=float
    )
    processes = np.asarray(processes, dtype=str)

    if not (
        labels.shape
        == physics_weights.shape
        == processes.shape
    ):
        raise ValueError(
            "Inconsistent validation array shapes."
        )

    signal_mask = labels == 1
    background_mask = labels == 0

    main_bkg_mask = background_mask & np.array([
        proc.startswith(FOM_MAIN_BKG_PREFIXES)
        for proc in processes
    ])

    small_bkg_mask = background_mask & np.array([
        proc.startswith(FOM_SMALL_BKG_PREFIXES)
        for proc in processes
    ])

    unknown_mask = background_mask & ~(
        main_bkg_mask | small_bkg_mask
    )

    if np.any(unknown_mask):
        raise ValueError(
            "Unknown validation background processes: "
            f"{np.unique(processes[unknown_mask]).tolist()}"
        )

    # Original dataset splitting correction.
    split_factors = np.ones(len(labels), dtype=float)

    split_factors[signal_mask] = (
        FOM_VAL_SIGNAL_FACTOR
    )

    split_factors[main_bkg_mask] = (
        FOM_VAL_MAIN_BKG_FACTOR
    )

    split_factors[small_bkg_mask] = (
        FOM_VAL_SMALL_BKG_FACTOR
    )

    # Additional validation subset correction.
    subset_factors = np.ones(len(labels), dtype=float)

    for proc, n_full in process_counts_full.items():

        n_selected = process_counts_selected.get(proc, 0)

        if n_selected == 0:

            if proc.startswith(FOM_SMALL_BKG_PREFIXES):
                continue

            raise ValueError(
                f"Validation process '{proc}' has "
                f"{n_full} available events but none "
                "were selected. Increase N_VAL."
            )

        subset_factors[processes == proc] = (
            n_full / n_selected
        )

    corrected_weights = (
        physics_weights
        * split_factors
        * subset_factors
    )

    return corrected_weights


def compute_fom_yields(
    predictions,
    labels,
    physics_weights,
    cut,
    luminosity
):
    selected = predictions > cut

    signal_mask = selected & (labels == 1)
    background_mask = selected & (labels == 0)

    signal = luminosity * np.sum(
        physics_weights[signal_mask]
    )

    background = luminosity * np.sum(
        physics_weights[background_mask]
    )

    return float(signal), float(background)


def scan_fom(
    predictions,
    labels,
    physics_weights,
    luminosity,
    systematic,
    cuts
):
    results = []

    for cut in cuts:
        S, B = compute_fom_yields(
            predictions,
            labels,
            physics_weights,
            cut,
            luminosity
        )

        fom = compute_fom(S, B, systematic)

        results.append([cut, S, B, fom])

    return np.asarray(results, dtype=float)

def find_best_fom_cut(fom_results):
    """
    Return the cut that maximises the FOM,
    ignoring undefined or non-finite values.
    """

    valid_mask = np.isfinite(fom_results[:, 3])

    if not np.any(valid_mask):
        raise ValueError(
            "No valid FOM values were found."
        )

    valid_results = fom_results[valid_mask]

    best_idx = np.argmax(valid_results[:, 3])

    best_row = valid_results[best_idx]

    return {
        "cut": float(best_row[0]),
        "signal_yield": float(best_row[1]),
        "background_yield": float(best_row[2]),
        "fom": float(best_row[3])
    }



# --- Global evaluation (all events) ------------------------------------------

def evaluate_global_loss(circuit_list, event_labels, event_weights, theta, desc="Eval"):
    """
    Run all events at the given theta and return the global loss.
    Processes events in batch_size-sized chunks to limit memory usage while
    still submitting each chunk as a single backend.run() call for efficiency.
    """
    n_total  = len(circuit_list)
    p_values = np.empty(n_total)
    n_chunks = (n_total + batch_size - 1) // batch_size
    for c in tqdm(range(n_chunks), desc=f"  {desc}", unit="batch", leave=False):
        s = c * batch_size
        e = min(s + batch_size, n_total)
        p_values[s:e] = _run_circuits_batch(circuit_list[s:e], theta)
    return compute_loss(p_values, event_labels, event_weights)

def evaluate_set(circuit_list, event_labels, event_weights, theta):
    """Return (loss, weighted AUC, p_values) for a set of events at the given theta."""
    n_total  = len(circuit_list)
    p_values = np.empty(n_total)
    for s in range(0, n_total, 500):
        e = min(s + 500, n_total)
        p_values[s:e] = _run_circuits_batch(circuit_list[s:e], theta)
    loss = compute_loss(p_values, event_labels, event_weights)
    auc  = roc_auc_score(event_labels, p_values, sample_weight=event_weights)
    return loss, auc, p_values


# --- Output utilities --------------------------------------------------------

def record_final_circuit(theta_final):
    """Run the variational form once with the trained theta to record the gate sequence."""
    qc = QuantumCircuit(N_QUBITS)
    variational_form_fn(qc, np.array(theta_final), n_layers)
    gates = []
    for instr in qc.data:
        gates.append({
            'name'  : instr.operation.name,
            'qubits': [qc.find_bit(q).index for q in instr.qubits],
            'params': [float(p) for p in instr.operation.params],
        })
    return gates


def generate_theta_labels(gate_sequence):
    """Return a human-readable label for each parameterised gate in the variational form."""
    out = []
    for gate in gate_sequence:
        if gate['params']:
            name   = gate['name']
            qubits = gate['qubits']
            val    = gate['params'][0]
            if name in ('crz', 'crx', 'cry'):
                out.append(
                    f"CTRL-{name[1:].upper()}(ctrl=q{qubits[0]}, tgt=q{qubits[1]}) = {val:.6f} rad"
                )
            else:
                out.append(f"{name.upper()}(q{qubits[0]}) = {val:.6f} rad")
    return out


# =============================================================================
# TRAINING SETUP
# =============================================================================
# Pre-builds and transpiles one full circuit per event (embedding + variational
# form), initialises theta, and creates the sklearn Adam optimiser.

# Pre-build and transpile one full circuit per event (embedding + variational form).
# All N_iter passes reuse these transpiled circuits by binding parameter values.

#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if SIM_BACKEND == "hybrid":
    print(f"Hybrid backend: encoding {N_EVENTS} training and {len(val_events)} validation events...")
    all_circuits = np.array([preprocess_event(x_raw) for x_raw in events])
    val_circuits = np.array([preprocess_event(x_raw) for x_raw in val_events])
    if RUN_TESTING:
        test_circuits = np.asarray([
            preprocess_event(x_raw)
            for x_raw in test_events
        ])
    print()
else:
    print(f"Pre-building and transpiling circuits ({N_EVENTS} events)...")
    all_circuits = []
    for x_raw in tqdm(events, desc="Building", unit="event", leave=True):
        amplitudes   = preprocess_event(x_raw)
        theta_params = ParameterVector('theta', N_PARAMS)
        all_circuits.append((build_event_circuit(amplitudes, theta_params), theta_params))
    print()

    val_circuits = []
    if RUN_TESTING:
        test_circuits = []

        for x_raw in tqdm(
            test_events,
            desc="Building test",
            unit="event"
        ):
            amplitudes = preprocess_event(x_raw)

            theta_params = ParameterVector(
                "theta", N_PARAMS
            )

            test_circuits.append((
                build_event_circuit(
                    amplitudes,
                    theta_params
                ),
                theta_params
            ))
    for x_raw in tqdm(val_events, desc="Building val", unit="event", leave=True):
        amplitudes = preprocess_event(x_raw)
        theta_params = ParameterVector('theta', N_PARAMS)
        val_circuits.append((build_event_circuit(amplitudes, theta_params), theta_params))
    print()
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

# Classify each theta parameter by the shift rule its gate requires.
_dummy_qc = QuantumCircuit(N_QUBITS)
_, parameterized_gate_names = variational_form_fn(_dummy_qc, [0.0] * N_PARAMS, n_layers)
shift_rules = gate_names_to_shift_rules(parameterized_gate_names)
_n_two  = shift_rules.count('two_term')
_n_four = shift_rules.count('four_term')
print(f"  Shift rule classification: {_n_two} two-term (Rx/Ry/Rz), "
      f"{_n_four} four-term (CRx/CRy/CRz)\n")

# Initialise theta uniformly in [-pi, pi].
rng_theta     = np.random.default_rng(seed=THETA_INIT_SEED)
theta_current = rng_theta.uniform(-np.pi, np.pi, N_PARAMS)

# Initialise sklearn AdamOptimizer.
# params is a list containing theta_current; update_params() modifies it in place.
optimizer = AdamOptimizer(
    params             = [theta_current],
    learning_rate_init = ALPHA,
    beta_1             = BETA1,
    beta_2             = BETA2,
    epsilon            = EPSILON,
)

# Storage for checkpoint results.
global_eval_results = {}   # key: "start" or str(n_iter) -> loss value (float)
batch_eval_results  = {}   # key: "start" or str(n_iter) -> loss value (float)

history = []   # one entry per epoch, written to history.csv at the end
train_p_final = None

def record_epoch(epoch):
    global train_p_final

    tr_loss, tr_auc, tr_p = evaluate_set(
        all_circuits, labels, weights, theta_current
    )

    va_loss, va_auc, va_p = evaluate_set(
        val_circuits, val_labels, val_weights, theta_current
    )

    history.append({
        "epoch": epoch,
        "step": epoch * N_BATCHES_PER_ITER,
        "train_loss": tr_loss,
        "train_auc": tr_auc,
        "val_loss": va_loss,
        "val_auc": va_auc
    })

    if GENERATE_PLOTS and epoch == n_iter:
        train_p_final = tr_p.copy()

    tqdm.write(
        f"  [epoch {epoch:>3}]  "
        f"train loss={tr_loss:.4f} auc={tr_auc:.4f}"
        f"   val loss={va_loss:.4f} auc={va_auc:.4f}"
    )

    return va_p

n_width     = len(str(n_iter))
label_width = max(5, n_width)   # "start" is 5 chars; ensures [n=start] aligns with [n=  N]

print(f"Starting training: {n_iter} passes x {N_BATCHES_PER_ITER} batches "
      f"x {batch_size} events/batch")
print(f"  Simulation : {_sim_desc}")
print(f"  Adam       : sklearn AdamOptimizer, Kingma & Ba 2014  "
      f"alpha={ALPHA}  beta1={BETA1}  beta2={BETA2}\n")


# =============================================================================
# PRE-TRAINING EVALUATIONS  ("start" checkpoints, before any Adam step)
# =============================================================================

if global_do_start or batch_do_start:
    _b_start = "--------"
    _g_start = "--------"
    if global_do_start:
        loss = evaluate_global_loss(
            all_circuits, labels, weights, theta_current, desc="  Global [start]"
        )
        global_eval_results["start"] = float(loss)
        _g_start = f"{loss:.6f}"
    if batch_do_start:
        # Evaluate the first batch with the initial random theta before any Adam step.
        p_start    = _run_circuits_batch(all_circuits[:batch_size], theta_current)
        loss_start = compute_loss(p_start, labels[:batch_size], weights[:batch_size])
        batch_eval_results["start"] = float(loss_start)
        _b_start = f"{loss_start:.6f}"
    print(f"  [n={'start':>{label_width}}]  batch = {_b_start}   GLOBAL = {_g_start}")
    print()


# =============================================================================
# TRAINING LOOP
# =============================================================================
# Runs N_iter passes over all events. Each pass sweeps through N_BATCHES_PER_ITER
# mini-batches, computing one batch gradient and taking one Adam step per batch.

val_p_final = record_epoch(0)

last_batch_loss = None

pass_bar = tqdm(total=n_iter, desc="Training", unit="pass", position=0, leave=True)

for current_iter in range(1, n_iter + 1):

    # Optionally reshuffle the event order at the start of each pass after the first.
    if RESHUFFLE_BETWEEN_PASSES and current_iter > 1:
        if PASS_RESHUFFLE_SEED is not None:
            rng_reshuffle = np.random.default_rng(seed=PASS_RESHUFFLE_SEED + current_iter)
        else:
            rng_reshuffle = np.random.default_rng()
        perm          = rng_reshuffle.permutation(N_EVENTS)
        pass_circuits = [all_circuits[i] for i in perm]
        pass_labels   = labels[perm]
        pass_weights  = weights[perm]
    else:
        pass_circuits = all_circuits
        pass_labels   = labels
        pass_weights  = weights

    # Sweep through all batches for this pass, with a per-batch progress bar.
    with tqdm(range(N_BATCHES_PER_ITER),
              desc=f"  Pass {current_iter:{n_width}d}/{n_iter}",
              unit="batch", leave=False, position=1) as batch_bar:
        for batch_idx in batch_bar:
            start = batch_idx * batch_size
            end   = start + batch_size

            b_circuits = pass_circuits[start:end]
            b_labels   = pass_labels[start:end]
            b_weights  = pass_weights[start:end]

            # Compute gradient and pre-step batch loss via parameter shift rule.
            grad, current_batch_loss = compute_batch_gradient_and_loss(
                b_circuits, b_labels, b_weights, theta_current, shift_rules
            )

            # One Adam step: sklearn AdamOptimizer updates theta_current in place.
            optimizer.update_params([theta_current], [grad])

            # Track the last batch loss of this pass for BATCH_EVAL_CHECKPOINTS.
            last_batch_loss = current_batch_loss

    pass_bar.update(1)

    val_p_final = record_epoch(current_iter)

    # Eval checkpoints: batch (last batch pre-step loss) and/or global (all events).
    # Both are shown on the same line for easy comparison.
    if current_iter in batch_ckpt_set or current_iter in global_ckpt_set:
        _b_str = "--------"
        _g_str = "--------"
        if current_iter in batch_ckpt_set:
            batch_eval_results[str(current_iter)] = float(last_batch_loss)
            _b_str = f"{last_batch_loss:.6f}"
        if current_iter in global_ckpt_set:
            g_loss = evaluate_global_loss(
                all_circuits, labels, weights, theta_current,
                desc=f"  Global [n={current_iter:{n_width}d}]"
            )
            global_eval_results[str(current_iter)] = float(g_loss)
            _g_str = f"{g_loss:.6f}"
        tqdm.write(
            f"  [n={current_iter:{label_width}d}]  batch = {_b_str}   GLOBAL = {_g_str}"
        )

pass_bar.close()
theta_final   = theta_current.tolist()
gate_sequence = record_final_circuit(theta_final)
theta_labels  = generate_theta_labels(gate_sequence)

# --- Final validation FOM and cut optimisation ----------------------

if GENERATE_FOM:

    print("\nEvaluating validation Figure of Merit...")

    cuts = np.arange(
        FOM_CUT_MIN,
        FOM_CUT_MAX + FOM_CUT_STEP / 2,
        FOM_CUT_STEP
    )

    val_fom_weights = apply_validation_split_factors(
        val_labels,
        val_physics_weights,
        val_processes,
        val_process_counts_full,
        val_process_counts_selected
    )

    # Select the signal mass point used for the FOM.
    # Keep all background events.

    val_signal_mask = (
        (val_labels == 1)
        & (val_processes == FOM_SIGNAL_PROCESS)
        )

    if not np.any(val_signal_mask):
        raise ValueError(
            f"Signal process '{FOM_SIGNAL_PROCESS}' "
            "not found in the validation sample."
    )

    val_fom_mask = (
        (val_labels == 0) | val_signal_mask
    )

    print(f"  FOM signal process: {FOM_SIGNAL_PROCESS}")
    print(f"  FOM signal events : {np.sum(val_signal_mask)}")
    print(f"  FOM bkg events    : {np.sum(val_labels == 0)}")

    val_fom_results = scan_fom(
        val_p_final[val_fom_mask],
        val_labels[val_fom_mask],
        val_fom_weights[val_fom_mask],
        FOM_LUMINOSITY,
        FOM_SYSTEMATIC,
        cuts
    )

    best_val_fom = find_best_fom_cut(
        val_fom_results
    )

    optimal_cut = best_val_fom["cut"]

    print(
        f"  Optimal validation cut : "
        f"{optimal_cut:.6f}"
    )

    print(
        f"  Maximum validation FOM : "
        f"{best_val_fom['fom']:.6f}"
    )

    print(
        f"  Validation signal yield: "
        f"{best_val_fom['signal_yield']:.6f}"
    )

    print(
        f"  Validation background yield: "
        f"{best_val_fom['background_yield']:.6f}"
    )

# --- Final testing evaluation ---------------------------------------

if RUN_TESTING:
    print("\nEvaluating independent testing sample...")

    test_predictions = np.empty(
        len(test_circuits),
        dtype=float
    )

    theta_eval = np.asarray(
        theta_final,
        dtype=float
    )

    for start in range(0, len(test_circuits), 500):
        end = min(start + 500, len(test_circuits))

        test_predictions[start:end] = _run_circuits_batch(
            test_circuits[start:end],
            theta_eval
        )

    test_auc = roc_auc_score(
        test_labels,
        test_predictions,
        sample_weight=test_physics_weights
    )

    test_auc_unweighted = roc_auc_score(
        test_labels,
        test_predictions
    )

    print(f"  Testing weighted AUC   : {test_auc:.6f}")
    print(f"  Testing unweighted AUC : {test_auc_unweighted:.6f}")

    if GENERATE_FOM:

        if N_TEST is not None:
            raise ValueError(
                "Final testing FOM requires the full "
                "testing sample (N_TEST=None)."
            )

        test_fom_weights = apply_testing_split_factors(
            test_labels,
            test_physics_weights,
            test_processes
            )

        test_signal_mask = (
            (test_labels == 1)
            & (test_processes == FOM_SIGNAL_PROCESS)
        )

        if not np.any(test_signal_mask):
            raise ValueError(
                f"Signal process '{FOM_SIGNAL_PROCESS}' "
                "not found in the testing sample."
            )

        test_fom_mask = (
            (test_labels == 0) | test_signal_mask
        )

        test_signal, test_background = compute_fom_yields(
            test_predictions[test_fom_mask],
            test_labels[test_fom_mask],
            test_fom_weights[test_fom_mask],
            optimal_cut,
            FOM_LUMINOSITY
        )

        test_fom_at_val_cut = compute_fom(
            test_signal,
            test_background,
            FOM_SYSTEMATIC
        )

        print(
            f"  Applied validation cut : "
            f"{optimal_cut:.6f}"
        )

        print(
            f"  Testing signal yield   : "
            f"{test_signal:.6f}"
        )

        print(
            f"  Testing background yield: "
            f"{test_background:.6f}"
        )

        print(
            f"  Final testing FOM      : "
            f"{test_fom_at_val_cut:.6f}"
        )


# =============================================================================
# OUTPUT GENERATION
# =============================================================================
# Writes the results JSON and a standalone classifier script to a timestamped
# folder named after the circuit, layers, training settings, and run time.

timestamp  = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
_base_name = (f"circuit{circuit_number}_layers{n_layers}_"
              f"{n_iter}iter_batch{batch_size}_alpha{ALPHA}_{timestamp}")
output_dir = f"{RUN_TAG}_{_base_name}" if RUN_TAG is not None else _base_name
os.makedirs(output_dir, exist_ok=True)
print(f"\nSaving outputs to: {output_dir}/")

# --- JSON results file -------------------------------------------------------

json_path = os.path.join(output_dir, "results.json")

results = {
    "run_info": {
        "circuits_library"        : circuits_name_only,
        "signal_file"             : sig_name_only,
        "background_file"         : bkg_name_only,
        "data_folder"             : data_folder_name,
        "timestamp"               : timestamp,
        "n_signal"                : len(s_feats),
        "n_background"            : len(b_feats),
        "n_events_loaded"         : len(all_feats),
        "n_events_used"           : N_EVENTS,
        "max_events_limit"        : max_events,
        "BALANCE_CLASSES"         : BALANCE_CLASSES,
        "BALANCE_VAL_CLASSES": BALANCE_VAL_CLASSES,
        "FEATURE_SCALING" : FEATURE_SCALING,
        "feature_mean"    : FEAT_MEAN.tolist() if FEAT_MEAN is not None else None,
        "feature_std"     : FEAT_STD.tolist() if FEAT_STD is not None else None,
        "feature_min"     : FEAT_MIN.tolist() if FEAT_MIN is not None else None,
        "feature_max"     : FEAT_MAX.tolist() if FEAT_MAX is not None else None,
        "EVENT_ORDER"             : EVENT_ORDER,
        "DATA_SHUFFLE_SEED"       : DATA_SHUFFLE_SEED,
        "RESHUFFLE_BETWEEN_PASSES": RESHUFFLE_BETWEEN_PASSES,
        "PASS_RESHUFFLE_SEED"     : PASS_RESHUFFLE_SEED,
        "N_ITER"                  : n_iter,
        "BATCH_SIZE_IS_FRACTION"  : BATCH_SIZE_IS_FRACTION,
        "BATCH_SIZE"              : batch_size,
        "N_BATCHES_PER_ITER"      : N_BATCHES_PER_ITER,
        "ALPHA"                   : ALPHA,
        "BETA1"                   : BETA1,
        "BETA2"                   : BETA2,
        "EPSILON"                 : EPSILON,
        "adam_formulation"        : "sklearn_AdamOptimizer_Kingma_Ba_2014",
        "THETA_INIT_SEED"         : THETA_INIT_SEED,
        "GLOBAL_EVAL_CHECKPOINTS" : sorted(global_ckpt_set),
        "GLOBAL_EVAL_STEP"        : GLOBAL_EVAL_STEP,
        "BATCH_EVAL_CHECKPOINTS"  : sorted(batch_ckpt_set),
        "BATCH_EVAL_STEP"         : BATCH_EVAL_STEP,
        "USE_STATEVECTOR"         : USE_STATEVECTOR,
        "SIMULATOR_METHOD"        : SIMULATOR_METHOD,
        "Nm"                      : Nm,
        "SIM_SEED"                : SIM_SEED,
        "IBM_BACKEND"             : IBM_BACKEND,
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
        "SIM_BACKEND"             : SIM_BACKEND,
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
        "RUN_TAG"                 : RUN_TAG,
        "RUN_TESTING": RUN_TESTING,
        "N_VAL": N_VAL,
        "N_TEST": N_TEST if RUN_TESTING else None,
        "TEST_SIG_FILE": TEST_SIG_FILE if RUN_TESTING else None,
        "TEST_BKG_FILE": TEST_BKG_FILE if RUN_TESTING else None,
        "n_val_signal": int(np.sum(val_labels == 1)),
        "n_val_background": int(np.sum(val_labels == 0)),
        "n_test_signal": int(np.sum(test_labels == 1)) if RUN_TESTING else None,
        "n_test_background": int(np.sum(test_labels == 0)) if RUN_TESTING else None,
        "val_process_counts_full": val_process_counts_full,
        "val_process_counts_selected": val_process_counts_selected,
        "test_process_counts_full": (test_process_counts_full if RUN_TESTING else None),
        "test_process_counts_selected": (test_process_counts_selected if RUN_TESTING else None),
        "GENERATE_FOM": GENERATE_FOM,
        "FOM_LUMINOSITY": FOM_LUMINOSITY,
        "FOM_SYSTEMATIC": FOM_SYSTEMATIC,
        "FOM_VAL_SIGNAL_FACTOR": FOM_VAL_SIGNAL_FACTOR,
        "FOM_VAL_MAIN_BKG_FACTOR": FOM_VAL_MAIN_BKG_FACTOR,
        "FOM_VAL_SMALL_BKG_FACTOR": FOM_VAL_SMALL_BKG_FACTOR,
        "FOM_CUT_SELECTION_DATASET": "validation",
        "FOM_VALIDATION_SUBSET_CORRECTION": "per_process",
        "FOM_TEST_SIGNAL_FACTOR": FOM_TEST_SIGNAL_FACTOR,
        "FOM_TEST_MAIN_BKG_FACTOR": FOM_TEST_MAIN_BKG_FACTOR,
        "FOM_TEST_SMALL_BKG_FACTOR": FOM_TEST_SMALL_BKG_FACTOR,
        "FOM_CUT_STEP": FOM_CUT_STEP,
        "FOM_CUT_MIN" : FOM_CUT_MIN,
        "FOM_CUT_MAX" : FOM_CUT_MAX,
        "FOM_SIGNAL_PROCESS": FOM_SIGNAL_PROCESS
    },
    "circuit": {
        "circuit_number"     : circuit_number,
        "circuit_description": circuit_description,
        "n_layers"           : n_layers,
        "fixed_params"       : fixed_params,
        "layer_params"       : layer_params,
        "total_params"       : N_PARAMS,
    },
    "output": {
        "theta_final"            : theta_final,
        "theta_labels"           : theta_labels,
        "global_eval_checkpoints": global_eval_results,
        "batch_eval_checkpoints" : batch_eval_results,
        "optimal_validation_cut": (
            optimal_cut if GENERATE_FOM else None
            ),
        "maximum_validation_fom": (
            best_val_fom["fom"] if GENERATE_FOM else None
            ),
        "testing_fom_at_validation_cut": (
            float(test_fom_at_val_cut)
            if GENERATE_FOM
            and RUN_TESTING
            and np.isfinite(test_fom_at_val_cut)
            else None
            ),
    },
}

with open(json_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"  [1/2] Results JSON : {json_path}")

# --- Phase 0 outputs: learning curves and validation predictions -------------
hist_path = os.path.join(output_dir, "history.csv")
with open(hist_path, "w") as f:
    f.write("epoch,step,train_loss,train_auc,val_loss,val_auc\n")
    for h in history:
        f.write(f"{h['epoch']},{h['step']},{h['train_loss']:.6f},{h['train_auc']:.6f},"
                f"{h['val_loss']:.6f},{h['val_auc']:.6f}\n")

pred_path = os.path.join(output_dir, "val_predictions.csv")

with open(pred_path, "w") as f:
    f.write("label,weight,physics_weight,process,p\n")

    for z, w, w_phys, proc, p in zip(
        val_labels,
        val_weights,
        val_physics_weights,
        val_processes,
        val_p_final
    ):
        f.write(
            f"{int(z)},{w:.16g},{w_phys:.16g},"
            f"{proc},{p:.16g}\n"
        )

print(f"  History      : {hist_path}")
print(f"  Val preds    : {pred_path}")

if GENERATE_PLOTS:
    train_pred_path = os.path.join(
        output_dir, "train_predictions.csv"
    )

    with open(train_pred_path, "w") as f:
        f.write("label,weight,p\n")

        for z, w, p in zip(labels, weights, train_p_final):
            f.write(f"{int(z)},{w:.16g},{p:.16g}\n")

    print(f"  Train preds  : {train_pred_path}")

if RUN_TESTING:
    test_pred_path = os.path.join(
        output_dir,
        "test_predictions.csv"
    )

    with open(test_pred_path, "w") as f:
        f.write("label,physics_weight,process,p\n")

        for z, w, proc, p in zip(
            test_labels,
            test_physics_weights,
            test_processes,
            test_predictions
        ):
            f.write(
                f"{int(z)},{w:.16g},{proc},{p:.16g}\n"
            )

    print(f"  Test preds: {test_pred_path}")



# --- Figure of Merit evaluation ----------------------------------------------
# columns:
# 0 = cut
# 1 = signal yield
# 2 = background yield
# 3 = FOM

if GENERATE_FOM:

    fom_dir = os.path.join(output_dir, "fom")
    os.makedirs(fom_dir, exist_ok=True)

    # --- Validation FOM curve ---------------------------------------

    val_fom_csv_path = os.path.join(
        fom_dir, "fom_validation.csv"
    )

    np.savetxt(
        val_fom_csv_path,
        val_fom_results,
        delimiter=",",
        header="cut,signal_yield,background_yield,fom",
        comments=""
    )

    fom_summary = {
        "dataset": (
            "validation_and_testing"
            if RUN_TESTING else "validation"
        ),

        "cut_selection_dataset": "validation",

        "luminosity": FOM_LUMINOSITY,
        "background_systematic": FOM_SYSTEMATIC,

        "cut_min": FOM_CUT_MIN,
        "cut_max": FOM_CUT_MAX,
        "cut_step": FOM_CUT_STEP,
        "n_cuts": int(len(cuts)),

        "main_background_prefixes": list(
            FOM_MAIN_BKG_PREFIXES
        ),

        "small_background_prefixes": list(
            FOM_SMALL_BKG_PREFIXES
        ),

        "validation_splitting_factors": {
            "signal": FOM_VAL_SIGNAL_FACTOR,
            "main_background": FOM_VAL_MAIN_BKG_FACTOR,
            "small_background": FOM_VAL_SMALL_BKG_FACTOR
        },

        "validation_subset_correction": "per_process",

        "validation_process_counts_full":
            val_process_counts_full,

        "validation_process_counts_selected":
            val_process_counts_selected,

        "n_val_events": int(len(val_labels)),

        "n_val_signal": int(
            np.sum(val_labels == 1)
        ),

        "n_val_background": int(
            np.sum(val_labels == 0)
        ),

        "optimal_validation_cut": optimal_cut,

        "maximum_validation_fom":
            best_val_fom["fom"],

        "validation_signal_yield":
            best_val_fom["signal_yield"],

        "validation_background_yield":
            best_val_fom["background_yield"],

        "signal_process": FOM_SIGNAL_PROCESS
    }

    print(
        f"  Validation FOM curve saved: "
        f"{val_fom_csv_path}"
    )

    # --- Testing FOM curve (diagnostic only) -------------------------

    if RUN_TESTING:

        test_fom_results = scan_fom(
            test_predictions[test_fom_mask],
            test_labels[test_fom_mask],
            test_fom_weights[test_fom_mask],
            FOM_LUMINOSITY,
            FOM_SYSTEMATIC,
            cuts
        )
        test_fom_csv_path = os.path.join(
            fom_dir, "fom_testing.csv"
        )

        np.savetxt(
            test_fom_csv_path,
            test_fom_results,
            delimiter=",",
            header="cut,signal_yield,background_yield,fom",
            comments=""
        )

        fom_summary.update({

            "n_test_events": int(len(test_labels)),

            "n_test_signal": int(
                np.sum(test_labels == 1)
            ),

            "n_test_background": int(
                np.sum(test_labels == 0)
            ),

            "splitting_factors": {
                "signal": FOM_TEST_SIGNAL_FACTOR,
                "main_background": FOM_TEST_MAIN_BKG_FACTOR,
                "small_background": FOM_TEST_SMALL_BKG_FACTOR
            },

            "weighted_test_auc": float(test_auc),

            "unweighted_test_auc": float(
                test_auc_unweighted
            ),

            "testing_cut": optimal_cut,

            "testing_signal_yield": float(
                test_signal
            ),

            "testing_background_yield": float(
                test_background
            ),

            "testing_fom_at_validation_cut": (
                float(test_fom_at_val_cut)
                if np.isfinite(test_fom_at_val_cut)
                else None
            ),

            "testing_curve_purpose": "diagnostic_only",

            "n_val_fom_events": int(
                np.sum(val_fom_mask)
            ),

            "n_val_fom_signal": int(
                np.sum(val_signal_mask)
            ),

            "n_val_fom_background": int(
                np.sum(val_labels == 0)
            ),
        })

        print(
            f"  Testing FOM curve saved: "
            f"{test_fom_csv_path}"
        )

    # --- Save FOM summary -------------------------------------------

    fom_json_path = os.path.join(
        fom_dir, "fom_results.json"
    )

    with open(fom_json_path, "w") as f:
        json.dump(fom_summary, f, indent=2)

    print(
        f"  FOM summary saved: "
        f"{fom_json_path}"
    )


# --- Standalone classifier script --------------------------------------------

def gate_to_qiskit_line(gate):
    """Convert a recorded gate dict to one line of Qiskit Python code."""
    name   = gate['name']
    qubits = gate['qubits']
    params = gate['params']
    if name == 'cx':
        return f"    qc.cx({qubits[0]}, {qubits[1]})"
    elif name == 'cz':
        return f"    qc.cz({qubits[0]}, {qubits[1]})"
    elif name == 'h':
        return f"    qc.h({qubits[0]})"
    elif name in ('crz', 'crx', 'cry') and params:
        return f"    qc.{name}({params[0]:.10f}, {qubits[0]}, {qubits[1]})"
    elif params:
        return f"    qc.{name}({params[0]:.10f}, {qubits[0]})"
    else:
        return f"    # Unrecognised gate {name} on {qubits}"


gate_lines     = "\n".join(gate_to_qiskit_line(g) for g in gate_sequence)
# Add one extra level of indentation so gate_lines land inside classify() after textwrap.dedent.
gate_lines_cls = textwrap.indent(gate_lines, "    ")
theta_literal  = repr(theta_final)
labels_literal = repr(theta_labels)
# Phase 0: standardisation constants (training mean/std) baked into the classifier.
mean_literal = repr(FEAT_MEAN.tolist()) if FEAT_MEAN is not None else "None"
std_literal  = repr(FEAT_STD.tolist()) if FEAT_STD is not None else "None"
min_literal  = repr(FEAT_MIN.tolist()) if FEAT_MIN is not None else "None"
max_literal  = repr(FEAT_MAX.tolist()) if FEAT_MAX is not None else "None"

# Human-readable simulation label for the header comment.
if IBM_BACKEND is not None:
    _sim_label = f"IBM hardware ({IBM_BACKEND})  Nm={Nm} shots"
elif USE_STATEVECTOR:
    _sim_label = "statevector (exact, no shot noise)"
else:
    _sim_label = f"shot-based  Nm={Nm}"

classifier_script = textwrap.dedent(f"""\
    # classifier.py  —  standalone classifier generated by PQC_phase0.py
    #
    # Training info (read-only, do not modify):
    #   Timestamp  : {timestamp}
    #   Circuit    : [{circuit_number}] {circuit_description}
    #   Layers     : {n_layers}  |  Parameters: {N_PARAMS}
    #   Events     : {N_EVENTS}  |  N_iter: {n_iter}  |  Batch size: {batch_size}
    #   Simulation : {_sim_label}
    #   Adam       : alpha={ALPHA}  beta1={BETA1}  beta2={BETA2}
    #                epsilon={EPSILON}  theta_init_seed={THETA_INIT_SEED}
    #   Scaling    : {FEATURE_SCALING}
    #
    # Input: RAW features (as in the CSV files). The standardisation used in training
    # (if any) is applied automatically in preprocess().
    #
    # Usage:
    #   python classifier.py              — classify one event (set your_event_features below)
    #   python classifier.py events.csv  — classify all events in a CSV file
    #                                       (col 0-11: features; col 12+: ignored)
    #
    # Requirements: qiskit, qiskit-aer, numpy
    #               Optional for IBM hardware: qiskit-ibm-runtime

    import sys
    import csv
    import numpy as np
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import StatePreparation
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator

    # ---- Inference settings baked in from training (do not modify) ---------------
    N_QUBITS        = {N_QUBITS}
    N_FEAT          = {N_FEAT}
    N_DIM           = {N_DIM}
    USE_STATEVECTOR = {USE_STATEVECTOR}   # True = exact statevector; False = shot-based
    Nm              = {Nm}                # shots per call (used when USE_STATEVECTOR=False and IBM=None)

    # ---- IBM Quantum backend (name baked in; credentials NOT stored here) --------
    # If training used IBM hardware, IBM_BACKEND holds the backend name.
    # Set IBM_TOKEN below to run inference on that hardware; leave as None for local simulation.
    IBM_BACKEND = {repr(IBM_BACKEND)}
    IBM_TOKEN   = None   # <-- fill in your IBM Quantum API token if you want to use IBM hardware

    # ---- Trained parameters (baked in as literals inside the circuit below) ------
    THETA_FINAL  = {theta_literal}
    THETA_LABELS = {labels_literal}
    CLASSIFICATION_CUT = {repr(optimal_cut if GENERATE_FOM else 0.5)}

    # ---- Feature scaling from training (do not modify) -------------------
    FEATURE_SCALING = {repr(FEATURE_SCALING)}
    FEATURE_MEAN = {mean_literal}
    FEATURE_STD  = {std_literal}
    FEATURE_MIN  = {min_literal}
    FEATURE_MAX  = {max_literal}

    # Warn if the classifier was trained on IBM hardware but no token is provided.
    if IBM_BACKEND is not None and IBM_TOKEN is None:
        print(f"Warning: this classifier was trained on IBM hardware ({{IBM_BACKEND}}).")
        print( "         IBM_TOKEN is None — running with local AerSimulator instead.")
        print( "         Set IBM_TOKEN above to run inference on the original hardware.")

    
    def preprocess(x_raw):
        # Apply the feature scaling learned during training.
        x = np.asarray(x_raw, dtype=float)

        if FEATURE_SCALING == "zscore":
            x = (x - np.asarray(FEATURE_MEAN)) / np.asarray(FEATURE_STD)

        elif FEATURE_SCALING == "minmax":
            feat_min = np.asarray(FEATURE_MIN)
            feat_max = np.asarray(FEATURE_MAX)
            feat_range = feat_max - feat_min

            x = np.divide(
                x - feat_min,
                feat_range,
                out=np.zeros_like(x, dtype=float),
                where=feat_range != 0
            )

            x = 2.0 * x - 1.0
            x[feat_range == 0] = 0.0

        # Zero-padding and L2 normalisation for amplitude embedding.
        x_padded = np.concatenate([x, np.zeros(N_DIM - N_FEAT)])
        norm = np.linalg.norm(x_padded)

        if norm < 1e-12:
            raise ValueError("Zero-norm feature vector — cannot embed.")

        return x_padded / norm


    def classify(features):
        # Build the full PQC for one event: amplitude embedding + variational form.
        # The trained rotation angles are baked into the gate lines below as literals.
        amplitudes = preprocess(features)
        qc = QuantumCircuit(N_QUBITS)
        qc.append(StatePreparation(amplitudes.tolist(), normalize=False), range(N_QUBITS))
{gate_lines_cls}
        # Evaluate P(qubit 0 = |1>) using the same method as training.
        if IBM_BACKEND is not None and IBM_TOKEN is not None:
            # Run on real IBM Quantum hardware using the backend used during training.
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
            service    = QiskitRuntimeService(channel="ibm_quantum", token=IBM_TOKEN)
            hw_backend = service.backend(IBM_BACKEND)
            qc.measure_all()
            qc_t       = transpile(qc, hw_backend)
            with SamplerV2(backend=hw_backend) as sampler:
                result = sampler.run([qc_t], shots=Nm).result()
            counts = result[0].data.meas.get_counts()
            total  = sum(counts.values())
            return float(sum(v for k, v in counts.items() if k[-1] == '1') / total)
        elif USE_STATEVECTOR:
            # Exact evaluation — same as training when USE_STATEVECTOR=True.
            return float(Statevector.from_instruction(qc).probabilities([0])[1])
        else:
            # Shot-based local simulation — same as training when USE_STATEVECTOR=False.
            qc.measure_all()
            backend = AerSimulator()
            counts  = backend.run(transpile(qc, backend), shots=Nm).result().get_counts()
            total   = sum(counts.values())
            return float(sum(v for k, v in counts.items() if k[-1] == '1') / total)

    def print_result(y, index=None):
        # Print one result line: probability and SIGNAL/BACKGROUND label.
        prefix = f"Event {{index:6d}} : " if index is not None else ""
        label = "SIGNAL" if y > CLASSIFICATION_CUT else "BACKGROUND"
        print(f"{{prefix}}P(signal) = {{y:.4f}}   ->   {{label}}")

    if len(sys.argv) > 1:
        # Mode 2: read a CSV file and classify every event in it.
        # Expected CSV format: col 0-11 = 12 features; col 12+ ignored (same as training data).
        with open(sys.argv[1], newline='') as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if not row or row[0].startswith('#'):
                    continue   # skip blank lines and comment lines
                print_result(classify([float(x) for x in row[:N_FEAT]]), index=i)
    else:
        # Mode 1: classify a single event — replace your_event_features with real values.
        your_event_features = [1.0] * N_FEAT   # <-- replace with your 12 feature values
        print_result(classify(your_event_features))
""")

classifier_path = os.path.join(output_dir, "classifier.py")
with open(classifier_path, "w") as f:
    f.write(classifier_script)
print(f"  [2/2] Classifier   : {classifier_path}")

# --- Automatic diagnostic plots ----------------------------------------------

if GENERATE_PLOTS:
    print("\nGenerating diagnostic plots...")

    try:
        from plot_training_results import generate_all_plots

        # Plot generation behavior:
        #
        # GENERATE_PLOTS = True,  RUN_TESTING = True
        #   -> Generate 5 plots if test_predictions.csv exists.
        #
        # GENERATE_PLOTS = True,  RUN_TESTING = False
        #   -> Generate the 3 original plots (training and validation).
        #
        # GENERATE_PLOTS = False, RUN_TESTING = True
        #   -> Run testing without generating plots.
        #
        # GENERATE_PLOTS = False, RUN_TESTING = False
        #   -> No plots generated.

        plots_dir = generate_all_plots(
            output_dir,
            include_testing=RUN_TESTING and GENERATE_TEST_PLOTS,
            include_fom=GENERATE_FOM and GENERATE_FOM_PLOTS
        )

        print(f"  Plots saved to: {plots_dir}")

    except Exception as exc:
        print(f"  WARNING: Plot generation failed: {exc}")
        print("  Training results have already been saved.")

# --- Final summary -----------------------------------------------------------

print(f"\nTraining complete.")
print(f"  Circuit      : [{circuit_number}] {circuit_description}")
print(f"  Layers       : {n_layers}  |  Parameters: {N_PARAMS}")
print(f"  Events       : {N_EVENTS} used of {len(all_feats)} loaded")
print(f"  N_iter       : {n_iter}  |  Batches/iter: {N_BATCHES_PER_ITER}  |  Batch size: {batch_size}")
print(f"  theta_final  : {np.round(theta_final, 4)}")
if global_eval_results:
    last_g = sorted((k for k in global_eval_results if k != "start"), key=int)
    if last_g:
        print(f"  Last global eval (n={last_g[-1]}): loss={global_eval_results[last_g[-1]]:.6f}")
if batch_eval_results:
    last_b = sorted((k for k in batch_eval_results if k != "start"), key=int)
    if last_b:
        print(f"  Last batch  eval (n={last_b[-1]}): loss={batch_eval_results[last_b[-1]]:.6f}")
print(f"  Output folder: {output_dir}/")

if SHOW_ELAPSED_TIME:
    _elapsed  = time.time() - _t_start
    if USE_STATEVECTOR and SIM_BACKEND == "hybrid":
        _sim_info = 'hybrid (exact)'
    elif USE_STATEVECTOR:
        _sim_info = 'statevector (exact)'
    else:
        _sim_info = f'Nm={Nm} shots'
    print(f"\n  Elapsed time : {_elapsed:.1f} s  ({_elapsed/60:.1f} min)")
    print(f"  Per event    : {_elapsed/N_EVENTS:.3f} s/event  "
          f"(N_iter={n_iter}, {_sim_info}, {N_EVENTS} events)")
