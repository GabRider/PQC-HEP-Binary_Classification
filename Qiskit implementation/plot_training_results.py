
"""
Automatic diagnostic plots for PQC_train.py.

Generates:
    1. Weighted ROC curves: training vs validation
    2. Overtraining check: signal/background score distributions
    3. Training and validation loss vs epoch

Required input files:
    history.csv
    train_predictions.csv
    val_predictions.csv

Outputs:
    plots/ROC_train_vs_val.png
    plots/overtraining_check.png
    plots/loss_train_vs_val.png

Each figure is also saved as PDF.
"""

from pathlib import Path
import csv
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


# ============================================================
# DATA LOADING
# ============================================================


def _read_predictions(path):
    """Read labels, weights and classifier probabilities."""

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Empty predictions file: {path}")

    labels = np.array(
        [int(row["label"]) for row in rows],
        dtype=int
    )

    probabilities = np.array(
        [float(row["p"]) for row in rows],
        dtype=float
    )

    # Training/validation use "weight".
    # Testing may use "physics_weight".
    if "weight" in rows[0]:
        weight_column = "weight"
    elif "physics_weight" in rows[0]:
        weight_column = "physics_weight"
    else:
        raise ValueError(
            f"Missing weight column in {path}"
        )

    weights = np.array(
        [float(row[weight_column]) for row in rows],
        dtype=float
    )

    if not np.all(np.isfinite(weights)):
        raise ValueError(f"Non-finite weights in {path}")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(f"Non-finite predictions in {path}")

    if np.any(weights < 0):
        raise ValueError(f"Negative weights in {path}")

    if not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError(f"Predictions outside [0, 1] in {path}")

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(
            f"Both signal and background must be present in {path}"
        )

    for label in (0, 1):
        if weights[labels == label].sum() <= 0:
            raise ValueError(
                f"Nonpositive total weight for class {label} in {path}"
            )

    return labels, weights, probabilities



def _read_history(path):
    """Read per-epoch training and validation metrics."""

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Empty history file: {path}")

    epochs = np.array(
        [int(row["epoch"]) for row in rows]
    )

    train_loss = np.array(
        [float(row["train_loss"]) for row in rows]
    )

    val_loss = np.array(
        [float(row["val_loss"]) for row in rows]
    )

    if not np.all(np.isfinite(train_loss)):
        raise ValueError("Non-finite training losses")

    if not np.all(np.isfinite(val_loss)):
        raise ValueError("Non-finite validation losses")

    return epochs, train_loss, val_loss


# ============================================================
# FIGURE SAVING
# ============================================================

def _save(fig, plots_dir, filename):
    """Save a figure in PNG and PDF formats."""

    fig.tight_layout()

    fig.savefig(
        plots_dir / f"{filename}.png",
        dpi=200,
        bbox_inches="tight"
    )

    fig.savefig(
        plots_dir / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 1. WEIGHTED ROC CURVES
# ============================================================

def plot_roc_curves(
    train_labels,
    train_weights,
    train_probabilities,
    val_labels,
    val_weights,
    val_probabilities,
    plots_dir
):
    """Plot weighted training and validation ROC curves."""

    train_fpr, train_tpr, _ = roc_curve(
        train_labels,
        train_probabilities,
        sample_weight=train_weights
    )

    val_fpr, val_tpr, _ = roc_curve(
        val_labels,
        val_probabilities,
        sample_weight=val_weights
    )

    train_auc = roc_auc_score(
        train_labels,
        train_probabilities,
        sample_weight=train_weights
    )

    val_auc = roc_auc_score(
        val_labels,
        val_probabilities,
        sample_weight=val_weights
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.5))

    ax.plot(
        train_fpr,
        train_tpr,
        color="tab:blue",
        linewidth=2,
        label=f"Training (AUC = {train_auc:.4f})"
    )

    ax.plot(
        val_fpr,
        val_tpr,
        color="tab:orange",
        linewidth=2,
        label=f"Validation (AUC = {val_auc:.4f})"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        linewidth=1,
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Weighted ROC Curves: Training vs Validation")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    _save(fig, plots_dir, "ROC_train_vs_val")

    print(
        f"  Weighted AUC: "
        f"train={train_auc:.6f}, "
        f"validation={val_auc:.6f}"
    )


# ============================================================
# 1B. WEIGHTED ROC: TRAINING, VALIDATION AND TESTING
# ============================================================

def plot_roc_with_testing(
    train_labels,
    train_weights,
    train_probabilities,
    val_labels,
    val_weights,
    val_probabilities,
    test_labels,
    test_weights,
    test_probabilities,
    plots_dir
):
    """Compare weighted ROC curves for all three datasets."""

    datasets = [
        (
            "Training",
            train_labels,
            train_weights,
            train_probabilities,
            "tab:blue"
        ),
        (
            "Validation",
            val_labels,
            val_weights,
            val_probabilities,
            "tab:orange"
        ),
        (
            "Testing",
            test_labels,
            test_weights,
            test_probabilities,
            "tab:green"
        )
    ]

    fig, ax = plt.subplots(figsize=(7.2, 5.5))

    for name, labels, weights, probs, color in datasets:

        fpr, tpr, _ = roc_curve(
            labels,
            probs,
            sample_weight=weights
        )

        auc = roc_auc_score(
            labels,
            probs,
            sample_weight=weights
        )

        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2,
            label=f"{name} (AUC = {auc:.4f})"
        )

        print(f"  {name} weighted AUC: {auc:.6f}")

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        linewidth=1,
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        "Weighted ROC Curves: Training vs Validation vs Testing"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    _save(
        fig,
        plots_dir,
        "ROC_train_vs_val_vs_test"
    )


# ============================================================
# 1C. WEIGHTED ROC: TESTING ONLY
# ============================================================

def plot_roc_testing(
    test_labels,
    test_weights,
    test_probabilities,
    plots_dir
):
    """Plot weighted ROC curve for the independent testing set."""

    fpr, tpr, _ = roc_curve(
        test_labels,
        test_probabilities,
        sample_weight=test_weights
    )

    test_auc = roc_auc_score(
        test_labels,
        test_probabilities,
        sample_weight=test_weights
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.5))

    ax.plot(
        fpr,
        tpr,
        color="tab:green",
        linewidth=2,
        label=f"Testing (AUC = {test_auc:.4f})"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        linewidth=1,
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title("Weighted ROC Curve: Testing")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    _save(
        fig,
        plots_dir,
        "ROC_test"
    )

    print(f"  Testing weighted AUC: {test_auc:.6f}")

# ============================================================
# 2. OVERTRAINING CHECK
# ============================================================

def plot_overtraining(
    train_labels,
    train_weights,
    train_probabilities,
    val_labels,
    val_weights,
    val_probabilities,
    plots_dir
):
    """
    Compare classifier-output distributions.

    Signal: blue
    Background: orange

    Validation: filled histograms
    Training: step histograms

    Each class and dataset is independently normalised
    to unit total weighted area.
    """

    fig, ax = plt.subplots(figsize=(8, 5.5))

    bins = np.linspace(0, 1, 31)

    datasets = [
        (
            "Training",
            train_labels,
            train_weights,
            train_probabilities,
            False
        ),
        (
            "Validation",
            val_labels,
            val_weights,
            val_probabilities,
            True
        )
    ]

    classes = [
        (1, "Signal", "tab:blue"),
        (0, "Background", "tab:orange")
    ]

    for dataset_name, labels, weights, probs, is_val in datasets:

        for class_label, class_name, color in classes:

            mask = labels == class_label

            total_weight = np.sum(weights[mask])

            if total_weight <= 0:
                raise ValueError(
                    f"Nonpositive total weight for "
                    f"{dataset_name} {class_name}"
                )

            normalized_weights = (
                weights[mask] / total_weight
            )

            ax.hist(
                probs[mask],
                bins=bins,
                weights=normalized_weights,
                histtype="stepfilled" if is_val else "step",
                alpha=0.25 if is_val else 1.0,
                linewidth=0 if is_val else 1.8,
                color=color,
                label=f"{class_name} - {dataset_name}"
            )

    ax.set_xlabel("Classifier Output P(signal)")
    ax.set_ylabel("Fraction of Weighted Events per Bin")

    ax.set_title(
        "Overtraining Check: Training vs Validation"
    )

    ax.set_xlim(0, 1)

    ax.legend()
    ax.grid(alpha=0.2)

    _save(fig, plots_dir, "overtraining_check")


# ============================================================
# 3. TRAINING AND VALIDATION LOSS
# ============================================================

def plot_losses(
    epochs,
    train_loss,
    val_loss,
    plots_dir
):
    """Plot training and validation loss versus epoch."""

    fig, ax = plt.subplots(figsize=(7.2, 5.5))

    ax.plot(
        epochs,
        train_loss,
        color="tab:blue",
        linewidth=2,
        label="Training Loss"
    )

    ax.plot(
        epochs,
        val_loss,
        color="tab:orange",
        linewidth=2,
        label="Validation Loss"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel(
        "Weighted Binary Cross-Entropy / Number of Events"
    )

    ax.set_title(
        "Training and Validation Loss"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    _save(fig, plots_dir, "loss_train_vs_val")

def plot_auc_vs_epoch(history_path, plots_dir):
    """Plot the weighted training and validation AUC versus epoch (from history.csv)."""

    with open(history_path, newline="") as f:
        rows = list(csv.DictReader(f))

    epochs = np.array([int(row["epoch"]) for row in rows])
    train_auc = np.array([float(row["train_auc"]) for row in rows])
    val_auc = np.array([float(row["val_auc"]) for row in rows])

    fig, ax = plt.subplots(figsize=(7.2, 5.5))

    ax.plot(epochs, train_auc, color="tab:blue", linewidth=2, label="Training AUC")
    ax.plot(epochs, val_auc, color="tab:orange", linewidth=2, label="Validation AUC")

    best = int(np.argmax(val_auc))
    ax.plot(epochs[best], val_auc[best], "o", color="tab:orange")
    ax.annotate(f"max val AUC = {val_auc[best]:.4f} (epoch {epochs[best]})",
                (epochs[best], val_auc[best]), textcoords="offset points",
                xytext=(-10, -18), ha="right")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted AUC")
    ax.set_title("Training and Validation AUC")
    ax.legend()
    ax.grid(alpha=0.2)

    _save(fig, plots_dir, "auc_train_vs_val")

# ============================================================
# 4. FOM
# ============================================================


def plot_fom_vs_cut(fom_results, plots_dir):
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        fom_results[:, 0],
        fom_results[:, 3],
        color="tab:purple",
        linewidth=2,
        label="Testing FOM"
    )

    ax.set_xlabel("PQC output cut")
    ax.set_ylabel("Asimov significance")
    ax.set_title("Figure of Merit — Testing")
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()

    _save(fig, plots_dir, "fom_vs_cut")


def compute_efficiencies(labels, probabilities, cuts):
    """Compute unweighted signal and background efficiencies."""

    signal_probs = probabilities[labels == 1]
    background_probs = probabilities[labels == 0]

    n_signal_total = len(signal_probs)
    n_background_total = len(background_probs)

    if n_signal_total == 0 or n_background_total == 0:
        raise ValueError(
            "Both signal and background are required."
        )

    # Sort scores to efficiently count events with p > cut.
    signal_probs = np.sort(signal_probs)
    background_probs = np.sort(background_probs)

    n_signal_selected = (
        n_signal_total
        - np.searchsorted(signal_probs, cuts, side="right")
    )

    n_background_selected = (
        n_background_total
        - np.searchsorted(background_probs, cuts, side="right")
    )

    signal_efficiency = (
        n_signal_selected / n_signal_total
    )

    background_efficiency = (
        n_background_selected / n_background_total
    )

    return np.column_stack((
        cuts,
        n_signal_selected,
        n_background_selected,
        signal_efficiency,
        background_efficiency
    ))


def plot_efficiency_vs_cut(efficiency_results, plots_dir):
    """Plot unweighted signal and background efficiencies."""

    cuts = efficiency_results[:, 0]
    signal_efficiency = np.where(
        efficiency_results[:, 3] > 0,
        efficiency_results[:, 3],
        np.nan
    )

    background_efficiency = np.where(
        efficiency_results[:, 4] > 0,
        efficiency_results[:, 4],
        np.nan
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        cuts,
        signal_efficiency,
        color="tab:blue",
        linewidth=2,
        label="Signal efficiency"
    )

    ax.plot(
        cuts,
        background_efficiency,
        color="tab:orange",
        linewidth=2,
        label="Background efficiency"
    )

    ax.set_xlabel("PQC output cut")
    ax.set_ylabel("Relative efficiency")
    ax.set_title("Signal and Background Efficiencies - Testing")

    ax.set_xlim(0, 1)
    ax.set_yscale("log")
    ax.set_ylim(top=1.1)

    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    _save(fig, plots_dir, "efficiency_vs_cut")


def plot_fom_and_efficiency(
    fom_results,
    efficiency_results,
    plots_dir
):
    """Compare testing FOM and efficiencies versus cut."""

    cuts = fom_results[:, 0]
    fom = fom_results[:, 3]

    signal_efficiency = np.where(
        efficiency_results[:, 3] > 0,
        efficiency_results[:, 3],
        np.nan
    )

    background_efficiency = np.where(
        efficiency_results[:, 4] > 0,
        efficiency_results[:, 4],
        np.nan
    )

    if not np.array_equal(cuts, efficiency_results[:, 0]):
        raise ValueError("FOM and efficiency cuts do not match.")

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(9, 8),
        sharex=True
    )

    # Upper panel: signal and background efficiencies.

    ax1.plot(
        cuts,
        signal_efficiency,
        color="tab:blue",
        linewidth=2,
        label="Signal efficiency"
    )

    ax1.plot(
        cuts,
        background_efficiency,
        color="tab:orange",
        linewidth=2,
        label="Background efficiency"
    )

    ax1.set_ylabel("Relative efficiency")
    ax1.set_yscale("log")
    ax1.set_ylim(top=1.1)
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    # Lower panel: Figure of Merit.

    ax2.plot(
        cuts,
        fom,
        color="tab:purple",
        linewidth=2,
        label="Testing FOM"
    )

    ax2.set_xlabel("PQC output cut")
    ax2.set_ylabel("Asimov significance")
    ax2.set_xlim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Mark the observed maximum FOM in both panels.

    if np.any(np.isfinite(fom)):

        valid_indices = np.flatnonzero(np.isfinite(fom))

        max_index = valid_indices[
            np.argmax(fom[valid_indices])
        ]

        max_cut = cuts[max_index]
        max_fom = fom[max_index]

        for ax in (ax1, ax2):
            ax.axvline(
                max_cut,
                color="gray",
                linestyle="--",
                linewidth=1.5
            )

        ax2.scatter(
            max_cut,
            max_fom,
            color="tab:purple",
            zorder=5
        )

        ax2.annotate(
            f"Max FOM = {max_fom:.4f}\nCut = {max_cut:.3f}",
            xy=(max_cut, max_fom),
            xytext=(-15, -25),
            textcoords="offset points",
            ha="right"
        )

    fig.suptitle("Figure of Merit and Efficiencies - Testing")

    _save(fig, plots_dir, "fom_and_efficiency_vs_cut")


# ============================================================
# MAIN FUNCTION
# ============================================================

def generate_all_plots(output_dir, include_testing=True, include_fom=False):
    """
    Generate diagnostic plots from a training output folder.

    Always generates:
        - Training vs validation ROC
        - Overtraining check
        - Training vs validation loss

    If include_testing=True and test_predictions.csv exists:
        - Training vs validation vs testing ROC
        - Testing ROC
    """

    output_dir = Path(output_dir)

    train_path = output_dir / "train_predictions.csv"
    val_path = output_dir / "val_predictions.csv"
    test_path = output_dir / "test_predictions.csv"
    history_path = output_dir / "history.csv"

    fom_csv_path = output_dir / "fom" / "fom_testing.csv"
    fom_json_path = output_dir / "fom" / "fom_results.json"

    for path in (train_path, val_path, history_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Read training and validation predictions

    train_labels, train_weights, train_probs = (
        _read_predictions(train_path)
    )

    val_labels, val_weights, val_probs = (
        _read_predictions(val_path)
    )

    # Read learning curves

    epochs, train_loss, val_loss = (
        _read_history(history_path)
    )

    # 1. Training vs validation ROC

    plot_roc_curves(
        train_labels,
        train_weights,
        train_probs,
        val_labels,
        val_weights,
        val_probs,
        plots_dir
    )

    # 2. Overtraining check

    plot_overtraining(
        train_labels,
        train_weights,
        train_probs,
        val_labels,
        val_weights,
        val_probs,
        plots_dir
    )

    # 3. Training and validation loss

    plot_losses(
        epochs,
        train_loss,
        val_loss,
        plots_dir
    )

    # 3b. Training and validation AUC

    plot_auc_vs_epoch(history_path, plots_dir)

    # 4. Additional testing plots

    if include_testing and test_path.is_file():

        print("\n  Generating testing ROC plots...")

        test_labels, test_weights, test_probs = (
            _read_predictions(test_path)
        )

        # Training vs validation vs testing ROC

        plot_roc_with_testing(
            train_labels,
            train_weights,
            train_probs,
            val_labels,
            val_weights,
            val_probs,
            test_labels,
            test_weights,
            test_probs,
            plots_dir
        )

        # Testing-only ROC

        plot_roc_testing(
            test_labels,
            test_weights,
            test_probs,
            plots_dir
        )

    elif include_testing:
        print(
            "  No test_predictions.csv found. "
            "Skipping testing ROC plots."
        )

    # 5. Figure of Merit plots

    if include_fom:

        if not fom_csv_path.is_file() or not fom_json_path.is_file():
            raise FileNotFoundError(
                "FOM results not found. Cannot generate FOM plots."
            )

        fom_results = np.loadtxt(
            fom_csv_path,
            delimiter=",",
            skiprows=1,
            ndmin=2
        )

        plot_fom_vs_cut(
            fom_results,
            plots_dir
            )


        # Compute unweighted testing efficiencies.

        if not test_path.is_file():
            raise FileNotFoundError(
                "Testing predictions not found."
            )

        test_labels, _, test_probs = (
            _read_predictions(test_path)
        )

        efficiency_results = compute_efficiencies(
            test_labels,
            test_probs,
            fom_results[:, 0]
        )

        # Save efficiencies and selected event counts.

        np.savetxt(
            output_dir / "fom" / "efficiency_testing.csv",
            efficiency_results,
            delimiter=",",
            header=(
                "cut,n_signal_selected,n_background_selected,"
                "signal_efficiency,background_efficiency"
            ),
            comments="",
            fmt=["%.10g", "%d", "%d", "%.10g", "%.10g"]
        )

        # Generate efficiency plots.

        plot_efficiency_vs_cut(
            efficiency_results,
            plots_dir
        )

        plot_fom_and_efficiency(
            fom_results,
            efficiency_results,
            plots_dir
        )


    print("  All diagnostic plots generated successfully.")

    return plots_dir



# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Generate diagnostic plots for PQC training"
    )

    parser.add_argument(
        "output_dir",
        help="Path to a training output directory"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    has_fom = (
        (output_dir / "fom" / "fom_testing.csv").is_file()
        and
        (output_dir / "fom" / "fom_results.json").is_file()
    )

    plots_dir = generate_all_plots(
        args.output_dir,
        include_testing=True,
        include_fom=has_fom
    )

    print(f"Figures saved to: {plots_dir}")
