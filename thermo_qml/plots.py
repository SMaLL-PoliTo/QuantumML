from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def plot_confusion_matrix(
    y_true,
    y_pred,
    *,
    display_labels: Iterable[str] = ("random (0)", "thermoelectric (1)"),
    title: str = "Confusion matrix on test set",
    values_format: str = "d",
    figsize: tuple[float, float] = (5, 4),
):
    """
    Plot a confusion matrix.

    Returns
    -------
    fig, ax
        Matplotlib figure and axes.
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=figsize)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=list(display_labels),
    )

    disp.plot(
        values_format=values_format,
        ax=ax,
        colorbar=False,
    )

    ax.set_title(title)
    fig.tight_layout()

    return fig, ax


def plot_sorted_prediction_scores(
    predictions: pd.DataFrame,
    *,
    probability_col: str = "prob_label_1",
    correct_col: str = "correct",
    formula_col: str = "formula",
    threshold: float = 0.5,
    annotate_errors: bool = False,
    title: str = "Correct and incorrect predictions on the test set",
    xlabel: str = "Test samples sorted by P(label=1)",
    ylabel: str = "Estimated probability P(label=1)",
    figsize: tuple[float, float] = (10, 5),
):
    """
    Plot test-set samples sorted by estimated probability of class 1.

    Expected columns in `predictions`:
    - formula
    - true_label
    - pred_label
    - prob_label_1
    - correct
    """
    required_cols = {probability_col, correct_col}
    missing = required_cols - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    results = predictions.sort_values(probability_col).reset_index(drop=True).copy()

    x = np.arange(len(results))
    correct_mask = results[correct_col].to_numpy(dtype=bool)
    wrong_mask = ~correct_mask

    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(
        x[correct_mask],
        results.loc[correct_mask, probability_col],
        marker="o",
        label="correct",
    )

    ax.scatter(
        x[wrong_mask],
        results.loc[wrong_mask, probability_col],
        marker="x",
        s=80,
        label="wrong",
    )

    ax.axhline(
        threshold,
        linestyle="--",
        linewidth=1,
        label=f"threshold = {threshold:g}",
    )

    if annotate_errors and formula_col in results.columns:
        for i, row in results.iterrows():
            if not bool(row[correct_col]):
                ax.annotate(
                    str(row[formula_col]),
                    (i, row[probability_col]),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=8,
                    rotation=30,
                )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    return fig, ax


def plot_roc_curve_from_scores(
    y_true,
    y_score,
    *,
    model_label: str = "Classifier",
    title: str = "Receiver Operating Characteristic - ROC",
    random_label: str = "Random classifier",
    figsize: tuple[float, float] = (6, 6),
):
    """
    Compute and plot a ROC curve from true labels and class-1 scores.

    Use this for the classical model, where you have `y_test` and `y_score`.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    return plot_roc_curve_from_rates(
        false_positive_rate=fpr,
        true_positive_rate=tpr,
        auc=auc,
        model_label=model_label,
        title=title,
        random_label=random_label,
        figsize=figsize,
    )


def plot_roc_curve_from_rates(
    false_positive_rate,
    true_positive_rate,
    auc: float,
    *,
    model_label: str = "Classifier",
    title: str = "ROC Curve - Test Set",
    random_label: str = "Random classifier",
    figsize: tuple[float, float] = (6, 6),
):
    """
    Plot a ROC curve from already computed FPR, TPR, and AUC.
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        false_positive_rate,
        true_positive_rate,
        linewidth=2,
        label=f"{model_label} (AUC = {auc:.3f})",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label=f"{random_label} (AUC = 0.5)",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()

    return fig, ax


def plot_pr_curve_from_scores(
    y_true,
    y_score,
    *,
    model_label: str = "Classifier",
    title: str = "Precision-Recall Curve",
    baseline_label: str = "Random classifier",
    figsize: tuple[float, float] = (6, 6),
):
    """
    Compute and plot a precision-recall curve from true labels
    and class-1 scores.

    The baseline precision is the prevalence of the positive class.
    """
    precision, recall, _ = precision_recall_curve(
        y_true,
        y_score,
    )

    pr_auc = average_precision_score(
        y_true,
        y_score,
    )

    positive_prevalence = float(np.mean(np.asarray(y_true) == 1))

    return plot_pr_curve_from_rates(
        recall=recall,
        precision=precision,
        pr_auc=pr_auc,
        baseline_precision=positive_prevalence,
        model_label=model_label,
        title=title,
        baseline_label=baseline_label,
        figsize=figsize,
    )


def plot_pr_curve_from_rates(
    recall,
    precision,
    pr_auc: float,
    *,
    baseline_precision: float | None = None,
    model_label: str = "Classifier",
    title: str = "Precision-Recall Curve",
    baseline_label: str = "Random classifier",
    figsize: tuple[float, float] = (6, 6),
):
    """
    Plot a precision-recall curve from already computed
    recall, precision, and PR-AUC.

    If baseline_precision is provided, plot the no-skill
    baseline corresponding to the positive-class prevalence.
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{model_label} (AP = {pr_auc:.3f})",
    )

    if baseline_precision is not None:
        ax.axhline(
            baseline_precision,
            linestyle="--",
            linewidth=1,
            label=(f"{baseline_label} " f"(precision = {baseline_precision:.3f})"),
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)

    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")

    fig.tight_layout()

    return fig, ax


def plot_logistic_coefficients(
    coefficients: pd.DataFrame,
    *,
    feature_col: str = "feature",
    coefficient_col: str = "coefficient",
    abs_coefficient_col: str = "abs_coefficient",
    top_n: int | None = 25,
    title: str = "Qualitative feature importance",
    xlabel: str = "Logistic-regression coefficient (standardized features)",
    figsize: tuple[float, float] | None = None,
):
    """
    Plot logistic-regression coefficients.

    If top_n is None, all coefficients are plotted. For 145 features, top_n=25
    is usually more readable than reproducing the full notebook plot.
    """
    required_cols = {feature_col, coefficient_col}
    missing = required_cols - set(coefficients.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    coef_df = coefficients.copy()

    if abs_coefficient_col in coef_df.columns:
        coef_df = coef_df.sort_values(abs_coefficient_col, ascending=False)
    else:
        coef_df = coef_df.assign(
            _abs_coefficient=np.abs(coef_df[coefficient_col])
        ).sort_values("_abs_coefficient", ascending=False)

    if top_n is not None:
        coef_df = coef_df.head(top_n)

    coef_df = coef_df.reset_index(drop=True)

    if figsize is None:
        height = max(4.0, 0.28 * len(coef_df))
        figsize = (8, height)

    fig, ax = plt.subplots(figsize=figsize)

    ax.barh(
        coef_df[feature_col],
        coef_df[coefficient_col],
    )

    ax.axvline(0, linewidth=1)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.invert_yaxis()
    fig.tight_layout()

    return fig, ax


def plot_loss_history(
    loss_history,
    *,
    optimizer: str = "VQC",
    figsize: tuple[float, float] = (8, 4),
):
    """Plot VQC training BCE against objective evaluations."""

    losses = np.asarray(loss_history, dtype=float)

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        np.arange(1, len(losses) + 1),
        losses,
    )

    ax.set_xlabel("Objective evaluation")
    ax.set_ylabel("Training BCE")
    ax.set_title(f"VQC optimization — {optimizer.upper()}")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    return fig, ax
