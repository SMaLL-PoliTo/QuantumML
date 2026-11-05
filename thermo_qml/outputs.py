from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class OutputConfig:
    root_dir: Path
    run_name: str | None = None
    save_config: bool = True
    save_tables: bool = True
    save_figures: bool = True
    figure_format: str = "png"
    dpi: int = 300


def make_run_name(
    *,
    method: str,
    feature_size: int,
) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{method}/{timestamp}_Nf{feature_size}"


def create_run_dir(
    config: OutputConfig,
    *,
    feature_size: int,
    method: str,
) -> Path:
    root_dir = Path(config.root_dir)
    root_dir.mkdir(parents=True, exist_ok=True)

    run_name = config.run_name
    if run_name is None:
        run_name = make_run_name(
            feature_size=feature_size,
            method=method,
        )

    run_dir = root_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    return run_dir


def _ensure_config_copy(
    config_path: Path,
    run_dir: Path,
    *,
    enabled: bool = True,
) -> None:
    """Ensure that the configuration used for the run is stored in run_dir."""
    if not enabled:
        return

    config_path = Path(config_path)
    run_dir = Path(run_dir)

    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    destination = run_dir / "config.yaml"

    if not destination.exists():
        shutil.copy2(config_path, destination)


def save_json(data: dict, path: Path) -> None:
    path = Path(path)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    df.to_csv(path, index=False)


def save_figure(
    config: OutputConfig,
    fig,
    run_dir: Path,
    name: str,
) -> Path:
    path = run_dir / f"{name}.{config.figure_format}"
    fig.savefig(path, dpi=config.dpi, bbox_inches="tight")
    return path


def save_classical_results(
    config: OutputConfig,
    classical_result,
    split_summary: pd.DataFrame,
    *,
    run_dir: Path,
    config_path: Path,
) -> None:
    _ensure_config_copy(
        config_path=config_path,
        run_dir=run_dir,
        enabled=config.save_config,
    )

    metrics = {
        "train_accuracy": classical_result.train_accuracy,
        "train_bce": classical_result.train_bce,
        "train_roc_auc": classical_result.train_roc_auc,
        "train_pr_auc": classical_result.train_pr_auc,
        "val_accuracy": classical_result.val_accuracy,
        "val_bce": classical_result.val_bce,
        "val_roc_auc": classical_result.val_roc_auc,
        "val_pr_auc": classical_result.val_pr_auc,
        "val_precision": classical_result.val_precision,
        "val_recall": classical_result.val_recall,
        "val_f1": classical_result.val_f1,
        "test_accuracy": classical_result.test_accuracy,
        "test_bce": classical_result.test_bce,
        "test_roc_auc": classical_result.test_roc_auc,
        "test_pr_auc": classical_result.test_pr_auc,
        "test_precision": classical_result.test_precision,
        "test_recall": classical_result.test_recall,
        "test_f1": classical_result.test_f1,
        "cv_roc_auc": classical_result.cv_auc.tolist(),
        "cv_roc_auc_mean": classical_result.cv_auc_mean,
        "cv_roc_auc_std": classical_result.cv_auc_std,
    }

    save_json(metrics, run_dir / "classical_metrics.json")

    if config.save_tables:
        save_dataframe(split_summary, run_dir / "split_summary.csv")
        save_dataframe(
            classical_result.predictions_train,
            run_dir / "classical_predictions_train.csv",
        )
        save_dataframe(
            classical_result.predictions_val,
            run_dir / "classical_predictions_val.csv",
        )
        save_dataframe(
            classical_result.predictions_test,
            run_dir / "classical_predictions_test.csv",
        )
        if classical_result.coefficients is not None:
            save_dataframe(
                classical_result.coefficients,
                run_dir / "classical_coefficients.csv",
            )

        if classical_result.feature_importances is not None:
            save_dataframe(
                classical_result.feature_importances,
                run_dir / "classical_feature_importances.csv",
            )


def save_pqf_evaluation(
    config: OutputConfig,
    evaluation,
    *,
    run_dir: Path,
    config_path: Path,
) -> None:
    """Save metrics and predictions only for one evaluated subset."""
    subset = evaluation.subset
    if subset not in ("train", "val", "test"):
        raise ValueError("Invalid PQF subset.")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _ensure_config_copy(config_path, run_dir, enabled=config.save_config)
    save_json(evaluation.metrics, run_dir / f"pqf_metrics_{subset}.json")
    if config.save_tables:
        save_dataframe(
            evaluation.predictions,
            run_dir / f"pqf_predictions_{subset}.csv",
        )


def save_vqc_evaluation(
    config: OutputConfig,
    evaluation,
    *,
    run_dir: Path,
    config_path: Path,
) -> None:
    """Save metrics and predictions for one VQC subset."""

    subset = evaluation.subset

    if subset not in ("train", "val", "test"):
        raise ValueError("Invalid VQC subset.")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    _ensure_config_copy(
        config_path,
        run_dir,
        enabled=config.save_config,
    )

    # Convert undefined metrics to JSON null.
    metrics = {
        key: (float(value) if pd.notna(value) else None)
        for key, value in evaluation.metrics.items()
    }

    save_json(
        metrics,
        run_dir / f"vqc_metrics_{subset}.json",
    )

    if config.save_tables:
        save_dataframe(
            evaluation.predictions,
            run_dir / f"vqc_predictions_{subset}.csv",
        )


def save_vqc_training(
    config: OutputConfig,
    training,
    *,
    run_dir: Path,
    config_path: Path,
) -> None:
    """Save VQC optimization results without evaluating a dataset."""

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    _ensure_config_copy(
        config_path,
        run_dir,
        enabled=config.save_config,
    )

    metadata = {
        "optimizer": training.optimizer,
        "final_loss": training.final_loss,
        "optimization_success": training.optimization_success,
        "n_function_evaluations": training.n_function_evaluations,
        "n_iterations": training.n_iterations,
        "optimization_message": training.optimization_message,
    }

    save_json(
        metadata,
        run_dir / "vqc_training.json",
    )

    if config.save_tables:
        save_dataframe(
            pd.DataFrame(
                {
                    "evaluation": range(1, len(training.loss_history) + 1),
                    "bce": training.loss_history,
                }
            ),
            run_dir / "vqc_loss_history.csv",
        )

        save_dataframe(
            pd.DataFrame(
                {
                    "weight_index": range(len(training.optimal_weights)),
                    "initial_weight": training.initial_weights,
                    "optimal_weight": training.optimal_weights,
                }
            ),
            run_dir / "vqc_weights.csv",
        )


def save_lra_vqc_training(
    config: OutputConfig,
    training,
    lra,
    *,
    run_dir: Path,
    config_path: Path,
) -> None:
    """Persist LRA optimizer history and embedded LR coefficients/scaler."""
    import numpy as np

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _ensure_config_copy(config_path, run_dir, enabled=config.save_config)
    metadata = {
        "encoding": lra.encoding.encoding,
        "num_features": lra.num_features,
        "num_qubits": lra.num_qubits,
        "ansatz": lra.ansatz.ansatz,
        "ansatz_layers": lra.ansatz.num_layers,
        "ansatz_entanglement": lra.ansatz.entanglement,
        "ansatz_entanglement_topology": lra.ansatz.entanglement_topology,
        "ansatz_entanglement_gate": lra.ansatz.entanglement_gate,
        "n_weights": lra.num_weights,
        "evaluation_backend": lra.evaluation_backend,
        "optimizer": training.optimizer,
        "baseline_bce": float(training.baseline_bce),
        "final_loss": float(training.final_loss),
        "best_objective": float(training.best_objective),
        "optimization_success": training.optimization_success,
        "stopping_reason": training.stopping_reason,
        "n_function_evaluations": training.n_function_evaluations,
        "n_iterations": training.n_iterations,
        "optimization_message": training.optimization_message,
    }
    save_json(metadata, run_dir / "lra_vqc_training.json")
    if not config.save_tables:
        return
    save_dataframe(
        pd.DataFrame(
            {
                "evaluation": range(1, len(training.loss_history) + 1),
                "bce": training.loss_history,
                "regularized_objective": training.objective_history,
            }
        ),
        run_dir / "lra_vqc_loss_history.csv",
    )
    save_dataframe(
        pd.DataFrame(
            {
                "evaluation": training.checkpoint_evaluations,
                "bce": training.checkpoint_losses,
            }
        ),
        run_dir / "lra_vqc_early_stopping_checks.csv",
    )
    save_dataframe(
        pd.DataFrame(
            {
                "weight_index": range(lra.num_weights),
                "initial_weight": training.initial_weights,
                "optimal_weight": training.optimal_weights,
            }
        ),
        run_dir / "lra_vqc_weights.csv",
    )
    scaler = lra.anchor.named_steps["scaler"]
    classifier = lra.anchor.named_steps["classifier"]
    save_dataframe(
        pd.DataFrame(
            {
                "feature_index": range(lra.num_features),
                "coefficient": classifier.coef_[0],
                "training_min": scaler.data_min_,
                "training_max": scaler.data_max_,
                "scaler_scale": scaler.scale_,
                "scaler_offset": scaler.min_,
            }
        ),
        run_dir / "lra_vqc_anchor.csv",
    )
    save_json(
        {
            "intercept": float(classifier.intercept_[0]),
            "class_order": [int(x) for x in classifier.classes_],
            "scaler_feature_range": list(scaler.feature_range),
            "clip": bool(scaler.clip),
            "s_max": (
                float(lra.encoding.s_max) if lra.encoding.s_max is not None else None
            ),
        },
        run_dir / "lra_vqc_anchor_metadata.json",
    )


def save_lra_vqc_evaluation(
    config: OutputConfig,
    evaluation,
    *,
    run_dir: Path,
    config_path: Path,
) -> None:
    """Save predictions and metrics for exactly one LRA data subset."""
    subset = evaluation.subset
    if subset not in ("train", "val", "test"):
        raise ValueError("Invalid LRA evaluation subset.")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _ensure_config_copy(config_path, run_dir, enabled=config.save_config)
    metrics = {
        k: (float(v) if pd.notna(v) else None) for k, v in evaluation.metrics.items()
    }
    save_json(metrics, run_dir / f"lra_vqc_metrics_{subset}.json")
    if config.save_tables:
        save_dataframe(
            evaluation.predictions, run_dir / f"lra_vqc_predictions_{subset}.csv"
        )
