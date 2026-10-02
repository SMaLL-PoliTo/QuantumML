from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import shutil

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
    n_samples: int,
    classical_model: str,
) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{timestamp}_n{n_samples}_{classical_model}"


def create_run_dir(
    config: OutputConfig,
    *,
    n_samples: int,
    classical_model: str,
) -> Path:
    root_dir = Path(config.root_dir)
    root_dir.mkdir(parents=True, exist_ok=True)

    run_name = config.run_name
    if run_name is None:
        run_name = make_run_name(
            n_samples=n_samples,
            classical_model=classical_model,
        )

    run_dir = root_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    return run_dir


def save_json(data: dict, path: Path) -> None:
    path = Path(path)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    df.to_csv(path, index=False)


def save_classical_results(
    classical_result,
    split_summary: pd.DataFrame,
    run_dir: Path,
    *,
    save_tables: bool = True,
) -> None:
    metrics = {
        "test_accuracy": classical_result.accuracy,
        "test_roc_auc": classical_result.roc_auc,
        "cv_roc_auc": classical_result.cv_auc.tolist(),
        "cv_roc_auc_mean": classical_result.cv_auc_mean,
        "cv_roc_auc_std": classical_result.cv_auc_std,
    }

    save_json(metrics, run_dir / "classical_metrics.json")

    if save_tables:
        save_dataframe(split_summary, run_dir / "split_summary.csv")
        save_dataframe(
            classical_result.predictions,
            run_dir / "classical_predictions.csv",
        )
        save_dataframe(
            classical_result.coefficients,
            run_dir / "classical_coefficients.csv",
        )


def save_figure(
    fig,
    run_dir: Path,
    name: str,
    *,
    figure_format: str = "png",
    dpi: int = 300,
) -> Path:
    path = run_dir / f"{name}.{figure_format}"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path