import json
from pathlib import Path
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd
import shap

from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class FeatureSelectionConfig:
    mode: Literal["all", "shap"] = "all"
    n_features: int = 10
    ranking_file: Path | None = None


def compute_shap_ranking(
    model: Pipeline,
    X_train: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute mean absolute SHAP importance for a fitted
    XGBoost classifier using training observations only.
    """
    classifier = model.named_steps["classifier"]

    if not hasattr(classifier, "get_booster"):
        raise TypeError("SHAP ranking requires a fitted XGBoost model.")

    explainer = shap.TreeExplainer(classifier)
    shap_values = np.asarray(explainer.shap_values(X_train))

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    if shap_values.shape != X_train.shape:
        raise ValueError(
            f"Unexpected SHAP shape: {shap_values.shape}"
        )

    importance = np.abs(shap_values).mean(axis=0)

    ranking = pd.DataFrame({
        "feature": X_train.columns,
        "importance": importance,
    })

    ranking = (
        ranking.sort_values(
            ["importance", "feature"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )

    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))

    return ranking


def save_shap_ranking(
    ranking: pd.DataFrame,
    output_file: Path,
) -> None:
    """Save the complete SHAP feature ranking."""

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "method": "xgboost_shap",
        "importance_metric": "mean_absolute_shap",
        "model_output": "raw",
        "ranked_features": ranking.to_dict(orient="records"),
    }

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def select_features(
    split,
    config: FeatureSelectionConfig,
):
    """
    Return SplitData with the requested feature representation.
    Preserve all observations, labels and material assignments.
    """
    if config.mode == "all":
        selected_cols = split.X_train.columns.tolist()

    elif config.mode == "shap":
        if config.ranking_file is None:
            raise ValueError("SHAP ranking file not specified.")

        with Path(config.ranking_file).open(
            "r", encoding="utf-8"
        ) as f:
            ranking = json.load(f)

        ranked_cols = [
            item["feature"]
            for item in ranking["ranked_features"]
        ]

        if not 1 <= config.n_features <= len(ranked_cols):
            raise ValueError("Invalid number of selected features.")

        selected_cols = ranked_cols[:config.n_features]

        missing = set(selected_cols) - set(split.X_train.columns)

        if missing:
            raise ValueError(
                f"Features missing from dataset: {sorted(missing)}"
            )

    else:
        raise ValueError(f"Unknown feature selection: {config.mode}")

    return replace(
        split,
        X_train=split.X_train[selected_cols].copy(),
        X_val=split.X_val[selected_cols].copy(),
        X_test=split.X_test[selected_cols].copy(),
        feature_cols=selected_cols,
    )
