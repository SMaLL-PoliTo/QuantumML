"""Feature selection and reproducible XGBoost SHAP rankings."""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

if TYPE_CHECKING:
    from thermo_qml.splits import SplitData


@dataclass(frozen=True)
class FeatureSelectionConfig:
    mode: Literal["all", "shap"] = "all"
    n_features: int = 10
    ranking_file: Path | None = None


def _training_split_fingerprint(split: "SplitData") -> str:
    """Hash training features, labels, formulas, sample IDs, and column order.

    Ten significant digits tolerate tiny float changes from CSV reloading.
    This is a reproducibility fingerprint, not a bit-exact data checksum.
    """
    X, y, formulas = split.X_train, split.y_train, split.formulas_train
    if not X.index.equals(y.index) or not X.index.equals(formulas.index):
        raise ValueError("Training features, labels, and formulas must share an index.")
    if not X.index.is_unique or X.index.hasnans or X.empty:
        raise ValueError("Training sample IDs must be nonmissing and unique.")
    if X.columns.has_duplicates or X.columns.tolist() != split.feature_cols:
        raise ValueError("Invalid or inconsistent training feature columns.")
    if y.isna().any() or not y.isin((0, 1)).all():
        raise ValueError("Training labels must be 0 or 1.")
    if formulas.isna().any() or (formulas.astype(str).str.strip() == "").any():
        raise ValueError("Training formulas must be nonmissing and nonempty.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Training features must be finite.")

    hasher = hashlib.sha256(b"thermo-qml-training-split-v1\n")
    for table in (X, y.rename("label"), formulas.rename("formula")):
        hasher.update(
            table.rename_axis(None)
            .to_csv(index=True, float_format="%.10g")
            .encode("utf-8")
        )
        hasher.update(b"\n--next--\n")
    return hasher.hexdigest()


def _validate_ranking_rows(rows: list[dict]) -> list[str]:
    """Check that a persisted ranking is complete, ordered, and well formed."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("SHAP ranking must contain a nonempty list of features.")

    features = []
    previous_importance = float("inf")
    for expected_rank, item in enumerate(rows, start=1):
        if not isinstance(item, dict):
            raise ValueError("Each ranked feature must be a JSON object.")
        feature = item.get("feature")
        importance = item.get("importance")
        rank = item.get("rank")
        if not isinstance(feature, str) or not feature.strip():
            raise ValueError("SHAP ranking contains an invalid feature name.")
        if type(rank) is not int or rank != expected_rank:
            raise ValueError("SHAP ranks must be consecutive integers starting at 1.")
        if isinstance(importance, bool) or not isinstance(importance, (int, float)):
            raise ValueError("SHAP importances must be numeric.")
        if not np.isfinite(importance) or importance < 0:
            raise ValueError("SHAP importances must be finite and nonnegative.")
        if importance > previous_importance:
            raise ValueError("SHAP ranking must be sorted by descending importance.")
        previous_importance = importance
        features.append(feature)

    if len(features) != len(set(features)):
        raise ValueError("SHAP ranking contains duplicate feature names.")
    return features


def _json_safe(value):
    """Make estimator hyperparameters safe for strict JSON serialization."""
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else str(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


def compute_shap_ranking(
    model: Pipeline,
    X_train: pd.DataFrame,
) -> pd.DataFrame:
    """Compute mean absolute SHAP importance from training observations only."""
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "get_booster"):
        raise TypeError("SHAP ranking requires a fitted XGBoost model.")

    # Import only when computing SHAP. 'all' feature selection needs no SHAP.
    import shap

    explainer = shap.TreeExplainer(classifier)
    shap_values = np.asarray(explainer.shap_values(X_train))

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    if shap_values.shape != X_train.shape:
        raise ValueError(f"Unexpected SHAP shape: {shap_values.shape}")

    importance = np.abs(shap_values).mean(axis=0)
    ranking = pd.DataFrame({"feature": X_train.columns, "importance": importance})
    ranking = ranking.sort_values(
        ["importance", "feature"], ascending=[False, True]
    ).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    return ranking


def save_shap_ranking(
    ranking: pd.DataFrame,
    output_file: Path,
    *,
    split: "SplitData",
    model: Pipeline,
) -> None:
    """Save ranking with a fingerprint of the training split and XGBoost settings."""
    required = {"rank", "feature", "importance"}
    if not required.issubset(ranking.columns):
        raise ValueError(f"Ranking must contain {sorted(required)}.")
    rows = ranking.to_dict(orient="records")
    features = _validate_ranking_rows(rows)
    if len(features) != len(split.feature_cols) or set(features) != set(
        split.feature_cols
    ):
        raise ValueError("SHAP ranking must cover every training feature exactly once.")

    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "get_booster"):
        raise TypeError("SHAP ranking requires a fitted XGBoost model.")
    booster_features = classifier.get_booster().feature_names
    if booster_features is not None and booster_features != split.feature_cols:
        raise ValueError("Fitted model feature names differ from the training split.")

    payload = {
        "format_version": 2,
        "method": "xgboost_shap",
        "importance_metric": "mean_absolute_shap",
        "model_output": "raw",
        "training_split_sha256": _training_split_fingerprint(split),
        "feature_columns": list(split.feature_cols),
        "model": {
            "class": f"{type(classifier).__module__}.{type(classifier).__qualname__}",
            "parameters": _json_safe(classifier.get_params(deep=False)),
        },
        "ranked_features": rows,
    }
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


def select_features(split: "SplitData", config: FeatureSelectionConfig) -> "SplitData":
    """Select features while preserving every sample, label and material."""
    if config.mode == "all":
        selected_cols = split.X_train.columns.tolist()

    elif config.mode == "shap":
        if config.ranking_file is None:
            raise ValueError("SHAP ranking file not specified.")
        with Path(config.ranking_file).open("r", encoding="utf-8") as f:
            ranking = json.load(f)

        if not isinstance(ranking, dict) or ranking.get("format_version") != 2:
            raise ValueError(
                "SHAP ranking lacks validated provenance. Regenerate it with "
                "the updated save_shap_ranking() function."
            )
        if (
            ranking.get("method"),
            ranking.get("importance_metric"),
            ranking.get("model_output"),
        ) != ("xgboost_shap", "mean_absolute_shap", "raw"):
            raise ValueError("SHAP ranking metadata is not recognized.")

        model_info = ranking.get("model")
        if (
            not isinstance(model_info, dict)
            or not isinstance(model_info.get("class"), str)
            or not model_info["class"].strip()
            or not isinstance(model_info.get("parameters"), dict)
        ):
            raise ValueError("SHAP ranking has invalid model provenance.")

        ranked_cols = _validate_ranking_rows(ranking.get("ranked_features"))
        if ranking.get("feature_columns") != split.feature_cols:
            raise ValueError(
                "SHAP ranking was produced with a different feature schema."
            )
        if len(ranked_cols) != len(split.feature_cols) or set(ranked_cols) != set(
            split.feature_cols
        ):
            raise ValueError("SHAP ranking does not cover the current feature schema.")
        if ranking.get("training_split_sha256") != _training_split_fingerprint(split):
            raise ValueError(
                "SHAP ranking was generated from a different training split."
            )
        if not 1 <= config.n_features <= len(ranked_cols):
            raise ValueError("Invalid number of selected features.")
        selected_cols = ranked_cols[: config.n_features]

    else:
        raise ValueError(f"Unknown feature selection: {config.mode}")

    return replace(
        split,
        X_train=split.X_train[selected_cols].copy(),
        X_val=split.X_val[selected_cols].copy(),
        X_test=split.X_test[selected_cols].copy(),
        feature_cols=selected_cols,
    )
