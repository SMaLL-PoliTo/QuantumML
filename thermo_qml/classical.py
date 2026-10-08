from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ClassicalModel = Literal["logistic_regression"]


@dataclass(frozen=True)
class ClassicalConfig:
    model: ClassicalModel = "logistic_regression"
    max_iter: int = 1000
    random_state: int = 42
    cv_folds: int = 5
    verbose: bool = False


@dataclass(frozen=True)
class ClassicalResult:
    model: Pipeline
    y_pred: np.ndarray
    y_score: np.ndarray
    accuracy: float
    roc_auc: float
    classification_report_text: str
    cv_auc: np.ndarray
    cv_auc_mean: float
    cv_auc_std: float
    coefficients: pd.DataFrame
    predictions: pd.DataFrame


def make_lr_model(config: ClassicalConfig) -> Pipeline:
    """Create the classical logistic-regression baseline."""
    if config.model != "logistic_regression":
        raise ValueError("Only 'logistic_regression' is currently supported.")

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=config.max_iter,
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def fit_classical_baseline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    formulas_train: pd.Series,
    formulas_test: pd.Series,
    feature_cols: list[str],
    config: ClassicalConfig,
    verbose: bool | None = None,
) -> ClassicalResult:
    """
    Fit and evaluate the classical logistic-regression baseline.

    Cross-validation is grouped by formula to avoid material leakage.
    """
    if verbose is None:
        verbose = config.verbose

    model = make_lr_model(config)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_score)

    report_text = classification_report(
        y_test,
        y_pred,
        target_names=["random (0)", "thermoelectric (1)"],
    )

    cv = StratifiedGroupKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )

    cv_auc = cross_val_score(
        make_lr_model(config),
        X_train,
        y_train,
        groups=formulas_train,
        cv=cv,
        scoring="roc_auc",
    )

    classifier = model.named_steps["classifier"]
    coef = classifier.coef_[0]

    coefficients = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "coefficient": coef,
                "abs_coefficient": np.abs(coef),
            }
        )
        .sort_values("abs_coefficient", ascending=False)
        .reset_index(drop=True)
    )

    predictions = pd.DataFrame(
        {
            "formula": formulas_test.values,
            "true_label": y_test.values,
            "pred_label": y_pred,
            "prob_label_1": y_score,
        }
    )
    predictions["correct"] = predictions["true_label"] == predictions["pred_label"]
    predictions = predictions.sort_values("prob_label_1").reset_index(drop=True)

    if verbose:
        print("\n--- CLASSICAL CLASSIFIER RESULTS ---")
        print(f"Test accuracy: {accuracy:.4f}")
        print(f"Test ROC-AUC:  {roc_auc:.4f}")
        print("\nClassification report:")
        print(report_text)
        print("\nGrouped CV ROC-AUC on training set:")
        print(np.round(cv_auc, 3))
        print(f"Mean ± std: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}")

    return ClassicalResult(
        model=model,
        y_pred=y_pred,
        y_score=y_score,
        accuracy=accuracy,
        roc_auc=roc_auc,
        classification_report_text=report_text,
        cv_auc=cv_auc,
        cv_auc_mean=float(cv_auc.mean()),
        cv_auc_std=float(cv_auc.std()),
        coefficients=coefficients,
        predictions=predictions,
    )
