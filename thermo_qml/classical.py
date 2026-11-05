from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # Keep logistic-regression runs usable without XGBoost installed.
    XGBClassifier = None

ClassicalModel = Literal["logistic_regression", "xgboost"]
ScalerType = Literal["standard", "minmax"]


@dataclass(frozen=True)
class ClassicalConfig:
    model: ClassicalModel = "logistic_regression"
    scaler: ScalerType = "standard"

    # Logistic-regression settings
    max_iter: int = 1000

    # XGBoost settings
    xgb_n_estimators: int = 100
    xgb_learning_rate: float = 0.05
    xgb_max_depth: int = 3

    # SHAP
    run_shap: bool = False

    random_state: int = 42
    cv_folds: int = 5
    verbose: bool = False


@dataclass(frozen=True)
class ClassicalResult:
    model: Pipeline

    # Predictions and scores
    y_train_pred: np.ndarray
    y_train_score: np.ndarray
    y_val_pred: np.ndarray
    y_val_score: np.ndarray
    y_test_pred: np.ndarray
    y_test_score: np.ndarray

    # Training metrics
    train_accuracy: float
    train_bce: float
    train_roc_auc: float
    train_pr_auc: float

    # Validation metrics
    val_accuracy: float
    val_bce: float
    val_roc_auc: float
    val_pr_auc: float

    # Test metrics
    test_accuracy: float
    test_bce: float
    test_roc_auc: float
    test_pr_auc: float

    # Additional classification metrics
    val_precision: float
    val_recall: float
    val_f1: float
    test_precision: float
    test_recall: float
    test_f1: float
    classification_report_text: str

    # Cross-validation
    cv_auc: np.ndarray
    cv_auc_mean: float
    cv_auc_std: float

    # Feature effects
    coefficients: pd.DataFrame | None
    feature_importances: pd.DataFrame | None

    # Per-sample predictions
    predictions_train: pd.DataFrame
    predictions_val: pd.DataFrame
    predictions_test: pd.DataFrame


def _vprint(verbose: bool, *args, **kwargs) -> None:
    """Print only when verbose=True."""
    if verbose:
        print(*args, **kwargs)


def _make_scaler(config: ClassicalConfig):
    """Create the feature scaler selected in the classical configuration."""
    if config.scaler == "standard":
        return StandardScaler()

    if config.scaler == "minmax":
        return MinMaxScaler(clip=True)

    raise ValueError(
        f"Unknown scaler: {config.scaler!r}. "
        "Supported scalers are 'standard' and 'minmax'."
    )


def make_classical_model(config: ClassicalConfig) -> Pipeline:
    """Create the configured classical-classification pipeline."""
    scaler = _make_scaler(config)

    if config.model == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=config.max_iter,
            random_state=config.random_state,
        )

        pipeline = Pipeline(
            [
                ("scaler", scaler),
                ("classifier", classifier),
            ]
        )

    elif config.model == "xgboost":
        if XGBClassifier is None:
            raise ImportError(
                "XGBoost is not installed. Install the 'xgboost' package "
                "to use model='xgboost'."
            )

        classifier = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=config.xgb_n_estimators,
            learning_rate=config.xgb_learning_rate,
            max_depth=config.xgb_max_depth,
            random_state=config.random_state,
            n_jobs=-1,
        )

        pipeline = Pipeline(
            [
                ("classifier", classifier),
            ]
        )

    else:
        raise ValueError(
            f"Unknown classical model: {config.model!r}. "
            "Supported models are 'logistic_regression' and 'xgboost'."
        )

    return pipeline


def make_lr_model(config: ClassicalConfig) -> Pipeline:
    """Backward-compatible helper for creating the logistic-regression pipeline."""
    if config.model != "logistic_regression":
        raise ValueError(
            "make_lr_model requires config.model='logistic_regression'. "
            "Use make_classical_model() for a generic classical model."
        )

    return make_classical_model(config)


def _extract_feature_effects(
    model: Pipeline,
    feature_cols: list[str],
    config: ClassicalConfig,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Extract model-specific feature effects without conflating their meaning."""
    classifier = model.named_steps["classifier"]

    if config.model == "logistic_regression":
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
        return coefficients, None

    if config.model == "xgboost":
        importance = classifier.feature_importances_
        feature_importances = (
            pd.DataFrame(
                {
                    "feature": feature_cols,
                    "importance": importance,
                }
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        return None, feature_importances

    raise ValueError(f"Unknown classical model: {config.model!r}")


def fit_classical_baseline(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    formulas_train: pd.Series,
    formulas_val: pd.Series,
    formulas_test: pd.Series,
    feature_cols: list[str],
    config: ClassicalConfig,
    verbose: bool | None = None,
) -> ClassicalResult:
    """
    Fit and evaluate the configured classical baseline.

    Cross-validation is grouped by formula to avoid material leakage.
    """
    if verbose is None:
        verbose = config.verbose

    sample_ids_train = X_train.index.to_numpy(copy=True)
    sample_ids_val = X_val.index.to_numpy(copy=True)
    sample_ids_test = X_test.index.to_numpy(copy=True)

    model = make_classical_model(config)
    model.fit(X_train, y_train)

    # Predictions and probabilities
    y_train_pred = model.predict(X_train)
    y_train_score = model.predict_proba(X_train)[:, 1]

    y_val_pred = model.predict(X_val)
    y_val_score = model.predict_proba(X_val)[:, 1]

    y_test_pred = model.predict(X_test)
    y_test_score = model.predict_proba(X_test)[:, 1]

    # Training metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_bce = log_loss(y_train, y_train_score)
    train_roc_auc = roc_auc_score(y_train, y_train_score)
    train_pr_auc = average_precision_score(y_train, y_train_score)

    # Validation metrics
    val_accuracy = accuracy_score(y_val, y_val_pred)
    val_bce = log_loss(y_val, y_val_score)
    val_roc_auc = roc_auc_score(y_val, y_val_score)
    val_pr_auc = average_precision_score(y_val, y_val_score)

    val_precision = precision_score(y_val, y_val_pred)
    val_recall = recall_score(y_val, y_val_pred)
    val_f1 = f1_score(y_val, y_val_pred)

    # Test metrics
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_bce = log_loss(y_test, y_test_score)
    test_roc_auc = roc_auc_score(y_test, y_test_score)
    test_pr_auc = average_precision_score(y_test, y_test_score)

    test_precision = precision_score(y_test, y_test_pred)
    test_recall = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)

    report_text = classification_report(
        y_test,
        y_test_pred,
        target_names=["random (0)", "thermoelectric (1)"],
    )

    cv = StratifiedGroupKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )

    cv_auc = cross_val_score(
        make_classical_model(config),
        X_train,
        y_train,
        groups=formulas_train,
        cv=cv,
        scoring="roc_auc",
    )

    coefficients, feature_importances = _extract_feature_effects(
        model=model,
        feature_cols=feature_cols,
        config=config,
    )

    predictions_train = _make_predictions_table(
        sample_ids_train, formulas_train, y_train, y_train_pred, y_train_score
    )

    predictions_val = _make_predictions_table(
        sample_ids_val, formulas_val, y_val, y_val_pred, y_val_score
    )

    predictions_test = _make_predictions_table(
        sample_ids_test, formulas_test, y_test, y_test_pred, y_test_score
    )

    _vprint(
        verbose,
        "\n--- CLASSICAL CLASSIFIER RESULTS ---",
    )
    _vprint(verbose, f"Model:             {config.model}")
    if config.model == "logistic_regression":
        _vprint(verbose, f"Scaler:            {config.scaler}")
    _vprint(verbose, f"Training accuracy: {train_accuracy:.4f}")
    _vprint(verbose, f"Training BCE:      {train_bce:.4f}")
    _vprint(verbose, f"Training ROC-AUC:  {train_roc_auc:.4f}")
    _vprint(verbose, f"Training PR-AUC:   {train_pr_auc:.4f}")
    _vprint(verbose, f"Validation accuracy: {val_accuracy:.4f}")
    _vprint(verbose, f"Validation BCE:      {val_bce:.4f}")
    _vprint(verbose, f"Validation ROC-AUC:  {val_roc_auc:.4f}")
    _vprint(verbose, f"Validation PR-AUC:   {val_pr_auc:.4f}")
    _vprint(verbose, f"Test accuracy:     {test_accuracy:.4f}")
    _vprint(verbose, f"Test BCE:          {test_bce:.4f}")
    _vprint(verbose, f"Test ROC-AUC:      {test_roc_auc:.4f}")
    _vprint(verbose, f"Test PR-AUC:       {test_pr_auc:.4f}")
    _vprint(verbose, "\nClassification report:")
    _vprint(verbose, report_text)
    _vprint(verbose, "\nGrouped CV ROC-AUC on training set:")
    _vprint(verbose, np.round(cv_auc, 3))
    _vprint(
        verbose,
        f"Mean ± std: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}",
    )

    return ClassicalResult(
        model=model,
        y_train_pred=y_train_pred,
        y_train_score=y_train_score,
        y_val_pred=y_val_pred,
        y_val_score=y_val_score,
        y_test_pred=y_test_pred,
        y_test_score=y_test_score,
        train_accuracy=train_accuracy,
        train_bce=train_bce,
        train_roc_auc=train_roc_auc,
        train_pr_auc=train_pr_auc,
        val_accuracy=val_accuracy,
        val_bce=val_bce,
        val_roc_auc=val_roc_auc,
        val_pr_auc=val_pr_auc,
        val_precision=val_precision,
        val_recall=val_recall,
        val_f1=val_f1,
        test_accuracy=test_accuracy,
        test_bce=test_bce,
        test_roc_auc=test_roc_auc,
        test_pr_auc=test_pr_auc,
        test_precision=test_precision,
        test_recall=test_recall,
        test_f1=test_f1,
        classification_report_text=report_text,
        cv_auc=cv_auc,
        cv_auc_mean=float(cv_auc.mean()),
        cv_auc_std=float(cv_auc.std()),
        coefficients=coefficients,
        feature_importances=feature_importances,
        predictions_train=predictions_train,
        predictions_val=predictions_val,
        predictions_test=predictions_test,
    )


def _make_predictions_table(sample_ids, formulas, y_true, y_pred, y_score):
    predictions = pd.DataFrame(
        {
            "sample_id": np.asarray(sample_ids),
            "formula": np.asarray(formulas),
            "true_label": np.asarray(y_true),
            "pred_label": np.asarray(y_pred),
            "prob_label_1": np.asarray(y_score),
        }
    )

    predictions["correct"] = predictions["true_label"] == predictions["pred_label"]

    return predictions.sort_values("prob_label_1").reset_index(drop=True)
