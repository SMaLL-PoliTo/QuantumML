from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from thermo_qml.feature_selection import FeatureSelectionConfig

ConflictPolicy = Literal["keep_positive", "raise"]


@dataclass(frozen=True)
class DataConfig:
    data_file: Path
    label_col: str = "label"
    formula_col: str = "formula"
    temperature_col: str = "temperature(K)"
    resolve_label_conflicts: ConflictPolicy = "keep_positive"
    n_samples: int = 1000
    feature_selection: FeatureSelectionConfig = field(
        default_factory=FeatureSelectionConfig
    )
    random_state: int = 42
    verbose: bool = False


@dataclass(frozen=True)
class FeatureData:
    df: pd.DataFrame
    remaining_df: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    formulas: pd.Series
    feature_cols: list[str]
    composition_feature_cols: list[str]


def _vprint(verbose: bool, *args, **kwargs) -> None:
    """Print only when verbose=True."""
    if verbose:
        print(*args, **kwargs)


def load_dataset(data_file: Path, verbose: bool = False) -> pd.DataFrame:
    """Load the raw thermoelectric dataset from an Excel file."""
    data_file = Path(data_file)

    if not data_file.exists():
        raise FileNotFoundError(f"Dataset not found: {data_file}")

    df = pd.read_excel(data_file)

    _vprint(verbose, f"Dataset loaded from: {data_file}")
    _vprint(
        verbose,
        f"Full dataset size: {df.shape[0]} rows x {df.shape[1]} columns",
    )

    return df


def _find_mixed_label_formulas(
    df: pd.DataFrame,
    formula_col: str = "formula",
    label_col: str = "label",
) -> list[str]:
    """Return formulas associated with more than one label."""
    label_counts = df.groupby(formula_col)[label_col].nunique()
    return label_counts[label_counts > 1].index.tolist()


def resolve_label_conflicts(
    df: pd.DataFrame,
    formula_col: str = "formula",
    label_col: str = "label",
    temperature_col: str = "temperature(K)",
    policy: ConflictPolicy = "keep_positive",
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Resolve formula-level label conflicts.

    If policy='keep_positive', keep label=1 rows and remove label=0 rows
    for formulas that appear in both classes.
    """
    mixed_formulas = _find_mixed_label_formulas(
        df,
        formula_col=formula_col,
        label_col=label_col,
    )

    if not mixed_formulas:
        _vprint(verbose, "No formula-level label conflicts found.")
        return df.copy()

    _vprint(verbose, "\nWARNING: formulas associated with more than one label:")
    _vprint(verbose, mixed_formulas)

    if verbose:
        for formula in mixed_formulas:
            tmp = df[df[formula_col] == formula].copy()

            print("\n" + "=" * 80)
            print("FORMULA:", formula)
            print("Total rows:", len(tmp))
            print("Rows per label:")
            print(tmp[label_col].value_counts().sort_index())

            if temperature_col in tmp.columns:
                print("Temperatures per label:")
                print(tmp.groupby(label_col)[temperature_col].apply(list))

    if policy == "raise":
        raise ValueError(
            f"Found {len(mixed_formulas)} formulas with multiple labels: "
            f"{mixed_formulas}"
        )

    if policy != "keep_positive":
        raise ValueError("policy must be either 'keep_positive' or 'raise'.")

    conflict_mask_negative = df[formula_col].isin(mixed_formulas) & (df[label_col] == 0)

    columns_to_show = [formula_col, label_col]
    if temperature_col in df.columns:
        columns_to_show.append(temperature_col)

    removed_rows = df.loc[conflict_mask_negative, columns_to_show].copy()

    n_before = len(df)
    cleaned = df.loc[~conflict_mask_negative].copy()
    n_removed = n_before - len(cleaned)

    _vprint(verbose, "\n" + "=" * 80)
    _vprint(
        verbose,
        f"Conflict resolution: kept positive class rows and removed "
        f"{n_removed} negative rows.",
    )

    if verbose and len(removed_rows) > 0:
        print("Removed rows:")
        print(removed_rows.to_string(index=False))

    remaining_conflicts = _find_mixed_label_formulas(
        cleaned,
        formula_col=formula_col,
        label_col=label_col,
    )
    if remaining_conflicts:
        raise ValueError(
            "Label conflicts remain after cleaning: " f"{remaining_conflicts}"
        )

    _vprint(
        verbose,
        "Conflict check passed: each formula belongs to one class.",
    )

    return cleaned


def sample_dataset(
    df: pd.DataFrame,
    n_samples: int = 1000,
    random_state: int = 42,
    formula_col: str = "formula",
    label_col: str = "label",
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Randomly sample approximately equal numbers of observations
    from both classes, without requiring all repetitions of
    each material to be sampled.

    All observations of selected materials are excluded
    from the remaining test dataset.
    """
    n_class0 = n_samples // 2
    n_class1 = n_samples - n_class0

    # Sample individual observations
    sampled_0 = df[df[label_col] == 0].sample(
        n=n_class0,
        random_state=random_state,
    )

    sampled_1 = df[df[label_col] == 1].sample(
        n=n_class1,
        random_state=random_state,
    )

    sampled_df = pd.concat([sampled_0, sampled_1]).sample(
        frac=1,
        random_state=random_state,
    )

    # Identify all materials represented in the development set
    selected_formulas = set(sampled_df[formula_col])

    # Exclude every repetition of these materials from testing
    remaining_df = df.loc[~df[formula_col].isin(selected_formulas)].copy()

    if verbose:
        print("Development observations:", len(sampled_df))
        print("Development materials:", sampled_df[formula_col].nunique())
        print("Remaining test observations:", len(remaining_df))
        print("Remaining test materials:", remaining_df[formula_col].nunique())
        print("\nDevelopment class balance:")
        print(sampled_df[label_col].value_counts().sort_index())

    return sampled_df, remaining_df


def make_feature_data(config: DataConfig, verbose: bool | None = None) -> FeatureData:
    """
    Full data-preparation pipeline up to X/y/formula extraction.

    This does not perform train/test splitting.
    """

    if verbose is None:
        verbose = config.verbose

    raw_df = load_dataset(config.data_file, verbose=verbose)

    _vprint(
        verbose,
        f"Unique formulas before cleaning: " f"{raw_df[config.formula_col].nunique()}",
    )

    clean_df = resolve_label_conflicts(
        raw_df,
        formula_col=config.formula_col,
        label_col=config.label_col,
        temperature_col=config.temperature_col,
        policy=config.resolve_label_conflicts,
        verbose=verbose,
    )

    _vprint(
        verbose,
        f"Dataset size after cleaning: "
        f"{clean_df.shape[0]} rows x {clean_df.shape[1]} columns",
    )
    _vprint(
        verbose,
        f"Unique formulas after cleaning: " f"{clean_df[config.formula_col].nunique()}",
    )

    if not set(clean_df[config.label_col].astype(int).unique()) <= {0, 1}:
        raise ValueError("Labels must be binary, with values 0 and 1.")

    sampled_df, remaining_df = sample_dataset(
        clean_df,
        n_samples=config.n_samples,
        random_state=config.random_state,
        formula_col=config.formula_col,
        label_col=config.label_col,
        verbose=verbose,
    )

    feature_cols = [
        col
        for col in sampled_df.columns
        if col not in [config.label_col, config.formula_col]
    ]

    X = sampled_df[feature_cols].astype(float)
    y = sampled_df[config.label_col].astype(int)
    formulas = sampled_df[config.formula_col].astype(str)

    composition_feature_cols = [
        col for col in feature_cols if col != config.temperature_col
    ]

    _vprint(verbose, "\nFeature summary:")
    _vprint(verbose, f"Total features: {len(feature_cols)}")
    _vprint(
        verbose,
        f"Composition features excluding temperature: "
        f"{len(composition_feature_cols)}",
    )
    _vprint(
        verbose,
        f"Temperature included as feature: "
        f"{config.temperature_col in feature_cols}",
    )

    return FeatureData(
        df=sampled_df,
        remaining_df=remaining_df,
        X=X,
        y=y,
        formulas=formulas,
        feature_cols=feature_cols,
        composition_feature_cols=composition_feature_cols,
    )
