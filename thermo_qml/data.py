from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

ConflictPolicy = Literal["keep_positive", "raise"]
SamplingMode = Literal["row", "material"]


@dataclass(frozen=True)
class DataConfig:
    data_file: Path
    label_col: str = "label"
    formula_col: str = "formula"
    temperature_col: str = "temperature(K)"
    resolve_label_conflicts: ConflictPolicy = "keep_positive"
    sampling_mode: SamplingMode = "row"
    n_samples: int = 1000
    random_state: int = 42
    verbose: bool = False


@dataclass(frozen=True)
class FeatureData:
    df: pd.DataFrame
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
    sampling_mode: SamplingMode = "row",
    n_samples: int = 1000,
    random_state: int = 42,
    formula_col: str = "formula",
    label_col: str = "label",
    verbose: bool = False,
) -> pd.DataFrame:
    """Sample a balanced dataset either by row or by material formula."""
    n_samples = min(n_samples, len(df))

    n_0 = n_samples // 2
    n_1 = n_samples - n_0

    if sampling_mode == "row":
        available_0 = int((df[label_col] == 0).sum())
        available_1 = int((df[label_col] == 1).sum())

        if n_0 > available_0 or n_1 > available_1:
            raise ValueError(
                f"Requested {n_0} rows of class 0 and {n_1} rows of class 1, "
                f"but only {available_0} and {available_1} are available."
            )

        df_0 = df[df[label_col] == 0].sample(
            n=n_0,
            random_state=random_state,
        )
        df_1 = df[df[label_col] == 1].sample(
            n=n_1,
            random_state=random_state,
        )

        sampled = (
            pd.concat([df_0, df_1])
            .sort_index()
            .reset_index(drop=True)
        )

    elif sampling_mode == "material":
        material_table = (
            df[[formula_col, label_col]].drop_duplicates().reset_index(drop=True)
        )

        mat_0 = material_table[material_table[label_col] == 0]
        mat_1 = material_table[material_table[label_col] == 1]

        if n_0 > len(mat_0) or n_1 > len(mat_1):
            raise ValueError(
                f"Requested {n_0} formulas of class 0 and {n_1} formulas "
                f"of class 1, but only {len(mat_0)} and {len(mat_1)} "
                "are available."
            )

        formulas_0 = set(mat_0.sample(n=n_0, random_state=random_state)[formula_col])
        formulas_1 = set(mat_1.sample(n=n_1, random_state=random_state)[formula_col])

        selected_formulas = formulas_0 | formulas_1

        sampled = (
            df[df[formula_col].isin(selected_formulas)]
            .sort_index()
            .reset_index(drop=True)
        )

    else:
        raise ValueError("sampling_mode must be either 'row' or 'material'.")

    _vprint(verbose, "\n" + "=" * 80)
    _vprint(verbose, f"Sampling mode: {sampling_mode}")
    _vprint(
        verbose,
        f"Dataset to analyze: {sampled.shape[0]} rows x " f"{sampled.shape[1]} columns",
    )
    _vprint(
        verbose,
        f"Unique formulas in sampled dataset: {sampled[formula_col].nunique()}",
    )
    _vprint(verbose, "\nRows per class:")
    if verbose:
        print(sampled[label_col].value_counts().sort_index())

    _vprint(verbose, "\nUnique formulas per class:")
    if verbose:
        print(
            sampled[[formula_col, label_col]]
            .drop_duplicates()
            .groupby(label_col)[formula_col]
            .nunique()
        )

    return sampled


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

    sampled_df = sample_dataset(
        clean_df,
        sampling_mode=config.sampling_mode,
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

    if not set(y.unique()) <= {0, 1}:
        raise ValueError("Labels must be binary, with values 0 and 1.")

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

    # if (
    #     verbose
    #     and len(feature_cols) == 145
    #     and config.temperature_col in feature_cols
    # ):
    #     print(
    #         "WARNING: the file contains 145 total input features including "
    #         "temperature, therefore 144 composition features + T. "
    #         "Energy-GNoME may instead describe 145 composition features + T "
    #         "= 146 inputs. This should be clarified."
    #     )

    return FeatureData(
        df=sampled_df,
        X=X,
        y=y,
        formulas=formulas,
        feature_cols=feature_cols,
        composition_feature_cols=composition_feature_cols,
    )
