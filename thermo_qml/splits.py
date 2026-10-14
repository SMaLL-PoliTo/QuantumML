from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    method: Literal["material"] = "material"
    mode: Literal["create", "load"] = "load"
    processed_dir: Path = Path("data/processed")
    val_size: float = 0.30
    random_state: int = 42
    verbose: bool = False


@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame

    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series

    formulas_train: pd.Series
    formulas_val: pd.Series
    formulas_test: pd.Series

    feature_cols: list[str]

    split_summary: pd.DataFrame


def _vprint(verbose: bool, *args, **kwargs) -> None:
    if verbose:
        print(*args, **kwargs)


def split_diagnostics(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    formulas: pd.Series,
) -> dict:
    """Summarize one dataset subset."""

    return {
        "split": name,
        "rows": len(X),
        "materials": formulas.nunique(),
        "class0_rows": int((y == 0).sum()),
        "class1_rows": int((y == 1).sum()),
    }


def make_material_split(
    X: pd.DataFrame,
    y: pd.Series,
    formulas: pd.Series,
    val_size: float = 0.30,
    random_state: int = 42,
):
    """
    Split the development subset into training and validation,
    preserving material-wise separation and approximate class balance.
    """
    rng = np.random.default_rng(random_state)

    val_formulas = set()

    for label in (0, 1):
        class_mask = y == label
        class_formulas = formulas.loc[class_mask]

        counts = class_formulas.value_counts()
        shuffled = rng.permutation(counts.index.to_numpy())

        target = round(len(class_formulas) * val_size)
        selected_count = 0

        for formula in shuffled:
            n_rows = int(counts.loc[formula])

            if selected_count > 0 and abs(target - selected_count) <= abs(
                target - (selected_count + n_rows)
            ):
                break

            val_formulas.add(formula)
            selected_count += n_rows

    mask_val = formulas.isin(val_formulas)
    mask_train = ~mask_val

    return (
        X.loc[mask_train].copy(),
        X.loc[mask_val].copy(),
        y.loc[mask_train].copy(),
        y.loc[mask_val].copy(),
        formulas.loc[mask_train].copy(),
        formulas.loc[mask_val].copy(),
    )


def make_split_data(
    X: pd.DataFrame,
    y: pd.Series,
    formulas: pd.Series,
    remaining_df: pd.DataFrame,
    config: SplitConfig,
    formula_col: str = "formula",
    label_col: str = "label",
    verbose: bool | None = None,
) -> SplitData:
    """
    Split the development subset into training and validation,
    and use the remaining observations as the test set.
    """
    if verbose is None:
        verbose = config.verbose

    if config.method != "material":
        raise ValueError("Only material-wise splitting is supported.")

    # 1. Train/validation split
    (
        X_train,
        X_val,
        y_train,
        y_val,
        formulas_train,
        formulas_val,
    ) = make_material_split(
        X=X,
        y=y,
        formulas=formulas,
        val_size=config.val_size,
        random_state=config.random_state,
    )

    # 2. Extract test data
    feature_cols = X.columns.tolist()

    X_test = remaining_df[feature_cols].astype(float).copy()
    y_test = remaining_df[label_col].astype(int).copy()
    formulas_test = remaining_df[formula_col].astype(str).copy()

    # 3. Check material-wise separation
    sets = {
        "train": set(formulas_train),
        "validation": set(formulas_val),
        "test": set(formulas_test),
    }

    for a, b in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlap = sets[a] & sets[b]

        if overlap:
            raise ValueError(
                f"Material leakage between {a} and {b}: "
                f"{len(overlap)} overlapping formulas."
            )

    # 4. Generate split summary
    split_summary = pd.DataFrame(
        [
            split_diagnostics("train", X_train, y_train, formulas_train),
            split_diagnostics("validation", X_val, y_val, formulas_val),
            split_diagnostics("test", X_test, y_test, formulas_test),
        ]
    )

    if verbose:
        print("=== SPLIT DIAGNOSTICS ===")
        print(split_summary.to_string(index=False))
        print("\nMaterial-wise separation: PASSED")

    # 5. Return split data
    return SplitData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        formulas_train=formulas_train,
        formulas_val=formulas_val,
        formulas_test=formulas_test,
        feature_cols=feature_cols,
        split_summary=split_summary,
    )


def save_split_data(
    split_data: SplitData,
    processed_dir: Path,
    formula_col: str = "formula",
    label_col: str = "label",
) -> None:
    """Save training, validation and test subsets."""

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    for name in ("train", "val", "test"):
        X = getattr(split_data, f"X_{name}")
        y = getattr(split_data, f"y_{name}")
        formulas = getattr(split_data, f"formulas_{name}")

        df = X.copy()
        df[formula_col] = formulas
        df[label_col] = y

        df.to_csv(
            processed_dir / f"{name}.csv",
            index=True,
            index_label="sample_id",
        )

    split_data.split_summary.to_csv(
        processed_dir / "split_summary.csv",
        index=False,
    )


def load_split_data(
    processed_dir: Path,
    config: SplitConfig,
    formula_col: str = "formula",
    label_col: str = "label",
    verbose: bool | None = None,
) -> SplitData:
    """Load previously saved training, validation and test subsets."""

    if verbose is None:
        verbose = config.verbose

    processed_dir = Path(processed_dir)

    subsets = {}

    for name in ("train", "val", "test"):
        path = processed_dir / f"{name}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing processed dataset: {path}")

        df = pd.read_csv(path, index_col="sample_id")
        df.index.name = None

        feature_cols = [
            col for col in df.columns if col not in (formula_col, label_col)
        ]

        subsets[name] = {
            "X": df[feature_cols].astype(float),
            "y": df[label_col].astype(int),
            "formulas": df[formula_col].astype(str),
        }

    # Verify consistent feature columns
    expected_cols = subsets["train"]["X"].columns.tolist()

    for name in ("val", "test"):
        if subsets[name]["X"].columns.tolist() != expected_cols:
            raise ValueError(f"Feature columns differ between train and {name}.")

    # Verify material-wise separation
    formula_sets = {name: set(subsets[name]["formulas"]) for name in subsets}

    for a, b in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ):
        if formula_sets[a] & formula_sets[b]:
            raise ValueError(f"Material leakage between {a} and {b}.")

    split_summary = pd.DataFrame(
        [
            split_diagnostics(
                name,
                subsets[name]["X"],
                subsets[name]["y"],
                subsets[name]["formulas"],
            )
            for name in ("train", "val", "test")
        ]
    )

    if verbose:
        print("=== SPLIT DIAGNOSTICS ===")
        print(split_summary.to_string(index=False))
        print("\nMaterial-wise separation: PASSED")

    return SplitData(
        X_train=subsets["train"]["X"],
        X_val=subsets["val"]["X"],
        X_test=subsets["test"]["X"],
        y_train=subsets["train"]["y"],
        y_val=subsets["val"]["y"],
        y_test=subsets["test"]["y"],
        formulas_train=subsets["train"]["formulas"],
        formulas_val=subsets["val"]["formulas"],
        formulas_test=subsets["test"]["formulas"],
        feature_cols=expected_cols,
        split_summary=split_summary,
    )
