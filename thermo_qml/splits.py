from dataclasses import dataclass
from typing import Literal

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class SplitConfig:
    method: Literal["material"] = "material"
    test_size: float = 0.30
    random_state: int = 42
    run_row_split_diagnostic: bool = True
    verbose: bool = False


@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    formulas_train: pd.Series
    formulas_test: pd.Series
    split_summary: pd.DataFrame


def _vprint(verbose: bool, *args, **kwargs) -> None:
    if verbose:
        print(*args, **kwargs)


def split_diagnostics(
    name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    formulas_train: pd.Series,
    formulas_test: pd.Series,
) -> dict:
    overlap = set(formulas_train).intersection(set(formulas_test))

    return {
        "split": name,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_materials": formulas_train.nunique(),
        "test_materials": formulas_test.nunique(),
        "material_overlap": len(overlap),
        "train_class0_rows": int((y_train == 0).sum()),
        "train_class1_rows": int((y_train == 1).sum()),
        "test_class0_rows": int((y_test == 0).sum()),
        "test_class1_rows": int((y_test == 1).sum()),
    }


def make_row_split_for_leakage_diagnostic(
    X: pd.DataFrame,
    y: pd.Series,
    formulas: pd.Series,
    test_size: float,
    random_state: int,
):
    """
    Create a row-wise split only to quantify material leakage.

    This split should not be used for model evaluation when multiple rows
    can correspond to the same material formula.
    """
    return train_test_split(
        X,
        y,
        formulas,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def make_material_split(
    X: pd.DataFrame,
    y: pd.Series,
    formulas: pd.Series,
    test_size: float,
    random_state: int,
    formula_col: str = "formula",
    label_col: str = "label",
):
    materials = (
        pd.DataFrame(
            {
                formula_col: formulas,
                label_col: y,
            }
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if materials.groupby(formula_col)[label_col].nunique().max() != 1:
        raise ValueError(
            "At least one formula is associated with multiple labels. "
            "Resolve label conflicts before material-wise splitting."
        )

    materials_train, materials_test = train_test_split(
        materials,
        test_size=test_size,
        stratify=materials[label_col],
        random_state=random_state,
    )

    train_formulas_set = set(materials_train[formula_col])
    test_formulas_set = set(materials_test[formula_col])

    if not train_formulas_set.isdisjoint(test_formulas_set):
        raise ValueError("Material-wise split failed: formula overlap found.")

    mask_train = formulas.isin(train_formulas_set)
    mask_test = formulas.isin(test_formulas_set)

    return (
        X.loc[mask_train].copy(),
        X.loc[mask_test].copy(),
        y.loc[mask_train].copy(),
        y.loc[mask_test].copy(),
        formulas.loc[mask_train].copy(),
        formulas.loc[mask_test].copy(),
    )


def make_split_data(
    X: pd.DataFrame,
    y: pd.Series,
    formulas: pd.Series,
    config: SplitConfig,
    formula_col: str = "formula",
    label_col: str = "label",
    verbose: bool | None = None,
) -> SplitData:
    """
    Create the train/test split used for model evaluation.

    The active split is always material-wise. A row-wise split can optionally
    be computed only as a leakage diagnostic, not as an experimental split.
    """
    if verbose is None:
        verbose = config.verbose

    if config.method != "material":
        raise ValueError(
            "Only method='material' is supported for evaluation. "
            "Row-wise splitting is available only as a leakage diagnostic."
        )

    # ============================================================
    # Active split: material-wise
    # ============================================================
    (
        X_train,
        X_test,
        y_train,
        y_test,
        formulas_train,
        formulas_test,
    ) = make_material_split(
        X=X,
        y=y,
        formulas=formulas,
        test_size=config.test_size,
        random_state=config.random_state,
        formula_col=formula_col,
        label_col=label_col,
    )

    material_summary = split_diagnostics(
        name="material",
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        formulas_train=formulas_train,
        formulas_test=formulas_test,
    )

    summaries = [material_summary]

    # ============================================================
    # Optional diagnostic only: row-wise leakage check
    # ============================================================
    if config.run_row_split_diagnostic:
        (
            X_train_row,
            X_test_row,
            y_train_row,
            y_test_row,
            formulas_train_row,
            formulas_test_row,
        ) = make_row_split_for_leakage_diagnostic(
            X=X,
            y=y,
            formulas=formulas,
            test_size=config.test_size,
            random_state=config.random_state,
        )

        row_summary = split_diagnostics(
            name="row_diagnostic",
            X_train=X_train_row,
            X_test=X_test_row,
            y_train=y_train_row,
            y_test=y_test_row,
            formulas_train=formulas_train_row,
            formulas_test=formulas_test_row,
        )

        summaries.insert(0, row_summary)

    split_summary = pd.DataFrame(summaries)

    # ============================================================
    # Safety check
    # ============================================================
    material_overlap = set(formulas_train).intersection(set(formulas_test))

    if material_overlap:
        raise ValueError(
            "Material-wise split failed: formulas appear in both train and "
            f"test sets. Number of overlapping formulas: {len(material_overlap)}"
        )

    # ============================================================
    # Verbose reporting
    # ============================================================
    if verbose:
        print("=== SPLIT DIAGNOSTICS ===")
        print(split_summary)

        if config.run_row_split_diagnostic:
            row_overlap = split_summary.loc[
                split_summary["split"] == "row_diagnostic",
                "material_overlap",
            ].iloc[0]

            print(
                f"\nRow-wise diagnostic overlap: {row_overlap} formulas "
                "appear in both train and test."
            )

        print("Material-wise overlap: 0 formulas.")
        print("\n=== ACTIVE SPLIT: MATERIAL ===")
        print(
            f"Training set: {X_train.shape[0]} rows, "
            f"{formulas_train.nunique()} formulas"
        )
        print(
            f"Test set: {X_test.shape[0]} rows, " f"{formulas_test.nunique()} formulas"
        )
        print("\nClass distribution in test set:")
        print(y_test.value_counts().sort_index())

    return SplitData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        formulas_train=formulas_train,
        formulas_test=formulas_test,
        split_summary=split_summary,
    )
