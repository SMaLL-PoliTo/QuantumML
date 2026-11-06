from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from thermo_qml.data import DataConfig, FeatureData


@dataclass(frozen=True)
class SplitConfig:
    method: Literal["material"] = "material"
    mode: Literal["create", "load"] = "load"
    processed_dir: Path = Path("data/processed")
    val_size: float = 0.30
    random_state: int = 42
    verbose: bool = False
    nested_train_rows: int | None = None
    nested_val_rows: int | None = None
    nested_random_state: int = 42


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


def _validate_subset(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    formulas: pd.Series,
    *,
    require_both_classes: bool = True,
) -> None:
    """Validate one subset before it is used or persisted."""
    if not (X.index.equals(y.index) and X.index.equals(formulas.index)):
        raise ValueError(f"{name}: X, y and formulas have different sample indices.")
    if not X.index.is_unique or X.index.hasnans:
        raise ValueError(f"{name}: sample IDs must be unique and nonmissing.")
    if len(X) == 0 or X.shape[1] == 0:
        raise ValueError(f"{name}: features must contain rows and columns.")
    if X.columns.has_duplicates:
        raise ValueError(f"{name}: duplicate feature column names.")
    if y.isna().any() or not y.isin((0, 1)).all():
        raise ValueError(f"{name}: labels must be 0 or 1, with no missing values.")
    if require_both_classes and set(y.unique()) != {0, 1}:
        raise ValueError(f"{name}: both classes must be represented.")
    if formulas.isna().any() or (formulas.astype(str).str.strip() == "").any():
        raise ValueError(f"{name}: formulas must be nonmissing and nonempty.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: features contain non-finite values.")
    labels_per_formula = (
        pd.DataFrame({"formula": formulas, "label": y})
        .groupby("formula")["label"]
        .nunique()
    )
    if (labels_per_formula > 1).any():
        raise ValueError(f"{name}: at least one formula has conflicting labels.")


def validate_split_data(split: SplitData) -> None:
    """Validate split contents, sample IDs and material-wise separation."""
    for name in ("train", "val", "test"):
        X = getattr(split, f"X_{name}")
        y = getattr(split, f"y_{name}")
        formulas = getattr(split, f"formulas_{name}")
        if X.columns.tolist() != split.feature_cols:
            raise ValueError(f"{name}: feature columns differ from split.feature_cols.")
        _validate_subset(name, X, y, formulas)

    names = ("train", "val", "test")
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if set(getattr(split, f"formulas_{a}")) & set(
                getattr(split, f"formulas_{b}")
            ):
                raise ValueError(f"Material leakage between {a} and {b}.")
            if (
                not getattr(split, f"X_{a}")
                .index.intersection(getattr(split, f"X_{b}").index)
                .empty
            ):
                raise ValueError(f"Sample ID overlap between {a} and {b}.")


def _file_sha256(path: Path) -> str:
    """Fingerprint a dataset or saved split without loading it into memory."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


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
    if not np.isfinite(val_size) or not 0.0 < val_size < 1.0:
        raise ValueError("val_size must be strictly between 0 and 1.")

    _validate_subset("development", X, y, formulas)

    # Each class needs at least two distinct materials to appear in both subsets.
    for label in (0, 1):
        n_materials = formulas.loc[y == label].nunique()
        if n_materials < 2:
            raise ValueError(
                f"Class {label} contains only {n_materials} distinct material(s); "
                "at least two are required for a material-wise train/val split."
            )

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

    for name, mask in (("train", mask_train), ("val", mask_val)):
        if set(y.loc[mask].unique()) != {0, 1}:
            raise ValueError(
                f"{name}: greedy material selection did not retain both classes. "
                "Try another val_size or random_state."
            )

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

    if (
        remaining_df[label_col].isna().any()
        or not remaining_df[label_col].isin((0, 1)).all()
    ):
        raise ValueError("test: labels must be 0 or 1 before conversion.")
    if remaining_df[formula_col].isna().any():
        raise ValueError("test: missing formulas in remaining_df.")
    X_test = remaining_df[feature_cols].astype(float).copy()
    y_test = remaining_df[label_col].astype(int).copy()
    formulas_test = remaining_df[formula_col].astype(str).copy()

    # 3. Generate a consistent summary. Shared validation runs below.
    split_summary = pd.DataFrame(
        [
            split_diagnostics("train", X_train, y_train, formulas_train),
            split_diagnostics("val", X_val, y_val, formulas_val),
            split_diagnostics("test", X_test, y_test, formulas_test),
        ]
    )

    result = SplitData(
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
    validate_split_data(result)

    if verbose:
        print("=== SPLIT DIAGNOSTICS ===")
        print(split_summary.to_string(index=False))
        print("\nMaterial-wise separation: PASSED")

    return result


def save_split_data(
    split_data: SplitData,
    processed_dir: Path,
    formula_col: str = "formula",
    label_col: str = "label",
    *,
    config: SplitConfig | None = None,
    source_file: Path | None = None,
    sampling_random_state: int | None = None,
) -> None:
    """Save splits and reproducibility metadata; retain the existing CSV format."""
    validate_split_data(split_data)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = {}
    for name in ("train", "val", "test"):
        X = getattr(split_data, f"X_{name}")
        y = getattr(split_data, f"y_{name}")
        formulas = getattr(split_data, f"formulas_{name}")

        df = X.copy()
        df[formula_col] = formulas
        df[label_col] = y

        path = processed_dir / f"{name}.csv"
        df.to_csv(path, index=True, index_label="sample_id")
        csv_paths[name] = path

    split_data.split_summary.to_csv(processed_dir / "split_summary.csv", index=False)

    source_file = Path(source_file) if source_file is not None else None
    metadata = {
        "format_version": 1,
        "split_method": config.method if config is not None else None,
        "val_size": config.val_size if config is not None else None,
        "split_random_state": config.random_state if config is not None else None,
        "sampling_random_state": sampling_random_state,
        "development_rows": len(split_data.X_train) + len(split_data.X_val),
        "formula_col": formula_col,
        "label_col": label_col,
        "feature_cols": split_data.feature_cols,
        "source_file": str(source_file.resolve()) if source_file is not None else None,
        "source_sha256": _file_sha256(source_file) if source_file is not None else None,
        "csv_sha256": {name: _file_sha256(path) for name, path in csv_paths.items()},
    }
    with (processed_dir / "split_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_split_data(
    processed_dir: Path,
    config: SplitConfig,
    formula_col: str = "formula",
    label_col: str = "label",
    verbose: bool | None = None,
    *,
    source_file: Path | None = None,
    sampling_random_state: int | None = None,
    development_rows: int | None = None,
) -> SplitData:
    """Load saved splits and validate their contents and available metadata."""
    if verbose is None:
        verbose = config.verbose
    if config.method != "material":
        raise ValueError("Only material-wise splitting is supported.")
    processed_dir = Path(processed_dir)

    metadata_path = processed_dir / "split_metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
        if metadata.get("format_version") != 1:
            raise ValueError("Unsupported split metadata format.")
        comparisons = {
            "split_method": config.method,
            "val_size": config.val_size,
            "split_random_state": config.random_state,
            "sampling_random_state": sampling_random_state,
            "development_rows": development_rows,
            "formula_col": formula_col,
            "label_col": label_col,
        }
        for key, expected in comparisons.items():
            saved = metadata.get(key)
            if saved is not None and expected is not None and saved != expected:
                raise ValueError(
                    f"Saved split {key}={saved!r} does not match "
                    f"the requested value {expected!r}."
                )
        if source_file is not None and metadata.get("source_sha256") is not None:
            if _file_sha256(source_file) != metadata["source_sha256"]:
                raise ValueError(
                    "The raw dataset differs from the one used to create the split."
                )
        for name in ("train", "val", "test"):
            saved_hash = metadata.get("csv_sha256", {}).get(name)
            if saved_hash is not None:
                path = processed_dir / f"{name}.csv"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing processed dataset: {path}")
                if _file_sha256(path) != saved_hash:
                    raise ValueError(
                        f"{name}.csv has changed since the split was saved."
                    )
    else:
        warnings.warn(
            "No split_metadata.json found; split contents will be checked, "
            "but creation settings and source dataset cannot be verified. "
            "Regenerate the split once to save provenance metadata.",
            UserWarning,
            stacklevel=2,
        )

    subsets = {}

    for name in ("train", "val", "test"):
        path = processed_dir / f"{name}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing processed dataset: {path}")

        df = pd.read_csv(path, index_col="sample_id")
        df.index.name = None

        if formula_col not in df.columns or label_col not in df.columns:
            raise ValueError(f"{name}.csv is missing formula or label columns.")
        if df[formula_col].isna().any():
            raise ValueError(f"{name}.csv contains missing formulas.")
        # Check labels BEFORE casting to int (otherwise e.g. 0.5 becomes 0).
        labels = pd.to_numeric(df[label_col], errors="raise")
        if labels.isna().any() or not labels.isin((0, 1)).all():
            raise ValueError(f"{name}.csv contains nonbinary labels.")

        feature_cols = [
            col for col in df.columns if col not in (formula_col, label_col)
        ]
        subsets[name] = {
            "X": df[feature_cols].astype(float),
            "y": labels.astype(int),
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

    result = SplitData(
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

    validate_split_data(result)
    if metadata_path.exists() and metadata.get("feature_cols") != result.feature_cols:
        raise ValueError("Loaded feature columns differ from saved split metadata.")
    return result


def get_split_data(
    config: SplitConfig,
    *,
    feature_data: FeatureData | None = None,
    data_config: DataConfig | None = None,
) -> SplitData:
    """Create and save or load the shared splits, according to config.mode."""
    formula_col = data_config.formula_col if data_config is not None else "formula"
    label_col = data_config.label_col if data_config is not None else "label"
    source_file = data_config.data_file if data_config is not None else None
    sampling_seed = data_config.random_state if data_config is not None else None
    development_rows = data_config.n_samples if data_config is not None else None

    if config.mode == "load":
        return load_split_data(
            config.processed_dir,
            config=config,
            formula_col=formula_col,
            label_col=label_col,
            source_file=source_file,
            sampling_random_state=sampling_seed,
            development_rows=development_rows,
        )

    if config.mode == "create":
        if feature_data is None:
            raise ValueError("feature_data must be provided when split.mode='create'.")
        destination = Path(config.processed_dir)
        # Prevent accidentally overwriting the shared train/val/test assignment.
        if any(
            (destination / f"{name}.csv").exists() for name in ("train", "val", "test")
        ):
            raise FileExistsError(
                f"Saved splits already exist in {destination}. "
                "Choose a new processed_dir to create a different split."
            )
        if development_rows is not None and len(feature_data.X) != development_rows:
            raise ValueError(
                f"Development rows ({len(feature_data.X)}) do not match "
                f"data.n_samples ({development_rows})."
            )
        split = make_split_data(
            X=feature_data.X,
            y=feature_data.y,
            formulas=feature_data.formulas,
            remaining_df=feature_data.remaining_df,
            config=config,
            formula_col=formula_col,
            label_col=label_col,
        )
        save_split_data(
            split,
            destination,
            formula_col=formula_col,
            label_col=label_col,
            config=config,
            source_file=source_file,
            sampling_random_state=sampling_seed,
        )
        return split

    raise ValueError(f"Unknown split mode: {config.mode!r}.")


def make_nested_quantum_split(parent: SplitData, config: SplitConfig) -> SplitData:
    """Use a small, balanced train/validation subset of the canonical split.

    Call ``select_features(parent, config.data.feature_selection)`` BEFORE
    this function, while the parent contains all 700 training rows. This
    ensures the original SHA-256 SHAP provenance check uses the 700 rows.

    Child train samples come only from the parent's train (700), child
    validation samples only from the parent's validation (300). Test remains
    the canonical held-out material-wise test, unchanged. The same fixed seed
    and row identifiers guarantee identical selections in VQC and PQF.
    """
    from dataclasses import replace

    n_train, n_val = config.nested_train_rows, config.nested_val_rows
    if n_train is None and n_val is None:
        return parent
    if (n_train is None or n_val is None or n_train < 2 or n_val < 2
            or n_train % 2 or n_val % 2):
        raise ValueError("Nested train/validation sizes must be positive even integers.")

    validate_split_data(parent)

    def balanced_ids(labels: pd.Series, size: int, seed: int) -> pd.Index:
        selected = []
        for label in (0, 1):
            candidates = labels.index[labels == label]
            if len(candidates) < size // 2:
                raise ValueError(
                    f"Insufficient class {label} rows for nested size {size}."
                )
            ids = pd.Series(candidates).sample(
                n=size // 2, replace=False, random_state=seed + label
            ).to_numpy()
            selected.append(ids)
        ordered = np.random.default_rng(seed + 100).permutation(
            np.concatenate(selected)
        )
        return pd.Index(ordered)

    train_ids = balanced_ids(parent.y_train, n_train, config.nested_random_state)
    val_ids = balanced_ids(parent.y_val, n_val, config.nested_random_state + 200)
    child = replace(
        parent,
        X_train=parent.X_train.loc[train_ids].copy(),
        y_train=parent.y_train.loc[train_ids].copy(),
        formulas_train=parent.formulas_train.loc[train_ids].copy(),
        X_val=parent.X_val.loc[val_ids].copy(),
        y_val=parent.y_val.loc[val_ids].copy(),
        formulas_val=parent.formulas_val.loc[val_ids].copy(),
    )
    child = replace(child, split_summary=pd.DataFrame([
        split_diagnostics(name, getattr(child, f"X_{name}"),
                          getattr(child, f"y_{name}"),
                          getattr(child, f"formulas_{name}"))
        for name in ("train", "val", "test")
    ]))

    validate_split_data(child)
    if not child.X_train.index.isin(parent.X_train.index).all():
        raise ValueError("Nested train data must be a subset of the 700 training rows.")
    if not child.X_val.index.isin(parent.X_val.index).all():
        raise ValueError("Nested validation must be a subset of the 300 validation rows.")
    if config.verbose:
        print("=== NESTED TRAIN/VALIDATION (700 SHAP -> 70/30) ===")
        print(child.split_summary.to_string(index=False))
        print("Nested material-wise separation: PASSED")
    return child
