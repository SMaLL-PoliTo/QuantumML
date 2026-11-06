from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from thermo_qml.classical import ClassicalConfig
from thermo_qml.data import DataConfig
from thermo_qml.feature_selection import FeatureSelectionConfig
from thermo_qml.outputs import OutputConfig
from thermo_qml.quantum.lra_vqc import LRAVQCConfig
from thermo_qml.quantum.pqf import PQFConfig
from thermo_qml.quantum.vqc import VQCConfig
from thermo_qml.splits import SplitConfig


@dataclass(frozen=True)
class ExperimentConfig:
    method: str
    data: DataConfig
    split: SplitConfig
    outputs: OutputConfig
    classical: ClassicalConfig | None = None
    pqf: PQFConfig | None = None
    vqc: VQCConfig | None = None
    lra_vqc: LRAVQCConfig | None = None


def _resolve_path(path_value: str | Path, config_path: Path) -> Path:
    """Resolve relative paths with respect to the YAML config location."""
    path = Path(path_value)

    if path.is_absolute():
        return path

    return (config_path.parent / path).resolve()


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Config file is empty: {config_path}")

    if not isinstance(config, dict):
        raise TypeError("Config file must contain a YAML mapping.")

    return config


def parse_data_config(raw: dict[str, Any], config_path: Path) -> DataConfig:
    """Parse the data section of a YAML config as a DataConfig object."""
    if "data" not in raw:
        raise KeyError("Config file must contain a top-level 'data' section.")

    data_config = raw["data"]

    fs_raw = data_config.get("feature_selection", {})

    ranking_path = fs_raw.get("ranking_file")

    feature_selection = FeatureSelectionConfig(
        mode=fs_raw.get("mode", "all"),
        n_features=int(fs_raw.get("n_features", 10)),
        ranking_file=(
            _resolve_path(ranking_path, config_path)
            if ranking_path is not None
            else None
        ),
    )

    return DataConfig(
        data_file=_resolve_path(data_config["data_file"], config_path),
        label_col=data_config.get("label_col", "label"),
        formula_col=data_config.get("formula_col", "formula"),
        temperature_col=data_config.get("temperature_col", "temperature(K)"),
        resolve_label_conflicts=data_config.get(
            "resolve_label_conflicts", "keep_positive"
        ),
        n_samples=int(data_config.get("n_samples", 1000)),
        feature_selection=feature_selection,
        random_state=int(data_config.get("random_state", 42)),
        verbose=bool(data_config.get("verbose", False)),
    )


def parse_split_config(raw: dict, config_path: Path) -> SplitConfig:
    """Parse the split section of an experiment configuration."""
    if "split" not in raw:
        raise KeyError("Config file must contain a top-level 'split' section.")

    split_config = raw["split"]

    return SplitConfig(
        method=split_config.get("method", "material"),
        mode=split_config.get("mode", "load"),
        processed_dir=_resolve_path(
            split_config.get("processed_dir", "../data/processed"),
            config_path,
        ),
        val_size=float(split_config.get("val_size", 0.30)),
        random_state=int(split_config.get("random_state", 42)),
        nested_train_rows=(int(split_config["nested_train_rows"])
            if split_config.get("nested_train_rows") is not None else None),
        nested_val_rows=(int(split_config["nested_val_rows"])
            if split_config.get("nested_val_rows") is not None else None),
        nested_random_state=int(split_config.get("nested_random_state", 42)),
        verbose=bool(split_config.get("verbose", False)),
    )


def parse_classical_config(raw: dict) -> ClassicalConfig:
    """Parses the classical section of a YAML config as a ClassicalConfig object."""
    if "classical" not in raw:
        raise KeyError("Config file must contain a top-level 'classical' section.")

    classical_config = raw.get("classical", {})

    return ClassicalConfig(
        model=classical_config.get("model", "logistic_regression"),
        scaler=classical_config.get("scaler", "standard"),
        max_iter=int(classical_config.get("max_iter", 1000)),
        xgb_n_estimators=int(classical_config.get("xgb_n_estimators", 100)),
        xgb_learning_rate=float(classical_config.get("xgb_learning_rate", 0.05)),
        xgb_max_depth=int(classical_config.get("xgb_max_depth", 3)),
        run_shap=bool(classical_config.get("run_shap", False)),
        random_state=int(classical_config.get("random_state", 42)),
        cv_folds=int(classical_config.get("cv_folds", 5)),
        verbose=bool(classical_config.get("verbose", False)),
    )


def parse_pqf_config(raw: dict) -> PQFConfig:
    """Parse the PQF section of the experiment configuration."""
    if "pqf" not in raw:
        raise KeyError("PQF configuration requires a top-level 'pqf' section.")

    pqf_config = raw["pqf"]

    return PQFConfig(
        encoding=pqf_config.get(
            "encoding",
            "amplitude",
        ),
        normalization_margin=float(
            pqf_config.get(
                "normalization_margin",
                0.10,
            )
        ),
        clip_normalized=bool(
            pqf_config.get(
                "clip_normalized",
                True,
            )
        ),
        observable=pqf_config.get(
            "observable",
            "pauli_expansion",
        ),
        max_pauli_weight=int(
            pqf_config.get(
                "max_pauli_weight",
                2,
            )
        ),
        projection_n_jobs=int(pqf_config.get("projection_n_jobs", 1)),
        projection_chunk_size=int(pqf_config.get("projection_chunk_size", 128)),
        classical_model=pqf_config.get(
            "classical_model",
            "xgboost",
        ),
        lr_max_iter=int(
            pqf_config.get(
                "lr_max_iter",
                1000,
            )
        ),
        xgb_n_estimators=int(
            pqf_config.get(
                "xgb_n_estimators",
                100,
            )
        ),
        xgb_learning_rate=float(
            pqf_config.get(
                "xgb_learning_rate",
                0.05,
            )
        ),
        xgb_max_depth=int(
            pqf_config.get(
                "xgb_max_depth",
                3,
            )
        ),
        random_state=int(
            pqf_config.get(
                "random_state",
                42,
            )
        ),
        verbose=bool(
            pqf_config.get(
                "verbose",
                False,
            )
        ),
    )


def parse_vqc_config(raw: dict) -> VQCConfig:
    """Parse the VQC section of the experiment configuration."""

    if "vqc" not in raw:
        raise KeyError("VQC configuration requires a top-level 'vqc' section.")

    vqc = raw["vqc"]

    return VQCConfig(
        encoding=vqc.get("encoding", "amplitude"),
        uniform_superposition=bool(vqc.get("uniform_superposition", False)),
        normalization_margin=float(vqc.get("normalization_margin", 0.10)),
        clip_normalized=bool(vqc.get("clip_normalized", False)),
        ansatz=vqc.get("ansatz", "rx_ry"),
        num_ansatz_layers=int(vqc.get("num_ansatz_layers", 3)),
        ansatz_entanglement=bool(vqc.get("ansatz_entanglement", True)),
        ansatz_entanglement_topology=vqc.get("ansatz_entanglement_topology", "ring"),
        ansatz_entanglement_gate=vqc.get("ansatz_entanglement_gate", "cx"),
        evaluation_backend=vqc.get("evaluation_backend", "estimator"),
        observable=vqc.get("observable", "all_z"),
        observable_qubit=int(vqc.get("observable_qubit", 0)),
        optimizer=vqc.get("optimizer", "cobyla"),
        maxiter=int(vqc.get("maxiter", 500)),
        tolerance=float(vqc.get("tolerance", 1e-6)),
        early_stopping=bool(vqc.get("early_stopping", True)),
        early_stopping_threshold=float(vqc.get("early_stopping_threshold", 1e-5)),
        early_stopping_interval=int(vqc.get("early_stopping_interval", 10)),
        early_stopping_patience=int(vqc.get("early_stopping_patience", 3)),
        random_state=int(vqc.get("random_state", 42)),
        verbose=bool(vqc.get("verbose", False)),
    )


def parse_lra_vqc_config(raw: dict) -> LRAVQCConfig:
    """Parse manuscript-aligned anchored-classifier settings."""
    if "lra_vqc" not in raw:
        raise KeyError("LRA-VQC requires top-level 'lra_vqc' settings.")
    lra = raw["lra_vqc"]
    return LRAVQCConfig(
        encoding=lra.get("encoding", "probability_with_size"),
        ansatz=lra.get("ansatz", "ry"),
        num_ansatz_layers=int(lra.get("num_ansatz_layers", 1)),
        ansatz_entanglement=bool(lra.get("ansatz_entanglement", True)),
        ansatz_entanglement_topology=lra.get("ansatz_entanglement_topology", "ring"),
        ansatz_entanglement_gate=lra.get("ansatz_entanglement_gate", "cry"),
        evaluation_backend=lra.get("evaluation_backend", "cached_state"),
        logistic_max_iter=int(lra.get("logistic_max_iter", 1000)),
        logistic_C=float(lra.get("logistic_C", 1.0)),
        optimizer=lra.get("optimizer", "cobyla"),
        maxiter=int(lra.get("maxiter", 500)),
        tolerance=float(lra.get("tolerance", 1e-6)),
        maximum_correction=(
            None
            if lra.get("maximum_correction", 0.35) is None
            else float(lra.get("maximum_correction", 0.35))
        ),
        regularization_strength=float(lra.get("regularization_strength", 0.0)),
        early_stopping=bool(lra.get("early_stopping", True)),
        early_stopping_threshold=float(lra.get("early_stopping_threshold", 1e-5)),
        early_stopping_interval=int(lra.get("early_stopping_interval", 10)),
        early_stopping_patience=int(lra.get("early_stopping_patience", 3)),
        random_state=int(lra.get("random_state", 42)),
        verbose=bool(lra.get("verbose", False)),
    )


def parse_output_config(raw: dict, config_path: Path) -> OutputConfig:
    output_config = raw.get("outputs", {})

    root_dir = output_config.get("root_dir", "../outputs/runs")
    root_dir = _resolve_path(root_dir, config_path)

    return OutputConfig(
        root_dir=root_dir,
        run_name=output_config.get("run_name"),
        save_config=bool(output_config.get("save_config", True)),
        save_tables=bool(output_config.get("save_tables", True)),
        save_figures=bool(output_config.get("save_figures", True)),
        figure_format=output_config.get("figure_format", "png"),
        dpi=int(output_config.get("dpi", 300)),
    )


def load_experiment_config(config_path: str | Path) -> ExperimentConfig:
    config_path = Path(config_path)
    raw = load_yaml_config(config_path)

    method = raw.get("method")

    if method is None:
        raise KeyError("Config file must contain a top-level 'method' field.")

    if method not in {"classical", "pqf", "vqc", "lra_vqc"}:
        raise ValueError(f"Unknown experiment method: {method!r}.")

    classical_config = None
    pqf_config = None
    vqc_config = None
    lra_vqc_config = None

    if method == "classical":
        classical_config = parse_classical_config(raw)

    if method == "pqf":
        pqf_config = parse_pqf_config(raw)

    if method == "vqc":
        vqc_config = parse_vqc_config(raw)

    if method == "lra_vqc":
        lra_vqc_config = parse_lra_vqc_config(raw)

    return ExperimentConfig(
        method=method,
        data=parse_data_config(raw, config_path),
        split=parse_split_config(raw, config_path),
        outputs=parse_output_config(raw, config_path),
        classical=classical_config,
        pqf=pqf_config,
        vqc=vqc_config,
        lra_vqc=lra_vqc_config,
    )
