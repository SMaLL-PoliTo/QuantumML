from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from thermo_qml.classical import ClassicalConfig
from thermo_qml.data import DataConfig
from thermo_qml.outputs import OutputConfig
from thermo_qml.splits import SplitConfig


@dataclass(frozen=True)
class ExperimentConfig:
    method: str
    data: DataConfig
    split: SplitConfig
    classical: ClassicalConfig
    quantum: ...
    outputs: OutputConfig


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
    """Parses the data section of a YAML config as a DataConfig object."""
    if "data" not in raw:
        raise KeyError("Config file must contain a top-level 'data' section.")

    data_config = raw["data"]

    return DataConfig(
        data_file=_resolve_path(data_config["data_file"], config_path),
        label_col=data_config.get("label_col", "label"),
        formula_col=data_config.get("formula_col", "formula"),
        temperature_col=data_config.get("temperature_col", "temperature(K)"),
        resolve_label_conflicts=data_config.get(
            "resolve_label_conflicts",
            "keep_positive",
        ),
        sampling_mode=data_config.get("sampling_mode", "row"),
        n_samples=int(data_config.get("n_samples", 1000)),
        random_state=int(data_config.get("random_state", 42)),
        verbose=bool(data_config.get("verbose", False)),
    )


def parse_split_config(raw: dict) -> SplitConfig:
    """Parses the split section of a YAML config as a SplitConfig object."""
    if "split" not in raw:
        raise KeyError("Config file must contain a top-level 'split' section.")

    split_config = raw.get("split", {})

    return SplitConfig(
        method=split_config.get("method", "material"),
        test_size=float(split_config.get("test_size", 0.30)),
        random_state=int(split_config.get("random_state", 42)),
        run_row_split_diagnostic=bool(
            split_config.get("run_row_split_diagnostic", True)
        ),
        verbose=bool(split_config.get("verbose", False)),
    )


def parse_classical_config(raw: dict) -> ClassicalConfig:
    """Parses the classical section of a YAML config as a ClassicalConfig object."""
    if "classical" not in raw:
        raise KeyError("Config file must contain a top-level 'classical' section.")

    classical_config = raw.get("classical", {})

    return ClassicalConfig(
        model=classical_config.get("model", "logistic_regression"),
        max_iter=int(classical_config.get("max_iter", 1000)),
        random_state=int(classical_config.get("random_state", 42)),
        cv_folds=int(classical_config.get("cv_folds", 5)),
        verbose=bool(classical_config.get("verbose", False)),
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

    return ExperimentConfig(
        data=parse_data_config(raw, config_path),
        split=parse_split_config(raw),
        classical=parse_classical_config(raw),
        outputs=parse_output_config(raw, config_path),
    )
