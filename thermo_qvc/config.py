from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from thermo_qvc.data import DataConfig


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig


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


def load_experiment_config(config_path: str | Path) -> ExperimentConfig:
    config_path = Path(config_path)
    raw = load_yaml_config(config_path)

    return ExperimentConfig(
        data=parse_data_config(raw, config_path),
    )
